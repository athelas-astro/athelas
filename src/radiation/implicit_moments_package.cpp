#include "radiation/implicit_moments_package.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>

#include "basic_types.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "loop_layout.hpp"
#include "math/linear_algebra.hpp"
#include "pgen/problem_in.hpp"
#include "radiation/implicit_moments_solver.hpp"
#include "radiation/newton_coordinates.hpp"
#include "radiation/rad_utilities.hpp"
#include "utils/error.hpp"

namespace athelas::radiation {
ImplicitRadiationMomentsPackage::ImplicitRadiationMomentsPackage(
    const ProblemIn *pin, int n_stages, int nq, BoundaryConditions *bcs, int nx,
    bool active)
    : active_(active),
      spherical_(pin->param()->get<std::string>("mesh.geometry") ==
                 "spherical"),
      // An inactive package has no radiation parameters to read.
      hybrid_(active &&
              pin->param()->get<std::string>("radiation.model") == "m1_sipg"),
      bcs_(bcs),
      faces_{
          .u_f_l = AthelasArray2D<double>("ImplicitMoments::u_f_l", nx + 2,
                                          detail::face_var::nvars),
          .u_f_r = AthelasArray2D<double>("ImplicitMoments::u_f_r", nx + 2,
                                          detail::face_var::nvars),
          .flux_num =
              AthelasArray2D<double>("ImplicitMoments::flux_num", nx + 2, 2),
          // Rows (E, F); columns (E, F, velocity, fluid energy). The
          // velocity and energy columns come from the frame velocity of the
          // iterate and, in hybrid mode, from the faded comoving flux
          // F_0 = F - (E + P) v.
          .A_left =
              AthelasArray3D<double>("ImplicitMoments::A_left", nx + 1, 2, 4),
          .A_right =
              AthelasArray3D<double>("ImplicitMoments::A_right", nx + 1, 2, 4),
      },
      sipg_{
          .tau_cell =
              AthelasArray1D<double>("ImplicitMoments::sipg.tau_cell", nx + 2),
          .theta_cell = AthelasArray1D<double>(
              "ImplicitMoments::sipg.theta_cell", nx + 2),
          .k_node = AthelasArray2D<double>("ImplicitMoments::sipg.k_node",
                                           nx + 2, nq),
          .d_face =
              AthelasArray2D<double>("ImplicitMoments::sipg.d_face", nx + 2, 2),
          .inv_jacobian = AthelasArray2D<double>(
              "ImplicitMoments::sipg.inv_jacobian", nx + 2, nq + 2),
          .theta_blend = AthelasArray1D<double>(
              "ImplicitMoments::sipg.theta_blend", nx + 2),
          .jump = AthelasArray1D<double>("ImplicitMoments::sipg.jump", nx + 2),
          .avg = AthelasArray1D<double>("ImplicitMoments::sipg.avg", nx + 2),
          .wk_l = AthelasArray1D<double>("ImplicitMoments::sipg.wk_l", nx + 2),
          .wk_r = AthelasArray1D<double>("ImplicitMoments::sipg.wk_r", nx + 2),
          .eta = AthelasArray1D<double>("ImplicitMoments::sipg.eta", nx + 2),
      },
      stage_zero_rates_("ImplicitMoments::stage zero rates", nx, 4 * nq),
      delta_("ImplicitMoments::delta", n_stages, nx + 2, nq, 4) {
  // Storing package params
  params_.add<double>(
      "max_fractional_change_e",
      pin->param()->get<double>("radiation.timestep.max_fractional_change_e"));
  params_.add<double>("max_fractional_change_e_mode",
                      pin->param()->get<double>(
                          "radiation.timestep.max_fractional_change_e_mode"));
  params_.add<double>(
      "energy_change_scale",
      pin->param()->get<double>("radiation.timestep.energy_change_scale"));
  params_.add<double>("max_change_f", pin->param()->get<double>(
                                          "radiation.timestep.max_change_f"));

  // The SIPG settings exist only for radiation.model = "m1_sipg".
  if (hybrid_) {
    params_.add<int>("sipg.thick_exponent",
                     pin->param()->get<int>("radiation.sipg.thick_exponent"));
    params_.add<double>("sipg.penalty",
                        pin->param()->get<double>("radiation.sipg.penalty"));
  }

  // The Saha refresh copies only the four solved variables into the evolved
  // field, so only those need saving.
  saha_entry_ =
      AthelasArray3D<double>("ImplicitMoments::saha_entry", nx + 2, nq, 4);

  const auto *p = pin->param();
  lagged_contact_ = {
      .z_left = AthelasArray1D<double>("ImplicitMoments::lagged contact z left",
                                       nx + 3),
      .z_right = AthelasArray1D<double>(
          "ImplicitMoments::lagged contact z right", nx + 3),
      .sound_speed = AthelasArray1D<double>(
          "ImplicitMoments::lagged contact sound speed", nx + 3),
      .pressure_left = AthelasArray1D<double>(
          "ImplicitMoments::lagged contact pressure left", nx + 3),
      .pressure_right = AthelasArray1D<double>(
          "ImplicitMoments::lagged contact pressure right", nx + 3),
  };
  controls_ = {
      .floor = p->get<double>("limiter.bound.radiation.specific_energy_floor"),
      .fmax = p->get<double>("limiter.bound.radiation.flux_factor_max"),
      .thick_flux_limiter =
          hybrid_ && p->get<bool>("radiation.sipg.flux_limiter"),
      .p0_lifetime = p->get<int>("radiation.newton.p0_lifetime"),
  };

  controls_.newton = {
      .report = p->get<bool>("radiation.newton.report_statistics"),
      .check_jacobian = p->get<bool>("radiation.newton.check_jacobian"),
      .max_inner = p->get<int>("radiation.newton.inner.max_iter"),
      .max_outer = p->get<int>("radiation.newton.outer.max_iter"),
      .max_line_search = p->get<int>("radiation.newton.inner.max_line_search"),
      .armijo = p->get<double>("radiation.newton.inner.armijo"),
      .fraction_to_boundary =
          p->get<double>("radiation.newton.inner.fraction_to_boundary"),
      .step_tol = p->get<double>("radiation.newton.inner.step_tol"),
      .inner_atol = p->get<double>("radiation.newton.inner.atol"),
      .outer_tol = p->get<double>("radiation.newton.outer.atol") +
                   p->get<double>("radiation.newton.outer.rtol"),
      .rtol_min = p->get<double>("radiation.newton.inner.rtol"),
      .rtol_max = p->get<double>("radiation.newton.inner.rtol_max"),
      .forcing_factor = p->get<double>("radiation.newton.inner.forcing_factor"),
      .max_reduction_resolves = p->get<int>("radiation.newton.p0_max_resolves"),
  };

  scratch_ = SolveScratch(nx, nq, controls_.thick_flux_limiter && hybrid_,
                          p->get<bool>("physics.ionization.enabled"));
}

// Evaluate the implicit rates at U^n for an ESDIRK tableau whose explicit
// first stage enters later implicit rows. With U = U* and dt = 1 the residual
// is the rate times the mass matrix. Rows 2 and 3 are the total-momentum and
// total-energy rows, so the material rates are their differences with the
// radiation rows. delta_ holds (v, specific total fluid energy, Er, Fr).
void ImplicitRadiationMomentsPackage::initialize_stage_zero_rhs(
    StageData &stage_data, AthelasArray3D<double> state) {
  using detail::newton_index;
  namespace newton_var = detail::newton_var;
  constexpr double inv_c2 = 1.0 / (constants::c_cgs * constants::c_cgs);
  const auto &mesh = stage_data.mesh();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const IndexRange qb(mesh.n_nodes());
  athelas_requires(freeze_constitutive_at(stage_data, state),
                   "Stage-zero implicit RHS: invalid constitutive state");

  // Hydro sets the stage-zero face velocity only after this call, so the
  // stage holds the value of the previous step. Use the frame velocity of U^n.
  refresh_frame_velocity(stage_data);
  const auto &s = scratch_;
  auto rates = stage_zero_rates_;
  evaluate_residual(rates, s.state, state, stage_data, 1.0, s.temperature,
                    s.frozen);

  const auto mkk = stage_data.basis().mass_matrix();
  auto delta = delta_;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Initialize stage-zero RHS",
      DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
      KOKKOS_LAMBDA(const int i, const int q) {
        const int blk = i - ib.s;
        const int row_er = newton_index(q, newton_var::rad_energy);
        const int row_fr = newton_index(q, newton_var::rad_flux);
        const int row_momentum = newton_index(q, newton_var::momentum);
        const int row_energy = newton_index(q, newton_var::energy);
        const double minv = 1.0 / mkk(i, q);
        delta(0, i, q, 0) =
            minv * (rates(blk, row_momentum) - inv_c2 * rates(blk, row_fr));
        delta(0, i, q, 1) =
            minv * (rates(blk, row_energy) - rates(blk, row_er));
        delta(0, i, q, 2) = minv * rates(blk, row_er);
        delta(0, i, q, 3) = minv * rates(blk, row_fr);
      });
}

/**
 * @brief apply rad hydro package delta
 */
void ImplicitRadiationMomentsPackage::apply_delta(
    AthelasArray3D<double> lhs, const TimeStepInfo &dt_info) const {
  const int nx = static_cast<int>(lhs.extent(0));
  const int nq = static_cast<int>(lhs.extent(1));
  const IndexRange ib(std::make_pair(1, nx - 2));
  const IndexRange qb(nq);
  const IndexRange vb(NUM_VARS_);

  const int stage = dt_info.stage;
  // delta_ var v is the rate of solver state column v + 1. The evolved field
  // has the same column order as the solver state (detail::state_var):
  // specific volume, velocity, total fluid energy, Er, Fr.
  constexpr int first_column = detail::state_var::velocity;

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Apply delta", DevExecSpace(),
      ib.s, ib.e, qb.s, qb.e, KOKKOS_CLASS_LAMBDA(const int i, const int q) {
        for (int v = vb.s; v <= vb.e; ++v) {
          lhs(i, q, first_column + v) +=
              dt_info.dt_coef_implicit * delta_(stage, i, q, v);
        }
      });
}

/**
 * @brief zero delta field
 */
void ImplicitRadiationMomentsPackage::zero_delta() const noexcept {
  Kokkos::deep_copy(delta_, 0.0);
}

/**
 * @brief implicit radiation moments timestep restriction
 **/
auto ImplicitRadiationMomentsPackage::min_timestep(
    const StageData &stage_data, const TimeStepInfo &dt_info) const -> double {
  const auto &mesh = stage_data.mesh();
  constexpr double MAX_DT = std::numeric_limits<double>::max();
  constexpr double MIN_DT = 100.0 * std::numeric_limits<double>::min();
  constexpr double TINY = 100.0 * std::numeric_limits<double>::min();

  auto evolved = stage_data.get_field("evolved");
  auto timestep_history = stage_data.get_field("radiation_timestep_history");
  const int idx_er =
      stage_data.var_index("evolved", "specific_radiation_energy");
  const int idx_fr = stage_data.var_index("evolved", "specific_radiation_flux");
  static constexpr int history_idx_er = 0;
  static constexpr int history_idx_fr = 1;

  const IndexRange ib(mesh.domain<Domain::Interior>());
  const IndexRange qb(mesh.n_nodes());

  const auto max_frac_change_e = params_.get<double>("max_fractional_change_e");
  const auto max_frac_change_e_mode =
      params_.get<double>("max_fractional_change_e_mode");
  const auto energy_change_scale = params_.get<double>("energy_change_scale");
  const auto max_change_f = params_.get<double>("max_change_f");
  const auto weights = mesh.weights();
  const auto dm_deta = mesh.dm_deta();

  const double dt_old = dt_info.dt;
  assert(dt_old > 0.0 && "ImplicitRadiationMomentsPackage::min_timestep: dt "
                         "must be positive definite!");

  // The change-based controller needs two consecutive states. On the first
  // call of a fresh run there is no previous state: store the current one and
  // keep dt_init. A restart loads the history and this flag.
  if (!dt_cache_initialized_) {
    athelas::par_for(
        DEFAULT_FLAT_LOOP_PATTERN,
        "ImplicitMoments :: initialize timestep history", DevExecSpace(), ib.s,
        ib.e, qb.s, qb.e, KOKKOS_CLASS_LAMBDA(const int i, const int q) {
          timestep_history(i, q, history_idx_er) = evolved(i, q, idx_er);
          timestep_history(i, q, history_idx_fr) = evolved(i, q, idx_fr);
        });
    dt_cache_initialized_ = true;
    return dt_old;
  }

  double dt_out = 0.0;
  athelas::par_reduce(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: timestep restriction",
      DevExecSpace(), ib.s, ib.e,
      KOKKOS_CLASS_LAMBDA(const int i, double &lmin) {
        double mass = 0.0;
        double e_average = 0.0;
        double e_old_average = 0.0;
        for (int q = qb.s; q <= qb.e; ++q) {
          const double dm = weights(q) * dm_deta(i, q);
          mass += dm;
          e_average += dm * evolved(i, q, idx_er);
          e_old_average += dm * timestep_history(i, q, history_idx_er);
        }
        e_average /= mass;
        e_old_average /= mass;

        // Control the cell average separately from the polynomial shape. A
        // slope limiter can move the nodes in opposite directions while the
        // cell average changes very little.
        const double e_scale =
            std::max({std::abs(e_average), std::abs(e_old_average),
                      energy_change_scale, TINY});
        const double frac_change_e_average =
            std::abs(e_average - e_old_average) / e_scale;
        const double dt_e_average =
            dt_old * max_frac_change_e / std::max(frac_change_e_average, TINY);
        lmin = std::min(dt_e_average, lmin);

        for (int q = qb.s; q <= qb.e; ++q) {
          const double e = evolved(i, q, idx_er);
          const double e_old = timestep_history(i, q, history_idx_er);
          const double e_mode = e - e_average;
          const double e_old_mode = e_old - e_old_average;
          const double frac_change_e_mode =
              std::abs(e_mode - e_old_mode) / e_scale;
          const double dt_e_mode = dt_old * max_frac_change_e_mode /
                                   std::max(frac_change_e_mode, TINY);

          // Keep the reduced-flux control nodal. Unlike the energy amplitude,
          // it measures the local angular state and is not conserved by a
          // cell-average operation.
          const double flux_old = timestep_history(i, q, history_idx_fr);
          const double f = flux_factor(std::max({e, energy_change_scale, TINY}),
                                       evolved(i, q, idx_fr));
          const double f_old = flux_factor(
              std::max({e_old, energy_change_scale, TINY}), flux_old);
          const double dt_f =
              dt_old * max_change_f / std::max(std::abs(f - f_old), TINY);
          lmin = std::min({dt_e_mode, dt_f, lmin});
        }
      },
      Kokkos::Min<double>(dt_out));

  dt_out = std::max(dt_out, MIN_DT);
  dt_out = std::min(dt_out, MAX_DT);

  // Store the current radiation energy and flux for use
  // in the next timestep calculation.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: cache old radiation vars",
      DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
      KOKKOS_CLASS_LAMBDA(const int i, const int q) {
        timestep_history(i, q, history_idx_er) = evolved(i, q, idx_er);
        timestep_history(i, q, history_idx_fr) = evolved(i, q, idx_fr);
      });

  return dt_out;
}

auto ImplicitRadiationMomentsPackage::restart_scalars() const
    -> PackageRestartScalars {
  return {{"timestep_history_initialized", dt_cache_initialized_ ? 1.0 : 0.0}};
}

void ImplicitRadiationMomentsPackage::load_restart_scalars(
    const PackageRestartScalars &scalars) {
  for (const auto &[name, value] : scalars) {
    if (name == "timestep_history_initialized") {
      dt_cache_initialized_ = value != 0.0;
    }
  }
}

/**
 * @brief fill ImplicitMoments derived quantities
 * @note The package has no derived quantities of its own. The implicit
 *       solve refreshes the constitutive data it needs.
 */
void ImplicitRadiationMomentsPackage::fill_derived(
    StageData & /*stage_data*/, const TimeStepInfo & /*dt_info*/) const {}

[[nodiscard]] auto ImplicitRadiationMomentsPackage::name() const noexcept
    -> std::string_view {
  return "ImplicitRadiationMoments";
}

[[nodiscard]] auto ImplicitRadiationMomentsPackage::is_active() const noexcept
    -> bool {
  return active_;
}

void ImplicitRadiationMomentsPackage::set_active(const bool active) {
  active_ = active;
}
} // namespace athelas::radiation
