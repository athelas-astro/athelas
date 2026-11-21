#include "radiation/implicit_moments_package.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <print>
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
namespace {
constexpr auto jam_kind_name(const JamKind kind) -> std::string_view {
  switch (kind) {
  case JamKind::Energy:
    return "energy";
  case JamKind::Cone:
    return "cone";
  case JamKind::Residual:
    return "residual";
  }
  return "unknown";
}
} // namespace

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
          // Rows (E, F); columns (E, F, velocity). The velocity column is
          // only nonzero in hybrid mode, where the faded comoving flux
          // F_0 = F - (E + P) v couples the energy row to the fluid velocity.
          .A_left =
              AthelasArray3D<double>("ImplicitMoments::A_left", nx + 1, 2, 3),
          .A_right =
              AthelasArray3D<double>("ImplicitMoments::A_right", nx + 1, 2, 3),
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
      solver_{
          .mat_diag = AthelasArray3D<double>("ImplicitMoments::solver.mat_diag",
                                             nx, 4 * nq, 4 * nq),
          .mat_upper = AthelasArray3D<double>(
              "ImplicitMoments::solver.mat_upper", nx - 1, 4 * nq, 4 * nq),
          .mat_lower = AthelasArray3D<double>(
              "ImplicitMoments::solver.mat_lower", nx - 1, 4 * nq, 4 * nq),
          .b = AthelasArray2D<double>("ImplicitMoments::solver.b", nx, 4 * nq),
          .W = AthelasArray3D<double>("ImplicitMoments::solver.W", nx - 1,
                                      4 * nq, 4 * nq),
          .Y = AthelasArray2D<double>("ImplicitMoments::solver.Y", nx - 1,
                                      4 * nq),
          .Bi_lu = AthelasArray2D<double>("ImplicitMoments::solver.Bi_lu",
                                          4 * nq, 4 * nq),
          .piv =
              math::linalg::PivotStore("ImplicitMoments::solver.piv", 4 * nq),
          .factor_info =
              AthelasArray1D<int>("ImplicitMoments::solver.factor_info", 1),
          .min_relative_pivot = AthelasArray1D<double>(
              "ImplicitMoments::solver.min_relative_pivot", 1),
          .row_scale = AthelasArray2D<double>(
              "ImplicitMoments::solver.row_scale", nx, 4 * nq),
          .col_scale = AthelasArray2D<double>(
              "ImplicitMoments::solver.col_scale", nx, 4 * nq),
      },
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
  params_.add<int>("sipg.thick_exponent",
                   pin->param()->get<int>("radiation.sipg_thick_exponent"));
  params_.add<double>("sipg.penalty",
                      pin->param()->get<double>("radiation.sipg_penalty"));
  // The Saha refresh copies only the four solved variables into the evolved
  // field, so only those need saving.
  saha_entry_ =
      AthelasArray3D<double>("ImplicitMoments::saha_entry", nx + 2, nq, 4);

  const auto *p = pin->param();
  controls_ = {
      .floor = p->get<double>("limiter.bound.radiation.specific_energy_floor"),
      .fmax = p->get<double>("limiter.bound.radiation.flux_factor_max"),
      .thick_flux_limiter = p->get<bool>("radiation.thick_flux_limiter"),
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
      .p0_max_resolves = p->get<int>("radiation.newton.p0_max_resolves"),
      .p0_lifetime = p->get<int>("radiation.newton.p0_lifetime"),
  };
  scratch_ = SolveScratch(nx, nq, controls_.thick_flux_limiter && hybrid_,
                          p->get<bool>("physics.ionization.enabled"));
}

// A posteriori order reduction. At an unresolved front (for example a
// recombination front whose absorption length is far below the cell) the P1
// implicit system can have no admissible root: the radiation flux polynomial
// oscillates and Newton jams on the cone, or the energy polynomial ahead of a
// steep front must undershoot and Newton jams at the floor. Solve the
// implicit system again with the jammed cell as a finite-volume cell (see
// project_p0_volume): the implicit variables (Er, Fr, v, E) are P0 there.
// The re-solve keeps the dt and the other cells. A flag lives for
// p0_lifetime implicit stages, so a moving front does not pay a failed solve
// in every stage. A cell whose flag has expired is flagged again if it jams
// again. If the jam cell is already P0, the implicit solve fails without a
// re-solve. The flags are the OneCopy field "radiation_p0": the timestepper
// restores them when it rejects a step, so the retry starts from the flags
// at step entry. radiation.newton.p0_max_resolves and p0_lifetime set the
// limits.
auto ImplicitRadiationMomentsPackage::update_implicit(
    StageData &stage, AthelasArray3D<double> predictor,
    const TimeStepInfo &info) -> UpdateStatus {
  const int max_p0_resolves = controls_.p0_max_resolves;
  const auto p0_lifetime = static_cast<double>(controls_.p0_lifetime);
  scratch_.p0_radiation =
      stage.get_field<AthelasArray2D<double>>("radiation_p0");
  auto flags = scratch_.p0_radiation;
  const IndexRange ib(stage.mesh().domain<Domain::Interior>());
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: P0 age", DevExecSpace(),
      ib.s, ib.e,
      KOKKOS_LAMBDA(int i) { flags(i, 0) = std::max(flags(i, 0) - 1.0, 0.0); });
  for (int resolve = 0;; ++resolve) {
    project_p0_volume(stage);
    const auto status = solve_implicit(stage, predictor, info);
    restore_p0_volume(stage);
    const int cell = scratch_.diagnostics.jam_cell;
    if (status == UpdateStatus::Success || cell < 0 ||
        resolve == max_p0_resolves) {
      return status;
    }
    auto flag = Kokkos::subview(flags, cell, 0);
    double remaining = 0.0;
    Kokkos::deep_copy(remaining, flag);
    // Flags change only in this loop, so a positive flag means the cell was P0
    // in the solve that failed. Order reduction did not help, and a re-solve
    // with the same P0 cells would repeat the same failure.
    if (detail::is_p0(remaining)) {
      return status;
    }
    Kokkos::deep_copy(flag, p0_lifetime);
    if (controls_.report) {
      std::println(std::cerr,
                   "# Newton p0       cycle={} stage={} cell={} constraint={}",
                   info.cycle, info.stage, cell,
                   jam_kind_name(scratch_.diagnostics.jam_kind));
    }
  }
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
  auto rates = solver_.b;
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
