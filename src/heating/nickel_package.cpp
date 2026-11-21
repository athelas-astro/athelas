#include "heating/nickel_package.hpp"

#include <limits>

#include "basic_types.hpp"
#include "compdata.hpp"
#include "constants.hpp"
#include "geometry/grid_indexer.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "loop_layout.hpp"
#include "math/interp.hpp"
#include "pgen/problem_in.hpp"
#include "utils/utilities.hpp"

namespace athelas::nickel {
using atom::CompositionData;
using basis::NodalBasis;
using utilities::to_lower;

NickelHeatingPackage::NickelHeatingPackage(const ProblemIn *pin,
                                           const Params *indexer,
                                           const int n_stages, const int nq,
                                           const bool active)
    : active_(active) {
  // set up heating deposition model
  const auto model_str =
      to_lower(pin->param()->get<std::string>("heating.nickel.model"));
  model_ = parse_model(model_str);

  cfl_ = pin->param()->get<double>("heating.nickel.cfl");

  const int nx = pin->param()->get<int>("mesh.nx");
  tau_gamma_ = AthelasArray3D<double>("tau_gamma", nx + 2, nq,
                                      8); // TODO(astrobarker): make runtime
  int_etau_domega_ = AthelasArray2D<double>("int_etau_domega", nx + 2,
                                            nq); // integration of e^-tau dOmega
  delta_ = AthelasArray4D<double>("nickel delta", n_stages, nx + 2, nq, 4);

  ind_ni_local_ = indexer->get<int>("ni56");
  ind_co_local_ = indexer->get<int>("co56");
  ind_fe_local_ = indexer->get<int>("fe56");

  const int comp_start = 3 + 2 * static_cast<int>(pin->param()->get<bool>(
                                     "physics.radiation.enabled"));
  ind_ni_ = comp_start + ind_ni_local_;
  ind_co_ = comp_start + ind_co_local_;
  ind_fe_ = comp_start + ind_fe_local_;
}

auto NickelHeatingPackage::update_explicit(const StageData &stage_data,
                                           const TimeStepInfo &dt_info)
    -> UpdateStatus {
  const auto &mesh = stage_data.mesh();
  auto *comps = stage_data.comps();

  if (model_ == NiHeatingModel::Jeffery) {
    ni_update<NiHeatingModel::Jeffery>(stage_data, comps, mesh, dt_info);
  } else {
    ni_update<NiHeatingModel::FullTrapping>(stage_data, comps, mesh, dt_info);
  }

  return UpdateStatus::Success;
}

/**
 * @brief Nickel heating update.
 * Computes updates for heating and evolves the decay network.
 */
template <NiHeatingModel Model>
void NickelHeatingPackage::ni_update(const StageData &stage_data,
                                     CompositionData *comps, const Mesh &mesh,
                                     const TimeStepInfo &dt_info) const {
  static const int nNodes = mesh.n_nodes();
  static const IndexRange ib(mesh.domain<Domain::Interior>());
  static const IndexRange qb(nNodes);

  const int stage = dt_info.stage;

  auto evolved = stage_data.get_field("evolved");

  auto mass_fractions = stage_data.mass_fractions("evolved");
  const auto *const species_indexer = comps->species_indexer();
  const auto ind_ni = species_indexer->get<int>("ni56");
  const auto ind_co = species_indexer->get<int>("co56");

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "NickelHeating :: Update", DevExecSpace(), ib.s,
      ib.e, qb.s, qb.e, KOKKOS_CLASS_LAMBDA(const int i, const int q) {
        const double x_ni = mass_fractions(i, q, ind_ni);
        const double x_co = mass_fractions(i, q, ind_co);
        const double f_dep = this->template deposition_function<Model>(i, q);
        const double source = ni_source(x_ni, x_co, f_dep);

        delta_(stage, i, q, pkg_vars::Energy) = source;
      });

  // Realistically I don't need to integrate X_Fe, but oh well.
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "NickelHeating :: Decay network", DevExecSpace(),
      ib.s, ib.e, qb.s, qb.e, KOKKOS_CLASS_LAMBDA(const int i, const int q) {
        const double x_ni = mass_fractions(i, q, ind_ni);
        const double x_co = mass_fractions(i, q, ind_co);
        const double rhs_ni = -LAMBDA_NI_ * x_ni;
        const double rhs_co = LAMBDA_NI_ * x_ni - LAMBDA_CO_ * x_co;
        const double rhs_fe = LAMBDA_CO_ * x_co;

        delta_(stage, i, q, pkg_vars::Nickel) = rhs_ni;
        delta_(stage, i, q, pkg_vars::Cobalt) = rhs_co;
        delta_(stage, i, q, pkg_vars::Iron) = rhs_fe;
      });
}

/**
 * @brief Apply nickel package delta.
 */
void NickelHeatingPackage::apply_delta(AthelasArray3D<double> lhs,
                                       const TimeStepInfo &dt_info) const {
  static const int nx = static_cast<int>(lhs.extent(0));
  static const int nq = static_cast<int>(lhs.extent(1));
  static const IndexRange ib(std::make_pair(1, nx - 2));
  static const IndexRange qb(nq);

  const int stage = dt_info.stage;
  constexpr int idx_ener = 2;

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Nickel :: Apply delta", DevExecSpace(), ib.s, ib.e,
      qb.s, qb.e, KOKKOS_CLASS_LAMBDA(const int i, const int q) {
        lhs(i, q, idx_ener) +=
            dt_info.dt_coef * delta_(stage, i, q, pkg_vars::Energy);
        lhs(i, q, ind_ni_) +=
            dt_info.dt_coef * delta_(stage, i, q, pkg_vars::Nickel);
        lhs(i, q, ind_co_) +=
            dt_info.dt_coef * delta_(stage, i, q, pkg_vars::Cobalt);
        lhs(i, q, ind_fe_) +=
            dt_info.dt_coef * delta_(stage, i, q, pkg_vars::Iron);
      });
}

/**
 * @brief zero delta field
 */
void NickelHeatingPackage::zero_delta() const noexcept {
  static const IndexRange sb(static_cast<int>(delta_.extent(0)));
  static const IndexRange ib(static_cast<int>(delta_.extent(1)));
  static const IndexRange qb(static_cast<int>(delta_.extent(2)));
  static const IndexRange vb(static_cast<int>(delta_.extent(3)));

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Nickel :: Zero delta", DevExecSpace(), sb.s, sb.e,
      ib.s, ib.e, qb.s, qb.e,
      KOKKOS_CLASS_LAMBDA(const int s, const int i, const int q) {
        for (int v = vb.s; v <= vb.e; ++v) {
          delta_(s, i, q, v) = 0.0;
        }
      });
}

/**
 * @brief Deposition timestep restriction.
 *
 * Limits the heating source to changing the specific internal energy by a
 * fraction cfl_ in one step:
 *
 *   dt <= cfl * min_{i,q} sie(i,q) / q_heating(i,q)
 *
 * @note The reduction is over q_heating / sie, not its reciprocal, to avoid
 * division by zero (or effectively zero).
 *
 * @note q_heating is recomputed here, not read from the diagnostic field.
 **/
template <NiHeatingModel Model>
auto NickelHeatingPackage::energy_timestep(const StageData &stage_data) const
    -> double {
  static constexpr double MAX_DT = std::numeric_limits<double>::max() / 100.0;

  const auto &mesh = stage_data.mesh();

  auto derived = stage_data.get_field("derived");
  auto mass_fractions = stage_data.mass_fractions("evolved");
  const int idx_sie =
      stage_data.var_index("derived", "specific_internal_energy");

  const int nNodes = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const IndexRange qb(nNodes);

  // max_{i,q} q_heating / sie [1 / s]
  double max_rate = 0.0;
  athelas::par_reduce(
      DEFAULT_FLAT_LOOP_PATTERN, "Nickel :: Timestep", DevExecSpace(), ib.s,
      ib.e, qb.s, qb.e,
      KOKKOS_CLASS_LAMBDA(const int i, const int q, double &lmax) {
        const double sie = derived(i, q + 1, idx_sie);
        if (sie <= 0.0) {
          return;
        }

        const double x_ni = mass_fractions(i, q, ind_ni_local_);
        const double x_co = mass_fractions(i, q, ind_co_local_);
        const double f_dep = this->template deposition_function<Model>(i, q);
        const double source = ni_source(x_ni, x_co, f_dep);

        lmax = std::max(lmax, source / sie);
      },
      Kokkos::Max<double>(max_rate));

  return (max_rate > 0.0) ? cfl_ / max_rate : MAX_DT;
}

/**
 * @brief Nickel 56 heating timestep restriction
 *
 * Two independent limits:
 *
 * 1. Decay network: dt <= tau_Ni / 10, a bound on the explicit integration of
 *    the abundance ODEs. This restriction is loose.
 * 2. Deposition: Timestep resitriction based on heating rates.
 **/
auto NickelHeatingPackage::min_timestep(const StageData &stage_data,
                                        const TimeStepInfo & /*dt_info*/) const
    -> double {
  // This is fairly arbitrary.
  static constexpr double DT_DECAY = TAU_NI_ / 10.0;

  const double dt_energy =
      (model_ == NiHeatingModel::Jeffery)
          ? energy_timestep<NiHeatingModel::Jeffery>(stage_data)
          : energy_timestep<NiHeatingModel::FullTrapping>(stage_data);

  return std::min(DT_DECAY, dt_energy);
}

template <NiHeatingModel Model>
void NickelHeatingPackage::fill_diagnostic_heating_rate(
    const StageData &stage_data) const {
  if (!stage_data.has_variable("diagnostics", "specific_nickel_heating_rate")) {
    return;
  }

  auto diagnostics = stage_data.get_field("diagnostics");
  auto mass_fractions = stage_data.mass_fractions("evolved");
  const int idx_heating =
      stage_data.var_index("diagnostics", "specific_nickel_heating_rate");

  const int nNodes = static_cast<int>(mass_fractions.extent(1));
  const IndexRange ib(1, static_cast<int>(mass_fractions.extent(0)) - 2);
  const IndexRange qb(nNodes);

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "NickelHeating :: FillDiagnosticHeatingRate",
      DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
      KOKKOS_CLASS_LAMBDA(const int i, const int q) {
        const double x_ni = mass_fractions(i, q, ind_ni_local_);
        const double x_co = mass_fractions(i, q, ind_co_local_);
        const double f_dep = this->template deposition_function<Model>(i, q);
        diagnostics(i, q + 1, idx_heating) = ni_source(x_ni, x_co, f_dep);
      });
}

void NickelHeatingPackage::fill_derived(StageData &stage_data,
                                        const TimeStepInfo &dt_info) const {
  const auto &mesh = stage_data.mesh();

  if (model_ != NiHeatingModel::Jeffery) {
    fill_diagnostic_heating_rate<NiHeatingModel::FullTrapping>(stage_data);
    return;
  }
  using math::interp::find_closest_cell;
  using math::interp::linterp;
  // TODO(astrobarker): possibly compute r_min_ni here.
  // fill dtau_gamma, tau_gamma
  // I think we assume that tau = 0 at the outer interface, but
  // don't include that point on the array, so start from
  // outermost quadrature point

  auto evolved = stage_data.get_field("evolved");
  // hacky
  // if (stage == -1) {
  //  evolved = stage_data.get_field("evolved");
  //}
  auto derived = stage_data.get_field("derived");
  const int idx_tau = stage_data.var_index("evolved", "specific_volume");

  const auto ye = stage_data.comps()->ye();

  const int nnodes = mesh.n_nodes();
  const int nx = mesh.n_elements();
  static const RadialMeshIndexer grid_indexer(nx, nnodes);
  auto coords = mesh.nodal_grid();
  static const IndexRange ib(mesh.domain<Domain::Interior>());
  static const IndexRange qb(nnodes);

  const int nangles = tau_gamma_.extent(2); // TODO(astrobarker): make runtime!
  const int nr = 8; // TODO(astrobarker): make runtime!
  const double inv_nr = 1.0 / nr;
  const double th_max =
      constants::PI; // Perhaps make this not go into the excised region
  const double th_min = th_max / 4.0;
  const double dtheta = (th_max - th_min) / (nangles);
  const double r_outer = mesh.get_x_r();
  const double r_outer2 = r_outer * r_outer;
  auto centers = mesh.centers();

  const std::size_t scratch_size = 0;
  const int scratch_level = 1;
  athelas::par_for_outer(
      DEFAULT_OUTER_LOOP_PATTERN,
      "NickelHeating :: FillDerived :: OpticalDepth", DevExecSpace(),
      scratch_size, scratch_level, ib.s, ib.e, qb.s, qb.e,
      KOKKOS_CLASS_LAMBDA(athelas::team_mbr_t member, const int i,
                          const int q) {
        const double ri = coords(i, q + 1);
        const double ri2 = ri * ri;

        // TODO(astrobarker) Use team shared memory for tau values
        auto *const taugamma = &tau_gamma_(i, q, 0);

        // Inner parallel loop over angles (thread level parallelism)
        athelas::par_for_inner(
            DEFAULT_INNER_LOOP_PATTERN, member, 0, nangles,
            [&](const int iangle) {
              // Angle-specific calculations here
              const double cos_theta = std::cos(th_min + iangle * dtheta);
              const double two_ri_cos = 2.0 * ri * cos_theta;
              const double rmax =
                  std::sqrt(r_outer2 + ri2 - two_ri_cos * r_outer);
              const double dr = rmax * inv_nr;

              // Compute optical depth for this specific (ix, node, iangle)
              double optical_depth = 0.0;
              for (int l = 0; l < nr; ++l) {
                const double rx = l * dr;
                const double rj = std::sqrt(ri2 + rx * rx + two_ri_cos * rx);
                const int index =
                    std::min(find_closest_cell(centers, rj, nx), nx - 2);
                const double rho_interp =
                    linterp(centers(index), centers(index + 1),
                            1.0 / evolved(index, q, idx_tau),
                            1.0 / evolved(index + 1, q, idx_tau), rj);

                const double ye_interp =
                    linterp(centers(index), centers(index + 1), ye(index, 0),
                            ye(index + 1, nnodes + 1), rj);
                optical_depth += dtau(rho_interp, kappa_gamma(ye_interp), dr);
              }

              taugamma[iangle] = optical_depth;
            });

        member.team_barrier();

        double angle_integrated_tau = 0.0;
        athelas::par_reduce_inner(
            inner_loop_pattern_ttr_tag, member, 0, nangles,
            [=](const int iangle, double &local_sum) {
              const double tau = taugamma[iangle];
              local_sum += jeffery_attenuation(tau) *
                           std::sin(th_min + iangle * dtheta) * dtheta;
            },
            Kokkos::Sum<double>(angle_integrated_tau));
        int_etau_domega_(i, q) = angle_integrated_tau;
      });

  fill_diagnostic_heating_rate<NiHeatingModel::Jeffery>(stage_data);
}

[[nodiscard]] KOKKOS_FUNCTION auto NickelHeatingPackage::name() const noexcept
    -> std::string_view {
  return "NickelHeating";
}

[[nodiscard]] KOKKOS_FUNCTION auto
NickelHeatingPackage::is_active() const noexcept -> bool {
  return active_;
}

KOKKOS_FUNCTION
void NickelHeatingPackage::set_active(const bool active) { active_ = active; }

} // namespace athelas::nickel
