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
  if (model_ == NiHeatingModel::GrayEscape) {
    n_angles_ = pin->param()->get<int>("heating.nickel.n_angles");
    athelas_requires(n_angles_ > 0,
                     "heating.nickel.n_angles must be positive!");
    athelas_requires(pin->param()->get<std::string>("mesh.geometry") ==
                         "spherical",
                     "The gray_escape nickel heating model traces rays "
                     "through spherical shells: it requires "
                     "mesh.geometry = 'spherical'!");
    n_shells_ = pin->param()->get<int>("heating.nickel.n_shells", nx);
    athelas_requires(n_shells_ > 0 && n_shells_ <= nx,
                     "heating.nickel.n_shells must be in [1, mesh.nx]!");

    // Shell s holds the consecutive elements [first(s), first(s + 1)), with
    // the interior elements 1 .. nx divided as evenly as the count allows.
    shell_first_element_ =
        AthelasArray1D<int>("nickel shell first element", n_shells_ + 1);
    auto first_h = Kokkos::create_mirror_view(shell_first_element_);
    for (int s = 0; s <= n_shells_; ++s) {
      first_h(s) = 1 + static_cast<int>((static_cast<long>(s) * nx) /
                                        n_shells_);
    }
    Kokkos::deep_copy(shell_first_element_, first_h);

    element_attenuation_ =
        AthelasArray1D<double>("nickel element attenuation", nx + 2);
    element_volume_ = AthelasArray1D<double>("nickel element volume", nx + 2);
    shell_faces_ = AthelasArray1D<double>("nickel shell faces", n_shells_ + 1);
    shell_attenuation_ =
        AthelasArray1D<double>("nickel shell attenuation", n_shells_);
  }

  escape_probability_ =
      AthelasArray2D<double>("gamma escape probability", nx + 2, nq);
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

  if (model_ == NiHeatingModel::GrayEscape) {
    compute_escape_probability(stage_data);
    ni_update<NiHeatingModel::GrayEscape>(stage_data, comps, mesh, dt_info);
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
 * 2. Deposition: the heating changes the specific internal energy by at
 *    most the fraction cfl_ per step, with the full-trapping heating.
 **/
auto NickelHeatingPackage::min_timestep(const StageData &stage_data,
                                        const TimeStepInfo & /*dt_info*/) const
    -> double {
  // This is fairly arbitrary.
  static constexpr double DT_DECAY = TAU_NI_ / 10.0;

  // The limit uses the full-trapping heating, an upper bound for every model.
  // The step then does not depend on the gray_escape escape probability,
  // which update_explicit computes from the stage states.
  const double dt_energy =
      energy_timestep<NiHeatingModel::FullTrapping>(stage_data);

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
                                        const TimeStepInfo & /*dt_info*/) const {
  if (model_ != NiHeatingModel::GrayEscape) {
    fill_diagnostic_heating_rate<NiHeatingModel::FullTrapping>(stage_data);
    return;
  }
  // update_explicit computes the escape probability from each stage state.
  // Here it is computed only when no value exists yet, as for the initial
  // output. Otherwise the diagnostic heating rate uses the value of the
  // latest stage.
  if (!escape_probability_filled_) {
    compute_escape_probability(stage_data);
  }
  fill_diagnostic_heating_rate<NiHeatingModel::GrayEscape>(stage_data);
}

void NickelHeatingPackage::compute_escape_probability(
    const StageData &stage_data) const {
  const auto &mesh = stage_data.mesh();
  auto evolved = stage_data.get_field("evolved");
  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const auto ye = stage_data.comps()->ye();

  const int nnodes = mesh.n_nodes();
  auto coords = mesh.nodal_grid();
  auto weights = mesh.weights();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const IndexRange qb(nnodes);
  const int n_shells = n_shells_;

  // Each element: the averages of its nodal values, the volume-weighted
  // density and the mass-weighted Y_e (weights w_q r_q^2), and its volume
  // from the current face radii of the Lagrangian mesh.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "NickelHeating :: Escape :: Elements",
      DevExecSpace(), ib.s, ib.e, KOKKOS_CLASS_LAMBDA(const int k) {
        double volume = 0.0;
        double mass = 0.0;
        double electrons = 0.0;
        for (int q = qb.s; q <= qb.e; ++q) {
          const double r = coords(k, q + 1);
          const double dv = weights(q) * r * r;
          const double dm = dv / evolved(k, q, idx_tau);
          volume += dv;
          mass += dm;
          electrons += dm * ye(k, q + 1);
        }
        const double rho = mass / volume;
        element_attenuation_(k) = kappa_gamma(electrons / mass) * rho;
        const double r_in = coords(k, 0);
        const double r_out = coords(k, nnodes + 1);
        element_volume_(k) = (r_out * r_out * r_out) - (r_in * r_in * r_in);
      });

  // Each shell: the volume-weighted attenuation coefficient of its elements,
  // which conserves the integral of kappa_gamma rho over the volume.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "NickelHeating :: Escape :: Shells",
      DevExecSpace(), 0, n_shells - 1, KOKKOS_CLASS_LAMBDA(const int s) {
        const int first = shell_first_element_(s);
        const int last = shell_first_element_(s + 1) - 1;
        double weighted = 0.0;
        double volume = 0.0;
        for (int j = first; j <= last; ++j) {
          weighted += element_attenuation_(j) * element_volume_(j);
          volume += element_volume_(j);
        }

        shell_attenuation_(s) = weighted / volume;
        shell_faces_(s) = coords(first, 0);
        if (s == n_shells - 1) {
          shell_faces_(s + 1) = coords(last, nnodes + 1);
        }
      });

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "NickelHeating :: Escape :: Probability",
      DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
      KOKKOS_CLASS_LAMBDA(const int i, const int q) {
        escape_probability_(i, q) =
            gamma_escape_probability(coords(i, q + 1), n_angles_,
                                     shell_faces_, shell_attenuation_, 0,
                                     n_shells - 1);
      });
  escape_probability_filled_ = true;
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
