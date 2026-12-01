#pragma once

#include <algorithm>
#include <cmath>

#include "Kokkos_Macros.hpp"

#include "basic_types.hpp"
#include "basis/polynomial_basis.hpp"
#include "bc/boundary_conditions_base.hpp"
#include "compdata.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "pgen/problem_in.hpp"
#include "utils/constants.hpp"

namespace athelas::nickel {

namespace pkg_vars {
constexpr int Energy = 0;
constexpr int Nickel = 1;
constexpr int Cobalt = 2;
constexpr int Iron = 3;
} // namespace pkg_vars

using bc::BoundaryConditions;

// FullTrapping: all decay energy is deposited locally.
// GrayEscape: positrons are deposited locally. Gamma rays are deposited
// locally with the fraction 1 - P_esc, from an absorption-only gray opacity
// (Jeffery 1999, Swartz 1995).
enum class NiHeatingModel { FullTrapping, GrayEscape };

inline auto parse_model(const std::string &model) -> NiHeatingModel {
  if (model == "full_trapping") {
    return NiHeatingModel::FullTrapping;
  }
  if (model == "gray_escape") {
    return NiHeatingModel::GrayEscape;
  }
  throw_athelas_error("Unknown nickel heating model '" + model +
                      "'. Options: 'full_trapping', 'gray_escape'.");
}

class NickelHeatingPackage {
 public:
  NickelHeatingPackage(const ProblemIn *pin, const Params *indexer,
                       int n_stages, int nq, bool active = true);

  [[nodiscard]] auto update_explicit(const StageData &stage_data,
                                     const TimeStepInfo &dt_info)
      -> UpdateStatus;

  template <NiHeatingModel Model>
  void ni_update(const StageData &stage_data, atom::CompositionData *comps,
                 const Mesh &mesh, const TimeStepInfo &dt_info) const;

  void apply_delta(AthelasArray3D<double> lhs,
                   const TimeStepInfo &dt_info) const;

  void zero_delta() const noexcept;

  // NOTE: E_LAMBDA_NI etc are energy release per gram per second
  KOKKOS_FORCEINLINE_FUNCTION
  static auto eps_nickel_cobalt(const double x_ni, const double x_co)
      -> double {
    return eps_nickel(x_ni) + eps_cobalt(x_co);
  }

  KOKKOS_FORCEINLINE_FUNCTION
  static auto eps_nickel(const double x_ni) -> double {
    return E_LAMBDA_NI * x_ni;
  }

  KOKKOS_FORCEINLINE_FUNCTION
  static auto eps_cobalt(const double x_co) -> double {
    return E_LAMBDA_CO * x_co;
  }

  /**
   * @brief Nickel 56 heating deposition function.
   * @note The function is templated on the NiHeatingModel which selects
   * the deposition function.
   *
   * TODO(astrobarker): I should rename this.
   */
  template <NiHeatingModel Model>
  [[nodiscard]]
  KOKKOS_INLINE_FUNCTION auto deposition_function(const int i,
                                                  const int q) const -> double {
    using basis::basis_eval;
    if constexpr (Model == NiHeatingModel::FullTrapping) {
      return 1.0;
    } else if constexpr (Model == NiHeatingModel::GrayEscape) {
      return gamma_deposition_fraction(escape_probability_(i, q));
    }
  }

  KOKKOS_INLINE_FUNCTION
  static auto gamma_deposition_fraction(const double escape_probability)
      -> double {
    const double f_dep = 1.0 - escape_probability;
    return std::isfinite(f_dep) ? std::clamp(f_dep, 0.0, 1.0) : 0.0;
  }

  // TODO(astrobarker): use fma?
  KOKKOS_INLINE_FUNCTION
  static auto ni_source(const double x_ni, const double x_co,
                        const double f_dep) -> double {
    return eps_nickel(x_ni) * (F_PE_NI_ + F_GM_NI_ * f_dep) +
           eps_cobalt(x_co) * (F_PE_CO_ + F_GM_CO_ * f_dep);
  }

  [[nodiscard]] auto min_timestep(const StageData &stage_data,
                                  const TimeStepInfo & /*dt_info*/) const
      -> double;

  [[nodiscard]] auto name() const noexcept -> std::string_view;

  [[nodiscard]] auto is_active() const noexcept -> bool;

  void fill_derived(StageData &stage_data, const TimeStepInfo &dt_info) const;

  void set_active(bool active);

 private:
  template <NiHeatingModel Model>
  void fill_diagnostic_heating_rate(const StageData &stage_data) const;

  /// gray_escape: the escape probability at each node
  void compute_escape_probability(const StageData &stage_data) const;

  template <NiHeatingModel Model>
  [[nodiscard]] auto energy_timestep(const StageData &stage_data) const
      -> double;

  bool active_;
  NiHeatingModel model_;
  double cfl_;

  int n_angles_ = 0; // directions of the gray_escape quadrature
  int n_shells_ = 0; // shells of the gray_escape optical depth

  AthelasArray2D<double> escape_probability_; // mean of e^-tau over directions

  // True once escape_probability_ holds a value.
  mutable bool escape_probability_filled_ = false;

  // Each element: its gamma-ray attenuation coefficient kappa_gamma rho and
  // its volume. Shell s merges the elements from shell_first_element_(s) to
  // shell_first_element_(s + 1) - 1, with the volume-weighted coefficient.
  AthelasArray1D<double> element_attenuation_;
  AthelasArray1D<double> element_volume_;
  AthelasArray1D<int> shell_first_element_;

  // Shell faces (current radii) and shell attenuation coefficients.
  AthelasArray1D<double> shell_faces_;
  AthelasArray1D<double> shell_attenuation_;

  AthelasArray4D<double> delta_; // [nstages, nx, nq, nvars]

  // We need to store both composition-local indices and full evolved-state
  // indices for our required species.
  int ind_ni_local_;
  int ind_co_local_;
  int ind_fe_local_;
  int ind_ni_;
  int ind_co_;
  int ind_fe_;

  // constants
  // Decay data: https://www.nndc.bnl.gov/nudat3/
  static constexpr double t_half_ni = 6.075;
  static constexpr double t_half_co = 77.236;
  static constexpr double TAU_NI_ =
      (t_half_ni / std::numbers::ln2) * constants::seconds_to_days; // seconds
  static constexpr double LAMBDA_NI_ = 1.0 / TAU_NI_;
  static constexpr double TAU_CO_ =
      (t_half_co / std::numbers::ln2) * constants::seconds_to_days; // seconds
  static constexpr double LAMBDA_CO_ = 1.0 / TAU_CO_;

  // Mean energy per decay that stays in the gas, MeV, in two parts:
  // - gamma: gamma rays and the 511 keV annihilation photons;
  // - local: positron kinetic energy, Auger and conversion electrons, and
  //   X-rays (6-8 keV), which deposit where they are emitted.
  // Sums of the NuDat3 decay-radiation doses
  // (ENSDF, Nucl. Data Sheets 112, 1513 (2011)).
  static constexpr double Q_GM_NI_MEV_ = 1.717907;
  static constexpr double Q_PE_NI_MEV_ = 0.006656;
  static constexpr double Q_GM_CO_MEV_ = 3.605821;
  static constexpr double Q_PE_CO_MEV_ = 0.126189;
  static constexpr double Q_NI_MEV_ = Q_GM_NI_MEV_ + Q_PE_NI_MEV_;
  static constexpr double Q_CO_MEV_ = Q_GM_CO_MEV_ + Q_PE_CO_MEV_;

  // Atomic masses (AME2020), u.
  static constexpr double M_NI_AMU_ = 55.942128549;
  static constexpr double M_CO_AMU_ = 55.939838798;

  // Fractions of the decay energy in gamma rays (F_GM_*), which the
  // gray_escape model can let escape, and in the local part (F_PE_*), which
  // is always deposited.
  static constexpr double F_GM_NI_ = Q_GM_NI_MEV_ / Q_NI_MEV_;
  static constexpr double F_PE_NI_ = Q_PE_NI_MEV_ / Q_NI_MEV_;
  static constexpr double F_GM_CO_ = Q_GM_CO_MEV_ / Q_CO_MEV_;
  static constexpr double F_PE_CO_ = Q_PE_CO_MEV_ / Q_CO_MEV_;

  // eps_x * lambda_x: the decay energy released per gram of species x per
  // second, erg / g / s.
  static constexpr double E_LAMBDA_NI = LAMBDA_NI_ * Q_NI_MEV_ * 1.0e6 *
                                        constants::ev_to_erg /
                                        (M_NI_AMU_ * constants::amu_to_g);
  static constexpr double E_LAMBDA_CO = LAMBDA_CO_ * Q_CO_MEV_ * 1.0e6 *
                                        constants::ev_to_erg /
                                        (M_CO_AMU_ * constants::amu_to_g);
};

KOKKOS_FORCEINLINE_FUNCTION
auto kappa_gamma(const double ye) -> double {
  static constexpr double KAPPA_COEF_ = 0.06; // Swartz gray opacity coef
  return KAPPA_COEF_ * ye;
}

/**
 * @brief Length of the ray from radius r that lies inside the sphere of
 *        radius r_sphere.
 *
 * The ray leaves r at the angle theta to the outward radial direction, so its
 * impact parameter is b = r sin(theta). Along the ray,
 * r(s)^2 = r^2 + s^2 + 2 r s cos(theta). The ray is inside the sphere for
 * s_- < s < s_+, with s_+- = -r cos(theta) +- sqrt(r_sphere^2 - b^2), and
 * only s >= 0 counts.
 */
KOKKOS_INLINE_FUNCTION
auto chord_length_within(const double r, const double cos_theta,
                         const double b2, const double r_sphere) -> double {
  const double d2 = (r_sphere * r_sphere) - b2;
  if (!(d2 > 0.0)) {
    return 0.0;
  }
  const double root = std::sqrt(d2);
  const double s_plus = (-r * cos_theta) + root;
  const double s_minus = (-r * cos_theta) - root;
  return std::max(0.0, s_plus - std::max(s_minus, 0.0));
}

/**
 * @brief Gray optical depth from radius r along theta to the outer surface.
 *
 * Shell k lies between faces(k) and faces(k + 1), for k = k_lo .. k_hi, and
 * has the attenuation coefficient mu(k). The length of the ray in shell k is
 * the difference of chord_length_within at its two faces, so the sum is
 * exact for a piecewise-constant mu.
 */
template <typename FaceView, typename CoefficientView>
KOKKOS_INLINE_FUNCTION auto
gamma_optical_depth(const double r, const double cos_theta,
                    const FaceView &faces, const CoefficientView &mu,
                    const int k_lo, const int k_hi) -> double {
  const double b2 = std::max((r * r) * (1.0 - (cos_theta * cos_theta)), 0.0);
  double tau = 0.0;
  double inner = chord_length_within(r, cos_theta, b2, faces(k_lo));
  for (int k = k_lo; k <= k_hi; ++k) {
    const double outer = chord_length_within(r, cos_theta, b2, faces(k + 1));
    tau += mu(k) * (outer - inner);
    inner = outer;
  }
  return tau;
}

/**
 * @brief Probability that a gamma ray emitted isotropically at radius r
 *        escapes, (1/4pi) int e^-tau dOmega.
 *
 * The directions are the midpoints of n_angles equal bins in theta on
 * [0, pi], with theta = 0 radially outward, weighted by sin(theta). The
 * weights are normalized by their sum, so a transparent medium gives
 * exactly 1.
 *
 * TODO(astrobarker): Is there a better quadrature?
 */
template <typename FaceView, typename CoefficientView>
KOKKOS_INLINE_FUNCTION auto
gamma_escape_probability(const double r, const int n_angles,
                         const FaceView &faces, const CoefficientView &mu,
                         const int k_lo, const int k_hi) -> double {
  const double dtheta = constants::PI / n_angles;
  double escape = 0.0;
  double weight_sum = 0.0;
  for (int i = 0; i < n_angles; ++i) {
    const double theta = (i + 0.5) * dtheta;
    const double weight = std::sin(theta);
    const double tau =
        gamma_optical_depth(r, std::cos(theta), faces, mu, k_lo, k_hi);
    escape += weight * std::exp(-tau);
    weight_sum += weight;
  }
  return escape / weight_sum;
}

} // namespace athelas::nickel
