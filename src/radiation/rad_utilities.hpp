#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numbers>
#include <tuple>

#include "Kokkos_Macros.hpp"
#include "basic_types.hpp"
#include "bc/boundary_conditions_base.hpp"
#include "eos/eos_variant.hpp"
#include "geometry/mesh.hpp"
#include "math/difference.hpp"
#include "math/utils.hpp"
#include "opacity/opac_variant.hpp"
#include "utils/error.hpp"

// Notation. E and F are the volumetric radiation energy density and flux, and
// P = chi(f) E is the M1 radiation pressure. v is the fluid velocity. vstar is
// the face (mesh) velocity; formulas write it as w.

namespace athelas::radiation {

// Volumetric radiation moments (E, F) at one point, for example one side of a
// face.
struct RadState {
  double E;
  double F;
};

struct RadNumericalFlux {
  double e;
  double f;
};

struct EquilibriumWavespeed {
  double speed;
  double d_speed_dalpha;
  double d_speed_dv_left;
  double d_speed_dv_right;
  // At fixed alpha. The caller adds d_speed_dalpha d alpha / d vstar.
  double d_speed_dvstar;
};

struct RadiationWavespeed {
  double speed;
  double d_speed_dE_left;
  double d_speed_dF_left;
  double d_speed_dE_right;
  double d_speed_dF_right;
  double d_speed_dvstar;
};

struct RadNumericalFluxJacobian {
  // First index: flux component (E, F). Second index: state component (E, F).
  double left[2][2];
  double right[2][2];
  // Derivative of each flux component with respect to the face velocity.
  double d_vstar[2];
  RadiationWavespeed wavespeed;
};

/**
 * @brief Boundary state of the characteristic Marshak flux.
 *
 * The boundary is an isotropic bath of energy density E_inc. The boundary
 * state U_b = (E_b, F_b) is found from the characteristics of the isotropic
 * state (chi = 1/3, wave speeds +/- a with a = c / sqrt(3), eigenvectors
 * r = (1, +/- a)):
 *   - The wave that leaves the domain keeps its amplitude in the interior
 *     trace U = (E, F): w_out = (a E + n F) / (2 a).
 *   - The amplitude w_in of the wave that enters is set by the Marshak
 *     condition on U_b. The incoming partial flux equals that of the bath:
 *       c E_b / 4 - n F_b / 2 = c E_inc / 4.
 * n is the outward normal.
 * In the diffusion limit the interior trace then satisfies the
 * Marshak condition F = -n (c / 2)(E_inc - E). The trace is then the boundary
 * state, and the discrete solution has no boundary layer.
 *
 * @note The split uses the bath characteristics, not those of the trace. The
 *       M1 eigenvectors of the trace become parallel as |f| -> 1, which is the
 *       state of the beam that enters a cold medium. A split about the trace
 *       then has an unbounded condition number.
 * @note The condition uses the P1 partial flux. Into a cold medium the net
 *       inflow is a c E_inc / (c + 2 a) ~= 0.268 c E_inc, not the exact
 *       c E_inc / 4 of transport.
 */
struct MarshakBoundaryState {
  RadState state;
  double dE_dE;
  double dE_dF;
  double dF_dE;
  double dF_dF;
};

/**
 * @brief AP damping factor beta = 1 / (1 + C tau) for the LLF jump term.
 *
 * The jump term beta * alpha * (E_L - E_R) / 2 is a Laplacian with numerical
 * diffusivity D_num = beta alpha h / 2. In the thick limit the M1 wavespeed is
 * alpha -> c / sqrt(3) and tau = sigma_tr h, so with D = c / (3 sigma_tr),
 *
 *   D_num / D = sqrt(3) beta tau / 2,   and for beta -> 1 / (C tau),
 *   D_num / D = sqrt(3) / (2 C).
 *
 * One coefficient therefore sets two things at once, and they trade off:
 *   - accuracy: the thick-limit diffusivity is (1 + sqrt(3) / (2 C)) D, so a
 *     large C is wanted. C = 3 gives 29% excess diffusion.
 *   - odd-even damping: the LLF term *is* a diffusion operator, so it damps
 *     any mode, the grid-scale mode included, at exactly D_num / D times the
 *     rate a consistent discretization of D would give. C = 3 therefore damps
 *     the checkerboard at 29% of the consistent rate, and C = sqrt(3) / 2 at
 *     100% of it but with twice the physical diffusivity.
 * No value of C makes both small.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto ap_dissipation_factor(const double tau, const double coefficient = 1.0)
    -> double {
  assert(tau >= 0.0 && "ap_dissipation_factor: optical depth must be >= 0!");
  assert(coefficient >= 0.0 &&
         "ap_dissipation_factor: coefficient must be >= 0!");
  return 1.0 / (1.0 + coefficient * tau);
}

/**
 * @brief The extinction coefficient sigma = kappa_R rho (1 / cm) at a point,
 *        evaluated live from the opacity.
 */
template <typename Opacity>
KOKKOS_FORCEINLINE_FUNCTION auto
transport_extinction(const Opacity &opac, const AthelasArray3D<double> derived,
                     const AthelasArray3D<double> bulk,
                     const bool composition_enabled, const int idx_tgas,
                     const int cell, const int node, const double rho)
    -> double {
  const double T = derived(cell, node, idx_tgas);
  double X = 0.0;
  double Z = 0.0;
  if (composition_enabled) {
    X = bulk(cell, node, 0);
    Z = bulk(cell, node, 2);
  }
  eos::EOSLambda lambda;
  lambda.data[eos::EOS_LAMBDA_TEMPERATURE] = T;
  const double kappa_R = opac.rosseland_mean(rho, T, X, Z, lambda.ptr());
  return kappa_R * rho;
}

/**
 * @brief The optical depth sigma dr that one cell side of a face contributes
 *        to the AP LLF dissipation factor.
 * @note See transport_extinction for `node`.
 */
template <typename Opacity>
KOKKOS_FORCEINLINE_FUNCTION auto
cell_optical_depth(const Opacity &opac, const AthelasArray3D<double> derived,
                   const AthelasArray3D<double> bulk,
                   const bool composition_enabled, const int idx_tgas,
                   const int cell, const int node, const double rho,
                   const double dr) -> double {
  return transport_extinction(opac, derived, bulk, composition_enabled,
                              idx_tgas, cell, node, rho) *
         dr;
}

/**
 * @brief Combine left/right cell-side optical depths into a single face value
 *        for the AP LLF dissipation factor.
 * TODO(astrobarker): try a harmonic mean of the two sides here; it may behave
 * better than this arithmetic mean across sharp opacity jumps (e.g.
 * composition boundaries).
 */
KOKKOS_FORCEINLINE_FUNCTION
auto face_optical_depth(const double tau_left, const double tau_right)
    -> double {
  return 0.5 * (tau_left + tau_right);
}

/**
 * @brief Radiation energy density from temperature
 */
KOKKOS_FORCEINLINE_FUNCTION
auto rad_energy(const double T) -> double {
  return constants::a * T * T * T * T;
}

/**
 * @brief radiation flux factor
 **/
KOKKOS_FORCEINLINE_FUNCTION
auto flux_factor(const double E, const double F) -> double {
  assert(E > 0.0 &&
         "Radiation :: flux_factor :: non positive definite energy density.");
  return std::clamp(std::abs(F) / (constants::c_cgs * E), 0.0, 1.0);
}

/**
 * @brief Norm reduced flux |F| / (c E), not clamped.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto closure_flux_factor(const double E, const double F) -> double {
  assert(E > 0.0 &&
         "Radiation :: closure_flux_factor :: non positive definite energy "
         "density.");
  return std::abs(F) / (constants::c_cgs * E);
}

/**
 * @brief Physical M1 flux through a face that moves at vstar,
 *        (F - w E, c^2 P - w F).
 */
KOKKOS_INLINE_FUNCTION
auto flux_rad(const double E, const double F, const double P,
              const double vstar) -> RadNumericalFlux {
  return {.e = F - E * vstar,
          .f = constants::c_cgs * constants::c_cgs * P - F * vstar};
}

/**
 * @brief Comoving-frame (nonequilibrium) radiation energy flux to O(v/c),
 *        F_0 = F - E v - P v.
 * @note This is the piece the hybrid operator fades out in thick regions; in
 *       the diffusion limit F_0 -> -D grad E, which the SIPG operator supplies
 *       instead. `v` is the *fluid* velocity, not the mesh velocity.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto comoving_flux_f0(const double E, const double F, const double P,
                      const double v) -> double {
  return F - (E + P) * v;
}

/**
 * @brief Equilibrium (trapped-radiation) ALE energy flux,
 *        G_eq = (v - w) E + P v.
 * @note Never blended away: it carries the
 *       O(v/c) advection and work of radiation trapped in the moving fluid.
 *       For an exactly Lagrangian mesh w = v and this reduces to P v.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto equilibrium_flux_rad(const double E, const double P, const double v,
                          const double vstar) -> double {
  return (v - vstar) * E + P * v;
}

/**
 * @brief Eddington factor of the Levermore (1984) M1 closure,
 *        chi(f) = (3 + 4 f^2) / (5 + 2 sqrt(4 - 3 f^2)) for f <= 1.
 *
 * For f > 1 the closure continues on its tangent at
 * f = 1, chi(f) = 2 f - 1 (chi(1) = 1, chi'(1) = 2). Then
 * P = chi E = 2 |F| / c - E, the tangent plane of P at the cone, and P, dP/dE
 * and dP/dF are continuous across the cone. This form keeps it smooth across
 * the cone for, e.g., a Newton iteration.
 * @param f Flux factor |F| / (c E) (closure_flux_factor).
 */
KOKKOS_INLINE_FUNCTION
auto eddington_factor(const double f) -> double {
  if (f > 1.0) {
    return 2.0 * f - 1.0;
  }
  const double f2 = f * f;
  return (3.0 + 4.0 * f2) / (5.0 + 2.0 * std::sqrt(4.0 - 3.0 * f2));
}

/**
 * @brief d(chi)/df of the closure: 2 f / sqrt(4 - 3 f^2) for f <= 1, and 2
 *        on the tangent continuation for f > 1 (see eddington_factor).
 */
KOKKOS_INLINE_FUNCTION
auto eddington_factor_prime(const double f) -> double {
  if (f > 1.0) {
    return 2.0;
  }
  return 2.0 * f / std::sqrt(4.0 - 3.0 * f * f);
}

/**
 * @brief d(chi)/df of the closure at the state (E, F), for Jacobians.
 * With f = closure_flux_factor(E, F): dP/dE = chi - f chi' and
 * dP/dF = chi' sgn(F) / c. Outside the cone these are -1 and 2 sgn(F) / c,
 * the values at the cone.
 */
KOKKOS_INLINE_FUNCTION
auto closure_chi_prime(const double E, const double F) -> double {
  return eddington_factor_prime(closure_flux_factor(E, F));
}

/**
 * @brief M1 radiation pressure P = chi(f) E (see eddington_factor).
 * @note E and F are volumetric.
 * TODO(astrobarker): It would be nice to make this easier to modify
 * Perhaps CRTP model
 */
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto compute_closure(const double E,
                                                          const double F)
    -> double {
  assert(E > 0.0 &&
         "Radiation :: compute_closure(radial) :: Non positive definite "
         "radiation energy density.");
  const double f = closure_flux_factor(E, F);
  const double chi = eddington_factor(f);
  return chi * E;
}

/**
 * @struct TrappedRadiation
 * @brief The radiation pressure and its trapping weight at one point.
 */
struct TrappedRadiation {
  double pressure; // P_rad from the M1 closure
  double weight; // w = 1 - min(1, |F| / (c E)): 1 trapped, 0 free streaming
};

/**
 * @brief Radiation that moves with the gas, from the radiation energy density
 *        E and flux F at a point.
 *
 * Where the radiation is trapped (optically thick, |F| << c E) it moves with
 * the gas: its pressure gradient accelerates the gas like a gas pressure, and
 * turbulent eddies carry its energy. The weight w = 1 - min(1, |F| / (c E))
 * turns this off where the radiation streams freely.
 */
KOKKOS_INLINE_FUNCTION
auto trapped_radiation(const double E, const double F) -> TrappedRadiation {
  assert(E > 0.0 && "trapped_radiation: E must be positive.");
  const double f = closure_flux_factor(E, F);
  return {.pressure = compute_closure(E, F),
          .weight = 1.0 - (f < 1.0 ? f : 1.0)};
}

/**
 * @brief Sound speed of gas and trapped radiation:
 *        c_eff^2 = c_s^2 + w (4/3) P_rad / rho.
 */
KOKKOS_INLINE_FUNCTION
auto effective_sound_speed(const double cs, const double rho,
                           const TrappedRadiation &trapped) -> double {
  return Kokkos::sqrt((cs * cs) +
                      (trapped.weight * (4.0 / 3.0) * trapped.pressure / rho));
}

/**
 * @brief Dissipation speed a_eq of the asymptotic advective energy branch,
 *        and its derivatives.
 *
 * The hybrid energy flux blends two consistent ALE fluxes, and each needs its
 * own numerical dissipation. The M1 branch uses alpha ~ c. The asymptotic
 * branch transports G_eq = (v - w) E + P v. Once F_0 is faded out, this row
 * has no c-speed wave, so the branch is upwinded at the characteristic speed
 * of G_eq:
 *
 *   dG_eq/dE = (v - w) + v (chi - f chi').
 *
 * This is the Lax-Friedrichs speed of the scalar law for E with the fluid
 * velocity held fixed. It is not a physical signal speed: trapped radiation
 * moves at v, and the extra v chi comes from the P v (enthalpy) part of the
 * lab-frame flux.
 *
 * The function is only used where theta_f > 0, where the radiation is close
 * to isotropic. Thus the closure is set to its thick-limit value chi = 1/3,
 * chi' = 0. Taking the general form of chi makes this depend on E and F
 * and adds nonlinearity into the Newton Raphson.
 * The velocity is the mean of the fluid-velocity traces v_L and v_R
 * on the two sides of the face (not the mesh velocity w):
 *
 *   a_eq = |(v_f - w) + v_f / 3|,   v_f = (v_L + v_R) / 2.
 *
 * TODO(astrobarker): Remove assumption of isotropy?
 *
 * The usual LLF speed is max(|4 v_L / 3 - w|, |4 v_R / 3 - w|). The mean is
 * smaller at a velocity jump, and it is zero for v_L = -v_R at w = 0. The mean
 * is used because it is smooth and symmetric in v_L and v_R: its only kink is
 * at a_eq = 0. Where theta_f > 0 the SIPG penalty also damps [[E]], so the
 * stability of this regime does not depend on a_eq alone.
 * TODO(astrobarker): Explore effects of v_f choice (vstar vs max vs avg).
 *
 * The v_f / 3 part depends on the frame: under a uniform boost a P0 cell gets
 * the extra diffusivity a_eq h / 2 (see the warning below and
 * test_rad_dynamic_diffusion_hybrid). The relative speed |v_f - w| alone
 * removes that, but it was tested and rejected: P1 then converges at first
 * order on the radiation smooth-flow test (test_rad_smooth_flow), with errors
 * 3 to 11 times larger.
 *
 * @warning At p = 0 the jump is O(h). The branch then adds the first-order
 *          diffusivity a_eq h / 2, and D_num / D = (v / c) (tau_K / 2), which
 *          grows with element optical depth.
 *
 * With smoothing s > 0 the speed is sqrt(x^2 + s^2) in place of |x|, for x
 * the characteristic speed above. The kink of |x| at x = 0 is then smooth.
 * The smoothed speed is at least s, so it adds at most the dissipation
 * s [[E]] / 2 on the jump.
 *
 * The derivatives are with respect to alpha, to each velocity trace, and to
 * vstar at fixed alpha.
 * sgn(0) = 0 gives the zero subgradient of |x| at a stagnation point.
 * At the min() tie, the two gradients are averaged. The average is a Clarke
 * generalized derivative.
 */
KOKKOS_INLINE_FUNCTION
auto equilibrium_wavespeed_with_derivatives(
    const double alpha, const double v_left, const double v_right,
    const double vstar, const double smoothing = 0.0) -> EquilibriumWavespeed {
  constexpr double CHI_THICK = 1.0 / 3.0;
  const double v_f = 0.5 * (v_left + v_right);
  const double characteristic = (v_f - vstar) + (v_f * CHI_THICK);
  const bool smooth = smoothing > 0.0;
  const double raw_speed = smooth
                               ? std::sqrt((characteristic * characteristic) +
                                           (smoothing * smoothing))
                               : std::abs(characteristic);
  const double speed = std::fmin(alpha, raw_speed);

  // Gradients (d/dv, d/dalpha). v_f is the mean of the two traces, so d/dv is
  // the derivative with respect to either trace.
  const double d_raw_dx =
      smooth ? characteristic / raw_speed : math::utils::sgn(characteristic);
  const double d_raw_dv = 0.5 * (1.0 + CHI_THICK) * d_raw_dx;
  double d_speed_dv = d_raw_dv;
  double d_speed_dvstar = -d_raw_dx;
  double d_speed_dalpha = 0.0;
  if (alpha < raw_speed) {
    d_speed_dv = 0.0;
    d_speed_dvstar = 0.0;
    d_speed_dalpha = 1.0;
  } else if (alpha == raw_speed) {
    d_speed_dv = 0.5 * d_raw_dv;
    d_speed_dvstar = -0.5 * d_raw_dx;
    d_speed_dalpha = 0.5;
  }

  return {.speed = speed,
          .d_speed_dalpha = d_speed_dalpha,
          .d_speed_dv_left = d_speed_dv,
          .d_speed_dv_right = d_speed_dv,
          .d_speed_dvstar = d_speed_dvstar};
}

KOKKOS_FORCEINLINE_FUNCTION
auto equilibrium_wavespeed(const double alpha, const double v_left,
                           const double v_right, const double vstar,
                           const double smoothing = 0.0) -> double {
  return equilibrium_wavespeed_with_derivatives(alpha, v_left, v_right, vstar,
                                                smoothing)
      .speed;
}

struct HybridEnergyFluxJacobian {
  double d_E;
  double d_F;
  double d_v;
};

/**
 * @brief Derivatives of the hybrid ALE energy flux
 *        G = G_eq + (1 - theta) F_0 = -w E + (1 - theta) F + theta (E + P) v
 *        with respect to the volumetric E and F and the fluid velocity v.
 * @note theta = 0 gives the M1 energy flux F - w E. The jump (dissipation)
 *       term of a numerical flux is not included.
 */
KOKKOS_INLINE_FUNCTION
auto hybrid_energy_flux_jacobian(const double E, const double F, const double v,
                                 const double vstar, const double theta)
    -> HybridEnergyFluxJacobian {
  constexpr double inv_c = 1.0 / constants::c_cgs;
  const double f = closure_flux_factor(E, F);
  const double chi = eddington_factor(f);
  const double chi_prime = closure_chi_prime(E, F);
  const double dP_dE = chi - f * chi_prime;
  const double dP_dF = chi_prime * math::utils::sgn(F) * inv_c;
  return {.d_E = -vstar + theta * v * (1.0 + dP_dE),
          .d_F = (1.0 - theta) + theta * v * dP_dF,
          .d_v = theta * (E + chi * E)};
}

/**
 * @struct RadPerpendicularPressure
 * @brief Radiation pressure perpendicular to the radial direction,
 *        P_perp = (E - P) / 2, and its derivatives with respect to the
 *        volumetric E and F. Used in the geometric source.
 */
struct RadPerpendicularPressure {
  double pressure;
  double d_pressure_dE;
  double d_pressure_dF;
};

[[nodiscard]] KOKKOS_INLINE_FUNCTION auto
p_rad_perp_with_derivatives(const double E, const double F)
    -> RadPerpendicularPressure {
  assert(E > 0.0 &&
         "Radiation :: p_rad_perp_with_derivatives :: Non positive definite "
         "radiation energy density.");
  const double f = closure_flux_factor(E, F);
  const double chi = eddington_factor(f);
  const double chi_prime = closure_chi_prime(E, F);
  return {
      .pressure = 0.5 * E * (1.0 - chi),
      .d_pressure_dE = 0.5 * (1.0 - chi + f * chi_prime),
      .d_pressure_dF =
          -0.5 * chi_prime * math::utils::sgn(F) / constants::c_cgs,
  };
}

/**
 * @brief P_perp = (E - P) / 2.
 */
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto p_rad_perp(const double E,
                                                     const double F) -> double {
  const double chi = eddington_factor(closure_flux_factor(E, F));
  return 0.5 * E * (1.0 - chi);
}

/**
 * @brief LLF (Rusanov) flux of one conserved component,
 *        (f_L + f_R) / 2 + beta alpha (u_L - u_R) / 2.
 * @param alpha Shared wavespeed of the face.
 * @param beta AP damping factor of the jump term, in [0, 1].
 */
KOKKOS_FORCEINLINE_FUNCTION
auto llf_flux(const double u_left, const double f_left, const double u_right,
              const double f_right, const double alpha, const double beta = 1.0)
    -> double {
  assert(beta >= 0.0 && beta <= 1.0 &&
         "llf_flux: AP dissipation factor must be in [0, 1]!");
  return 0.5 * std::fma(beta * alpha, (u_left - u_right), (f_right + f_left));
}

struct RadiationEigenvalue {
  double value;
  double d_value_d_reduced_flux;
};

/**
 * @brief Eigenvalue of the 1D M1 system with the Levermore closure, and its
 *        derivative with respect to the reduced flux r = F / (c E).
 *
 * The flux Jacobian d(F, c^2 P)/d(E, F) has the eigenvalues
 *
 *   lambda_pm = (c / 2) (chi_r pm sqrt(chi_r^2 + 4 (chi - r chi_r))),
 *
 * with chi_r = d(chi)/dr (Audit et al. 2002). For the Levermore closure, let
 * s = sqrt(4 - 3 r^2). Then chi = (5 - 2 s) / 3, chi_r = 2 r / s, and the
 * discriminant is the exact square (16 / 3) (1 - 1 / s)^2. Thus
 *
 *   lambda_pm       = c (r pm (2 / sqrt(3)) (s - 1)) / s,
 *   d(lambda_pm)/dr = c (4 -+ 2 sqrt(3) r) / s^3.
 *
 * Use this form, not the general one. As |r| -> 1 the two eigenvalues meet at
 * c sgn(r), and the general discriminant cancels to zero in floating point:
 * at |r| = 1 - 1e-9 it loses all digits. The closed form has no cancellation.
 *
 * Limits: lambda_pm(0) = pm c / sqrt(3), lambda_pm(0)' = c / 2, and at r = 1,
 * lambda_pm = c and lambda_pm' = (4 -+ 2 sqrt(3)) c.
 *
 * @param reduced_flux Signed r = F / (c E). It is clamped to [-1, 1].
 *        For |r| >= 1 the value is c sgn(r) and the derivative is zero:
 *        both eigenvalues of the continued closure (eddington_factor) are
 *        c sgn(r) there.
 * @param sign +1 for lambda_+, -1 for lambda_-.
 */
KOKKOS_INLINE_FUNCTION
auto rad_eigenvalue_with_derivative(const double reduced_flux, const int sign)
    -> RadiationEigenvalue {
  constexpr double c = constants::c_cgs;
  constexpr double two_over_sqrt3 = 2.0 / std::numbers::sqrt3;
  constexpr double two_sqrt3 = 2.0 * std::numbers::sqrt3;

  // s >= 1 on the clamped interval, so no guard is needed.
  const double r = std::clamp(reduced_flux, -1.0, 1.0);
  const double s = std::sqrt(4.0 - 3.0 * r * r);
  const double inv_s = 1.0 / s;
  const double value = c * (r + sign * two_over_sqrt3 * (s - 1.0)) * inv_s;
  const double derivative =
      std::abs(reduced_flux) < 1.0
          ? c * (4.0 - sign * two_sqrt3 * r) * inv_s * inv_s * inv_s
          : 0.0;
  return {.value = value, .d_value_d_reduced_flux = derivative};
}

/**
 * @brief M1 eigenvalue lambda_pm of the Levermore closure.
 * @see rad_eigenvalue_with_derivative
 */
KOKKOS_INLINE_FUNCTION
auto rad_eigenvalue(const double reduced_flux, const int sign) -> double {
  return rad_eigenvalue_with_derivative(reduced_flux, sign).value;
}

/**
 * @brief Radiation LLF wavespeed and its state derivatives.
 *
 * alpha is the maximum absolute ALE eigenvalue from both states. Away from a
 * branch change, this routine differentiates the active branch. At a tie, it
 * averages the tied gradients. The average is a bounded Clarke derivative and
 * is symmetric under exchange of the left and right states.
 */
KOKKOS_INLINE_FUNCTION
auto rad_wavespeed_with_derivatives(const double E_L, const double E_R,
                                    const double F_L, const double F_R,
                                    const double vstar) -> RadiationWavespeed {
  constexpr double c = constants::c_cgs;

  const double r_l = F_L / (c * E_L);
  const double r_r = F_R / (c * E_R);
  const auto lambda_lp = rad_eigenvalue_with_derivative(r_l, +1);
  const auto lambda_lm = rad_eigenvalue_with_derivative(r_l, -1);
  const auto lambda_rp = rad_eigenvalue_with_derivative(r_r, +1);
  const auto lambda_rm = rad_eigenvalue_with_derivative(r_r, -1);

  const double candidate_lp = std::abs(lambda_lp.value - vstar);
  const double candidate_lm = std::abs(lambda_lm.value - vstar);
  const double candidate_rp = std::abs(lambda_rp.value - vstar);
  const double candidate_rm = std::abs(lambda_rm.value - vstar);
  const double alpha =
      std::max({candidate_lp, candidate_lm, candidate_rp, candidate_rm});

  // Include roundoff-level ties. Exact ties are common for equal face states.
  // alpha is of order c: it lies between about c / sqrt(3) - |w| and c + |w|.
  const double tie_tolerance = 1.0e-14 * c;
  double d_alpha_dr_l = 0.0;
  double d_alpha_dr_r = 0.0;
  double d_alpha_dvstar = 0.0;
  int tied = 0;
  if (std::abs(candidate_lp - alpha) <= tie_tolerance) {
    const double sign = math::utils::sgn(lambda_lp.value - vstar);
    d_alpha_dr_l += sign * lambda_lp.d_value_d_reduced_flux;
    d_alpha_dvstar -= sign;
    ++tied;
  }
  if (std::abs(candidate_lm - alpha) <= tie_tolerance) {
    const double sign = math::utils::sgn(lambda_lm.value - vstar);
    d_alpha_dr_l += sign * lambda_lm.d_value_d_reduced_flux;
    d_alpha_dvstar -= sign;
    ++tied;
  }
  if (std::abs(candidate_rp - alpha) <= tie_tolerance) {
    const double sign = math::utils::sgn(lambda_rp.value - vstar);
    d_alpha_dr_r += sign * lambda_rp.d_value_d_reduced_flux;
    d_alpha_dvstar -= sign;
    ++tied;
  }
  if (std::abs(candidate_rm - alpha) <= tie_tolerance) {
    const double sign = math::utils::sgn(lambda_rm.value - vstar);
    d_alpha_dr_r += sign * lambda_rm.d_value_d_reduced_flux;
    d_alpha_dvstar -= sign;
    ++tied;
  }
  const double inverse_tied = 1.0 / static_cast<double>(tied);
  d_alpha_dr_l *= inverse_tied;
  d_alpha_dr_r *= inverse_tied;
  d_alpha_dvstar *= inverse_tied;

  return {
      .speed = alpha,
      .d_speed_dE_left = -d_alpha_dr_l * r_l / E_L,
      .d_speed_dF_left = d_alpha_dr_l / (c * E_L),
      .d_speed_dE_right = -d_alpha_dr_r * r_r / E_R,
      .d_speed_dF_right = d_alpha_dr_r / (c * E_R),
      .d_speed_dvstar = d_alpha_dvstar,
  };
}

/**
 * @brief Radiation wavespeed
 * @note See Audit et al 2002
 */
KOKKOS_INLINE_FUNCTION
auto rad_wavespeed(const double E_L, const double E_R, const double F_L,
                   const double F_R, const double vstar) -> double {
  return rad_wavespeed_with_derivatives(E_L, E_R, F_L, F_R, vstar).speed;
}

/**
 * @brief Characteristic free-streaming (vacuum) boundary flux.
 *
 * The interior trace U = (E, F) is split into the two M1 waves of the trace,
 * U = w_m r_m + w_p r_p with r_k = (1, s_k) and s_k the eigenvalues. The M1
 * flux is homogeneous of degree one, so the flux of U is exactly
 * sum_k (s_k - w) w_k r_k. The flux keeps the waves that leave the domain and
 * drops the waves that enter: no radiation comes in. If both waves leave, it
 * is the full interior flux. If both enter, it is zero.
 */
KOKKOS_INLINE_FUNCTION
auto free_streaming_boundary_flux_rad(const Boundary side, const double E,
                                      const double F, const double vstar)
    -> RadNumericalFlux {
  constexpr double c = constants::c_cgs;
  const double chi = eddington_factor(closure_flux_factor(E, F));
  const double reduced_flux = math::utils::sgn(F) * flux_factor(E, F);
  const double lambda_m = rad_eigenvalue(reduced_flux, -1) - vstar;
  const double lambda_p = rad_eigenvalue(reduced_flux, +1) - vstar;

  const bool use_m =
      (side == Boundary::Interior) ? (lambda_m < 0.0) : (lambda_m > 0.0);
  const bool use_p =
      (side == Boundary::Interior) ? (lambda_p < 0.0) : (lambda_p > 0.0);

  if (use_m && use_p) {
    return flux_rad(E, F, chi * E, vstar);
  }

  if (!use_m && !use_p) {
    return {.e = 0.0, .f = 0.0};
  }

  const double s_m = lambda_m + vstar;
  const double s_p = lambda_p + vstar;
  const double denom = s_p - s_m;
  if (std::abs(denom) <= 1.0e-14 * c) {
    return flux_rad(E, F, chi * E, vstar);
  }

  const double w_m = (s_p * E - F) / denom;
  const double w_p = (F - s_m * E) / denom;

  double flux_e = 0.0;
  double flux_f = 0.0;
  if (use_m) {
    flux_e += lambda_m * w_m;
    flux_f += lambda_m * w_m * s_m;
  }

  if (use_p) {
    flux_e += lambda_p * w_p;
    flux_f += lambda_p * w_p * s_p;
  }

  return {.e = flux_e, .f = flux_f};
}

KOKKOS_INLINE_FUNCTION
auto marshak_boundary_state(const Boundary side, const double E, const double F,
                            const double e_inc) -> MarshakBoundaryState {
  constexpr double c = constants::c_cgs;
  constexpr double a = c / std::numbers::sqrt3;
  // w_in = (c E_inc / 4 - k_out w_out) / k_in from the Marshak condition with
  // E_b = w_in + w_out and F_b = n a (w_out - w_in).
  constexpr double k_in = 0.25 * c + 0.5 * a;
  constexpr double k_out = 0.25 * c - 0.5 * a;
  constexpr double ratio = k_out / k_in;
  const double n = (side == Boundary::Interior) ? -1.0 : 1.0;

  // Outgoing wave: speed n a, eigenvector (1, n a).
  const double w_out = 0.5 * (E + n * F / a);
  // Incoming wave: speed -n a.
  const double w_in = (0.25 * c * e_inc - k_out * w_out) / k_in;

  // dw_out/dE = 1 / 2 and dw_out/dF = n / (2 a). w_in depends on U only
  // through -ratio * w_out.
  return {.state = {.E = w_in + w_out, .F = n * a * (w_out - w_in)},
          .dE_dE = 0.5 * (1.0 - ratio),
          .dE_dF = 0.5 * (1.0 - ratio) * n / a,
          .dF_dE = 0.5 * (1.0 + ratio) * n * a,
          .dF_dF = 0.5 * (1.0 + ratio)};
}

/**
 * @brief Characteristic Marshak boundary flux: the M1 flux of the boundary
 *        state of marshak_boundary_state.
 */
KOKKOS_INLINE_FUNCTION
auto marshak_boundary_flux_rad(const Boundary side, const double E,
                               const double F, const double vstar,
                               const double e_inc) -> RadNumericalFlux {
  const auto [E_b, F_b] = marshak_boundary_state(side, E, F, e_inc).state;
  return flux_rad(E_b, F_b, compute_closure(E_b, F_b), vstar);
}

/**
 * @brief Jacobian of marshak_boundary_flux_rad (component flux_index) with
 *        respect to the interior trace (var_index: 0 = E, 1 = F).
 *
 * The flux is (F_b - w E_b, c^2 P(U_b) - w F_b), and U_b = M U + b with a
 * constant M. The chain rule gives dflux/dU = (dflux/dU_b) M. The result is
 * with respect to the volumetric variable. The caller scales it by rho.
 */
KOKKOS_INLINE_FUNCTION
auto marshak_boundary_flux_jacobian(const Boundary side,
                                    const RadState &interior,
                                    const double vstar, const double e_inc,
                                    const int flux_index, const int var_index)
    -> double {
  constexpr double c2 = constants::c_cgs * constants::c_cgs;
  const auto boundary =
      marshak_boundary_state(side, interior.E, interior.F, e_inc);
  const auto [E_b, F_b] = boundary.state;
  const double dEb = var_index == 0 ? boundary.dE_dE : boundary.dE_dF;
  const double dFb = var_index == 0 ? boundary.dF_dE : boundary.dF_dF;
  if (flux_index == 0) {
    return dFb - vstar * dEb;
  }

  const double f = closure_flux_factor(E_b, F_b);
  const double chi_prime = closure_chi_prime(E_b, F_b);
  const double dP_dE = eddington_factor(f) - f * chi_prime;
  const double dP_dF = chi_prime * math::utils::sgn(F_b) / constants::c_cgs;

  return c2 * (dP_dE * dEb + dP_dF * dFb) - vstar * dFb;
}

KOKKOS_INLINE_FUNCTION
auto numerical_flux_llf_rad(const RadState &left, const RadState &right,
                            const double vstar, const double beta = 1.0)
    -> RadNumericalFlux {
  constexpr double c2 = constants::c_cgs * constants::c_cgs;
  const double P_L = compute_closure(left.E, left.F);
  const double P_R = compute_closure(right.E, right.F);
  const double alpha = rad_wavespeed(left.E, right.E, left.F, right.F, vstar);

  return {.e = llf_flux(left.E, left.F - vstar * left.E, right.E,
                        right.F - vstar * right.E, alpha, beta),
          .f = llf_flux(left.F, c2 * P_L - vstar * left.F, right.F,
                        c2 * P_R - vstar * right.F, alpha, beta)};
}

/**
 * @brief Energy flux of the hybrid operator at an interior face.
 *
 * The flux is
 *   {G_eq} + (1 - theta) {F_0}
 *       + ((1 - theta) a + theta a_eq) (E_L - E_R) / 2,
 * with {X} the average of the two sides. Each branch is upwinded at its own
 * characteristic speed. The M1 branch keeps the M1 wavespeed a ~ c. The
 * equilibrium branch carries no c-speed wave once F_0 is faded out, so it uses
 * the material speed a_eq of G_eq.
 *
 * The flux is evaluated directly. In the thick limit theta rounds to one, and
 * subtracting the nonequilibrium content from the LLF flux would cancel two
 * O(c (E_L - E_R)) jump terms to keep the much smaller equilibrium and
 * diffusive fluxes. At theta = 0 it is the LLF energy flux.
 *
 * @param left, right Volumetric (E, F) on the two sides.
 * @param v_left, v_right Fluid velocity on the two sides.
 * @param vstar Face (mesh) velocity.
 * @param theta Shared thick weight of the face.
 * @param smoothing Smoothing speed of a_eq (equilibrium_wavespeed).
 */
KOKKOS_INLINE_FUNCTION
auto hybrid_face_energy_flux(const RadState &left, const RadState &right,
                             const double v_left, const double v_right,
                             const double vstar, const double theta,
                             const double smoothing = 0.0) -> double {
  const double P_L = compute_closure(left.E, left.F);
  const double P_R = compute_closure(right.E, right.F);
  const double alpha = rad_wavespeed(left.E, right.E, left.F, right.F, vstar);
  const double alpha_eq =
      equilibrium_wavespeed(alpha, v_left, v_right, vstar, smoothing);
  const double one_minus_theta = 1.0 - theta;

  const double central_eq =
      0.5 * (equilibrium_flux_rad(left.E, P_L, v_left, vstar) +
             equilibrium_flux_rad(right.E, P_R, v_right, vstar));

  const double central_f0 =
      0.5 * (comoving_flux_f0(left.E, left.F, P_L, v_left) +
             comoving_flux_f0(right.E, right.F, P_R, v_right));

  const double alpha_blend = one_minus_theta * alpha + theta * alpha_eq;

  return central_eq + one_minus_theta * central_f0 +
         0.5 * alpha_blend * (left.E - right.E);
}

/**
 * @brief Energy flux of the hybrid operator at a one-sided (InteriorFlux)
 *        physical boundary: G_eq + (1 - theta) F_0 of the interior trace.
 *
 * The flux has no jump term and no average. theta is the thick weight of the
 * adjacent cell, so the face fades F_0 as the cell's volume term does. At
 * theta = 0 it is the unblended M1 flux F - w E, bit for bit. At theta = 1 it
 * is G_eq: zero normal comoving flux, which the SIPG volume term of the cell
 * already imposes. hybrid_energy_flux_jacobian is its derivative.
 *
 * @param trace Volumetric (E, F) of the interior trace.
 * @param v Fluid velocity of the interior trace.
 * @param vstar Face (mesh) velocity.
 * @param theta Thick weight of the adjacent cell.
 */
KOKKOS_INLINE_FUNCTION
auto hybrid_boundary_energy_flux(const RadState &trace, const double v,
                                 const double vstar, const double theta)
    -> double {
  const double P = compute_closure(trace.E, trace.F);
  return equilibrium_flux_rad(trace.E, P, v, vstar) +
         (1.0 - theta) * comoving_flux_f0(trace.E, trace.F, P, v);
}

// Derivatives of hybrid_face_energy_flux with respect to the volumetric E and
// F and the fluid velocity of each side, and to the face velocity.
struct HybridFaceEnergyFluxJacobian {
  HybridEnergyFluxJacobian left;
  HybridEnergyFluxJacobian right;
  double d_vstar = 0.0;
};

/// Jacobian of hybrid_face_energy_flux.
KOKKOS_INLINE_FUNCTION
auto hybrid_face_energy_flux_jacobian(const RadState &left,
                                      const RadState &right,
                                      const double v_left, const double v_right,
                                      const double vstar, const double theta,
                                      const double smoothing = 0.0)
    -> HybridFaceEnergyFluxJacobian {
  const auto wavespeed =
      rad_wavespeed_with_derivatives(left.E, right.E, left.F, right.F, vstar);
  const auto flux_left =
      hybrid_energy_flux_jacobian(left.E, left.F, v_left, vstar, theta);
  const auto flux_right =
      hybrid_energy_flux_jacobian(right.E, right.F, v_right, vstar, theta);

  const auto equilibrium_speed = equilibrium_wavespeed_with_derivatives(
      wavespeed.speed, v_left, v_right, vstar, smoothing);

  const double one_minus_theta = 1.0 - theta;
  const double alpha_blend =
      one_minus_theta * wavespeed.speed + theta * equilibrium_speed.speed;
  const double d_blend_dalpha =
      one_minus_theta + theta * equilibrium_speed.d_speed_dalpha;
  const double jump = left.E - right.E;

  // d(alpha_blend (E_L - E_R))/d(alpha), without the factor 1/2.
  const double jump_dblend = jump * d_blend_dalpha;

  HybridFaceEnergyFluxJacobian jacobian{};
  jacobian.left.d_E = 0.5 * (flux_left.d_E + alpha_blend +
                             jump_dblend * wavespeed.d_speed_dE_left);
  jacobian.left.d_F =
      0.5 * (flux_left.d_F + jump_dblend * wavespeed.d_speed_dF_left);
  jacobian.left.d_v =
      0.5 * (flux_left.d_v + theta * equilibrium_speed.d_speed_dv_left * jump);

  jacobian.right.d_E = 0.5 * (flux_right.d_E - alpha_blend +
                              jump_dblend * wavespeed.d_speed_dE_right);
  jacobian.right.d_F =
      0.5 * (flux_right.d_F + jump_dblend * wavespeed.d_speed_dF_right);
  jacobian.right.d_v =
      0.5 *
      (flux_right.d_v + theta * equilibrium_speed.d_speed_dv_right * jump);

  // G_eq = (v - vstar) E + P v, and both speeds depend on vstar.
  const double d_blend_dvstar = d_blend_dalpha * wavespeed.d_speed_dvstar +
                                theta * equilibrium_speed.d_speed_dvstar;
  jacobian.d_vstar = 0.5 * (-(left.E + right.E) + jump * d_blend_dvstar);

  return jacobian;
}

/**
 * @brief Jacobian of the radiation LLF flux with respect to volumetric states.
 */
KOKKOS_INLINE_FUNCTION
auto numerical_flux_llf_rad_jacobian(const RadState &left,
                                     const RadState &right, const double vstar,
                                     const double beta = 1.0)
    -> RadNumericalFluxJacobian {
  constexpr double c = constants::c_cgs;
  constexpr double inv_c = 1.0 / c;
  constexpr double c2 = c * c;

  const auto wavespeed =
      rad_wavespeed_with_derivatives(left.E, right.E, left.F, right.F, vstar);

  const double alpha_ap = beta * wavespeed.speed;
  const double e_jump = left.E - right.E;
  const double f_jump = left.F - right.F;

  const double f_l = closure_flux_factor(left.E, left.F);
  const double f_r = closure_flux_factor(right.E, right.F);

  const double chi_l = eddington_factor(f_l);
  const double chi_r = eddington_factor(f_r);

  const double chi_prime_l = closure_chi_prime(left.E, left.F);
  const double chi_prime_r = closure_chi_prime(right.E, right.F);

  const double d_pressure_dE_l = chi_l - f_l * chi_prime_l;
  const double d_pressure_dE_r = chi_r - f_r * chi_prime_r;
  const double d_pressure_dF_l = chi_prime_l * math::utils::sgn(left.F) * inv_c;
  const double d_pressure_dF_r =
      chi_prime_r * math::utils::sgn(right.F) * inv_c;

  RadNumericalFluxJacobian jacobian{};
  jacobian.wavespeed = wavespeed;

  jacobian.left[0][0] =
      0.5 * (-vstar + alpha_ap + beta * e_jump * wavespeed.d_speed_dE_left);
  jacobian.left[0][1] = 0.5 * (1.0 + beta * e_jump * wavespeed.d_speed_dF_left);
  jacobian.right[0][0] =
      0.5 * (-vstar - alpha_ap + beta * e_jump * wavespeed.d_speed_dE_right);
  jacobian.right[0][1] =
      0.5 * (1.0 + beta * e_jump * wavespeed.d_speed_dF_right);

  jacobian.left[1][0] =
      0.5 * (c2 * d_pressure_dE_l + beta * f_jump * wavespeed.d_speed_dE_left);
  jacobian.left[1][1] = 0.5 * (c2 * d_pressure_dF_l - vstar + alpha_ap +
                               beta * f_jump * wavespeed.d_speed_dF_left);
  jacobian.right[1][0] =
      0.5 * (c2 * d_pressure_dE_r + beta * f_jump * wavespeed.d_speed_dE_right);
  jacobian.right[1][1] = 0.5 * (c2 * d_pressure_dF_r - vstar - alpha_ap +
                                beta * f_jump * wavespeed.d_speed_dF_right);

  jacobian.d_vstar[0] =
      0.5 * (-(left.E + right.E) + beta * e_jump * wavespeed.d_speed_dvstar);
  jacobian.d_vstar[1] =
      0.5 * (-(left.F + right.F) + beta * f_jump * wavespeed.d_speed_dvstar);
  return jacobian;
}

/**
 * @brief Ghost state of the reflecting boundary: G(U) = (E, 2 w (E + P) - F).
 *
 * The flux is reflected relative to the moving boundary. To O(v/c), the
 * comoving flux is F_0 = F - (E + P) w. Making F_0 odd and E even imposes zero
 * average normal comoving flux. For w = 0 this is the lab-frame reflection
 * F_ghost = -F.
 */
KOKKOS_INLINE_FUNCTION
auto reflecting_ghost_state(const RadState &interior, const double vstar)
    -> RadState {
  const double pressure = compute_closure(interior.E, interior.F);
  return {.E = interior.E,
          .F = (2.0 * ((interior.E + pressure) * vstar)) - interior.F};
}

KOKKOS_INLINE_FUNCTION
auto boundary_flux_rad(const Boundary side, const bc::BcType type,
                       const RadState &interior, const RadState &exterior,
                       const double vstar, const double marshak_einc = 0.0,
                       const double beta = 1.0) -> RadNumericalFlux {
  // Reflecting sets a ghost state and shares the LLF call below; the
  // fallback (fluid-only types, excluded by runtime validation) keeps
  // boundary = exterior.
  RadState boundary = exterior;
  switch (type) {
  case bc::BcType::InteriorFlux:
    return flux_rad(interior.E, interior.F,
                    compute_closure(interior.E, interior.F), vstar);

  case bc::BcType::FreeStreaming:
    return free_streaming_boundary_flux_rad(side, interior.E, interior.F,
                                            vstar);

  case bc::BcType::Periodic:
    return (side == Boundary::Interior)
               ? numerical_flux_llf_rad(exterior, interior, vstar, beta)
               : numerical_flux_llf_rad(interior, exterior, vstar, beta);

  case bc::BcType::Reflecting:
    boundary = reflecting_ghost_state(interior, vstar);
    break;

  case bc::BcType::Marshak:
    return marshak_boundary_flux_rad(side, interior.E, interior.F, vstar,
                                     marshak_einc);
  case bc::BcType::Outflow:
  case bc::BcType::Surface:
  case bc::BcType::Null:
    break; // fluid-only / invalid for radiation — excluded by runtime
           // validation. No default: a new BcType must be handled explicitly.
  }

  return (side == Boundary::Interior)
             ? numerical_flux_llf_rad(boundary, interior, vstar, beta)
             : numerical_flux_llf_rad(interior, boundary, vstar, beta);
}

/**
 * @brief Jacobian of the reflecting boundary flux (component flux_index) with
 *        respect to the interior trace (var_index: 0 = E, 1 = F).
 *
 * The flux is the LLF flux of the ghost G(U) and the interior trace U
 * (reflecting_ghost_state). The chain rule gives
 *
 *   dflux/dU = J_ghost dG/dU + J_interior,
 *   dG/dU = [[1, 0], [2 w (1 + dP/dE), 2 w dP/dF - 1]],
 *
 * with J_ghost and J_interior the LLF Jacobian blocks of the ghost and the
 * interior side (numerical_flux_llf_rad_jacobian). The result is with respect
 * to the volumetric variable. The caller scales it by rho.
 */
KOKKOS_INLINE_FUNCTION
auto reflecting_boundary_flux_jacobian(const Boundary side,
                                       const RadState &interior,
                                       const double vstar, const double beta,
                                       const int flux_index,
                                       const int var_index) -> double {
  const double f = closure_flux_factor(interior.E, interior.F);
  const double chi_prime = closure_chi_prime(interior.E, interior.F);
  const double dP_dE = eddington_factor(f) - (f * chi_prime);
  const double dP_dF =
      chi_prime * math::utils::sgn(interior.F) / constants::c_cgs;
  const RadState ghost = reflecting_ghost_state(interior, vstar);

  const bool inner = (side == Boundary::Interior);
  const auto jacobian =
      inner ? numerical_flux_llf_rad_jacobian(ghost, interior, vstar, beta)
            : numerical_flux_llf_rad_jacobian(interior, ghost, vstar, beta);
  const auto &ghost_block = inner ? jacobian.left : jacobian.right;
  const auto &interior_block = inner ? jacobian.right : jacobian.left;

  // dG/dU column var_index.
  const double dG_E = (var_index == 0) ? 1.0 : 0.0;
  const double dG_F = (var_index == 0) ? 2.0 * vstar * (1.0 + dP_dE)
                                       : (2.0 * vstar * dP_dF) - 1.0;

  return (ghost_block[flux_index][0] * dG_E) +
         (ghost_block[flux_index][1] * dG_F) +
         interior_block[flux_index][var_index];
}

KOKKOS_INLINE_FUNCTION
auto numerical_flux_rad_with_boundary(
    const int face, const int inner_face, const int outer_face,
    const Kokkos::Array<bc::BoundaryConditionData, 2> &bcs,
    const RadState &left, const RadState &right, const double vstar,
    const double beta = 1.0) -> RadNumericalFlux {
  if (face == inner_face) {
    return boundary_flux_rad(Boundary::Interior, bcs[0].type, right, left,
                             vstar, bcs[0].marshak_incoming_energy, beta);
  }
  if (face == outer_face) {
    return boundary_flux_rad(Boundary::Exterior, bcs[1].type, left, right,
                             vstar, bcs[1].marshak_incoming_energy, beta);
  }

  return numerical_flux_llf_rad(left, right, vstar, beta);
}

KOKKOS_INLINE_FUNCTION
auto free_streaming_flux_jacobian(const Boundary side, const RadState &interior,
                                  const double vstar, const double rho,
                                  const int flux_index, const int var_index)
    -> double {
  constexpr double c = constants::c_cgs;
  constexpr double eps = 1.0e-6;

  const double scale = (var_index == 0)
                           ? interior.E
                           : std::max(std::abs(interior.F), c * interior.E);
  const double h = eps * scale;

  const auto flux_component = [&](const double x) -> double {
    RadState state = interior;
    if (var_index == 0) {
      state.E = x;
    } else {
      state.F = x;
    }
    const auto flux =
        boundary_flux_rad(side, bc::BcType::FreeStreaming, state, state, vstar);
    return (flux_index == 0) ? flux.e : flux.f;
  };

  const double x = (var_index == 0) ? interior.E : interior.F;
  const bool central_is_realizable =
      var_index == 0 ? interior.E - h > std::abs(interior.F) / c
                     : std::abs(interior.F) + h < c * interior.E;
  if (central_is_realizable) {
    return rho * math::difference::finite_difference<DiffScheme::Central>(
                     h, flux_component, x);
  }

  // Near |F| = c E, a central probe crosses the realizability cone. The
  // closure is C1 there, but the wave split of the boundary flux is not: the
  // two eigenvalues meet at c on the cone, and the flux changes branch. The
  // two samples then belong to different branches and give an incorrect
  // boundary derivative. Use a second-order one-sided difference directed
  // into the cone instead.
  const double f0 = flux_component(x);
  if (var_index == 0 || interior.F < 0.0) {
    const double f1 = flux_component(x + h);
    const double f2 = flux_component(x + 2.0 * h);
    return rho * (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h);
  }

  const double f1 = flux_component(x - h);
  const double f2 = flux_component(x - 2.0 * h);

  return rho * (3.0 * f0 - 4.0 * f1 + f2) / (2.0 * h);
}

// Jacobian of the radiation boundary flux (component flux_index) with respect
// to the per-mass radiation variable (var_index: 0 = E, 1 = F) that the
// implicit solve evolves. The *rho factor converts the volumetric-variable
// derivative to the specific (per-mass) one.
KOKKOS_INLINE_FUNCTION
auto boundary_flux_jacobian(const Boundary side, const bc::BcType type,
                            const RadState &interior, const double vstar,
                            const double rho, const int flux_index,
                            const int var_index,
                            const double marshak_einc = 0.0,
                            const double beta = 1.0) -> double {
  if (type == bc::BcType::Periodic) {
    throw_athelas_error(
        "Periodic implicit radiation boundaries need cyclic coupling.");
  }

  if (type == bc::BcType::Marshak) {
    return rho * marshak_boundary_flux_jacobian(side, interior, vstar,
                                                marshak_einc, flux_index,
                                                var_index);
  }

  if (type == bc::BcType::FreeStreaming) {
    return free_streaming_flux_jacobian(side, interior, vstar, rho, flux_index,
                                        var_index);
  }

  if (type == bc::BcType::Reflecting) {
    return rho * reflecting_boundary_flux_jacobian(side, interior, vstar, beta,
                                                   flux_index, var_index);
  }

  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  const double f = closure_flux_factor(interior.E, interior.F);
  const double chi = eddington_factor(f);
  const double chi_prime = closure_chi_prime(interior.E, interior.F);
  const double dpr_de = chi - f * chi_prime;
  const double dpr_df = chi_prime * math::utils::sgn(interior.F) / c;

  if (flux_index == 0 && var_index == 0) {
    return rho * (-vstar);
  }

  if (flux_index == 0 && var_index == 1) {
    return rho;
  }

  if (flux_index == 1 && var_index == 0) {
    return rho * c2 * dpr_de;
  }

  if (flux_index == 1 && var_index == 1) {
    return rho * (c2 * dpr_df - vstar);
  }

  return 0.0;
}

struct RadSourceInputs {
  double rho, e, v;
  // Specific radiation energy and flux (per unit mass), supplied directly
  // by the caller. Source-only solves can reconstruct them from the
  // conservation invariants (etot, m_tot below).
  double erad, frad;
  double etot, m_tot; // conserved across a source-only step
  double X, Z;
  double dt_a_ii;
  const eos::EOS *eos;
  const Opacity *opac;
  // A transformed-variable solve already knows T and reconstructs gas energy
  // from it. Use that value directly so source evaluation does not invert the
  // same EOS mapping again.
  bool use_temperature_override = false;
  double temperature_override = 0.0;
  // Opacities for RadHydroSources and RadHydroSourceDerivatives. The implicit
  // solve freezes them for each inner Newton solve. compute_rad_sources
  // ignores them and evaluates the means live from opac.
  double kappa_planck = 0.0;
  double kappa_rosseland = 0.0;
  // RadHydroSourceDerivatives only: d sie / dT, when positive. Otherwise
  // the derivative at fixed lambda.
  double cv = 0.0;
};

KOKKOS_INLINE_FUNCTION
auto source_temperature(const RadSourceInputs &in, double *lambda) -> double {
  if (in.use_temperature_override) {
    return in.temperature_override;
  }
  return eos::temperature_from_density_sie(*in.eos, in.rho,
                                           in.e - 0.5 * in.v * in.v, lambda);
}

struct RadHydroSources {
  double s_eg;
  double s_v;
  double s_er;
  double s_fr;

  KOKKOS_INLINE_FUNCTION
  RadHydroSources(const RadSourceInputs &in, double *lambda) {
    constexpr double c = constants::c_cgs;
    constexpr double c2 = c * c;
    constexpr double inv_c = 1.0 / c;
    constexpr double inv_c2 = inv_c * inv_c;
    // Volumetric radiation variables. The struct holds specific (per-mass)
    // versions; we convert here.
    const double Er = in.erad * in.rho;
    const double Fr = in.frad * in.rho;

    const double temperature = source_temperature(in, lambda);

    const double at3 = constants::a * temperature * temperature * temperature;
    const double at4 = at3 * temperature;

    const double kappa_p = in.kappa_planck;
    const double kappa_r = in.kappa_rosseland;

    const double Pr = compute_closure(Er, Fr);

    // Mixed-frame four-force, with kappa_E = kappa_P and kappa_F = kappa_R.
    // The comoving sources are
    //   c G0_0 = c kappa_P (E_0 - a T^4),   G_0 = kappa_R F_0 / c,
    // and the lab sources are their exact Lorentz transform, with
    // beta = v / c:
    //   s_eg = gamma [c kappa_P (E_0 - a T^4) + v kappa_R F_0 / c],
    //   s_v  = gamma [kappa_R F_0 + kappa_P v (E_0 - a T^4)] / c,
    // with the comoving moments of the lab moments
    //   E_0 = gamma^2 (E - 2 v F / c^2 + beta^2 P),
    //   F_0 = gamma^2 ((1 + beta^2) F - v (E + P)).
    const double v = in.v;
    const double beta2 = v * v * inv_c2;
    const double gamma2 = 1.0 / (1.0 - beta2);
    const double gamma = std::sqrt(gamma2);
    const double comoving_energy =
        gamma2 * (Er - 2.0 * v * Fr * inv_c2 + beta2 * Pr);
    const double comoving_flux = gamma2 * ((1.0 + beta2) * Fr - v * (Er + Pr));
    const double comoving_absorption = comoving_energy - at4;
    s_eg = gamma * (c * kappa_p * comoving_absorption +
                    v * kappa_r * comoving_flux * inv_c);
    s_v = gamma * inv_c *
          (kappa_r * comoving_flux + kappa_p * v * comoving_absorption);

    s_er = -s_eg; // NOLINT
    s_fr = -c2 * s_v;
  }
};

/**
 * @brief Derivatives of the radiation-matter exchange sources
 *        (RadHydroSources).
 * NOTE: Derivatives are expected to be with respect to specific quantities.
 */
struct RadHydroSourceDerivatives {
  double dsedeg;
  double dsedv;
  double dseder;
  double dsedfr;
  double dsvdeg;
  double dsvdv;
  double dsvder;
  double dsvdfr;

  // Derivatives with respect to kappa_R. The flux limiter opacity, a function
  // of the state, enters the sources through kappa_R.
  double dsedkr;
  double dsvdkr;

  // dEg/dT of the fixed-lambda map. The nested solver uses this value for its
  // temperature-coordinate Jacobian transform.
  double dEg_dT;

  KOKKOS_INLINE_FUNCTION
  RadHydroSourceDerivatives(const RadSourceInputs &in, double *lambda) {
    constexpr double c = constants::c_cgs;
    constexpr double inv_c = 1.0 / c;
    constexpr double inv_c2 = inv_c * inv_c;

    const double Er = in.erad * in.rho;
    const double Fr = in.frad * in.rho;
    const double v = in.v;
    const double rho = in.rho;

    const double temperature = source_temperature(in, lambda);

    // The caller supplies cv when lambda follows the temperature
    // Otherwise use a symmetric difference at fixed lambda: the derivative
    // of the map that temperature_from_density_sie inverted. We deliberately
    // avoid eos::cv_from_density_temperature: for Paczynski its analytic Saha
    // terms come from the sigma moments of the Saha species only, and
    // omit the mean-charge species.
    double cv = in.cv;
    if (!(cv > 0.0)) {
      const double hT_cv = 1.0e-6 * temperature;
      const double sie_p = eos::sie_from_density_temperature(
          *in.eos, in.rho, temperature + hT_cv, lambda);
      const double sie_m = eos::sie_from_density_temperature(
          *in.eos, in.rho, temperature - hT_cv, lambda);
      cv = (sie_p - sie_m) / (2.0 * hT_cv);
    }

    if (!std::isfinite(cv) || cv <= 0.0) {
      // A failed derivative must fail the solve instead of silently
      // switching to a different constitutive map.
      cv = std::numeric_limits<double>::quiet_NaN();
    }

    const double inv_cv = 1.0 / cv;
    dEg_dT = cv;

    const double at3 = constants::a * temperature * temperature * temperature;
    const double at4 = at3 * temperature;

    // The opacities are fixed inputs, so they contribute no temperature
    // derivative.
    const double kappa_p = in.kappa_planck;
    const double kappa_r = in.kappa_rosseland;

    const double f = closure_flux_factor(Er, Fr);
    const double chi = eddington_factor(f);
    const double chi_prime = closure_chi_prime(Er, Fr);
    const double Pr = compute_closure(Er, Fr);
    const double dprder = rho * (chi - f * chi_prime);
    const double dprdfr = rho * inv_c * chi_prime * math::utils::sgn(Fr);

    // Derivatives of RadHydroSources,
    //   s_eg = gamma [c kappa_P (E_0 - a T^4) + v kappa_R F_0 / c],
    //   s_v  = gamma [kappa_R F_0 + kappa_P v (E_0 - a T^4)] / c.
    // The temperature enters through a T^4 only, with dT/deg = 1 / cv. The
    // velocity enters directly and through dT/dv = -v dT/deg.
    const double beta2 = v * v * inv_c2;
    const double gamma2 = 1.0 / (1.0 - beta2);
    const double gamma = std::sqrt(gamma2);
    const double e0_bracket = Er - 2.0 * v * Fr * inv_c2 + beta2 * Pr;
    const double f0_bracket = (1.0 + beta2) * Fr - v * (Er + Pr);
    const double comoving_absorption = gamma2 * e0_bracket - at4;
    const double comoving_flux = gamma2 * f0_bracket;
    const double dgamma2_dv = 2.0 * v * inv_c2 * gamma2 * gamma2;
    const double dgamma_dv = v * inv_c2 * gamma2 * gamma;

    // Partial derivatives of E_0 and F_0.
    const double de0_dv =
        dgamma2_dv * e0_bracket + gamma2 * 2.0 * (v * Pr - Fr) * inv_c2;
    const double df0_dv =
        dgamma2_dv * f0_bracket + gamma2 * (2.0 * v * Fr * inv_c2 - (Er + Pr));
    const double de0_der = gamma2 * (rho + beta2 * dprder);
    const double df0_der = -gamma2 * v * (rho + dprder);
    const double de0_dfr = gamma2 * (beta2 * dprdfr - 2.0 * v * rho * inv_c2);
    const double df0_dfr = gamma2 * ((1.0 + beta2) * rho - v * dprdfr);
    const double dabsorption_deg = -4.0 * at3 * inv_cv;

    const double energy_bracket =
        c * kappa_p * comoving_absorption + v * kappa_r * comoving_flux * inv_c;
    const double momentum_bracket =
        kappa_r * comoving_flux + kappa_p * v * comoving_absorption;

    // Energy source derivatives.
    dsedeg = gamma * c * kappa_p * dabsorption_deg;
    dsedv = -v * dsedeg + dgamma_dv * energy_bracket +
            gamma * (c * kappa_p * de0_dv +
                     kappa_r * (comoving_flux + v * df0_dv) * inv_c);
    dseder = gamma * (c * kappa_p * de0_der + v * kappa_r * df0_der * inv_c);
    dsedfr = gamma * (c * kappa_p * de0_dfr + v * kappa_r * df0_dfr * inv_c);

    // Momentum source derivatives.
    dsvdeg = gamma * inv_c * kappa_p * v * dabsorption_deg;
    dsvdv = -v * dsvdeg + inv_c * dgamma_dv * momentum_bracket +
            gamma * inv_c *
                (kappa_r * df0_dv + kappa_p * comoving_absorption +
                 kappa_p * v * de0_dv);
    dsvder = gamma * inv_c * (kappa_r * df0_der + kappa_p * v * de0_der);
    dsvdfr = gamma * inv_c * (kappa_r * df0_dfr + kappa_p * v * de0_dfr);

    dsedkr = gamma * v * comoving_flux * inv_c;
    dsvdkr = gamma * comoving_flux * inv_c;
  }
};

/**
 * @brief The gas energy and momentum sources (s_eg, s_v) of RadHydroSources.
 */
KOKKOS_INLINE_FUNCTION
auto compute_rad_sources(const RadSourceInputs &in, double *lambda)
    -> std::tuple<double, double> {
  RadSourceInputs live = in;
  const double temperature = source_temperature(in, lambda);
  live.kappa_planck =
      in.opac->planck_mean(in.rho, temperature, in.X, in.Z, lambda);
  live.kappa_rosseland =
      in.opac->rosseland_mean(in.rho, temperature, in.X, in.Z, lambda);

  // The temperature is known, so the EOS is not inverted a second time.
  live.use_temperature_override = true;
  live.temperature_override = temperature;
  const RadHydroSources sources(live, lambda);
  return {sources.s_eg, sources.s_v};
}

template <DiffScheme Scheme = DiffScheme::Forward>
KOKKOS_INLINE_FUNCTION auto finite_diff_source(const RadSourceInputs &in,
                                               double *lambda)
    -> std::tuple<double, double, double, double> {
  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  constexpr double h_base = (Scheme == DiffScheme::Central) ? 1.0e-6 : 1.0e-8;
  constexpr double tol = 1.0e-14;

  const double etot = in.etot;

  // The velocity step moves momentum between the gas and the radiation:
  // v += h_v and frad -= c^2 h_v. h_v scales with max(|v|, erad / c). At
  // h_v = h_base erad / c, frad moves by h_base c erad, a fraction h_base of
  // its largest realizable value.
  const double h_v = h_base * std::max(std::abs(in.v), in.erad / c) + tol;

  double dsede;
  double dsedv;
  double dsvde;
  double dsvdv;

  if constexpr (Scheme == DiffScheme::Forward ||
                Scheme == DiffScheme::Backward) {
    // --- Forward / Backward Scheme ---
    // In the forward scheme we check that e + h < etot.
    // If we cross that bounds we switch to a backwards difference.
    const auto [se0, sv0] = compute_rad_sources(in, lambda);

    // Energy
    {
      const double h_e = h_base * std::abs(in.e) + tol;
      const double side = (in.e + h_e > etot) ? -1.0 : 1.0;

      auto in_p = in;
      in_p.e += side * h_e;
      in_p.erad -= side * h_e;
      const auto [sep, svp] = compute_rad_sources(in_p, lambda);

      dsede = (sep - se0) / (side * h_e);
      dsvde = (svp - sv0) / (side * h_e);
    }
    // Velocity
    {
      auto in_p = in;
      in_p.v += h_v;
      in_p.frad -= c2 * h_v;
      const auto [sep, svp] = compute_rad_sources(in_p, lambda);

      dsedv = (sep - se0) / h_v;
      dsvdv = (svp - sv0) / h_v;
    }

  } else {
    // --- Central Difference ---
    // Energy
    {
      const double h_e = h_base * std::abs(in.e) + tol;
      auto in_p = in;
      auto in_m = in;

      in_p.e += h_e;
      in_p.erad -= h_e;
      in_m.e -= h_e;
      in_m.erad += h_e;

      const auto [sep, svp] = compute_rad_sources(in_p, lambda);
      const auto [sem, svm] = compute_rad_sources(in_m, lambda);

      const double inv_2h = 0.5 / h_e;
      dsede = (sep - sem) * inv_2h;
      dsvde = (svp - svm) * inv_2h;
    }

    // Velocity
    {
      auto in_p = in;
      auto in_m = in;

      in_p.v += h_v;
      in_p.frad -= c2 * h_v;
      in_m.v -= h_v;
      in_m.frad += c2 * h_v;

      const auto [sep, svp] = compute_rad_sources(in_p, lambda);
      const auto [sem, svm] = compute_rad_sources(in_m, lambda);

      const double inv_2h = 0.5 / h_v;
      dsedv = (sep - sem) * inv_2h;
      dsvdv = (svp - svm) * inv_2h;
    }
  }

  return {dsede, dsedv, dsvde, dsvdv};
}

} // namespace athelas::radiation
