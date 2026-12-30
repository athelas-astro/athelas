#pragma once
/**
 * @file closure.hpp
 * @brief The closure of the radiation moment equations.
 *
 * The M1 closure gives the second moment from the first two. The Eddington
 * factor is that of Levermore (1984).
 *
 * E and F are the volumetric radiation energy density and flux.
 */

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>

#include "Kokkos_Macros.hpp"
#include "math/utils.hpp"
#include "utils/constants.hpp"

namespace athelas::radiation::closure {

/**
 * @brief Flux factor f = |F| / (c E), not clamped (see also
 *        radiation::flux_factor_clamped).
 */
KOKKOS_FORCEINLINE_FUNCTION
auto flux_factor(const double E, const double F) -> double {
  assert(E > 0.0 && "Radiation :: flux_factor :: non positive definite energy "
                    "density.");
  return std::abs(F) / (constants::c_cgs * E);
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
 * @param f Flux factor |F| / (c E) (see flux_factor).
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
 *
 * For Jacobians, with f = flux_factor(E, F): dP/dE = chi - f chi' and
 * dP/dF = chi' sgn(F) / c. Outside the cone these are -1 and 2 sgn(F) / c,
 * the values at the cone.
 * @param f Flux factor |F| / (c E) (see flux_factor).
 */
KOKKOS_INLINE_FUNCTION
auto eddington_factor_prime(const double f) -> double {
  if (f > 1.0) {
    return 2.0;
  }
  return 2.0 * f / std::sqrt(4.0 - 3.0 * f * f);
}

/**
 * @brief M1 radiation pressure P = chi(f) E (see eddington_factor).
 * @note E and F are volumetric.
 * TODO(astrobarker): It would be nice to make this easier to modify
 * Perhaps CRTP model
 */
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto pressure(const double E,
                                                   const double F) -> double {
  assert(E > 0.0 && "Radiation :: pressure :: Non positive definite "
                    "radiation energy density.");
  const double f = flux_factor(E, F);
  const double chi = eddington_factor(f);
  return chi * E;
}

/**
 * @struct PerpendicularPressure
 * @brief Radiation pressure perpendicular to the radial direction,
 *        P_perp = (E - P) / 2, and its derivatives with respect to the
 *        volumetric E and F. Used in the geometric source.
 */
struct PerpendicularPressure {
  double pressure;
  double d_pressure_dE;
  double d_pressure_dF;
};

[[nodiscard]] KOKKOS_INLINE_FUNCTION auto
pressure_perp_with_derivatives(const double E, const double F)
    -> PerpendicularPressure {
  assert(E > 0.0 &&
         "Radiation :: pressure_perp_with_derivatives :: Non positive definite "
         "radiation energy density.");
  const double f = flux_factor(E, F);
  const double chi = eddington_factor(f);
  const double chi_prime = eddington_factor_prime(f);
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
[[nodiscard]] KOKKOS_INLINE_FUNCTION auto pressure_perp(const double E,
                                                        const double F)
    -> double {
  const double chi = eddington_factor(flux_factor(E, F));
  return 0.5 * E * (1.0 - chi);
}

struct Eigenvalue {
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
auto eigenvalue_with_derivative(const double reduced_flux, const int sign)
    -> Eigenvalue {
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
 * @see eigenvalue_with_derivative
 */
KOKKOS_INLINE_FUNCTION
auto eigenvalue(const double reduced_flux, const int sign) -> double {
  return eigenvalue_with_derivative(reduced_flux, sign).value;
}

} // namespace athelas::radiation::closure
