#pragma once
/**
 * @file sipg_diffusion.hpp
 * @brief The diffusion coefficient of the hybrid M1-diffusion radiation
 *        model.
 *
 * The hybrid model blends the M1 nonequilibrium energy flux by the thick weight
 * theta and supplies the diffusion limit with a symmetric interior penalty
 * (SIPG) discretization of -div(K grad E), with K = theta D. This file holds
 * the radiation physics of K: the diffusion coefficient D, the resolution
 * optical depth, and theta.
 *
 * The SIPG discretization itself is generic (math/sipg.hpp). The radiation
 * operator uses the harmonic face average (sipg::HarmonicAverage) of K. The
 * coefficients are assembled in
 * ImplicitRadiationMomentsPackage::compute_sipg_coefficients, and the residual
 * and Jacobian in radiation_operator.cpp.
 */

#include <cassert>
#include <cmath>

#include "Kokkos_Macros.hpp"
#include "utils/constants.hpp"

namespace athelas::radiation {

// ---------------------------------------------------------------------------
// Coefficients
// ---------------------------------------------------------------------------

/**
 * @brief Isotropic radiation diffusion coefficient D = c / (3 sigma).
 * @param sigma transport extinction coefficient rho * kappa_r.
 * @note Returns 0 for sigma = 0 rather than infinity. That branch is only
 *       reached in a fully transparent cell, where theta = 0 makes K = theta D
 *       zero regardless; returning 0 keeps K finite without a special casing
 *       K.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto diffusion_coefficient(const double sigma) -> double {
  assert(sigma >= 0.0 &&
         "diffusion_coefficient: extinction coefficient must be >= 0!");
  if (sigma <= 0.0) [[unlikely]] {
    return 0.0;
  }
  return constants::c_cgs / (3.0 * sigma);
}

/**
 * @brief Resolution-scale optical depth tau_{K,p} = sigma * h_eff.
 * @note h_eff = h / (p + 1) = dr / nq is the sub-element resolution
 *       length resolved by a degree-p basis.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto resolution_optical_depth(const double sigma, const double dr, const int nq)
    -> double {
  assert(nq >= 1 && "resolution_optical_depth: nq must be >= 1!");
  return sigma * dr / static_cast<double>(nq);
}

/**
 * @brief Smooth thick-limit weight theta = tau^m / (1 + tau^m), m >= 2.
 *
 * theta -> 0 in optically thin regions and -> 1 in optically thick regions.
 * The exponent must satisfy m >= 2 so that K = theta * D vanishes in the
 * transparent limit: theta ~ tau and D ~ 1/sigma would leave
 * tau * D ~ sigma h / sigma ~ h, which does not vanish as sigma -> 0.
 *
 * @note The two branches are equal forms of theta. Each keeps the power below
 *       1, so neither can overflow: tau^m for tau <= 1, and (1 / tau)^m for
 *       tau > 1. tau = 0 gives 0 and very large tau gives 1.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto thick_weight(const double tau, const int exponent) -> double {
  assert(tau >= 0.0 && "thick_weight: optical depth must be >= 0!");
  assert(exponent >= 2 && "thick_weight: exponent must be >= 2!");
  const auto m = static_cast<double>(exponent);
  if (tau <= 1.0) {
    const double tau_m = std::pow(tau, m);
    return tau_m / (1.0 + tau_m);
  }
  return 1.0 / (1.0 + std::pow(1.0 / tau, m));
}

} // namespace athelas::radiation
