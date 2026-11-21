#pragma once

/**
 * @file newton_coordinates.hpp
 * @brief Newton coordinates of the implicit radiation solve.
 *
 * In each cell, the solve iterates on z = (q, h, Pi, H) instead of
 * U = (Er, Fr, v, E). S is the energy scale of the cell. q and h are set at
 * each Bernstein coefficient b of Er and g of Fr. Pi and H are set at each
 * node:
 *
 *   q:  shifted log energy, q = log1p(b / S), so b = S expm1(q)
 *   h:  shifted reduced flux, h = g / (c (S + b))
 *   Pi: total momentum, v + Fr / c^2
 *   H:  total energy, E + Er
 *
 * S + b = S exp(q) > 0, and |h| < b / (S + b) < 1 inside the flux cone.
 */

#include <algorithm>
#include <cmath>

#include "kokkos_types.hpp"
#include "utils/constants.hpp"

namespace athelas::radiation::detail {

/**
 * @brief Positions of the Newton unknowns of one node.
 *
 * Position k holds coordinate z_k, physical variable U_k and residual row k.
 * Node p uses positions newton_index(p, k) of its cell block.
 */
namespace newton_var {
inline constexpr int rad_energy = 0; // q, Er
inline constexpr int rad_flux = 1; // h, Fr
inline constexpr int momentum = 2; // Pi, v
inline constexpr int energy = 3; // H, E
inline constexpr int nvars = 4;
} // namespace newton_var

KOKKOS_INLINE_FUNCTION
constexpr auto newton_index(const int node, const int var) -> int {
  return newton_var::nvars * node + var;
}

/// A decoded coefficient is admissible when b >= floor (1 - floor_tolerance).
inline constexpr double floor_tolerance = 1.0e-13;

/// The energy scale S of a cell is between max_er / energy_scale_bound and
/// max_er * energy_scale_bound (see energy_scale).
inline constexpr double energy_scale_bound = 1.0e12;

/**
 * @brief The energy scale S of a cell.
 *
 * S ~ max_er^2 / reserve, where max_er is the largest |Bernstein coefficient|
 * of Er and reserve is the internal energy above the EOS minimum that the gas
 * can give to the radiation. When the reserve is small against Er, total
 * energy conservation lets Er change by a small fraction only: S >> b, and
 * q = log1p(b / S) ~ b / S is nearly linear. When the reserve is large, Er can
 * change by orders of magnitude: S << b, and q is a log coordinate.
 *
 * The line search moves linearly in the physical coefficients
 * (physical_line_trial), so S sets only the column scale of the Newton system.
 * The floor bounds the reserve below: a guess at the EOS minimum (reserve <= 0)
 * still gives a finite ratio, which energy_scale_bound then limits.
 */
KOKKOS_INLINE_FUNCTION
auto energy_scale(const double max_er, const double reserve, const double floor)
    -> double {
  const double ratio = max_er / std::max(reserve, floor);
  return std::max({floor, (1.0 / energy_scale_bound) * max_er,
                   max_er * std::min(ratio, energy_scale_bound)});
}

/// Bernstein coefficients (b, g) of (Er, Fr).
struct RadiationCoefficients {
  double b;
  double g;
};

/// Newton coordinates (q, h) of one coefficient pair.
struct RadiationCoordinates {
  double q;
  double h;
};

KOKKOS_INLINE_FUNCTION
auto encode_radiation(const double scale, const double b, const double g)
    -> RadiationCoordinates {
  return {
      .q = std::log1p(b / scale),
      .h = g / (constants::c_cgs * (scale + b)),
  };
}

KOKKOS_INLINE_FUNCTION
auto decode_radiation(const double scale, const double q, const double h)
    -> RadiationCoefficients {
  const double b = scale * std::expm1(q);
  return {.b = b, .g = constants::c_cgs * (scale + b) * h};
}

/**
 * @brief Decode admissibility: finite coefficients and b on the energy floor
 * or above it. The flux cone is not imposed.
 */
KOKKOS_INLINE_FUNCTION
auto admissible(const RadiationCoefficients coefficients, const double floor)
    -> bool {
  // The line search relies on this test to reject a nonfinite trial.
  if (!std::isfinite(coefficients.b) || !std::isfinite(coefficients.g)) {
    return false;
  }
  return coefficients.b >= floor * (1.0 - floor_tolerance);
}

/**
 * @brief dU/dz for one cell.
 *
 * Block `block` of jac holds cell first + block. Its rows are U and its
 * columns are z, in newton_index order.
 */
KOKKOS_INLINE_FUNCTION
void fill_coordinate_jacobian(AthelasArray3D<double> jac,
                              AthelasArray3D<double> z,
                              AthelasArray2D<double> bern,
                              AthelasArray1D<double> scale, const int first,
                              const int block, const int nq) {
  using newton_var::nvars, newton_var::rad_energy, newton_var::rad_flux,
      newton_var::momentum, newton_var::energy;

  constexpr double c = constants::c_cgs;
  constexpr double inv_c2 = 1.0 / (c * c);

  const int cell = first + block;
  const int size = nvars * nq;
  for (int row = 0; row < size; ++row) {
    for (int col = 0; col < size; ++col) {
      jac(block, row, col) = 0.0;
    }
  }
  for (int j = 0; j < nq; ++j) {
    const double h = z(cell, j, rad_flux);
    // db/dq = S exp(q) = S + b, and dg/dh = c (S + b).
    const double db_dq = scale(cell) * std::exp(z(cell, j, rad_energy));
    const int col = newton_index(j, 0);
    for (int p = 0; p < nq; ++p) {
      const int row = newton_index(p, 0);
      const double der_dq = bern(p, j) * db_dq;
      const double dfr_dh = c * der_dq;
      const double dfr_dq = h * dfr_dh;

      jac(block, row + rad_energy, col + rad_energy) = der_dq;
      jac(block, row + rad_flux, col + rad_energy) = dfr_dq;
      jac(block, row + rad_flux, col + rad_flux) = dfr_dh;
      jac(block, row + momentum, col + rad_energy) = -dfr_dq * inv_c2;
      jac(block, row + momentum, col + rad_flux) = -dfr_dh * inv_c2;
      jac(block, row + energy, col + rad_energy) = -der_dq;
    }
    jac(block, col + momentum, col + momentum) = 1.0;
    jac(block, col + energy, col + energy) = 1.0;
  }
}

/**
 * @brief The line search path of one coefficient pair.
 *
 * The trial moves (b, g) linearly, b(alpha) = b + alpha db and
 * g(alpha) = g + alpha dg, where (db, dg) is the Newton correction (dq, dh)
 * mapped through the coordinate Jacobian. The floor is linear in b, so
 * feasible_step is exact on this path.
 */
KOKKOS_INLINE_FUNCTION
auto physical_line_trial(const double scale, const double q, const double h,
                         const double dq, const double dh, const double alpha)
    -> RadiationCoordinates {
  const auto [b, g] = decode_radiation(scale, q, h);
  const double shifted = scale + b;
  const double db = shifted * dq;
  const double dg = constants::c_cgs * shifted * (h * dq + dh);
  return encode_radiation(scale, b + alpha * db, g + alpha * dg);
}

/**
 * @brief The distance that coefficient b can move toward the floor.
 *
 * Above the floor, return the part `fraction` of the slack b - floor. On the
 * floor or below it, return the distance to floor (1 - floor_tolerance / 2),
 * or zero if b is already below that value.
 */
KOKKOS_INLINE_FUNCTION
auto floor_room(const double b, const double floor, const double fraction)
    -> double {
  const double slack = b - floor;
  return std::max(slack > 0.0 ? fraction * slack
                              : 0.5 * floor_tolerance * floor + slack,
                  0.0);
}

/**
 * @brief The largest alpha in [0, alpha_max] that keeps the coefficient within
 * floor_room along physical_line_trial.
 *
 * A dq that is not negative (NaN included) does not move b toward the floor,
 * so the step is alpha_max.
 */
KOKKOS_INLINE_FUNCTION
auto feasible_step(const double scale, const double q, const double dq,
                   const double floor, const double fraction,
                   const double alpha_max) -> double {
  if (!(dq < 0.0)) {
    return alpha_max;
  }
  const double b = scale * std::expm1(q);
  return std::min(floor_room(b, floor, fraction) / (-(scale + b) * dq),
                  alpha_max);
}

} // namespace athelas::radiation::detail
