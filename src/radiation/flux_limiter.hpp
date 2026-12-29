#pragma once
/**
 * @file flux_limiter.hpp
 * @brief The flux limiter of the hybrid M1-SIPG model.
 *
 * Where the thick weight theta is near one, SIPG sets the radiation energy and
 * the flux moment relaxes to Fick's law, F = -c grad E / (3 sigma), with
 * sigma = kappa_R rho. This exceeds free streaming where E changes on a length
 * shorter than a mean free path: in cells with an optical depth near one, and
 * at unresolved fronts in thick cells. The limiter replaces sigma in the
 * radiation-matter source with the Larsen (n = 2) extinction
 *
 *   sigma_eff = sqrt(sigma^2 + L^2),  L = theta |dE/dr| / (3 E).
 *
 * L goes to zero with theta in thin cells, where the M1 equations keep the flux
 * causal. The SIPG coefficients and theta keep the true sigma. Thus the limiter
 * bounds the flux moment and the radiation force, and the energy transport sees
 * it only through the M1 part (1 - theta) F_0.
 *
 * At theta = 1 this gives F = -c dE/dr / sqrt((3 sigma)^2 + (|dE/dr| / E)^2),
 * with |F| <= c E. For R = |dE/dr| / (sigma E), the diffusion coefficient is
 * smaller than the Fick value by a fraction R^2 / 18 at small R, so the
 * limiter does not change diffusive flow to first order in R.
 */

#include <cmath>

#include "Kokkos_Core.hpp"
#include "basic_types.hpp"
#include "geometry/cell_geometry.hpp"
#include "kokkos_types.hpp"

namespace athelas::radiation::flux_limiter {

// The smoothing scale of the gradient magnitude, relative to E / dr.
inline constexpr double smoothing = 1.0e-3;

// The smooth gradient magnitude of a cell and its derivatives with respect to
// the cell-mean energies of the left neighbor, the cell and the right
// neighbor.
struct SmoothGradient {
  double value = 0.0;
  double d_left = 0.0;
  double d_self = 0.0;
  double d_right = 0.0;
};

// The Larsen limiter extinction of a node and its derivative with respect to L.
struct Extinction {
  double value = 0.0;
  double d_sigma_d_limit = 0.0;
};

// G - s, with G = (g_L^4 + g_R^4 + s^4)^(1/4), the one-sided differences
// g_L = (E - E_l) / d_l and g_R = (E_r - E) / d_r, and s = smoothing E / dr.
// d_l and d_r: the distances to the neighbor centroids. dr: the cell width. A
// missing neighbor gives a zero difference. The value is at least the larger
// one-sided difference less s, and at most 2^(1/4) times it. It is smooth in
// the three energies and zero where E is constant.
KOKKOS_INLINE_FUNCTION
auto smooth_gradient(const double energy_l, const double energy,
                     const double energy_r, const double d_l, const double d_r,
                     const double dr, const bool has_left, const bool has_right)
    -> SmoothGradient {
  SmoothGradient out;
  if (!(energy > 0.0)) {
    return out;
  }

  const double g_l = has_left ? (energy - energy_l) / d_l : 0.0;
  const double g_r = has_right ? (energy_r - energy) / d_r : 0.0;
  const double s = smoothing * energy / dr;
  const double g_l2 = g_l * g_l;
  const double g_r2 = g_r * g_r;
  const double s2 = s * s;
  const double big = std::sqrt(std::sqrt(g_l2 * g_l2 + g_r2 * g_r2 + s2 * s2));
  const double inv_big3 = 1.0 / (big * big * big);

  // dG/dg_L, dG/dg_R and dG/ds.
  const double w_l = g_l2 * g_l * inv_big3;
  const double w_r = g_r2 * g_r * inv_big3;
  const double w_s = s2 * s * inv_big3;
  out.value = big - s;
  out.d_left = has_left ? -w_l / d_l : 0.0;
  out.d_right = has_right ? w_r / d_r : 0.0;
  out.d_self = -(out.d_left + out.d_right) + (w_s - 1.0) * smoothing / dr;
  return out;
}

// sqrt(sigma^2 + L^2) - sigma. sigma: the Rosseland extinction of the node
// (1 / cm), not negative. limit: L = theta |dE/dr| / (3 E) (1 / cm). The
// value is L when sigma is zero, and about L^2 / (2 sigma) when L is much
// smaller than sigma. Zero when L is not positive.
KOKKOS_INLINE_FUNCTION
auto larsen_extinction(const double sigma, const double limit) -> Extinction {
  Extinction out;
  if (!(limit > 0.0)) {
    return out;
  }

  const double root = std::sqrt(sigma * sigma + limit * limit);
  out.value = limit * limit / (root + sigma);
  out.d_sigma_d_limit = limit / root;
  return out;
}

// The limit L = theta G / (3 E) of a cell (1 / cm), with G the smooth gradient
// magnitude. It is constant in the cell. The derivatives are with respect to
// the radiation energy, integrated over the cell mass, of the left neighbor,
// the cell and the right neighbor.
struct CellLimit {
  double value = 0.0;
  double d_left = 0.0;
  double d_self = 0.0;
  double d_right = 0.0;
};

// The flux limiter on the mesh. Copy by value into kernels. The state is an
// iterate of the implicit solve; evolved holds the specific volume.
struct FluxLimiter {
  bool enabled = false;
  bool spherical = false;
  IndexRange ib;
  int idx_tau = 0; // in evolved
  int idx_rad_energy = 0; // in the state
  AthelasArray3D<double> evolved;
  AthelasArray1D<double> theta;
  AthelasArray1D<double> weights;
  AthelasArray2D<double> dm_deta;
  AthelasArray1D<double> x_l;

  // The volume-average radiation energy of a cell and the cell volume.
  struct CellEnergy {
    double mean = 0.0;
    double volume = 1.0;
  };

  KOKKOS_INLINE_FUNCTION
  auto cell_energy(const int k, const AthelasArray3D<double> &state) const
      -> CellEnergy {
    double energy = 0.0;
    double volume = 0.0;
    for (int q = 0; q < static_cast<int>(weights.size()); ++q) {
      const double dm = weights(q) * dm_deta(k, q);
      energy += dm * state(k, q, idx_rad_energy);
      volume += dm * evolved(k, q, idx_tau);
    }
    return {.mean = energy / volume, .volume = volume};
  }

  KOKKOS_INLINE_FUNCTION
  auto centroid(const int k) const -> double {
    return geometry::volume_centroid(x_l(k), x_l(k + 1), spherical);
  }

  // The limit of cell i at state. Zero when the limiter is not enabled.
  KOKKOS_INLINE_FUNCTION
  auto cell_limit(const int i, const AthelasArray3D<double> &state) const
      -> CellLimit {
    CellLimit out;
    if (!enabled || !(theta(i) > 0.0)) {
      return out;
    }

    const CellEnergy self = cell_energy(i, state);
    if (!(self.mean > 0.0)) {
      return out;
    }

    const bool has_left = i > ib.s;
    const bool has_right = i < ib.e;
    const CellEnergy left = has_left ? cell_energy(i - 1, state) : CellEnergy{};
    const CellEnergy right =
        has_right ? cell_energy(i + 1, state) : CellEnergy{};
    const double d_l = has_left ? centroid(i) - centroid(i - 1) : 1.0;
    const double d_r = has_right ? centroid(i + 1) - centroid(i) : 1.0;
    const auto g = smooth_gradient(left.mean, self.mean, right.mean, d_l, d_r,
                                   x_l(i + 1) - x_l(i), has_left, has_right);

    const double scale = theta(i) / (3.0 * self.mean);
    out.value = scale * g.value;
    out.d_left = scale * g.d_left / left.volume;
    out.d_self = (scale * g.d_self - out.value / self.mean) / self.volume;
    out.d_right = scale * g.d_right / right.volume;
    return out;
  }
};

} // namespace athelas::radiation::flux_limiter
