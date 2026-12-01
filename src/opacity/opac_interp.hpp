/**
 * @file opac_interp.hpp
 * --------------------
 *
 * @brief C1 interpolation of a tabulated opacity.
 *
 * @details A bicubic Hermite in (logT, logR).
 *
 *          The corner slopes are PCHIP-limited, so the
 *          interpolant adds no extrema that are not in the data.
 *
 *          The composition axes (X, Z) stay bilinear.
 *
 *          TODO(astrobarker): replace with Spiner interpolation when Spiner
 *          provides a C1 (Hermite) scheme.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "Kokkos_Array.hpp"
#include "Kokkos_Macros.hpp"

namespace athelas::opac_interp {

/// Data at the four corners of a cell, indexed [ix][iy] with ix, iy in {0, 1}.
using CornerData = Kokkos::Array<Kokkos::Array<double, 2>, 2>;

/**
 * @brief One-dimensional PCHIP slopes on a uniform grid.
 *
 * Host-only, run once when a table is loaded. `f` and `d` are strided views
 * of one line through the table: element i is at `f[i * stride]`.
 *
 * The interior rule is the weighted harmonic mean of the two neighbouring
 * secants, which is zero whenever they disagree in sign. That is what makes
 * the interpolant monotone on monotone data.
 */
inline void pchip_slopes(const double *f, const int n, const int stride,
                         const double h, double *d, const int d_stride) {
  if (n == 1) {
    d[0] = 0.0;
    return;
  }
  const auto at = [&](const int i) { return f[i * stride]; };
  const auto set = [&](const int i, const double value) {
    d[i * d_stride] = value;
  };

  if (n == 2) {
    const double secant = (at(1) - at(0)) / h;
    set(0, secant);
    set(1, secant);
    return;
  }

  for (int i = 1; i < n - 1; ++i) {
    const double s_left = (at(i) - at(i - 1)) / h;
    const double s_right = (at(i + 1) - at(i)) / h;
    if (s_left * s_right <= 0.0) {
      set(i, 0.0);
    } else {
      // Uniform spacing reduces the Fritsch-Carlson weights to a harmonic
      // mean, which is bounded by 3 * min(|s_left|, |s_right|)
      // for monotonicity.
      set(i, 2.0 * s_left * s_right / (s_left + s_right));
    }
  }

  // Endpoints: the one-sided quadratic slope, clamped so it cannot
  // create an extremum at the boundary.
  const double s0 = (at(1) - at(0)) / h;
  const double s1 = (at(2) - at(1)) / h;
  double d0 = ((3.0 * s0) - s1) * 0.5;
  if (d0 * s0 <= 0.0) {
    d0 = 0.0;
  } else if (s0 * s1 <= 0.0 && std::abs(d0) > std::abs(3.0 * s0)) {
    d0 = 3.0 * s0;
  }
  set(0, d0);

  const double sn = (at(n - 1) - at(n - 2)) / h;
  const double sm = (at(n - 2) - at(n - 3)) / h;
  double dn = ((3.0 * sn) - sm) * 0.5;
  if (dn * sn <= 0.0) {
    dn = 0.0;
  } else if (sn * sm <= 0.0 && std::abs(dn) > std::abs(3.0 * sn)) {
    dn = 3.0 * sn;
  }
  set(n - 1, dn);
}

/**
 * Cubic Hermite basis on the unit interval.
 */
struct HermiteWeights {
  double h00;
  double h10;
  double h01;
  double h11;
};

KOKKOS_FORCEINLINE_FUNCTION
auto hermite_weights(const double u) -> HermiteWeights {
  const double u2 = u * u;
  const double u3 = u2 * u;
  return {.h00 = (2.0 * u3) - (3.0 * u2) + 1.0,
          .h10 = u3 - (2.0 * u2) + u,
          .h01 = (-2.0 * u3) + (3.0 * u2),
          .h11 = u3 - u2};
}

/**
 * One-dimensional Hermite value
 */
KOKKOS_FORCEINLINE_FUNCTION
auto hermite_value(const HermiteWeights &w, const double f0, const double m0,
                   const double f1, const double m1, const double h) -> double {
  return (w.h00 * f0) + (w.h10 * h * m0) + (w.h01 * f1) + (w.h11 * h * m1);
}

/**
 * @brief Tensor-product cubic Hermite on a cell.
 *
 * Corner data are indexed [ix][iy] with ix, iy in {0, 1}:
 *   f   value
 *   fx  d/dx
 *   fy  d/dy
 *   fxy d2/dxdy
 * `hx`, `hy` are the cell widths and `u`, `v` the local coordinates in [0, 1].
 */
KOKKOS_FORCEINLINE_FUNCTION
auto bicubic(const CornerData &f, const CornerData &fx, const CornerData &fy,
             const CornerData &fxy, const double hx, const double hy,
             const double u, const double v) -> double {
  const auto wu = hermite_weights(u);
  const auto wv = hermite_weights(v);

  // Collapse the x direction first, at each of the two y planes, carrying the
  // y-derivative through so the second pass has the data it needs.
  Kokkos::Array<double, 2> g{};
  Kokkos::Array<double, 2> dg_dy{};
  for (int iy = 0; iy < 2; ++iy) {
    g[iy] = hermite_value(wu, f[0][iy], fx[0][iy], f[1][iy], fx[1][iy], hx);
    dg_dy[iy] =
        hermite_value(wu, fy[0][iy], fxy[0][iy], fy[1][iy], fxy[1][iy], hx);
  }
  return hermite_value(wv, g[0], dg_dy[0], g[1], dg_dy[1], hy);
}

/**
 * Derivatives of the cubic Hermite basis with respect to u.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto hermite_weight_derivatives(const double u) -> HermiteWeights {
  const double u2 = u * u;
  return {.h00 = (6.0 * u2) - (6.0 * u),
          .h10 = (3.0 * u2) - (4.0 * u) + 1.0,
          .h01 = (-6.0 * u2) + (6.0 * u),
          .h11 = (3.0 * u2) - (2.0 * u)};
}

/**
 * Value and first derivatives of a bicubic patch
 */
struct BicubicGradient {
  double value;
  double d_dx;
  double d_dy;
};

/**
 * @brief bicubic() and its derivatives with respect to x and y.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto bicubic_gradient(const CornerData &f, const CornerData &fx,
                      const CornerData &fy, const CornerData &fxy,
                      const double hx, const double hy, const double u,
                      const double v) -> BicubicGradient {
  const auto wu = hermite_weights(u);
  const auto wv = hermite_weights(v);
  const auto dwu = hermite_weight_derivatives(u);
  const auto dwv = hermite_weight_derivatives(v);

  Kokkos::Array<double, 2> g{};
  Kokkos::Array<double, 2> dg_dy{};
  Kokkos::Array<double, 2> dg_du{};
  Kokkos::Array<double, 2> d2g_du_dy{};
  for (int iy = 0; iy < 2; ++iy) {
    g[iy] = hermite_value(wu, f[0][iy], fx[0][iy], f[1][iy], fx[1][iy], hx);
    dg_dy[iy] =
        hermite_value(wu, fy[0][iy], fxy[0][iy], fy[1][iy], fxy[1][iy], hx);
    dg_du[iy] =
        hermite_value(dwu, f[0][iy], fx[0][iy], f[1][iy], fx[1][iy], hx);
    d2g_du_dy[iy] =
        hermite_value(dwu, fy[0][iy], fxy[0][iy], fy[1][iy], fxy[1][iy], hx);
  }
  return {.value = hermite_value(wv, g[0], dg_dy[0], g[1], dg_dy[1], hy),
          .d_dx = hermite_value(wv, dg_du[0], d2g_du_dy[0], dg_du[1],
                                d2g_du_dy[1], hy) /
                  hx,
          .d_dy = hermite_value(dwv, g[0], dg_dy[0], g[1], dg_dy[1], hy) / hy};
}

/**
 * @brief Smooth replacement for std::max(a, b).
 *
 * max() has a slope discontinuity exactly where an opacity floor engages.
 * This is C-infinity, exceeds the true max by at most eps/2, and reduces to
 * max() as eps -> 0.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto smooth_max(const double a, const double b, const double eps) -> double {
  if (eps <= 0.0) {
    return std::max(a, b);
  }
  const double diff = a - b;
  return 0.5 * (a + b + std::sqrt((diff * diff) + (eps * eps)));
}

/// d smooth_max(a, b, eps) / d b at fixed a and eps.
KOKKOS_FORCEINLINE_FUNCTION
auto smooth_max_slope(const double a, const double b, const double eps)
    -> double {
  if (eps <= 0.0) {
    return b > a ? 1.0 : 0.0;
  }
  const double diff = a - b;
  return 0.5 * (1.0 - (diff / std::sqrt((diff * diff) + (eps * eps))));
}

} // namespace athelas::opac_interp
