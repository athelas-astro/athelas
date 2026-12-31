#pragma once
/**
 * @file cell_geometry.hpp
 * @brief Coordinate maps and cell measures: the metric factor, the volume
 * coordinate, the reference-to-radius map, the volume centroid from the faces,
 * and the mass- and volume-weighted averages.
 *
 * These functions use only their arguments. A kernel can call them without a
 * capture of a Mesh, which is not safe to copy to a device.
 */

#include "Kokkos_Macros.hpp"
#include "Kokkos_MathematicalFunctions.hpp"
#include "kokkos_types.hpp"

namespace athelas::geometry {

namespace detail {

// sum_q value(q) measure(q) / sum_q measure(q) over the nq nodes of a cell.
template <typename Value, typename Measure>
KOKKOS_INLINE_FUNCTION auto weighted_average(const int nq, const Value &value,
                                             const Measure &measure) -> double {
  double sum = 0.0;
  double total = 0.0;
  for (int q = 0; q < nq; ++q) {
    const double w = measure(q);
    total += w;
    sum += value(q) * w;
  }
  return sum / total;
}

// The index of the first node of U: 1 if U has both face traces, else 0.
template <typename View>
KOKKOS_INLINE_FUNCTION auto node_offset(const View &U, const int nq) -> int {
  return static_cast<int>(U.extent(1)) == nq ? 0 : 1;
}

} // namespace detail

// The metric factor dX/dr at radius r, with X the volume coordinate: r^2 in
// spherical geometry, 1 in planar geometry.
KOKKOS_INLINE_FUNCTION
auto sqrt_gm(const double r, const bool spherical) -> double {
  return spherical ? r * r : 1.0;
}

// The volume coordinate X at radius r: r^3 / 3 in spherical geometry, r in
// planar geometry.
KOKKOS_INLINE_FUNCTION
auto coordinate_volume(const double r, const bool spherical) -> double {
  return spherical ? r * r * r / 3.0 : r;
}

// The radius at volume coordinate X. The inverse of coordinate_volume.
KOKKOS_INLINE_FUNCTION
auto coordinate_from_volume(const double X, const bool spherical) -> double {
  return spherical ? Kokkos::cbrt(3.0 * X) : X;
}

// The linear shape function of a face (0: left, 1: right) on the reference
// element [-1/2, 1/2]. It interpolates face values to eta.
KOKKOS_INLINE_FUNCTION
auto shape_function(const int interface, const double eta) -> double {
  return interface == 0 ? 0.5 - eta : 0.5 + eta;
}

// The radius at reference coordinate eta of the cell [r_l, r_r]. If volume_map
// is true, r^3 is affine in eta. If not, r is affine in eta.
KOKKOS_INLINE_FUNCTION
auto node_coordinate(const double r_l, const double r_r, const double eta,
                     const bool volume_map) -> double {
  const double s_l = shape_function(0, eta);
  const double s_r = shape_function(1, eta);
  if (volume_map) {
    return Kokkos::cbrt((r_l * r_l * r_l * s_l) + (r_r * r_r * r_r * s_r));
  }
  return (r_l * s_l) + (r_r * s_r);
}

// The volume centroid of the cell [r_l, r_r]: the volume-weighted mean
// radius. For a profile linear in r, the volume average is the value at this
// radius. In planar geometry it is the midpoint. In spherical geometry it is
// 3/4 (r_r^4 - r_l^4) / (r_r^3 - r_l^3), with the common factor r_r - r_l
// removed, so that it has no cancellation when r_r - r_l is much smaller
// than r.
KOKKOS_INLINE_FUNCTION
auto volume_centroid(const double r_l, const double r_r, const bool spherical)
    -> double {
  if (!spherical) {
    return 0.5 * (r_l + r_r);
  }
  return 0.75 * (r_r + r_l) * (r_r * r_r + r_l * r_l) /
         (r_r * r_r + r_r * r_l + r_l * r_l);
}

// Cell averages.
//
// The mass measure of a node is w dm_deta, which is constant in time. The
// volume measure is w dm_deta tau. It is correct for all node positions,
// as dV/deta = tau dm/deta.

// The mass-weighted average of variable v of U on cell i.
KOKKOS_INLINE_FUNCTION
auto cell_average_mass(AthelasArray3D<double> U, AthelasArray2D<double> dm_deta,
                       AthelasArray1D<double> weights, const int v, const int i)
    -> double {
  const int nq = static_cast<int>(weights.size());
  const int offset = detail::node_offset(U, nq);
  return detail::weighted_average(
      nq, [&](const int q) { return U(i, q + offset, v); },
      [&](const int q) { return weights(q) * dm_deta(i, q); });
}

// The mass-weighted average of a nodal quantity U(cell, node) on cell i.
KOKKOS_INLINE_FUNCTION
auto cell_average_mass(AthelasArray2D<double> U, AthelasArray2D<double> dm_deta,
                       AthelasArray1D<double> weights, const int i) -> double {
  const int nq = static_cast<int>(weights.size());
  const int offset = detail::node_offset(U, nq);
  return detail::weighted_average(
      nq, [&](const int q) { return U(i, q + offset); },
      [&](const int q) { return weights(q) * dm_deta(i, q); });
}

// The volume-weighted average of variable v of U on cell i.
KOKKOS_INLINE_FUNCTION
auto cell_average_volume(AthelasArray3D<double> U,
                         AthelasArray3D<double> evolved,
                         AthelasArray2D<double> dm_deta,
                         AthelasArray1D<double> weights, const int idx_tau,
                         const int v, const int i) -> double {
  const int nq = static_cast<int>(weights.size());
  const int offset = detail::node_offset(U, nq);
  return detail::weighted_average(
      nq, [&](const int q) { return U(i, q + offset, v); },
      [&](const int q) {
        return weights(q) * dm_deta(i, q) * evolved(i, q, idx_tau);
      });
}

// The volume-weighted average of a nodal quantity U(cell, node) on cell i.
KOKKOS_INLINE_FUNCTION
auto cell_average_volume(AthelasArray2D<double> U,
                         AthelasArray3D<double> evolved,
                         AthelasArray2D<double> dm_deta,
                         AthelasArray1D<double> weights, const int idx_tau,
                         const int i) -> double {
  const int nq = static_cast<int>(weights.size());
  const int offset = detail::node_offset(U, nq);
  return detail::weighted_average(
      nq, [&](const int q) { return U(i, q + offset); },
      [&](const int q) {
        return weights(q) * dm_deta(i, q) * evolved(i, q, idx_tau);
      });
}

} // namespace athelas::geometry
