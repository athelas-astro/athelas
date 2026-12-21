#pragma once

#include <algorithm>
#include <cmath>

#include "Kokkos_Macros.hpp"
#include "geometry/mesh.hpp"
#include "limiters/slope_limiter.hpp"
#include "math/utils.hpp"

namespace athelas {

void conservative_correction(AthelasArray3D<double> u_k,
                             AthelasArray3D<double> evolved, const Mesh &mesh,
                             const IndexRange &vb);

auto initialize_slope_limiter(const Mesh *mesh, const ProblemIn *pin,
                              IndexRange vb,
                              const Kokkos::Array<bool, 2> &two_sided,
                              const Kokkos::Array<bool, 2> &mirror)
    -> SlopeLimiter;

// Standard MINMOD function
template <typename T>
constexpr auto MINMOD(T a, T b, T c) -> T {
  using math::utils::sgn;
  if (sgn(a) == sgn(b) && sgn(b) == sgn(c)) {
    return sgn(a) * std::min({std::abs(a), std::abs(b), std::abs(c)});
  }
  return T(0);
}

// TVB MINMOD function
template <typename T>
constexpr auto MINMOD_B(T a, T b, T c, T dx, T M) -> T {
  if (std::abs(a) > M * dx * dx) {
    return MINMOD(a, b, c);
  }
  return a;
}

/**
 * @brief Physical slopes from a cell to its two neighbors, on a (possibly
 *        non-uniform) stencil.
 *
 * A side without a neighbor element (the boundary side of an edge element at
 * an open boundary) takes the slope of the other side. The element is then
 * limited against its interior neighbor only, and the ghost value on that
 * side is not used. At a periodic or reflecting boundary the ghost is the
 * neighbor element (bc::ghost_neighbors).
 */
struct NeighborSlopes {
  double minus;
  double plus;
};

KOKKOS_INLINE_FUNCTION
auto neighbor_slopes(const double u_m, const double u_i, const double u_p,
                     const double dr_m, const double dr_i, const double dr_p,
                     const bool no_minus, const bool no_plus)
    -> NeighborSlopes {
  double minus = (u_i - u_m) / (0.5 * (dr_i + dr_m));
  double plus = (u_p - u_i) / (0.5 * (dr_i + dr_p));
  if (no_minus) {
    minus = plus;
  }
  if (no_plus) {
    plus = minus;
  }
  return {.minus = minus, .plus = plus};
}

// TVD(B) minmod limit of a single scalar slope against the neighbor
// cell-average differences. no_minus and no_plus mark a side without a
// neighbor element (see neighbor_slopes). Returns the limited slope and
// reports via `changed` whether it triggers.
KOKKOS_INLINE_FUNCTION
auto limit_slope_minmod(const double slope, const double avg_m,
                        const double avg_i, const double avg_p,
                        const double dr_i, const double dr_m, const double dr_p,
                        const double b_tvd, const double m_tvb,
                        const double threshold, bool &changed,
                        const bool no_minus = false, const bool no_plus = false)
    -> double {
  const auto s =
      neighbor_slopes(avg_m, avg_i, avg_p, dr_m, dr_i, dr_p, no_minus, no_plus);
  const double scale = 0.5 * dr_i;
  const double limited = MINMOD_B(slope, b_tvd * scale * s.plus,
                                  b_tvd * scale * s.minus, dr_i, m_tvb);
  changed = std::abs(limited - slope) > threshold * std::abs(slope);
  return limited;
}

void detect_troubled_cells(const AthelasArray3D<double> U,
                           AthelasArray1D<double> D, const Mesh &mesh,
                           const IndexRange &vb);

/**
 * Return the reference-element average of one nodal polynomial.
 **/
KOKKOS_INLINE_FUNCTION
auto cell_average(AthelasArray3D<double> U, AthelasArray1D<double> weights,
                  const int v, const int i) -> double {
  const int n_nodes = static_cast<int>(weights.extent(0));

  // Some data structures include interface storage -- do some index gymnastics
  const int nq_p_i = n_nodes + 2;
  const int nq_u = static_cast<int>(U.extent(1));
  const int offset = (nq_u == nq_p_i) ? 1 : 0;

  double avg = 0.0;
  for (int q = 0; q < n_nodes; ++q) {
    avg += weights(q) * U(i, q + offset, v);
  }
  return avg;
}

/**
 * Evaluate the nodal polynomial from `source_cell` at reference coordinate
 * `eta`. The coordinate can be outside [-1/2, 1/2], as required when a
 * neighbor polynomial is extended into the target cell by the Fu--Shu
 * troubled-cell indicator.
 */
KOKKOS_INLINE_FUNCTION
auto evaluate_nodal_polynomial(AthelasArray3D<double> U,
                               AthelasArray1D<double> nodes,
                               const int source_cell, const int v,
                               const double eta) -> double {
  const int n_nodes = static_cast<int>(nodes.extent(0));
  const int offset = (static_cast<int>(U.extent(1)) == n_nodes + 2) ? 1 : 0;

  double value = 0.0;
  for (int j = 0; j < n_nodes; ++j) {
    double lagrange = 1.0;
    for (int m = 0; m < n_nodes; ++m) {
      if (m != j) {
        lagrange *= (eta - nodes(m)) / (nodes(j) - nodes(m));
      }
    }
    value += lagrange * U(source_cell, j + offset, v);
  }
  return value;
}

/**
 * Integrate a source-cell polynomial over a different target cell.
 * The physical coordinate of each target quadrature node is
 * mapped into the source cell before the source polynomial is evaluated.
 * This is needed on nonuniform meshes.
 */
KOKKOS_INLINE_FUNCTION
auto extended_cell_average(AthelasArray3D<double> U,
                           AthelasArray1D<double> nodes,
                           AthelasArray1D<double> weights,
                           AthelasArray1D<double> widths,
                           AthelasArray1D<double> left_faces, const int v,
                           const int source_cell, const int target_cell)
    -> double {
  const int n_nodes = static_cast<int>(nodes.extent(0));
  const double source_width = widths(source_cell);
  const double target_width = widths(target_cell);
  double avg = 0.0;

  for (int q = 0; q < n_nodes; ++q) {
    const double x = left_faces(target_cell) + target_width * (nodes(q) + 0.5);
    const double eta_source =
        (x - left_faces(source_cell)) / source_width - 0.5;
    avg += weights(q) *
           evaluate_nodal_polynomial(U, nodes, source_cell, v, eta_source);
  }
  return avg;
}

/**
 * Compute the one-dimensional Fu&Shu indication variable.
 * The numerator uses the left and right neighbor polynomials
 * extended into the target cell. The denominator uses the standard cell
 * averages.
 */
KOKKOS_INLINE_FUNCTION
auto fu_shu_indicator(AthelasArray3D<double> U, AthelasArray1D<double> nodes,
                      AthelasArray1D<double> weights,
                      AthelasArray1D<double> widths,
                      AthelasArray1D<double> left_faces, const int v,
                      const int i, const bool no_left = false,
                      const bool no_right = false) -> double {
  // A side without a neighbor element contributes nothing, and the other
  // side's term counts twice, so the indicator keeps its scale.
  const double cell_avg = cell_average(U, weights, v, i);
  const double avg_left =
      no_left ? cell_avg : cell_average(U, weights, v, i - 1);
  const double avg_right =
      no_right ? cell_avg : cell_average(U, weights, v, i + 1);
  const double jump_left =
      no_left
          ? 0.0
          : std::abs(cell_avg - extended_cell_average(U, nodes, weights, widths,
                                                      left_faces, v, i - 1, i));
  const double jump_right =
      no_right
          ? 0.0
          : std::abs(cell_avg - extended_cell_average(U, nodes, weights, widths,
                                                      left_faces, v, i + 1, i));
  const double numerator = (no_left || no_right)
                               ? 2.0 * (jump_left + jump_right)
                               : jump_left + jump_right;
  double denominator = std::max(std::abs(avg_left), std::abs(cell_avg));
  denominator = std::max(denominator, std::abs(avg_right));
  denominator = std::max(denominator, 1.0e-10);
  return numerator / denominator;
}

/**
 * Return the volume-weighted cell average of variable v on cell i.
 **/
KOKKOS_INLINE_FUNCTION
auto cell_average(AthelasArray3D<double> U, AthelasArray2D<double> sqrt_gm,
                  AthelasArray1D<double> weights, const double dr, const int v,
                  const int i) -> double {
  const int nNodes = static_cast<int>(weights.size());

  // Some data structures include interface storage -- do some index gymnastics
  const int nq_p_i =
      static_cast<int>(sqrt_gm.extent(1)); // size of nodes + interfaces
  const int nq_u = static_cast<int>(U.extent(1));
  const int offset = (nq_u == nq_p_i) ? 1 : 0;

  double avg = 0.0;
  double vol = 0.0;

  for (int q = 0; q < nNodes; ++q) {
    const double w = weights(q);
    const auto dv = w * sqrt_gm(i, q + 1) * dr;
    vol += dv;
    avg += U(i, q + offset, v) * dv;
  }
  return avg / vol;
}

/**
 * Return the mass-weighted cell average of variable v on cell i.
 **/
KOKKOS_INLINE_FUNCTION
auto cell_average_mass(AthelasArray3D<double> U, AthelasArray2D<double> dm_deta,
                       AthelasArray1D<double> weights, const int v, const int i)
    -> double {
  const int nNodes = static_cast<int>(weights.size());

  const int nq_m = static_cast<int>(dm_deta.extent(1));
  const int nq_u = static_cast<int>(U.extent(1));
  const int offset = (nq_u == nq_m) ? 0 : 1;

  double avg = 0.0;
  double mass = 0.0;
  for (int q = 0; q < nNodes; ++q) {
    const double dm = weights(q) * dm_deta(i, q);
    mass += dm;
    avg += U(i, q + offset, v) * dm;
  }
  return avg / mass;
}

/**
 * Return the volume-weighted cell average of a nodal quantity on cell i.
 * Takes a specific quantity (nx, nq) instead of a field (nx, nq, nv).
 **/
KOKKOS_INLINE_FUNCTION
auto cell_average(AthelasArray2D<double> U, AthelasArray2D<double> sqrt_gm,
                  AthelasArray1D<double> weights, const double dr, const int i)
    -> double {
  const int nNodes = static_cast<int>(weights.size());

  // Some data structures include interface storage -- do some index gymnastics
  const int nq_p_i =
      static_cast<int>(sqrt_gm.extent(1)); // size of nodes + interfaces
  const int nq_u = static_cast<int>(U.extent(1));
  const int offset = (nq_u == nq_p_i) ? 1 : 0;

  double avg = 0.0;
  double vol = 0.0;

  for (int q = 0; q < nNodes; ++q) {
    const double w = weights(q);
    const auto dv = w * sqrt_gm(i, q + 1) * dr;
    vol += dv;
    avg += U(i, q + offset) * dv;
  }
  return avg / vol;
}

KOKKOS_FUNCTION
void modify_polynomial(AthelasArray3D<double> U,
                       AthelasArray2D<double> modified_polynomial, double dr,
                       double dr_m, double dr_p, double gamma_i, double gamma_l,
                       double gamma_r, int ix, int v, bool no_minus,
                       bool no_plus);

KOKKOS_FUNCTION
auto smoothness_indicator(AthelasArray2D<double> modified_polynomial,
                          const Mesh &mesh, int poly_idx, int v) -> double;

auto non_linear_weight(double gamma, double beta, double tau, double weno_p,
                       double eps) -> double;

auto weno_tau(double beta_l, double beta_i, double beta_r) -> double;
} // namespace athelas
