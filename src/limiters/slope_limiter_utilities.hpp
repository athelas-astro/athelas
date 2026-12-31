#pragma once

#include <algorithm>
#include <cmath>

#include "Kokkos_Array.hpp"
#include "Kokkos_Macros.hpp"
#include "Kokkos_MathematicalFunctions.hpp"
#include "basic_types.hpp"
#include "basis/nodal_basis.hpp"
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

// Legendre modes of one variable in one cell.
using WenoModes = Kokkos::Array<double, MAX_ORDER>;

struct WenoParams {
  // Linear weights of the left, central, and right candidates.
  double gamma_l;
  double gamma_i;
  double gamma_r;
  // Relative jump at which the weights are equal to the WENO-Z weights. A
  // smaller value limits smaller jumps.
  double jump_scale;
};

// Normalized nonlinear weights of the left, central, and right candidates.
struct WenoWeights {
  double l;
  double i;
  double r;
};

/**
 * @brief WENO smoothness indicator of a polynomial.
 *
 * beta = sum_k 2^(2k-1) sum_q w_q (d^k p / dxi^k)^2, with xi in [-1, 1]. The
 * factor makes beta independent of the cell width. nodes and weights are the
 * quadrature on [-1/2, 1/2].
 */
KOKKOS_INLINE_FUNCTION
auto smoothness_indicator(const WenoModes &modes, const int order,
                          AthelasArray1D<double> nodes,
                          AthelasArray1D<double> weights) -> double {
  double beta = 0.0;
  double scaling = 2.0; // 2^(2k-1)
  for (int k = 1; k < order; ++k) {
    double integral_k = 0.0;
    for (int q = 0; q < order; ++q) {
      const double xi = 2.0 * nodes(q);
      double dk_dxi = 0.0;
      for (int m = k; m < order; ++m) {
        dk_dxi += modes[m] * basis::d_legendre_n3(m, k, xi);
      }
      integral_k += weights(q) * (dk_dxi * dk_dxi);
    }
    beta += scaling * integral_k;
    scaling *= 4.0;
  }
  return beta;
}

/**
 * @brief Nonlinear WENO weights from the smoothness indicators.
 *
 * w_n = gamma_n (1 + A (tau / (eps s^2 + beta_n))^2), normalized, with
 * A = (2 / delta)^2 tau / s^2, tau = (|beta_i - beta_l| + |beta_i - beta_r|) /
 * 2 and delta the jump_scale. A = 1 gives the WENO-Z weights with exponent 2.
 *
 * The indicator of a line that changes by J across the cell is J^2 / 2. For a
 * small jump J on one side of the cell, constant data on the other side, and
 * beta_i between beta_l and beta_r, tau = J^2 / 4. Then A = (d / delta)^2, with
 * d = J / s the relative jump. The weights are nearer to the linear weights
 * than those of WENO-Z for d < delta, and select the smooth candidate more
 * strongly for d > delta.
 *
 * reference is the magnitude that a jump is relative to. The scale is
 * s^2 = reference^2 + max(beta), so the weights do not depend on the units of
 * the variable.
 */
KOKKOS_INLINE_FUNCTION
auto weno_weights(const double beta_l, const double beta_i, const double beta_r,
                  const double reference, const WenoParams &params)
    -> WenoWeights {
  constexpr double eps = 1.0e-6;
  const double scale_sq = (reference * reference) +
                          Kokkos::max(beta_i, Kokkos::max(beta_l, beta_r));

  if (!(scale_sq > 0.0)) {
    return {.l = params.gamma_l, .i = params.gamma_i, .r = params.gamma_r};
  }

  const double tau =
      0.5 * (Kokkos::abs(beta_i - beta_l) + Kokkos::abs(beta_i - beta_r));
  const double amplitude =
      4.0 * tau / (params.jump_scale * params.jump_scale * scale_sq);

  const auto weight = [&](const double gamma, const double beta) -> double {
    const double ratio = tau / ((eps * scale_sq) + beta);
    return gamma * (1.0 + (amplitude * ratio * ratio));
  };

  const double w_l = weight(params.gamma_l, beta_l);
  const double w_i = weight(params.gamma_i, beta_i);
  const double w_r = weight(params.gamma_r, beta_r);
  const double sum = w_l + w_i + w_r;
  return {.l = w_l / sum, .i = w_i / sum, .r = w_r / sum};
}

/**
 * @brief Compact WENO limit of the modes of one variable.
 *
 * The candidates are the lines through the cell average with the slopes to the
 * two neighbors, and the central polynomial that recovers the unlimited one
 * with the linear weights. slopes are the slopes to the neighbor averages (see
 * neighbor_slopes), and reference is the magnitude that a jump is relative to
 * (see weno_weights). The cell average does not change.
 */
KOKKOS_INLINE_FUNCTION
void limit_modes_weno(WenoModes &modes, const int order, const double reference,
                      const NeighborSlopes &slopes, const double dr,
                      AthelasArray1D<double> nodes,
                      AthelasArray1D<double> weights,
                      const WenoParams &params) {
  WenoModes left{};
  WenoModes right{};
  WenoModes central{};
  left[vars::modes::Slope] = 0.5 * dr * slopes.minus;
  right[vars::modes::Slope] = 0.5 * dr * slopes.plus;

  for (int k = 1; k < order; ++k) {
    central[k] =
        (modes[k] - (params.gamma_l * left[k]) - (params.gamma_r * right[k])) /
        params.gamma_i;
  }

  const auto w = weno_weights(
      smoothness_indicator(left, order, nodes, weights),
      smoothness_indicator(central, order, nodes, weights),
      smoothness_indicator(right, order, nodes, weights), reference, params);
  for (int k = 1; k < order; ++k) {
    modes[k] = (w.l * left[k]) + (w.i * central[k]) + (w.r * right[k]);
  }
}

// Replace the modes with a line that has the minmod slope.
KOKKOS_INLINE_FUNCTION
void limit_modes_minmod(WenoModes &modes, const int order,
                        const NeighborSlopes &slopes, const double dr) {
  modes[vars::modes::Slope] =
      MINMOD(modes[vars::modes::Slope], 0.5 * dr * slopes.minus,
             0.5 * dr * slopes.plus);
  for (int k = 2; k < order; ++k) {
    modes[k] = 0.0;
  }
}

// True if a line through the cell average with the slope to a neighbor is not
// positive in all of the cell. avg is the average of a positive variable.
KOKKOS_INLINE_FUNCTION
auto side_candidate_not_positive(const double avg, const NeighborSlopes &slopes,
                                 const double dr) -> bool {
  const double steepest =
      Kokkos::max(Kokkos::abs(slopes.minus), Kokkos::abs(slopes.plus));
  return 0.5 * dr * steepest >= avg;
}

// True if the slope of an odd variable has the wrong sign in a cell at a
// reflecting wall. An odd variable is zero at the wall, so its slope there has
// the sign of the slope to the mirror ghost. mirror_minus and mirror_plus mark
// a side with a mirror ghost.
KOKKOS_INLINE_FUNCTION
auto violates_odd_symmetry(const double slope, const NeighborSlopes &slopes,
                           const bool mirror_minus, const bool mirror_plus)
    -> bool {
  return (mirror_minus && slope * slopes.minus < 0.0) ||
         (mirror_plus && slope * slopes.plus < 0.0);
}
} // namespace athelas
