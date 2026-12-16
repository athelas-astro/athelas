#pragma once
/**
 * @file sipg.hpp
 * @brief Generic pieces of a symmetric interior penalty Galerkin (SIPG)
 *        discretization of -div(K grad u) on the 1D nodal DG mesh.
 *
 * The components:
 *   - Coefficients: the series face conductance, the resistance weights, and
 *     the penalty coefficient.
 *   - Face averages: the rules that set the face coefficients from the
 *     conductivities of the two sides (HarmonicAverage, ArithmeticAverage),
 *     and face_coefficients.
 *   - The cell metric inv_jacobian = 1 / (dr/deta) at the nodes and the face
 *     traces.
 *   - Operator entries: the entries of the bilinear form a_h(u, phi) for a
 *     Jacobian, and the residual terms -a_h(u, phi).
 *   - Spectrum bound: the Gershgorin row sum of the mass-scaled operator,
 *     for the stability limit of an explicit update.
 *
 * Notation:
 *   - metric, sqrt_gm: sqrt(g), the geometric area factor (r^2 in spherical
 *     geometry, 1 in planar geometry).
 *   - inv_jacobian: 1 / (dr/deta), the inverse metric of the cell map at a
 *     node or a face trace (fill_inverse_jacobian). A physical gradient is
 *     inv_jacobian * dphi/deta.
 *   - The jump at a face is [[u]] = u_left - u_right.
 *   - wk: the resistance-weighted conductivity of one side of a face,
 *     wk = omega K, with omega the resistance weight of that side
 *     (resistance_weights). The face average of the diffusive flux is
 *     {K grad u} = wk_left (grad u)_left + wk_right (grad u)_right.
 *   - eta: the interior penalty coefficient (penalty_coefficient).
 */

#include <cassert>

#include "Kokkos_Core.hpp"
#include "basic_types.hpp"

namespace athelas::sipg {

// ---------------------------------------------------------------------------
// Coefficients
// ---------------------------------------------------------------------------

/**
 * @brief Face diffusive conductance from series resistance across the face.
 *
 * Each side contributes a resistance (h/2) / K over the half-cell between its
 * centroid and the face, so
 *
 *   K_f / d_LR = 1 / [ (h_L/2)/K_L + (h_R/2)/K_R ]
 *              = 2 K_L K_R / (h_L K_R + h_R K_L).
 *
 * This is the harmonic (resistance) weighting, generalized to unequal element
 * sizes. It is exactly the P0 penalty coefficient eta_f = K_f / d_LR that
 * reproduces the two-point diffusion stencil.
 *
 * @note Returns 0 when either side has K = 0: a nonconducting side blocks
 *       the face.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto face_conductance_series(const double k_left, const double h_left,
                             const double k_right, const double h_right)
    -> double {
  assert(k_left >= 0.0 && k_right >= 0.0 &&
         "face_conductance_series: conductivities must be >= 0!");
  assert(h_left > 0.0 && h_right > 0.0 &&
         "face_conductance_series: element sizes must be > 0!");
  const double denom = h_left * k_right + h_right * k_left;
  if (denom <= 0.0) [[unlikely]] {
    return 0.0;
  }
  return 2.0 * k_left * k_right / denom;
}

/**
 * @struct ResistanceWeights
 * @brief Side weights omega of the resistance-weighted face average
 *        {K grad u} = omega_L K_L (grad u)_L + omega_R K_R (grad u)_R.
 */
struct ResistanceWeights {
  double left;
  double right;
};

/**
 * @brief Resistance weights omega_L = delta_R / (delta_L + delta_R),
 *        omega_R = delta_L / (delta_L + delta_R), with delta_K = K_K / h_K.
 *
 * The side with the larger conductance-per-length gets the smaller weight,
 * so the average is dominated by the more resistive (rate-limiting) side. It
 * degenerates to the arithmetic average 1/2 for matched sides.
 *
 * @note Falls back to a plain arithmetic average when both sides are
 *       nonconducting, so the weights always sum to one.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto resistance_weights(const double k_left, const double h_left,
                        const double k_right, const double h_right)
    -> ResistanceWeights {
  assert(h_left > 0.0 && h_right > 0.0 &&
         "resistance_weights: element sizes must be > 0!");
  const double delta_left = k_left / h_left;
  const double delta_right = k_right / h_right;
  const double total = delta_left + delta_right;
  if (total <= 0.0) [[unlikely]] {
    return {.left = 0.5, .right = 0.5};
  }
  const double inv_total = 1.0 / total;
  return {.left = delta_right * inv_total, .right = delta_left * inv_total};
}

/**
 * @brief Interior penalty coefficient eta_f = C_pen (p + 1)^2 K_f / d_LR.
 *
 * The order scaling (p + 1)^2 is the standard SIPG trace-inverse scaling that
 * gives coercivity at arbitrary polynomial degree.
 *
 * The conductance is the series transmissibility K_f / d_LR rather than the
 * usual max(K_L / h_L, K_R / h_R). At p = 0 the basis is constant, dphi
 * vanishes identically, and the volume, consistency, and symmetry terms all
 * disappear -- the penalty alone is the entire diffusion operator and must
 * reproduce
 *
 *   A_{i+1/2} K_{i+1/2} (u_{i+1} - u_i) / d_{i+1/2}.
 *
 * With (p + 1)^2 = 1 at p = 0, C_pen = 1 gives exactly that stencil, on
 * nonuniform meshes and across discontinuous conductivity. A generic max()
 * penalty would instead set the physical P0 diffusion coefficient to the wrong
 * value. Raising C_pen above 1 therefore changes the transport at P0, unlike
 * at higher order where the penalty only controls jumps.
 *
 * @param conductance series face conductance K_f / d_LR
 * @param c_pen       penalty constant; 1.0 gives the exact P0 stencil
 * @param nq          nodes per element; polynomial degree p = nq - 1
 */
KOKKOS_FORCEINLINE_FUNCTION
auto penalty_coefficient(const double conductance, const double c_pen,
                         const int nq) -> double {
  assert(nq >= 1 && "penalty_coefficient: nq must be >= 1!");
  const double order_scale = static_cast<double>(nq) * nq;
  return c_pen * order_scale * conductance;
}

// ---------------------------------------------------------------------------
// Face averages
// ---------------------------------------------------------------------------

/**
 * @struct FaceAverage
 * @brief The coefficients of an interior face that an averaging rule sets:
 *        the side coefficients of the average flux
 *        {K grad u} = wk_left (grad u)_left + wk_right (grad u)_right,
 *        and the penalty conductance (penalty_coefficient).
 *
 * An averaging rule is a type with two static functions:
 *   - coefficients(k_l, h_l, k_r, h_r, nq): the FaceAverage of the face;
 *   - derivative(k_l, h_l, k_r, h_r, dk_l, dk_r, nq): its derivative along
 *     (dk_l, dk_r) at fixed widths.
 * face_coefficients turns it into the SIPG face coefficients. The side
 * coefficients have the form wk = omega K with omega_left + omega_right = 1,
 * so a penalty of order max_s(wk_s^2 / (K_s h_s)) keeps the operator coercive
 * for any K >= 0.
 */
struct FaceAverage {
  double wk_left;
  double wk_right;
  double conductance;
};

/**
 * @brief The harmonic (series) average: resistance_weights for the average
 *        flux, wk = omega K, and face_conductance_series for the penalty.
 *
 * The flux of the more resistive side dominates, so a side with K = 0 blocks
 * the face: both wk and the conductance are 0.
 */
struct HarmonicAverage {
  KOKKOS_FORCEINLINE_FUNCTION
  static auto coefficients(const double k_left, const double h_left,
                           const double k_right, const double h_right,
                           const int /*nq*/) -> FaceAverage {
    const auto weights = resistance_weights(k_left, h_left, k_right, h_right);
    return {.wk_left = weights.left * k_left,
            .wk_right = weights.right * k_right,
            .conductance =
                face_conductance_series(k_left, h_left, k_right, h_right)};
  }

  /**
   * With delta = K / h and D = delta_L + delta_R:
   *   wk_L = K_L K_R / (h_R D),  wk_R = K_L K_R / (h_L D),
   *   conductance = 2 K_L K_R / (h_L h_R D).
   * At a face with K_L = K_R = 0 (D = 0) the coefficients are not
   * differentiable, but their partial derivatives exist and are 0: with one
   * side at K = 0 the face stays blocked. The derivative is linear in
   * (dk_l, dk_r), as a Jacobian needs, so it uses these partials.
   */
  KOKKOS_FORCEINLINE_FUNCTION
  static auto derivative(const double k_left, const double h_left,
                         const double k_right, const double h_right,
                         const double dk_left, const double dk_right,
                         const int /*nq*/) -> FaceAverage {
    const double total = (k_left / h_left) + (k_right / h_right);
    if (total <= 0.0) [[unlikely]] {
      return {.wk_left = 0.0, .wk_right = 0.0, .conductance = 0.0};
    }
    const double d_total = (dk_left / h_left) + (dk_right / h_right);
    const double product = k_left * k_right;
    const double d_product = (dk_left * k_right) + (k_left * dk_right);
    const double d_ratio = (d_product - (product * d_total / total)) / total;
    return {.wk_left = d_ratio / h_right,
            .wk_right = d_ratio / h_left,
            .conductance = 2.0 * d_ratio / (h_left * h_right)};
  }
};

/**
 * @brief The arithmetic average: wk = K / 2 on each side.
 *
 * A side with K = 0 still receives the flux of the other side, so diffusion
 * can spread into a region with K = 0.
 *
 * The conductance:
 *   - nq = 1: (K_L + K_R) / (h_L + h_R). With no gradients inside a cell,
 *     the operator is the penalty term alone, and this is the exact
 *     two-point flux of the arithmetic face value of K.
 *   - nq > 1: max(K_L / h_L, K_R / h_R). Each side's trace term
 *     K_s (du/dr)_s / 2 needs a penalty of order K_s / h_s for the operator
 *     to be coercive.
 * The two are equal for uniform K and h.
 */
struct ArithmeticAverage {
  KOKKOS_FORCEINLINE_FUNCTION
  static auto coefficients(const double k_left, const double h_left,
                           const double k_right, const double h_right,
                           const int nq) -> FaceAverage {
    double conductance = 0.0;
    if (nq == 1) {
      conductance = (k_left + k_right) / (h_left + h_right);
    } else {
      const double left = k_left / h_left;
      const double right = k_right / h_right;
      conductance = left > right ? left : right;
    }
    return {.wk_left = 0.5 * k_left,
            .wk_right = 0.5 * k_right,
            .conductance = conductance};
  }

  /**
   * For nq > 1, the derivative of the active branch of the max. At a tie
   * (K_L / h_L = K_R / h_R) the max is not differentiable; the derivative is
   * that of the right branch, so it stays linear in (dk_l, dk_r).
   */
  KOKKOS_FORCEINLINE_FUNCTION
  static auto derivative(const double k_left, const double h_left,
                         const double k_right, const double h_right,
                         const double dk_left, const double dk_right,
                         const int nq) -> FaceAverage {
    double d_conductance = 0.0;
    if (nq == 1) {
      d_conductance = (dk_left + dk_right) / (h_left + h_right);
    } else {
      d_conductance = k_left / h_left > k_right / h_right ? dk_left / h_left
                                                          : dk_right / h_right;
    }
    return {.wk_left = 0.5 * dk_left,
            .wk_right = 0.5 * dk_right,
            .conductance = d_conductance};
  }
};

/**
 * @struct FaceCoefficients
 * @brief The SIPG coefficients of an interior face: the side coefficients of
 *        the average flux and the penalty eta (penalty_coefficient).
 */
struct FaceCoefficients {
  double wk_left;
  double wk_right;
  double eta;
};

/**
 * @brief The SIPG coefficients of an interior face with the averaging rule
 *        Average (HarmonicAverage, ArithmeticAverage).
 *
 * @param k_left, k_right conductivities of the two traces (K >= 0)
 * @param h_left, h_right widths of the two elements
 * @param c_pen           penalty constant (penalty_coefficient)
 * @param nq              nodes per element
 */
template <typename Average>
KOKKOS_FORCEINLINE_FUNCTION auto
face_coefficients(const double k_left, const double h_left,
                  const double k_right, const double h_right,
                  const double c_pen, const int nq) -> FaceCoefficients {
  const FaceAverage average =
      Average::coefficients(k_left, h_left, k_right, h_right, nq);
  return {.wk_left = average.wk_left,
          .wk_right = average.wk_right,
          .eta = penalty_coefficient(average.conductance, c_pen, nq)};
}

/**
 * @brief The derivative of face_coefficients along (dk_left, dk_right) at
 *        fixed widths.
 */
template <typename Average>
KOKKOS_FORCEINLINE_FUNCTION auto
face_coefficients_derivative(const double k_left, const double h_left,
                             const double k_right, const double h_right,
                             const double dk_left, const double dk_right,
                             const double c_pen, const int nq)
    -> FaceCoefficients {
  const FaceAverage derivative = Average::derivative(
      k_left, h_left, k_right, h_right, dk_left, dk_right, nq);
  return {.wk_left = derivative.wk_left,
          .wk_right = derivative.wk_right,
          .eta = penalty_coefficient(derivative.conductance, c_pen, nq)};
}

// ---------------------------------------------------------------------------
// Cell metric
// ---------------------------------------------------------------------------

/**
 * @brief Fill 1 / (dr/deta) of one cell at its two face traces and its nodes:
 *        inv_jacobian(cell, 0) is the left face, (cell, 1..nq) the nodes, and
 *        (cell, nq + 1) the right face.
 *
 * The nodes sit at fixed mass (Mesh::reconstruct_mesh), so the cell map r(eta)
 * is not affine once the density varies inside a cell. The volume coordinate
 * X(eta) = X_L + int mu tau deta has dX/dr = sqrt(g), so
 * dr/deta = mu tau / sqrt(g), and dX/deta at a face is the interpolant of
 * mu tau. A cell that Mesh::reconstruct_mesh placed by its fallback
 * (non-monotone high-order placement), or whose face trace of mu tau is not
 * positive, keeps the affine 1 / dr.
 */
template <typename EvolvedView, typename DmDetaView, typename PhiView,
          typename MetricView, typename InvJacobianView>
KOKKOS_FORCEINLINE_FUNCTION void
fill_inverse_jacobian(const int cell, const int nq, const int idx_tau,
                      const EvolvedView &evolved, const DmDetaView &dm_deta,
                      const PhiView &phi, const MetricView &sqrt_gm,
                      const bool high_order_nodes, const double dr,
                      const InvJacobianView &inv_jacobian) {
  Kokkos::Array<double, MAX_ORDER> mu_tau{};
  double dx_left = 0.0;
  double dx_right = 0.0;
  for (int q = 0; q < nq; ++q) {
    mu_tau[q] = dm_deta(cell, q) * evolved(cell, q, idx_tau);
    dx_left += phi(cell, 0, q) * mu_tau[q];
    dx_right += phi(cell, nq + 1, q) * mu_tau[q];
  }
  const bool mapped = high_order_nodes && dx_left > 0.0 && dx_right > 0.0;
  const double affine = 1.0 / dr;
  inv_jacobian(cell, 0) = mapped ? sqrt_gm(cell, 0) / dx_left : affine;
  inv_jacobian(cell, nq + 1) =
      mapped ? sqrt_gm(cell, nq + 1) / dx_right : affine;
  for (int q = 0; q < nq; ++q) {
    inv_jacobian(cell, q + 1) =
        mapped ? sqrt_gm(cell, q + 1) / mu_tau[q] : affine;
  }
}

/**
 * @brief The width of one side of a face in the face coefficients
 *        (face_coefficients): the local width dr/deta at that side's face
 *        trace for nq > 1, the cell width dr for nq = 1.
 *
 * For nq > 1 the trace term of a side scales with its inverse Jacobian at the
 * face (fill_inverse_jacobian), so the penalty must use the same local width
 * to keep the operator coercive where the cell map is not affine. For nq = 1
 * the operator is the penalty alone, which is positive semidefinite for any
 * positive penalty, and the cell widths give the exact two-point flux.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto face_width(const double inv_jacobian_trace, const double dr, const int nq)
    -> double {
  return nq > 1 ? 1.0 / inv_jacobian_trace : dr;
}

// ---------------------------------------------------------------------------
// SIPG operator entries
// ---------------------------------------------------------------------------

/**
 * @brief Return one volume entry of `a_h(phi_j, phi_q)`.
 *
 * The quadrature of \int K (dphi_j/dr) (dphi_q/dr) sqrt(g) dr. The map
 * Jacobian dr/deta cancels one of the two inverse metrics, so one factor of
 * inv_jacobian remains.
 */
template <typename InvJacobianView, typename WeightsView, typename MetricView,
          typename KNodeView, typename DPhiView>
KOKKOS_FORCEINLINE_FUNCTION auto
sipg_volume_bilinear_entry(const int cell, const int row, const int column,
                           const int nq, const InvJacobianView &inv_jacobian,
                           const WeightsView &weights,
                           const MetricView &sqrt_gm, const KNodeView &k_node,
                           const DPhiView &dphi) -> double {
  double volume = 0.0;
  for (int p = 0; p < nq; ++p) {
    volume += weights(p) * sqrt_gm(cell, p + 1) * k_node(cell, p) *
              inv_jacobian(cell, p + 1) * dphi(cell, p + 1, row) *
              dphi(cell, p + 1, column);
  }
  return volume;
}

/**
 * @brief The sign of an element's trace at its face `Face` in the face jump
 *        `[[u]] = u_left - u_right`.
 *
 * An element is the left side of its right face and the right side of its
 * left face.
 */
template <Interface Face>
KOKKOS_FORCEINLINE_FUNCTION constexpr auto jump_sign() -> double {
  return Face == Interface::Right ? 1.0 : -1.0;
}

/**
 * @brief Return one interior-face entry of `a_h(phi_j, phi_q)`: the
 *        consistency, symmetry, and penalty terms of the face.
 *
 * `RowFace` and `ColumnFace` are the faces of the row and the column element
 * at the shared face, as in basis_eval: the row element at its right face and
 * its right neighbor at its left face give `<Right, Left>`.
 */
template <Interface RowFace, Interface ColumnFace>
KOKKOS_FORCEINLINE_FUNCTION auto sipg_face_bilinear_entry(
    const double phi_row, const double dphi_row, const double inv_jacobian_row,
    const double wk_row, const double phi_column, const double dphi_column,
    const double inv_jacobian_column, const double wk_column, const double eta,
    const double metric) -> double {
  constexpr double row_jump = jump_sign<RowFace>();
  constexpr double column_jump = jump_sign<ColumnFace>();

  const double consistency = -metric * wk_column * inv_jacobian_column *
                             dphi_column * row_jump * phi_row;
  const double symmetry =
      -metric * wk_row * inv_jacobian_row * dphi_row * column_jump * phi_column;
  const double penalty =
      metric * eta * row_jump * phi_row * column_jump * phi_column;
  return consistency + symmetry + penalty;
}

/**
 * @brief Gershgorin row sum of the operator M^-1/2 A M^-1/2 at node `row` of
 *        cell `cell`: sum_j |A_(cell,row),j| / sqrt(M_(cell,row) M_j).
 *
 * A is the SIPG matrix of a_h (sipg_volume_bilinear_entry and
 * sipg_face_bilinear_entry) and M the mass matrix,
 * M^-1 A and M^-1/2 A M^-1/2 have the same eigenvalues,
 * so by the Gershgorin circle theorem the largest row sum
 * over all rows bounds the largest eigenvalue of M^-1 A. The bound holds for
 * any mesh, coefficient, face average, penalty and cell map, because it is
 * built from the entries of the operator itself.
 *
 * The columns are the nodes of the cell and of its two neighbors. The entries
 * within the cell add the volume entry and the face entries of both faces
 * before the absolute value. A face with has_left = false or has_right =
 * false (a physical face) has no entries.
 *
 * Face f is between cells f - 1 and f: wk_left(f) and wk_right(f) are the
 * weights of the left and right sides in the average flux, and penalty(f)
 * the penalty coefficient. phi(cell, point, j) and dphi(cell, point, j) hold
 * the basis at the face traces (points 0 and nq + 1) and the nodes; sqrt_gm
 * and inv_jacobian have the same points.
 */
template <typename InvJacobianView, typename WeightsView, typename MetricView,
          typename KNodeView, typename PhiView, typename DPhiView,
          typename FaceView, typename DmDetaView>
KOKKOS_INLINE_FUNCTION auto gershgorin_row_sum(
    const int cell, const int row, const int nq,
    const InvJacobianView &inv_jacobian, const WeightsView &weights,
    const MetricView &sqrt_gm, const KNodeView &k_node, const PhiView &phi,
    const DPhiView &dphi, const FaceView &wk_left, const FaceView &wk_right,
    const FaceView &penalty, const DmDetaView &dm_deta, const bool has_left,
    const bool has_right) -> double {
  const int right = nq + 1;

  const auto mass = [&](const int i, const int q) -> double {
    return weights(q) * dm_deta(i, q);
  };

  const double inv_sqrt_row = 1.0 / Kokkos::sqrt(mass(cell, row));
  double sum = 0.0;

  // The columns in the cell: volume and both faces.
  for (int j = 0; j < nq; ++j) {
    double entry = sipg_volume_bilinear_entry(cell, row, j, nq, inv_jacobian,
                                              weights, sqrt_gm, k_node, dphi);
    if (has_right) {
      const int f = cell + 1;
      entry += sipg_face_bilinear_entry<Interface::Right, Interface::Right>(
          phi(cell, right, row), dphi(cell, right, row),
          inv_jacobian(cell, right), wk_left(f), phi(cell, right, j),
          dphi(cell, right, j), inv_jacobian(cell, right), wk_left(f),
          penalty(f), sqrt_gm(cell, right));
    }
    if (has_left) {
      const int f = cell;
      entry += sipg_face_bilinear_entry<Interface::Left, Interface::Left>(
          phi(cell, 0, row), dphi(cell, 0, row), inv_jacobian(cell, 0),
          wk_right(f), phi(cell, 0, j), dphi(cell, 0, j), inv_jacobian(cell, 0),
          wk_right(f), penalty(f), sqrt_gm(cell, 0));
    }
    sum += Kokkos::abs(entry) * inv_sqrt_row / Kokkos::sqrt(mass(cell, j));
  }

  // The columns in the right neighbor, through the right face.
  if (has_right) {
    const int f = cell + 1;
    const int nbr = cell + 1;
    for (int j = 0; j < nq; ++j) {
      const double entry =
          sipg_face_bilinear_entry<Interface::Right, Interface::Left>(
              phi(cell, right, row), dphi(cell, right, row),
              inv_jacobian(cell, right), wk_left(f), phi(nbr, 0, j),
              dphi(nbr, 0, j), inv_jacobian(nbr, 0), wk_right(f), penalty(f),
              sqrt_gm(cell, right));
      sum += Kokkos::abs(entry) * inv_sqrt_row / Kokkos::sqrt(mass(nbr, j));
    }
  }

  // The columns in the left neighbor, through the left face.
  if (has_left) {
    const int f = cell;
    const int nbr = cell - 1;
    for (int j = 0; j < nq; ++j) {
      const double entry =
          sipg_face_bilinear_entry<Interface::Left, Interface::Right>(
              phi(cell, 0, row), dphi(cell, 0, row), inv_jacobian(cell, 0),
              wk_right(f), phi(nbr, right, j), dphi(nbr, right, j),
              inv_jacobian(nbr, right), wk_left(f), penalty(f),
              sqrt_gm(cell, 0));
      sum += Kokkos::abs(entry) * inv_sqrt_row / Kokkos::sqrt(mass(nbr, j));
    }
  }
  return sum;
}

/**
 * @brief The volume part of the residual term -a_h(u, phi_q).
 *
 * `dedr` holds the physical gradient du/dr at the volume nodes. The matching
 * Jacobian entry is sipg_volume_bilinear_entry.
 */
template <typename WeightsView, typename MetricView, typename KNodeView,
          typename DPhiView, typename GradientArray>
KOKKOS_FORCEINLINE_FUNCTION auto
sipg_residual_volume_term(const int cell, const int row, const int nq,
                          const WeightsView &weights, const MetricView &sqrt_gm,
                          const KNodeView &k_node, const DPhiView &dphi,
                          const GradientArray &dedr) -> double {
  double value = 0.0;
  for (int p = 0; p < nq; ++p) {
    value -= weights(p) * sqrt_gm(cell, p + 1) * k_node(cell, p) *
             dphi(cell, p + 1, row) * dedr[p];
  }
  return value;
}

/**
 * @brief The face part of the residual term -a_h(u, phi_q) at one face of the
 *        element.
 *
 * `Face` is the face of the current element, as in basis_eval: a cell uses
 * `Right` at its right face and `Left` at its left face. `average_gradient`
 * is {K grad u} at the face, `jump` is [[u]], and `wk_element` and
 * `inv_jacobian` are the wk and the inverse metric of this element's side.
 * The matching Jacobian entries are sipg_face_bilinear_entry.
 */
template <Interface Face>
KOKKOS_FORCEINLINE_FUNCTION auto
sipg_residual_face_term(const double average_gradient, const double jump,
                        const double wk_element, const double eta,
                        const double phi, const double dphi,
                        const double inv_jacobian, const double metric)
    -> double {
  constexpr double sign = jump_sign<Face>();
  return metric *
         (sign * average_gradient * phi +
          wk_element * jump * inv_jacobian * dphi - sign * eta * jump * phi);
}

} // namespace athelas::sipg
