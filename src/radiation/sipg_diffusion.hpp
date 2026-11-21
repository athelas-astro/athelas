#pragma once
/**
 * @file sipg_diffusion.hpp
 * @brief The SIPG diffusion operator of the hybrid M1-diffusion radiation
 *        model.
 *
 * The hybrid model blends the M1 nonequilibrium energy flux by the thick weight
 * theta and supplies the diffusion limit with a symmetric interior penalty
 * (SIPG) discretization of -div(K grad E), with K = theta D. This file holds
 * the components of that operator:
 *   - Coefficients: the diffusion coefficient D, the resolution optical depth,
 *     theta, the face optical depth, the series face conductance, the
 *     resistance weights, and the penalty coefficient.
 *   - Operator entries: the entries of the bilinear form a_h(E, phi) for the
 *     Jacobian, and the residual terms -a_h(E, phi).
 *
 * The coefficients and operator are assembled in the
 * ImplicitRadiationMomentsPackage::compute_sipg_coefficients and 
 * the residual/Jacobian routines in radiation_operator.cpp.
 *
 * Notation:
 *   - metric, sqrt_gm: sqrt(g), the geometric area factor (r^2 in spherical
 *     geometry, 1 in planar geometry).
 *   - inv_jacobian: 1 / (dr/deta), the inverse metric of the cell map at a
 *     node or a face trace (SipgScratch::inv_jacobian). A physical gradient
 *     is inv_jacobian * dphi/deta.
 *   - The jump at a face is [[u]] = u_left - u_right.
 *   - wk: the resistance-weighted conductivity of one side of a face,
 *     wk = omega K, with omega the resistance weight of that side
 *     (resistance_weights). The face average of the diffusive flux is
 *     {K grad E} = wk_left (grad E)_left + wk_right (grad E)_right.
 *   - eta: the interior penalty coefficient (penalty_coefficient).
 */

#include <cassert>
#include <cmath>

#include "Kokkos_Macros.hpp"
#include "basic_types.hpp"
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
auto resolution_optical_depth(const double sigma, const double dr,
                              const int nq) -> double {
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
 * @note Returns 0 when either side has K = 0. That is correct here:
 *       a transparent side also gives a face optical depth of 0 and
 *       thus theta_f = 0, which restores the full M1
 *       nonequilibrium face flux to carry the transport.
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
 *        {K grad E} = omega_L K_L (grad E)_L + omega_R K_R (grad E)_R.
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
 *   A_{i+1/2} D_{i+1/2} (E_{i+1} - E_i) / d_{i+1/2}.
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
KOKKOS_FORCEINLINE_FUNCTION auto sipg_volume_bilinear_entry(
    const int cell, const int row, const int column, const int nq,
    const InvJacobianView &inv_jacobian, const WeightsView &weights,
    const MetricView &sqrt_gm, const KNodeView &k_node, const DPhiView &dphi)
    -> double {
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
KOKKOS_FORCEINLINE_FUNCTION auto
sipg_face_bilinear_entry(const double phi_row, const double dphi_row,
                         const double inv_jacobian_row, const double wk_row,
                         const double phi_column, const double dphi_column,
                         const double inv_jacobian_column,
                         const double wk_column, const double eta,
                         const double metric) -> double {
  constexpr double row_jump = jump_sign<RowFace>();
  constexpr double column_jump = jump_sign<ColumnFace>();

  const double consistency = -metric * wk_column * inv_jacobian_column *
                             dphi_column * row_jump * phi_row;
  const double symmetry = -metric * wk_row * inv_jacobian_row * dphi_row *
                          column_jump * phi_column;
  const double penalty =
      metric * eta * row_jump * phi_row * column_jump * phi_column;
  return consistency + symmetry + penalty;
}

/**
 * @brief The volume part of the residual term -a_h(E, phi_q).
 *
 * `dedr` holds the physical gradient dE/dr at the volume nodes. The matching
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
 * @brief The face part of the residual term -a_h(E, phi_q) at one face of the
 *        element.
 *
 * `Face` is the face of the current element, as in basis_eval: a cell uses
 * `Right` at its right face and `Left` at its left face. `average_gradient`
 * is {K grad E} at the face, `jump` is [[E]], and `wk_element` and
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

} // namespace athelas::radiation
