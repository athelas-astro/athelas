#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "Kokkos_Macros.hpp"
#include "kokkos_types.hpp"
#include "math/linear_algebra.hpp"
#include "utils/error.hpp"

namespace athelas::basis {

/**
 * @brief Host-only Bernstein control-coefficient <-> nodal maps on the 
 * reference cell [-0.5, 0.5].
 *
 * A cell polynomial of degree k = n - 1 is written in the Bernstein basis of
 * that degree,
 *
 *   p(eta) = sum_j b_j B_j^k(s),   s = eta + 0.5,
 *   B_j^k(s) = C(k,j) s^j (1-s)^(k-j).
 *
 * B_j^k is non-negative on the cell and the basis is a partition of unity, so
 * p lies in the convex hull of its control coefficients b_j over the whole
 * cell. A bound satisfied by every b_j is therefore satisfied by p everywhere,
 * not only at the sampled nodes and faces.
 *
 * @param nodes Gauss-Legendre nodes on [-0.5, 0.5], length n.
 * @param n     number of nodes (k + 1).
 * @param B     out, row-major n x n, B[p*n + j] = B_j^k(nodes[p] + 0.5).
 *              Maps control coefficients to nodal values.
 * @param Binv  out, row-major n x n, the inverse: nodal values to control
 *              coefficients.
 */
inline void bernstein_nodal_maps(const double *nodes, const int n, double *B,
                                 double *Binv) {
  athelas_requires(n >= 1, "bernstein_nodal_maps :: need at least one node.");
  const int k = n - 1;

  // Binomial coefficients C(k, j).
  std::vector<double> binom(n, 1.0);
  for (int j = 1; j <= k; ++j) {
    binom[j] =
        binom[j - 1] * static_cast<double>(k - j + 1) / static_cast<double>(j);
  }

  for (int p = 0; p < n; ++p) {
    // Reference cell is [-0.5, 0.5]; the Bernstein parameter is s in [0, 1].
    const double s = nodes[p] + 0.5;
    for (int j = 0; j <= k; ++j) {
      B[(p * n) + j] = binom[j] * std::pow(s, j) * std::pow(1.0 - s, k - j);
    }
  }

  // invert_matrix reads its buffer as column-major: the row-major B is read as
  // B^T, and (B^T)^-1 = (B^-1)^T is B^-1 in row-major order.
  std::vector<double> inverse(B, B + (static_cast<size_t>(n) * n));
  math::linalg::invert_matrix(inverse, n);
  std::copy(inverse.begin(), inverse.end(), Binv);
}

/**
 * @brief Bernstein control coefficient j of variable v in cell i.
 *
 * b_j = sum_q nodal_to_bernstein(j, q) U(i, q, v). Because the Bernstein basis
 * is non-negative and sums to one, a bound satisfied by every b_j is satisfied
 * by the cell polynomial everywhere, including at the extrapolated face traces
 * -- which a bound sampled at the Gauss-Legendre nodes is not.
 */
KOKKOS_FORCEINLINE_FUNCTION
auto bernstein_coefficient(const AthelasArray2D<double> nodal_to_bernstein,
                           const AthelasArray3D<double> U, const int i,
                           const int v, const int j) -> double {
  const int n = static_cast<int>(nodal_to_bernstein.extent(1));
  double sum = 0.0;
  for (int q = 0; q < n; ++q) {
    sum += nodal_to_bernstein(j, q) * U(i, q, v);
  }
  return sum;
}

} // namespace athelas::basis
