#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

#include "Kokkos_Macros.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "loop_layout.hpp"
#include <Kokkos_Core.hpp>

namespace athelas::math::linalg {

// Fallback modes for matrix inversion when determinant is poor.
// None: leave the caller to handle inf/NaN from a singular matrix.
// Identity: return identity matrices, used for characteristic limiting where
// the safest fallback is component-wise limiting.
enum class InversionFallback {
  None,
  Identity,
};

using Scalar = double;
using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;

using Layout = Kokkos::LayoutRight;
using BlockStore =
    Kokkos::View<Scalar ***, Layout, MemSpace>; // [N, m, m] or [N-1, m, m]
using VecStore = Kokkos::View<Scalar **, Layout, MemSpace>; // [N,m] or [N-1, m]
using PivotStore = Kokkos::View<int *, Layout, MemSpace>; // [m]

/**
 * @brief Block-tridiagonal matrix-vector multiplication
 *
 * Uses the same block convention as block_thomas_solve: block row i reads
 * diagonal(i), lower(i - 1) for the coupling to block i - 1, and upper(i) for
 * the coupling to block i + 1.
 */
void newton_block_tridiag_matvec(int N, int m, BlockStore lower,
                                 BlockStore diagonal, BlockStore upper,
                                 VecStore x, VecStore y);

/**
 * @struct ThomasScratch
 * @brief Scratch storage for block Thomas solve.
 */
struct ThomasScratch {
  // Workspaces that persist across solves to avoid allocations.
  BlockStore W; // [N - 1, m, m]
  VecStore Y; // [N - 1, m]

  // Per-block solve scratch (reused for each block).
  AthelasArray2D<double> Bi_lu; // [m, m]
  PivotStore piv; // [m], partial-pivot indices for Bi_lu

  // Optional one-element diagnostics. Leave default-constructed outside the
  // implicit moments solve to avoid diagnostic storage in other callers.
  AthelasArray1D<int> factor_info;
  AthelasArray1D<double> min_relative_pivot;

  // Optional two-sided equilibration storage, [N, m].  The solve applies
  // R * A * C y = R * b and returns x = C y.
  VecStore row_scale;
  VecStore col_scale;
};

/**
 * @ brief Block Thomas Algorithm for block tridiagonal systems
 *
 *  Solves the N×N block tridiagonal system:
 *
 *   [ B(0,:,:)  C(0,:,:)                          ] [ x(0,:)   ]   [ d(0,:)   ]
 *   [ A(1,:,:)  B(1,:,:)  C(1,:,:)                ] [ x(1,:)   ]   [ d(1,:)   ]
 *   [           A(2,:,:)  B(2,:,:)  C(2,:,:)      ] [ x(2,:)   ] = [ d(2,:)   ]
 *   [                      ...                    ] [  ...     ]   [  ...     ]
 *   [                     A(N-1:,:) B(N-1:,:)     ] [ x(N-1,:) ]   [ d(N-1,:) ]
 *
 * each block is m×m dense; A(:,:,0) and C(:,:,N-1) are unused.
 *
 * Algorithm:
 *   Forward sweep (i = 0 .. N-2):
 *     Solve B(i) * [W(i) | Y(i)] = [C(i) | d(i)]
 *     B(i+1) -= A(i+1) * W(i)
 *     d(i+1) -= A(i+1) * Y(i)
 *
 *   Back substitution:
 *     Solve B(N-1) * x(N-1) = d(N-1)
 *     x(i) = Y(i) - W(i) * x(i+1)  for i = N-2..0
 *
 *  NOTE: Can I remove Bi_lu and factor into B?
 */
void block_thomas_solve(int N, int m, BlockStore A, BlockStore B, BlockStore C,
                        VecStore d, const ThomasScratch &scratch);

/**
 * @struct BlockTridiagonalFactor
 * @brief The factorization of a block-tridiagonal matrix for solves with many
 *        right-hand sides (block_tridiagonal_factor).
 */
struct BlockTridiagonalFactor {
  BlockStore lu; // [N, m, m] LU factors of the Schur blocks S(i)
  Kokkos::View<int **, Layout, MemSpace> piv; // [N, m] pivots of lu(i)
  BlockStore W; // [N - 1, m, m] W(i) = S(i)^-1 upper(i)
  AthelasArray1D<int> info; // [1] first nonzero getrf info, 0 on success

  BlockTridiagonalFactor() = default;
  BlockTridiagonalFactor(int N, int m);
};

/**
 * @brief Factor the N x N block-tridiagonal matrix with m x m blocks.
 *
 * Block row i reads lower(i - 1) for the coupling to block i - 1,
 * diagonal(i), and upper(i) for the coupling to block i + 1 (the convention
 * of block_thomas_solve). The Schur blocks are
 *   S(0) = diagonal(0),
 *   S(i) = diagonal(i) - lower(i - 1) W(i - 1),  W(i) = S(i)^-1 upper(i).
 * Each S(i) is factored with partial pivoting. The inputs do not change.
 *
 * @return false if a Schur block is singular.
 */
auto block_tridiagonal_factor(int N, int m, BlockStore lower,
                              BlockStore diagonal, BlockStore upper,
                              const BlockTridiagonalFactor &factor) -> bool;

/**
 * @brief Solve with a factored block-tridiagonal matrix for every right-hand
 *        side rhs(k, :, :), k = 0 .. nrhs - 1, in place. The right-hand sides
 *        are solved in parallel.
 *
 * @param lower the lower blocks passed to block_tridiagonal_factor
 * @param rhs [nrhs, N, m]
 */
void block_tridiagonal_solve(int N, int m, BlockStore lower,
                             const BlockTridiagonalFactor &factor,
                             AthelasArray3D<double> rhs);

template <class T>
KOKKOS_INLINE_FUNCTION void fill_identity(T A, const int n) {
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      A(r, c) = (r == c) ? 1.0 : 0.0;
    }
  }
}

template <InversionFallback Fallback = InversionFallback::None, class Matrix,
          class Inverse>
KOKKOS_INLINE_FUNCTION void invert_3x3(Matrix A, Inverse A_inv) {
  assert(A.extent(0) == 3 && A.extent(1) == 3 &&
         "invert_3x3 input matrix must be 3x3");
  assert(A_inv.extent(0) == 3 && A_inv.extent(1) == 3 &&
         "invert_3x3 output matrix must be 3x3");

  const double a00 = A(0, 0);
  const double a01 = A(0, 1);
  const double a02 = A(0, 2);
  const double a10 = A(1, 0);
  const double a11 = A(1, 1);
  const double a12 = A(1, 2);
  const double a20 = A(2, 0);
  const double a21 = A(2, 1);
  const double a22 = A(2, 2);

  const double c00 = a11 * a22 - a12 * a21;
  const double c01 = -(a10 * a22 - a12 * a20);
  const double c02 = a10 * a21 - a11 * a20;
  const double c10 = -(a01 * a22 - a02 * a21);
  const double c11 = a00 * a22 - a02 * a20;
  const double c12 = -(a00 * a21 - a01 * a20);
  const double c20 = a01 * a12 - a02 * a11;
  const double c21 = -(a00 * a12 - a02 * a10);
  const double c22 = a00 * a11 - a01 * a10;

  const double det = a00 * c00 + a01 * c01 + a02 * c02;
  if constexpr (Fallback == InversionFallback::Identity) {
    // Safety. If the determinant blows up, set identity matrices.
    // Useful in characteristic limiting eigen matrices.
    if (!std::isfinite(det) || std::abs(det) <= 1.0e-300) {
      fill_identity(A, 3);
      fill_identity(A_inv, 3);
      return;
    }
  }

  const double inv_det = 1.0 / det;
  A_inv(0, 0) = c00 * inv_det;
  A_inv(0, 1) = c10 * inv_det;
  A_inv(0, 2) = c20 * inv_det;
  A_inv(1, 0) = c01 * inv_det;
  A_inv(1, 1) = c11 * inv_det;
  A_inv(1, 2) = c21 * inv_det;
  A_inv(2, 0) = c02 * inv_det;
  A_inv(2, 1) = c12 * inv_det;
  A_inv(2, 2) = c22 * inv_det;
}

// Fill identity matrix
template <class T>
KOKKOS_INLINE_FUNCTION constexpr void identity_matrix(T Mat, int n) {
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      if (i == j) {
        Mat(i, j) = 1.0;
      } else {
        Mat(i, j) = 0.0;
      }
    }
  }
}

/**
 * @brief Matrix vector multiplication
 **/
template <int N, class M, class V>
KOKKOS_INLINE_FUNCTION constexpr void mat_mul(double alpha, M A, V x,
                                              double beta, V y) {
  static_assert(M::rank == 2 && V::rank == 1,
                "Input types must be rank 2 and rank 1 views.");
  // Calculate A*x=y
  for (int i = 0; i < N; i++) {
    double sum = 0.0;
    for (int j = 0; j < N; j++) {
      sum += A(i, j) * x(j);
    }
    y(i) = alpha * sum + beta * y(i);
  }
}
KOKKOS_FUNCTION
void tri_sym_diag(int n, std::vector<double> &d, std::vector<double> &e,
                  std::vector<double> &array);
KOKKOS_FUNCTION
void invert_matrix(std::vector<double> &M, int n);

/**
 * @brief In-place batched right multiply: A_b <- A_b B_{b + offset} for b in
 * [0, count).
 *
 * Every block is n x n with n <= MaxN. Each (block, row) is one parallel
 * iteration, which builds its row of the product in a stack buffer of MaxN
 * entries. A count of zero does nothing.
 */
template <int MaxN>
void right_multiply_blocks(AthelasArray3D<double> A, AthelasArray3D<double> B,
                           const int count, const int offset, const int n) {
  assert(n <= MaxN && "right_multiply_blocks: block larger than MaxN");
  if (count <= 0) {
    return;
  }
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "linalg :: right multiply blocks", DevExecSpace(),
      0, count - 1, 0, n - 1, KOKKOS_LAMBDA(int b, int r) {
        Kokkos::Array<double, MaxN> row;
        for (int j = 0; j < n; ++j) {
          row[j] = 0.0;
          for (int k = 0; k < n; ++k) {
            row[j] += A(b, r, k) * B(b + offset, k, j);
          }
        }
        for (int j = 0; j < n; ++j) {
          A(b, r, j) = row[j];
        }
      });
}

/**
 * @brief Batched matrix-vector product: y_b = A_b x_b for b in [0, count).
 *
 * Every block is n x n. A count of zero does nothing.
 */
inline void multiply_blocks_vector(AthelasArray3D<double> A,
                                   AthelasArray2D<double> x,
                                   AthelasArray2D<double> y, const int count,
                                   const int n) {
  if (count <= 0) {
    return;
  }
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "linalg :: multiply blocks vector", DevExecSpace(),
      0, count - 1, 0, n - 1, KOKKOS_LAMBDA(int b, int r) {
        double value = 0.0;
        for (int j = 0; j < n; ++j) {
          value += A(b, r, j) * x(b, j);
        }
        y(b, r) = value;
      });
}

namespace detail {
inline void check_weighted_norm_views(const AthelasArray2D<double> &value,
                                      const AthelasArray2D<double> &scale) {
  assert(value.extent(0) > 0 && value.extent(1) > 0 &&
         "weighted norm: empty view");
  assert(value.extent(0) == scale.extent(0) &&
         value.extent(1) == scale.extent(1) &&
         "weighted norm: value and scale extents differ");
}
} // namespace detail

// Root mean square of value / scale.
inline auto weighted_rms_norm(AthelasArray2D<double> value,
                              AthelasArray2D<double> scale) -> double {
  detail::check_weighted_norm_views(value, scale);
  double sum = 0.0;
  const int rows = static_cast<int>(value.extent(0));
  const int cols = static_cast<int>(value.extent(1));
  athelas::par_reduce(
      DEFAULT_LOOP_PATTERN, "Weighted RMS norm", DevExecSpace(), 0, rows - 1, 0,
      cols - 1,
      KOKKOS_LAMBDA(int i, int j, double &total) {
        assert(scale(i, j) > 0.0 && "weighted norm: scale must be > 0");
        const double x = value(i, j) / scale(i, j);
        total += x * x;
      },
      Kokkos::Sum<double>(sum));
  return std::sqrt(sum / (static_cast<double>(rows) * cols));
}

// Maximum of |value / scale|.
inline auto weighted_max_norm(AthelasArray2D<double> value,
                              AthelasArray2D<double> scale) -> double {
  detail::check_weighted_norm_views(value, scale);
  double result = 0.0;
  const int rows = static_cast<int>(value.extent(0));
  const int cols = static_cast<int>(value.extent(1));
  athelas::par_reduce(
      DEFAULT_LOOP_PATTERN, "Weighted max norm", DevExecSpace(), 0, rows - 1, 0,
      cols - 1,
      KOKKOS_LAMBDA(int i, int j, double &largest) {
        assert(scale(i, j) > 0.0 && "weighted norm: scale must be > 0");
        const double x = std::abs(value(i, j) / scale(i, j));
        // NaN fails every comparison, so std::max and the Kokkos::Max join
        // drop it. Count it as +inf, which every join keeps.
        largest = std::isnan(x) ? std::numeric_limits<double>::infinity()
                                : std::max(largest, x);
      },
      Kokkos::Max<double>(result));
  return result;
}
} // namespace athelas::math::linalg
