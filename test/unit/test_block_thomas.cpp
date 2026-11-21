#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "math/linear_algebra.hpp"
#include "test_utils.hpp"

using athelas::math::linalg::block_thomas_solve;
using athelas::math::linalg::ThomasScratch;

TEST_CASE("Block Thomas Solver", "[Block Thomas]") {

  // -----------------------------------------------------------------
  // N=1 - degenerates to a single dense block solve.
  // Verifies the sweep/back-sub loops are never entered.
  // -----------------------------------------------------------------
  SECTION("N=1 degenerates to single block solve") {
    constexpr int N = 1, m = 3;
    BlockStore A("A", N, m, m), B("B", N, m, m), C("C", N, m, m);
    VecStore d("d", N, m);
    BlockStore W("W", (N > 0 ? N - 1 : 0), m, m);
    VecStore Y("Y", (N > 0 ? N - 1 : 0), m);

    Kokkos::View<Scalar **, Layout, MemSpace> Bi_lu("Bi_lu", m, m);
    PivotStore piv("piv", m);
    ThomasScratch scratch{.W = W, .Y = Y, .Bi_lu = Bi_lu, .piv = piv};

    // B(0) = 2*I,  b = [2, 4, 6]  =>  x = [1, 2, 3]
    set_block(B, 0, m, {2, 0, 0, 0, 2, 0, 0, 0, 2});
    set_vec(d, 0, m, {2.0, 4.0, 6.0});

    block_thomas_solve(N, m, A, B, C, d, scratch);

    const auto x = get_vec(d, 0, m);
    REQUIRE(x[0] == Catch::Approx(1.0).epsilon(1e-10));
    REQUIRE(x[1] == Catch::Approx(2.0).epsilon(1e-10));
    REQUIRE(x[2] == Catch::Approx(3.0).epsilon(1e-10));
  }

  // -----------------------------------------------------------------
  // A nonsingular block whose first diagonal entry is zero.
  // This requires a row interchange during factorization; the former
  // unpivoted factorization divided by the zero pivot.
  // -----------------------------------------------------------------
  SECTION("N=1 dense block requiring partial pivoting") {
    constexpr int N = 1, m = 2;
    BlockStore A("A", N, m, m), B("B", N, m, m), C("C", N, m, m);
    VecStore d("d", N, m);
    BlockStore W("W", 0, m, m);
    VecStore Y("Y", 0, m);
    VecStore row_scale("row_scale", N, m);
    VecStore col_scale("col_scale", N, m);

    Kokkos::View<Scalar **, Layout, MemSpace> Bi_lu("Bi_lu", m, m);
    PivotStore piv("piv", m);
    ThomasScratch scratch{.W = W,
                          .Y = Y,
                          .Bi_lu = Bi_lu,
                          .piv = piv,
                          .row_scale = row_scale,
                          .col_scale = col_scale};

    // [[0, 1], [1, 1]] * [1, 2] = [2, 3].
    set_block(B, 0, m, {0.0, 1.0, 1.0, 1.0});
    set_vec(d, 0, m, {2.0, 3.0});

    block_thomas_solve(N, m, A, B, C, d, scratch);

    const auto x = get_vec(d, 0, m);
    REQUIRE(x[0] == Catch::Approx(1.0).epsilon(1e-10));
    REQUIRE(x[1] == Catch::Approx(2.0).epsilon(1e-10));
  }

  // -----------------------------------------------------------------
  // Row scales separated by ~c^2, the structure the implicit
  // radiation blocks actually have: the flux-moment row carries c^2 P and
  // the energy row does not, so a 4x4 block spans ~20 orders of magnitude.
  // Verifies that equilibration scales the off-diagonal blocks consistently
  // with the diagonal and that the column scaling is undone on the way out --
  // getting either wrong solves a *different* system rather than merely an
  // ill-conditioned one, and would silently corrupt the Newton direction.
  // -----------------------------------------------------------------
  SECTION("N=3 with c^2 row scale separation") {
    constexpr int N = 3, m = 4;
    constexpr double c2 = 8.98755178736818e20;
    BlockStore A("A", N - 1, m, m), B("B", N, m, m), C("C", N - 1, m, m);
    VecStore d("d", N, m);
    BlockStore W("W", N - 1, m, m);
    VecStore Y("Y", N - 1, m);
    VecStore row_scale("row_scale", N, m);
    VecStore col_scale("col_scale", N, m);
    Kokkos::View<Scalar **, Layout, MemSpace> Bi_lu("Bi_lu", m, m);
    PivotStore piv("piv", m);
    ThomasScratch scratch{.W = W,
                          .Y = Y,
                          .Bi_lu = Bi_lu,
                          .piv = piv,
                          .row_scale = row_scale,
                          .col_scale = col_scale};

    // Row r is scaled by c2 for the odd rows. Keep a reference
    // copy: the solve overwrites B and d in place.
    const auto scale_of = [](const int r) { return (r % 2 == 1) ? c2 : 1.0; };
    std::vector<double> ref_A(static_cast<std::size_t>(N - 1) * m * m, 0.0);
    std::vector<double> ref_B(static_cast<std::size_t>(N) * m * m, 0.0);
    std::vector<double> ref_C(static_cast<std::size_t>(N - 1) * m * m, 0.0);
    std::vector<double> ref_d(static_cast<std::size_t>(N) * m, 0.0);

    auto Bh = Kokkos::create_mirror_view(B);
    auto Ah = Kokkos::create_mirror_view(A);
    auto Ch = Kokkos::create_mirror_view(C);
    auto dh = Kokkos::create_mirror_view(d);
    for (int i = 0; i < N; ++i) {
      for (int r = 0; r < m; ++r) {
        const double sc = scale_of(r);
        for (int col = 0; col < m; ++col) {
          const double diag = (r == col) ? 6.0 : 0.4 / (1.0 + r + col);
          Bh(i, r, col) = sc * diag;
          ref_B[(i * m + r) * m + col] = Bh(i, r, col);
          if (i < N - 1) {
            Ah(i, r, col) = sc * 0.2 / (2.0 + r + col);
            Ch(i, r, col) = sc * 0.3 / (3.0 + r + col);
            ref_A[(i * m + r) * m + col] = Ah(i, r, col);
            ref_C[(i * m + r) * m + col] = Ch(i, r, col);
          }
        }
        dh(i, r) = sc * (1.0 + 0.5 * i - 0.25 * r);
        ref_d[i * m + r] = dh(i, r);
      }
    }
    Kokkos::deep_copy(B, Bh);
    Kokkos::deep_copy(A, Ah);
    Kokkos::deep_copy(C, Ch);
    Kokkos::deep_copy(d, dh);

    block_thomas_solve(N, m, A, B, C, d, scratch);

    // Residual of the original system, row-relative so the c^2 rows are not
    // allowed to hide an error in the unscaled ones.
    const auto xh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
    for (int i = 0; i < N; ++i) {
      for (int r = 0; r < m; ++r) {
        double lhs = 0.0;
        for (int col = 0; col < m; ++col) {
          lhs += ref_B[(i * m + r) * m + col] * xh(i, col);
          if (i > 0) {
            lhs += ref_A[((i - 1) * m + r) * m + col] * xh(i - 1, col);
          }
          if (i < N - 1) {
            lhs += ref_C[(i * m + r) * m + col] * xh(i + 1, col);
          }
        }
        INFO("block " << i << ", row " << r);
        REQUIRE(std::abs(lhs - ref_d[i * m + r]) <=
                1.0e-10 * std::abs(ref_d[i * m + r]));
      }
    }
  }

  // -----------------------------------------------------------------
  // N=2 - one forward step and one back-sub step.
  // -----------------------------------------------------------------
  SECTION("N=2 minimal tridiagonal") {
    constexpr int N = 2, m = 2;
    BlockStore A("A", N - 1, m, m), B("B", N, m, m), C("C", N - 1, m, m);
    VecStore d("d", N, m);
    BlockStore W("W", N - 1, m, m);
    VecStore Y("Y", N - 1, m);

    Kokkos::View<Scalar **, Layout, MemSpace> Bi_lu("Bi_lu", m, m);
    PivotStore piv("piv", m);
    ThomasScratch scratch{.W = W, .Y = Y, .Bi_lu = Bi_lu, .piv = piv};

    // B(i) = 3*I,  C(0) = A(0) = -I,  x_exact = ones
    set_block(B, 0, m, {3, 0, 0, 3});
    set_block(B, 1, m, {3, 0, 0, 3});
    set_block(C, 0, m, {-1, 0, 0, -1});
    set_block(A, 0, m, {-1, 0, 0, -1});
    set_vec(d, 0, m, {2.0, 2.0});
    set_vec(d, 1, m, {2.0, 2.0});

    block_thomas_solve(N, m, A, B, C, d, scratch);

    for (int i = 0; i < N; ++i) {
      const auto x = get_vec(d, i, m);
      for (int j = 0; j < m; ++j)
        REQUIRE(x[static_cast<std::size_t>(j)] ==
                Catch::Approx(1.0).epsilon(1e-10));
    }
  }

  // -----------------------------------------------------------------
  // asymmetric lower and upper blocks. Symmetric test systems cannot
  // expose an A/C interchange or a transposed block update in the sweep.
  // -----------------------------------------------------------------
  SECTION("N=3 m=2 asymmetric coupled blocks") {
    constexpr int N = 3, m = 2;
    BlockStore A("A", N - 1, m, m), B("B", N, m, m), C("C", N - 1, m, m);
    VecStore d("d", N, m);
    BlockStore W("W", N - 1, m, m);
    VecStore Y("Y", N - 1, m);
    Kokkos::View<Scalar **, Layout, MemSpace> Bi_lu("Bi_lu", m, m);
    PivotStore piv("piv", m);
    ThomasScratch scratch{.W = W, .Y = Y, .Bi_lu = Bi_lu, .piv = piv};

    set_block(B, 0, m, {5.0, 1.0, 2.0, 4.0});
    set_block(B, 1, m, {8.0, -2.0, 1.0, 7.0});
    set_block(B, 2, m, {6.0, 3.0, -2.0, 5.0});
    set_block(A, 0, m, {1.0, 2.0, 3.0, -1.0});
    set_block(A, 1, m, {-2.0, 0.5, 1.0, 4.0});
    set_block(C, 0, m, {2.0, -1.0, 0.5, 3.0});
    set_block(C, 1, m, {-1.0, 2.0, 4.0, 1.0});

    // A*x below corresponds to x = ([1,-1], [2,0.5], [-0.5,3]).
    set_vec(d, 0, m, {7.5, 0.5});
    set_vec(d, 1, m, {20.5, 10.5});
    set_vec(d, 2, m, {2.25, 20.0});

    block_thomas_solve(N, m, A, B, C, d, scratch);

    const std::vector<double> x_exact = {1.0, -1.0, 2.0, 0.5, -0.5, 3.0};
    REQUIRE(max_error(d, N, m, x_exact) < 1e-10);
  }

  // -----------------------------------------------------------------
  // N=3, m=3, dense lower-triangular off-diagonal blocks.
  // Exercises the full gemm/gemv paths with non-trivial coupling.
  //
  // B(i) = 20*I,  C(i) = A(i) = [[2,0,0],[1,2,0],[0,1,2]]
  // x_exact = [1, 2, 3] at every block.
  // -----------------------------------------------------------------
  SECTION("N=3 m=3 dense lower-triangular off-diagonal blocks") {
    constexpr int N = 3, m = 3;
    const std::vector<double> x_block = {1.0, 2.0, 3.0};

    BlockStore A("A", N - 1, m, m), B("B", N, m, m), C("C", N - 1, m, m);
    VecStore d("d", N, m);
    BlockStore W("W", N - 1, m, m);
    VecStore Y("Y", N - 1, m);

    Kokkos::View<Scalar **, Layout, MemSpace> Bi_lu("Bi_lu", m, m);
    PivotStore piv("piv", m);
    ThomasScratch scratch{.W = W, .Y = Y, .Bi_lu = Bi_lu, .piv = piv};

    auto A_h = Kokkos::create_mirror_view(A);
    auto B_h = Kokkos::create_mirror_view(B);
    auto C_h = Kokkos::create_mirror_view(C);
    auto d_h = Kokkos::create_mirror_view(d);
    Kokkos::deep_copy(A_h, Scalar(0));
    Kokkos::deep_copy(B_h, Scalar(0));
    Kokkos::deep_copy(C_h, Scalar(0));
    Kokkos::deep_copy(d_h, Scalar(0));

    const double off[3][3] = {{2, 0, 0}, {1, 2, 0}, {0, 1, 2}};
    constexpr double bdiag = 20.0;

    for (int i = 0; i < N; ++i)
      for (int j = 0; j < m; ++j)
        B_h(i, j, j) = bdiag;

    for (int i = 0; i < N - 1; ++i)
      for (int r = 0; r < m; ++r)
        for (int c = 0; c < m; ++c) {
          C_h(i, r, c) = off[r][c];
          A_h(i, r, c) = off[r][c];
        }

    for (int i = 0; i < N; ++i)
      for (int r = 0; r < m; ++r) {
        double val = B_h(i, r, r) * x_block[static_cast<std::size_t>(r)];
        if (i < N - 1)
          for (int c = 0; c < m; ++c)
            val += C_h(i, r, c) * x_block[static_cast<std::size_t>(c)];
        if (i > 0)
          for (int c = 0; c < m; ++c)
            val += A_h(i - 1, r, c) * x_block[static_cast<std::size_t>(c)];
        d_h(i, r) = val;
      }

    Kokkos::deep_copy(A, A_h);
    Kokkos::deep_copy(B, B_h);
    Kokkos::deep_copy(C, C_h);
    Kokkos::deep_copy(d, d_h);

    block_thomas_solve(N, m, A, B, C, d, scratch);

    for (int i = 0; i < N; ++i) {
      const auto x = get_vec(d, i, m);
      for (int j = 0; j < m; ++j)
        REQUIRE(
            x[static_cast<std::size_t>(j)] ==
            Catch::Approx(x_block[static_cast<std::size_t>(j)]).epsilon(1e-9));
    }
  }

  // -----------------------------------------------------------------
  // N=5, m=2, x_exact(i) = (i+1)*ones(m).
  // A non-uniform solution catches accidental hardcoding to all-ones.
  // -----------------------------------------------------------------
  SECTION("N=5 m=2 varying x_exact per block (x_i = i+1)") {
    constexpr int N = 5, m = 2;
    constexpr double bdiag = 6.0;

    BlockStore A("A", N - 1, m, m), B("B", N, m, m), C("C", N - 1, m, m);
    VecStore d("d", N, m);
    BlockStore W("W", N - 1, m, m);
    VecStore Y("Y", N - 1, m);

    Kokkos::View<Scalar **, Layout, MemSpace> Bi_lu("Bi_lu", m, m);
    PivotStore piv("piv", m);
    ThomasScratch scratch{.W = W, .Y = Y, .Bi_lu = Bi_lu, .piv = piv};

    auto A_h = Kokkos::create_mirror_view(A);
    auto B_h = Kokkos::create_mirror_view(B);
    auto C_h = Kokkos::create_mirror_view(C);
    auto d_h = Kokkos::create_mirror_view(d);
    Kokkos::deep_copy(A_h, Scalar(0));
    Kokkos::deep_copy(B_h, Scalar(0));
    Kokkos::deep_copy(C_h, Scalar(0));
    Kokkos::deep_copy(d_h, Scalar(0));

    for (int i = 0; i < N; ++i)
      for (int j = 0; j < m; ++j)
        B_h(i, j, j) = bdiag;
    for (int i = 0; i < N - 1; ++i)
      for (int j = 0; j < m; ++j) {
        A_h(i, j, j) = -1.0;
        C_h(i, j, j) = -1.0;
      }

    for (int i = 0; i < N; ++i) {
      const double xi = i + 1.0;
      const double xim1 = (i > 0) ? static_cast<double>(i) : 0.0;
      const double xip1 = (i < N - 1) ? static_cast<double>(i + 2) : 0.0;
      for (int j = 0; j < m; ++j)
        d_h(i, j) = -xim1 + bdiag * xi - xip1;
    }

    Kokkos::deep_copy(A, A_h);
    Kokkos::deep_copy(B, B_h);
    Kokkos::deep_copy(C, C_h);
    Kokkos::deep_copy(d, d_h);

    block_thomas_solve(N, m, A, B, C, d, scratch);

    for (int i = 0; i < N; ++i) {
      const auto x = get_vec(d, i, m);
      const double expected = i + 1.0;
      for (int j = 0; j < m; ++j)
        REQUIRE(x[static_cast<std::size_t>(j)] ==
                Catch::Approx(expected).epsilon(1e-10));
    }
  }
}

namespace {
// A deterministic, non-symmetric fill with entries of mixed sign.
auto fill_value(const int b, const int r, const int c, const int seed)
    -> double {
  return std::sin(1.0 + seed + 0.7 * b + 1.3 * r - 0.9 * c) +
         (r == c ? 2.0 : 0.0);
}
} // namespace

TEST_CASE("Batched block multiplies", "[linalg]") {
  using athelas::AthelasArray2D;
  using athelas::AthelasArray3D;
  using athelas::math::linalg::multiply_blocks_vector;
  using athelas::math::linalg::right_multiply_blocks;
  constexpr int blocks = 4, n = 5, max_n = 8;

  AthelasArray3D<double> a("a", blocks, n, n);
  AthelasArray3D<double> b("b", blocks, n, n);
  // create_mirror always allocates: the reference values must not alias the
  // views that the routines overwrite.
  auto a_host = Kokkos::create_mirror(a);
  auto b_host = Kokkos::create_mirror(b);
  for (int k = 0; k < blocks; ++k) {
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < n; ++c) {
        a_host(k, r, c) = fill_value(k, r, c, 0);
        b_host(k, r, c) = fill_value(k, r, c, 5);
      }
    }
  }

  // A_k <- A_k B_{k + offset} for k < count; blocks at k >= count are kept.
  const auto check_right_multiply = [&](const int count, const int offset) {
    Kokkos::deep_copy(a, a_host);
    Kokkos::deep_copy(b, b_host);
    right_multiply_blocks<max_n>(a, b, count, offset, n);
    const auto result =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
    for (int k = 0; k < blocks; ++k) {
      for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
          double expected = a_host(k, r, c);
          if (k < count) {
            expected = 0.0;
            for (int j = 0; j < n; ++j) {
              expected += a_host(k, r, j) * b_host(k + offset, j, c);
            }
          }
          INFO("count " << count << " offset " << offset << " block " << k
                        << " row " << r << " col " << c);
          REQUIRE(result(k, r, c) == Catch::Approx(expected).epsilon(1e-14));
        }
      }
    }
  };

  SECTION("right multiply, same block") { check_right_multiply(blocks, 0); }
  SECTION("right multiply, next block") { check_right_multiply(blocks - 1, 1); }

  SECTION("block matrix-vector product") {
    AthelasArray2D<double> x("x", blocks, n);
    AthelasArray2D<double> y("y", blocks, n);
    auto x_host = Kokkos::create_mirror(x);
    for (int k = 0; k < blocks; ++k) {
      for (int j = 0; j < n; ++j) {
        x_host(k, j) = std::cos(0.3 * k + 1.1 * j);
      }
    }
    Kokkos::deep_copy(a, a_host);
    Kokkos::deep_copy(x, x_host);
    multiply_blocks_vector(a, x, y, blocks, n);
    const auto y_host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
    for (int k = 0; k < blocks; ++k) {
      for (int r = 0; r < n; ++r) {
        double expected = 0.0;
        for (int j = 0; j < n; ++j) {
          expected += a_host(k, r, j) * x_host(k, j);
        }
        INFO("block " << k << " row " << r);
        REQUIRE(y_host(k, r) == Catch::Approx(expected).epsilon(1e-14));
      }
    }
  }
}
