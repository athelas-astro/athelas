#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>

#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "limiters/slope_limiter_utilities.hpp"

namespace {

using athelas::AthelasArray1D;
using athelas::AthelasArray3D;

template <std::size_t N>
auto compute_indicator(const std::array<double, N> &nodes_host,
                       const std::array<double, N> &weights_host,
                       const bool discontinuous) -> double {
  constexpr int n_cells = 5;
  constexpr int n_vars = 1;
  constexpr int target = 2;

  AthelasArray1D<double> nodes("Fu-Shu test nodes", N);
  AthelasArray1D<double> weights("Fu-Shu test weights", N);
  AthelasArray1D<double> widths("Fu-Shu test widths", n_cells);
  AthelasArray1D<double> left_faces("Fu-Shu test left faces", n_cells + 1);
  AthelasArray3D<double> state("Fu-Shu test state", n_cells, N, n_vars);
  AthelasArray1D<double> indicator("Fu-Shu test indicator", 1);

  auto nodes_h = Kokkos::create_mirror_view(nodes);
  auto weights_h = Kokkos::create_mirror_view(weights);
  auto widths_h = Kokkos::create_mirror_view(widths);
  auto left_faces_h = Kokkos::create_mirror_view(left_faces);
  auto state_h = Kokkos::create_mirror_view(state);

  for (std::size_t q = 0; q < N; ++q) {
    nodes_h(q) = nodes_host[q];
    weights_h(q) = weights_host[q];
  }

  // The target stencil has widths 1, 2, and 3. This makes an ordinary
  // neighbor-average comparison nonzero for a smooth polynomial.
  const std::array<double, n_cells + 1> faces{-1.0, 0.0, 1.0, 3.0, 6.0, 7.0};
  for (int i = 0; i < n_cells + 1; ++i) {
    left_faces_h(i) = faces[static_cast<std::size_t>(i)];
  }
  for (int i = 0; i < n_cells; ++i) {
    widths_h(i) = left_faces_h(i + 1) - left_faces_h(i);
    for (std::size_t q = 0; q < N; ++q) {
      const double x = left_faces_h(i) + widths_h(i) * (nodes_h(q) + 0.5);
      if (discontinuous) {
        state_h(i, q, 0) = i <= target ? 1.0 : 4.0;
      } else {
        // A global quadratic is represented exactly for both P1 and P2 only
        // when N permits it. The linear coefficient keeps the P1 test exact.
        const double quadratic = N > 2 ? 0.25 * x * x : 0.0;
        state_h(i, q, 0) = 2.0 + 3.0 * x + quadratic;
      }
    }
  }

  Kokkos::deep_copy(nodes, nodes_h);
  Kokkos::deep_copy(weights, weights_h);
  Kokkos::deep_copy(widths, widths_h);
  Kokkos::deep_copy(left_faces, left_faces_h);
  Kokkos::deep_copy(state, state_h);

  Kokkos::parallel_for(
      "Fu-Shu unit test", 1, KOKKOS_LAMBDA(const int) {
        indicator(0) = athelas::fu_shu_indicator(state, nodes, weights, widths,
                                                 left_faces, 0, target);
      });
  Kokkos::fence();

  const auto indicator_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), indicator);
  return indicator_h(0);
}

} // namespace

TEST_CASE("Fu-Shu indicator vanishes for smooth polynomials on a nonuniform "
          "mesh",
          "[limiters][tci]") {
  const double node = 0.5 / std::sqrt(3.0);
  const std::array<double, 2> p1_nodes{-node, node};
  const std::array<double, 2> p1_weights{0.5, 0.5};
  REQUIRE(compute_indicator(p1_nodes, p1_weights, false) ==
          Catch::Approx(0.0).margin(2.0e-14));

  const double node_p2 = 0.5 * std::sqrt(3.0 / 5.0);
  const std::array<double, 3> p2_nodes{-node_p2, 0.0, node_p2};
  const std::array<double, 3> p2_weights{5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0};
  REQUIRE(compute_indicator(p2_nodes, p2_weights, false) ==
          Catch::Approx(0.0).margin(2.0e-13));
}

TEST_CASE("Fu-Shu indicator is the step jump over the largest average",
          "[limiters][tci]") {
  // The target cell and its left neighbor hold 1. The right neighbor holds 4.
  // The numerator is |1 - 1| + |1 - 4| = 3 and the denominator is 4, so the
  // indicator is 0.75. This is far above the default threshold 0.05.
  // The tolerance permits roundoff in the quadrature sums.
  const double node = 0.5 / std::sqrt(3.0);
  const std::array<double, 2> nodes{-node, node};
  const std::array<double, 2> weights{0.5, 0.5};
  REQUIRE(compute_indicator(nodes, weights, true) ==
          Catch::Approx(0.75).epsilon(1.0e-12));
}

TEST_CASE("Fu-Shu indicator is one-sided at an edge without a neighbor",
          "[limiters][tci]") {
  // Linear data on uniform cells. Cell 1 is the target; cell 0 holds a copy
  // of it, as a copied ghost does. With the left side marked as having no
  // neighbor, the indicator uses only the right neighbor and vanishes.
  constexpr int n_cells = 3;
  constexpr int nq = 2;
  const double node = 0.5 / std::sqrt(3.0);
  AthelasArray1D<double> nodes("edge nodes", nq);
  AthelasArray1D<double> weights("edge weights", nq);
  AthelasArray1D<double> widths("edge widths", n_cells);
  AthelasArray1D<double> left_faces("edge faces", n_cells + 1);
  AthelasArray3D<double> state("edge state", n_cells, nq, 1);
  AthelasArray1D<double> indicator("edge indicator", 2);
  auto nodes_h = Kokkos::create_mirror_view(nodes);
  auto weights_h = Kokkos::create_mirror_view(weights);
  auto widths_h = Kokkos::create_mirror_view(widths);
  auto faces_h = Kokkos::create_mirror_view(left_faces);
  auto state_h = Kokkos::create_mirror_view(state);
  nodes_h(0) = -node;
  nodes_h(1) = node;
  weights_h(0) = 0.5;
  weights_h(1) = 0.5;
  for (int i = 0; i <= n_cells; ++i) {
    faces_h(i) = static_cast<double>(i);
  }
  for (int i = 0; i < n_cells; ++i) {
    widths_h(i) = 1.0;
    for (int q = 0; q < nq; ++q) {
      state_h(i, q, 0) = 2.0 + 3.0 * (i + 0.5 + nodes_h(q));
    }
  }
  for (int q = 0; q < nq; ++q) {
    state_h(0, q, 0) = state_h(1, q, 0);
  }
  Kokkos::deep_copy(nodes, nodes_h);
  Kokkos::deep_copy(weights, weights_h);
  Kokkos::deep_copy(widths, widths_h);
  Kokkos::deep_copy(left_faces, faces_h);
  Kokkos::deep_copy(state, state_h);

  Kokkos::parallel_for(
      "Fu-Shu edge test", 1, KOKKOS_LAMBDA(const int) {
        indicator(0) = athelas::fu_shu_indicator(state, nodes, weights, widths,
                                                 left_faces, 0, 1);
        indicator(1) = athelas::fu_shu_indicator(state, nodes, weights, widths,
                                                 left_faces, 0, 1, true, false);
      });
  Kokkos::fence();
  const auto indicator_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), indicator);
  CHECK(indicator_h(0) > 0.1);
  CHECK(indicator_h(1) == Catch::Approx(0.0).margin(1.0e-14));
}
