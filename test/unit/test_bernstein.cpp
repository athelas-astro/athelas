#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "test_utils.hpp"

#include "basis/bernstein.hpp"
#include "math/quadrature.hpp"

using athelas::basis::bernstein_nodal_maps;

namespace {

// Gauss-Legendre nodes on the reference cell [-0.5, 0.5], the same convention
// as Mesh (math/quadrature.cpp scales the standard nodes by 0.5).
auto reference_nodes(const int n) -> std::vector<double> {
  std::vector<double> nodes(n, 0.0);
  std::vector<double> weights(n, 0.0);
  athelas::math::quadrature::lg_quadrature(n, nodes, weights);
  return nodes;
}

} // namespace

TEST_CASE("Bernstein maps are inverses", "[bernstein]") {
  // n = 1 is the P0 map. It must be the identity, so every P0 result is
  // unchanged by the change of variables.
  for (int n = 1; n <= 4; ++n) {
    const auto nodes = reference_nodes(n);
    std::vector<double> B(n * n);
    std::vector<double> Binv(n * n);
    bernstein_nodal_maps(nodes.data(), n, B.data(), Binv.data());
    if (n == 1) {
      REQUIRE(B[0] == 1.0);
      REQUIRE(Binv[0] == 1.0);
    }

    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < n; ++c) {
        double sum = 0.0;
        for (int m = 0; m < n; ++m) {
          sum += B[(r * n) + m] * Binv[(m * n) + c];
        }
        const double expected = (r == c) ? 1.0 : 0.0;
        REQUIRE(std::abs(sum - expected) < 1.0e-13);
      }
    }
  }
}

TEST_CASE("Control coefficients bound the polynomial where sampled points fail",
          "[bernstein]") {
  // The P2 counterexample: p(eta) = (eta + 0.19)^2 - 0.03 on [-0.5, 0.5] is
  // positive at both faces and at all three Gauss-Legendre nodes, but negative
  // at eta = -0.19. The old sampled point set certifies nothing here; the
  // Bernstein coefficients correctly report a violation.
  const int n = 3;
  const auto nodes = reference_nodes(n);
  const auto p = [](const double eta) {
    return ((eta + 0.19) * (eta + 0.19)) - 0.03;
  };

  REQUIRE(p(-0.5) > 0.0);
  REQUIRE(p(0.5) > 0.0);
  for (int q = 0; q < n; ++q) {
    REQUIRE(p(nodes[q]) > 0.0);
  }
  REQUIRE(p(-0.19) < 0.0);

  std::vector<double> B(n * n);
  std::vector<double> Binv(n * n);
  bernstein_nodal_maps(nodes.data(), n, B.data(), Binv.data());

  std::vector<double> nodal(n);
  for (int q = 0; q < n; ++q) {
    nodal[q] = p(nodes[q]);
  }

  double min_coefficient = 1.0e300;
  for (int j = 0; j < n; ++j) {
    double b_j = 0.0;
    for (int q = 0; q < n; ++q) {
      b_j += Binv[(j * n) + q] * nodal[q];
    }
    min_coefficient = std::min(min_coefficient, b_j);
  }
  REQUIRE(min_coefficient < 0.0);
}
