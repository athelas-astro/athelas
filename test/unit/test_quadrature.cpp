#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "quadrature.hpp"
#include "test_utils.hpp"

namespace {

// Integral of x^k over the reference cell [-1/2, 1/2].
auto monomial_integral(const int k) -> double {
  return k % 2 == 1 ? 0.0 : 2.0 * std::pow(0.5, k + 1) / (k + 1);
}

} // namespace

TEST_CASE("Gauss-Legendre quadrature on the reference cell", "[quadrature]") {
  SECTION("three-point nodes and weights") {
    std::vector<double> nodes(3);
    std::vector<double> weights(3);
    athelas::math::quadrature::lg_quadrature(3, nodes, weights);
    const double node = 0.5 * std::sqrt(3.0 / 5.0);
    const std::vector<double> nodes_ans = {-node, 0.0, node};
    const std::vector<double> weights_ans = {5.0 / 18.0, 4.0 / 9.0,
                                             5.0 / 18.0};
    for (int i = 0; i < 3; ++i) {
      REQUIRE(soft_equal(nodes[i], nodes_ans[i], 1.0e-14));
      REQUIRE(soft_equal(weights[i], weights_ans[i], 1.0e-14));
    }
  }

  SECTION("n points integrate polynomials up to degree 2n - 1 exactly") {
    for (int n = 1; n <= 8; ++n) {
      std::vector<double> nodes(n);
      std::vector<double> weights(n);
      athelas::math::quadrature::lg_quadrature(n, nodes, weights);
      for (int k = 0; k <= 2 * n - 1; ++k) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
          sum += weights[i] * std::pow(nodes[i], k);
        }
        INFO("n = " << n << ", degree " << k);
        REQUIRE(std::abs(sum - monomial_integral(k)) <= 1.0e-14);
      }
    }
  }
}
