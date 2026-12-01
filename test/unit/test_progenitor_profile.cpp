#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "constants.hpp"
#include "math/quadrature.hpp"
#include "pgen/progenitor_profile.hpp"

namespace {

using athelas::pgen::progenitor::evaluate_lagrange;
using athelas::pgen::progenitor::limit_positive_spherical;
using athelas::pgen::progenitor::RadialProfile;
using Catch::Approx;

auto discrete_mass(const std::vector<double> &values, const double r_left,
                   const double r_right, const std::vector<double> &nodes,
                   const std::vector<double> &weights) -> double {
  const double width = r_right - r_left;
  const double center = 0.5 * (r_left + r_right);
  double mass = 0.0;
  for (size_t q = 0; q < nodes.size(); ++q) {
    const double r = center + width * nodes[q];
    mass += weights[q] * width * r * r * values[q];
  }
  return athelas::constants::FOURPI * mass;
}

TEST_CASE("Progenitor radial profile validates its mesh",
          "[progenitor][profile]") {
  REQUIRE_THROWS_AS(RadialProfile({1.0}), std::invalid_argument);
  REQUIRE_THROWS_AS(RadialProfile({1.0, 1.0}), std::invalid_argument);
  REQUIRE_THROWS_AS(RadialProfile({2.0, 1.0}), std::invalid_argument);
  REQUIRE_THROWS_AS(RadialProfile({-1.0, 1.0}), std::invalid_argument);
}

TEST_CASE("Progenitor mass integration matches a uniform sphere",
          "[progenitor][profile]") {
  const std::vector<double> radius{1.0, 2.0, 4.0};
  const std::vector<double> density{3.0, 3.0, 3.0};
  const RadialProfile profile(radius);

  const double expected = 4.0 * std::numbers::pi * (std::pow(4.0, 3) - 1.0);
  const double mass = profile.spherical_mass(density, 1.0, 4.0);
  REQUIRE(mass == Approx(expected).epsilon(2.0e-14));
}

TEST_CASE("DG projection preserves spherical mass across profile knots",
          "[progenitor][profile]") {
  const std::vector<double> radius{1.0, 1.7, 2.4, 4.0};
  const std::vector<double> density{5.0, 2.0, 7.0, 3.0};
  const RadialProfile profile(radius);

  for (const int order : {1, 2, 3, 4}) {
    std::vector<double> nodes(order);
    std::vector<double> weights(order);
    athelas::math::quadrature::lg_quadrature(order, nodes, weights);
    auto projected =
        profile.project_spherical(1.2, 3.8, nodes, [&](const double r) {
          return profile.evaluate(density, r);
        });

    REQUIRE(discrete_mass(projected, 1.2, 3.8, nodes, weights) ==
            Approx(profile.spherical_mass(density, 1.2, 3.8)).epsilon(3.0e-13));
  }
}

TEST_CASE("Projection positivity limiter preserves mass",
          "[progenitor][profile]") {
  constexpr int order = 3;
  std::vector<double> nodes(order);
  std::vector<double> weights(order);
  athelas::math::quadrature::lg_quadrature(order, nodes, weights);
  std::vector<double> values{1.0, 3.0, 0.1};
  const double mass_before = discrete_mass(values, 2.0, 5.0, nodes, weights);

  // This nodal polynomial undershoots at the right face.
  REQUIRE(evaluate_lagrange(nodes, values, 0.5) < 0.0);
  limit_positive_spherical(values, 2.0, 5.0, nodes, weights, 1.0e-12);

  REQUIRE(discrete_mass(values, 2.0, 5.0, nodes, weights) ==
          Approx(mass_before).epsilon(3.0e-14));
  REQUIRE(evaluate_lagrange(nodes, values, -0.5) >= 0.0);
  REQUIRE(evaluate_lagrange(nodes, values, 0.5) >= 0.0);
  REQUIRE(*std::min_element(values.begin(), values.end()) >= 0.0);
}

} // namespace
