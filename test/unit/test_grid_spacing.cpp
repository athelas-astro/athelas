#include <algorithm>
#include <cmath>
#include <span>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "test_utils.hpp"

#include "geometry/coordinate_provider.hpp"
#include "geometry/grid_spacing.hpp"

using athelas::grid::CoordinateProvider;
using athelas::grid::fill_edges;
using athelas::grid::RadiusInterp;
using athelas::grid::SpacingType;
using athelas::grid::TanhParams;

namespace {

// max |d ln(dv)| between neighbouring intervals: a grid smoothness metric.
auto max_log_spacing_ratio(std::span<const double> faces) -> double {
  double worst = 0.0;
  for (size_t i = 0; i + 2 < faces.size(); ++i) {
    const double dv_a = faces[i + 1] - faces[i];
    const double dv_b = faces[i + 2] - faces[i + 1];
    worst = std::max(worst, std::abs(std::log(dv_b / dv_a)));
  }
  return worst;
}

// A uniform-density sphere: m = (4/3) pi rho r^3, so m is exactly cubic in r
// and the CubedRadius interpolant should be exact between any two knots.
auto uniform_sphere(const int n, const double r_max)
    -> std::pair<std::vector<double>, std::vector<double>> {
  std::vector<double> r(n);
  std::vector<double> m(n);
  for (int i = 0; i < n; ++i) {
    r[i] = r_max * static_cast<double>(i + 1) / static_cast<double>(n);
    m[i] = r[i] * r[i] * r[i];
  }
  return {r, m};
}

} // namespace

TEST_CASE("Every spacing type gives increasing faces and exact endpoints",
          "[grid]") {
  const double xl = 1.4;
  const double xr = 12.0;
  const int n = 128;
  std::vector<double> edges;
  const std::vector<TanhParams> gradings = {
      {0.0, 0.0}, {0.0, 3.0}, {2.0, 0.0}, {1.0, 3.0}, {4.0, 4.0}};

  for (const auto type :
       {SpacingType::Uniform, SpacingType::Logarithmic, SpacingType::Tanh}) {
    for (const auto &g : gradings) {
      fill_edges(type, xl, xr, n, g, edges);
      // Domain reproduced exactly, whatever the grading.
      REQUIRE(edges[1] == xl);
      REQUIRE(edges[n + 1] == xr);
      for (size_t i = 0; i + 1 < edges.size(); ++i) {
        REQUIRE(edges[i + 1] > edges[i]);
      }
      if (type != SpacingType::Tanh) {
        break; // grading is ignored by the other two
      }
    }
  }
}

TEST_CASE("Tanh grading is uniform at zero and refines the requested end",
          "[grid]") {
  SECTION("zero grading is uniform") {
    // So adding the option changes nothing until it is asked for.
    const double xl = 1.4;
    const double xr = 12.0;
    const int n = 64;
    std::vector<double> tanh_edges;
    std::vector<double> uniform_edges;
    fill_edges(SpacingType::Tanh, xl, xr, n, {0.0, 0.0}, tanh_edges);
    fill_edges(SpacingType::Uniform, xl, xr, n, {}, uniform_edges);
    for (size_t i = 1; i + 1 < tanh_edges.size(); ++i) {
      REQUIRE(std::abs(tanh_edges[i] - uniform_edges[i]) < 1.0e-12 * xr);
    }
  }

  SECTION("grading refines the requested end") {
    const double xl = 0.0;
    const double xr = 1.0;
    const int n = 100;
    std::vector<double> edges;

    fill_edges(SpacingType::Tanh, xl, xr, n, {0.0, 3.0}, edges);
    const double first = edges[2] - edges[1];
    const double last = edges[n + 1] - edges[n];
    REQUIRE(last < first); // outer grading refines toward v_max

    fill_edges(SpacingType::Tanh, xl, xr, n, {3.0, 0.0}, edges);
    REQUIRE((edges[2] - edges[1]) < (edges[n + 1] - edges[n]));
  }

  SECTION("strong grading stays smooth") {
    // The two one-sided tanh maps are composed, so their refinements multiply
    // while the grid stays smooth.
    constexpr int n = 512;
    std::vector<double> edges;
    fill_edges(SpacingType::Tanh, 0.0, 1.0, n, {0.0, 3.0}, edges);
    const double first = edges[2] - edges[1];
    const double last = edges[n + 1] - edges[n];
    REQUIRE(first / last > 10.0);
    REQUIRE(max_log_spacing_ratio(
                std::span<const double>(edges.data() + 1, n + 1)) < 0.05);
  }
}

TEST_CASE("Coordinate provider maps round-trip and invert each other",
          "[grid]") {
  SECTION("its own knots") {
    const auto [r, m] = uniform_sphere(64, 1.0e13);
    const CoordinateProvider p(r, m);
    for (size_t i = 0; i < r.size(); ++i) {
      REQUIRE(std::abs(p.radius_at_value(m[i]) - r[i]) <= 1.0e-9 * r[i]);
      REQUIRE(std::abs(p.value_at_radius(r[i]) - m[i]) <= 1.0e-9 * m[i]);
    }
  }

  SECTION("between knots") {
    // m = r^2 is reproduced by neither interpolant, so this tests that the two
    // directions interpolate in the same quantity, not that either is exact.
    std::vector<double> r(12);
    std::vector<double> m(12);
    for (int i = 0; i < 12; ++i) {
      r[i] = 1.0e8 * std::pow(1.6, i);
      m[i] = r[i] * r[i];
    }
    for (const auto interp :
         {RadiusInterp::CubedRadius, RadiusInterp::Linear}) {
      const CoordinateProvider p(r, m, interp);
      for (int k = 1; k < 200; ++k) {
        const double x = r.front() * std::pow(r.back() / r.front(), k / 200.0);
        REQUIRE(std::abs(p.radius_at_value(p.value_at_radius(x)) / x - 1.0) <
                1.0e-12);
      }
    }
  }
}

TEST_CASE("Cubed-radius interpolation is exact on a uniform-density sphere",
          "[grid]") {
  // This is why the mass provider interpolates r^3 linearly in m rather than
  // r linearly in m: in the outer envelope consecutive profile knots span
  // large factors in radius, and dm = 4 pi r^2 rho dr makes m cubic in r.
  const auto [r, m] = uniform_sphere(8, 1.0e13);
  const CoordinateProvider cubed(r, m, RadiusInterp::CubedRadius);
  const CoordinateProvider linear(r, m, RadiusInterp::Linear);

  double worst_cubed = 0.0;
  double worst_linear = 0.0;
  for (int k = 1; k < 400; ++k) {
    const double frac = static_cast<double>(k) / 400.0;
    const double target = m.front() + (frac * (m.back() - m.front()));
    const double exact = std::cbrt(target);
    worst_cubed = std::max(
        worst_cubed, std::abs(cubed.radius_at_value(target) / exact - 1.0));
    worst_linear = std::max(
        worst_linear, std::abs(linear.radius_at_value(target) / exact - 1.0));
  }
  REQUIRE(worst_cubed < 1.0e-12);
  REQUIRE(worst_linear > 100.0 * worst_cubed);
}

TEST_CASE("Coordinate provider clamps outside its table", "[grid]") {
  // Grid ghost faces land outside [v_min, v_max] by construction, so the
  // clamp must be well defined -- the mesh mirrors ghosts in radius rather
  // than mapping them through here, precisely because this clamps.
  const auto [r, m] = uniform_sphere(16, 1.0e13);
  const CoordinateProvider p(r, m);
  REQUIRE(p.radius_at_value(m.front() * 0.5) == r.front());
  REQUIRE(p.radius_at_value(m.back() * 2.0) == r.back());
  REQUIRE(p.value_at_radius(r.front() * 0.5) == m.front());
  REQUIRE(p.value_at_radius(r.back() * 2.0) == m.back());
}

TEST_CASE("Coordinate provider rejects non-monotone tables", "[grid]") {
  REQUIRE_THROWS(CoordinateProvider({1.0, 2.0, 2.0}, {1.0, 2.0, 3.0}));
  REQUIRE_THROWS(CoordinateProvider({1.0, 2.0, 3.0}, {1.0, 3.0, 2.0}));
  REQUIRE_THROWS(CoordinateProvider({1.0}, {1.0}));
  REQUIRE(CoordinateProvider().empty());
}
