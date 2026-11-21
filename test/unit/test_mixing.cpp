#include <cmath>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "composition/mixing.hpp"

using athelas::composition::mixing::boxcar_smooth;
using athelas::composition::mixing::BoxcarMethod;
using athelas::composition::mixing::renormalize_simplex;
using athelas::composition::mixing::total_species_mass;

namespace {

// Mass-weighted mean position and standard deviation of species 0, in units
// of the cell-mass coordinate, about the center of cell `origin`.
struct Spread {
  double shift;
  double sigma;
};

auto spread(const std::vector<double> &mass, const std::vector<double> &x,
            const int ncomps, const int origin) -> Spread {
  double edge = 0.0;
  double origin_center = 0.0;
  double total = 0.0;
  double first = 0.0;
  double second = 0.0;
  for (std::size_t i = 0; i < mass.size(); ++i) {
    const double center = edge + (0.5 * mass[i]);
    if (static_cast<int>(i) == origin) {
      origin_center = center;
    }
    const double w = mass[i] * x[(i * ncomps) + 0];
    total += w;
    first += w * center;
    second += w * center * center;
    edge += mass[i];
  }

  const double mean = first / total;

  return {.shift = mean - origin_center,
          .sigma = std::sqrt((second / total) - (mean * mean))};
}

// A thin layer of species 0 in cell `layer`, species 1 elsewhere.
auto layer_profile(const int n, const int layer) -> std::vector<double> {
  std::vector<double> x(static_cast<std::size_t>(n) * 2, 0.0);
  for (int i = 0; i < n; ++i) {
    x[(i * 2) + 0] = (i == layer) ? 1.0 : 0.0;
    x[(i * 2) + 1] = (i == layer) ? 0.0 : 1.0;
  }
  return x;
}

// Cell masses in [0.2, 1.8], fixed and irregular.
auto irregular_grid(const int n) -> std::vector<double> {
  std::vector<double> mass(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    mass[i] = 1.0 + (0.8 * std::sin((1.7 * i) + (0.3 * i * i)));
  }
  return mass;
}

// A grid of `n` cells each of mass `m`.
auto uniform_grid(const int n, const double m) -> std::vector<double> {
  return std::vector<double>(static_cast<std::size_t>(n), m);
}

// Two-species step: species 0 fills the inner `split` cells, species 1 the
// rest. Both are on the simplex everywhere.
auto step_profile(const int n, const int split) -> std::vector<double> {
  std::vector<double> x(static_cast<std::size_t>(n) * 2, 0.0);
  for (int i = 0; i < n; ++i) {
    x[(i * 2) + 0] = (i < split) ? 1.0 : 0.0;
    x[(i * 2) + 1] = (i < split) ? 0.0 : 1.0;
  }
  return x;
}

auto simplex_residual(const std::vector<double> &x, const int n,
                      const int ncomps) -> double {
  double worst = 0.0;
  for (int i = 0; i < n; ++i) {
    double sum = 0.0;
    for (int e = 0; e < ncomps; ++e) {
      sum += x[(i * ncomps) + e];
    }
    worst = std::max(worst, std::abs(sum - 1.0));
  }
  return worst;
}

} // namespace

TEST_CASE("Boxcar identity cases leave the composition unchanged", "[mixing]") {
  SECTION("uniform composition") {
    constexpr int n = 32;
    constexpr int ncomps = 3;
    const auto mass = uniform_grid(n, 1.0);
    std::vector<double> x(static_cast<std::size_t>(n) * ncomps, 0.0);
    for (int i = 0; i < n; ++i) {
      x[(i * ncomps) + 0] = 0.7;
      x[(i * ncomps) + 1] = 0.2;
      x[(i * ncomps) + 2] = 0.1;
    }
    const auto original = x;

    boxcar_smooth(mass, x, ncomps, 5.0, 3);

    for (std::size_t k = 0; k < x.size(); ++k) {
      REQUIRE(x[k] == Catch::Approx(original[k]).margin(1.0e-15));
    }
  }

  SECTION("window narrower than one cell") {
    constexpr int n = 16;
    const auto mass = uniform_grid(n, 1.0);
    auto x = step_profile(n, 8);
    const auto original = x;

    // The window is centered on each cell's midpoint, so a width below the cell
    // mass never reaches a neighbor.
    boxcar_smooth(mass, x, 2, 0.5, 1);

    for (std::size_t k = 0; k < x.size(); ++k) {
      REQUIRE(x[k] == Catch::Approx(original[k]).margin(1.0e-15));
    }
  }

  SECTION("nonpositive width or passes") {
    constexpr int n = 8;
    const auto mass = uniform_grid(n, 1.0);
    const auto original = step_profile(n, 4);

    auto zero_width = original;
    boxcar_smooth(mass, zero_width, 2, 0.0, 3);
    REQUIRE(zero_width == original);

    auto zero_passes = original;
    boxcar_smooth(mass, zero_passes, 2, 5.0, 0);
    REQUIRE(zero_passes == original);
  }
}

TEST_CASE("Boxcar averages by mass", "[mixing]") {
  SECTION("window wider than the domain gives the global mean") {
    constexpr int n = 16;
    constexpr int split = 4;
    const auto mass = uniform_grid(n, 1.0);
    auto x = step_profile(n, split);

    boxcar_smooth(mass, x, 2, 1.0e6, 1);

    const double expected = static_cast<double>(split) / n;
    for (int i = 0; i < n; ++i) {
      REQUIRE(x[(i * 2) + 0] == Catch::Approx(expected).margin(1.0e-14));
      REQUIRE(x[(i * 2) + 1] == Catch::Approx(1.0 - expected).margin(1.0e-14));
    }
  }

  SECTION("nonuniform cell masses") {
    // Cell 1 carries twice the mass of cells 0 and 2. A window covering all
    // three must return the mass-weighted mean, not the arithmetic one.
    const std::vector<double> mass{1.0, 2.0, 1.0};
    std::vector<double> x{1.0, 0.0, 0.0, 1.0, 1.0, 0.0};

    boxcar_smooth(mass, x, 2, 1.0e6, 1);

    const double expected = (1.0 * 1.0 + 2.0 * 0.0 + 1.0 * 1.0) / 4.0;
    for (int i = 0; i < 3; ++i) {
      REQUIRE(x[(i * 2) + 0] == Catch::Approx(expected).margin(1.0e-14));
    }
  }
}

TEST_CASE("Boxcar smooths a step into a centered monotone ramp", "[mixing]") {
  constexpr int n = 64;
  constexpr int split = 32;
  constexpr double delta_m = 8.0;
  const auto mass = uniform_grid(n, 1.0);
  auto x = step_profile(n, split);

  boxcar_smooth(mass, x, 2, delta_m, 1);

  // Monotone decreasing in species 0.
  for (int i = 1; i < n; ++i) {
    REQUIRE(x[(i * 2) + 0] <= x[((i - 1) * 2) + 0] + 1.0e-14);
  }

  // Far from the interface nothing moved.
  REQUIRE(x[(4 * 2) + 0] == Catch::Approx(1.0).margin(1.0e-14));
  REQUIRE(x[(59 * 2) + 0] == Catch::Approx(0.0).margin(1.0e-14));

  // The interface sits between cells 31 and 32, and the ramp is symmetric
  // about it: the two cells straddling it average to 1/2.
  const double straddle = 0.5 * (x[(31 * 2) + 0] + x[(32 * 2) + 0]);
  REQUIRE(straddle == Catch::Approx(0.5).margin(1.0e-13));

  // The transition spans about delta_m in mass, not more.
  int transition = 0;
  for (int i = 0; i < n; ++i) {
    const double v = x[(i * 2) + 0];
    if (v > 1.0e-12 && v < 1.0 - 1.0e-12) {
      ++transition;
    }
  }
  REQUIRE(transition >= 6);
  REQUIRE(transition <= 10);
}

TEST_CASE("Repeated boxcar passes smooth further and stay conservative",
          "[mixing]") {
  constexpr int n = 64;
  constexpr double delta_m = 6.0;
  const auto mass = uniform_grid(n, 1.0);

  auto one = step_profile(n, 32);
  auto four = one;
  const double before = total_species_mass(mass, one, 2, 0);

  boxcar_smooth(mass, one, 2, delta_m, 1);
  boxcar_smooth(mass, four, 2, delta_m, 4);

  // Four passes spread the interface over more cells than one pass.
  auto width = [&](const std::vector<double> &x) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
      const double v = x[(i * 2) + 0];
      if (v > 1.0e-10 && v < 1.0 - 1.0e-10) {
        ++count;
      }
    }
    return count;
  };
  REQUIRE(width(four) > width(one));

  REQUIRE(total_species_mass(mass, four, 2, 0) ==
          Catch::Approx(before).epsilon(1.0e-13));
  REQUIRE(simplex_residual(four, n, 2) < 1.0e-14);
}

TEST_CASE("Simplex renormalization repairs a per-species rescale", "[mixing]") {
  constexpr int n = 4;
  std::vector<double> x{0.5, 0.5, 0.4, 0.6, 0.9, 0.1, 0.2, 0.8};
  // Rescale species 0 only, as restore-totals does, breaking the constraint.
  for (int i = 0; i < n; ++i) {
    x[(i * 2) + 0] *= 1.10;
  }
  REQUIRE(simplex_residual(x, n, 2) > 1.0e-3);

  renormalize_simplex(x, n, 2);

  REQUIRE(simplex_residual(x, n, 2) < 1.0e-15);
}

TEST_CASE("Boxcar sweep identity cases leave the composition unchanged",
          "[mixing]") {
  SECTION("uniform composition") {
    constexpr int n = 32;
    constexpr int ncomps = 3;
    const auto mass = irregular_grid(n);
    std::vector<double> x(static_cast<std::size_t>(n) * ncomps, 0.0);
    for (int i = 0; i < n; ++i) {
      x[(i * ncomps) + 0] = 0.7;
      x[(i * ncomps) + 1] = 0.2;
      x[(i * ncomps) + 2] = 0.1;
    }
    const auto original = x;

    boxcar_smooth(mass, x, ncomps, 5.0, 4, BoxcarMethod::Sweep);

    for (std::size_t k = 0; k < x.size(); ++k) {
      REQUIRE(x[k] == Catch::Approx(original[k]).margin(1.0e-15));
    }
  }

  SECTION("window narrower than one cell") {
    constexpr int n = 16;
    const auto mass = uniform_grid(n, 1.0);
    auto x = step_profile(n, 8);
    const auto original = x;

    // The window starts at each cell's inner edge, so a width below the cell
    // mass never reaches a neighbor.
    boxcar_smooth(mass, x, 2, 0.5, 4, BoxcarMethod::Sweep);

    for (std::size_t k = 0; k < x.size(); ++k) {
      REQUIRE(x[k] == Catch::Approx(original[k]).margin(1.0e-15));
    }
  }
}

TEST_CASE("Boxcar sweep conserves and stays bounded on an irregular grid",
          "[mixing]") {
  constexpr int n = 200;
  const auto mass = irregular_grid(n);

  SECTION("interior step") {
    auto x = step_profile(n, n / 2);
    const double before = total_species_mass(mass, x, 2, 0);

    boxcar_smooth(mass, x, 2, 12.0, 4, BoxcarMethod::Sweep);

    REQUIRE(total_species_mass(mass, x, 2, 0) ==
            Catch::Approx(before).epsilon(1.0e-13));
    REQUIRE(simplex_residual(x, n, 2) < 1.0e-14);
    for (int i = 0; i < n; ++i) {
      REQUIRE(x[(i * 2) + 0] >= -1.0e-15);
      REQUIRE(x[(i * 2) + 0] <= 1.0 + 1.0e-15);
    }
  }

  SECTION("layer at the outer boundary") {
    // The reflected windows fold onto the outermost cells; the update stays
    // a convex combination and conserves the layer.
    auto x = step_profile(n, n - 3);
    const double before = total_species_mass(mass, x, 2, 1);

    boxcar_smooth(mass, x, 2, 12.0, 4, BoxcarMethod::Sweep);

    REQUIRE(total_species_mass(mass, x, 2, 1) ==
            Catch::Approx(before).epsilon(1.0e-13));
    REQUIRE(simplex_residual(x, n, 2) < 1.0e-14);
    for (int i = 0; i < n; ++i) {
      REQUIRE(x[(i * 2) + 1] >= -1.0e-15);
      REQUIRE(x[(i * 2) + 1] <= 1.0 + 1.0e-15);
    }
  }

  SECTION("window wider than the domain") {
    auto x = step_profile(n, n / 4);
    const double before = total_species_mass(mass, x, 2, 0);

    boxcar_smooth(mass, x, 2, 1.0e6, 2, BoxcarMethod::Sweep);

    REQUIRE(total_species_mass(mass, x, 2, 0) ==
            Catch::Approx(before).epsilon(1.0e-13));
    REQUIRE(simplex_residual(x, n, 2) < 1.0e-14);
  }
}
