#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <utility>

#include "limiters/slope_limiter_utilities.hpp"

namespace {

// Modal P1 coefficients of f on the element [r_l, r_r]: the reference-element
// average and the slope mode, f = avg + slope * P1(2 eta).
struct P1Modes {
  double avg;
  double slope;
};

auto p1_modes_linear(const double a, const double b, const double r_l,
                     const double r_r) -> P1Modes {
  // f = a + b r
  const double center = 0.5 * (r_l + r_r);
  return {.avg = a + (b * center), .slope = 0.5 * (r_r - r_l) * b};
}

auto p1_modes_even(const double a, const double c, const double r_l,
                   const double r_r) -> P1Modes {
  // f = a + c r^2
  const double center = 0.5 * (r_l + r_r);
  return {.avg = a + (c * ((r_l * r_l) + (r_l * r_r) + (r_r * r_r)) / 3.0),
          .slope = 0.5 * (r_r - r_l) * 2.0 * c * center};
}

} // namespace

TEST_CASE("Slope limiters are one-sided at boundaries", "[bc][limiter]") {
  // Uniform elements of width h with the inner boundary at r = 0. Element 0
  // and nx + 1 are the ghosts. Mode 0 is the average and mode 1 the slope.
  constexpr int nx = 6;
  constexpr double h = 0.5;
  // u[i][mode][variable]; variable 0 is linear (odd through the origin),
  // variable 1 is even.
  double u[nx + 2][2][2];
  for (int i = 0; i < nx + 2; ++i) {
    const double r_l = (i - 1) * h;
    const double r_r = r_l + h;
    const auto lin = p1_modes_linear(0.0, 3.0, r_l, r_r);
    const auto even = p1_modes_even(1.0, 2.0, r_l, r_r);
    u[i][0][0] = lin.avg;
    u[i][1][0] = lin.slope;
    u[i][0][1] = even.avg;
    u[i][1][1] = even.slope;
  }
  // The boundary fill: a mirror at the origin (odd variable 0, even variable
  // 1) and a copy at the outer boundary.
  u[0][0][0] = -u[1][0][0];
  u[0][0][1] = u[1][0][1];
  for (int v = 0; v < 2; ++v) {
    u[nx + 1][0][v] = u[nx][0][v];
  }

  const auto limit = [&](const int i, const int v, const bool one_sided,
                         bool &changed) {
    return athelas::limit_slope_minmod(
        u[i][1][v], u[i - 1][0][v], u[i][0][v], u[i + 1][0][v], h, h, h, 1.0,
        0.0, 1.0e-4, changed, one_sided && i == 1, one_sided && i == nx);
  };

  SECTION("two-sided, the boundary fill flattens the edge elements") {
    bool changed = false;
    // The mirrored even variable at the origin, and both at the copied
    // outer boundary.
    CHECK(limit(1, 1, false, changed) == 0.0);
    CHECK(limit(nx, 0, false, changed) == 0.0);
    CHECK(limit(nx, 1, false, changed) == 0.0);
  }

  SECTION("one-sided, the interior difference alone limits the edge slope") {
    for (const int i : {1, nx}) {
      for (int v = 0; v < 2; ++v) {
        // The interior difference in slope-mode units: half the difference
        // of the averages for elements of equal width.
        const double slope = u[i][1][v];
        const double difference = (i == 1)
                                      ? 0.5 * (u[2][0][v] - u[1][0][v])
                                      : 0.5 * (u[nx][0][v] - u[nx - 1][0][v]);
        const double expected = athelas::MINMOD(slope, difference, difference);
        bool changed = false;
        CHECK(limit(i, v, true, changed) ==
              Catch::Approx(expected).epsilon(1.0e-14));
      }
    }
    // A linear profile keeps its slope at both edges, and the even profile
    // keeps its slope at the origin. (At the outer edge the even profile is
    // convex, and minmod takes the smaller interior difference, as it does
    // for an interior element.)
    for (const auto [i, v] :
         {std::pair{1, 0}, std::pair{nx, 0}, std::pair{1, 1}}) {
      bool changed = true;
      CHECK(limit(i, v, true, changed) ==
            Catch::Approx(u[i][1][v]).epsilon(1.0e-14));
      CHECK_FALSE(changed);
    }
  }

  SECTION("one-sided, the result does not depend on the ghost") {
    bool changed = false;
    const double inner = limit(1, 1, true, changed);
    const double outer = limit(nx, 0, true, changed);
    u[0][0][1] = 1.0e6;
    u[nx + 1][0][0] = -1.0e6;
    CHECK(limit(1, 1, true, changed) == inner);
    CHECK(limit(nx, 0, true, changed) == outer);
  }
}
