#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

#include "kokkos_types.hpp"
#include "limiters/slope_limiter_utilities.hpp"
#include "math/quadrature.hpp"

using athelas::AthelasArray1D;
using athelas::limit_modes_minmod;
using athelas::limit_modes_weno;
using athelas::neighbor_slopes;
using athelas::side_candidate_not_positive;
using athelas::smoothness_indicator;
using athelas::violates_odd_symmetry;
using athelas::weno_weights;
using athelas::WenoModes;
using athelas::WenoParams;

namespace {

constexpr WenoParams params{
    .gamma_l = 0.001, .gamma_i = 0.998, .gamma_r = 0.001, .jump_scale = 0.1};

struct Quadrature {
  AthelasArray1D<double> nodes;
  AthelasArray1D<double> weights;

  explicit Quadrature(const int nq) : nodes("nodes", nq), weights("w", nq) {
    std::vector<double> x(nq);
    std::vector<double> w(nq);
    athelas::math::quadrature::lg_quadrature(nq, x, w);
    auto h_nodes = Kokkos::create_mirror_view(nodes);
    auto h_weights = Kokkos::create_mirror_view(weights);
    for (int q = 0; q < nq; ++q) {
      h_nodes(q) = x[q];
      h_weights(q) = w[q];
    }
    Kokkos::deep_copy(nodes, h_nodes);
    Kokkos::deep_copy(weights, h_weights);
  }
};

// Limit the modes of a cell of width 1 with neighbors of the same width.
auto limit(const WenoModes modes, const double avg_m, const double avg_p,
           const double reference) -> WenoModes {
  constexpr int order = 3;
  const Quadrature quad(order);
  const auto nodes = quad.nodes;
  const auto weights = quad.weights;
  Kokkos::View<WenoModes> result("result");
  Kokkos::parallel_for(
      "test :: limit_modes_weno", Kokkos::RangePolicy<>(0, 1),
      KOKKOS_LAMBDA(int) {
        WenoModes u = modes;
        const auto slopes =
            neighbor_slopes(avg_m, u[0], avg_p, 1.0, 1.0, 1.0, false, false);
        limit_modes_weno(u, order, reference, slopes, 1.0, nodes, weights,
                         params);
        result() = u;
      });
  WenoModes host{};
  Kokkos::deep_copy(host, result);
  return host;
}

} // namespace

TEST_CASE("WENO smoothness indicator", "[limiter][weno]") {
  // For p = a + s P1 + c P2: dp/dxi = s + 3 c xi and d2p/dxi2 = 3 c. With the
  // mean of xi^2 equal to 1/3, beta = 2 (s^2 + 3 c^2) + 8 (9 c^2).
  const Quadrature quad(3);
  const auto nodes = quad.nodes;
  const auto weights = quad.weights;
  constexpr double s = -1.3;
  constexpr double c = 0.4;
  double beta = 0.0;
  Kokkos::parallel_reduce(
      "test :: smoothness_indicator", Kokkos::RangePolicy<>(0, 1),
      KOKKOS_LAMBDA(int, double &b) {
        b += smoothness_indicator(WenoModes{5.0, s, c}, 3, nodes, weights);
      },
      beta);
  REQUIRE(beta == Catch::Approx((2.0 * s * s) + (78.0 * c * c)));
}

TEST_CASE("WENO nonlinear weights", "[limiter][weno]") {
  SECTION("equal indicators give the linear weights") {
    for (const double beta : {0.0, 0.3}) {
      for (const double reference : {0.0, 1.0}) {
        const auto w = weno_weights(beta, beta, beta, reference, params);
        REQUIRE(w.l == Catch::Approx(params.gamma_l));
        REQUIRE(w.i == Catch::Approx(params.gamma_i));
        REQUIRE(w.r == Catch::Approx(params.gamma_r));
      }
    }
  }

  SECTION("the smooth side dominates at a strong jump") {
    const auto w = weno_weights(0.0, 1.0, 1.0, 1.0, params);
    REQUIRE(w.l > 0.99);
    REQUIRE(w.l + w.i + w.r == Catch::Approx(1.0));
  }

  SECTION("a jump equal to jump_scale gives the WENO-Z weights") {
    // beta_l = 0 and beta_i = beta_r / 2, with tau / s^2 = jump_scale^2 / 4.
    constexpr double half_sq = 0.5 * params.jump_scale * params.jump_scale;
    constexpr double beta_r = half_sq / (1.0 - half_sq);
    constexpr double beta_i = 0.5 * beta_r;
    constexpr double tau = 0.5 * beta_r;
    constexpr double eps = 1.0e-6 * (1.0 + beta_r);
    const auto weno_z = [&](const double gamma, const double beta) {
      const double ratio = tau / (eps + beta);
      return gamma * (1.0 + (ratio * ratio));
    };
    const double l = weno_z(params.gamma_l, 0.0);
    const double i = weno_z(params.gamma_i, beta_i);
    const double r = weno_z(params.gamma_r, beta_r);
    const auto w = weno_weights(0.0, beta_i, beta_r, 1.0, params);
    REQUIRE(w.l == Catch::Approx(l / (l + i + r)));
    REQUIRE(w.i == Catch::Approx(i / (l + i + r)));
    REQUIRE(w.r == Catch::Approx(r / (l + i + r)));
  }
}

TEST_CASE("WENO limit of the modes", "[limiter][weno]") {
  SECTION("linear data does not change") {
    // Slope 0.4 per cell: the slope mode is 0.2.
    const auto u = limit({2.0, 0.2, 0.0}, 1.6, 2.4, 2.4);
    REQUIRE(u[0] == 2.0);
    REQUIRE(u[1] == Catch::Approx(0.2));
    REQUIRE(u[2] == Catch::Approx(0.0).margin(1.0e-14));
  }

  SECTION("a cell next to a jump takes the slope of the smooth side") {
    const auto u = limit({1.0, 0.8, 0.3}, 1.0, 2.5, 2.5);
    REQUIRE(u[0] == 1.0);
    REQUIRE(std::abs(u[1]) < 0.01);
    REQUIRE(std::abs(u[2]) < 0.01);
  }

  SECTION("the result does not depend on the units") {
    const auto u = limit({1.0, 0.3, -0.1}, 0.8, 1.9, 1.9);
    for (const double unit : {1.0e-20, 1.0e17}) {
      const auto s = limit({unit, 0.3 * unit, -0.1 * unit}, 0.8 * unit,
                           1.9 * unit, 1.9 * unit);
      REQUIRE(s[1] / unit == Catch::Approx(u[1]).epsilon(1.0e-12));
      REQUIRE(s[2] / unit == Catch::Approx(u[2]).epsilon(1.0e-12));
    }
  }

  SECTION("a constant added to the averages does not change the slope") {
    const auto u = limit({0.0, 0.4, 0.1}, 0.0, 1.0, 1.0);
    const auto s = limit({100.0, 0.4, 0.1}, 100.0, 101.0, 1.0);
    REQUIRE(s[1] == Catch::Approx(u[1]));
    REQUIRE(s[2] == Catch::Approx(u[2]));
  }
}

TEST_CASE("WENO minmod fallback", "[limiter][weno]") {
  // On a uniform mesh the line from a neighbor average is zero at the face of
  // the cell if the averages differ by a factor of three.
  const auto slopes = [](const double avg_p) {
    return neighbor_slopes(1.0, 1.0, avg_p, 1.0, 1.0, 1.0, false, false);
  };
  REQUIRE_FALSE(side_candidate_not_positive(1.0, slopes(2.99), 1.0));
  REQUIRE(side_candidate_not_positive(1.0, slopes(3.01), 1.0));

  WenoModes u{1.0, 0.9, 0.4};
  limit_modes_minmod(
      u, 3, neighbor_slopes(0.6, 1.0, 9.0, 1.0, 1.0, 1.0, false, false), 1.0);
  REQUIRE(u[0] == 1.0);
  REQUIRE(u[1] == Catch::Approx(0.2));
  REQUIRE(u[2] == 0.0);
}

TEST_CASE("WENO odd symmetry at a wall", "[limiter][weno]") {
  // An odd variable with average 1 in the wall cell, and -1 in its ghost.
  const auto inner =
      neighbor_slopes(-1.0, 1.0, 0.2, 1.0, 1.0, 1.0, false, false);
  REQUIRE(violates_odd_symmetry(-0.5, inner, true, false));
  REQUIRE_FALSE(violates_odd_symmetry(0.5, inner, true, false));
  REQUIRE_FALSE(violates_odd_symmetry(0.0, inner, true, false));

  // The mirror image at the outer wall.
  const auto outer =
      neighbor_slopes(0.2, 1.0, -1.0, 1.0, 1.0, 1.0, false, false);
  REQUIRE(violates_odd_symmetry(0.5, outer, false, true));
  REQUIRE_FALSE(violates_odd_symmetry(-0.5, outer, false, true));

  // Both signs are valid without a mirror ghost.
  REQUIRE_FALSE(violates_odd_symmetry(-0.5, inner, false, false));
  REQUIRE_FALSE(violates_odd_symmetry(0.5, inner, false, false));

  // The minmod slope of a cell with the wrong sign is zero.
  WenoModes u{1.0, -0.5, 0.1};
  limit_modes_minmod(u, 3, inner, 1.0);
  REQUIRE(u[0] == 1.0);
  REQUIRE(u[1] == 0.0);
  REQUIRE(u[2] == 0.0);
}
