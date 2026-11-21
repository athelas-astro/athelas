#include <array>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "kokkos_types.hpp"
#include "radiation/implicit_moments_package.hpp"
#include "radiation/newton_coordinates.hpp"
#include "utils/constants.hpp"

namespace {

// The decode predicate of the stage solver: the energy floor.
auto coefficient_admissible(const double scale, const double q,
                            const double floor) -> bool {
  const double b = scale * std::expm1(q);
  return std::isfinite(b) &&
         b >= floor * (1.0 - athelas::radiation::detail::floor_tolerance);
}

} // namespace

TEST_CASE("Feasible step keeps the Newton line above the energy floor",
          "[radiation][feasible_step]") {
  using athelas::radiation::detail::feasible_step;
  constexpr double scale = 1.0e12;
  constexpr double floor = 1.0e-3;
  constexpr double fraction = 0.99;
  const double q = std::log1p(3.0);
  const double b0 = scale * std::expm1(q);

  const auto step = [&](double dq, double alpha_max) {
    return feasible_step(scale, q, dq, floor, fraction, alpha_max);
  };

  // b along the line the trial state takes: linear in b.
  const auto energy = [&](double alpha, double dq) {
    return b0 + alpha * scale * std::exp(q) * dq;
  };

  SECTION("An increasing or small step is not clipped") {
    REQUIRE(step(0.5, 1.0) == 1.0);
    REQUIRE(step(-0.1, 1.0) == 1.0);
  }

  SECTION("A step through the floor keeps the fraction of the slack") {
    const double dq = -2.0;
    const double alpha = step(dq, 1.0);
    REQUIRE(alpha > 0.0);
    REQUIRE(alpha < 1.0);
    REQUIRE(energy(alpha, dq) - floor ==
            Catch::Approx((1.0 - fraction) * (b0 - floor)).epsilon(1.0e-9));
    REQUIRE(coefficient_admissible(scale, std::log1p(energy(alpha, dq) / scale),
                                   floor));
  }

  SECTION("alpha_max caps the step") { REQUIRE(step(0.1, 0.25) == 0.25); }

  SECTION("A coefficient on the floor admits only the decode tolerance") {
    const double qf = std::log1p(floor / scale);
    const double alpha = feasible_step(scale, qf, -1.0, floor, fraction, 1.0);
    REQUIRE(alpha >= 0.0);
    const double bf = scale * std::expm1(qf);
    REQUIRE(coefficient_admissible(
        scale, std::log1p((bf - alpha * scale * std::exp(qf)) / scale), floor));
  }
}

TEST_CASE("Coordinate Jacobian matches a central difference of the decode",
          "[radiation][newton_coordinates]") {
  constexpr int nodes = 2;
  constexpr int size = 4 * nodes;
  constexpr double c = athelas::constants::c_cgs;
  constexpr double scale = 1.0e12;

  // An asymmetric Bernstein-to-nodal matrix, so a transposed index fails.
  constexpr double bern_values[nodes][nodes] = {{0.8, 0.2}, {0.3, 0.7}};

  // Pi = H = 0, so v = -Fr/c^2 and E = -Er. The H step is relative to the
  // energy scale, because E is O(Er).
  const double z_values[nodes][4] = {{std::log1p(3.0), 0.2, 0.0, 0.0},
                                     {std::log1p(0.5), -0.1, 0.0, 0.0}};

  // U(z) of one cell, rows (Er, Fr, v, E) per node.
  const auto decode = [&](const double (&zz)[nodes][4]) {
    std::array<double, size> u{};
    for (int p = 0; p < nodes; ++p) {
      double er = 0.0, fr = 0.0;
      for (int j = 0; j < nodes; ++j) {
        const double b = scale * std::expm1(zz[j][0]);
        er += bern_values[p][j] * b;
        fr += bern_values[p][j] * c * (scale + b) * zz[j][1];
      }
      u[4 * p] = er;
      u[4 * p + 1] = fr;
      u[4 * p + 2] = zz[p][2] - fr / (c * c);
      u[4 * p + 3] = zz[p][3] - er;
    }
    return u;
  };

  athelas::AthelasArray3D<double> jac("jac", 1, size, size);
  athelas::AthelasArray3D<double> z("z", 1, nodes, 4);
  athelas::AthelasArray2D<double> bern("bern", nodes, nodes);
  athelas::AthelasArray1D<double> scales("scale", 1);
  auto z_host = Kokkos::create_mirror_view(z);
  auto bern_host = Kokkos::create_mirror_view(bern);
  auto scale_host = Kokkos::create_mirror_view(scales);
  for (int j = 0; j < nodes; ++j) {
    for (int k = 0; k < 4; ++k) {
      z_host(0, j, k) = z_values[j][k];
    }
    for (int p = 0; p < nodes; ++p) {
      bern_host(p, j) = bern_values[p][j];
    }
  }
  scale_host(0) = scale;
  Kokkos::deep_copy(z, z_host);
  Kokkos::deep_copy(bern, bern_host);
  Kokkos::deep_copy(scales, scale_host);
  Kokkos::parallel_for(
      "Coordinate Jacobian test", 1, KOKKOS_LAMBDA(int) {
        athelas::radiation::detail::fill_coordinate_jacobian(
            jac, z, bern, scales, /*first=*/0, /*block=*/0, nodes);
      });
  auto jac_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jac);

  for (int col = 0; col < size; ++col) {
    const double dz = col % 4 == 3 ? 1.0e-6 * scale : 1.0e-6;
    double plus[nodes][4], minus[nodes][4];
    for (int j = 0; j < nodes; ++j) {
      for (int k = 0; k < 4; ++k) {
        plus[j][k] = minus[j][k] = z_values[j][k];
      }
    }
    plus[col / 4][col % 4] += dz;
    minus[col / 4][col % 4] -= dz;
    const auto up = decode(plus);
    const auto down = decode(minus);
    for (int row = 0; row < size; ++row) {
      const double fd = (up[row] - down[row]) / (2.0 * dz);
      const double exact = jac_host(0, row, col);
      INFO("row " << row << " col " << col);
      REQUIRE(exact == Catch::Approx(fd).epsilon(1.0e-7));
    }
  }
}

TEST_CASE("Physical line trial agrees with the z line to first order",
          "[radiation][feasible_step]") {
  using athelas::radiation::detail::physical_line_trial;
  constexpr double scale = 1.0e12;
  const double q = std::log1p(3.0);
  const double e = scale * std::exp(q);
  const double b = scale * std::expm1(q);
  const double h = 0.2 * b / e;
  const double dq = 1.0e-7, dh = -3.0e-8;
  const auto [qt, ht] = physical_line_trial(scale, q, h, dq, dh, 1.0);
  REQUIRE(qt - q == Catch::Approx(dq).epsilon(1.0e-6));
  REQUIRE(ht - h == Catch::Approx(dh).epsilon(1.0e-5));
}

TEST_CASE("Radiation coordinates encode and decode are inverse maps",
          "[radiation][newton_coordinates]") {
  using athelas::radiation::detail::decode_radiation;
  using athelas::radiation::detail::encode_radiation;
  constexpr double c = athelas::constants::c_cgs;
  constexpr double scale = 1.0e12;

  // Large, comparable and small energies against the scale, with a flux
  // inside the cone.
  for (const double b : {1.0e18, 3.0e12, 1.0e-3}) {
    const double g = -0.4 * c * b;
    const auto z = encode_radiation(scale, b, g);
    const auto coefficients = decode_radiation(scale, z.q, z.h);
    INFO("b " << b);
    REQUIRE(coefficients.b == Catch::Approx(b).epsilon(1.0e-14));
    REQUIRE(coefficients.g == Catch::Approx(g).epsilon(1.0e-14));
    REQUIRE(std::abs(z.h) < b / (scale + b));
  }
}

TEST_CASE("Energy scale stays within its bounds",
          "[radiation][newton_coordinates]") {
  using athelas::radiation::detail::energy_scale;
  using athelas::radiation::detail::energy_scale_bound;
  constexpr double floor = 1.0e-13;
  constexpr double max_er = 1.0e10;

  // S stays within energy_scale_bound of max_er.
  REQUIRE(energy_scale(max_er, 1.0e30 * max_er, floor) ==
          Catch::Approx(max_er / energy_scale_bound).epsilon(1.0e-15));
  REQUIRE(energy_scale(max_er, 1.0e-30 * max_er, floor) ==
          Catch::Approx(max_er * energy_scale_bound).epsilon(1.0e-15));

  // A reserve at or below zero gives the finite upper bound.
  for (const double reserve : {0.0, -1.0e5}) {
    const double s = energy_scale(max_er, reserve, floor);
    INFO("reserve " << reserve);
    REQUIRE(std::isfinite(s));
    REQUIRE(s == Catch::Approx(max_er * energy_scale_bound).epsilon(1.0e-15));
  }

  // S is at least the floor.
  REQUIRE(energy_scale(floor, 1.0e10, floor) == floor);
}

TEST_CASE("Adaptive inner tolerance tightens within configured bounds",
          "[radiation][implicit][newton]") {
  using athelas::radiation::detail::adaptive_inner_rtol;
  constexpr double rtol_min = 1.0e-6;
  constexpr double rtol_max = 1.0e-2;
  constexpr double forcing = 0.25;

  // The request forcing * residual is clamped to [rtol_min, rtol_max].
  REQUIRE(adaptive_inner_rtol(rtol_max, 2.0e-2, forcing, rtol_min,
                              rtol_max) == Catch::Approx(5.0e-3));
  REQUIRE(adaptive_inner_rtol(rtol_max, 1.0e-8, forcing, rtol_min,
                              rtol_max) == rtol_min);
  // A worse outer sweep cannot loosen a tolerance that already tightened.
  REQUIRE(adaptive_inner_rtol(5.0e-3, 1.0, forcing, rtol_min, rtol_max) ==
          Catch::Approx(5.0e-3));
}
