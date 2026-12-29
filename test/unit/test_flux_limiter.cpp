#include <algorithm>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "basic_types.hpp"
#include "kokkos_types.hpp"
#include "radiation/flux_limiter.hpp"
#include "utils/constants.hpp"

namespace {

namespace flux_limiter = athelas::radiation::flux_limiter;

constexpr double c = athelas::constants::c_cgs;

} // namespace

TEST_CASE("Flux limiter smooth gradient", "[radiation][limiter]") {
  const double dr = 0.5;
  const double s = flux_limiter::smoothing * 10.0 / dr;

  SECTION("zero where the energy is constant") {
    const auto g =
        flux_limiter::smooth_gradient(10.0, 10.0, 10.0, dr, dr, dr, true, true);
    REQUIRE(std::abs(g.value) < 1.0e-12 * s);
  }

  SECTION("bounds against the larger one-sided difference") {
    for (const double e_r : {1.0, 9.0, 10.5, 30.0}) {
      for (const double e_l : {10.0, 4.0, 12.0}) {
        const auto g = flux_limiter::smooth_gradient(e_l, 10.0, e_r, dr, dr, dr,
                                                     true, true);
        const double larger =
            std::max(std::abs(10.0 - e_l), std::abs(e_r - 10.0)) / dr;
        REQUIRE(g.value >= larger - s - 1.0e-12);
        REQUIRE(g.value <= std::pow(2.0, 0.25) * larger + 1.0e-12);
      }
    }
  }

  SECTION("a front one cell wide gives the full jump") {
    const double jump = 9.0;
    const auto g = flux_limiter::smooth_gradient(10.0, 10.0, 10.0 - jump, dr,
                                                 dr, dr, true, true);
    REQUIRE(g.value == Catch::Approx(jump / dr - s));
  }

  SECTION("a missing neighbor does not contribute") {
    const auto with = flux_limiter::smooth_gradient(1.0e3, 10.0, 4.0, dr, dr,
                                                    dr, false, true);
    const auto without =
        flux_limiter::smooth_gradient(0.0, 10.0, 4.0, dr, dr, dr, false, true);
    REQUIRE(with.value == without.value);
    REQUIRE(with.d_left == 0.0);
  }

  SECTION("zero without energy") {
    const auto g =
        flux_limiter::smooth_gradient(1.0, 0.0, 2.0, dr, dr, dr, true, true);
    REQUIRE(g.value == 0.0);
    REQUIRE(g.d_self == 0.0);
  }

  SECTION("derivatives") {
    const double e_l = 12.0;
    const double e = 10.0;
    const double e_r = 7.5;
    const double d_l = 0.4;
    const double d_r = 0.7;
    const auto g =
        flux_limiter::smooth_gradient(e_l, e, e_r, d_l, d_r, dr, true, true);
    const auto value = [&](const double a, const double b, const double z) {
      return flux_limiter::smooth_gradient(a, b, z, d_l, d_r, dr, true, true)
          .value;
    };
    const double h = 1.0e-6;
    REQUIRE(g.d_left ==
            Catch::Approx((value(e_l + h, e, e_r) - value(e_l - h, e, e_r)) /
                          (2.0 * h))
                .epsilon(1e-6));
    REQUIRE(g.d_self ==
            Catch::Approx((value(e_l, e + h, e_r) - value(e_l, e - h, e_r)) /
                          (2.0 * h))
                .epsilon(1e-6));
    REQUIRE(g.d_right ==
            Catch::Approx((value(e_l, e, e_r + h) - value(e_l, e, e_r - h)) /
                          (2.0 * h))
                .epsilon(1e-6));
  }
}

TEST_CASE("Larsen limiter extinction", "[radiation][limiter]") {
  const double sigma = 4.0e-9;

  SECTION("value") {
    for (const double limit : {1.0e-12, 3.0e-9, 4.0e-7}) {
      const auto ext = flux_limiter::larsen_extinction(sigma, limit);
      REQUIRE(sigma + ext.value ==
              Catch::Approx(std::sqrt(sigma * sigma + limit * limit)));
      REQUIRE(ext.value <= limit);
    }
  }

  SECTION("free streaming without Rosseland extinction") {
    const double limit = 3.0e-9;
    REQUIRE(flux_limiter::larsen_extinction(0.0, limit).value ==
            Catch::Approx(limit));
  }

  SECTION("second order in the diffusive limit") {
    // The value is limit^2 / (2 sigma) to leading order, not limit.
    const double limit = 1.0e-4 * sigma;
    REQUIRE(flux_limiter::larsen_extinction(sigma, limit).value ==
            Catch::Approx(limit * limit / (2.0 * sigma)).epsilon(1e-6));
  }

  SECTION("zero without a gradient") {
    const auto ext = flux_limiter::larsen_extinction(sigma, 0.0);
    REQUIRE(ext.value == 0.0);
    REQUIRE(ext.d_sigma_d_limit == 0.0);
    REQUIRE(flux_limiter::larsen_extinction(0.0, 0.0).value == 0.0);
  }

  SECTION("derivative") {
    for (const double limit : {1.0e-10, 3.0e-9, 4.0e-7}) {
      const double h = 1.0e-6 * limit;
      const double fd =
          (flux_limiter::larsen_extinction(sigma, limit + h).value -
           flux_limiter::larsen_extinction(sigma, limit - h).value) /
          (2.0 * h);
      REQUIRE(flux_limiter::larsen_extinction(sigma, limit).d_sigma_d_limit ==
              Catch::Approx(fd).epsilon(1e-6));
    }
  }

  SECTION("free-streaming bound at theta = 1") {
    // Fick's law with the extinction sigma + value, for L = G / (3 E):
    // |F| = c G / (3 (sigma + value)) <= c E, with equality at sigma = 0.
    const double energy = 3.0e4;
    const double gradient = 5.0e-5;
    const double limit = gradient / (3.0 * energy);
    for (const double s : {0.0, 1.0e-12, 4.0e-9, 1.0e-6}) {
      const double total = s + flux_limiter::larsen_extinction(s, limit).value;
      REQUIRE(c * gradient / (3.0 * total) <= c * energy * (1.0 + 1e-12));
    }
  }
}

TEST_CASE("Flux limiter cell limit derivatives", "[radiation][limiter]") {
  // Three spherical cells with one node each.
  constexpr int nx = 3;
  const flux_limiter::FluxLimiter limiter{
      .enabled = true,
      .spherical = true,
      .ib = athelas::IndexRange(nx),
      .evolved = athelas::AthelasArray3D<double>("evolved", nx, 1, 1),
      .theta = athelas::AthelasArray1D<double>("theta", nx),
      .weights = athelas::AthelasArray1D<double>("weights", 1),
      .dm_deta = athelas::AthelasArray2D<double>("dm_deta", nx, 1),
      .x_l = athelas::AthelasArray1D<double>("x_l", nx + 1)};
  const athelas::AthelasArray3D<double> state("state", nx, 1, 1);

  limiter.weights(0) = 1.0;
  for (int i = 0; i < nx; ++i) {
    limiter.evolved(i, 0, 0) = 0.5 + 0.2 * i;
    limiter.theta(i) = 0.8;
    limiter.dm_deta(i, 0) = 2.0 + 0.5 * i;
    limiter.x_l(i + 1) = limiter.x_l(i) + 0.4 + 0.1 * i;
    state(i, 0, 0) = 6.0 + i * i;
  }

  // The derivatives are with respect to the energy of the cell, dm_deta *
  // state.
  const auto limit = limiter.cell_limit(1, state);
  const double derivatives[nx] = {limit.d_left, limit.d_self, limit.d_right};
  for (int k = 0; k < nx; ++k) {
    const double h = 1.0e-5;
    const double u = state(k, 0, 0);
    state(k, 0, 0) = u + h;
    const double plus = limiter.cell_limit(1, state).value;
    state(k, 0, 0) = u - h;
    const double minus = limiter.cell_limit(1, state).value;
    state(k, 0, 0) = u;
    REQUIRE(derivatives[k] * limiter.dm_deta(k, 0) ==
            Catch::Approx((plus - minus) / (2.0 * h)).epsilon(1e-6));
  }
}
