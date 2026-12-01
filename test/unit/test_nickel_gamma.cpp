#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "Kokkos_Core.hpp"

#include "heating/nickel_package.hpp"

namespace {

using athelas::nickel::gamma_escape_probability;
using athelas::nickel::gamma_optical_depth;
using Catch::Approx;
using HostView = Kokkos::View<double *, Kokkos::HostSpace>;

constexpr double RADIUS = 2.0;
constexpr int N_SHELLS = 40;

// Shells k = 0 .. N_SHELLS - 1 between faces(k) and faces(k + 1), with the
// same attenuation coefficient mu.
auto uniform_sphere(const double mu, const double r_inner = 0.0)
    -> std::pair<HostView, HostView> {
  HostView faces("faces", N_SHELLS + 1);
  HostView attenuation("attenuation", N_SHELLS);
  for (int k = 0; k <= N_SHELLS; ++k) {
    faces(k) = r_inner + ((RADIUS - r_inner) * k / N_SHELLS);
  }
  for (int k = 0; k < N_SHELLS; ++k) {
    attenuation(k) = mu;
  }
  return {faces, attenuation};
}

// Exact path length from r to the surface along cos(theta).
auto chord(const double r, const double cos_theta) -> double {
  const double sin2 = 1.0 - (cos_theta * cos_theta);
  return (-r * cos_theta) + std::sqrt((RADIUS * RADIUS) - (r * r * sin2));
}

} // namespace

TEST_CASE("Gray gamma-ray optical depth in a uniform sphere",
          "[nickel][gamma]") {
  const double mu = 0.5;
  const auto [faces, attenuation] = uniform_sphere(mu);
  const int k_hi = N_SHELLS - 1;

  SECTION("the shell sum is the exact chord for every direction") {
    for (const double r : {0.0, 0.3, 1.0, 1.7, 1.99}) {
      for (const double cos_theta : {1.0, 0.6, 0.0, -0.4, -1.0}) {
        const double tau =
            gamma_optical_depth(r, cos_theta, faces, attenuation, 0, k_hi);
        REQUIRE(tau == Approx(mu * chord(r, cos_theta)).epsilon(1.0e-12));
      }
    }
  }

  SECTION("the escape probability at the center is exp(-mu R)") {
    for (const int n_angles : {1, 8, 33}) {
      const double escape =
          gamma_escape_probability(0.0, n_angles, faces, attenuation, 0, k_hi);
      REQUIRE(escape == Approx(std::exp(-mu * RADIUS)).epsilon(1.0e-12));
    }
  }

  SECTION("the escape probability at the surface matches the closed form") {
    // Outward rays escape. Inward rays cross the chord 2 R |cos(theta)|.
    const double tau_r = 2.0 * mu * RADIUS;
    const double exact = 0.5 * (1.0 + ((1.0 - std::exp(-tau_r)) / tau_r));
    const double escape =
        gamma_escape_probability(RADIUS, 1024, faces, attenuation, 0, k_hi);
    REQUIRE(escape == Approx(exact).epsilon(1.0e-5));
  }
}

TEST_CASE("Gray gamma-ray escape in special configurations",
          "[nickel][gamma]") {
  const int k_hi = N_SHELLS - 1;

  SECTION("a transparent medium gives escape probability 1") {
    const auto [faces, attenuation] = uniform_sphere(0.0);
    REQUIRE(gamma_escape_probability(0.7, 8, faces, attenuation, 0, k_hi) ==
            Approx(1.0).epsilon(1.0e-14));
  }

  SECTION("a hollow core adds no optical depth") {
    const double mu = 0.5;
    const double r_inner = 0.5;
    const auto [faces, attenuation] = uniform_sphere(mu, r_inner);
    // A radial ray inward from the surface crosses the shell twice and the
    // cavity once.
    const double tau =
        gamma_optical_depth(RADIUS, -1.0, faces, attenuation, 0, k_hi);
    REQUIRE(tau == Approx(mu * 2.0 * (RADIUS - r_inner)).epsilon(1.0e-12));
  }

  SECTION("shells with different coefficients add in series") {
    HostView faces("faces", 3);
    HostView attenuation("attenuation", 2);
    faces(0) = 0.0;
    faces(1) = 1.0;
    faces(2) = RADIUS;
    attenuation(0) = 2.0;
    attenuation(1) = 0.25;
    const double tau = gamma_optical_depth(0.0, 1.0, faces, attenuation, 0, 1);
    REQUIRE(tau == Approx((2.0 * 1.0) + (0.25 * (RADIUS - 1.0))));
  }
}
