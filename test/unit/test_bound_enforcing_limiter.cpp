#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include <vector>

#include "basis/bernstein.hpp"
#include "basis/polynomial_basis.hpp"
#include "limiters/bound_enforcing_limiter.hpp"
#include "utils/constants.hpp"

TEST_CASE("P1 bound limiters repair invalid faces", "[radiation][limiter]") {
  constexpr int nx = 1;
  constexpr int nq = 2;
  constexpr int nvar = 5;
  constexpr int cell = 1;
  constexpr int idx_tau = 0;
  constexpr int idx_er = 3;
  constexpr int idx_fr = 4;
  constexpr double c = athelas::constants::c_cgs;
  constexpr double radiation_floor = 1.2;

  athelas::AthelasArray3D<double> state("face limiter state", nx + 2, nq, nvar);
  athelas::AthelasArray3D<double> phi("face limiter basis", nx + 2, nq + 2, nq);
  athelas::AthelasArray2D<double> dm_deta("face limiter dm", nx + 2, nq);
  athelas::AthelasArray2D<double> sqrt_gm("face limiter metric", nx + 2,
                                          nq + 2);
  athelas::AthelasArray1D<double> weights("face limiter weights", nq);
  athelas::AthelasArray1D<double> widths("face limiter widths", nx + 2);
  athelas::AthelasArray2D<double> nodal_to_bernstein("face limiter n2b", nq,
                                                     nq);

  auto state_h = Kokkos::create_mirror_view(state);
  auto phi_h = Kokkos::create_mirror_view(phi);
  auto dm_h = Kokkos::create_mirror_view(dm_deta);
  auto weights_h = Kokkos::create_mirror_view(weights);

  const double sqrt_three = std::sqrt(3.0);
  for (int i = 0; i < nx + 2; ++i) {
    // Two-point Gauss-Legendre nodal basis. Columns 0 and 3 are the faces;
    // columns 1 and 2 are the collocation points.
    phi_h(i, 0, 0) = 0.5 * (1.0 + sqrt_three);
    phi_h(i, 0, 1) = 0.5 * (1.0 - sqrt_three);
    phi_h(i, 1, 0) = 1.0;
    phi_h(i, 1, 1) = 0.0;
    phi_h(i, 2, 0) = 0.0;
    phi_h(i, 2, 1) = 1.0;
    phi_h(i, 3, 0) = 0.5 * (1.0 - sqrt_three);
    phi_h(i, 3, 1) = 0.5 * (1.0 + sqrt_three);
    for (int q = 0; q < nq; ++q) {
      dm_h(i, q) = 1.0;
    }
  }
  weights_h(0) = 1.0;
  weights_h(1) = 1.0;

  std::vector<double> nodes = {-0.5 / sqrt_three, 0.5 / sqrt_three};
  std::vector<double> bern(nq * nq);
  std::vector<double> bern_inv(nq * nq);
  athelas::basis::bernstein_nodal_maps(nodes.data(), nq, bern.data(),
                                       bern_inv.data());
  auto n2b_h = Kokkos::create_mirror_view(nodal_to_bernstein);
  for (int r = 0; r < nq; ++r) {
    for (int col = 0; col < nq; ++col) {
      n2b_h(r, col) = bern_inv[(r * nq) + col];
    }
  }
  Kokkos::deep_copy(nodal_to_bernstein, n2b_h);

  // Both nodes are strictly inside the radiation cone. Extrapolation makes
  // the left face invalid, while the cell average remains realizable.
  state_h(cell, 0, idx_tau) = 1.0;
  state_h(cell, 1, idx_tau) = 4.0;
  state_h(cell, 0, idx_er) = 1.0;
  state_h(cell, 1, idx_er) = 2.0;
  state_h(cell, 0, idx_fr) = 0.9 * c;
  state_h(cell, 1, idx_fr) = -1.8 * c;

  Kokkos::deep_copy(state, state_h);
  Kokkos::deep_copy(phi, phi_h);
  Kokkos::deep_copy(dm_deta, dm_h);
  Kokkos::deep_copy(weights, weights_h);

  const double er_avg_before =
      0.5 * (state_h(cell, 0, idx_er) + state_h(cell, 1, idx_er));
  const double fr_avg_before =
      0.5 * (state_h(cell, 0, idx_fr) + state_h(cell, 1, idx_fr));
  const double er_left_before =
      athelas::basis::basis_eval(phi, state, cell, idx_er, 0);
  const double fr_left_before =
      athelas::basis::basis_eval(phi, state, cell, idx_fr, 0);
  REQUIRE(std::abs(fr_left_before) > c * er_left_before);

  const double tau_avg_before =
      0.5 * (state_h(cell, 0, idx_tau) + state_h(cell, 1, idx_tau));
  REQUIRE(athelas::basis::basis_eval(phi, state, cell, idx_tau, 0) < 0.0);

  const athelas::bel::LimiterContext context{
      .phi = phi,
      .nodal_to_bernstein = nodal_to_bernstein,
      .dm_deta = dm_deta,
      .sqrt_gm = sqrt_gm,
      .weights = weights,
      .widths = widths,
      .n_nodes = nq,
      .config = {.specific_volume_floor = 0.2,
                 .specific_radiation_energy_floor = radiation_floor}};
  athelas::bel::limit_specific_volume(state, context);
  athelas::bel::apply_bound_enforcing_limiter_rad(state, context);
  Kokkos::deep_copy(state_h, state);

  const double er_avg_after =
      0.5 * (state_h(cell, 0, idx_er) + state_h(cell, 1, idx_er));
  const double fr_avg_after =
      0.5 * (state_h(cell, 0, idx_fr) + state_h(cell, 1, idx_fr));
  REQUIRE(er_avg_after == Catch::Approx(er_avg_before).epsilon(1.0e-14));
  REQUIRE(fr_avg_after == Catch::Approx(fr_avg_before).epsilon(1.0e-14));
  const double tau_avg_after =
      0.5 * (state_h(cell, 0, idx_tau) + state_h(cell, 1, idx_tau));
  REQUIRE(tau_avg_after == Catch::Approx(tau_avg_before).epsilon(1.0e-14));

  for (int point = 0; point < nq + 2; ++point) {
    const double tau =
        athelas::basis::basis_eval(phi, state, cell, idx_tau, point);
    const double er =
        athelas::basis::basis_eval(phi, state, cell, idx_er, point);
    const double fr =
        athelas::basis::basis_eval(phi, state, cell, idx_fr, point);
    REQUIRE(tau >= 0.2 * (1.0 - 1.0e-12));
    REQUIRE(er >= radiation_floor * (1.0 - 1.0e-12));
    REQUIRE(std::abs(fr) < c * er);
  }

  SECTION("a radiation average outside the flux cone is projected onto it") {
    // An implicit stage at an unresolved front can return f > 1 in the mean.
    // E is kept; F is scaled so the average sits on the cone.
    Kokkos::deep_copy(state_h, state);
    state_h(cell, 0, idx_er) = 2.0;
    state_h(cell, 1, idx_er) = 3.0;
    state_h(cell, 0, idx_fr) = 5.0 * c;
    state_h(cell, 1, idx_fr) = 5.0 * c;
    Kokkos::deep_copy(state, state_h);

    athelas::bel::apply_bound_enforcing_limiter_rad(state, context);
    Kokkos::deep_copy(state_h, state);

    const double e_avg =
        0.5 * (state_h(cell, 0, idx_er) + state_h(cell, 1, idx_er));
    const double f_avg =
        0.5 * (state_h(cell, 0, idx_fr) + state_h(cell, 1, idx_fr));
    const double fmax = context.config.flux_factor_max;
    REQUIRE(e_avg == Catch::Approx(2.5).epsilon(1.0e-14));
    REQUIRE(f_avg <= fmax * c * e_avg * (1.0 + 1.0e-14));
    REQUIRE(f_avg == Catch::Approx(fmax * c * e_avg).epsilon(1.0e-12));
    for (int control = 0; control < nq; ++control) {
      const double er = athelas::basis::bernstein_coefficient(
          nodal_to_bernstein, state, cell, idx_er, control);
      const double fr = athelas::basis::bernstein_coefficient(
          nodal_to_bernstein, state, cell, idx_fr, control);
      REQUIRE(std::abs(fr) <= fmax * c * er * (1.0 + 1.0e-12));
    }
  }

  SECTION("a small negative control is repaired at a large energy scale") {
    constexpr double control_left = -1.0e11;
    constexpr double control_right = 2.0e16 + 1.0e11;
    const double eta_left = -0.5 / sqrt_three;
    const double eta_right = 0.5 / sqrt_three;
    Kokkos::deep_copy(state_h, state);
    state_h(cell, 0, idx_er) =
        (0.5 - eta_left) * control_left + (0.5 + eta_left) * control_right;
    state_h(cell, 1, idx_er) =
        (0.5 - eta_right) * control_left + (0.5 + eta_right) * control_right;
    state_h(cell, 0, idx_fr) = 0.0;
    state_h(cell, 1, idx_fr) = 0.0;
    Kokkos::deep_copy(state, state_h);

    const double average_before =
        0.5 * (state_h(cell, 0, idx_er) + state_h(cell, 1, idx_er));
    athelas::bel::apply_bound_enforcing_limiter_rad(state, context);
    Kokkos::deep_copy(state_h, state);
    const double average_after =
        0.5 * (state_h(cell, 0, idx_er) + state_h(cell, 1, idx_er));

    REQUIRE(average_after == Catch::Approx(average_before).epsilon(1.0e-14));
    for (int control = 0; control < nq; ++control) {
      REQUIRE(athelas::basis::bernstein_coefficient(nodal_to_bernstein, state,
                                                    cell, idx_er, control) >=
              radiation_floor);
    }
  }
}

TEST_CASE("Zhang-Shu lower-bound factor supports small configured floors",
          "[limiter]") {
  SECTION("floor is comparable to the average") {
    constexpr double average = 1.1e-30;
    constexpr double minimum = 0.9e-30;
    constexpr double floor = 1.0e-30;
    const double theta =
        athelas::bel::zhang_shu_theta_lower_bound(average, minimum, floor);
    REQUIRE(theta == Catch::Approx(0.5));
  }

  SECTION("floor is below the resolution of the average") {
    constexpr double average = 1.0e12;
    constexpr double minimum = 0.0;
    constexpr double floor = 1.0e-13;
    const double theta =
        athelas::bel::zhang_shu_theta_lower_bound(average, minimum, floor);
    const double limited = average + theta * (minimum - average);
    REQUIRE(theta < 1.0);
    REQUIRE(limited > floor);
  }
}

TEST_CASE("Quadratic limiting factor is admissible on the whole interval",
          "[limiter]") {
  using athelas::bel::quadratic_admissible_theta;

  // g(theta) = c0 + c1 theta + c2 theta^2.
  const auto g = [](double c0, double c1, double c2, double t) {
    return c0 + (t * (c1 + (t * c2)));
  };

  // Every theta in [0, theta] must satisfy g >= 0, not only theta itself.
  const auto admissible_below = [&](double c0, double c1, double c2,
                                    double theta) {
    constexpr int n = 1000;
    for (int k = 0; k <= n; ++k) {
      if (g(c0, c1, c2, theta * k / n) < 0.0) {
        return false;
      }
    }
    return true;
  };

  SECTION("concave and admissible at both ends: no limiting") {
    REQUIRE(quadratic_admissible_theta(1.0, 0.5, -1.0) == 1.0);
  }

  SECTION("concave with one crossing") {
    // Root at 0.5.
    const double theta = quadratic_admissible_theta(1.0, 0.0, -4.0);
    REQUIRE(theta < 0.5);
    REQUIRE(theta > 0.49);
    REQUIRE(admissible_below(1.0, 0.0, -4.0, theta));
  }

  SECTION("linear crossing") {
    const double theta = quadratic_admissible_theta(1.0, -2.0, 0.0);
    REQUIRE(theta < 0.5);
    REQUIRE(theta > 0.49);
  }

  SECTION("convex and admissible at both ends, negative between") {
    // g = 4 theta^2 - 4 theta + 0.5, roots (2 -+ sqrt(2)) / 4, g(1) = 0.5.
    const double first_root = (2.0 - std::sqrt(2.0)) / 4.0;
    REQUIRE(g(0.5, -4.0, 4.0, 1.0) > 0.0);
    const double theta = quadratic_admissible_theta(0.5, -4.0, 4.0);
    REQUIRE(theta < first_root);
    REQUIRE(theta > 0.98 * first_root);
    REQUIRE(admissible_below(0.5, -4.0, 4.0, theta));
  }

  SECTION("convex and positive on [0, 1]: no limiting") {
    // Minimum 0.75 at theta = 0.5.
    REQUIRE(quadratic_admissible_theta(1.0, -1.0, 1.0) == 1.0);
  }

  SECTION("an inadmissible average collapses to it") {
    REQUIRE(quadratic_admissible_theta(-1.0, 3.0, 0.0) == 0.0);
  }
}
