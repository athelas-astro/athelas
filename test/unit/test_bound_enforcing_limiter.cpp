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

TEST_CASE("Internal energy limiter keeps a cell admissible at every point",
          "[fluid][limiter]") {
  // One P1 element with the mass skew of the element at a spherical origin:
  // the r^2 weight puts most of the mass on the outer node. The velocity is
  // linear and the internal energy uniform and small. At the outer face the
  // quadratic in theta is convex, with a vertex near 0.6 where it dips below
  // zero, but every node and face is admissible at theta = 1.
  constexpr int nx = 1;
  constexpr int nq = 2;
  constexpr int cell = 1;
  constexpr int idx_tau = 0;
  constexpr int idx_vel = 1;
  constexpr int idx_ener = 2;

  athelas::AthelasArray3D<double> state("energy limiter state", nx + 2, nq, 3);
  athelas::AthelasArray3D<double> phi("energy limiter basis", nx + 2, nq + 2,
                                      nq);
  athelas::AthelasArray2D<double> dm_deta("energy limiter dm", nx + 2, nq);
  athelas::AthelasArray2D<double> sqrt_gm("energy limiter metric", nx + 2,
                                          nq + 2);
  athelas::AthelasArray1D<double> weights("energy limiter weights", nq);
  athelas::AthelasArray1D<double> widths("energy limiter widths", nx + 2);
  athelas::AthelasArray2D<double> unused("energy limiter unused", nx + 2,
                                         nq + 2);

  auto state_h = Kokkos::create_mirror_view(state);
  auto phi_h = Kokkos::create_mirror_view(phi);
  auto dm_h = Kokkos::create_mirror_view(dm_deta);
  auto weights_h = Kokkos::create_mirror_view(weights);

  const double sqrt_three = std::sqrt(3.0);
  for (int i = 0; i < nx + 2; ++i) {
    phi_h(i, 0, 0) = 0.5 * (1.0 + sqrt_three);
    phi_h(i, 0, 1) = 0.5 * (1.0 - sqrt_three);
    phi_h(i, 1, 0) = 1.0;
    phi_h(i, 1, 1) = 0.0;
    phi_h(i, 2, 0) = 0.0;
    phi_h(i, 2, 1) = 1.0;
    phi_h(i, 3, 0) = 0.5 * (1.0 - sqrt_three);
    phi_h(i, 3, 1) = 0.5 * (1.0 + sqrt_three);
    dm_h(i, 0) = 0.067;
    dm_h(i, 1) = 0.933;
  }
  weights_h(0) = 0.5;
  weights_h(1) = 0.5;
  Kokkos::deep_copy(phi, phi_h);
  Kokkos::deep_copy(dm_deta, dm_h);
  Kokkos::deep_copy(weights, weights_h);

  const athelas::eos::EOS eos = athelas::eos::IdealGas(5.0 / 3.0);
  const athelas::bel::LimiterContext context{.phi = phi,
                                             .dm_deta = dm_deta,
                                             .sqrt_gm = sqrt_gm,
                                             .weights = weights,
                                             .widths = widths,
                                             .n_nodes = nq};

  const double velocity[nq] = {0.00301, 0.01125};
  const auto set_state = [&](const double e_inner, const double e_outer) {
    const double e[nq] = {e_inner, e_outer};
    for (int q = 0; q < nq; ++q) {
      state_h(cell, q, idx_tau) = 1.0;
      state_h(cell, q, idx_vel) = velocity[q];
      state_h(cell, q, idx_ener) = e[q] + (0.5 * velocity[q] * velocity[q]);
    }
    Kokkos::deep_copy(state, state_h);
  };
  const auto internal_energy_at = [&](const int point) {
    double e = 0.0;
    for (int p = 0; p < nq; ++p) {
      e += phi_h(cell, point, p) *
           (state_h(cell, p, idx_ener) -
            (0.5 * state_h(cell, p, idx_vel) * state_h(cell, p, idx_vel)));
    }
    return e;
  };
  const auto limit = [&]() {
    athelas::bel::limit_internal_energy<athelas::IonizationPhysics::Inactive>(
        state, context, eos, unused, unused, unused, unused);
    Kokkos::deep_copy(state_h, state);
  };

  SECTION("admissible at every point: the cell is unchanged") {
    constexpr double e = 1.0e-6;
    set_state(e, e);

    // The outer-face quadratic is convex and negative at its vertex.
    const double mass = dm_h(cell, 0) + dm_h(cell, 1);
    const double v_avg =
        ((dm_h(cell, 0) * velocity[0]) + (dm_h(cell, 1) * velocity[1])) / mass;
    double variance = 0.0;
    double c2 = 0.0;
    for (int p = 0; p < nq; ++p) {
      const double dv = velocity[p] - v_avg;
      variance += dm_h(cell, p) * dv * dv / mass;
      c2 -= 0.5 * phi_h(cell, nq + 1, p) * dv * dv;
    }
    const double c0 = e + (0.5 * variance);
    const double c1 = -c2 - (0.5 * variance);
    REQUIRE(c2 > 0.0);
    REQUIRE(c0 + c1 + c2 == Catch::Approx(e));
    REQUIRE(c0 - (c1 * c1 / (4.0 * c2)) < 0.0);

    limit();
    for (int q = 0; q < nq; ++q) {
      REQUIRE(state_h(cell, q, idx_vel) == velocity[q]);
      REQUIRE(state_h(cell, q, idx_ener) ==
              e + (0.5 * velocity[q] * velocity[q]));
    }
  }

  SECTION("an inadmissible node is limited to admissible at every point") {
    set_state(-2.0e-7, 1.0e-6);
    REQUIRE(internal_energy_at(1) < 0.0);

    limit();
    for (int point = 0; point < nq + 2; ++point) {
      REQUIRE(internal_energy_at(point) >= -1.0e-15);
    }
    REQUIRE(state_h(cell, 0, idx_vel) != velocity[0]);
  }
}

TEST_CASE("Tracer limiter keeps each tracer nonnegative",
          "[tracers][limiter]") {
  // Three P1 cells (1..3) between two ghost cells, two tracers. The node
  // masses are skewed, so the cell average is mass weighted.
  constexpr int nx = 3;
  constexpr int nq = 2;
  constexpr int ntracers = 2;

  athelas::AthelasArray3D<double> tracers("tracers", nx + 2, nq, ntracers);
  athelas::AthelasArray3D<double> phi("tracer limiter basis", nx + 2, nq + 2,
                                      nq);
  athelas::AthelasArray2D<double> dm_deta("tracer limiter dm", nx + 2, nq);
  athelas::AthelasArray2D<double> sqrt_gm("tracer limiter metric", nx + 2,
                                          nq + 2);
  athelas::AthelasArray1D<double> weights("tracer limiter weights", nq);
  athelas::AthelasArray1D<double> widths("tracer limiter widths", nx + 2);

  auto phi_h = Kokkos::create_mirror_view(phi);
  auto dm_h = Kokkos::create_mirror_view(dm_deta);
  auto weights_h = Kokkos::create_mirror_view(weights);
  const double sqrt_three = std::sqrt(3.0);
  for (int i = 0; i < nx + 2; ++i) {
    phi_h(i, 0, 0) = 0.5 * (1.0 + sqrt_three);
    phi_h(i, 0, 1) = 0.5 * (1.0 - sqrt_three);
    phi_h(i, 1, 0) = 1.0;
    phi_h(i, 1, 1) = 0.0;
    phi_h(i, 2, 0) = 0.0;
    phi_h(i, 2, 1) = 1.0;
    phi_h(i, 3, 0) = 0.5 * (1.0 - sqrt_three);
    phi_h(i, 3, 1) = 0.5 * (1.0 + sqrt_three);
    dm_h(i, 0) = 0.067;
    dm_h(i, 1) = 0.933;
  }
  weights_h(0) = 0.5;
  weights_h(1) = 0.5;
  Kokkos::deep_copy(phi, phi_h);
  Kokkos::deep_copy(dm_deta, dm_h);
  Kokkos::deep_copy(weights, weights_h);

  // (cell, tracer) -> nodal values.
  //   cell 1, tracer 0: a negative node;      tracer 1: admissible.
  //   cell 2, tracer 0: admissible;           tracer 1: admissible.
  //   cell 3, tracer 0: a negative left face; tracer 1: a negative right face.
  const double initial[nx + 2][ntracers][nq] = {
      {{-5.0, -5.0}, {-5.0, -5.0}}, // ghost: not limited
      {{-0.2, 1.0}, {0.3, 0.5}},
      {{0.5, 0.7}, {0.2, 0.4}},
      {{0.0, 1.0}, {1.0, 0.0}},
      {{-5.0, -5.0}, {-5.0, -5.0}}, // ghost: not limited
  };
  const bool limited[nx + 2][ntracers] = {{false, false},
                                          {true, false},
                                          {false, false},
                                          {true, true},
                                          {false, false}};

  auto tracers_h = Kokkos::create_mirror_view(tracers);
  for (int i = 0; i < nx + 2; ++i) {
    for (int t = 0; t < ntracers; ++t) {
      for (int q = 0; q < nq; ++q) {
        tracers_h(i, q, t) = initial[i][t][q];
      }
    }
  }
  Kokkos::deep_copy(tracers, tracers_h);

  const athelas::bel::LimiterContext context{.phi = phi,
                                             .dm_deta = dm_deta,
                                             .sqrt_gm = sqrt_gm,
                                             .weights = weights,
                                             .widths = widths,
                                             .n_nodes = nq};
  athelas::bel::limit_nonnegative_scalars(tracers, context);
  Kokkos::deep_copy(tracers_h, tracers);

  const auto average = [&](const double u0, const double u1) {
    return ((weights_h(0) * dm_h(1, 0) * u0) +
            (weights_h(1) * dm_h(1, 1) * u1)) /
           ((weights_h(0) * dm_h(1, 0)) + (weights_h(1) * dm_h(1, 1)));
  };
  for (int i = 0; i < nx + 2; ++i) {
    for (int t = 0; t < ntracers; ++t) {
      INFO("cell " << i << ", tracer " << t);
      const double u0 = tracers_h(i, 0, t);
      const double u1 = tracers_h(i, 1, t);
      if (!limited[i][t]) {
        REQUIRE(u0 == initial[i][t][0]);
        REQUIRE(u1 == initial[i][t][1]);
        continue;
      }
      // The mass-weighted average does not change.
      REQUIRE(average(u0, u1) ==
              Catch::Approx(average(initial[i][t][0], initial[i][t][1]))
                  .epsilon(1.0e-14));
      // Nodes and faces are nonnegative; the limiter stops at the bound (to
      // round-off of the values, which are of order 1).
      double minimum = std::min(u0, u1);
      for (const int point : {0, nq + 1}) {
        minimum = std::min(minimum, (phi_h(i, point, 0) * u0) +
                                        (phi_h(i, point, 1) * u1));
      }
      REQUIRE(minimum >= -1.0e-13);
      REQUIRE(minimum <= 1.0e-13);
    }
  }
}
