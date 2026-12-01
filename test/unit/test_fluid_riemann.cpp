#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "fluid/fluid_utilities.hpp"
#include "fluid/thermodynamic_reconstruction.hpp"

namespace {

using athelas::fluid::fluid_side_speeds_with_boundary;
using athelas::fluid::FluidRiemannState;
using athelas::fluid::numerical_flux_gudonov;
using athelas::fluid::numerical_flux_gudonov_positivity;
using athelas::fluid::positive_lagrangian_impedance;
using athelas::fluid::positive_lagrangian_side_speeds;
using athelas::fluid::positive_lagrangian_signal_speed;
using athelas::fluid::specific_internal_energy_at_point;
using Catch::Approx;

TEST_CASE("Shock-aware Godunov flux is consistent, symmetric, and acoustic in "
          "smooth flow",
          "[fluid][riemann]") {
  SECTION("consistency") {
    const FluidRiemannState state{.tau = 0.25, .v = 3.0, .p = 7.0, .cs = 2.0};

    const auto [v_star, p_star] =
        numerical_flux_gudonov_positivity(state, state);

    REQUIRE(v_star == Approx(state.v));
    REQUIRE(p_star == Approx(state.p));
  }

  SECTION("reflection symmetry") {
    const FluidRiemannState left{.tau = 0.7, .v = 4.0, .p = 20.0, .cs = 2.0};
    const FluidRiemannState right{.tau = 1.3, .v = -1.0, .p = 2.0, .cs = 1.5};
    const FluidRiemannState reflected_left{
        .tau = right.tau, .v = -right.v, .p = right.p, .cs = right.cs};
    const FluidRiemannState reflected_right{
        .tau = left.tau, .v = -left.v, .p = left.p, .cs = left.cs};

    const auto [v_star, p_star] =
        numerical_flux_gudonov_positivity(left, right);
    const auto [v_reflected, p_reflected] =
        numerical_flux_gudonov_positivity(reflected_left, reflected_right);

    REQUIRE(v_reflected == Approx(-v_star));
    REQUIRE(p_reflected == Approx(p_star));
  }

  SECTION("acoustic limit") {
    const FluidRiemannState left{.tau = 1.0, .v = 0.05, .p = 1.0, .cs = 3.0};
    const FluidRiemannState right{.tau = 1.2, .v = 0.0, .p = 1.1, .cs = 2.5};

    const auto [v_acoustic, p_acoustic] = numerical_flux_gudonov(left, right);
    const auto [v_positive, p_positive] =
        numerical_flux_gudonov_positivity(left, right);

    REQUIRE(v_positive == Approx(v_acoustic));
    REQUIRE(p_positive == Approx(p_acoustic));
  }
}

TEST_CASE("Shock impedance keeps star volumes positive", "[fluid][riemann]") {
  SECTION("pressure jump") {
    const FluidRiemannState left{.tau = 1.0, .v = 0.0, .p = 1.0, .cs = 1.0};
    const FluidRiemannState right{.tau = 1.0, .v = 0.0, .p = 101.0, .cs = 1.0};
    const double dp = right.p - left.p;
    const double dv = right.v - left.v;
    const double z_left =
        positive_lagrangian_impedance(left.tau, left.cs, dp, dv);
    const double z_right =
        positive_lagrangian_impedance(right.tau, right.cs, -dp, dv);

    const auto [v_star, p_star] =
        numerical_flux_gudonov_positivity(left, right);
    const double tau_left_star = left.tau + (v_star - left.v) / z_left;
    const double tau_right_star = right.tau + (right.v - v_star) / z_right;

    REQUIRE(z_left > std::sqrt(dp / left.tau));
    REQUIRE(tau_left_star > 0.0);
    REQUIRE(tau_right_star > 0.0);
    REQUIRE(p_star > 0.0);

    const double v_acoustic = std::get<0>(numerical_flux_gudonov(left, right));
    const double tau_left_acoustic =
        left.tau + (v_acoustic - left.v) / (left.cs / left.tau);
    REQUIRE(tau_left_acoustic < 0.0);
  }

  SECTION("compression") {
    const FluidRiemannState left{.tau = 1.0, .v = 10.0, .p = 1.0, .cs = 1.0};
    const FluidRiemannState right{.tau = 1.0, .v = 0.0, .p = 1.0, .cs = 1.0};
    const double dp = right.p - left.p;
    const double dv = right.v - left.v;
    const double z_left =
        positive_lagrangian_impedance(left.tau, left.cs, dp, dv);
    const double z_right =
        positive_lagrangian_impedance(right.tau, right.cs, -dp, dv);

    const auto [v_star, p_star] =
        numerical_flux_gudonov_positivity(left, right);
    const double tau_left_star = left.tau + (v_star - left.v) / z_left;
    const double tau_right_star = right.tau + (right.v - v_star) / z_right;

    REQUIRE(z_left > -dv / left.tau);
    REQUIRE(z_right > -dv / right.tau);
    REQUIRE(tau_left_star > 0.0);
    REQUIRE(tau_right_star > 0.0);
    REQUIRE(p_star > left.p);
  }
}

TEST_CASE("Shock-aware signal speeds include compression", "[fluid][riemann]") {
  SECTION("interior face") {
    const FluidRiemannState left{.tau = 1.0, .v = 4.0, .p = 1.0, .cs = 0.1};
    const FluidRiemannState right{.tau = 1.0, .v = -2.0, .p = 1.0, .cs = 0.1};

    REQUIRE(positive_lagrangian_signal_speed(left, right) > 6.0);
  }

  SECTION("reflecting wall") {
    using athelas::bc::BcType;
    Kokkos::Array<athelas::bc::BoundaryConditionData, 2> bcs{
        athelas::bc::BoundaryConditionData(BcType::Reflecting),
        athelas::bc::BoundaryConditionData(BcType::Outflow)};
    const FluidRiemannState ghost{
        .tau = 1.0, .v = -1.0, .p = 1.0e-6, .cs = 1.0e-3};
    const FluidRiemannState interior = ghost;

    const auto speeds =
        fluid_side_speeds_with_boundary(1, 1, 10, bcs, ghost, interior);

    REQUIRE(speeds.right > 2.0);
  }

  SECTION("each side has its own speed at a contact") {
    // A cold, dense cell against a hot, light cell at equal p and v: each
    // side keeps its own sound speed.
    const FluidRiemannState cold{.tau = 1.0e-3, .v = 0.0, .p = 1.0, .cs = 0.01};
    const FluidRiemannState hot{.tau = 10.0, .v = 0.0, .p = 1.0, .cs = 1.0};

    const auto [speed_cold, speed_hot] =
        positive_lagrangian_side_speeds(cold, hot);

    REQUIRE(speed_cold == Approx(0.01));
    REQUIRE(speed_hot == Approx(1.0));
  }
}

TEST_CASE("Primitive face thermodynamics removes the P1 kinetic alias",
          "[fluid][thermodynamics]") {
  Kokkos::View<double ***, Kokkos::HostSpace> phi("phi", 1, 4, 2);
  Kokkos::View<double ***, Kokkos::HostSpace> state("state", 1, 2, 3);

  const double sqrt_three = std::sqrt(3.0);
  phi(0, 3, 0) = 0.5 * (1.0 - sqrt_three);
  phi(0, 3, 1) = 0.5 * (1.0 + sqrt_three);

  constexpr double internal_energy = 10.0;
  state(0, 0, 1) = 0.0;
  state(0, 1, 1) = 2.0;
  state(0, 0, 2) = internal_energy;
  state(0, 1, 2) = internal_energy + 0.5 * 2.0 * 2.0;

  // E_f - v_f^2 / 2 from the face traces, for comparison.
  const double v_face = (phi(0, 3, 0) * state(0, 0, 1)) +
                        (phi(0, 3, 1) * state(0, 1, 1));
  const double energy_face = (phi(0, 3, 0) * state(0, 0, 2)) +
                             (phi(0, 3, 1) * state(0, 1, 2));
  const double conservative = energy_face - (0.5 * v_face * v_face);
  const double primitive =
      specific_internal_energy_at_point(phi, state, 0, 3, 2, 1, 2);

  REQUIRE(primitive == Approx(internal_energy));
  REQUIRE(primitive - conservative == Approx(1.0));
}

} // namespace
