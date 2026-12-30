#include <algorithm>
#include <array>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "radiation/closure.hpp"
#include "radiation/rad_utilities.hpp"
#include "test_utils.hpp"
#include "utils/constants.hpp"

TEST_CASE("LLF damping factor scales only the jump dissipation",
          "[radiation][llf]") {
  using athelas::radiation::llf_flux;
  // u_L = 3, f_L = 11, u_R = 1, f_R = 7, alpha = 5.
  const auto flux = [](const double beta) {
    return llf_flux(3.0, 11.0, 1.0, 7.0, 5.0, beta);
  };

  REQUIRE(soft_equal(flux(1.0), 14.0, 1.0e-15));
  REQUIRE(soft_equal(flux(0.25), 10.25, 1.0e-15));
  REQUIRE(soft_equal(flux(0.0), 9.0, 1.0e-15));
}

TEST_CASE("Closed-form M1 eigenvalues match the general formula and limits",
          "[radiation][llf]") {
  using athelas::constants::c_cgs;
  using athelas::radiation::closure::eddington_factor;
  using athelas::radiation::closure::eddington_factor_prime;
  using athelas::radiation::closure::eigenvalue_with_derivative;
  const double sqrt3 = std::sqrt(3.0);

  SECTION("limits") {
    const auto plus0 = eigenvalue_with_derivative(0.0, +1);
    const auto minus0 = eigenvalue_with_derivative(0.0, -1);
    REQUIRE(soft_equal(plus0.value, c_cgs / sqrt3, 1.0e-15));
    REQUIRE(soft_equal(minus0.value, -c_cgs / sqrt3, 1.0e-15));
    REQUIRE(soft_equal(plus0.d_value_d_reduced_flux, 0.5 * c_cgs, 1.0e-15));
    REQUIRE(soft_equal(minus0.d_value_d_reduced_flux, 0.5 * c_cgs, 1.0e-15));

    // Free streaming: both eigenvalues are c sgn(r).
    REQUIRE(eigenvalue_with_derivative(1.0, +1).value == c_cgs);
    REQUIRE(eigenvalue_with_derivative(1.0, -1).value == c_cgs);
    REQUIRE(eigenvalue_with_derivative(-1.0, +1).value == -c_cgs);
    REQUIRE(eigenvalue_with_derivative(-1.0, -1).value == -c_cgs);

    // Outside the cone the continued closure (chi = 2 f - 1) has both
    // eigenvalues equal to c.
    REQUIRE(eigenvalue_with_derivative(1.3, +1).value == c_cgs);
    REQUIRE(eigenvalue_with_derivative(1.3, -1).value == c_cgs);
    REQUIRE(eigenvalue_with_derivative(1.3, +1).d_value_d_reduced_flux == 0.0);
  }

  SECTION("matches the general formula inside the cone") {
    for (const double r : {-0.95, -0.6, -0.2, 0.1, 0.45, 0.8, 0.99}) {
      const double f = std::abs(r);
      const double chi = eddington_factor(f);
      const double chi_prime = eddington_factor_prime(f);
      const double root =
          std::sqrt(chi_prime * chi_prime - 4.0 * chi_prime * f + 4.0 * chi);
      const double center = chi_prime * (r < 0.0 ? -1.0 : 1.0);
      INFO("r = " << r);
      REQUIRE(soft_equal(eigenvalue_with_derivative(r, +1).value,
                         0.5 * c_cgs * (center + root), 1.0e-13));
      REQUIRE(soft_equal(eigenvalue_with_derivative(r, -1).value,
                         0.5 * c_cgs * (center - root), 1.0e-13));
    }
  }

  SECTION("derivative matches finite differences up to free streaming") {
    // The general discriminant cancels to zero near |r| = 1. The closed form
    // keeps the finite free-streaming derivative (4 -+ 2 sqrt(3)) c.
    for (const double r : {-0.7, 0.0, 0.5, 0.9, 1.0 - 1.0e-6}) {
      for (const int sign : {+1, -1}) {
        // Stay inside the clamp: the eigenvalue is smooth up to |r| = 1.
        const double h = std::min(1.0e-4, 0.5 * (1.0 - std::abs(r)));
        const double finite_difference =
            (eigenvalue_with_derivative(r + h, sign).value -
             eigenvalue_with_derivative(r - h, sign).value) /
            (2.0 * h);
        INFO("r = " << r << ", sign = " << sign);
        REQUIRE(std::abs(
                    eigenvalue_with_derivative(r, sign).d_value_d_reduced_flux -
                    finite_difference) <= 1.0e-6 * c_cgs);
      }
    }
    const double near_one = 1.0 - 1.0e-9;
    REQUIRE(soft_equal(
        eigenvalue_with_derivative(near_one, +1).d_value_d_reduced_flux,
        (4.0 - 2.0 * sqrt3) * c_cgs, 1.0e-6));
    REQUIRE(soft_equal(
        eigenvalue_with_derivative(near_one, -1).d_value_d_reduced_flux,
        (4.0 + 2.0 * sqrt3) * c_cgs, 1.0e-6));
  }
}

TEST_CASE("Radiation LLF flux Jacobian matches finite differences",
          "[radiation][llf][jacobian]") {
  SECTION("wavespeed derivatives inside the cone") {
    using athelas::constants::c_cgs;
    using athelas::math::utils::sgn;
    using athelas::radiation::flux_factor_clamped;
    using athelas::radiation::numerical_flux_llf_rad;
    using athelas::radiation::numerical_flux_llf_rad_jacobian;
    using athelas::radiation::RadState;
    using athelas::radiation::closure::eddington_factor;
    using athelas::radiation::closure::eddington_factor_prime;

    struct TestCase {
      const char *name;
      RadState left;
      RadState right;
      double vstar;
      double beta;
      bool tied;
    };
    const std::array cases{
        // A unique left-state eigenvalue supplies alpha.
        TestCase{.name = "left active",
                 .left = {.E = 2.0, .F = 0.72 * c_cgs * 2.0},
                 .right = {.E = 5.0, .F = -0.18 * c_cgs * 5.0},
                 .vstar = 3.0e7,
                 .beta = 1.0,
                 .tied = false},
        // A unique right-state eigenvalue supplies alpha, with AP damping.
        TestCase{.name = "right active",
                 .left = {.E = 7.0, .F = 0.12 * c_cgs * 7.0},
                 .right = {.E = 3.0, .F = -0.81 * c_cgs * 3.0},
                 .vstar = -4.0e7,
                 .beta = 0.27,
                 .tied = false},
        // Equal reduced fluxes produce an exact left/right max tie. The
        // symmetric generalized derivative divides the gradient between them.
        TestCase{.name = "left-right tie",
                 .left = {.E = 2.0, .F = 0.31 * c_cgs * 2.0},
                 .right = {.E = 40.0, .F = 0.31 * c_cgs * 40.0},
                 .vstar = 2.0e7,
                 .beta = 0.64,
                 .tied = true},
    };

    for (const auto &test_case : cases) {
      const auto jacobian = numerical_flux_llf_rad_jacobian(
          test_case.left, test_case.right, test_case.vstar, test_case.beta);
      // Reference: the general M1 eigenvalue formula (Audit et al. 2002),
      // independent of the closed form in closure::eigenvalue.
      const auto spectral_radius = [&](const RadState &state) {
        const double f = flux_factor_clamped(state.E, state.F);
        const double chi = eddington_factor(f);
        const double chi_prime = eddington_factor_prime(f);
        const double root =
            std::sqrt(chi_prime * chi_prime - 4.0 * chi_prime * f + 4.0 * chi);
        const double center = chi_prime * sgn(state.F);
        return std::array{
            std::abs(0.5 * c_cgs * (center + root) - test_case.vstar),
            std::abs(0.5 * c_cgs * (center - root) - test_case.vstar),
        };
      };
      const auto left_radius = spectral_radius(test_case.left);
      const auto right_radius = spectral_radius(test_case.right);
      const double expected_speed = std::max(
          {left_radius[0], left_radius[1], right_radius[0], right_radius[1]});
      REQUIRE(jacobian.wavespeed.speed ==
              Catch::Approx(expected_speed).epsilon(2.0e-15));

      for (int side = 0; side < 2; ++side) {
        for (int variable = 0; variable < 2; ++variable) {
          const auto state = side == 0 ? test_case.left : test_case.right;
          const double value = variable == 0 ? state.E : state.F;
          const double scale = variable == 0 ? state.E : c_cgs * state.E;
          const double h = (test_case.tied ? 2.0e-7 : 2.0e-6) * scale;

          auto left_plus = test_case.left;
          auto left_minus = test_case.left;
          auto right_plus = test_case.right;
          auto right_minus = test_case.right;
          double *plus = nullptr;
          double *minus = nullptr;
          if (side == 0 && variable == 0) {
            plus = &left_plus.E;
            minus = &left_minus.E;
          } else if (side == 0) {
            plus = &left_plus.F;
            minus = &left_minus.F;
          } else if (variable == 0) {
            plus = &right_plus.E;
            minus = &right_minus.E;
          } else {
            plus = &right_plus.F;
            minus = &right_minus.F;
          }
          *plus = value + h;
          *minus = value - h;

          const auto flux_plus = numerical_flux_llf_rad(
              left_plus, right_plus, test_case.vstar, test_case.beta);
          const auto flux_minus = numerical_flux_llf_rad(
              left_minus, right_minus, test_case.vstar, test_case.beta);
          for (int flux = 0; flux < 2; ++flux) {
            const double finite_difference =
                ((flux == 0 ? flux_plus.e : flux_plus.f) -
                 (flux == 0 ? flux_minus.e : flux_minus.f)) /
                (2.0 * h);
            const double assembled = side == 0 ? jacobian.left[flux][variable]
                                               : jacobian.right[flux][variable];
            const double comparison_scale = std::max(
                {1.0, std::abs(assembled), std::abs(finite_difference)});
            INFO("case = " << test_case.name << ", side = " << side
                           << ", variable = " << variable
                           << ", flux = " << flux);
            // A centered difference through a max() tie has a first-order
            // remainder because each side selects a different active branch.
            REQUIRE(std::abs(assembled - finite_difference) <=
                    (test_case.tied ? 2.0e-5 : 2.0e-8) * comparison_scale);
          }
        }
      }
    }
  }

  SECTION("continued closure past |f| = 1") {
    // Newton may carry a face trace outside the M1 cone. There the closure
    // continues on its tangent, P = 2 |F| / c - E: dP/dE = -1 and
    // dP/dF = 2 sgn(F) / c. The analytic Jacobian must match it.
    using athelas::radiation::numerical_flux_llf_rad;
    using athelas::radiation::numerical_flux_llf_rad_jacobian;
    using athelas::radiation::RadState;
    constexpr double c = athelas::constants::c_cgs;
    const RadState left{.E = 2.0, .F = 1.3 * c * 2.0};
    const RadState right{.E = 5.0, .F = -0.4 * c * 5.0};
    const double vstar = 1.0e7;
    const double beta = 1.0;
    const auto jacobian =
        numerical_flux_llf_rad_jacobian(left, right, vstar, beta);
    for (int side = 0; side < 2; ++side) {
      for (int variable = 0; variable < 2; ++variable) {
        const auto state = side == 0 ? left : right;
        const double h = 1.0e-7 * (variable == 0 ? state.E : c * state.E);
        auto lp = left, lm = left, rp = right, rm = right;
        auto &plus = side == 0 ? lp : rp;
        auto &minus = side == 0 ? lm : rm;
        (variable == 0 ? plus.E : plus.F) += h;
        (variable == 0 ? minus.E : minus.F) -= h;
        const auto fp = numerical_flux_llf_rad(lp, rp, vstar, beta);
        const auto fm = numerical_flux_llf_rad(lm, rm, vstar, beta);
        const std::array<double, 2> fd{(fp.e - fm.e) / (2.0 * h),
                                       (fp.f - fm.f) / (2.0 * h)};
        for (int row = 0; row < 2; ++row) {
          const double analytic = side == 0 ? jacobian.left[row][variable]
                                            : jacobian.right[row][variable];
          CAPTURE(side, variable, row, analytic, fd[row]);
          const double scale = row == 0 ? c : c * c;
          REQUIRE(std::abs(analytic - fd[row]) <=
                  1.0e-6 * (variable == 0 ? scale : scale / c));
        }
      }
    }
  }
}

TEST_CASE("The M1 closure is continuous to first order across the cone",
          "[radiation][closure]") {
  using athelas::radiation::closure::eddington_factor_prime;
  using athelas::radiation::closure::flux_factor;
  namespace closure = athelas::radiation::closure;
  constexpr double c = athelas::constants::c_cgs;
  constexpr double energy = 3.0;
  const auto pressure = [&](const double f) {
    return closure::pressure(energy, f * c * energy);
  };
  const auto d_pressure_dE = [&](const double f) {
    const double h = 1.0e-7 * energy;
    const double flux = f * c * energy;
    return (closure::pressure(energy + h, flux) -
            closure::pressure(energy - h, flux)) /
           (2.0 * h);
  };
  const auto d_pressure_dF = [&](const double f) {
    const double h = 1.0e-7 * c * energy;
    const double flux = f * c * energy;
    return (closure::pressure(energy, flux + h) -
            closure::pressure(energy, flux - h)) /
           (2.0 * h);
  };

  SECTION("on the cone and on the tangent past it") {
    REQUIRE(soft_equal(pressure(1.0), energy, 1.0e-14));
    for (const double f : {1.01, 1.2, 1.6}) {
      CAPTURE(f);
      REQUIRE(soft_equal(pressure(f), (2.0 * f - 1.0) * energy, 1.0e-14));
      REQUIRE(soft_equal(
          eddington_factor_prime(flux_factor(energy, f * c * energy)), 2.0,
          1.0e-14));
      REQUIRE(soft_equal(pressure(-f), pressure(f), 1.0e-14));
    }
  }

  SECTION("the derivatives match on both sides of the cone") {
    // dP/dE -> chi(1) - chi'(1) = -1 and dP/dF -> chi'(1) / c = 2 / c from
    // inside, and the same values outside.
    for (const double f : {1.0 - 1.0e-6, 1.0 + 1.0e-6}) {
      CAPTURE(f);
      REQUIRE(std::abs(d_pressure_dE(f) + 1.0) < 1.0e-4);
      REQUIRE(std::abs(d_pressure_dF(f) * c - 2.0) < 1.0e-4);
    }
  }
}

TEST_CASE("Reflecting radiation boundary imposes zero comoving diffusive flux",
          "[radiation][boundary]") {
  using athelas::Boundary;
  using athelas::bc::BcType;
  using athelas::radiation::boundary_flux_rad;
  using athelas::radiation::RadState;
  namespace closure = athelas::radiation::closure;

  constexpr double energy = 4.0;
  constexpr double velocity = 2.0e7;

  // A stationary reflecting boundary retains the original behavior.
  const auto stationary = boundary_flux_rad(
      Boundary::Exterior, BcType::Reflecting,
      RadState{.E = energy, .F = 0.2 * athelas::constants::c_cgs},
      RadState{.E = 0.0, .F = 0.0}, 0.0);
  REQUIRE(stationary.e == Catch::Approx(0.0).margin(1.0e-14));

  // At a moving boundary, the reflected state is even in E and odd in
  // F_0 = F - (E + P) v. The energy flux is therefore pressure work P v,
  // with no comoving diffusive contribution. Test both equilibrium and a
  // nonequilibrium incident flux.
  for (const double flux : {0.0, (4.0 / 3.0) * velocity * energy,
                            0.1 * athelas::constants::c_cgs * energy}) {
    const RadState interior{.E = energy, .F = flux};
    const double pressure = closure::pressure(interior.E, interior.F);
    const auto reflected = boundary_flux_rad(
        Boundary::Exterior, BcType::Reflecting, interior, interior, velocity);
    REQUIRE(reflected.e == Catch::Approx(pressure * velocity).epsilon(2.0e-14));
  }
}

TEST_CASE("Reflecting boundary Jacobian matches finite differences",
          "[radiation][boundary]") {
  using athelas::Boundary;
  using athelas::bc::BcType;
  using athelas::constants::c_cgs;
  using athelas::radiation::boundary_flux_jacobian;
  using athelas::radiation::boundary_flux_rad;
  using athelas::radiation::RadState;

  constexpr double density = 3.0;
  constexpr double energy = 1.5;
  for (const auto side : {Boundary::Interior, Boundary::Exterior}) {
    // A static wall gives a mirror ghost, so the LLF wavespeed is tied
    // between the two sides. A moving wall breaks the tie.
    for (const double vstar : {0.0, 2.0e8, -2.0e8}) {
      for (const double reduced_flux : {0.1, -0.4, 0.7}) {
        const RadState trace{.E = energy, .F = reduced_flux * c_cgs * energy};
        for (int var = 0; var < 2; ++var) {
          const double h = 1.0e-6 * (var == 0 ? energy : c_cgs * energy);
          const auto probe = [&](const double sign) {
            RadState state = trace;
            (var == 0 ? state.E : state.F) += sign * h;
            return boundary_flux_rad(side, BcType::Reflecting, state, state,
                                     vstar);
          };
          const auto plus = probe(1.0);
          const auto minus = probe(-1.0);
          const double fd_e = density * (plus.e - minus.e) / (2.0 * h);
          const double fd_f = density * (plus.f - minus.f) / (2.0 * h);
          const double jac_e = boundary_flux_jacobian(
              side, BcType::Reflecting, trace, vstar, density, 0, var);
          const double jac_f = boundary_flux_jacobian(
              side, BcType::Reflecting, trace, vstar, density, 1, var);
          const double scale_e = density * (var == 0 ? c_cgs : 1.0);
          const double scale_f = scale_e * c_cgs;
          REQUIRE(jac_e == Catch::Approx(fd_e).margin(1.0e-7 * scale_e));
          REQUIRE(jac_f == Catch::Approx(fd_f).margin(1.0e-7 * scale_f));
        }
      }
    }
  }
}

TEST_CASE("Marshak boundary flux sets one characteristic condition",
          "[radiation][boundary]") {
  using athelas::Boundary;
  using athelas::bc::BcType;
  using athelas::constants::c_cgs;
  using athelas::radiation::boundary_flux_rad;
  using athelas::radiation::RadState;
  namespace closure = athelas::radiation::closure;

  constexpr double e_inc = 4.0;
  const auto marshak = [&](const Boundary side, const RadState &trace) {
    return boundary_flux_rad(side, BcType::Marshak, trace, trace, 0.0, e_inc);
  };

  // A trace that satisfies the Marshak condition F = (c / 2)(E_inc - E) is
  // the boundary state. The flux is then the physical flux of the trace, so
  // the diffusion limit has no boundary layer.
  SECTION("a trace that satisfies the condition gives its own flux") {
    for (const double energy : {0.2 * e_inc, 0.9 * e_inc, 0.999 * e_inc}) {
      const RadState trace{.E = energy, .F = 0.5 * c_cgs * (e_inc - energy)};
      const auto flux = marshak(Boundary::Interior, trace);
      REQUIRE(flux.e == Catch::Approx(trace.F).epsilon(1.0e-13));
      REQUIRE(flux.f ==
              Catch::Approx(c_cgs * c_cgs * closure::pressure(trace.E, trace.F))
                  .epsilon(1.0e-13));
    }
  }

  // A cold medium: only the bath wave enters. The net inflow is bounded by
  // the P1 characteristic value, close to the exact c E_inc / 4.
  SECTION("cold medium") {
    const auto flux = marshak(Boundary::Interior, RadState{.E = 0.0, .F = 0.0});
    const double a = c_cgs / std::sqrt(3.0);
    const double w_in = 0.25 * c_cgs * e_inc / (0.25 * c_cgs + 0.5 * a);
    REQUIRE(flux.e == Catch::Approx(a * w_in).epsilon(1.0e-13));
    REQUIRE(flux.e > 0.25 * c_cgs * e_inc);
    REQUIRE(flux.e < 0.28 * c_cgs * e_inc);
  }

  // Reflection x -> -x: E is even, F is odd, the energy flux is odd, and the
  // momentum flux c^2 P is even.
  SECTION("mirror symmetry between the two sides") {
    for (const double reduced_flux : {-0.7, -0.1, 0.0, 0.3, 0.95}) {
      const double energy = 1.5;
      const double flux = reduced_flux * c_cgs * energy;
      const auto inner =
          marshak(Boundary::Interior, RadState{.E = energy, .F = flux});
      const auto outer =
          marshak(Boundary::Exterior, RadState{.E = energy, .F = -flux});
      REQUIRE(inner.e == Catch::Approx(-outer.e).epsilon(1.0e-13));
      REQUIRE(inner.f == Catch::Approx(outer.f).epsilon(1.0e-13));
    }
  }

  SECTION("analytic Jacobian matches finite differences") {
    using athelas::radiation::boundary_flux_jacobian;
    constexpr double density = 3.0;
    constexpr double energy = 1.5;
    for (const auto side : {Boundary::Interior, Boundary::Exterior}) {
      for (const double vstar : {0.0, 2.0e8}) {
        // Cold, near-equilibrium, and streaming traces. The cold trace gives
        // a boundary state near the cone, where the closure derivative is
        // largest.
        for (const auto &trace :
             {RadState{.E = 1.0e-6 * e_inc, .F = 0.0},
              RadState{.E = energy, .F = 0.1 * c_cgs * energy},
              RadState{.E = energy, .F = -0.8 * c_cgs * energy},
              RadState{.E = energy, .F = 0.9 * c_cgs * energy}}) {
          for (int var = 0; var < 2; ++var) {
            // The boundary state has the size of the bath, not of the trace.
            const double size = std::max(trace.E, e_inc);
            const double h = 1.0e-6 * (var == 0 ? size : c_cgs * size);
            const auto probe = [&](const double sign) {
              RadState state = trace;
              (var == 0 ? state.E : state.F) += sign * h;
              return boundary_flux_rad(side, BcType::Marshak, state, state,
                                       vstar, e_inc);
            };
            const auto plus = probe(1.0);
            const auto minus = probe(-1.0);
            const double fd_e = density * (plus.e - minus.e) / (2.0 * h);
            const double fd_f = density * (plus.f - minus.f) / (2.0 * h);
            const double jac_e = boundary_flux_jacobian(
                side, BcType::Marshak, trace, vstar, density, 0, var, e_inc);
            const double jac_f = boundary_flux_jacobian(
                side, BcType::Marshak, trace, vstar, density, 1, var, e_inc);
            const double scale_e = density * (var == 0 ? c_cgs : 1.0);
            const double scale_f = scale_e * c_cgs;
            REQUIRE(jac_e == Catch::Approx(fd_e).margin(1.0e-7 * scale_e));
            REQUIRE(jac_f == Catch::Approx(fd_f).margin(1.0e-7 * scale_f));
          }
        }
      }
    }
  }
}

TEST_CASE("Perpendicular radiation pressure derivatives match finite "
          "differences",
          "[radiation]") {
  using athelas::constants::c_cgs;
  using athelas::radiation::closure::pressure_perp;
  using athelas::radiation::closure::pressure_perp_with_derivatives;

  constexpr double E = 4.0;
  constexpr double h_E = 1.0e-6 * E;
  constexpr double h_F = 1.0e-6 * c_cgs * E;

  for (const double reduced_flux : {-0.95, -0.4, 0.0, 0.25, 0.85}) {
    const double F = reduced_flux * c_cgs * E;
    const auto pressure = pressure_perp_with_derivatives(E, F);
    const double finite_difference_E =
        (pressure_perp(E + h_E, F) - pressure_perp(E - h_E, F)) / (2.0 * h_E);
    const double finite_difference_F =
        (pressure_perp(E, F + h_F) - pressure_perp(E, F - h_F)) / (2.0 * h_F);

    REQUIRE(pressure.pressure ==
            Catch::Approx(pressure_perp(E, F)).epsilon(1.0e-14));
    REQUIRE(pressure.d_pressure_dE ==
            Catch::Approx(finite_difference_E).epsilon(1.0e-9));
    REQUIRE(pressure.d_pressure_dF ==
            Catch::Approx(finite_difference_F).epsilon(1.0e-9).margin(1.0e-20));
  }
}

TEST_CASE("Free-streaming boundary Jacobian remains one-sided at the "
          "realizability cone",
          "[radiation][boundary][jacobian]") {
  using athelas::Boundary;
  using athelas::bc::BcType;
  using athelas::constants::c_cgs;
  using athelas::radiation::boundary_flux_jacobian;
  using athelas::radiation::RadState;
  using athelas::radiation::closure::eddington_factor;
  using athelas::radiation::closure::eddington_factor_prime;

  constexpr double energy = 4.0;
  constexpr double reduced_flux = 1.0 - 1.0e-10;
  constexpr double velocity = 2.0e8;
  constexpr double density = 3.0;
  const RadState state{.E = energy, .F = reduced_flux * c_cgs * energy};
  const double chi = eddington_factor(reduced_flux);
  const double chi_prime = eddington_factor_prime(reduced_flux);
  const double dP_dE = chi - reduced_flux * chi_prime;
  const double dP_dF = chi_prime / c_cgs;

  const double dFe_dE =
      boundary_flux_jacobian(Boundary::Exterior, BcType::FreeStreaming, state,
                             velocity, density, 0, 0);
  const double dFe_dF =
      boundary_flux_jacobian(Boundary::Exterior, BcType::FreeStreaming, state,
                             velocity, density, 0, 1);
  const double dFf_dE =
      boundary_flux_jacobian(Boundary::Exterior, BcType::FreeStreaming, state,
                             velocity, density, 1, 0);
  const double dFf_dF =
      boundary_flux_jacobian(Boundary::Exterior, BcType::FreeStreaming, state,
                             velocity, density, 1, 1);

  REQUIRE(dFe_dE == Catch::Approx(-density * velocity).epsilon(1.0e-8));
  REQUIRE(dFe_dF == Catch::Approx(density).epsilon(1.0e-8));
  REQUIRE(dFf_dE ==
          Catch::Approx(density * c_cgs * c_cgs * dP_dE).epsilon(1.0e-7));
  REQUIRE(dFf_dF == Catch::Approx(density * (c_cgs * c_cgs * dP_dF - velocity))
                        .epsilon(1.0e-7));
}

TEST_CASE("Hybrid face energy flux is the LLF energy flux at theta = 0",
          "[radiation][sipg]") {
  using athelas::radiation::equilibrium_flux_rad;
  using athelas::radiation::hybrid_face_energy_flux;
  using athelas::radiation::numerical_flux_llf_rad;
  using athelas::radiation::RadState;
  namespace closure = athelas::radiation::closure;
  constexpr double c = athelas::constants::c_cgs;
  const RadState left{.E = 2.0, .F = 0.3 * c * 2.0};
  const RadState right{.E = 1.5, .F = -0.2 * c * 1.5};
  constexpr double v_left = 2.0e7;
  constexpr double v_right = -1.0e7;
  constexpr double vstar = 5.0e6;
  // The scale of the energy flux, for the rounding margin.
  const double scale = c * (left.E + right.E);

  // At theta = 0 the sum G_eq + F_0 must be the M1 flux F - w E. The fluid
  // velocities differ from w, so a wrong G_eq or F_0 changes the sum.
  const double hybrid =
      hybrid_face_energy_flux(left, right, v_left, v_right, vstar, 0.0);
  const double llf = numerical_flux_llf_rad(left, right, vstar).e;
  REQUIRE(hybrid == Catch::Approx(llf).margin(1.0e-14 * scale));

  // On a Lagrangian mesh (w = v) the equilibrium flux is P v.
  const double P = closure::pressure(left.E, left.F);
  REQUIRE(equilibrium_flux_rad(left.E, P, v_left, v_left) ==
          Catch::Approx(P * v_left).epsilon(1.0e-14));
}

TEST_CASE("Equilibrium wavespeed branches and their derivatives",
          "[radiation][sipg]") {
  using athelas::radiation::equilibrium_wavespeed;
  using athelas::radiation::equilibrium_wavespeed_with_derivatives;
  constexpr double v_left = 2.0e7;
  constexpr double v_right = -1.0e7;
  constexpr double vstar = 5.0e6;
  // v_f = 5e6, so the characteristic is (v_f - w) + v_f / 3 = 5e6 / 3.
  constexpr double characteristic = 5.0e6 / 3.0;

  SECTION("material speed, with finite-difference velocity derivatives") {
    constexpr double alpha = 1.0e10;
    const auto speed =
        equilibrium_wavespeed_with_derivatives(alpha, v_left, v_right, vstar);
    REQUIRE(speed.speed == Catch::Approx(characteristic).epsilon(1.0e-14));
    REQUIRE(speed.d_speed_dalpha == 0.0);

    const double h = 1.0e-6 * v_left;
    const double d_left =
        (equilibrium_wavespeed(alpha, v_left + h, v_right, vstar) -
         equilibrium_wavespeed(alpha, v_left - h, v_right, vstar)) /
        (2.0 * h);
    const double d_right =
        (equilibrium_wavespeed(alpha, v_left, v_right + h, vstar) -
         equilibrium_wavespeed(alpha, v_left, v_right - h, vstar)) /
        (2.0 * h);
    // The derivative is 0.5 (1 + 1/3) in floating point. Allow a few ulp.
    REQUIRE(speed.d_speed_dv_left == Catch::Approx(2.0 / 3.0).epsilon(1.0e-14));
    REQUIRE(speed.d_speed_dv_left == Catch::Approx(d_left).epsilon(1.0e-6));
    REQUIRE(speed.d_speed_dv_right == Catch::Approx(d_right).epsilon(1.0e-6));
  }

  SECTION("cap, stagnation, and tie branches") {
    // Cap branch: alpha is below the characteristic, so alpha is the speed.
    const auto cap =
        equilibrium_wavespeed_with_derivatives(1.0e6, v_left, v_right, vstar);
    REQUIRE(cap.speed == 1.0e6);
    REQUIRE(cap.d_speed_dalpha == 1.0);
    REQUIRE(cap.d_speed_dv_left == 0.0);

    // A stagnation point takes the zero subgradient.
    const auto stagnation =
        equilibrium_wavespeed_with_derivatives(1.0e10, 0.0, 0.0, 0.0);
    REQUIRE(stagnation.speed == 0.0);
    REQUIRE(stagnation.d_speed_dalpha == 0.0);
    REQUIRE(stagnation.d_speed_dv_left == 0.0);

    // A tie with the cap averages the two gradients. v = 0 and w = -1.5 give
    // the characteristic 1.5 exactly. Its gradient is (d/dv, d/dalpha) =
    // (2/3, 0). With alpha = 1.5 the cap ties, and the cap gradient is (0, 1).
    const auto cap_tie =
        equilibrium_wavespeed_with_derivatives(1.5, 0.0, 0.0, -1.5);
    REQUIRE(cap_tie.speed == 1.5);
    REQUIRE(cap_tie.d_speed_dv_left == Catch::Approx(1.0 / 3.0));
    REQUIRE(cap_tie.d_speed_dalpha == Catch::Approx(0.5));
  }
}

TEST_CASE("Hybrid face energy flux matches its Jacobian",
          "[radiation][sipg][jacobian]") {
  using athelas::radiation::hybrid_face_energy_flux;
  using athelas::radiation::hybrid_face_energy_flux_jacobian;
  using athelas::radiation::RadState;
  constexpr double c = athelas::constants::c_cgs;
  const RadState left{.E = 2.0, .F = 0.3 * c * 2.0};
  const RadState right{.E = 1.5, .F = -0.2 * c * 1.5};
  constexpr double v_left = 2.0e7;
  constexpr double v_right = -1.0e7;
  constexpr double vstar = 5.0e6;

  // a_eq is on its material branch here, so the velocity columns test its
  // velocity derivatives. The cap branch is tested with a_eq alone.
  // The per-side term is hybrid_energy_flux_jacobian. The one-sided boundary
  // flux uses the same function, so this test also covers it.
  for (const double theta : {0.0, 0.4, 1.0}) {
    const auto jacobian = hybrid_face_energy_flux_jacobian(
        left, right, v_left, v_right, vstar, theta);

    // Variables: 0 = E, 1 = F, 2 = v. Sides: 0 = left, 1 = right.
    const auto flux = [&](const int side, const int variable,
                          const double delta) {
      RadState l = left;
      RadState r = right;
      double vl = v_left;
      double vr = v_right;
      RadState &state = side == 0 ? l : r;
      double &velocity = side == 0 ? vl : vr;
      if (variable == 0) {
        state.E += delta;
      } else if (variable == 1) {
        state.F += delta;
      } else {
        velocity += delta;
      }
      return hybrid_face_energy_flux(l, r, vl, vr, vstar, theta);
    };

    for (int side = 0; side < 2; ++side) {
      const auto &state = side == 0 ? left : right;
      const auto &assembled = side == 0 ? jacobian.left : jacobian.right;
      const std::array<double, 3> derivatives{assembled.d_E, assembled.d_F,
                                              assembled.d_v};
      // Step sizes and the magnitude of each column, for the margin. The
      // flux is linear in v away from the kink of a_eq at zero (here the
      // characteristic is 5e6 / 3), so the velocity step can be large.
      const std::array<double, 3> steps{1.0e-6 * state.E, 1.0e-6 * c * state.E,
                                        1.0e4};
      const std::array<double, 3> scales{c, 1.0, state.E};
      for (int variable = 0; variable < 3; ++variable) {
        const double h = steps[variable];
        const double finite_difference =
            (flux(side, variable, h) - flux(side, variable, -h)) / (2.0 * h);
        INFO("theta = " << theta << ", side = " << side
                        << ", variable = " << variable);
        REQUIRE(derivatives[variable] ==
                Catch::Approx(finite_difference)
                    .epsilon(1.0e-6)
                    .margin(1.0e-8 * scales[variable]));
      }
    }
  }
}

TEST_CASE("Radiation face fluxes match their face-velocity derivatives",
          "[radiation][sipg][jacobian]") {
  using athelas::radiation::equilibrium_wavespeed;
  using athelas::radiation::equilibrium_wavespeed_with_derivatives;
  using athelas::radiation::hybrid_face_energy_flux;
  using athelas::radiation::hybrid_face_energy_flux_jacobian;
  using athelas::radiation::numerical_flux_llf_rad;
  using athelas::radiation::numerical_flux_llf_rad_jacobian;
  using athelas::radiation::RadState;
  constexpr double c = athelas::constants::c_cgs;
  constexpr double v_left = 2.0e7;
  constexpr double v_right = -1.0e7;
  constexpr double vstar = 5.0e6;
  // The fluxes are piecewise linear in vstar away from the branch changes of
  // the speeds, so the step can be large.
  constexpr double h = 1.0e3;

  SECTION("LLF flux, a unique branch and a left-right tie") {
    const std::array<std::array<RadState, 2>, 2> states{{
        {RadState{.E = 2.0, .F = 0.72 * c * 2.0},
         RadState{.E = 5.0, .F = -0.18 * c * 5.0}},
        {RadState{.E = 2.0, .F = 0.31 * c * 2.0},
         RadState{.E = 40.0, .F = 0.31 * c * 40.0}},
    }};
    for (const auto &[left, right] : states) {
      for (const double beta : {1.0, 0.27}) {
        const auto jacobian =
            numerical_flux_llf_rad_jacobian(left, right, vstar, beta);
        const auto plus = numerical_flux_llf_rad(left, right, vstar + h, beta);
        const auto minus = numerical_flux_llf_rad(left, right, vstar - h, beta);
        INFO("E_L = " << left.E << ", beta = " << beta);
        // The difference of the flux row cancels about seven digits of
        // c^2 P.
        REQUIRE(jacobian.d_vstar[0] ==
                Catch::Approx((plus.e - minus.e) / (2.0 * h))
                    .epsilon(1.0e-6)
                    .margin(1.0e-10 * right.E));
        REQUIRE(jacobian.d_vstar[1] ==
                Catch::Approx((plus.f - minus.f) / (2.0 * h))
                    .epsilon(1.0e-6)
                    .margin(1.0e-10 * c * right.E));
      }
    }
  }

  SECTION("equilibrium speed at fixed alpha") {
    // Material branch, with and without smoothing; cap branch.
    for (const double smoothing : {0.0, 2.0e6}) {
      constexpr double alpha = 1.0e10;
      const auto speed = equilibrium_wavespeed_with_derivatives(
          alpha, v_left, v_right, vstar, smoothing);
      const double fd =
          (equilibrium_wavespeed(alpha, v_left, v_right, vstar + h, smoothing) -
           equilibrium_wavespeed(alpha, v_left, v_right, vstar - h,
                                 smoothing)) /
          (2.0 * h);
      INFO("smoothing = " << smoothing);
      REQUIRE(speed.d_speed_dvstar == Catch::Approx(fd).epsilon(1.0e-6));
    }
    const auto cap =
        equilibrium_wavespeed_with_derivatives(1.0e6, v_left, v_right, vstar);
    REQUIRE(cap.d_speed_dvstar == 0.0);
  }

  SECTION("hybrid energy flux") {
    const RadState left{.E = 2.0, .F = 0.3 * c * 2.0};
    const RadState right{.E = 1.5, .F = -0.2 * c * 1.5};
    for (const double smoothing : {0.0, 2.0e6}) {
      for (const double theta : {0.0, 0.4, 1.0}) {
        const auto jacobian = hybrid_face_energy_flux_jacobian(
            left, right, v_left, v_right, vstar, theta, smoothing);
        const double fd =
            (hybrid_face_energy_flux(left, right, v_left, v_right, vstar + h,
                                     theta, smoothing) -
             hybrid_face_energy_flux(left, right, v_left, v_right, vstar - h,
                                     theta, smoothing)) /
            (2.0 * h);
        INFO("theta = " << theta << ", smoothing = " << smoothing);
        REQUIRE(jacobian.d_vstar ==
                Catch::Approx(fd).epsilon(1.0e-6).margin(1.0e-10 * left.E));
      }
    }
  }
}
