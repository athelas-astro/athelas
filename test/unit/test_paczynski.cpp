#include <cmath>
#include <print>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "eos.hpp"
#include "test_utils.hpp"

#include "eos/eos_variant.hpp"

TEST_CASE("Paczynski EOS", "[paczynski]") {

  using athelas::eos::EOS;
  using athelas::eos::Paczynski;

  // values taken from SNEC
  const double rho_in = 125595.39051366;
  const double temp_in = 1268613166.2349212;
  const double e_in = 91989082019428928.0; // erg / g
  const double ne_in = 3.7531582194195113e28;
  const double N_in = 3.2495671287613204e22;
  const double ybar_in = 9.1959724075803901;
  const double ye_in = 0.499828389872625;
  const double sigma1 = 0.0;
  const double sigma2 = 0.0;
  const double sigma3 = 0.0;
  const double e_ioncorr_in = 287375046768323.38;
  const double pressure_ans = 7.3548947139e21;
  const double ffactor_ans = 1.635712907366;
  const double temp_guess = temp_in + temp_in / 10.0;
  const double cs_ans = std::sqrt(95956495901503152.0);

  // Things for eos
  const double abstol = 1.0e-16;
  const double reltol = 1.0e-16;
  const double max_iters = 100;
  const EOS eos = Paczynski(abstol, reltol, max_iters);
  const double tau = 1.0 / rho_in;
  const double vel = 0.0;
  const double EmT = e_in;
  double lambda[athelas::eos::EOS_LAMBDA_SIZE];
  lambda[athelas::eos::paczynski_lambda::number_density] = N_in;
  lambda[athelas::eos::paczynski_lambda::free_ye] = ye_in;
  lambda[athelas::eos::paczynski_lambda::ybar] = ybar_in;
  lambda[athelas::eos::paczynski_lambda::sigma1] = sigma1;
  lambda[athelas::eos::paczynski_lambda::sigma2] = sigma2;
  lambda[athelas::eos::paczynski_lambda::sigma3] = sigma3;
  lambda[athelas::eos::paczynski_lambda::e_ion_corr] = e_ioncorr_in;
  lambda[athelas::eos::EOS_LAMBDA_TEMPERATURE] = temp_guess;

  // Inputs differ slightly from SNEC so we don't require a strong equality.
  const double tol = 1.0e-2;

  SECTION("Temperature inversion") {
    const double temperature =
        temperature_from_conserved(eos, tau, vel, EmT, lambda);
    REQUIRE(soft_equal(temperature, temp_in, tol));
  }

  SECTION("Computing pressure") {
    const double pressure = pressure_from_conserved(eos, tau, vel, EmT, lambda);
    REQUIRE(soft_equal(pressure_ans, pressure, tol));
    REQUIRE(soft_equal(
        pressure_from_density_temperature(eos, rho_in, temp_in, lambda),
        pressure_ans, tol));
  }

  SECTION("Sound speed") {
    const double cs = sound_speed_from_conserved(eos, tau, vel, EmT, lambda);
    REQUIRE(soft_equal(cs, cs_ans, tol));
  }

  SECTION("Sie from rho pressure") {
    const double pressure = pressure_from_conserved(eos, tau, vel, EmT, lambda);
    const double sie = sie_from_density_pressure(eos, rho_in, pressure, lambda);
    REQUIRE(soft_equal(sie, e_in));
    REQUIRE(soft_equal(
        sie_from_density_temperature(eos, rho_in, temp_in, lambda), e_in, tol));
  }

  SECTION("temperature two ways") {
    const double temperature =
        temperature_from_density_pressure(eos, rho_in, pressure_ans, lambda);
    const double new_temperature =
        temperature_from_density_sie(eos, rho_in, e_in, lambda);
    REQUIRE(soft_equal(temperature, temp_in, tol));
    REQUIRE(soft_equal(temp_in, new_temperature, tol));
    REQUIRE(soft_equal(temperature, new_temperature, tol));
  }
}

TEST_CASE("Paczynski energy floor uses the frozen charge state",
          "[paczynski]") {
  using athelas::eos::Paczynski;

  constexpr double rho = 0.25173665;
  constexpr double number_density = 1.1e22;
  constexpr double free_ye = 0.46;
  constexpr double ybar = 15.0;
  constexpr double eion = 8.0e12;

  athelas::eos::EOSLambda lambda;
  lambda.data[athelas::eos::paczynski_lambda::number_density] = number_density;
  lambda.data[athelas::eos::paczynski_lambda::free_ye] = free_ye;
  lambda.data[athelas::eos::paczynski_lambda::ybar] = ybar;
  lambda.data[athelas::eos::paczynski_lambda::e_ion_corr] = eion;
  const double expected =
      Paczynski::sie_from_density_temperature(rho, 500.0, lambda.ptr());

  const Paczynski eos_default;
  REQUIRE(eos_default.temperature_floor() == 500.0);
  REQUIRE(eos_default.eps_min(rho, lambda.ptr()) ==
          Catch::Approx(expected).epsilon(1.0e-14));

  SECTION("a configured floor moves the minimum energy and the bracket") {
    constexpr double floor = 10.0;
    const athelas::eos::EOS eos = Paczynski(1.0e-12, 1.0e-12, 64, floor);
    const auto &pacz = std::get<Paczynski>(eos);
    REQUIRE(pacz.temperature_floor() == floor);
    REQUIRE(athelas::eos::temperature_floor(eos) == floor);
    REQUIRE(athelas::eos::min_sie(eos, rho, lambda.ptr()) ==
            Catch::Approx(Paczynski::sie_from_density_temperature(rho, floor,
                                                                  lambda.ptr()))
                .epsilon(1.0e-14));

    // A state between the new floor and the old one now inverts instead of
    // saturating at 500 K.
    constexpr double temperature = 50.0;
    lambda.data[athelas::eos::EOS_LAMBDA_TEMPERATURE] = 80.0;
    const double sie =
        Paczynski::sie_from_density_temperature(rho, temperature, lambda.ptr());
    REQUIRE(athelas::eos::temperature_from_density_sie(eos, rho, sie,
                                                       lambda.ptr()) ==
            Catch::Approx(temperature).epsilon(1.0e-8));
  }
}

TEST_CASE("Paczynski pressure combinations avoid intermediate overflow",
          "[paczynski]") {
  using athelas::eos::Paczynski;

  const double degenerate_pressure = Paczynski::p_ed(1.0e200, 2.0e200);
  REQUIRE(std::isfinite(degenerate_pressure));
  REQUIRE(degenerate_pressure ==
          Catch::Approx(1.0e200 / std::sqrt(1.25)).epsilon(1.0e-14));

  const double electron_pressure = Paczynski::p_e(1.0e200, 2.0e200);
  REQUIRE(std::isfinite(electron_pressure));
  REQUIRE(electron_pressure ==
          Catch::Approx(2.0e200 * std::sqrt(1.25)).epsilon(1.0e-14));

  const double small_pressure = Paczynski::p_ed(1.0e-200, 2.0e-200);
  REQUIRE(small_pressure > 0.0);
  REQUIRE(std::isfinite(small_pressure));
}
