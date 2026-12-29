#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>
#include <utility>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "eos/eos_variant.hpp"
#include "opacity/opac_variant.hpp"
#include "radiation/rad_utilities.hpp"
#include "utils/constants.hpp"

namespace {

using athelas::Opacity;
using athelas::radiation::RadHydroSourceDerivatives;
using athelas::radiation::RadHydroSources;
using athelas::radiation::RadSourceInputs;

enum class SourceVariable {
  GasEnergy,
  Velocity,
  RadiationEnergy,
  RadiationFlux
};

// Central differences of the sources, and the round-off error of each.
struct SourcePartials {
  double energy;
  double momentum;
  double energy_error;
  double momentum_error;
};

auto perturb(RadSourceInputs &in, const SourceVariable variable,
             const double amount) -> void {
  switch (variable) {
  case SourceVariable::GasEnergy:
    in.e += amount;
    break;
  case SourceVariable::Velocity:
    in.v += amount;
    break;
  case SourceVariable::RadiationEnergy:
    in.erad += amount;
    break;
  case SourceVariable::RadiationFlux:
    in.frad += amount;
    break;
  }
}

auto value(const RadSourceInputs &in, const SourceVariable variable) -> double {
  switch (variable) {
  case SourceVariable::GasEnergy:
    return in.e;
  case SourceVariable::Velocity:
    return in.v;
  case SourceVariable::RadiationEnergy:
    return in.erad;
  case SourceVariable::RadiationFlux:
    return in.frad;
  }
  return 0.0;
}

auto source_partial(const RadSourceInputs &in, double *lambda,
                    const SourceVariable variable) -> SourcePartials {
  constexpr double relative_step = 2.0e-6;
  const double scale = std::max(std::abs(value(in, variable)), 1.0);
  const double step = relative_step * scale;

  auto plus = in;
  auto minus = in;
  perturb(plus, variable, step);
  perturb(minus, variable, -step);
  const RadHydroSources source_plus(plus, lambda);
  const RadHydroSources source_minus(minus, lambda);
  const double inverse_width = 0.5 / step;
  const auto error = [&](const double a, const double b) {
    return std::numeric_limits<double>::epsilon() * inverse_width *
           (std::abs(a) + std::abs(b));
  };
  return {.energy = (source_plus.s_eg - source_minus.s_eg) * inverse_width,
          .momentum = (source_plus.s_v - source_minus.s_v) * inverse_width,
          .energy_error = error(source_plus.s_eg, source_minus.s_eg),
          .momentum_error = error(source_plus.s_v, source_minus.s_v)};
}

auto check_source_jacobian(const RadSourceInputs &in, double *lambda) -> void {
  const RadHydroSourceDerivatives analytic(in, lambda);
  const std::array variables{
      SourceVariable::GasEnergy,
      SourceVariable::Velocity,
      SourceVariable::RadiationEnergy,
      SourceVariable::RadiationFlux,
  };
  const std::array analytic_energy{
      analytic.dsedeg,
      analytic.dsedv,
      analytic.dseder,
      analytic.dsedfr,
  };
  const std::array analytic_momentum{
      analytic.dsvdeg,
      analytic.dsvdv,
      analytic.dsvder,
      analytic.dsvdfr,
  };

  for (std::size_t k = 0; k < variables.size(); ++k) {
    CAPTURE(k, analytic_energy[k], analytic_momentum[k]);
    const auto numerical = source_partial(in, lambda, variables[k]);
    REQUIRE(analytic_energy[k] == Catch::Approx(numerical.energy)
                                      .epsilon(2.0e-5)
                                      .margin(numerical.energy_error));
    REQUIRE(analytic_momentum[k] == Catch::Approx(numerical.momentum)
                                        .epsilon(2.0e-5)
                                        .margin(numerical.momentum_error));
  }

  // Check RadHydroSourceDerivatives::dEg_dT against a finite difference of
  // the EOS reconstruction sie(T).
  const double temperature = athelas::eos::temperature_from_density_sie(
      *in.eos, in.rho, in.e - 0.5 * in.v * in.v, lambda);
  constexpr double hT = 1.0e-6;
  const double h = hT * temperature;
  const double sie_p = athelas::eos::sie_from_density_temperature(
      *in.eos, in.rho, temperature + h, lambda);
  const double sie_m = athelas::eos::sie_from_density_temperature(
      *in.eos, in.rho, temperature - h, lambda);
  const double dEg_dT_fd = (sie_p - sie_m) / (2.0 * h);
  REQUIRE(analytic.dEg_dT ==
          Catch::Approx(dEg_dT_fd).epsilon(2.0e-5).margin(1.0e-30));
}

TEST_CASE("Radiation source Jacobian matches finite differences",
          "[radiation][source][jacobian]") {
  SECTION("ideal gas, constant opacity") {
    constexpr double rho = 2.0e-7;
    constexpr double temperature = 8.0e5;
    constexpr double velocity = 2.5e7;
    constexpr double flux_factor = 0.31;
    constexpr double equilibrium_fraction = 0.37;

    const athelas::eos::EOS eos = athelas::eos::IdealGas(5.0 / 3.0);
    const Opacity opacity(athelas::Constant(0.23, 0.41));
    const double sie = athelas::eos::sie_from_density_temperature(
        eos, rho, temperature, nullptr);
    const double radiation_energy_density =
        equilibrium_fraction * athelas::constants::a * std::pow(temperature, 4);
    const double specific_radiation_energy = radiation_energy_density / rho;
    const double specific_radiation_flux =
        flux_factor * athelas::constants::c_cgs * specific_radiation_energy;

    const RadSourceInputs in{
        .rho = rho,
        .e = sie + 0.5 * velocity * velocity,
        .v = velocity,
        .erad = specific_radiation_energy,
        .frad = specific_radiation_flux,
        .etot = 0.0,
        .m_tot = 0.0,
        .X = 0.7,
        .Z = 0.02,
        .dt_a_ii = 0.0,
        .eos = &eos,
        .opac = &opacity,
        .kappa_planck = 0.23,
        .kappa_rosseland = 0.41,
    };

    check_source_jacobian(in, nullptr);
  }

  SECTION("Paczynski, frozen composition") {
    constexpr double rho = 1.2559539051366e5;
    constexpr double temperature = 1.2686131662349212e9;
    constexpr double velocity = 8.0e7;
    constexpr double flux_factor = -0.21;
    constexpr double equilibrium_fraction = 1.6;

    const athelas::eos::EOS eos = athelas::eos::Paczynski(1.0e-12, 1.0e-12, 64);
    const Opacity opacity(athelas::Constant(0.16, 0.28));
    athelas::eos::EOSLambda lambda;
    lambda.data[athelas::eos::paczynski_lambda::number_density] =
        3.2495671287613204e22;
    lambda.data[athelas::eos::paczynski_lambda::free_ye] = 0.499828389872625;
    lambda.data[athelas::eos::paczynski_lambda::ybar] = 9.1959724075803901;
    lambda.data[athelas::eos::paczynski_lambda::sigma1] = 0.0;
    lambda.data[athelas::eos::paczynski_lambda::sigma2] = 0.0;
    lambda.data[athelas::eos::paczynski_lambda::sigma3] = 0.0;
    lambda.data[athelas::eos::paczynski_lambda::e_ion_corr] =
        2.8737504676832338e14;
    lambda.data[athelas::eos::EOS_LAMBDA_TEMPERATURE] = temperature;

    const double sie = athelas::eos::sie_from_density_temperature(
        eos, rho, temperature, lambda.ptr());
    const double radiation_energy_density =
        equilibrium_fraction * athelas::constants::a * std::pow(temperature, 4);
    const double specific_radiation_energy = radiation_energy_density / rho;
    const double specific_radiation_flux =
        flux_factor * athelas::constants::c_cgs * specific_radiation_energy;

    const RadSourceInputs in{
        .rho = rho,
        .e = sie + 0.5 * velocity * velocity,
        .v = velocity,
        .erad = specific_radiation_energy,
        .frad = specific_radiation_flux,
        .etot = 0.0,
        .m_tot = 0.0,
        .X = 0.5,
        .Z = 0.02,
        .dt_a_ii = 0.0,
        .eos = &eos,
        .opac = &opacity,
        .kappa_planck = 0.16,
        .kappa_rosseland = 0.28,
    };

    check_source_jacobian(in, lambda.ptr());
  }
}

TEST_CASE("Sources vanish at the moving comoving equilibrium",
          "[radiation][source][equilibrium]") {
  // Radiation in LTE with gas that moves at v: in the comoving frame
  // E_0 = a T^4 and F_0 = 0. The lab moments are the Lorentz transform,
  //   E = gamma^2 E_0 (1 + beta^2 / 3),  F = gamma^2 beta c (4/3) E_0.
  // The exact lab sources are zero. Both sources are the exact transform, so
  // they vanish to round-off for any opacities. With the lab absorption
  // E - a T^4 in place of E_0 - a T^4, the momentum source would leave
  // (kappa_P / kappa_R)(4/3) beta^2 of kappa_R F / c, which is O(1) for
  // kappa_P / kappa_R ~ 1 / beta^2: hence the ratio 1000.
  constexpr double rho = 2.0e-7;
  constexpr double temperature = 8.0e5;
  constexpr double velocity = 4.0e8;
  constexpr double c = athelas::constants::c_cgs;
  constexpr double beta = velocity / c;
  const double gamma2 = 1.0 / (1.0 - beta * beta);
  const double comoving_energy =
      athelas::constants::a * std::pow(temperature, 4);
  const double energy = gamma2 * comoving_energy * (1.0 + beta * beta / 3.0);
  const double flux = gamma2 * beta * c * (4.0 / 3.0) * comoving_energy;

  const athelas::eos::EOS eos = athelas::eos::IdealGas(5.0 / 3.0);
  const double sie = athelas::eos::sie_from_density_temperature(
      eos, rho, temperature, nullptr);

  // (kappa_P, kappa_R): kappa_P / kappa_R = 37.5 and 1000, equal, and
  // scattering only.
  for (const auto &[kappa_planck, kappa_rosseland] :
       {std::pair{30.0, 0.8}, std::pair{800.0, 0.8}, std::pair{1.0, 1.0},
        std::pair{0.0, 0.4}}) {
    const Opacity opacity(athelas::Constant(kappa_planck, kappa_rosseland));
    const RadSourceInputs in{
        .rho = rho,
        .e = sie + 0.5 * velocity * velocity,
        .v = velocity,
        .erad = energy / rho,
        .frad = flux / rho,
        .etot = 0.0,
        .m_tot = 0.0,
        .X = 0.7,
        .Z = 0.02,
        .dt_a_ii = 0.0,
        .eos = &eos,
        .opac = &opacity,
        .kappa_planck = kappa_planck,
        .kappa_rosseland = kappa_rosseland,
    };
    const double kappa = std::max(kappa_planck, kappa_rosseland);
    const RadHydroSources source(in, nullptr);
    REQUIRE(std::abs(source.s_eg) / (c * kappa * energy) < 1.0e-12);
    REQUIRE(std::abs(source.s_v) / (kappa * flux / c) < 1.0e-10);
    // At this state F_0 cancels to round-off. With kappa_P = 0 the analytic
    // d s_v / d e_g is exactly zero and the finite difference is round-off.
    // The scattering-only test checks that Jacobian away from equilibrium.
    if (kappa_planck > 0.0) {
      check_source_jacobian(in, nullptr);
    }
  }
}

TEST_CASE("Scattering-only trapped radiation does not heat the gas",
          "[radiation][source][equilibrium]") {
  // With kappa_P = 0 and a comoving-isotropic field (F_0 = 0), the comoving
  // sources are zero, so the lab-frame sources are zero too. The O(v/c)
  // terms alone leave s_eg = kappa_R v^2 (E + P) / c.
  constexpr double rho = 2.0e-7;
  constexpr double temperature = 8.0e5;
  constexpr double velocity = 4.0e8;
  constexpr double kappa_rosseland = 0.4;
  constexpr double c = athelas::constants::c_cgs;

  const athelas::eos::EOS eos = athelas::eos::IdealGas(5.0 / 3.0);
  const Opacity opacity(athelas::Constant(0.0, kappa_rosseland));
  const double sie = athelas::eos::sie_from_density_temperature(
      eos, rho, temperature, nullptr);
  // Out of LTE: kappa_P = 0 makes the temperature irrelevant to the sources.
  // The lab moments of an isotropic comoving field E_0.
  constexpr double beta = velocity / c;
  const double gamma2 = 1.0 / (1.0 - beta * beta);
  const double comoving_energy =
      0.3 * athelas::constants::a * std::pow(temperature, 4);
  const double radiation_energy_density =
      gamma2 * comoving_energy * (1.0 + beta * beta / 3.0);
  const double radiation_flux =
      gamma2 * beta * c * (4.0 / 3.0) * comoving_energy;

  const RadSourceInputs in{
      .rho = rho,
      .e = sie + 0.5 * velocity * velocity,
      .v = velocity,
      .erad = radiation_energy_density / rho,
      .frad = radiation_flux / rho,
      .etot = 0.0,
      .m_tot = 0.0,
      .X = 0.7,
      .Z = 0.02,
      .dt_a_ii = 0.0,
      .eos = &eos,
      .opac = &opacity,
      .kappa_planck = 0.0,
      .kappa_rosseland = kappa_rosseland,
  };

  const RadHydroSources source(in, nullptr);
  // The scale of the two terms that cancel.
  const double energy_scale =
      kappa_rosseland * std::abs(velocity * radiation_flux) / c;
  REQUIRE(std::abs(source.s_eg) / energy_scale < 1.0e-12);
  REQUIRE(std::abs(source.s_v) / (kappa_rosseland * radiation_flux / c) <
          1.0e-12);
  const double se =
      std::get<0>(athelas::radiation::compute_rad_sources(in, nullptr));
  REQUIRE(std::abs(se) / energy_scale < 1.0e-12);
  check_source_jacobian(in, nullptr);
}

} // namespace
