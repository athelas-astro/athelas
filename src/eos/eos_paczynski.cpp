#include <cmath>

#include "eos/eos.hpp"
#include "solvers/root_finders.hpp"
#include "utils/constants.hpp"

namespace athelas::eos {

/**
 * @brief Paczynski pressure from density and temperature
 */
[[nodiscard]] auto Paczynski::pressure_from_density_temperature(
    const double rho, const double temp, const double *const lambda) -> double {
  const double N = lambda[paczynski_lambda::number_density];
  const double ye = lambda[paczynski_lambda::free_ye];
  const double ybar = lambda[paczynski_lambda::ybar];

  const double pion = p_ion(rho, temp, N);
  const double pednr = p_ednr(rho, ye);
  const double pedr = p_edr(rho, ye);
  const double ped = p_ed(pednr, pedr);
  const double pend = p_end(rho, temp, ybar, N);
  const double pe = p_e(pend, ped);

  return pe + pion;
}

/**
 * @brief Paczynski temperature from density and specific internal energy
 */
[[nodiscard]] auto
Paczynski::temperature_from_density_sie(const double rho, const double sie,
                                        const double *const lambda) const
    -> double {
  const double temperature_guess = lambda[EOS_LAMBDA_TEMPERATURE];
  auto target = [&sie](const double temperature, const double rho,
                       const double *const lambda) -> double {
    return sie_from_density_temperature(rho, temperature, lambda) - sie;
  };
  return root_finder_.solve(target, temperature_floor_, temperature_ceiling,
                            temperature_guess, rho, lambda);
}

/**
 * @brief Paczynski temperature from density and pressure
 */
[[nodiscard]] auto Paczynski::temperature_from_density_pressure(
    const double rho, const double pressure, const double *const lambda) const
    -> double {
  const double temperature_guess = lambda[EOS_LAMBDA_TEMPERATURE];
  auto target = [&pressure](const double temperature, const double rho,
                            const double *const lambda) -> double {
    return pressure_from_density_temperature(rho, temperature, lambda) -
           pressure;
  };
  const double res =
      root_finder_.solve(target, temperature_floor_, temperature_ceiling,
                         temperature_guess, rho, lambda);
  return res;
}

[[nodiscard]] auto Paczynski::sound_speed_from_density_temperature_pressure(
    const double rho, const double temp, const double pressure,
    const double *const lambda) const -> double {
  const auto gamma_1 =
      gamma1_from_density_temperature_pressure(rho, temp, pressure, lambda);
  return std::sqrt(pressure * gamma_1 / rho);
}

/**
 * @brief Paczynski pressure from conserved variables.
 */
[[nodiscard]] auto
Paczynski::pressure_from_conserved(const double tau, const double V,
                                   const double EmT,
                                   const double *const lambda) const -> double {
  const double temperature = temperature_from_conserved(tau, V, EmT, lambda);
  return pressure_from_density_temperature(1.0 / tau, temperature, lambda);
}

// One temperature solve gives the pressure and gamma1.
[[nodiscard]] auto Paczynski::sound_speed_from_conserved(
    const double tau, const double V, const double EmT,
    const double *const lambda) const -> double {
  const double rho = 1.0 / tau;
  const double temperature = temperature_from_conserved(tau, V, EmT, lambda);
  const double pressure =
      pressure_from_density_temperature(rho, temperature, lambda);
  return sound_speed_from_density_temperature_pressure(rho, temperature,
                                                       pressure, lambda);
}

/**
 * @brief Paczynski temperature from conserved variables.
 */
[[nodiscard]] auto Paczynski::temperature_from_conserved(
    const double tau, const double V, const double E,
    const double *const lambda) const -> double {
  return temperature_from_density_sie(1.0 / tau, E - 0.5 * V * V, lambda);
}

/**
 * @brief Paczynski specific internal energy from density and pressure
 *
 * Invert the eos to get the temperature from rho, p, and then compute sie
 */
[[nodiscard]] auto
Paczynski::sie_from_density_pressure(const double rho, const double pressure,
                                     const double *const lambda) const
    -> double {
  const double temperature =
      temperature_from_density_pressure(rho, pressure, lambda);
  return sie_from_density_temperature(rho, temperature, lambda);
}

/**
 * @brief Paczynski internal gamma1 from density temperature pressure
 */
[[nodiscard]] auto Paczynski::gamma1_from_density_temperature_pressure(
    double rho, double temp, double pressure, const double *lambda) const
    -> double {
  const double N = lambda[paczynski_lambda::number_density];
  const double ye = lambda[paczynski_lambda::free_ye];
  const double ybar = lambda[paczynski_lambda::ybar];
  const double sigma1 = lambda[paczynski_lambda::sigma1];

  const double pednr = p_ednr(rho, ye);
  const double pedr = p_edr(rho, ye);
  const double ped = p_ed(pednr, pedr);
  const double pend = p_end(rho, temp, ybar, N);
  const double f = degeneracy_factor(pednr, pedr);

  const double chi_rho =
      (rho / pressure) * dp_drho(temp, rho, ybar, pend, ped, f, N, sigma1);
  const double chi_T = (temp / pressure) * dp_dt(temp, rho, lambda);
  const double cv = dsie_dt(temp, rho, lambda);

  return (chi_T * chi_T * pressure) / (cv * rho * temp) + chi_rho;
}

// One temperature solve gives the pressure and gamma1.
[[nodiscard]] auto Paczynski::gamma1(const double tau, const double V,
                                     const double EmT,
                                     const double *const lambda) const
    -> double {
  const double rho = 1.0 / tau;
  const double temperature = temperature_from_conserved(tau, V, EmT, lambda);
  const double pressure =
      pressure_from_density_temperature(rho, temperature, lambda);
  return gamma1_from_density_temperature_pressure(rho, temperature, pressure,
                                                  lambda);
}

[[nodiscard]] auto Paczynski::gamma1() const -> double {
  throw_athelas_error("No arg gamma not supported for Paczynski eos!");
  return NAN;
}

[[nodiscard]] auto Paczynski::p_end(const double rho, const double T,
                                    const double ybar, const double N)
    -> double {
  return ybar * N * rho * constants::k_B * T;
}

[[nodiscard]] auto Paczynski::p_ednr(const double rho, const double ye)
    -> double {
  static constexpr double FIVE_THIRDS = 5.0 / 3.0;
  static constexpr double term = 9.91e12; // Paczynski (1983)
  return term * std::pow(rho * ye, FIVE_THIRDS);
}

[[nodiscard]] auto Paczynski::p_edr(const double rho, const double ye)
    -> double {
  static constexpr double FOUR_THIRDS = 4.0 / 3.0;
  static constexpr double term = 1.231e15;
  return term * std::pow(rho * ye, FOUR_THIRDS);
}

// The degenerate electron pressure interpolates the nonrelativistic and
// relativistic limits: 1 / p_ed^2 = 1 / p_ednr^2 + 1 / p_edr^2. Write it with
// the ratio x = p_ednr / p_edr so that no square overflows or underflows. A
// gas with no free electrons (ye = 0) has p_ed = 0.
[[nodiscard]] auto Paczynski::p_ed(const double p_ednr, const double p_edr)
    -> double {
  if (p_ednr == 0.0) {
    return 0.0;
  }
  const double x = p_ednr / p_edr;
  return p_ednr / std::sqrt(1.0 + (x * x));
}

[[nodiscard]] auto Paczynski::p_e(double p_end, double p_ed) -> double {
  return std::hypot(p_end, p_ed);
}

[[nodiscard]] auto Paczynski::p_ion(const double rho, const double T,
                                    const double N) -> double {
  return N * rho * constants::k_B * T;
}

// f = (5 (p_ed / p_ednr)^2 + 4 (p_ed / p_edr)^2) / 3. With x = p_ednr / p_edr,
// (p_ed / p_ednr)^2 = 1 / (1 + x^2) and (p_ed / p_edr)^2 = x^2 / (1 + x^2).
// As ye -> 0, x -> 0 and f -> 5/3, the nonrelativistic value. A gas with no
// free electrons has p_ednr = p_edr = 0; return the limit there, not 0 / 0.
[[nodiscard]] auto Paczynski::degeneracy_factor(const double p_ednr,
                                                const double p_edr) -> double {
  if (p_ednr == 0.0) {
    constexpr double FIVE_THIRDS = 5.0 / 3.0;
    return FIVE_THIRDS;
  }
  const double x = p_ednr / p_edr;
  const double x2 = x * x;
  return (5.0 + (4.0 * x2)) / (3.0 * (1.0 + x2));
}

/**
 * @brief internal (to the eos) specific internal energy function
 */
[[nodiscard]] auto
Paczynski::sie_from_density_temperature(const double rho,
                                        const double temperature,
                                        const double *const lambda) -> double {
  static constexpr double THREE_HALVES = 1.5;
  const double N = lambda[paczynski_lambda::number_density];
  const double ye = lambda[paczynski_lambda::free_ye];
  const double ybar = lambda[paczynski_lambda::ybar];
  const double e_ion_corr = lambda[paczynski_lambda::e_ion_corr];
  const double pednr = p_ednr(rho, ye);
  const double pedr = p_edr(rho, ye);
  const double ped = p_ed(pednr, pedr);
  const double pend = p_end(rho, temperature, ybar, N);
  const double pe = p_e(pend, ped);
  const double f = degeneracy_factor(pednr, pedr);

  return THREE_HALVES * N * constants::k_B * temperature +
         pe / (rho * (f - 1.0)) + e_ion_corr;
}

/*
 * @brief Paczynski dsie_dT
 */
[[nodiscard]] auto Paczynski::dsie_dt(const double T, const double rho,
                                      const double *const lambda) -> double {
  static constexpr double THREE_HALVES = 3.0 / 2.0;
  static constexpr double kb = constants::k_B;
  const double inv_T = 1.0 / T;
  const double inv_kT = inv_T / (kb);
  const double N = lambda[paczynski_lambda::number_density];
  const double ye = lambda[paczynski_lambda::free_ye];
  const double ybar = lambda[paczynski_lambda::ybar];
  const double sigma1 = lambda[paczynski_lambda::sigma1];
  const double sigma2 = lambda[paczynski_lambda::sigma2];
  const double sigma3 = lambda[paczynski_lambda::sigma3];
  const double inv_sigma1_plus_ybar = 1.0 / (sigma1 + ybar);
  const double pednr = p_ednr(rho, ye);
  const double pedr = p_edr(rho, ye);
  const double ped = p_ed(pednr, pedr);
  const double pend = p_end(rho, T, ybar, N);
  const double pe = p_e(pend, ped);
  const double f = degeneracy_factor(pednr, pedr);

  return THREE_HALVES * N * kb +
         (pend * pend * inv_T) / (pe * rho * (f - 1.0)) *
             (1.0 + inv_sigma1_plus_ybar *
                        (THREE_HALVES * sigma1 + sigma2 * inv_kT)) +
         (N * inv_T) * ((sigma2 * inv_sigma1_plus_ybar) *
                            (THREE_HALVES * ybar - sigma2 * inv_kT) +
                        sigma3 * inv_kT);
}

/*
 * @brief Paczynski dp_dT
 */
[[nodiscard]] auto Paczynski::dp_dt(const double T, const double rho,
                                    const double *const lambda) -> double {
  static constexpr double THREE_HALVES = 3.0 / 2.0;
  static constexpr double kb = constants::k_B;

  const double N = lambda[paczynski_lambda::number_density];
  const double ye = lambda[paczynski_lambda::free_ye];
  const double ybar = lambda[paczynski_lambda::ybar];
  const double sigma1 = lambda[paczynski_lambda::sigma1];
  const double sigma2 = lambda[paczynski_lambda::sigma2];

  const double pednr = p_ednr(rho, ye);
  const double pedr = p_edr(rho, ye);
  const double ped = p_ed(pednr, pedr);
  const double pend = p_end(rho, T, ybar, N);
  const double pe = p_e(pend, ped);

  const double kT = kb * T;
  const double sigma1_plus_ybar = sigma1 + ybar;

  return N * kb * rho + (pend * pend) / (pe * T) *
                            (1.0 + (1.0 / sigma1_plus_ybar) *
                                       (THREE_HALVES * sigma1 + sigma2 / kT));
}

/*
 * @brief Paczynski dp_drho
 * TODO(astrobarker): pass in pe instead of computing
 */
[[nodiscard]] auto Paczynski::dp_drho(const double T, const double rho,
                                      const double ybar, const double pend,
                                      const double ped, const double f,
                                      const double N, const double sigma1)
    -> double {
  static constexpr double kb = constants::k_B;
  const double kT = kb * T;
  const double sigma1_plus_ybar = sigma1 + ybar;
  const double pend2 = pend * pend;
  const double pe = p_e(pend, ped);

  return N * kT - (pend2 * sigma1) / (pe * rho * sigma1_plus_ybar) +
         (1.0 / (pe * rho)) * (pend2 + f * ped * ped);
}

[[nodiscard]] auto Paczynski::eps_min(double rho, const double *lambda) const
    -> double {
  return sie_from_density_temperature(rho, temperature_floor_, lambda);
}

[[nodiscard]] auto Paczynski::cv_from_density_temperature(
    double rho, double temp, const double *const lambda) const -> double {
  return dsie_dt(temp, rho, lambda);
}

} // namespace athelas::eos
