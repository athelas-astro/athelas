#pragma once

#include <cmath>
#include <expected>
#include <functional>
#include <limits>
#include <vector>

#include "Kokkos_Macros.hpp"
#include "atom/atom.hpp"
#include "composition/composition.hpp"
#include "eos/eos.hpp"
#include "eos/eos_variant.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_types.hpp"
#include "utils/constants.hpp"

namespace athelas::atom {

// Below this temperature the detailed species are pinned neutral and the
// mean-charge species are held at their value.
static constexpr double saha_min_temperature = 500.0; // K
static constexpr double saha_max_temperature = eos::temperature_ceiling; // K
static constexpr double NEUTRAL_ZBAR = 1.0e-16;
static constexpr double temperature_solve_rtol = 1.0e-10;

enum class TemperatureSolveStatus {
  Converged,
  MaxIterations,
  BelowFloor,
  AboveCeiling,
  NoBracket,
  NonfiniteEndpoint,
  NonfiniteResidual,
};

[[nodiscard]] inline auto to_string(const TemperatureSolveStatus status)
    -> const char * {
  switch (status) {
  case TemperatureSolveStatus::Converged:
    return "converged";
  case TemperatureSolveStatus::MaxIterations:
    return "iteration limit";
  case TemperatureSolveStatus::BelowFloor:
    return "below floor";
  case TemperatureSolveStatus::AboveCeiling:
    return "above ceiling";
  case TemperatureSolveStatus::NoBracket:
    return "no sign change in bracket";
  case TemperatureSolveStatus::NonfiniteEndpoint:
    return "nonfinite global endpoint";
  case TemperatureSolveStatus::NonfiniteResidual:
    return "nonfinite in-bracket residual";
  }
  return "unknown";
}

/**
 * @brief hold results of the Saha temperature solve.
 * They are initialized to quiet_NaN incase a future
 * consumer of this struct does not forget to init some value
 * and we mis-read a 0-defaulted temperature, for example.
 */
struct TemperatureSolveResult {
  double temperature{std::numeric_limits<double>::quiet_NaN()};
  double lower_temperature{std::numeric_limits<double>::quiet_NaN()};
  double upper_temperature{std::numeric_limits<double>::quiet_NaN()};
  double lower_residual{std::numeric_limits<double>::quiet_NaN()};
  double upper_residual{std::numeric_limits<double>::quiet_NaN()};
  TemperatureSolveStatus status{TemperatureSolveStatus::NonfiniteEndpoint};

  // MaxIterations is considered "Good enough" -- Regula Falsi with
  // sufficient iterations should at least reduce the bracket enough that
  // the last eval is good.
  // A cold floor is left alone. Physically we should not evolve here, but
  // we do not want the solver stalling at intermediate iterations due
  // to it wandering through the floor.
  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto succeeded() const -> bool {
    return status == TemperatureSolveStatus::Converged ||
           status == TemperatureSolveStatus::MaxIterations ||
           status == TemperatureSolveStatus::BelowFloor;
  }
};

// Records the final bracket [lo, hi] and its residuals.
KOKKOS_INLINE_FUNCTION auto bracket_result(const double temperature,
                                           const double lo, const double hi,
                                           const double f_lo, const double f_hi,
                                           const TemperatureSolveStatus status)
    -> TemperatureSolveResult {
  return {.temperature = temperature,
          .lower_temperature = lo,
          .upper_temperature = hi,
          .lower_residual = f_lo,
          .upper_residual = f_hi,
          .status = status};
}

// A point where the residual is exactly zero.
KOKKOS_INLINE_FUNCTION auto exact_root(const double temperature,
                                       const double residual)
    -> TemperatureSolveResult {
  return bracket_result(temperature, temperature, temperature, residual,
                        residual, TemperatureSolveStatus::Converged);
}

// Illinois false-position iteration on a bracket with f_lo < 0 < f_hi.
// NOTE: This duplicates functionality mostly in the root finders infra.
template <typename Evaluate>
KOKKOS_INLINE_FUNCTION auto
solve_evaluated_temperature_bracket(double lo, double f_lo, double hi,
                                    double f_hi, Evaluate evaluate)
    -> TemperatureSolveResult {
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  if (f_lo == 0.0) {
    return bracket_result(lo, lo, hi, f_lo, f_hi,
                          TemperatureSolveStatus::Converged);
  }
  if (f_hi == 0.0) {
    return bracket_result(hi, lo, hi, f_lo, f_hi,
                          TemperatureSolveStatus::Converged);
  }
  if (!(f_lo < 0.0) || !(f_hi > 0.0)) {
    return bracket_result(nan, lo, hi, f_lo, f_hi,
                          TemperatureSolveStatus::NoBracket);
  }

  constexpr double relative_tolerance = temperature_solve_rtol;
  constexpr int maximum_iterations = 64;
  double previous = lo;
  int lo_hits = 0;
  int hi_hits = 0;
  for (int iteration = 0; iteration < maximum_iterations; ++iteration) {
    // This form of false-position interpolation cannot overflow through the
    // endpoint-residual products in (lo*f_hi-hi*f_lo)/(f_hi-f_lo).
    const double abs_lo = std::abs(f_lo);
    const double abs_hi = std::abs(f_hi);
    double fraction = 0.5;
    if (abs_lo < abs_hi) {
      const double ratio = abs_lo / abs_hi;
      fraction = ratio / (1.0 + ratio);
    } else {
      const double ratio = abs_hi / abs_lo;
      fraction = 1.0 / (1.0 + ratio);
    }
    const double interpolated = lo + fraction * (hi - lo);
    const double temperature = (interpolated == lo || interpolated == hi)
                                   ? 0.5 * (lo + hi)
                                   : interpolated;
    const double residual = evaluate(temperature);
    if (!std::isfinite(residual)) {
      return bracket_result(nan, lo, hi, f_lo, f_hi,
                            TemperatureSolveStatus::NonfiniteResidual);
    }
    if (residual == 0.0 ||
        (iteration > 0 && std::abs(temperature - previous) <=
                              relative_tolerance * std::abs(temperature))) {
      return bracket_result(temperature, lo, hi, f_lo, f_hi,
                            TemperatureSolveStatus::Converged);
    }

    if (residual > 0.0) {
      hi = temperature;
      f_hi = residual;
      ++hi_hits;
      if (hi_hits > 1) {
        f_lo *= 0.5;
      }
      lo_hits = 0;
    } else {
      lo = temperature;
      f_lo = residual;
      ++lo_hits;
      if (lo_hits > 1) {
        f_hi *= 0.5;
      }
      hi_hits = 0;
    }
    previous = temperature;
  }

  return bracket_result(previous, lo, hi, f_lo, f_hi,
                        TemperatureSolveStatus::MaxIterations);
}

// Solve evaluate(T) = 0 for T in [temperature_floor, saha_max_temperature],
// starting from a local bracket around the initial guess.
//
// residual_scale is the magnitude of the quantity the residual differences.
// When it is positive, a guess whose residual is below
// temperature_solve_rtol * residual_scale is returned
// without a bracket search.
template <typename Evaluate>
KOKKOS_INLINE_FUNCTION auto
solve_temperature_point(const double warm_start, Evaluate evaluate,
                        const double temperature_floor,
                        const double residual_scale = 0.0)
    -> TemperatureSolveResult {
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  // The warm start is the previous temperature of the same point, so the root
  // is usually close to it. Grow the local bracket
  // geometrically from a narrow first step: a bracket that is already tight
  // saves the regula falsi iteration most of its work. The last factor is
  // large so that a cold warm start still reaches the ceiling quickly.
  constexpr double bracket_first_step = 1.0e-3;
  constexpr double bracket_growth = 8.0;
  constexpr double bracket_expand = 8.0;

  // Use a local bracket only when the warm start and all local residuals are
  // finite. Otherwise, evaluate the configured global endpoints directly.
  if (std::isfinite(warm_start) && warm_start >= temperature_floor &&
      warm_start <= saha_max_temperature) {
    const double f_guess = evaluate(warm_start);
    if (f_guess == 0.0 ||
        (residual_scale > 0.0 &&
         std::abs(f_guess) <= temperature_solve_rtol * residual_scale)) {
      return exact_root(warm_start, f_guess);
    }

    double lo = warm_start;
    double hi = warm_start;
    double f_lo = f_guess;
    double f_hi = f_guess;
    bool have_lo = f_guess < 0.0;
    bool have_hi = f_guess > 0.0;
    bool local_is_finite = true;
    double step = bracket_first_step;
    while (!have_lo && lo > temperature_floor) {
      lo = std::max(lo * (1.0 - std::min(step, 0.5)), temperature_floor);
      step *= bracket_growth;
      f_lo = evaluate(lo);
      local_is_finite = std::isfinite(f_lo);
      if (!local_is_finite) {
        break;
      }

      have_lo = f_lo < 0.0;
      if (f_lo == 0.0) {
        return exact_root(lo, f_lo);
      }
    }

    step = bracket_first_step;
    while (local_is_finite && !have_hi && hi < saha_max_temperature) {
      hi = std::min(step < 1.0 ? hi * (1.0 + step) : bracket_expand * hi,
                    saha_max_temperature);
      step *= bracket_growth;
      f_hi = evaluate(hi);
      local_is_finite = std::isfinite(f_hi);
      if (!local_is_finite) {
        break;
      }

      have_hi = f_hi > 0.0;
      if (f_hi == 0.0) {
        return exact_root(hi, f_hi);
      }
    }

    if (local_is_finite && have_lo && have_hi) {
      return solve_evaluated_temperature_bracket(lo, f_lo, hi, f_hi, evaluate);
    }

    if (local_is_finite && lo == temperature_floor && !have_lo) {
      return bracket_result(temperature_floor, lo, hi, f_lo, f_hi,
                            TemperatureSolveStatus::BelowFloor);
    }

    if (local_is_finite && hi == saha_max_temperature && !have_hi) {
      return bracket_result(nan, lo, hi, f_lo, f_hi,
                            TemperatureSolveStatus::AboveCeiling);
    }
  }

  const double f_floor = evaluate(temperature_floor);
  const double f_ceiling = evaluate(saha_max_temperature);
  if (!std::isfinite(f_floor) || !std::isfinite(f_ceiling)) {
    return bracket_result(nan, temperature_floor, saha_max_temperature, f_floor,
                          f_ceiling, TemperatureSolveStatus::NonfiniteEndpoint);
  }

  if (!(f_floor < 0.0)) {
    return bracket_result(temperature_floor, temperature_floor,
                          saha_max_temperature, f_floor, f_ceiling,
                          f_floor == 0.0 ? TemperatureSolveStatus::Converged
                                         : TemperatureSolveStatus::BelowFloor);
  }

  if (!(f_ceiling >= 0.0)) {
    return bracket_result(nan, temperature_floor, saha_max_temperature, f_floor,
                          f_ceiling, TemperatureSolveStatus::AboveCeiling);
  }

  return solve_evaluated_temperature_bracket(
      temperature_floor, f_floor, saha_max_temperature, f_ceiling, evaluate);
}

struct SahaChargeState {
  double mean_charge{};
  double charge_variance{};
  double log_partition{};
  double peak_log_weight{};
  int dominant_state{-1};
};

struct MeanIonizationState {
  double mean_charge{};
  double upper_fraction{};
  int lower_state{};
};

// Ignore charge states whose unnormalized weight is more than this distance
// below the peak. Their combined population is negligible.
static constexpr double saha_dominant_log_ratio = 32.0;

// Charge states are s = 0..z. The factor and cumulative-potential arrays have
// state s using entry s - 1.

KOKKOS_INLINE_FUNCTION
auto log_saha_factor(const double temperature, const IonLevel &ion_data)
    -> double {
  return (-ion_data.chi / (constants::k_B * temperature)) +
         std::log(2.0 * ion_data.g_upper / ion_data.g_lower) +
         constants::ln_k_saha + 1.5 * std::log(temperature);
}

/**
 * @brief Charge distribution for one element at a given electron density.
 *
 * The Saha recurrence for a mixture contains the free electron number
 * density n_e:
 *
 *   y_{s+1} / y_s = K_s(T) / n_e.
 *
 * Accumulate the partition function with an online log-sum-exp operation.
 * This keeps the full ionization ladder finite for high-Z species at
 * a mild performance cost.
 */
template <typename LogSahaFactors>
KOKKOS_INLINE_FUNCTION auto
saha_charge_state_from_factors(const double log_ne,
                               const LogSahaFactors log_saha_factors,
                               const int z) -> SahaChargeState {
  // First locate the dominant charge state with additions only. The second
  // pass evaluates exponentials only for states that can contribute.
  double log_weight = 0.0;
  double max_log_weight = 0.0;
  for (int s = 1; s <= z; ++s) {
    log_weight += log_saha_factors(s - 1) - log_ne;
    max_log_weight = std::max(max_log_weight, log_weight);
  }

  log_weight = 0.0;
  double sum_weight = 0.0;
  double sum_charge = 0.0;
  double sum_charge_squared = 0.0;
  int contributing_states = 0;
  int only_state = -1;
  for (int s = 0; s <= z; ++s) {
    if (s > 0) {
      log_weight += log_saha_factors(s - 1) - log_ne;
    }

    if (log_weight >= max_log_weight - saha_dominant_log_ratio) {
      const double weight = std::exp(log_weight - max_log_weight);
      sum_weight += weight;
      sum_charge += static_cast<double>(s) * weight;
      sum_charge_squared += static_cast<double>(s * s) * weight;
      ++contributing_states;
      only_state = s;
    }
  }

  const double inv_sum_weight = 1.0 / sum_weight;
  const double mean_charge = sum_charge * inv_sum_weight;
  return {.mean_charge = mean_charge,
          .charge_variance = std::max(0.0, sum_charge_squared * inv_sum_weight -
                                               mean_charge * mean_charge),
          .log_partition = max_log_weight + std::log(sum_weight),
          .peak_log_weight = max_log_weight,
          .dominant_state = contributing_states == 1 ? only_state : -1};
}

template <typename AtomicDataView>
KOKKOS_INLINE_FUNCTION auto
saha_charge_state(const double temperature, const double log_ne,
                  const AtomicDataView species_atomic_data, const int z)
    -> SahaChargeState {
  const auto log_saha_factor = [=](const int s) {
    return atom::log_saha_factor(temperature, species_atomic_data(s));
  };
  return saha_charge_state_from_factors(log_ne, log_saha_factor, z);
}

/**
 * @brief More fit to the finite-temperature Thomas-Fermi mean charge.
 *
 * The fit uses temperature in eV, density in g/cm^3, and atomic mass in
 * atomic mass units. It includes pressure ionization and approaches the
 * nuclear charge at high temperature. Species outside the Saha set
 * use this closure.
 *
 * @see R. M. More (1985), "Pressure Ionization, Resonances, and the
 *      Continuity of Bound and Free States", Adv. At. Mol. Phys. 21, 305.
 *      https://doi.org/10.1016/S0065-2199(08)60145-1
 * @see D. Salzmann (1998), "Atomic Physics in Hot Plasmas", Oxford
 *      University Press. This book also gives the fit coefficients.
 */
KOKKOS_INLINE_FUNCTION
auto more_mean_ionization_precomputed(const double temperature, const int z,
                                      const double z_four_thirds,
                                      const double log_density)
    -> MeanIonizationState {
  assert(temperature > 0.0 && "Temperature must be positive!");
  assert(z_four_thirds > 0.0 && "z_four_thirds must be positive!");
  assert(std::isfinite(log_density) && "logrho most be finite!");

  static constexpr double a1 = 0.003323;
  static constexpr double a2 = 9.26148e-5;
  static constexpr double alpha1 = 0.971832;
  static constexpr double alpha2 = 3.10165;
  static constexpr double q_scale = 14.3139;
  static constexpr double q_power = 0.6624;

  const double temperature_ev =
      constants::k_B * temperature / constants::ev_to_erg;
  const double t0 = temperature_ev / z_four_thirds;
  const double tf = t0 / (1.0 + t0);

  // Evaluate the positive sums in log space. This avoids overflow.
  const double log_t0 = std::log(t0);
  const double log_a_term_1 = std::log(a1) + alpha1 * log_t0;
  const double log_a_term_2 = std::log(a2) + alpha2 * log_t0;
  const double max_log_a = std::max(log_a_term_1, log_a_term_2);
  const double log_a = max_log_a + std::log(std::exp(log_a_term_1 - max_log_a) +
                                            std::exp(log_a_term_2 - max_log_a));

  const double tf2 = tf * tf;
  const double tf4 = tf2 * tf2;
  const double tf7 = tf4 * tf2 * tf;
  const double b = -std::exp(-1.7630 + 1.43175 * tf + 0.315463 * tf7);
  const double c = -0.366667 * tf + 0.983333;
  const double log_q1 = log_a + b * log_density;
  const double c_log_density = c * log_density;
  const double c_log_q1 = c * log_q1;
  const double max_log_q = std::max(c_log_density, c_log_q1);
  const double log_q =
      (max_log_q + std::log(std::exp(c_log_density - max_log_q) +
                            std::exp(c_log_q1 - max_log_q))) /
      c;
  const double log_x = std::log(q_scale) + q_power * log_q;

  double mean_charge = 0.0;
  if (log_x > 40.0) {
    const double inv_x = std::exp(-log_x);
    mean_charge = static_cast<double>(z) /
                  (1.0 + inv_x + std::sqrt(inv_x * inv_x + 2.0 * inv_x));
  } else {
    const double x = std::exp(log_x);
    mean_charge =
        static_cast<double>(z) * x / (1.0 + x + std::sqrt(1.0 + 2.0 * x));
  }
  mean_charge = std::max(0.0, std::min(mean_charge, static_cast<double>(z)));

  int lower_state = static_cast<int>(std::floor(mean_charge));
  lower_state = std::max(0, std::min(lower_state, z));
  const double upper_fraction =
      lower_state < z ? mean_charge - static_cast<double>(lower_state) : 0.0;
  return {.mean_charge = mean_charge,
          .upper_fraction = upper_fraction,
          .lower_state = lower_state};
}

KOKKOS_INLINE_FUNCTION
auto more_mean_ionization(const double temperature, const double rho,
                          const int z, const double inv_atomic_mass)
    -> MeanIonizationState {
  assert(rho > 0.0 && "Density must be positive!");
  assert(inv_atomic_mass > 0.0 && "inv_atomic_mass must be positive!");

  static constexpr double four_thirds = 4.0 / 3.0;
  const double z_four_thirds = std::pow(static_cast<double>(z), four_thirds);
  const double log_density =
      std::log(rho * inv_atomic_mass / static_cast<double>(z));
  return more_mean_ionization_precomputed(temperature, z, z_four_thirds,
                                          log_density);
}

/**
 * Views for the coupled temperature/Saha solve. A converged solve
 * writes these to the first-class Views.
 */
struct SahaViews {
  AthelasArray3D<double> mass_fractions_nodal;
  AthelasArray3D<double> zbar;
  AthelasArray2D<double> free_ye;
  AthelasArray2D<double> n_e;
  AthelasArray2D<double> number_density;
  AthelasArray2D<double> ybar;
  AthelasArray2D<double> abar;
  AthelasArray2D<double> e_ion_corr;
  AthelasArray2D<double> sigma1;
  AthelasArray2D<double> sigma2;
  AthelasArray2D<double> sigma3;

  AthelasArray1D<int> species;
  AthelasArray1D<int> detailed_species;
  AthelasArray1D<double> inv_atomic_mass;
  AthelasArray1D<double> mean_z_four_thirds;
  AthelasArray1D<double> mean_log_density_scale;
  AthelasArray1D<int> species_offsets;

  AthelasArray1D<IonLevel> ion_data;
  AthelasArray1D<double> sum_pots;

  IndexRange eb;
};

/**
 * One node of the coupled solve: the shared views, the Saha-factor scratch
 * of this point, the point indices, and the inversion target.
 */
struct CoupledSolverContent {
  const SahaViews &views;
  ScratchPad1D<double> log_saha_factors;
  int i;
  int q;
  double target_var; // sie or pressure
};

struct MeanIonizationTotals {
  double electron_density{};
  double normalized_ionization_energy{};
};

struct ChargeNeutralityState {
  double residual{};
  double derivative{};
  double scale{};
};

// TODO(astrobarker): port this to root finding infra
template <typename Evaluate>
KOKKOS_INLINE_FUNCTION auto
solve_log_electron_density(const double minimum_ne, const double maximum_ne,
                           const double electron_density_guess,
                           Evaluate evaluate) -> double {
  if (!(minimum_ne < maximum_ne)) {
    return maximum_ne;
  }

  double lo = std::log(minimum_ne);
  double hi = std::log(maximum_ne);

  double x = (electron_density_guess > minimum_ne &&
              electron_density_guess < maximum_ne)
                 ? std::log(electron_density_guess)
                 : 0.5 * (lo + hi);
  constexpr double neutrality_tolerance = 1.0e-10;
  constexpr int maximum_iterations = 48;
  for (int iteration = 0; iteration < maximum_iterations; ++iteration) {
    const auto state = evaluate(x);
    if (std::abs(state.residual) <= neutrality_tolerance * state.scale) {
      break;
    }
    if (state.residual < 0.0) {
      lo = x;
    } else {
      hi = x;
    }

    double next = x - state.residual / state.derivative;
    if (!(next > lo && next < hi)) {
      next = 0.5 * (lo + hi);
    }
    if (std::abs(next - x) <= neutrality_tolerance) {
      x = next;
      break;
    }
    x = next;
  }
  return std::exp(x);
}

KOKKOS_INLINE_FUNCTION
auto evaluate_mean_ionization_species(const double temperature,
                                      const double rho,
                                      const CoupledSolverContent &content,
                                      const bool write_state)
    -> MeanIonizationTotals {
  const SahaViews &v = content.views;
  MeanIonizationTotals totals{};
  const double abar = v.abar(content.i, content.q);
  const double log_rho = std::log(rho);
  constexpr double minimum_mass_fraction =
      std::numeric_limits<double>::epsilon();
  for (int e = v.eb.s; e <= v.eb.e; ++e) {
    if (v.detailed_species(e) != 0) {
      continue;
    }
    const int z = v.species(e);
    // A neutron (z = 0) has no ionization ladder and no electrons.
    if (z == 0) {
      if (write_state) {
        v.zbar(content.i, content.q, e) = NEUTRAL_ZBAR;
      }
      continue;
    }
    const double x_e = v.mass_fractions_nodal(content.i, content.q, e);
    // Machine precision mass fractions are unimportant here. Smoothing and
    // mixing models may leave such tails -- ignore them.
    if (!(x_e > minimum_mass_fraction)) {
      if (write_state) {
        v.zbar(content.i, content.q, e) = NEUTRAL_ZBAR;
      }
      continue;
    }

    const double inv_A = v.inv_atomic_mass(e);
    const double nk = atom::element_number_density(x_e, inv_A, rho);
    const auto state = more_mean_ionization_precomputed(
        temperature, z, v.mean_z_four_thirds(e),
        log_rho + v.mean_log_density_scale(e));

    // Index the packed atomic arrays directly.
    const int offset = v.species_offsets(z - 1);
    double ionization_energy = 0.0;
    if (state.lower_state >= z) {
      ionization_energy = v.sum_pots(offset + z - 1);
    } else {
      if (state.lower_state > 0) {
        ionization_energy = v.sum_pots(offset + state.lower_state - 1);
      }
      ionization_energy +=
          state.upper_fraction * v.ion_data(offset + state.lower_state).chi;
    }

    totals.electron_density += nk * state.mean_charge;
    totals.normalized_ionization_energy +=
        abar * x_e * inv_A * ionization_energy;

    if (write_state) {
      v.zbar(content.i, content.q, e) = state.mean_charge;
    }
  }
  return totals;
}

KOKKOS_INLINE_FUNCTION
void set_low_temperature_ionization_state(const double temperature,
                                          const double rho,
                                          const CoupledSolverContent &content,
                                          double *lambda,
                                          const bool write_state = true) {
  const SahaViews &v = content.views;
  const IndexRange &eb = v.eb;
  const int i = content.i;
  const int q = content.q;

  const double N = v.number_density(i, q);
  double n_e_solve = 0.0;

  for (int e = eb.s; e <= eb.e; ++e) {
    if (v.detailed_species(e) == 0) {
      continue;
    }

    const double x_e = v.mass_fractions_nodal(i, q, e);
    const double inv_A = v.inv_atomic_mass(e);
    const double nk = atom::element_number_density(x_e, inv_A, rho);
    if (write_state) {
      v.zbar(i, q, e) = NEUTRAL_ZBAR;
    }
    n_e_solve += NEUTRAL_ZBAR * nk;
  }

  const auto mean_totals = evaluate_mean_ionization_species(
      saha_min_temperature, rho, content, write_state);
  n_e_solve += mean_totals.electron_density;

  const double solved_free_ye = n_e_solve / (rho * constants::N_A);
  const double solved_ybar = n_e_solve / N / rho;
  const double solved_e_ion_corr = N * mean_totals.normalized_ionization_energy;
  if (write_state) {
    v.n_e(i, q) = n_e_solve;
    v.free_ye(i, q) = solved_free_ye;
    v.ybar(i, q) = solved_ybar;
    v.sigma1(i, q) = 0.0;
    v.sigma2(i, q) = 0.0;
    v.sigma3(i, q) = 0.0;
    v.e_ion_corr(i, q) = solved_e_ion_corr;
  }

  lambda[eos::paczynski_lambda::number_density] = N;
  lambda[eos::paczynski_lambda::free_ye] = solved_free_ye;
  lambda[eos::paczynski_lambda::ybar] = solved_ybar;
  lambda[eos::paczynski_lambda::sigma1] = 0.0;
  lambda[eos::paczynski_lambda::sigma2] = 0.0;
  lambda[eos::paczynski_lambda::sigma3] = 0.0;
  lambda[eos::paczynski_lambda::e_ion_corr] = solved_e_ion_corr;
  lambda[eos::EOS_LAMBDA_TEMPERATURE] =
      temperature > saha_min_temperature ? temperature : saha_min_temperature;
}

// Compute the coupled Saha ionization state at a trial temperature. With
// write_state, also store the state of point (i, q) in the persistent views.
// Without write_state, lambda[sigma1..3] is zero. Use that only for
// sie or pressure, not for derivatives or the sound speed.
KOKKOS_INLINE_FUNCTION
void compute_coupled_saha_state(
    const double temperature, const double rho,
    const CoupledSolverContent &content, double *lambda, const bool write_state,
    double *const electron_density_guess = nullptr) {
  const SahaViews &v = content.views;
  const auto log_saha_factors = content.log_saha_factors;
  const IndexRange &eb = v.eb;
  const int i = content.i;
  const int q = content.q;

  double n_e_solve = 0.0;
  double sum_e_ion_corr = 0.0;
  double sum1 = 0.0;
  double sum2 = 0.0;
  double sum3 = 0.0;
  const double N = v.number_density(i, q);
  const auto abar = v.abar(i, q);

  if (temperature <= saha_min_temperature) {
    set_low_temperature_ionization_state(temperature, rho, content, lambda,
                                         write_state);
    return;
  }

  // The Saha factors depend on temperature and atomic data, but not on n_e.
  // Compute once.
  for (int e = eb.s; e <= eb.e; ++e) {
    if (v.detailed_species(e) == 0) {
      continue;
    }

    const int z = v.species(e);
    bool already_computed = false;
    for (int previous = eb.s; previous < e; ++previous) {
      already_computed =
          already_computed ||
          (v.detailed_species(previous) != 0 && v.species(previous) == z);
    }

    if (already_computed) {
      continue;
    }

    const int offset = v.species_offsets(z - 1);
    const auto species_atomic_data =
        species_data(v.ion_data, v.species_offsets, z);
    for (int s = 0; s < z; ++s) {
      log_saha_factors(offset + s) =
          log_saha_factor(temperature, species_atomic_data(s));
    }
  }

  // Species outside the Saha subset supply their mean-charge
  // electron density to the shared charge-neutrality solve.
  const auto mean_totals =
      evaluate_mean_ionization_species(temperature, rho, content, write_state);
  const double mean_ne = mean_totals.electron_density;
  sum_e_ion_corr = mean_totals.normalized_ionization_energy;

  double maximum_ne = 0.0;
  double active_nuclei = 0.0;
  for (int e = eb.s; e <= eb.e; ++e) {
    if (v.detailed_species(e) == 0) {
      continue;
    }
    const int z = v.species(e);
    const double x_e = v.mass_fractions_nodal(i, q, e);
    const double inv_A = v.inv_atomic_mass(e);
    const double nk = atom::element_number_density(x_e, inv_A, rho);

    if (!(nk > 0.0)) {
      continue;
    }
    active_nuclei += nk;
    maximum_ne += static_cast<double>(z) * nk;
  }
  maximum_ne += mean_ne;

  // All active elements use one shared electron density.
  // Solve charge neutrality in log space
  //
  //   exp(x) - n_e,mean - sum_k(n_k <Z_k>(T, exp(x))) = 0,
  //
  // where x = log(n_e). Increasing n_e shifts every Saha distribution toward
  // lower charge, so this residual is monotone increasing.
  const auto charge_neutrality = [=](const double log_ne) {
    const double trial_ne = std::exp(log_ne);
    double charge_rhs = mean_ne;
    double derivative = trial_ne;

    for (int e = eb.s; e <= eb.e; ++e) {
      if (v.detailed_species(e) == 0) {
        continue;
      }
      const int z = v.species(e);
      const double x_e = v.mass_fractions_nodal(i, q, e);
      const double nuclei =
          atom::element_number_density(x_e, v.inv_atomic_mass(e), rho);

      if (!(nuclei > 0.0)) {
        continue;
      }

      const int offset = v.species_offsets(z - 1);
      const auto species_log_saha = Kokkos::subview(
          log_saha_factors, Kokkos::make_pair(offset, offset + z));
      const auto charge =
          saha_charge_state_from_factors(log_ne, species_log_saha, z);
      charge_rhs += nuclei * charge.mean_charge;
      derivative += nuclei * charge.charge_variance;
    }

    return ChargeNeutralityState{.residual = trial_ne - charge_rhs,
                                 .derivative = derivative,
                                 .scale = trial_ne + charge_rhs};
  };

  const double minimum_ne = mean_ne + NEUTRAL_ZBAR * active_nuclei;
  const double initial_ne =
      electron_density_guess != nullptr ? *electron_density_guess : v.n_e(i, q);
  const double shared_ne = solve_log_electron_density(
      minimum_ne, maximum_ne, initial_ne, charge_neutrality);
  if (electron_density_guess != nullptr) {
    *electron_density_guess = shared_ne;
  }
  const double log_shared_ne = std::log(shared_ne);

  // Evaluate and store each Saha ladder once at the converged shared electron
  // density.
  n_e_solve = mean_ne;
  for (int e = eb.s; e <= eb.e; ++e) {
    if (v.detailed_species(e) == 0) {
      continue;
    }

    const int z = v.species(e);
    const double x_e = v.mass_fractions_nodal(i, q, e);
    const double inv_A = v.inv_atomic_mass(e);
    const double nuclei = atom::element_number_density(x_e, inv_A, rho);
    if (!(nuclei > 0.0)) {
      if (write_state) {
        v.zbar(i, q, e) = NEUTRAL_ZBAR;
      }
      continue;
    }
    const double nu = abar * x_e * inv_A;

    const auto species_sum_pot = species_data(v.sum_pots, v.species_offsets, z);
    const int offset = v.species_offsets(z - 1);
    const auto species_log_saha = Kokkos::subview(
        log_saha_factors, Kokkos::make_pair(offset, offset + z));

    const auto charge =
        saha_charge_state_from_factors(log_shared_ne, species_log_saha, z);
    if (charge.dominant_state == 0 || !(charge.mean_charge > NEUTRAL_ZBAR)) {
      if (write_state) {
        v.zbar(i, q, e) = NEUTRAL_ZBAR;
      }
      n_e_solve += NEUTRAL_ZBAR * nuclei;
      continue;
    }

    if (charge.dominant_state == z) {
      if (write_state) {
        v.zbar(i, q, e) = static_cast<double>(z);
      }
      n_e_solve += static_cast<double>(z) * nuclei;
      sum_e_ion_corr += nu * species_sum_pot(z - 1);
      continue;
    }

    if (write_state) {
      v.zbar(i, q, e) = charge.mean_charge;
    }
    n_e_solve += charge.mean_charge * nuclei;

    // Charge-state populations f_s, s = 0..z, at the converged n_e. States
    // more than saha_dominant_log_ratio e-folds below the peak are neglected.
    // Phi_s is the cumulative ionization energy of state s:
    // Phi_0 = 0, Phi_s = species_sum_pot(s - 1) = \sum_0^{s-1} chi_i
    const double log_partition = charge.log_partition;
    const double window = charge.peak_log_weight - saha_dominant_log_ratio;

    const auto population = [=](const double log_weight) {
      return log_weight >= window ? std::exp(log_weight - log_partition) : 0.0;
    };

    const int nstates = z + 1;
    double mean_z = 0.0;
    double sum_ion_pot = 0.0;
    double log_weight = 0.0;
    for (int s = 1; s < nstates; ++s) {
      log_weight += species_log_saha(s - 1) - log_shared_ne;
      const double fraction = population(log_weight);
      mean_z += fraction * static_cast<double>(s);
      sum_ion_pot += fraction * species_sum_pot(s - 1);
    }

    // Linear response of the Saha populations (see saha.rst):
    //   sigma1 = sum_k nu_k Var_k(s), sigma2 = sum_k nu_k Cov_k(s, Phi),
    //   sigma3 = sum_k nu_k Var_k(Phi), over charge states s.
    // Use central moments about the means of the first pass, so a nearly
    // single-state element does not lose its variance due to cancellation.
    if (write_state) {
      double var_z = 0.0;
      double cov_z_phi = 0.0;
      double var_phi = 0.0;
      log_weight = 0.0;
      for (int s = 0; s < nstates; ++s) {
        if (s > 0) {
          log_weight += species_log_saha(s - 1) - log_shared_ne;
        }
        const double fraction = population(log_weight);
        const double dz = static_cast<double>(s) - mean_z;
        const double dphi =
            (s > 0 ? species_sum_pot(s - 1) : 0.0) - sum_ion_pot;
        var_z += fraction * dz * dz;
        cov_z_phi += fraction * dz * dphi;
        var_phi += fraction * dphi * dphi;
      }
      sum1 += nu * var_z;
      sum2 += nu * cov_z_phi;
      sum3 += nu * var_phi;
    }
    sum_e_ion_corr += nu * sum_ion_pot;
  }

  const double tau = 1.0 / rho;
  const double solved_free_ye = tau * n_e_solve * constants::amu_to_g;
  const double solved_ybar = tau * n_e_solve / N;
  const double solved_e_ion_corr = N * sum_e_ion_corr;

  if (write_state) {
    v.n_e(i, q) = n_e_solve;
    v.free_ye(i, q) = solved_free_ye;
    v.ybar(i, q) = solved_ybar;
    v.sigma1(i, q) = sum1;
    v.sigma2(i, q) = sum2;
    v.sigma3(i, q) = sum3;
    v.e_ion_corr(i, q) = solved_e_ion_corr;
  }

  // Fill lambda
  lambda[eos::paczynski_lambda::number_density] = N;
  lambda[eos::paczynski_lambda::free_ye] = solved_free_ye;
  lambda[eos::paczynski_lambda::ybar] = solved_ybar;
  lambda[eos::paczynski_lambda::sigma1] = sum1;
  lambda[eos::paczynski_lambda::sigma2] = sum2;
  lambda[eos::paczynski_lambda::sigma3] = sum3;
  lambda[eos::paczynski_lambda::e_ion_corr] = solved_e_ion_corr;
  lambda[eos::EOS_LAMBDA_TEMPERATURE] = temperature;
}

// Root-form residual of the coupled temperature/ionization system:
// f(T) = model(rho, T, lambda(T)) - target, with lambda(T) the Saha state
// A non-null lambda_out receives lambda(T), and the Saha state of the point
// is then also written to the persistent views.
template <eos::EOSInversion Inversion>
KOKKOS_FUNCTION auto
coupled_temperature_residual(const double temperature, const double rho,
                             const eos::EOS &eos,
                             const CoupledSolverContent &content,
                             double *const electron_density_guess = nullptr,
                             double *const lambda_out = nullptr) -> double {
  double local_lambda[eos::EOS_LAMBDA_SIZE];
  double *const lambda = lambda_out != nullptr ? lambda_out : local_lambda;
  compute_coupled_saha_state(temperature, rho, content, lambda,
                             lambda_out != nullptr, electron_density_guess);
  if constexpr (Inversion == eos::EOSInversion::Pressure) {
    return pressure_from_density_temperature(eos, rho, temperature, lambda) -
           content.target_var;
  } else { // sie inversion
    return sie_from_density_temperature(eos, rho, temperature, lambda) -
           content.target_var;
  }
}

struct SahaRefreshOptions {
  // Also write density, momentum density, sie, pressure, and sound speed.
  bool fill_thermodynamics = false;

  // Energy inversion only: solve at the nodes, not at the faces.
  bool nodes_only = false;

  // Energy inversion only. When allocated, coupled_cv receives
  // d sie / dT of the coupled map sie(rho, T, lambda(T)), and
  // coupled_cv_temperature the temperature of that value. A point whose
  // temperature is within coupled_cv_rtol of its temperature keeps
  // its value. Set coupled_cv_temperature to zero to force a reset.
  AthelasArray2D<double> coupled_cv;
  AthelasArray2D<double> coupled_cv_temperature;
};

// Relative temperature change below which a stored coupled cv is kept.
// This is for performance.
static constexpr double coupled_cv_rtol = 1.0e-4;

// The first point where the coupled temperature/Saha solve failed.
struct SahaFailure {
  int cell = -1;
  int node = -1;
  TemperatureSolveStatus status = TemperatureSolveStatus::NonfiniteEndpoint;
  double density = 0.0;
  double target = 0.0; // The specific internal energy or pressure.
  double warm_start = 0.0; // The temperature guess.
  double lower_temperature = 0.0;
  double upper_temperature = 0.0;
  double lower_residual = 0.0;
  double upper_residual = 0.0;
};

// Result of a coupled temperature/Saha solve: success, or the first failed
// point.
using SahaResult = std::expected<void, SahaFailure>;

// Solve the coupled temperature/Saha state at every point. Return success,
// otherwise the first failed point. After a failure, the failed points keep a
// trial state. Use it where a failure is an expected result, for example at a
// Newton trial state.
template <eos::EOSInversion Inversion>
[[nodiscard]] auto
try_compute_temperature_with_saha(StageData &stage_data, const Mesh &mesh,
                                  SahaRefreshOptions options = {})
    -> SahaResult;

// As try_compute_temperature_with_saha, but a failure is an error.
template <eos::EOSInversion Inversion>
void compute_temperature_with_saha(StageData &stage_data, const Mesh &mesh,
                                   SahaRefreshOptions options = {});

// At each interior face: set the gas temperature from the nodal temperatures
// and the Saha state at that temperature and the face density. There is no
// energy inversion, and the face internal energy is not used. Domain
// boundary faces are skipped. The nodal temperatures must be current.
void compute_face_saha_states(StageData &stage_data, const Mesh &mesh);

// At every interior node: set the specific total energy from the gas
// temperature in `derived` and the Saha state of the last solve, and keep the
// velocity. Use after compute_temperature_with_saha<EOSInversion::Pressure>.
// Requires ionization.
void set_energy_from_saha_temperature(StageData &stage_data, const Mesh &mesh);

// At every interior node, split the total pressure between the gas and an
// extra pressure that depends on the gas temperature: solve
//   P_gas(rho, T) + extra_pressure(i, q, T) = total
// for the gas pressure, with T from the coupled Saha pressure inversion, by
// bisection on [0, total]. The bracket holds when extra_pressure does not
// decrease with T. total is indexed (i - ilo) * nnodes + q and must be
// positive. The solution is left in the nodal derived pressure and gas
// temperature and in the Saha state. Requires ionization. A residual above
// 1e-6 of the total (no root in the bracket) is an error.
void split_total_pressure(
    StageData &stage_data, const Mesh &mesh, const std::vector<double> &total,
    const std::function<double(int, int, double)> &extra_pressure);

} // namespace athelas::atom
