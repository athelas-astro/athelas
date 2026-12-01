#pragma once
/**
 * @file eos.hpp
 * --------------
 *
 * @brief Declares equation of state classes that implement the EosBase
 * interface
 *
 * @details Defines specific equation of state implementations that inherit
 *          from the EosBase template class. It serves as the central
 * declaration point for all EOS classes in the codebase, with their
 * implementations provided in separate .cpp files.
 *
 *          We support the following equations of state:
 *          - Paczynski: stellar EOS adjusted for partial ionization
 *          - IdealGas (default): ideal gas EOS
 *          - Polytropic: Stellar polytrope EOS
 *          - Marshak: Weird ideal gas for Marshak test.
 *
 *          Note: implementations are supplied in eos-specific cpp files.
 */

#include "eos/eos_base.hpp"
#include "solvers/root_finders.hpp"
#include "utils/error.hpp"

namespace athelas::eos {

// Sets the size of an EOS lambda.
constexpr int EOS_LAMBDA_SIZE = 8;
constexpr int EOS_LAMBDA_TEMPERATURE = 7;

// Upper end of every temperature inversion bracket [K]. The coupled
// temperature/Saha solve uses the same ceiling.
inline constexpr double temperature_ceiling = 1.0e12;

/**
 * Slots of the EOS lambda used by the Paczynski EOS. The Saha solve fills
 * slots 0 to 6 (see docs/src/saha.rst). Slot EOS_LAMBDA_TEMPERATURE (7) holds
 * the temperature, which the inversions use as the initial guess.
 * This may warrent renaming.
 *
 * For species k: nu_k = abar X_k / A_k is its number fraction of nuclei,
 * y_{k,s} the population of charge state s, and
 * Phi_{k,s} = chi_{k,0} + ... + chi_{k,s-1} the energy to ionize a
 * neutral atom to state s (Phi_{k,0} = 0). Var_k and Cov_k are moments over
 * the populations y_{k,s}.
 *
 *   0: number_density -- N, nuclei per gram
 *                        Ion pressure is N rho k_B T.
 *   1: free_ye        -- free electrons per baryon, n_e / (rho N_A).
 *   2: ybar           -- free electrons per nucleus, n_e / (N rho).
 *   3: sigma1         -- sum_k nu_k Var_k(s)
 *   4: sigma2         -- sum_k nu_k Cov_k(s, Phi)
 *   5: sigma3         -- sum_k nu_k Var_k(Phi)
 *   6: e_ion_corr     -- ionization energy per gram, N sum_k nu_k <Phi>_k
 *                        relative to neutral atoms.
 *
 * sigma1-3 are the linear response of the populations to T and n_e.
 */
namespace paczynski_lambda {
constexpr int number_density = 0;
constexpr int free_ye = 1;
constexpr int ybar = 2;
constexpr int sigma1 = 3;
constexpr int sigma2 = 4;
constexpr int sigma3 = 5;
constexpr int e_ion_corr = 6;
} // namespace paczynski_lambda

/**
 * @struct EOSLambda
 * @brief Wrapper around double* to pass to eos
 */
struct EOSLambda {
  double data[EOS_LAMBDA_SIZE] = {};

  [[nodiscard]]
  KOKKOS_INLINE_FUNCTION auto ptr() -> double * {
    return data;
  }
};

/**
 * @class Paczynski
 * @brief Paczynski stellar equation of state
 *
 * @details The Paczynski equation of state adjusted for partial ionization.
 *          The pressure is the ion pressure plus an electron pressure that
 *          combines the nondegenerate and the (nonrelativistic and
 *          relativistic) degenerate limits.
 */
class Paczynski : public EosBase<Paczynski> {
 public:
  static constexpr double default_temperature_floor = 500.0; // K

  Paczynski() = default;
  Paczynski(const double abstol, const double reltol, const int max_iters,
            const double temperature_floor = default_temperature_floor)
      : root_finder_(
            root_finders::ToleranceConfig<double, root_finders::RelativeError>{
                .abs_tol = abstol,
                .rel_tol = reltol,
                .max_iterations = max_iters}),
        temperature_floor_(temperature_floor) {}

  [[nodiscard]] auto temperature_floor() const noexcept -> double {
    return temperature_floor_;
  }

  static auto pressure_from_density_temperature(double rho, double temp,
                                                const double *lambda) -> double;
  auto temperature_from_density_sie(double rho, double sie,
                                    const double *lambda) const -> double;
  auto temperature_from_density_pressure(double rho, double pressure,
                                         const double *lambda) const -> double;
  auto sound_speed_from_density_temperature_pressure(double rho, double temp,
                                                     double pressure,
                                                     const double *lambda) const
      -> double;
  auto pressure_from_conserved(double tau, double V, double EmT,
                               const double *lambda) const -> double;
  auto sound_speed_from_conserved(double tau, double V, double EmT,
                                  const double *lambda) const -> double;
  auto temperature_from_conserved(double tau, double V, double E,
                                  const double *lambda) const -> double;
  auto sie_from_density_pressure(double rho, double pressure,
                                 const double *lambda) const -> double;
  static auto sie_from_density_temperature(double rho, double temperature,
                                           const double *lambda) -> double;
  [[nodiscard]] auto gamma1() const -> double;
  [[nodiscard]] auto gamma1(double tau, double V, double EmT,
                            const double *lambda) const -> double;
  [[nodiscard]] auto gamma1_from_density_temperature_pressure(
      double rho, double temp, double pressure, const double *lambda) const
      -> double;
  [[nodiscard]] auto cv_from_density_temperature(double rho, double temp,
                                                 const double *lambda) const
      -> double;
  [[nodiscard]] static auto p_end(double rho, double T, double ybar, double N)
      -> double;
  [[nodiscard]] static auto p_ednr(double rho, double ye) -> double;
  [[nodiscard]] static auto p_edr(double rho, double ye) -> double;
  [[nodiscard]] static auto p_ed(double p_ednr, double p_edr) -> double;
  [[nodiscard]] static auto p_e(double p_end, double p_ed) -> double;
  [[nodiscard]] static auto p_ion(double rho, double T, double N) -> double;
  [[nodiscard]] static auto degeneracy_factor(double p_ednr, double p_edr)
      -> double;

  // --- internal funcs ---
  // TODO(astrobarker): The following 2 functions need an identical API.
  // However, I recompute some things unnecessarily. Make the arg lists bigger.
  [[nodiscard]] static auto dsie_dt(double T, double rho, const double *lambda)
      -> double;
  [[nodiscard]] static auto dp_dt(double T, double rho, const double *lambda)
      -> double;
  [[nodiscard]] static auto dp_drho(double T, double rho, double ybar,
                                    double pend, double ped, double f, double N,
                                    double sigma1) -> double;
  [[nodiscard]] auto eps_min(double rho, const double *lambda) const -> double;

 private:
  root_finders::RootFinder<double, root_finders::RegulaFalsiAlgorithm<double>,
                           root_finders::RelativeError>
      root_finder_;
  double temperature_floor_ = default_temperature_floor;
};

/**
 * @class IdealGas
 * @brief Ideal gas equation of state
 *
 * @details A standard ideal gas EOS P = (\gamma - 1) u
 */
class IdealGas : public EosBase<IdealGas> {
 public:
  IdealGas() = default;
  explicit IdealGas(double gm) : gamma_(gm) {
    if (gamma_ <= 0.0) {
      throw_athelas_error(" ! IdealGas :: Adiabatic gamma <= 0.0!");
    }
  }

  auto pressure_from_density_temperature(double rho, double temp,
                                         const double *lambda) const -> double;
  auto temperature_from_density_sie(double rho, double sie,
                                    const double *lambda) const -> double;
  auto temperature_from_density_pressure(double rho, double pressure,
                                         const double *lambda) const -> double;
  auto sound_speed_from_density_temperature_pressure(double rho, double temp,
                                                     double pressure,
                                                     const double *lambda) const
      -> double;
  auto pressure_from_conserved(double tau, double V, double EmT,
                               const double *lambda) const -> double;
  auto sound_speed_from_conserved(double tau, double V, double EmT,
                                  const double *lambda) const -> double;
  auto temperature_from_conserved(double tau, double V, double E,
                                  const double *lambda) const -> double;
  auto sie_from_density_pressure(double rho, double pressure,
                                 const double *lambda) const -> double;
  auto sie_from_density_temperature(double rho, double temperature,
                                    const double *lambda) const -> double;
  [[nodiscard]] auto gamma1(double tau, double V, double EmT,
                            const double *lambda) const noexcept -> double;
  [[nodiscard]] auto gamma1() const noexcept -> double;
  [[nodiscard]] auto cv_from_density_temperature(double rho, double temp,
                                                 const double *lambda) const
      -> double;

 private:
  double gamma_{};
};

/**
 * @class Polytropic
 * @brief polytropic equation of state: P = K rho^(1 + 1/n)
 * TODO(astrobarker): Can be cleaned up with an internal P(rho) func.
 */
class Polytropic : public EosBase<Polytropic> {
 public:
  Polytropic() = default;
  explicit Polytropic(double k, double n) : k_(k), n_(n) {
    if (k_ <= 0.0) {
      throw_athelas_error(" ! Polytropic :: k <= 0.0!");
    }
    if (n_ <= 0.0 || n > 5) {
      throw_athelas_error(" ! Polytropic :: n must be in (0.0, 5.0]!");
    }
  }

  auto pressure_from_density_temperature(double rho, double /*temp*/,
                                         const double *lambda) const -> double;
  auto temperature_from_density_sie(double rho, double sie,
                                    const double *lambda) const -> double;
  auto temperature_from_density_pressure(double rho, double pressure,
                                         const double *lambda) const -> double;
  auto sound_speed_from_density_temperature_pressure(double rho, double temp,
                                                     double pressure,
                                                     const double *lambda) const
      -> double;
  auto pressure_from_conserved(double tau, double V, double EmT,
                               const double *lambda) const -> double;
  auto sound_speed_from_conserved(double tau, double V, double EmT,
                                  const double *lambda) const -> double;
  auto temperature_from_conserved(double tau, double V, double E,
                                  const double *lambda) const -> double;
  auto sie_from_density_pressure(double rho, double pressure,
                                 const double *lambda) const -> double;
  auto sie_from_density_temperature(double rho, double temperature,
                                    const double *lambda) const -> double;
  [[nodiscard]] auto gamma1(double tau, double V, double EmT,
                            const double *lambda) const noexcept -> double;
  [[nodiscard]] auto gamma1() const noexcept -> double;
  auto cv_from_density_temperature(double rho, double temp,
                                   const double *lambda) const -> double;

 private:
  double k_{};
  double n_{}; // polytropic index. technically an int -- dont want to cast
};

/**
 * @class Marshak
 * @brief Marshak equation of state
 *
 * @details A standard ideal gas EOS with a weird temperature
 *            P = (\gamma - 1) u
 *            T = (E_r/a)^(1/4)
 * TODO(astrobarker): thread alpha in
 */
class Marshak : public EosBase<Marshak> {
 public:
  Marshak() = default;
  explicit Marshak(double gm) : gamma_(gm) {
    if (gamma_ <= 0.0) {
      throw_athelas_error(" ! Marshak :: Adiabatic gamma <= 0.0!");
    }
  }

  auto pressure_from_density_temperature(double rho, double temp,
                                         const double *lambda) const -> double;
  auto temperature_from_density_sie(double rho, double sie,
                                    const double *lambda) const -> double;
  auto temperature_from_density_pressure(double rho, double pressure,
                                         const double *lambda) const -> double;
  auto sound_speed_from_density_temperature_pressure(double rho, double temp,
                                                     double pressure,
                                                     const double *lambda) const
      -> double;
  auto pressure_from_conserved(double tau, double V, double EmT,
                               const double *lambda) const -> double;
  auto sound_speed_from_conserved(double tau, double V, double EmT,
                                  const double *lambda) const -> double;
  auto temperature_from_conserved(double tau, double V, double E,
                                  const double *lambda) const -> double;
  auto sie_from_density_pressure(double rho, double pressure,
                                 const double *lambda) const -> double;
  auto sie_from_density_temperature(double rho, double temperature,
                                    const double *lambda) const -> double;
  [[nodiscard]] auto gamma1(double tau, double V, double EmT,
                            const double *lambda) const noexcept -> double;
  [[nodiscard]] auto gamma1() const noexcept -> double;
  auto cv_from_density_temperature(double rho, double temp,
                                   const double *lambda) const -> double;

 private:
  double gamma_{};
};

/**
 * @brief Template function to get minimum specific internal energy for an EOS
 *
 * @details Default implementation returns 0.0. Specializations can be provided
 *          for EOS models that have a non-zero minimum specific internal
 * energy.
 */
template <class EOS>
[[nodiscard]] auto min_sie(const EOS & /*eos*/, double /*rho*/,
                           const double * /*lambda*/) -> double {
  return 0.0;
}

/**
 * @brief Specialization of min_sie for Paczynski EOS
 *
 * @details Calls the eps_min function to get the minimum specific internal
 *          energy for the Paczynski equation of state.
 */
template <>
[[nodiscard]] inline auto
min_sie<athelas::eos::Paczynski>(const athelas::eos::Paczynski &eos, double rho,
                                 const double *lambda) -> double {
  return eos.eps_min(rho, lambda);
}

/**
 * @brief Lower end of an EOS's temperature domain.
 *
 * @details Default implementation returns 0.0: the temperature is only
 *          required to be positive. The Paczynski EOS has a configurable
 *          floor.
 */
template <class EOS>
[[nodiscard]] auto temperature_floor(const EOS & /*eos*/) -> double {
  return 0.0;
}

template <>
[[nodiscard]] inline auto
temperature_floor<athelas::eos::Paczynski>(const athelas::eos::Paczynski &eos)
    -> double {
  return eos.temperature_floor();
}

} // namespace athelas::eos
