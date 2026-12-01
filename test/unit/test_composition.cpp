#include <cmath>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "composition/compdata.hpp"
#include "composition/composition.hpp"
#include "composition/saha.hpp"

namespace {

struct OneIonizationLevel {
  athelas::atom::IonLevel level;

  [[nodiscard]] auto operator()(const int /*state*/) const
      -> athelas::atom::IonLevel {
    return level;
  }
};

struct ThreeLogSahaFactors {
  double values[3];

  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto operator()(const int state) const
      -> double {
    return values[state];
  }
};

} // namespace

TEST_CASE("Saha mixture uses one shared electron density", "[composition]") {
  using athelas::atom::log_saha_factor;
  using athelas::atom::saha_charge_state;
  using athelas::root_finders::AbsoluteError;
  using athelas::root_finders::RegulaFalsiAlgorithm;
  using athelas::root_finders::RootFinder;

  constexpr double temperature = 1.0e4;
  constexpr double hydrogen_nuclei = 3.0e17;
  constexpr double fixed_electrons = 2.0e16;
  const OneIonizationLevel hydrogen{
      {.chi = 13.6 * athelas::constants::ev_to_erg,
       .g_lower = 2.0,
       .g_upper = 1.0}};
  const double saha_factor =
      std::exp(log_saha_factor(temperature, hydrogen.level));

  const auto neutrality = [&](const double log_ne) {
    const double ne = std::exp(log_ne);
    const auto charge = saha_charge_state(temperature, log_ne, hydrogen, 1);
    return ne - fixed_electrons - hydrogen_nuclei * charge.mean_charge;
  };

  const RootFinder<double, RegulaFalsiAlgorithm<double>, AbsoluteError> solver(
      {.abs_tol = 1.0e-12, .rel_tol = 0.0, .max_iterations = 64});
  const double ne_min =
      fixed_electrons + athelas::atom::NEUTRAL_ZBAR * hydrogen_nuclei;
  const double ne_max = fixed_electrons + hydrogen_nuclei;
  const double ne =
      std::exp(solver.solve(neutrality, std::log(ne_min), std::log(ne_max),
                            std::log(0.5 * hydrogen_nuclei)));

  // For one ionization level, <Z> = K / (n_e + K). Charge neutrality
  // therefore reduces to a quadratic with this positive root.
  const double linear_coefficient = saha_factor - fixed_electrons;
  const double constant = -saha_factor * (fixed_electrons + hydrogen_nuclei);
  const double expected_ne =
      0.5 *
      (-linear_coefficient +
       std::sqrt(linear_coefficient * linear_coefficient - 4.0 * constant));
  REQUIRE(ne == Catch::Approx(expected_ne).epsilon(2.0e-12));

  const auto charge = saha_charge_state(temperature, std::log(ne), hydrogen, 1);
  const double expected_mean = saha_factor / (ne + saha_factor);
  REQUIRE(charge.mean_charge == Catch::Approx(expected_mean).epsilon(2.0e-14));
  REQUIRE(
      charge.charge_variance ==
      Catch::Approx(expected_mean * (1.0 - expected_mean)).epsilon(2.0e-14));
  REQUIRE(ne ==
          Catch::Approx(fixed_electrons + hydrogen_nuclei * charge.mean_charge)
              .epsilon(2.0e-12));

  const auto neutral =
      saha_charge_state(temperature, std::log(saha_factor) + 40.0, hydrogen, 1);
  REQUIRE(neutral.dominant_state == 0);
  REQUIRE(neutral.mean_charge == 0.0);

  const auto fully_ionized =
      saha_charge_state(temperature, std::log(saha_factor) - 40.0, hydrogen, 1);
  REQUIRE(fully_ionized.dominant_state == 1);
  REQUIRE(fully_ionized.mean_charge == 1.0);
}

TEST_CASE("Saha ladder does not assume monotone ionization ratios",
          "[composition]") {
  using athelas::atom::saha_charge_state_from_factors;

  const ThreeLogSahaFactors middle_peak{{-40.0, 80.0, -40.0}};
  const auto middle = saha_charge_state_from_factors(0.0, middle_peak, 3);
  REQUIRE(middle.dominant_state == 2);
  REQUIRE(middle.mean_charge == 2.0);

  const ThreeLogSahaFactors split_endpoints{{-80.0, 40.0, 40.0}};
  const auto split = saha_charge_state_from_factors(0.0, split_endpoints, 3);
  REQUIRE(split.dominant_state == -1);
  REQUIRE(split.mean_charge == Catch::Approx(1.5));
}

TEST_CASE("More mean ionization has the expected iron charge",
          "[composition]") {
  constexpr double density = 0.25173665;
  constexpr double temperature = 29747.1;
  const auto state =
      athelas::atom::more_mean_ionization(temperature, density, 26, 1.0 / 56.0);

  // The fit coefficients have about six significant digits. A relative
  // tolerance of 1e-6 still detects a wrong fit. The fit takes the
  // temperature in eV, so the reference value depends on k_B and on the eV
  // conversion (exact SI value).
  REQUIRE(state.mean_charge == Catch::Approx(1.42939593299).epsilon(1.0e-6));
  REQUIRE(state.lower_state == 1);
  REQUIRE(state.upper_fraction ==
          Catch::Approx(state.mean_charge - 1.0).epsilon(1.0e-14));

  const auto hot =
      athelas::atom::more_mean_ionization(1.0e12, density, 26, 1.0 / 56.0);
  REQUIRE(hot.mean_charge > 25.0);
  REQUIRE(hot.mean_charge <= 26.0);
}

TEST_CASE("Saha selectors match species by nuclear identity", "[composition]") {
  athelas::AthelasArray1D<int> charge("charge", 4);
  athelas::AthelasArray1D<int> neutron_number("neutron number", 4);
  auto charge_h = Kokkos::create_mirror_view(charge);
  auto neutron_h = Kokkos::create_mirror_view(neutron_number);
  charge_h(0) = 6;
  neutron_h(0) = 6;
  charge_h(1) = 2;
  neutron_h(1) = 2;
  charge_h(2) = 1;
  neutron_h(2) = 0;
  charge_h(3) = 8;
  neutron_h(3) = 8;
  Kokkos::deep_copy(charge, charge_h);
  Kokkos::deep_copy(neutron_number, neutron_h);

  athelas::atom::IonizationState ionization(
      1, 1, charge, neutron_number, {1, 2}, {1, 4},
      std::string(ATHELAS_TEST_SOURCE_DIR) + "/data/atomic_data_ionization.dat",
      std::string(ATHELAS_TEST_SOURCE_DIR) +
          "/data/atomic_data_degeneracy_factors.dat");
  const auto selected = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), ionization.detailed_species());

  REQUIRE(selected(0) == 0);
  REQUIRE(selected(1) == 1);
  REQUIRE(selected(2) == 1);
  REQUIRE(selected(3) == 0);
}

TEST_CASE("Saha sigma terms give the equilibrium Paczynski derivatives",
          "[composition]") {
  // The Paczynski cv, (dp/dT)_rho, and (dp/drho)_T use sigma1..3 for the
  // ionization response. With the exact Saha moments they must equal finite
  // differences of the equilibrium solve, through both the hydrogen and the
  // helium recombination and on both sides of half ionization.
  using athelas::AthelasArray1D;
  using athelas::AthelasArray2D;
  using athelas::AthelasArray3D;
  using athelas::eos::Paczynski;
  namespace lam = athelas::eos::paczynski_lambda;

  constexpr int n_species = 2;
  AthelasArray1D<int> charge("charge", n_species);
  AthelasArray1D<int> neutron_number("neutron number", n_species);
  AthelasArray1D<double> inv_atomic_mass("inv A", n_species);
  AthelasArray3D<double> mass_fractions("X", 1, 1, n_species);
  AthelasArray2D<double> abar("abar", 1, 1);
  AthelasArray2D<double> number_density("N", 1, 1);
  AthelasArray2D<double> electron_density("n_e", 1, 1);

  const double x_h = 0.7;
  const double x_he = 0.3;
  const double inv_n = (x_h / 1.0) + (x_he / 4.0);
  {
    auto charge_h = Kokkos::create_mirror_view(charge);
    auto neutron_h = Kokkos::create_mirror_view(neutron_number);
    auto inv_a_h = Kokkos::create_mirror_view(inv_atomic_mass);
    auto x_host = Kokkos::create_mirror_view(mass_fractions);
    auto abar_h = Kokkos::create_mirror_view(abar);
    auto n_h = Kokkos::create_mirror_view(number_density);
    charge_h(0) = 1;
    neutron_h(0) = 0;
    inv_a_h(0) = 1.0;
    x_host(0, 0, 0) = x_h;
    charge_h(1) = 2;
    neutron_h(1) = 2;
    inv_a_h(1) = 0.25;
    x_host(0, 0, 1) = x_he;
    abar_h(0, 0) = 1.0 / inv_n;
    n_h(0, 0) = inv_n * athelas::constants::N_A;
    Kokkos::deep_copy(charge, charge_h);
    Kokkos::deep_copy(neutron_number, neutron_h);
    Kokkos::deep_copy(inv_atomic_mass, inv_a_h);
    Kokkos::deep_copy(mass_fractions, x_host);
    Kokkos::deep_copy(abar, abar_h);
    Kokkos::deep_copy(number_density, n_h);
  }

  athelas::atom::IonizationState ionization(
      1, 1, charge, neutron_number, {1, 2}, {1, 4},
      std::string(ATHELAS_TEST_SOURCE_DIR) + "/data/atomic_data_ionization.dat",
      std::string(ATHELAS_TEST_SOURCE_DIR) +
          "/data/atomic_data_degeneracy_factors.dat");
  const auto *const atomic_data = ionization.atomic_data();

  std::vector<double> scratch(
      static_cast<std::size_t>(ionization.saha_factor_count()));
  const athelas::ScratchPad1D<double> log_saha_factors(scratch.data(),
                                                       scratch.size());

  const athelas::atom::SahaViews views{
      .mass_fractions_nodal = mass_fractions,
      .zbar = ionization.zbar(),
      .free_ye = ionization.free_ye(),
      .n_e = electron_density,
      .number_density = number_density,
      .ybar = ionization.ybar(),
      .abar = abar,
      .e_ion_corr = ionization.e_ion_corr(),
      .sigma1 = ionization.sigma1(),
      .sigma2 = ionization.sigma2(),
      .sigma3 = ionization.sigma3(),
      .species = charge,
      .detailed_species = ionization.detailed_species(),
      .inv_atomic_mass = inv_atomic_mass,
      .mean_z_four_thirds = ionization.mean_z_four_thirds(),
      .mean_log_density_scale = ionization.mean_log_density_scale(),
      .species_offsets = atomic_data->offsets(),
      .ion_data = atomic_data->ion_data(),
      .sum_pots = atomic_data->sum_pots(),
      .eb = athelas::IndexRange(std::make_pair(0, n_species - 1))};
  const athelas::atom::CoupledSolverContent content{.views = views,
                                                    .log_saha_factors =
                                                        log_saha_factors,
                                                    .i = 0,
                                                    .q = 0,
                                                    .target_var = 0.0};

  struct State {
    double lambda[athelas::eos::EOS_LAMBDA_SIZE];
    double sie;
    double pressure;
  };
  const auto solve = [&](const double rho, const double temperature) {
    State state{};
    athelas::atom::compute_coupled_saha_state(temperature, rho, content,
                                              state.lambda, true);
    state.sie =
        Paczynski::sie_from_density_temperature(rho, temperature, state.lambda);
    state.pressure = Paczynski::pressure_from_density_temperature(
        rho, temperature, state.lambda);
    return state;
  };

  const auto dp_drho = [](const double rho, const double temperature,
                          const double *const lambda) {
    const double n = lambda[lam::number_density];
    const double ye = lambda[lam::free_ye];
    const double ybar = lambda[lam::ybar];
    const double pednr = Paczynski::p_ednr(rho, ye);
    const double pedr = Paczynski::p_edr(rho, ye);
    const double ped = Paczynski::p_ed(pednr, pedr);
    const double pend = Paczynski::p_end(rho, temperature, ybar, n);
    const double f = Paczynski::degeneracy_factor(pednr, pedr);
    return Paczynski::dp_drho(temperature, rho, ybar, pend, ped, f, n,
                              lambda[lam::sigma1]);
  };

  constexpr double step = 1.0e-4;
  constexpr double tolerance = 1.0e-4;
  for (const double rho : {1.0e-12, 1.0e-9}) {
    for (const double temperature :
         {4500.0, 5500.0, 6500.0, 7500.0, 9000.0, 12000.0, 20000.0, 35000.0,
          50000.0, 80000.0}) {
      const auto center = solve(rho, temperature);
      const double h_t = step * temperature;
      const auto t_plus = solve(rho, temperature + h_t);
      const auto t_minus = solve(rho, temperature - h_t);
      const double h_rho = step * rho;
      const auto rho_plus = solve(rho + h_rho, temperature);
      const auto rho_minus = solve(rho - h_rho, temperature);

      const double cv_fd = (t_plus.sie - t_minus.sie) / (2.0 * h_t);
      const double dpdt_fd = (t_plus.pressure - t_minus.pressure) / (2.0 * h_t);
      const double dpdrho_fd =
          (rho_plus.pressure - rho_minus.pressure) / (2.0 * h_rho);

      const double cv = Paczynski::dsie_dt(temperature, rho, center.lambda);
      const double dpdt = Paczynski::dp_dt(temperature, rho, center.lambda);
      const double dpdrho = dp_drho(rho, temperature, center.lambda);

      CAPTURE(rho, temperature, center.lambda[lam::ybar], cv, cv_fd, dpdt,
              dpdt_fd, dpdrho, dpdrho_fd);
      CHECK(std::abs(cv / cv_fd - 1.0) < tolerance);
      CHECK(std::abs(dpdt / dpdt_fd - 1.0) < tolerance);
      CHECK(std::abs(dpdrho / dpdrho_fd - 1.0) < tolerance);
    }
  }
}
