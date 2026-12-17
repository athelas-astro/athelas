#include "composition/saha.hpp"
#include "kokkos_abstraction.hpp"

#include <algorithm>
#include <cmath>
#include <expected>
#include <format>

#include "fluid/thermodynamic_reconstruction.hpp"
#include "utils/error.hpp"

namespace athelas::atom {

namespace {
// The Saha views of the stage. Ionization must be enabled.
auto saha_views(StageData &stage_data) -> SahaViews {
  const auto *const comps = stage_data.comps();
  auto mass_fractions_nodal = stage_data.get_field("composition");
  auto species = comps->charge();
  auto inv_atomic_mass = comps->inverse_atomic_mass();
  auto abar = comps->abar();
  auto n_e = comps->electron_number_density();
  auto number_density = comps->number_density();
  auto *species_indexer = comps->species_indexer();

  auto *const ionization_state = stage_data.ionization_state();
  auto detailed_species = ionization_state->detailed_species();
  auto mean_z_four_thirds = ionization_state->mean_z_four_thirds();
  auto mean_log_density_scale = ionization_state->mean_log_density_scale();
  auto free_ye = ionization_state->free_ye();
  auto ybar = ionization_state->ybar();
  auto zbars = ionization_state->zbar();
  auto e_ion_corr = ionization_state->e_ion_corr();
  auto sigma1 = ionization_state->sigma1();
  auto sigma2 = ionization_state->sigma2();
  auto sigma3 = ionization_state->sigma3();

  const bool has_neuts = species_indexer->contains("neut");
  const int start_elem = has_neuts ? 1 : 0;
  const IndexRange eb(std::make_pair(start_elem, comps->n_species() - 1));

  const auto *const atomic_data = ionization_state->atomic_data();
  auto ion_data = atomic_data->ion_data();
  auto species_offsets = atomic_data->offsets();
  auto prefix_sum_pots = atomic_data->sum_pots();

  return SahaViews{.mass_fractions_nodal = mass_fractions_nodal,
                   .zbar = zbars,
                   .free_ye = free_ye,
                   .n_e = n_e,
                   .number_density = number_density,
                   .ybar = ybar,
                   .abar = abar,
                   .e_ion_corr = e_ion_corr,
                   .sigma1 = sigma1,
                   .sigma2 = sigma2,
                   .sigma3 = sigma3,
                   .species = species,
                   .detailed_species = detailed_species,
                   .inv_atomic_mass = inv_atomic_mass,
                   .mean_z_four_thirds = mean_z_four_thirds,
                   .mean_log_density_scale = mean_log_density_scale,
                   .species_offsets = species_offsets,
                   .ion_data = ion_data,
                   .sum_pots = prefix_sum_pots,
                   .eb = eb};
}
} // namespace

template <eos::EOSInversion Inversion>
auto try_compute_temperature_with_saha(StageData &stage_data, const Mesh &mesh,
                                       const SahaRefreshOptions options)
    -> SahaResult {
  const auto nnodes = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());

  const IndexRange qb =
      (Inversion == eos::EOSInversion::Pressure || options.nodes_only)
          ? IndexRange(1, nnodes)
          : IndexRange(nnodes + 2);

  auto evolved = stage_data.get_field("evolved");
  auto derived = stage_data.get_field("derived");

  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const int idx_vel = stage_data.var_index("evolved", "velocity");
  const int idx_ener =
      stage_data.var_index("evolved", "specific_total_fluid_energy");
  const int idx_pressure = stage_data.var_index("derived", "pressure");
  const int idx_tgas = stage_data.var_index("derived", "gas_temperature");
  const int idx_rho = stage_data.var_index("derived", "density");
  const int idx_momentum = stage_data.var_index("derived", "momentum_density");
  const int idx_sie =
      stage_data.var_index("derived", "specific_internal_energy");
  const int idx_cs = stage_data.var_index("derived", "sound_speed");

  const auto &eos = stage_data.eos();
  const auto &basis = stage_data.basis();
  const double temperature_floor = eos::temperature_floor(eos);

  auto *const ionization_state = stage_data.ionization_state();
  const SahaViews views = saha_views(stage_data);
  auto n_e = views.n_e;

  const bool want_cv =
      Inversion == eos::EOSInversion::Sie && options.coupled_cv.extent(0) != 0;
  auto coupled_cv = options.coupled_cv;
  auto coupled_cv_temperature = options.coupled_cv_temperature;
  const bool fill_thermodynamics = options.fill_thermodynamics;

  auto phi = basis.phi();
  const std::size_t n_saha_factors =
      static_cast<std::size_t>(ionization_state->saha_factor_count());
  const int scratch_level = 1;
  const size_t scratch_size = ScratchPad1D<double>::shmem_size(n_saha_factors);

  // Reuse the diagnostic storage for failure tracking.
  auto failure = ionization_state->temperature_failure();
  auto failure_values = ionization_state->temperature_failure_values();
  static constexpr double h_rel = 1.0e-6;
  Kokkos::deep_copy(failure, 0);
  athelas::par_for_outer(
      DEFAULT_OUTER_LOOP_PATTERN, "EOS :: T/Saha solve", DevExecSpace(),
      scratch_size, scratch_level, ib.s, ib.e, qb.s, qb.e,
      KOKKOS_LAMBDA(athelas::team_mbr_t member, const int i, const int q) {
        ScratchPad1D<double> log_saha_factors(
            member.team_scratch(scratch_level), n_saha_factors);
        // The body is serial per point. Team scratch is shared by the threads
        // of a team, so exactly one thread of each team does the solve.
        Kokkos::single(Kokkos::PerTeam(member), [&]() {
          const double rho =
              1.0 / basis::basis_eval(phi, evolved, i, idx_tau, q);
          const double temperature_guess = derived(i, q, idx_tgas);

          double target_var = 0.0;
          if constexpr (Inversion == eos::EOSInversion::Pressure) {
            target_var = derived(i, q, idx_pressure);
          } else {
            target_var = fluid::specific_internal_energy_at_point(
                phi, evolved, i, q, nnodes, idx_vel, idx_ener);
          }

          const CoupledSolverContent content{.views = views,
                                             .log_saha_factors =
                                                 log_saha_factors,
                                             .i = i,
                                             .q = q,
                                             .target_var = target_var};

          // Each trial evaluation writes the Saha state. The
          // solve usually returns the temperature it evaluated last, and that
          // state is then already the converged one. A failed point keeps a
          // trial state, and the refresh throws.
          double electron_density_guess = n_e(i, q);
          double last_temperature = -1.0;
          double last_residual = 0.0;
          double last_lambda[eos::EOS_LAMBDA_SIZE];

          const auto evaluate = [&](const double temperature) {
            last_temperature = temperature;
            last_residual = coupled_temperature_residual<Inversion>(
                temperature, rho, eos, content, &electron_density_guess,
                last_lambda);
            return last_residual;
          };

          const auto result =
              solve_temperature_point(temperature_guess, evaluate,
                                      temperature_floor, std::abs(target_var));
          if (!result.succeeded()) {
            if (Kokkos::atomic_compare_exchange(&failure(0), 0, 1) == 0) {
              failure(1) = i;
              failure(2) = q;
              failure(3) = static_cast<int>(result.status);
              failure_values(0) = rho;
              failure_values(1) = target_var;
              failure_values(2) = temperature_guess;
              failure_values(3) = result.lower_temperature;
              failure_values(4) = result.upper_temperature;
              failure_values(5) = result.lower_residual;
              failure_values(6) = result.upper_residual;
            }
            return;
          }

          double lambda[eos::EOS_LAMBDA_SIZE];
          const bool last_is_root = result.temperature == last_temperature;
          if (last_is_root) {
            for (int k = 0; k < eos::EOS_LAMBDA_SIZE; ++k) {
              lambda[k] = last_lambda[k];
            }
          } else {
            compute_coupled_saha_state(result.temperature, rho, content, lambda,
                                       true, &electron_density_guess);
          }
          derived(i, q, idx_tgas) = result.temperature;

          if (want_cv) {
            // One-sided difference. These evaluations do not write the
            // persistent state. The value only enters a Newton Jacobian, so a
            // stored value is kept over a small temperature change.
            const double t = result.temperature;
            const double t_cv = coupled_cv_temperature(i, q);
            if (!(t_cv > 0.0) || std::abs(t - t_cv) > coupled_cv_rtol * t) {
              const double h = h_rel * t;
              double ne = electron_density_guess;
              const double f_h = coupled_temperature_residual<Inversion>(
                  t + h, rho, eos, content, &ne);
              const double f_0 = last_is_root
                                     ? last_residual
                                     : coupled_temperature_residual<Inversion>(
                                           t, rho, eos, content, &ne);

              coupled_cv(i, q) = (f_h - f_0) / h;
              coupled_cv_temperature(i, q) = t;
            }
          }

          if (fill_thermodynamics) {
            const double vel = basis::basis_eval(phi, evolved, i, idx_vel, q);
            const double sie =
                Inversion == eos::EOSInversion::Sie
                    ? target_var
                    : fluid::specific_internal_energy_at_point(
                          phi, evolved, i, q, nnodes, idx_vel, idx_ener);
            const double pressure = pressure_from_density_temperature(
                eos, rho, result.temperature, lambda);
            const double cs = sound_speed_from_density_temperature_pressure(
                eos, rho, result.temperature, pressure, lambda);

            derived(i, q, idx_rho) = rho;
            derived(i, q, idx_momentum) = rho * vel;
            derived(i, q, idx_sie) = sie;
            derived(i, q, idx_pressure) = pressure;
            derived(i, q, idx_cs) = cs;
          }
        });
      });

  const auto failure_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), failure);
  if (failure_h(0) == 0) {
    return {};
  }
  const auto values_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), failure_values);
  return std::unexpected(SahaFailure{
      .cell = failure_h(1),
      .node = failure_h(2),
      .status = static_cast<TemperatureSolveStatus>(failure_h(3)),
      .density = values_h(0),
      .target = values_h(1),
      .warm_start = values_h(2),
      .lower_temperature = values_h(3),
      .upper_temperature = values_h(4),
      .lower_residual = values_h(5),
      .upper_residual = values_h(6),
  });
}

void compute_face_saha_states(StageData &stage_data, const Mesh &mesh) {
  const int nnodes = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());

  auto evolved = stage_data.get_field("evolved");
  auto derived = stage_data.get_field("derived");

  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const int idx_tgas = stage_data.var_index("derived", "gas_temperature");

  const double temperature_floor = eos::temperature_floor(stage_data.eos());

  auto phi = stage_data.basis().phi();

  auto *const ionization_state = stage_data.ionization_state();
  const SahaViews views = saha_views(stage_data);

  auto n_e = views.n_e;
  const auto n_saha_factors =
      static_cast<std::size_t>(ionization_state->saha_factor_count());

  const int scratch_level = 1;
  const size_t scratch_size = ScratchPad1D<double>::shmem_size(n_saha_factors);

  athelas::par_for_outer(
      DEFAULT_OUTER_LOOP_PATTERN, "EOS :: Face Saha state", DevExecSpace(),
      scratch_size, scratch_level, ib.s, ib.e, 0, 1,
      KOKKOS_LAMBDA(athelas::team_mbr_t member, const int i, const int side) {
        ScratchPad1D<double> log_saha_factors(
            member.team_scratch(scratch_level), n_saha_factors);
        Kokkos::single(Kokkos::PerTeam(member), [&]() {
          // A domain boundary face is not an interior face.
          if ((i == ib.s && side == 0) || (i == ib.e && side == 1)) {
            return;
          }
          const int q = (side == 0) ? 0 : nnodes + 1;
          const double rho =
              1.0 / basis::basis_eval(phi, evolved, i, idx_tau, q);

          const double temperature = fluid::face_temperature_from_nodes(
              phi, derived, idx_tgas, i, q, nnodes, temperature_floor);

          if (!(rho > 0.0) || !std::isfinite(temperature)) {
            return;
          }

          const CoupledSolverContent content{.views = views,
                                             .log_saha_factors =
                                                 log_saha_factors,
                                             .i = i,
                                             .q = q,
                                             .target_var = 0.0};
          double lambda[eos::EOS_LAMBDA_SIZE];
          double electron_density_guess = n_e(i, q);
          compute_coupled_saha_state(temperature, rho, content, lambda, true,
                                     &electron_density_guess);
          derived(i, q, idx_tgas) = temperature;
        });
      });
}

template <eos::EOSInversion Inversion>
void compute_temperature_with_saha(StageData &stage_data, const Mesh &mesh,
                                   const SahaRefreshOptions options) {
  const auto result =
      try_compute_temperature_with_saha<Inversion>(stage_data, mesh, options);
  if (result) {
    return;
  }
  const auto &failure = result.error();
  const char *inversion =
      Inversion == eos::EOSInversion::Pressure ? "pressure" : "energy";
  throw_athelas_error(std::format(
      "Saha {} inversion failed: status={}, cell={}, node={}, density={}, "
      "target={}, warm_start={}, bracket=[{}, {}], residuals=[{}, {}]",
      inversion, to_string(failure.status), failure.cell, failure.node,
      failure.density, failure.target, failure.warm_start,
      failure.lower_temperature, failure.upper_temperature,
      failure.lower_residual, failure.upper_residual));
}

void set_energy_from_saha_temperature(StageData &stage_data, const Mesh &mesh) {
  athelas_requires(stage_data.enabled("ionization"),
                   "set_energy_from_saha_temperature requires ionization.");
  const int nNodes = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  auto evolved = stage_data.get_field("evolved");
  auto derived = stage_data.get_field("derived");
  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const int idx_vel = stage_data.var_index("evolved", "velocity");
  const int idx_ener =
      stage_data.var_index("evolved", "specific_total_fluid_energy");
  const int idx_tgas = stage_data.var_index("derived", "gas_temperature");
  const auto &eos = stage_data.eos();

  auto *const ionization_state = stage_data.ionization_state();
  auto number_density = stage_data.comps()->number_density();
  auto free_ye = ionization_state->free_ye();
  auto ybar = ionization_state->ybar();
  auto e_ion_corr = ionization_state->e_ion_corr();
  auto sigma1 = ionization_state->sigma1();
  auto sigma2 = ionization_state->sigma2();
  auto sigma3 = ionization_state->sigma3();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Saha :: Energy from temperature",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        for (int q = 0; q < nNodes; ++q) {
          const double temperature_q = derived(i, q + 1, idx_tgas);
          const double vel = evolved(i, q, idx_vel);
          eos::EOSLambda lambda;
          namespace lam = eos::paczynski_lambda;
          lambda.data[lam::number_density] = number_density(i, q + 1);
          lambda.data[lam::free_ye] = free_ye(i, q + 1);
          lambda.data[lam::ybar] = ybar(i, q + 1);
          lambda.data[lam::sigma1] = sigma1(i, q + 1);
          lambda.data[lam::sigma2] = sigma2(i, q + 1);
          lambda.data[lam::sigma3] = sigma3(i, q + 1);
          lambda.data[lam::e_ion_corr] = e_ion_corr(i, q + 1);
          lambda.data[eos::EOS_LAMBDA_TEMPERATURE] = temperature_q;
          evolved(i, q, idx_ener) = eos::sie_from_density_temperature(
                                        eos, 1.0 / evolved(i, q, idx_tau),
                                        temperature_q, lambda.ptr()) +
                                    0.5 * vel * vel;
        }
      });
}

void split_total_pressure(
    StageData &stage_data, const Mesh &mesh, const std::vector<double> &total,
    const std::function<double(int, int, double)> &extra_pressure) {
  athelas_requires(stage_data.enabled("ionization"),
                   "split_total_pressure requires ionization.");
  constexpr int bisections = 50; // 2^-50 of the bracket
  const int nn = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  auto derived = stage_data.get_field("derived");
  const int idx_pressure = stage_data.var_index("derived", "pressure");
  const int idx_tgas = stage_data.var_index("derived", "gas_temperature");
  auto derived_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), derived);

  const auto index = [&](const int i, const int q) -> int {
    return ((i - ib.s) * nn) + q;
  };

  // P_gas + extra - total at the Saha state of the last inversion.
  const auto residual = [&](const int i, const int q) -> double {
    return derived_h(i, q + 1, idx_pressure) +
           extra_pressure(i, q, derived_h(i, q + 1, idx_tgas)) -
           total[index(i, q)];
  };

  std::vector<double> lo(total.size(), 0.0);
  std::vector<double> hi = total;
  for (int k = 0; k <= bisections; ++k) {
    // Invert the midpoint gas pressure for T; the last pass leaves the Saha
    // state at the solution.
    for (int i = ib.s; i <= ib.e; ++i) {
      for (int q = 0; q < nn; ++q) {
        athelas_requires(total[index(i, q)] > 0.0,
                         "split_total_pressure: the total must be positive.");
        derived_h(i, q + 1, idx_pressure) =
            0.5 * (lo[index(i, q)] + hi[index(i, q)]);
      }
    }
    Kokkos::deep_copy(derived, derived_h);
    compute_temperature_with_saha<eos::EOSInversion::Pressure>(stage_data,
                                                               mesh);
    Kokkos::deep_copy(derived_h, derived);
    if (k == bisections) {
      break;
    }
    for (int i = ib.s; i <= ib.e; ++i) {
      for (int q = 0; q < nn; ++q) {
        const std::size_t n = index(i, q);
        (residual(i, q) < 0.0 ? lo[n] : hi[n]) =
            derived_h(i, q + 1, idx_pressure);
      }
    }
  }

  double worst = 0.0;
  int worst_i = ib.s;
  int worst_q = 0;
  for (int i = ib.s; i <= ib.e; ++i) {
    for (int q = 0; q < nn; ++q) {
      const double r = std::abs(residual(i, q)) / total[index(i, q)];
      if (r > worst) {
        worst = r;
        worst_i = i;
        worst_q = q;
      }
    }
  }

  // T is solved to temperature_solve_rtol, so the residual at a root is a
  // few times that (P_rr ~ T^4). A bracket without a root leaves a residual
  // of order one.
  constexpr double no_root = 1.0e-6;
  if (worst >= no_root) {
    const double t = derived_h(worst_i, worst_q + 1, idx_tgas);
    throw_athelas_error(std::format(
        "split_total_pressure: no root in [0, total] at cell {} node {}: "
        "total={:.6e}, gas pressure={:.6e}, T={:.6e}, extra={:.6e}, "
        "relative residual={:.3e}. The extra pressure must not decrease with "
        "the temperature.",
        worst_i, worst_q, total[index(worst_i, worst_q)],
        derived_h(worst_i, worst_q + 1, idx_pressure), t,
        extra_pressure(worst_i, worst_q, t), worst));
  }
}

template auto try_compute_temperature_with_saha<eos::EOSInversion::Sie>(
    StageData &stage_data, const Mesh &mesh, SahaRefreshOptions) -> SahaResult;
template auto try_compute_temperature_with_saha<eos::EOSInversion::Pressure>(
    StageData &stage_data, const Mesh &mesh, SahaRefreshOptions) -> SahaResult;
template void compute_temperature_with_saha<eos::EOSInversion::Sie>(
    StageData &stage_data, const Mesh &mesh, SahaRefreshOptions);
template void compute_temperature_with_saha<eos::EOSInversion::Pressure>(
    StageData &stage_data, const Mesh &mesh, SahaRefreshOptions);

} // namespace athelas::atom
