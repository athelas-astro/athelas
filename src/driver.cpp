#include "driver.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <iostream>
#include <limits>
#include <print>
#include <string>
#include <vector>

#include "basic_types.hpp"
#include "basis/nodal_basis.hpp"
#include "bc/boundary_conditions.hpp"
#include "engines/thermal.hpp"
#include "eos/eos.hpp"
#include "fluid/hydro_package.hpp"
#include "geometry/geometry_package.hpp"
#include "gravity/discrete_equilibrium.hpp"
#include "gravity/gravity_package.hpp"
#include "heating/nickel_package.hpp"
#include "history/diagnostics.hpp"
#include "history/quantities.hpp"
#include "interface/evolved_layout.hpp"
#include "interface/packages_base.hpp"
#include "interface/state.hpp"
#include "io/io.hpp"
#include "io/restart.hpp"
#include "kokkos_types.hpp"
#include "loop_layout.hpp"
#include "mixing/mix_package.hpp"
#include "pgen/pgen.hpp"
#include "pgen/problem_in.hpp"
#include "radiation/imex_radhydro_package.hpp"
#include "radiation/implicit_moments_package.hpp"
#include "timestepper/timestepper.hpp"
#include "utils/constants.hpp"
#include "utils/error.hpp"

namespace athelas {

using basis::NodalBasis;
using io::write_output, io::print_simulation_parameters;

auto Driver::execute() -> int {
  static const auto nx = pin_->param()->get<int>("mesh.nx");
  static const bool rad_active =
      pin_->param()->get<bool>("physics.radiation.enabled");

  // --- Timer ---
  Kokkos::Timer timer_zone_cycles;
  double zc_ws = 0.0; // zone cycles / wall second

  const double nlim = (pin_->param()->get<double>("time.nlim")) < 0
                          ? std::numeric_limits<double>::infinity()
                          : pin_->param()->get<double>("time.nlim");
  const auto ncycle_out = pin_->param()->get<int>("output.ncycle_out");
  const auto dt_init = pin_->param()->get<double>("output.dt_init");
  const auto dt_growth_frac =
      pin_->param()->get<double>("output.dt_growth_frac");
  const auto dt_hdf5 = pin_->param()->get<double>("output.dt_hdf5");
  const auto fixed_dt = pin_->param()->contains("output.dt_fixed");

  // Step rejection controls. A step that reports a failure is
  // retried at dt * step_retry_factor, up to max_step_retries times.
  const auto max_step_retries =
      pin_->param()->get<int>("time.max_step_retries");
  const auto step_retry_factor =
      pin_->param()->get<double>("time.step_retry_factor");

  // Absolute floor below which retrying is pointless.
  static constexpr double MIN_DT = 100.0 * std::numeric_limits<double>::min();

  // Failure memory. On failure set a timestep cap and restrict growth.
  const auto rejection_cap_factor =
      pin_->param()->get<double>("time.rejection_cap_factor");
  const auto rejection_cap_relax =
      pin_->param()->get<double>("time.rejection_cap_relax");
  // A restart resumes with the cap of the step it was written after.
  double dt_cap =
      restart_ ? restart_info_.dt_cap : std::numeric_limits<double>::infinity();

  if (!restart_) {
    dt_ = dt_init;
  }

  TimeStepInfo dt_info{.t = time_,
                       .dt = dt_,
                       .dt_coef_implicit = dt_,
                       .dt_coef = dt_,
                       .stage = 0,
                       .cycle = 1};

  // Lambda function to update dt_info which happens often.
  auto sync_dt_info = [&]() {
    dt_info.t = time_;
    dt_info.dt = dt_;
    dt_info.dt_coef_implicit = dt_;
    dt_info.dt_coef = dt_;
    dt_info.stage = 0;
  };

  auto sd0 = mesh_state_(0);

  // Apply limiters and fill derived quantities on initial state.
  // Unless it is a restart.
  if (!restart_) {
    // Apply bound enforcing limiter
    limiters_.apply_radiation_bounds(sd0);
    limiters_.apply_fluid_bounds(sd0);
    manager_->fill_derived(sd0, dt_info);
    if (operator_split_physics_) {
      split_manager_->fill_derived(sd0, dt_info);
    }

    // Refill derived after limiters because they mutate evolved variables.
    limiters_.limit_slopes(sd0);
    limiters_.apply_radiation_bounds(sd0);
    limiters_.apply_fluid_bounds(sd0);
    manager_->fill_derived(sd0, dt_info);
    if (operator_split_physics_) {
      split_manager_->fill_derived(sd0, dt_info);
    }
  }

  // some startup io
  print_simulation_parameters(mesh_state_.mesh(), pin_.get(), manager_.get(),
                              split_manager_.get(), restart_);
  // Initial dump has file index 0 and is followed by initial history entry
  // 0 on the next line, so all "last_*" counters land at 0 here — restart
  // from this dump then resumes at cycle/h5/hist = 1, matching a fresh-run
  // loop init. Skipped on restart since the source .ath already covers it.
  io::SimInfo info{.time = time_,
                   .dt = dt_,
                   .last_cycle = 0,
                   .last_out_h5 = 0,
                   .last_out_hist = 0};
  if (!restart_) {
    pre_output_work();
    write_output(mesh_state_, mesh_state_.mesh(), manager_.get(),
                 split_manager_.get(), pin_.get(), info, 0);
    history_->write(mesh_state_, mesh_state_.mesh(), time_);
  }

  // --- Evolution loop ---
  // SimInfo stores "last completed" counters; restart resumes at last + 1.
  int cycle = restart_ ? restart_info_.last_cycle + 1 : 1;
  int i_out_h5 = restart_ ? restart_info_.last_out_h5 + 1 : 1;
  int i_out_hist = restart_ ? restart_info_.last_out_hist + 1 : 1;
  std::println("# Cycle      t       dt       zone_cycles / wall_second");
  while (time_ < t_end_ && cycle <= nlim) {
    sync_dt_info();
    dt_info.cycle = cycle;

    if (!fixed_dt) {
      double physics_dt = manager_->min_timestep(mesh_state_(0), dt_info);
      if (operator_split_physics_) {
        physics_dt = std::min(
            physics_dt, split_manager_->min_timestep(mesh_state_(0), dt_info));
      }
      dt_ = std::min({physics_dt, dt_ * dt_growth_frac, dt_cap});
    } else {
      dt_ = pin_->param()->get<double>("output.dt_fixed");
    }

    if (time_ + dt_ > t_end_) {
      dt_ = t_end_ - time_;
    }
    sync_dt_info();

    // This logic could probably be cleaner..
    if (!rad_active) {
      ssprk_.step(manager_.get(), mesh_state_, dt_info, &limiters_);
    } else {
      // Retry a failed stage at a smaller dt.
      // This while (true) is technically safe but feels bad.
      // TODO(astrobarker): [driver] Replace while(true) with while(bool)
      int retries = 0;
      while (true) {
        auto status = UpdateStatus::Failure;
        bool threw = false;
        try {
          status = ssprk_.step_imex(manager_.get(), mesh_state_, dt_info,
                                    &limiters_);
        } catch (const AthelasError &e) {
          // Timestep error (nonfinite residual, ..)
          // Unclear if this trips anymore.
          std::println(std::cerr, "# Step error at t = {:.6e}: {}", time_,
                       e.what());
          ssprk_.restore_step_entry_state(manager_.get(), mesh_state_);
          threw = true;
        } catch (const std::exception &e) {
          std::println(std::cerr, "# Library error at t = {:.6e}: {}", time_,
                       e.what());
          ssprk_.restore_step_entry_state(manager_.get(), mesh_state_);
          threw = true;
        }

        // Success!
        if (!threw && status == UpdateStatus::Success) {
          break;
        }

        // Retry :(
        ++retries;
        ++n_step_retries_;
        if (rejection_cap_factor < 1.0) {
          dt_cap = rejection_cap_factor * dt_;
        }

        const double dt_retry = std::min(dt_ * step_retry_factor, dt_cap);
        if (retries > max_step_retries || dt_retry < MIN_DT) {
          std::println(
              std::cerr,
              "# Step failed at t = {:.6e} after {} retries (dt = {:.6e}). "
              "Giving up.",
              time_, retries - 1, dt_);
          // The state is the step-entry state, the last accepted one. Write
          // it as a restart file, so the failing step can be reproduced.
          const io::SimInfo failed_info = {.time = time_,
                                           .dt = dt_,
                                           .dt_cap = dt_cap,
                                           .last_cycle = cycle - 1,
                                           .last_out_h5 = i_out_h5 - 1,
                                           .last_out_hist = i_out_hist - 1};
          write_output(mesh_state_, mesh_state_.mesh(), manager_.get(),
                       split_manager_.get(), pin_.get(), failed_info, "failed");
          std::println(std::cerr,
                       "# Wrote the last accepted state as the \"failed\" "
                       "output");
          return AthelasExitCodes::FAILURE;
        }

        std::println("# Step rejected at t = {:.6e}: retry {} of {}, "
                     "dt {:.6e} -> {:.6e}",
                     time_, retries, max_step_retries, dt_, dt_retry);
        dt_ = dt_retry;
        sync_dt_info();
      }
    }

    // Call the operator split time stepper
    // Likely will need work if implicit physics is split.
    if (operator_split_physics_) {
      sync_dt_info();
      split_stepper_->step(split_manager_.get(), mesh_state_, dt_info);
    }

    time_ += dt_;
    if (std::isfinite(dt_cap)) {
      dt_cap *= rejection_cap_relax;
    }
    sync_dt_info();
    post_step_work();

    manager_->fill_derived(sd0, dt_info);
    if (operator_split_physics_) {
      split_manager_->fill_derived(sd0, dt_info);
    }

    // Write state and other IO. Output-only diagnostics only need a refresh
    // when either output is due.
    // TODO(astrobarker): Pull out param.
    const auto hist_dt = pin_->param()->get<double>("output.hist_dt");
    // TODO(astrobarker): i_out_h5 is both the output file index and the
    // cadence counter. A restart that changes output.dt_hdf5 resumes at
    // last_out_h5 + 1 with the new cadence, so i_out_h5 * dt_hdf5 can lie far
    // below time_: the run then writes an output every cycle until the
    // counter catches up (seen: about 255 extra outputs after a change from
    // 2500 s to 500 s). Keep a separate cadence counter, or set it from
    // floor(time_ / dt_hdf5) + 1 on restart. hist_dt has the same issue.
    const bool do_hdf5 = time_ >= i_out_h5 * dt_hdf5;
    const bool do_hist = time_ >= i_out_hist * hist_dt;
    if (do_hdf5 || do_hist) {
      pre_output_work();
    }

    if (do_hdf5) {
      // History is checked after the HDF5 dump, so i_out_hist here is still
      // the pre-history value. Record the index of the most-recently-
      // written history entry so restart's "next = recorded + 1" rule works
      // regardless of whether HDF5 and history cadences align. If history is
      // also due this cycle, the next-written entry counts as the
      // most-recent (= i_out_hist); otherwise the most-recent is one less
      // than the pending value.
      const int last_out_hist = do_hist ? i_out_hist : i_out_hist - 1;
      info = {.time = time_,
              .dt = dt_,
              .dt_cap = dt_cap,
              .last_cycle = cycle,
              .last_out_h5 = i_out_h5,
              .last_out_hist = last_out_hist};
      write_output(mesh_state_, mesh_state_.mesh(), manager_.get(),
                   split_manager_.get(), pin_.get(), info, i_out_h5);
      i_out_h5 += 1;
    }

    if (do_hist) {
      history_->write(mesh_state_, mesh_state_.mesh(), time_);
      i_out_hist += 1;
    }

    // timer
    if (cycle % ncycle_out == 0) {
      zc_ws =
          static_cast<double>(ncycle_out) * nx / timer_zone_cycles.seconds();
      std::println("{} {:.5e} {:.5e} {:.5e}", cycle, time_, dt_, zc_ws);
      timer_zone_cycles.reset();
    }

    ++cycle;
  }

  pre_output_work();
  // Loop variables are post-increment here ("next-pending"). Normalize to the
  // "last completed" SimInfo convention so restart-from-_final (with extended
  // tf or nlim) doesn't skip a cycle / HDF5 / history index.
  info = {.time = time_,
          .dt = dt_,
          .dt_cap = dt_cap,
          .last_cycle = cycle - 1,
          .last_out_h5 = i_out_h5 - 1,
          .last_out_hist = i_out_hist - 1};
  write_output(mesh_state_, mesh_state_.mesh(), manager_.get(),
               split_manager_.get(), pin_.get(), info, "final");

  if (n_step_retries_ > 0) {
    std::println("# {} step(s) were rejected and retried at a smaller dt.",
                 n_step_retries_);
  }

  return AthelasExitCodes::SUCCESS;
}

void Driver::initialize(ProblemIn *pin) { // NOLINT
  using fluid::HydroPackage;
  using geometry::GeometryPackage;
  using gravity::GravityPackage;
  using nickel::NickelHeatingPackage;
  using radiation::ImplicitRadiationMomentsPackage;
  using radiation::RadHydroPackage;
  using thermal_engine::ThermalEnginePackage;

  const auto nx = pin_->param()->get<int>("mesh.nx");
  const int nnodes = pin_->param()->get<int>("basis.nnodes");

  // The deck Courant number. Each package scales it by the stability factor
  // of its own discretization (timestepper/cfl.hpp).
  const auto cfl = pin_->param()->get<double>("problem.cfl");
  const bool rad_active = pin->param()->get<bool>("physics.radiation.enabled");
  const bool rad_implicit =
      rad_active && pin->param()->get<bool>("radiation.implicit");
  const bool comps_active =
      pin->param()->get<bool>("physics.composition.enabled");
  const bool ni_heating_active =
      pin->param()->get<bool>("physics.heating.nickel.enabled");

  // --- Set up mesh state ---
  // Field taxonomy:
  // - evolved: timestep state advanced by physics packages.
  // - derived: recomputed cell/node quantities used by physics and diagnostics.
  // - interface: face-centered state used for fluxes and staged updates.
  // - composition: nodal composition support data derived from evolved mass
  //   fractions.
  // First set up the evolved fields.
  // Composition var names can't be known yet, so they are just set to
  // mass_fraction_0, ... The layout of the field (EvolvedLayout) sets the
  // names and their order.
  const auto &layout = mesh_state_.evolved_layout();
  const std::vector<std::string> varnames_evolved = layout.variable_names();
  const int nvars_evolved = layout.size();
  mesh_state_.register_field("evolved", DataPolicy::TwoCopy,
                             "Evolved variables", varnames_evolved, nx + 2,
                             nnodes, nvars_evolved);

  int nvars_derived = 6;
  mesh_state_.register_field(
      "derived", DataPolicy::OneCopy, "Derived variables",
      {"density", "momentum_density", "specific_internal_energy", "pressure",
       "gas_temperature", "sound_speed"},
      nx + 2, nnodes + 2, nvars_derived);

  if (comps_active) {
    // TODO(astrobarker) [composition] Get rid of nodal mass fractions
    const auto ncomps = pin->param()->get<int>("composition.ncomps");
    mesh_state_.register_field("composition", DataPolicy::OneCopy,
                               "Nodal mass fractions", nx + 2, nnodes + 2,
                               ncomps);

    mesh_state_.register_field("bulk_composition", DataPolicy::OneCopy,
                               "bulk mass fractions", {"X", "Y", "Z"}, nx + 2,
                               nnodes + 2, 3);
  }

  // Mixing diagnostics (mixing/mix_operator.hpp) at the nodes: the
  // diffusivity eta, the instability growth rate, the turbulent kinetic
  // energy per unit mass kappa c_s^2 / 2, and the realizability factor of the
  // stress.
  if (pin->param()->get<bool>("physics.mix.enabled")) {
    mesh_state_.register_field("mix", DataPolicy::OneCopy, "Mixing diagnostics",
                               {"mix.eta", "mix.growth_rate",
                                "mix.specific_turbulent_kinetic_energy",
                                "mix.stress_factor"},
                               nx + 2, nnodes, 4);
  }

  // Cell-average EOS lambda consumed by characteristic slope limiting. Slot 7
  // is always the thermodynamic temperature used to build EOS derivatives;
  // ionization runs also fill the Paczynski composition/ionization slots.
  mesh_state_.register_field("eos_lambda_avg", DataPolicy::OneCopy,
                             "Cell-average EOS lambda", nx + 2,
                             eos::EOS_LAMBDA_SIZE);

  mesh_state_.register_field("interface", DataPolicy::Staged,
                             "Interface variables", {"interface_velocity"},
                             nx + 2 + 1, 1);

  // The final mass-matrix-scaled explicit specific-volume RHS. It is shared
  // across stages because packages publish it immediately before gravity reads
  // it for the same stage.
  mesh_state_.register_field("dtau_dt", DataPolicy::OneCopy,
                             "Specific-volume RHS", nx + 2, nnodes);

  // The hydrostatic face-trace pressure minus the EOS trace, at the left (0)
  // and right (1) face of each cell. Coupled gravity fills it in
  // fill_derived; it stays zero otherwise. The implicit radiation frame
  // velocity adds it to the EOS traces of its iterate.
  mesh_state_.register_field("face_pressure_offset", DataPolicy::OneCopy,
                             "Face-trace pressure offset", nx + 2, 2);

  if (rad_implicit) {
    mesh_state_.register_field(
        "radiation_timestep_history", DataPolicy::OneCopy,
        "Previous accepted radiation state for timestep control",
        {"previous_specific_radiation_energy",
         "previous_specific_radiation_flux"},
        nx + 2, nnodes, 2);
    // Remaining implicit stages of each P0 radiation cell (see
    // ImplicitRadiationMomentsPackage::reduce_cell). OneCopy, so a
    // checkpoint keeps it and a rejected step restores it.
    mesh_state_.register_field("radiation_p0", DataPolicy::OneCopy,
                               "Remaining implicit stages of P0 radiation",
                               {"radiation_p0_stages"}, nx + 2, 1);
  }

  // Optical-depth profile field, filled at output cadence (see
  // pre_output_work). The photosphere tracker reads it, so it is registered
  // whenever optical-depth output is enabled (a prerequisite for photosphere).
  diag_optical_depth_enabled_ =
      pin->param()->get<bool>("diagnostics.optical_depth.enabled");
  if (diag_optical_depth_enabled_) {
    std::vector<std::string> diagnostic_varnames = {"optical_depth"};
    if (ni_heating_active) {
      diagnostic_varnames.emplace_back("specific_nickel_heating_rate");
    }
    mesh_state_.register_field("diagnostics", DataPolicy::OneCopy,
                               "Diagnostic profile variables",
                               diagnostic_varnames, nx + 2, nnodes + 2,
                               static_cast<int>(diagnostic_varnames.size()));
  }

  // auto info = mesh_state_.field_info();

  if (!restart_) {
    initialize_fields(mesh_state_, &mesh_state_.mesh(), pin);

    // The mesh is built before any problem generator runs, so a non-radius
    // variable can only be honored by a generator that rebuilds the mesh
    // with a coordinate provider. If none did, the faces are still in radius
    // and the deck did not get the grid it asked for. Bad!
    athelas_requires(
        !mesh_state_.mesh().grid_is_provisional(),
        "mesh.variable is not 'radius', but this problem generator "
        "supplied no coordinate provider, so the grid was built in radius. "
        "Only generators that know the initial structure (currently "
        "'progenitor' and 'ejecta_csm') can grid in another variable.");
    bc::ghost_fill(mesh_state_, bcs_.get());
    auto evolved = mesh_state_(0).get_field("evolved");
    mesh_state_.mesh().compute_mass_measure(evolved);
  } else {
    // Restart path: rebuild MeshState/mesh from the .ath file rather than the
    // problem generator. Composition / ionization wiring must happen before
    // fields are loaded and before any package queries comps()/ion_state().
    io::RestartReader reader(restart_filename_);
    restart_info_ = io::load_info_from_h5(reader);
    restart_package_state_ = io::load_package_restart_scalars(reader);

    const bool ionization_active =
        pin->param()->get<bool>("physics.ionization.enabled");

    if (comps_active) {
      const auto ncomps = pin->param()->get<int>("composition.ncomps");
      auto comps =
          std::make_shared<atom::CompositionData>(nx + 2, nnodes, ncomps);
      mesh_state_.setup_composition(comps);
      io::load_composition_from_h5(*comps, reader);
    }

    if (ionization_active) {
      const auto saha_charge =
          pin->param()->get<std::vector<int>>("ionization.saha_charge");
      const auto saha_atomic_mass =
          pin->param()->get<std::vector<int>>("ionization.saha_atomic_mass");
      const auto fn_ion =
          pin->param()->get<std::string>("ionization.fn_ionization");
      const auto fn_deg =
          pin->param()->get<std::string>("ionization.fn_degeneracy");
      auto ion = std::make_shared<atom::IonizationState>(
          nx + 2, nnodes, mesh_state_(0).comps()->charge(),
          mesh_state_(0).comps()->neutron_number(), saha_charge,
          saha_atomic_mass, fn_ion, fn_deg);
      mesh_state_.setup_ionization(ion);
      io::load_ionization_from_h5(*ion, reader);
    }

    io::load_fields_from_h5(mesh_state_, reader);
    io::load_grid_from_h5(mesh_state_.mesh(), reader);

    time_ = restart_info_.time;
    dt_ = restart_info_.dt;
    std::println("# Restart resumed at t = {:.5e}, cycle = {}, dt = {:.5e}\n",
                 time_, restart_info_.last_cycle, dt_);
  }

  // Basis construction is identical for both paths once derived is in place
  // (pgen-populated or restart-loaded).
  auto derived = mesh_state_(0).get_field("derived");
  mesh_state_.setup_basis(
      std::make_unique<NodalBasis>(derived, &mesh_state_.mesh(), nnodes, nx));

  // post_init_work recomputes mesh mass / center-of-mass and applies the
  // mass-cut adjustment. For restart those values came from the .ath file
  // and must not be re-derived (mass cut would double-count, and recomputing
  // would slightly perturb a checkpointed state).
  if (!restart_) {
    post_init_work();

    // Correct the initial state to the discrete hydrostatic equilibrium of
    // coupled gravity.
    if (pin->param()->get<bool>("physics.gravity.enabled") &&
        pin->param()->get<bool>("gravity.discrete_equilibrium", false)) {
      gravity::impose_discrete_equilibrium(mesh_state_, pin, bcs_.get());
    }
  }

  const bool gravity_active =
      pin->param()->get<bool>("physics.gravity.enabled");
  const bool geometry =
      pin->param()->get<std::string>("mesh.geometry") == "spherical";
  const bool thermal_engine_active =
      pin->param()->get<bool>("physics.engine.thermal.enabled");

  bool split = false;

  const int n_stages = ssprk_.n_stages();
  auto sd0 = mesh_state_(0);

  // --- Init physics package manager ---
  // NOTE: Hydro/RadHydro should be registered first
  const bool pkg_active = true;
  if (rad_active) {
    if (rad_implicit) {
      manager_->add_package(
          HydroPackage{pin, n_stages, nnodes, bcs_.get(), cfl, nx, pkg_active});
      manager_->add_package(ImplicitRadiationMomentsPackage{
          pin, n_stages, nnodes, bcs_.get(), nx, pkg_active});
    }
    if (!rad_implicit) {
      manager_->add_package(RadHydroPackage{pin, n_stages, nnodes, bcs_.get(),
                                            cfl, nx, pkg_active});
    }
  } else [[unlikely]] {
    // pure Hydro
    manager_->add_package(
        HydroPackage{pin, n_stages, nnodes, bcs_.get(), cfl, nx, pkg_active});
  }

  if (gravity_active) {
    if (!pin->param()->get<bool>("physics.gravity.split")) {
      manager_->add_package(
          GravityPackage{pin, pin->param()->get<std::string>("gravity.model"),
                         pin->param()->get<double>("gravity.gval"), cfl,
                         n_stages, pkg_active});
    } else {
      split = true;
      split_manager_->add_package(
          GravityPackage{pin, pin->param()->get<std::string>("gravity.model"),
                         pin->param()->get<double>("gravity.gval"), cfl,
                         n_stages, pkg_active});
    }
  }

  if (ni_heating_active) {
    if (!pin->param()->get<bool>("physics.heating.nickel.split")) {
      manager_->add_package(NickelHeatingPackage{
          pin, sd0.comps()->species_indexer(), n_stages, nnodes, pkg_active});
    } else {
      split = true;
      split_manager_->add_package(NickelHeatingPackage{
          pin, sd0.comps()->species_indexer(), n_stages, nnodes, pkg_active});
    }
  }

  if (thermal_engine_active) {
    if (!pin->param()->get<bool>("physics.engine.thermal.split")) {
      manager_->add_package(ThermalEnginePackage{pin, sd0, &mesh_state_.mesh(),
                                                 n_stages, pkg_active});
    } else {
      split = true;
      split_manager_->add_package(ThermalEnginePackage{
          pin, sd0, &mesh_state_.mesh(), n_stages, pkg_active});
    }
  }

  if (pin->param()->get<bool>("physics.mix.enabled")) {
    manager_->add_package(mixing::MixPackage{pin, n_stages, pkg_active});
  }

  // TODO(astrobarker): [split, geometry] Could add option to split.. not
  // important..
  if (geometry) {
    manager_->add_package(GeometryPackage{pin, n_stages, pkg_active});
  }

  // set up operator split stepper
  if (split) {
    split_stepper_ = std::make_unique<OperatorSplitStepper>();
    operator_split_physics_ = true;
  }

  if (restart_) {
    manager_->load_restart_scalars(restart_package_state_);
    split_manager_->load_restart_scalars(restart_package_state_);
  }

  // --- Refresh halos and apply limiters to initial condition ---
  // Restart state is already post-step-valid: ghost zones and limited values
  // came from the .ath file, so re-running the limiter would alter the
  // checkpointed state.
  if (!restart_) {
    bc::ghost_fill(mesh_state_, bcs_.get());
  }

  // --- Add history outputs ---
  // Gravity model and constant-model coefficient for the gravitational
  // potential. Read here (safe even when gravity is disabled -- total_energy
  // only consults them when the gravity package is active) so the energy
  // history uses the same potential the package does.
  const GravityModel gravity_model =
      pin_->param()->get<std::string>("gravity.model", "spherical") ==
              "constant"
          ? GravityModel::Constant
          : GravityModel::Spherical;
  const auto gravity_gval = pin_->param()->get<double>("gravity.gval", 1.0);

  history_->add_quantity("Total Mass [g]", analysis::total_mass);

  // Work around the history function API
  history_->add_quantity("Total Energy [erg]",
                         [gravity_model, gravity_gval](
                             const MeshState &mesh_state, const Mesh &mesh) {
                           return analysis::total_energy(
                               mesh_state, mesh, gravity_model, gravity_gval);
                         });
  history_->add_quantity("Total Fluid Energy [erg]",
                         analysis::total_fluid_energy);
  history_->add_quantity("Total Fluid Momentum [g cm / s]",
                         analysis::total_fluid_momentum);
  history_->add_quantity("Total Internal Energy [erg]",
                         analysis::total_internal_energy);
  history_->add_quantity("Total Kinetic Energy [erg]",
                         analysis::total_kinetic_energy);
  history_->add_quantity("Total Momentum [g cm / s]", analysis::total_momentum);
  history_->add_quantity("Fluid Boundary Energy Rate [erg / s]",
                         [this](const MeshState &mesh_state, const Mesh &mesh) {
                           return analysis::fluid_boundary_energy_rate(
                               mesh_state, mesh, bcs_.get());
                         });
  history_->add_quantities(
      {"Inner Boundary Radius [cm]", "Outer Boundary Radius [cm]"},
      [](const MeshState &, const Mesh &mesh) {
        const auto radii = diagnostics::boundary_radii(mesh);
        return std::vector<double>{radii.inner, radii.outer};
      });

  if (gravity_active) {
    // Work around the history function API
    history_->add_quantity("Total Gravitational Energy [erg]",
                           [gravity_model, gravity_gval](
                               const MeshState &mesh_state, const Mesh &mesh) {
                             return analysis::total_gravitational_energy(
                                 mesh_state, mesh, gravity_model, gravity_gval);
                           });
  }

  // The limiter mesh-work diagnostics accompany the (opt-in) coupled limiter
  // energy correction; they are only measured when it is enabled.
  if (gravity_active &&
      pin->param()->get<bool>("gravity.limiter_energy_correction", false)) {
    const auto *const grav = manager_->get_package<GravityPackage>("Gravity");
    history_->add_quantities(
        {"Cumulative Limiter Mesh Work [erg]",
         "Cumulative Limiter Energy Correction [erg]",
         "Cumulative Limiter Energy Clamp Residual [erg]"},
        [grav](const MeshState &, const Mesh &) {
          return std::vector<double>{
              grav->cumulative_limiter_mesh_work(),
              grav->cumulative_limiter_energy_correction(),
              grav->cumulative_limiter_energy_clamp_residual(),
          };
        });
  }

  if (rad_active) {
    history_->add_quantity("Total Radiation Momentum [g cm / s]",
                           analysis::total_rad_momentum);
    history_->add_quantity("Total Radiation Energy [erg]",
                           analysis::total_rad_energy);
    history_->add_quantity(
        "Radiation Boundary Energy Rate [erg / s]",
        [this](const MeshState &mesh_state, const Mesh &mesh) {
          return analysis::radiation_boundary_energy_rate(mesh_state, mesh,
                                                          bcs_.get());
        });
  }

  // total nickel56, cobalt56, iron56
  if (ni_heating_active) {
    history_->add_quantity("Total 56Ni Mass [g]", analysis::total_mass_ni56);
    history_->add_quantity("Total 56Co Mass [g]", analysis::total_mass_co56);
    history_->add_quantity("Total 56Fe Mass [g]", analysis::total_mass_fe56);
  }

  // Tracer masses: constant in time unless a package (mixing) moves tracer
  // mass between cells; the total stays constant.
  for (const auto &name : mesh_state_.evolved_layout().tracer_names()) {
    const int idx = mesh_state_.evolved_layout().tracer_index(name);
    history_->add_quantity(std::format("Total Tracer {} Mass [g]", name),
                           [idx](const MeshState &s, const Mesh &m) {
                             return analysis::total_specific_scalar_mass(s, m,
                                                                         idx);
                           });
  }

  if (pin->param()->get<bool>("physics.mix.enabled")) {
    history_->add_quantity("Max Mixing Growth Rate [1 / s]",
                           analysis::max_mixing_growth_rate);
    history_->add_quantity("Total Turbulent Kinetic Energy [erg]",
                           analysis::total_turbulent_kinetic_energy);
  }

  // diagnostics history trackers
  if (pin->param()->get<bool>("diagnostics.photosphere.enabled")) {
    const auto tau = pin->param()->get<double>("diagnostics.photosphere.tau");
    history_->add_quantities(
        {"Photosphere Radius [cm]", "Photosphere Cell Index",
         "Photosphere Valid", "Photospheric Luminosity (cell avg) [erg / s]",
         "Exterior Radioactive Heating [erg / s]"},
        [tau](const MeshState &s, const Mesh &m) {
          const auto ph = diagnostics::photosphere_diagnostics(s, m, tau);
          return std::vector<double>{
              ph.radius, static_cast<double>(ph.cell), ph.found ? 1.0 : 0.0,
              ph.photospheric_luminosity, ph.exterior_radioactive_luminosity};
        });
  }

  if (pin->param()->get<bool>("diagnostics.outer_luminosity.enabled")) {
    history_->add_quantity("Outer Luminosity (cell avg) [erg / s]",
                           diagnostics::outer_luminosity);
  }

  if (ni_heating_active && diag_optical_depth_enabled_) {
    history_->add_quantity("Total Radioactive Heating [erg / s]",
                           diagnostics::total_radioactive_heating);
  }

  if (pin->param()->get<bool>("diagnostics.shock.enabled")) {
    const auto min_strength =
        pin->param()->get<double>("diagnostics.shock.min_strength", 0.1);
    history_->add_quantities(
        {"Inner Shock Radius [cm]", "Inner Shock Cell Index",
         "Inner Shock Strength", "Outer Shock Radius [cm]",
         "Outer Shock Cell Index", "Outer Shock Strength"},
        [min_strength](const MeshState &s, const Mesh &m) {
          const auto shocks = diagnostics::detect_shocks(s, m, min_strength);
          return std::vector<double>{
              shocks.inner.radius, shocks.inner.cell, shocks.inner.strength,
              shocks.outer.radius, shocks.outer.cell, shocks.outer.strength};
        });
  }
}

/**
 * @brief Perform post initialization checks, calculations
 * Currently:
 * - Call mesh's compute enclosed mass.
 * - If composition is enabled
 *   - Compute inv_atomic_mass
 * - If ionization is enabled
 *   - Require composition
 */
void Driver::post_init_work() {
  auto sd0 = mesh_state_(0);
  auto evolved = sd0.get_field("evolved");
  const bool comps_active = mesh_state_.enabled("composition");
  const bool ionization_active = mesh_state_.enabled("ionization");

  mesh_state_.mesh().compute_mass_measure(evolved);
  mesh_state_.mesh().compute_mass_r(evolved);
  mesh_state_.mesh().compute_center_of_mass(evolved);

  // If we are doing some kind of mass cut, that mass needs to be included
  // in the enclosed mass.
  const bool do_mass_cut = pin_->param()->contains("problem.params.mass_cut");
  if (do_mass_cut) {
    const auto mc =
        pin_->param()->get<double>("problem.params.mass_cut"); // in M_{\odot}
    mesh_state_.mesh().offset_enclosed_mass(mc * constants::M_sun);
  }

  // This is a weird one. When ionization is active and needed to be computed
  // in the pgen, then this _must_ be computed there. That is the case
  // for the progenitor pgen, for example. It is here as a safety and
  // convenience for any composition-enabled problems that don't need
  // Saha solved in the pgen.
  if (comps_active) {
    auto *comps = mesh_state_(0).comps();
    const auto ncomps = pin_->param()->get<int>("composition.ncomps");
    auto inv_atomic_mass = comps->inverse_atomic_mass();
    auto charge = comps->charge();
    auto neutron_number = comps->neutron_number();
    const IndexRange eb(ncomps);
    athelas::par_for(
        DEFAULT_FLAT_LOOP_PATTERN, "post_init_work::inv_atomic_mass",
        DevExecSpace(), eb.s, eb.e, KOKKOS_LAMBDA(const int e) {
          inv_atomic_mass(e) = 1.0 / (charge(e) + neutron_number(e));
        });
  }

  if (ionization_active) {
    // Likely checked elsewhere
    athelas_requires(comps_active,
                     "Ionization cannot be enabled without composition!");
  }
} // post_init_work

/**
 * @brief post timestep work
 * @note Does not include IO work.
 * Contains:
 *  - Checks for package enable/disable
 *  - In debug mode calls check_state
 */
void Driver::post_step_work() {
  // Return the gravitational energy the end-of-step limiter moved: the W_h
  // change bracketed by the timestepper's pre-limiter radius snapshot and the
  // current (post-limiter) mesh. Done here (once per step, after the RK and any
  // operator-split substeps) rather than in the timestepper, which only takes
  // the snapshot. Coupled gravity with the correction enabled; a split package
  // is not in manager_.
  if (auto *const grav =
          manager_->get_package<gravity::GravityPackage>("Gravity");
      grav != nullptr && grav->is_active() && grav->corrects_limiter_energy()) {
    auto sd0 = mesh_state_(0);
    grav->apply_limiter_energy_correction(
        sd0, mesh_state_.mesh(), sd0.get_field("evolved"),
        mesh_state_.var_index("evolved", "velocity"),
        mesh_state_.var_index("evolved", "specific_total_fluid_energy"));
  }

  bool &thermal_engine_active =
      pin_->param()->get_mutable_ref<bool>("physics.engine.thermal.enabled");

  // Check if we need to disable any packages
  // I wonder if this should be internal to packages
  if (thermal_engine_active) {
    using thermal_engine::ThermalEnginePackage;
    static const auto tend_te =
        pin_->param()->get<double>("physics.engine.thermal.tend");
    static const bool split_te =
        pin_->param()->get<bool>("physics.engine.thermal.split");
    if (time_ >= tend_te && !split_te) {
      manager_->get_package<ThermalEnginePackage>("ThermalEngine")
          ->set_active(false);
      thermal_engine_active = false;
    }
    if (time_ >= tend_te && split_te) {
      split_manager_->get_package<ThermalEnginePackage>("ThermalEngine")
          ->set_active(false);
      thermal_engine_active = false;
    }
  }

#ifdef ATHELAS_DEBUG
  auto sd0 = mesh_state_(0);
  const bool rad_active = pin_->param()->get<bool>("physics.radiation.enabled");
  try {
    check_state(sd0, mesh_state_.mesh().get_ihi(), rad_active);
  } catch (const AthelasError &e) {
    std::cerr << e.what() << "\n";
    std::println("!!! Bad State found, writing _final_ output file ...");
    const io::SimInfo info{.time = time_,
                           .dt = dt_,
                           .last_cycle = -1,
                           .last_out_h5 = -1,
                           .last_out_hist = -1};
    write_output(mesh_state_, mesh_state_.mesh(), manager_.get(),
                 split_manager_.get(), pin_.get(), info, "final");
  }
#endif
} // post_step_work

/**
 * @brief Refresh output-only diagnostics just before HDF5 / history IO.
 * @details Kept off the per-substep path: the optical-depth field is a
 * host-side sequential integral consumed only at output cadence (the
 * photosphere tracker reads the field this fills).
 */
void Driver::pre_output_work() {
  if (diag_optical_depth_enabled_) {
    diagnostics::compute_optical_depth(mesh_state_, mesh_state_.mesh());
  }
} // pre_output_work

} // namespace athelas
