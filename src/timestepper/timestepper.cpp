#include "timestepper/timestepper.hpp"

#include <algorithm>
#include <type_traits>

#include "geometry/mesh.hpp"
#include "gravity/gravity_package.hpp"
#include "interface/packages_base.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"
#include "limiters/limiter_suite.hpp"
#include "loop_layout.hpp"
#include "problem_in.hpp"
#include "timestepper/tableau.hpp"

namespace athelas {


/**
 * The constructor creates the necessary data structures for time evolution.
 * Lots of structures used in discretizations live here.
 **/
TimeStepper::TimeStepper(const ProblemIn *pin)
    : nvars_evolved_(nvars_evolved(pin)),
      mSize_(pin->param()->get<int>("mesh.nx") + 2),
      nNodes_(pin->param()->get<int>("basis.nnodes")),
      integrator_(
          create_tableau(pin->param()->get<MethodID>("time.integrator"))),
      nStages_(integrator_.num_stages), tOrder_(integrator_.explicit_order),
      SumVar_U_("SumVar_U", mSize_, nNodes_, nvars_evolved_),
      u0_entry_("u0_entry", mSize_, nNodes_, nvars_evolved_),
      u0_buffer_("u0_buffer", mSize_, nNodes_, nvars_evolved_),
      stage_guess_("stage_guess", mSize_, nNodes_, nvars_evolved_),
      interface_entry_("interface_entry", nStages_, mSize_ + 1, 1),
      mesh_entry_(pin), x_inner_sumvar_("x_inner_sumvar_", nStages_) {}

void TimeStepper::enforce_bounds_and_rebuild_mesh(
    LimiterSuite *limiters, MeshState &mesh_state, StageData &stage_data,
    const int stage, AthelasArray3D<double> evolved) {
  limiters->apply_radiation_bounds(stage_data);
  limiters->apply_fluid_bounds(stage_data);
  update_stage_mesh(mesh_state, stage, evolved);
}


void TimeStepper::step(PackageManager *pkgs, MeshState &mesh_state,
                       TimeStepInfo &dt_info, LimiterSuite *limiters) {
  // hydro explicit update
  update_fluid_explicit(pkgs, mesh_state, dt_info, limiters);
}

void TimeStepper::update_fluid_explicit(PackageManager *pkgs,
                                        MeshState &mesh_state,
                                        TimeStepInfo &dt_info,
                                        LimiterSuite *limiters) {
  auto &mesh = mesh_state.mesh();
  const int nvars = mesh_state.nvars("evolved");
  const IndexRange ib(mesh.domain<Domain::Entire>());
  const IndexRange qb(mesh.n_nodes());
  const IndexRange vb(nvars);

  const double t = dt_info.t;
  const double dt = dt_info.dt;

  // Snapshot the pre-limiter mesh so the driver's post_step_work can settle the
  // gravitational energy the end-of-step limiter moves. Only when the coupled
  // gravity package has the correction enabled; a split package lives in the
  // operator-split manager and is not visible here.
  const auto *const gravity_package =
      pkgs->get_package<gravity::GravityPackage>("Gravity");
  const bool snapshot_limiter = gravity_package != nullptr &&
                                gravity_package->is_active() &&
                                gravity_package->corrects_limiter_energy();

  auto u0 = mesh_state(0).get_field("evolved");
  for (int iS = 0; iS < nStages_; ++iS) {
    dt_info.stage = iS;

    // re-set the summation variables `SumVar`
    auto stage_data = mesh_state.stage(iS);
    auto u = stage_data.get_field("evolved");
    reset_stage_sumvar(u0, ib, qb, vb, "Timestepper :: EX :: Reset sumvar");
    reset_x_inner_buffer(mesh, iS);

    // --- Inner update loop ---

    for (int j = 0; j < iS; ++j) {
      dt_info.stage = j;
      dt_info.t = t + integrator_.explicit_tableau.c_i(j) * dt;
      const double dt_a_ex = dt * integrator_.explicit_tableau.a_ij(iS, j);
      dt_info.dt_coef = dt_a_ex;

      pkgs->apply_delta(SumVar_U_, dt_info);
      accumulate_x_inner_buffer(mesh_state, iS, j, dt_a_ex);
    } // End inner loop

    // set U_s
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Timestepper :: EX :: Set Us", DevExecSpace(),
        ib.s, ib.e, qb.s, qb.e, KOKKOS_CLASS_LAMBDA(const int i, const int q) {
          for (int v = vb.s; v <= vb.e; ++v) {
            u(i, q, v) = SumVar_U_(i, q, v);
          }
        });

    update_stage_mesh(mesh_state, iS, u);

    limiters->apply_fluid_bounds(stage_data);
    update_stage_mesh(mesh_state, iS, u);
    limiters->limit_slopes(stage_data);
    limiters->apply_fluid_bounds(stage_data);
    update_stage_mesh(mesh_state, iS, u);

    dt_info.stage = iS;
    dt_info.t = t + integrator_.explicit_tableau.c_i(iS) * dt;
    pkgs->fill_derived(stage_data, dt_info);
    pkgs->update_explicit(stage_data, dt_info);
  } // end outer loop

  // --- Final U^n update ---

  for (int iS = 0; iS < nStages_; ++iS) {
    dt_info.stage = iS;
    dt_info.t = t + integrator_.explicit_tableau.c_i(iS) * dt;
    const double dt_b_ex = dt * integrator_.explicit_tableau.b_i(iS);
    dt_info.dt_coef = dt_b_ex;

    pkgs->apply_delta(u0, dt_info);
    accumulate_x_inner_buffer(mesh_state, 0, iS, dt_b_ex);
  }
  const double x_inner = x_inner_buffer(0);
  mesh.reconstruct_mesh(u0, x_inner);

  auto sd0 = mesh_state(0);
  if (snapshot_limiter) {
    gravity_package->snapshot_limiter_radii(mesh);
  }
  limiters->apply_fluid_bounds(sd0);
  mesh.reconstruct_mesh(u0, x_inner);
  limiters->limit_slopes(sd0);
  limiters->apply_fluid_bounds(sd0);
  mesh.reconstruct_mesh(u0, x_inner);

  pkgs->zero_delta();
}

auto TimeStepper::step_imex(PackageManager *pkgs, MeshState &mesh_state,
                            TimeStepInfo &dt_info, LimiterSuite *limiters)
    -> UpdateStatus {

  return update_rad_hydro_imex(pkgs, mesh_state, dt_info, limiters);
}

void TimeStepper::restore_step_entry_state(PackageManager *pkgs,
                                           MeshState &mesh_state) {
  auto u0 = mesh_state(0).get_field("evolved");
  Kokkos::deep_copy(u0, u0_entry_);
  restore_onecopy_fields(mesh_state);
  restore_microphysics(mesh_state);
  Kokkos::deep_copy(mesh_state.get_field<AthelasArray3D<double>>("interface"),
                    interface_entry_);
  mesh_state.mesh().copy_from(mesh_entry_);

  pkgs->zero_delta();
}

auto TimeStepper::update_rad_hydro_imex(PackageManager *pkgs,
                                        MeshState &mesh_state,
                                        TimeStepInfo &dt_info,
                                        LimiterSuite *limiters)
    -> UpdateStatus {
  auto &mesh = mesh_state.mesh();
  const int nnodes = mesh.n_nodes();

  const int nvars = mesh_state.nvars("evolved");
  const IndexRange ib(mesh.domain<Domain::Entire>());
  const IndexRange qb(nnodes);
  const IndexRange vb(nvars);

  const double t = dt_info.t;
  const double dt = dt_info.dt;

  // Snapshot the pre-limiter mesh for the driver's post_step_work
  // limiter-energy correction.
  const auto *const gravity_package =
      pkgs->get_package<gravity::GravityPackage>("Gravity");
  const bool snapshot_limiter = gravity_package != nullptr &&
                                gravity_package->is_active() &&
                                gravity_package->corrects_limiter_energy();

  auto u0 = mesh_state(0).get_field("evolved");
  auto initial_state = mesh_state(0);

  dt_info.stage = 0;
  dt_info.t = t;

  Kokkos::deep_copy(u0_entry_, u0);

  snapshot_onecopy_fields(mesh_state);
  snapshot_microphysics(mesh_state);

  Kokkos::deep_copy(interface_entry_,
                    mesh_state.get_field<AthelasArray3D<double>>("interface"));

  mesh_entry_.copy_from(mesh);
  limiters->apply_radiation_bounds(initial_state);
  limiters->apply_fluid_bounds(initial_state);

  Kokkos::deep_copy(u0_buffer_, u0);
  // TODO(astrobarker): this depends only on the tableau. Compute it once in
  // the constructor.
  bool implicit_stage_zero_rhs_needed =
      integrator_.implicit_tableau.b_i(0) != 0.0;
  for (int iS = 1; iS < nStages_; ++iS) {
    implicit_stage_zero_rhs_needed =
        implicit_stage_zero_rhs_needed ||
        integrator_.implicit_tableau.a_ij(iS, 0) != 0.0;
  }

  for (int iS = 0; iS < nStages_; ++iS) {
    dt_info.stage = iS;
    dt_info.t = t + integrator_.explicit_tableau.c_i(iS) * dt;
    auto stage_data = mesh_state.stage(iS);
    auto u = stage_data.get_field("evolved");
    reset_stage_sumvar(u0_buffer_, ib, qb, vb,
                       "Timestepper :: IMEX :: Reset sumvar");
    reset_x_inner_buffer(mesh, iS);

    // --- Inner update loop ---

    for (int j = 0; j < iS; ++j) {
      dt_info.stage = j;
      dt_info.t = t + integrator_.explicit_tableau.c_i(j) * dt;
      const double dt_a = dt * integrator_.explicit_tableau.a_ij(iS, j);
      const double dt_a_im = dt * integrator_.implicit_tableau.a_ij(iS, j);
      dt_info.dt_coef = dt_a;
      dt_info.dt_coef_implicit = dt_a_im;

      pkgs->apply_delta(SumVar_U_, dt_info);
      accumulate_x_inner_buffer(mesh_state, iS, j, dt_a);
    } // End inner loop

    dt_info.stage = iS;
    dt_info.t = t + integrator_.explicit_tableau.c_i(iS) * dt;

    // Start the implicit variables from the previous stage value (U^n at
    // stage 0).
    Kokkos::deep_copy(
        stage_guess_,
        mesh_state.stage(std::max(iS - 1, 0)).get_field("evolved"));

    // set U_s (stage data)
    Kokkos::deep_copy(u, SumVar_U_);
    update_stage_mesh(mesh_state, iS, u);

    const Kokkos::Array<const int, 4> implicit_vars{
        stage_data.var_index("evolved", "velocity"),
        stage_data.var_index("evolved", "specific_total_fluid_energy"),
        stage_data.var_index("evolved", "specific_radiation_energy"),
        stage_data.var_index("evolved", "specific_radiation_flux")};
    auto guess = stage_guess_;
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Timestepper :: IMEX :: Implicit stage guess",
        DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
        KOKKOS_LAMBDA(const int i, const int q) {
          for (int k = 0; k < 4; ++k) {
            u(i, q, implicit_vars[k]) = guess(i, q, implicit_vars[k]);
          }
        });

    // Bounding the specific volume of U* alone may be more correct: the
    // fluid bounds scale it with the gas energy of the guess.
    limiters->apply_fluid_bounds(stage_data);
    update_stage_mesh(mesh_state, iS, u);
    auto sumvar = SumVar_U_;
    athelas::par_for(
        DEFAULT_LOOP_PATTERN,
        "Timestepper :: IMEX :: Explicit fields of the predictor",
        DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
        KOKKOS_LAMBDA(const int i, const int q) {
          for (int v = vb.s; v <= vb.e; ++v) {
            bool implicit = false;
            for (int k = 0; k < 4; ++k) {
              implicit = implicit || v == implicit_vars[k];
            }
            if (!implicit) {
              sumvar(i, q, v) = u(i, q, v);
            }
          }
        });

    // implicit update
    dt_info.dt_coef = dt * integrator_.implicit_tableau.a_ij(iS, iS);

    pkgs->fill_derived(stage_data, dt_info);
    if (iS == 0 && dt_info.dt_coef == 0.0 && implicit_stage_zero_rhs_needed) {
      pkgs->initialize_stage_zero_rhs(stage_data, SumVar_U_);
    }

    if (dt_info.dt_coef != 0.0) {
      // Packages with a local implicit solve (update_implicit) update the
      // stage first. The stage solver then solves the packages' implicit
      // systems, coupled across cells, from that state.
      auto status = pkgs->update_implicit(stage_data, SumVar_U_, dt_info);
      if (status == UpdateStatus::Success) {
        status = stage_solver_.solve(pkgs->implicit_systems(), stage_data,
                                     SumVar_U_, dt_info);
      }
      if (status == UpdateStatus::Failure) {
        // Failure :( Reset our state and drop out to set up a retry.
        restore_step_entry_state(pkgs, mesh_state);
        return UpdateStatus::Failure;
      }
    }

    Kokkos::deep_copy(u, SumVar_U_);

    // Rebuild the mesh after each bound enforcing limiter, 
    // so the slope limiter sees the mesh of the state it limits.
    enforce_bounds_and_rebuild_mesh(limiters, mesh_state, stage_data, iS, u);
    limiters->limit_slopes(stage_data);
    enforce_bounds_and_rebuild_mesh(limiters, mesh_state, stage_data, iS, u);

    pkgs->fill_derived(stage_data, dt_info);
    pkgs->update_explicit(stage_data, dt_info);
  } // end outer loop

  // Stage 0 shares storage with the canonical state. Restore U^n before
  // accumulating the explicit and implicit RK weights from every stage.
  Kokkos::deep_copy(u0, u0_buffer_);
  for (int iS = 0; iS < nStages_; ++iS) {
    dt_info.stage = iS;
    dt_info.t = t + integrator_.explicit_tableau.c_i(iS) * dt;
    const double dt_b = dt * integrator_.explicit_tableau.b_i(iS);
    const double dt_b_im = dt * integrator_.implicit_tableau.b_i(iS);
    dt_info.dt_coef = dt_b;
    dt_info.dt_coef_implicit = dt_b_im;

    pkgs->apply_delta(u0, dt_info);
    accumulate_x_inner_buffer(mesh_state, 0, iS, dt_b);
  }
  const double x_inner = x_inner_buffer(0);
  mesh.reconstruct_mesh(u0, x_inner);

  auto sd0 = mesh_state(0);
  dt_info.stage = nStages_ - 1;
  dt_info.t = t + dt;
  if (snapshot_limiter) {
    gravity_package->snapshot_limiter_radii(mesh);
  }

  limiters->apply_radiation_bounds(sd0);
  limiters->apply_fluid_bounds(sd0);
  mesh.reconstruct_mesh(u0, x_inner);
  limiters->limit_slopes(sd0);
  limiters->apply_radiation_bounds(sd0);
  limiters->apply_fluid_bounds(sd0);
  mesh.reconstruct_mesh(u0, x_inner);

  pkgs->zero_delta();
  return UpdateStatus::Success;
}

[[nodiscard]] auto TimeStepper::n_stages() const noexcept -> int {
  return integrator_.num_stages;
}

// Computes number of evolved vars.
// Can't be used for mass fractions when mixing is considered
// Will have to remove / change at that point.
[[nodiscard]] auto TimeStepper::nvars_evolved(const ProblemIn *pin) noexcept
    -> int {
  static const int base = 3;
  static const bool rad_enabled =
      pin->param()->get<bool>("physics.radiation.enabled");
  static const bool composition_enabled =
      pin->param()->get<bool>("physics.composition.enabled");

  int additional_vars = 0;
  if (rad_enabled) {
    additional_vars += 2;
  }

  if (composition_enabled) {
    const int ncomps = pin->param()->get<int>("composition.ncomps");
    additional_vars += ncomps;
  }

  return base + additional_vars;
}

namespace {

template <typename View>
auto allocate_snapshot(const std::string &label, const View &source) -> View {
  return View(Kokkos::view_alloc(label, Kokkos::WithoutInitializing),
              source.layout());
}

template <typename View>
void snapshot_view(View &snapshot, const View &source,
                   const std::string &label) {
  // extent(0) is zero only before the first snapshot.
  if (snapshot.extent(0) != source.extent(0)) {
    snapshot = allocate_snapshot(label, source);
  }
  Kokkos::deep_copy(snapshot, source);
}

} // namespace

void TimeStepper::snapshot_onecopy_fields(const MeshState &mesh_state) {
  for (const auto &name : mesh_state.list_fields()) {
    if (!mesh_state.is_onecopy(name)) {
      continue;
    }
    mesh_state.visit_field(name, [&](const auto &source) {
      using View = std::decay_t<decltype(source)>;
      auto &snapshot = onecopy_entry_.try_emplace(name, View{}).first->second;
      snapshot_view(std::get<View>(snapshot), source, "step_entry_" + name);
    });
  }
}

void TimeStepper::restore_onecopy_fields(const MeshState &mesh_state) {
  for (const auto &[name, snapshot] : onecopy_entry_) {
    std::visit(
        [&](const auto &source) {
          using View = std::decay_t<decltype(source)>;
          Kokkos::deep_copy(mesh_state.get_field<View>(name), source);
        },
        snapshot);
  }
}

void TimeStepper::snapshot_microphysics(const MeshState &mesh_state) {
  composition_enabled_ = mesh_state.enabled("composition");
  if (composition_enabled_) {
    const auto *const comps = mesh_state.comps();
    snapshot_view(composition_ye_entry_, comps->ye(), "step_entry_ye");
    snapshot_view(composition_abar_entry_, comps->abar(), "step_entry_abar");
    snapshot_view(composition_number_density_entry_, comps->number_density(),
                  "step_entry_number_density");
    snapshot_view(composition_ne_entry_, comps->electron_number_density(),
                  "step_entry_ne");
  }

  ionization_enabled_ = mesh_state.enabled("ionization");
  if (ionization_enabled_) {
    const auto *const ionization = mesh_state.ionization_state();
    snapshot_view(ionization_zbar_entry_, ionization->zbar(),
                  "step_entry_zbar");
    snapshot_view(ionization_free_ye_entry_, ionization->free_ye(),
                  "step_entry_free_ye");
    snapshot_view(ionization_ybar_entry_, ionization->ybar(),
                  "step_entry_ybar");
    snapshot_view(ionization_e_ion_corr_entry_, ionization->e_ion_corr(),
                  "step_entry_e_ion_corr");
    snapshot_view(ionization_sigma1_entry_, ionization->sigma1(),
                  "step_entry_sigma1");
    snapshot_view(ionization_sigma2_entry_, ionization->sigma2(),
                  "step_entry_sigma2");
    snapshot_view(ionization_sigma3_entry_, ionization->sigma3(),
                  "step_entry_sigma3");
  }
}

void TimeStepper::restore_microphysics(const MeshState &mesh_state) {
  if (composition_enabled_) {
    auto *const comps = mesh_state.comps();
    Kokkos::deep_copy(comps->ye(), composition_ye_entry_);
    Kokkos::deep_copy(comps->abar(), composition_abar_entry_);
    Kokkos::deep_copy(comps->number_density(),
                      composition_number_density_entry_);
    Kokkos::deep_copy(comps->electron_number_density(), composition_ne_entry_);
  }
  if (ionization_enabled_) {
    auto *const ionization = mesh_state.ionization_state();
    Kokkos::deep_copy(ionization->zbar(), ionization_zbar_entry_);
    Kokkos::deep_copy(ionization->free_ye(), ionization_free_ye_entry_);
    Kokkos::deep_copy(ionization->ybar(), ionization_ybar_entry_);
    Kokkos::deep_copy(ionization->e_ion_corr(), ionization_e_ion_corr_entry_);
    Kokkos::deep_copy(ionization->sigma1(), ionization_sigma1_entry_);
    Kokkos::deep_copy(ionization->sigma2(), ionization_sigma2_entry_);
    Kokkos::deep_copy(ionization->sigma3(), ionization_sigma3_entry_);
  }
}

void TimeStepper::reset_stage_sumvar(AthelasArray3D<double> u0,
                                     const IndexRange &ib, const IndexRange &qb,
                                     const IndexRange &vb, const char *label) {
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, label, DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
      KOKKOS_CLASS_LAMBDA(const int i, const int q) {
        for (int v = vb.s; v <= vb.e; ++v) {
          SumVar_U_(i, q, v) = u0(i, q, v);
        }
      });
}

// Set this stage's buffer to the canonical inner-face radius x_l^n(ilo). The
// inner loop then advances it by v*(ilo) for the stages that contribute.
void TimeStepper::reset_x_inner_buffer(const Mesh &mesh, const int stage) {
  auto x_l = mesh.x_l();
  const int ilo = Mesh::get_ilo();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Timestepper :: Reset x_inner buffer",
      DevExecSpace(), 0, 0,
      KOKKOS_CLASS_LAMBDA(const int) { x_inner_sumvar_(stage) = x_l(ilo); });
}

// Advance the `sum_stage` buffer by dt_coef * v*(ilo) taken from `data_stage`,
// mirroring the RK accumulation applied to the evolved state.
void TimeStepper::accumulate_x_inner_buffer(MeshState &mesh_state,
                                            const int sum_stage,
                                            const int data_stage,
                                            const double dt_coef) {
  auto interface =
      mesh_state(data_stage).get_field<AthelasArray2D<double>>("interface");
  const int idx_vstar =
      mesh_state(data_stage).var_index("interface", "interface_velocity");
  const int ilo = Mesh::get_ilo();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Timestepper :: Accumulate x_inner buffer",
      DevExecSpace(), 0, 0, KOKKOS_CLASS_LAMBDA(const int) {
        x_inner_sumvar_(sum_stage) += dt_coef * interface(ilo, idx_vstar);
      });
}

auto TimeStepper::x_inner_buffer(const int stage) -> double {
  double x_inner = 0.0;
  Kokkos::deep_copy(x_inner, Kokkos::subview(x_inner_sumvar_, stage));
  return x_inner;
}

void TimeStepper::update_stage_mesh(MeshState &mesh_state, int stage,
                                    AthelasArray3D<double> evolved) {
  // Stage 0 is the canonical mesh. Later stages are rebuilt into the single
  // work buffer from the canonical mesh and this stage's tau field. The inner
  // face is positioned by this stage's accumulated x_inner buffer.
  if (stage == 0) {
    mesh_state.mesh().reconstruct_mesh(evolved, x_inner_buffer(0));
    return;
  }
  auto &mesh_stage = mesh_state.mesh_stage();
  mesh_stage.copy_from(mesh_state.mesh());
  mesh_stage.reconstruct_mesh(evolved, x_inner_buffer(stage));
}

} // namespace athelas
