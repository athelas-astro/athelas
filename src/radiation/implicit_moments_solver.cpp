#include "radiation/implicit_moments_package.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

#include "basis/bernstein.hpp"
#include "fluid/thermodynamic_reconstruction.hpp"
#include "limiters/bound_enforcing_limiter.hpp"
#include "radiation/implicit_moments_solver.hpp"
#include "radiation/newton_coordinates.hpp"
#include "utils/error.hpp"

namespace athelas::radiation {
namespace {
namespace newton_var = detail::newton_var;
namespace state_var = detail::state_var;
using detail::max_nodes;
} // namespace

namespace detail {
auto state_indices(const StageData &stage)
    -> Kokkos::Array<int, state_var::nvars> {
  // In state_var order.
  return {stage.var_index("evolved", "specific_volume"),
          stage.var_index("evolved", "velocity"),
          stage.var_index("evolved", "specific_total_fluid_energy"),
          stage.var_index("evolved", "specific_radiation_energy"),
          stage.var_index("evolved", "specific_radiation_flux")};
}

void temperature_from_lambda(AthelasArray3D<double> eos_lambda,
                             AthelasArray2D<double> temperature,
                             const IndexRange ib, const int nq) {
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: lambda temperature",
      DevExecSpace(), ib.s, ib.e, 0, nq - 1, KOKKOS_LAMBDA(int i, int q) {
        temperature(i, q) = eos_lambda(i, q + 1, eos::EOS_LAMBDA_TEMPERATURE);
      });
}

template <>
auto SahaLambdaViews::from(const StageData &stage) -> SahaLambdaViews {
  const auto *ion = stage.ionization_state();
  return {
      .number_density = stage.comps()->number_density(),
      .free_ye = ion->free_ye(),
      .ybar = ion->ybar(),
      .sigma1 = ion->sigma1(),
      .sigma2 = ion->sigma2(),
      .sigma3 = ion->sigma3(),
      .e_ion_corr = ion->e_ion_corr(),
  };
}
} // namespace detail

// Project the nodal specific volume onto a mass weigted cell average.
void ImplicitRadiationMomentsPackage::project_p0_volume(StageData &stage) {
  const auto &mesh = stage.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  auto evolved = stage.get_field("evolved");
  const int itau = stage.var_index("evolved", "specific_volume");
  auto mass = stage.basis().mass_matrix();
  auto saved = scratch_.p0_volume;
  auto p0 = scratch_.p0_radiation;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: P0 volume", DevExecSpace(),
      ib.s, ib.e, KOKKOS_LAMBDA(int i) {
        if (!detail::is_p0(p0(i, 0))) {
          return;
        }
        const int blk = i - ib.s;
        double m = 0.0;
        double volume = 0.0;
        for (int q = 0; q < nq; ++q) {
          saved(blk, q) = evolved(i, q, itau);
          m += mass(i, q);
          volume += mass(i, q) * evolved(i, q, itau);
        }
        for (int q = 0; q < nq; ++q) {
          evolved(i, q, itau) = volume / m;
        }
      });
}

// Restore an averaged specific volume.
void ImplicitRadiationMomentsPackage::restore_p0_volume(StageData &stage) {
  const auto &mesh = stage.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  auto evolved = stage.get_field("evolved");
  const int itau = stage.var_index("evolved", "specific_volume");
  auto saved = scratch_.p0_volume;
  auto p0 = scratch_.p0_radiation;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: P0 volume restore",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(int i) {
        if (!detail::is_p0(p0(i, 0))) {
          return;
        }
        const int blk = i - ib.s;
        for (int q = 0; q < nq; ++q) {
          evolved(i, q, itau) = saved(blk, q);
        }
      });
}

auto ImplicitRadiationMomentsPackage::newton_controls() const
    -> const implicit::NewtonControls & {
  return controls_.newton;
}

auto ImplicitRadiationMomentsPackage::vars_per_node() const -> int {
  return newton_var::nvars;
}

void ImplicitRadiationMomentsPackage::begin_stage(
    StageData &stage, AthelasArray3D<double> predictor,
    const TimeStepInfo &info, const implicit::NewtonViews &views) {
  views_ = views;
  stage_ctx_ = StageContext::from(stage, predictor, info);
  if (stage_ctx_->nq > max_nodes) {
    throw_athelas_error(std::format(
        "The implicit radiation solver supports at most {} nodes", max_nodes));
  }
  scratch_.p0_radiation =
      stage.get_field<AthelasArray2D<double>>("radiation_p0");
}

// A posteriori order reduction. At an unresolved front (for example a
// recombination front whose absorption length is far below the cell) the P1
// implicit system can have no admissible root: the radiation flux polynomial
// oscillates and Newton jams on the cone, or the energy polynomial ahead of a
// steep front must undershoot and Newton jams at the floor. The stage solver
// solves the implicit system again with the jammed cell as a finite-volume
// cell (see project_p0_volume): the implicit variables (Er, Fr, v, E) are P0
// there. The re-solve keeps the dt and the other cells. A flag lives for
// p0_lifetime implicit stages, so a moving front does not pay a failed solve
// in every stage. A cell whose flag has expired is flagged again if it jams
// again. If the jam cell is already P0, the implicit solve fails without a
// re-solve. The flags are the OneCopy field "radiation_p0": the timestepper
// restores them when it rejects a step, so the retry starts from the flags
// at step entry. radiation.newton.p0_max_resolves and p0_lifetime set the
// limits.
auto ImplicitRadiationMomentsPackage::reduction_name() const
    -> std::string_view {
  return "p0";
}

void ImplicitRadiationMomentsPackage::age_reductions() {
  auto flags = scratch_.p0_radiation;
  const IndexRange ib = stage_ctx_->ib;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: P0 age", DevExecSpace(),
      ib.s, ib.e,
      KOKKOS_LAMBDA(int i) { flags(i, 0) = std::max(flags(i, 0) - 1.0, 0.0); });
}

void ImplicitRadiationMomentsPackage::apply_reductions() {
  project_p0_volume(stage_ctx_->stage);
}

void ImplicitRadiationMomentsPackage::undo_reductions() {
  restore_p0_volume(stage_ctx_->stage);
}

auto ImplicitRadiationMomentsPackage::reduce_cell(const int cell) -> bool {
  auto flag = Kokkos::subview(scratch_.p0_radiation, cell, 0);
  double remaining = 0.0;
  Kokkos::deep_copy(remaining, flag);

  // Flags change only in the stage solver's re-solve loop, so a positive flag
  // means the cell was P0 in the solve that failed. Order reduction did not
  // help, and a re-solve with the same P0 cells would repeat the same
  // failure.
  if (detail::is_p0(remaining)) {
    return false;
  }
  Kokkos::deep_copy(flag, static_cast<double>(controls_.p0_lifetime));
  return true;
}

// Save the shared arrays that a solve writes. The Saha candidate and coupled
// cv caches hold data of this solve only.
void ImplicitRadiationMomentsPackage::begin_solve(
    implicit::FieldRollback &rollback) {
  auto &s = scratch_;
  s.saha_cache_active = true;
  s.saha_candidate_valid = false;
  if (s.coupled_cv_temperature.extent(0) != 0) {
    Kokkos::deep_copy(s.coupled_cv_temperature, 0.0);
  }

  auto &stage = stage_ctx_->stage;
  rollback.save(stage.get_field("derived"));
  rollback.save(stage.get_field<AthelasArray2D<double>>("interface"));
  for (auto v : {
           sipg_.tau_cell,
           sipg_.theta_cell,
           sipg_.theta_blend,
           sipg_.jump,
           sipg_.avg,
           sipg_.wk_l,
           sipg_.wk_r,
           sipg_.eta,
       }) {
    rollback.save(v);
  }

  for (auto v : {sipg_.k_node, sipg_.d_face, sipg_.inv_jacobian}) {
    rollback.save(v);
  }

  if (stage.enabled("ionization")) {
    const auto *ion = stage.ionization_state();
    rollback.save(ion->zbar());
    for (auto v : {
             ion->free_ye(),
             ion->ybar(),
             ion->e_ion_corr(),
             ion->sigma1(),
             ion->sigma2(),
             ion->sigma3(),
             stage.comps()->electron_number_density(),
         }) {
      rollback.save(v);
    }
  }
}

void ImplicitRadiationMomentsPackage::end_solve() {
  scratch_.saha_cache_active = false;
  scratch_.saha_candidate_valid = false;
}

// The SIPG coefficients follow the frozen Rosseland opacity.
void ImplicitRadiationMomentsPackage::prepare_sweep(const bool data_current) {
  if (hybrid_ && !data_current) {
    compute_sipg_coefficients(stage_ctx_->stage, scratch_.frozen.rosseland);
  }
}

auto StageContext::from(StageData &stage, AthelasArray3D<double> predictor,
                        const TimeStepInfo &info) -> StageContext {
  const auto &mesh = stage.mesh();
  const int nq = mesh.n_nodes();
  return {
      .stage = stage,
      .predictor = predictor,
      .info = info,
      .ib = IndexRange(mesh.domain<Domain::Interior>()),
      .nq = nq,
      .blocks = mesh.n_elements(),
      .size = detail::newton_var::nvars * nq,
      .bern = stage.basis().bernstein_to_nodal(),
      .inverse = stage.basis().nodal_to_bernstein(),
      .phi = stage.basis().phi(),
      .mass = stage.basis().mass_matrix(),
      .indices = detail::state_indices(stage),
      .dt_aii = info.dt_coef,
  };
}

SolveScratch::SolveScratch(const int nx, const int nq, const bool flux_limiter,
                           const bool ionization) {
  const int cells = nx + 2;
  const int points = nq + 2; // The nodes and both face traces.

  for (auto *v : {&state, &trial}) {
    *v = AthelasArray3D<double>("solver state", cells, nq, state_var::nvars);
  }
  for (auto *v : {&coordinates, &trial_coordinates}) {
    *v = AthelasArray3D<double>("solver coordinates", cells, nq,
                                newton_var::nvars);
  }
  for (auto *v : {&temperature, &trial_temperature}) {
    *v = AthelasArray2D<double>("solver temperature", cells, nq);
  }
  energy_scale = AthelasArray1D<double>("solver radiation scale", cells);
  cell_energy = AthelasArray1D<double>("solver cell energy", cells);
  p0_volume = AthelasArray2D<double>("P0 specific volume", nx, nq);

  for (auto *physics : {&frozen, &raw}) {
    physics->planck = AthelasArray2D<double>("solver Planck", cells, points);
    physics->rosseland =
        AthelasArray2D<double>("solver Rosseland", cells, points);
    if (flux_limiter) {
      physics->limiter_opacity =
          AthelasArray2D<double>("thick flux limiter", cells, points);
    }
  }
  eos_lambda = AthelasArray3D<double>("solver EOS data", cells, points,
                                      eos::EOS_LAMBDA_SIZE);
  if (ionization) {
    for (auto *v : {&coupled_cv, &coupled_cv_temperature}) {
      *v = AthelasArray2D<double>("solver coupled cv", cells, points);
    }
    saha_candidate =
        AthelasArray3D<double>("solver Saha candidate", cells, nq, 3);
  }
}

// Build the starting state and the coordinates and freeze the constitutive
// data at the guess.
auto ImplicitRadiationMomentsPackage::initial_guess() -> bool {
  auto &ctx = *stage_ctx_;
  auto &stage = ctx.stage;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const auto indices = ctx.indices;
  auto u = scratch_.state;

  auto guess = stage.get_field("evolved");
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: initial state", DevExecSpace(),
      ib.s, ib.e, 0, nq - 1, KOKKOS_LAMBDA(int i, int q) {
        for (int k = 0; k < state_var::nvars; ++k) {
          u(i, q, k) = guess(i, q, indices[k]);
        }
      });

  // The coordinate map needs b >= floor and a start inside the flux cone.
  bel::apply_bound_enforcing_limiter_rad(u, bel::LimiterContext::from(stage));

  set_initial_coordinates(ctx);
  set_variable_scales(ctx);
  set_p0_guess(ctx);
  if (!refresh_raw_constitutive(stage, true)) {
    return false;
  }
  // The frame impedances at the guess.
  refresh_frame_velocity(stage);
  freeze_raw_constitutive();
  return true;
}

// Set the energy scale S and the coordinates of each cell from the limited
// guess. Raise the internal energy to a small margin above the EOS minimum,
// and replace (Er, Fr) by the decoded coordinates. Store the energy
// reference of each cell for set_variable_scales.
void ImplicitRadiationMomentsPackage::set_initial_coordinates(
    const StageContext &ctx) {
  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  constexpr double inv_c2 = 1.0 / c2;

  auto &stage = ctx.stage;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const auto &eos = stage.eos();
  const auto bern = ctx.bern;
  const auto inverse = ctx.inverse;
  const double floor = controls_.floor;
  const double fmax = controls_.fmax;
  auto u = scratch_.state;
  auto z = scratch_.coordinates;
  auto scale = scratch_.energy_scale;
  auto cell_energy = scratch_.cell_energy;
  const bool ionized = stage.enabled("ionization");
  const auto saha = ionized ? detail::SahaLambdaViews::from(stage)
                            : detail::SahaLambdaViews{};

  // The repaired internal energy lies above the EOS minimum by this fraction
  // of the larger of the cell energy and |emin|.
  constexpr double sie_margin = 128.0 * std::numeric_limits<double>::epsilon();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: initial coordinates",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(int i) {
        // The energy reference of the cell.
        double energy = floor;
        for (int q = 0; q < nq; ++q) {
          energy =
              std::max(energy, std::abs(u(i, q, state_var::total_energy)) +
                                   std::abs(u(i, q, state_var::rad_energy)));
        }
        cell_energy(i) = energy;

        // The EOS minimum at each node, and the internal energy above it that
        // the cell can give to the radiation. min_sie reads only the Saha
        // slots of the lambda.
        Kokkos::Array<double, max_nodes> emin;
        double reserve = std::numeric_limits<double>::infinity();
        for (int q = 0; q < nq; ++q) {
          eos::EOSLambda lambda;
          if (ionized) {
            saha.fill(lambda.ptr(), i, q + 1);
          }
          emin[q] = eos::min_sie(eos, 1.0 / u(i, q, state_var::specific_volume),
                                 lambda.ptr());
          const double v = u(i, q, state_var::velocity);
          reserve = std::min(reserve, u(i, q, state_var::total_energy) -
                                          0.5 * v * v - emin[q]);
        }

        // The energy scale S.
        Kokkos::Array<double, max_nodes> er;
        double max_er = floor;
        for (int j = 0; j < nq; ++j) {
          er[j] = basis::bernstein_coefficient(inverse, u, i,
                                               state_var::rad_energy, j);
          max_er = std::max(max_er, std::abs(er[j]));
        }
        scale(i) = detail::energy_scale(max_er, reserve, floor);

        // The coordinates of each coefficient pair.
        for (int j = 0; j < nq; ++j) {
          const double fr = basis::bernstein_coefficient(
              inverse, u, i, state_var::rad_flux, j);

          // Start strictly inside the cone, at reduced flux 2 fmax - 1 at
          // most. The solve does not impose the cone. Inside it the closure
          // is the Levermore closure, not its continuation (eddington_factor).
          const double b = std::max(floor, er[j]);
          // flux_factor_max may be below 1/2; keep the bounds ordered.
          const double interior = std::max((2.0 * fmax) - 1.0, 0.0);
          const double f = std::clamp(fr / (c * b), -interior, interior);
          const auto zj = detail::encode_radiation(scale(i), b, c * b * f);
          z(i, j, newton_var::rad_energy) = zj.q;
          z(i, j, newton_var::rad_flux) = zj.h;
        }

        // Raise the internal energy to the margin above the EOS minimum, and
        // rebuild the nodal state from the coordinates.
        for (int q = 0; q < nq; ++q) {
          const double kinetic =
              0.5 * u(i, q, state_var::velocity) * u(i, q, state_var::velocity);
          const double margin =
              sie_margin * std::max(energy, std::abs(emin[q]));
          // This is, in practice, not triggered.
          if (u(i, q, state_var::total_energy) - kinetic < emin[q] + margin) {
            u(i, q, state_var::total_energy) = emin[q] + margin + kinetic;
          }
          double er_node = 0.0;
          double fr_node = 0.0;
          for (int j = 0; j < nq; ++j) {
            const auto [b, g] = detail::decode_radiation(
                scale(i), z(i, j, newton_var::rad_energy),
                z(i, j, newton_var::rad_flux));
            er_node += bern(q, j) * b;
            fr_node += bern(q, j) * g;
          }
          u(i, q, state_var::rad_energy) = er_node;
          u(i, q, state_var::rad_flux) = fr_node;
          z(i, q, newton_var::momentum) =
              u(i, q, state_var::velocity) + fr_node * inv_c2;
          z(i, q, newton_var::energy) =
              u(i, q, state_var::total_energy) + er_node;
        }
      });
}

// The scale s_j of each Newton variable, which the step test and the residual
// scales use. Call after set_initial_coordinates.
void ImplicitRadiationMomentsPackage::set_variable_scales(
    const StageContext &ctx) {
  constexpr double c = constants::c_cgs;

  auto &stage = ctx.stage;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const auto indices = ctx.indices;
  const auto predictor = ctx.predictor;
  const double floor = controls_.floor;
  auto u = scratch_.state;
  auto cell_energy = scratch_.cell_energy;
  auto variable_scale = views_.variable_scale;
  auto guess = stage.get_field("evolved");
  auto derived = stage.get_field("derived");
  const int ics = stage.var_index("derived", "sound_speed");

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: variable scales",
      DevExecSpace(), ib.s, ib.e, 0, nq - 1, KOKKOS_LAMBDA(int i, int q) {
        const int blk = i - ib.s;
        const int row = detail::newton_index(q, 0);
        const double energy_ref = std::max(floor, 1.0e-12 * cell_energy(i));
        const double cs = std::abs(derived(i, q + 1, ics));
        // The residual M (U - U*) is accurate only to ~ eps |U*|, scale by the
        // larger of the guess and the predictor, so that the step test asks
        // for no more than the residual can give.
        const auto magnitude = [&](const int var) -> double {
          return std::max(std::abs(guess(i, q, indices[var])),
                          std::abs(predictor(i, q, indices[var])));
        };

        const double er_scale =
            std::max(magnitude(state_var::rad_energy), energy_ref);
        variable_scale(blk, row + newton_var::rad_energy) = er_scale;
        variable_scale(blk, row + newton_var::rad_flux) =
            std::max(magnitude(state_var::rad_flux), c * er_scale);
        variable_scale(blk, row + newton_var::momentum) = std::max(
            {magnitude(state_var::velocity), cs, std::sqrt(energy_ref)});
        // The gas row scale is the specific internal energy.
        const double v = u(i, q, state_var::velocity);
        variable_scale(blk, row + newton_var::energy) =
            std::max(std::abs(u(i, q, state_var::total_energy) - 0.5 * v * v),
                     1.0e-10 * cell_energy(i));
      });
}

// P0 radiation cells start from the cell mean, which is realizable.
void ImplicitRadiationMomentsPackage::set_p0_guess(const StageContext &ctx) {
  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  constexpr double inv_c2 = 1.0 / c2;

  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const auto mass = ctx.mass;
  auto u = scratch_.state;
  auto z = scratch_.coordinates;
  auto scale = scratch_.energy_scale;
  auto p0 = scratch_.p0_radiation;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: P0 guess", DevExecSpace(),
      ib.s, ib.e, KOKKOS_LAMBDA(int i) {
        if (!detail::is_p0(p0(i, 0))) {
          return;
        }

        double cell_mass = 0.0;
        double er = 0.0;
        double fr = 0.0;
        double v = 0.0;
        double energy = 0.0;
        for (int q = 0; q < nq; ++q) {
          cell_mass += mass(i, q);
          er += mass(i, q) * u(i, q, state_var::rad_energy);
          fr += mass(i, q) * u(i, q, state_var::rad_flux);
          v += mass(i, q) * u(i, q, state_var::velocity);
          energy += mass(i, q) * u(i, q, state_var::total_energy);
        }

        const double inv_cell_mass = 1.0 / cell_mass;
        er *= inv_cell_mass;
        fr *= inv_cell_mass;
        v *= inv_cell_mass;
        energy *= inv_cell_mass;
        for (int q = 0; q < nq; ++q) {
          const auto zq = detail::encode_radiation(scale(i), er, fr);
          z(i, q, newton_var::rad_energy) = zq.q;
          z(i, q, newton_var::rad_flux) = zq.h;
          z(i, q, newton_var::momentum) = v + fr * inv_c2;
          z(i, q, newton_var::energy) = energy + er;
          u(i, q, state_var::velocity) = v;
          u(i, q, state_var::total_energy) = energy;
          u(i, q, state_var::rad_energy) = er;
          u(i, q, state_var::rad_flux) = fr;
        }
      });
}

// Assemble dR/dU of the solver rows at scratch_.state with the given
// constitutive data, in physical columns: the operator Jacobian, then the P0
// row operations. The stage solver zeroes the blocks.
void ImplicitRadiationMomentsPackage::assemble_jacobian(
    const implicit::LaggedData data) {
  const auto &ctx = *stage_ctx_;
  FrozenRadiationPhysics physics =
      data == implicit::LaggedData::Frozen ? scratch_.frozen : scratch_.raw;
  physics.state = scratch_.state;
  physics.temperature = scratch_.temperature;
  assemble_operator_jacobian(ctx.stage, ctx.dt_aii, physics);
  p0_jacobian_rows(ctx);
}

// dU/dz of each block at the current coordinates.
void ImplicitRadiationMomentsPackage::fill_coordinate_jacobian() {
  const auto &stage = stage_ctx_->stage;
  const int nq = stage.mesh().n_nodes();
  const int blocks = stage.mesh().n_elements();
  const int first = stage.mesh().domain<Domain::Interior>().first;
  auto jac = views_.coordinate_jacobian;
  auto z = scratch_.coordinates;
  auto scale = scratch_.energy_scale;
  auto bern = stage.basis().bernstein_to_nodal();

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: coordinate map",
      DevExecSpace(), 0, blocks - 1, KOKKOS_LAMBDA(int blk) {
        detail::fill_coordinate_jacobian(jac, z, bern, scale, first, blk, nq);
      });
}

// Residual scales d_r = sum_j |J_rj| s_j at the first Newton iterate of the
// implicit solve, bounded below by the mass-matrix term of the row.
void ImplicitRadiationMomentsPackage::set_residual_scales() {
  const auto &ctx = *stage_ctx_;
  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  constexpr double inv_c2 = 1.0 / c2;

  const IndexRange ib = ctx.ib;
  const int blocks = ctx.blocks;
  const int size = ctx.size;
  const auto mass = ctx.mass;
  auto variable_scale = views_.variable_scale;
  auto residual_scale = views_.residual_scale;
  auto u = scratch_.state;
  auto diag = views_.diag;
  auto upper = views_.upper;
  auto lower = views_.lower;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: residual scales",
      DevExecSpace(), 0, blocks - 1, 0, size - 1,
      KOKKOS_LAMBDA(int blk, int r) {
        // Measure the gas columns in (v, sie), sie = E - v^2 / 2: the
        // velocity column at fixed sie is dR/dv + v dR/dE, and the energy
        // column is dR/dE. At fixed E a velocity change moves the internal
        // energy by -v dv, can exceed the internal energy.
        const auto column = [&](auto matrix, const int stored,
                                const int col_blk, const int j) -> double {
          double entry = matrix(stored, r, j);
          if (j % newton_var::nvars == newton_var::momentum) {
            const int node = j / newton_var::nvars;
            const int energy = detail::newton_index(node, newton_var::energy);
            entry += u(ib.s + col_blk, node, state_var::velocity) *
                     matrix(stored, r, energy);
          }
          return std::abs(entry) * variable_scale(col_blk, j);
        };

        double action = 0.0;
        for (int j = 0; j < size; ++j) {
          action += column(diag, blk, blk, j);
          if (blk > 0) {
            action += column(lower, blk - 1, blk - 1, j);
          }
          if (blk + 1 < blocks) {
            action += column(upper, blk, blk + 1, j);
          }
        }

        // The total momentum and energy rows also hold M Fr / c^2 and M Er.
        const int node = r / newton_var::nvars;
        const int var = r % newton_var::nvars;
        const int row = detail::newton_index(node, 0);
        double lower_bound = variable_scale(blk, r);
        if (var == newton_var::momentum) {
          lower_bound +=
              variable_scale(blk, row + newton_var::rad_flux) * inv_c2;
        }
        if (var == newton_var::energy) {
          lower_bound += variable_scale(blk, row + newton_var::rad_energy);
        }
        residual_scale(blk, r) =
            std::max(action, mass(ib.s + blk, node) * lower_bound);
      });
}

// Hold the gas row of the correction as the internal energy change,
// d(sie) = d(E) - v d(v), the measure of variable_scale.
void ImplicitRadiationMomentsPackage::measure_correction() {
  const auto &ctx = *stage_ctx_;
  const int blocks = ctx.blocks;
  auto correction = views_.correction;
  auto u = scratch_.state;
  const int first = ctx.ib.s;
  const int nq = ctx.nq;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Internal energy correction", DevExecSpace(), 0,
      blocks - 1, 0, nq - 1, KOKKOS_LAMBDA(int blk, int q) {
        const int row = detail::newton_index(q, 0);
        correction(blk, row + newton_var::energy) -=
            u(first + blk, q, state_var::velocity) *
            correction(blk, row + newton_var::momentum);
      });
}

// The Newton line leaves the realizable set (the energy floor) at a step
// every Bernstein coefficient can compute exactly.
auto ImplicitRadiationMomentsPackage::feasible_step(
    AthelasArray2D<double> direction, const double fraction) const
    -> implicit::FeasibleStep {
  const auto &ctx = *stage_ctx_;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const double floor = controls_.floor;
  auto scale = scratch_.energy_scale;
  auto z = scratch_.coordinates;

  Kokkos::MinLoc<double, int>::value_type clip;
  Kokkos::parallel_reduce(
      "ImplicitMoments :: feasible step",
      Kokkos::RangePolicy<DevExecSpace>(ib.s, ib.e + 1),
      KOKKOS_LAMBDA(int i, Kokkos::MinLoc<double, int>::value_type &v) {
        const int blk = i - ib.s;
        for (int j = 0; j < nq; ++j) {
          const double a = detail::feasible_step(
              scale(i), z(i, j, newton_var::rad_energy),
              direction(blk, detail::newton_index(j, newton_var::rad_energy)),
              floor, fraction, 1.0);
          if (a < v.val) {
            v.val = a;
            v.loc = i;
          }
        }
      },
      Kokkos::MinLoc<double, int>(clip));
  return {.alpha = clip.val, .cell = clip.val < 1.0 ? clip.loc : -1};
}

void ImplicitRadiationMomentsPackage::set_trial(
    AthelasArray2D<double> direction, const double alpha) {
  const auto &ctx = *stage_ctx_;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  auto scale = scratch_.energy_scale;
  auto z = scratch_.coordinates;
  auto trial_z = scratch_.trial_coordinates;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Newton trial", DevExecSpace(),
      ib.s, ib.e, 0, nq - 1, KOKKOS_LAMBDA(int i, int q) {
        const int blk = i - ib.s;
        const int row = detail::newton_index(q, 0);
        // The radiation coefficients move linearly in (b, g), with the
        // same Newton direction as the coordinate line. Pi and H are
        // linear in both.
        const auto [q_trial, h_trial] = detail::physical_line_trial(
            scale(i), z(i, q, newton_var::rad_energy),
            z(i, q, newton_var::rad_flux),
            direction(blk, row + newton_var::rad_energy),
            direction(blk, row + newton_var::rad_flux), alpha);
        trial_z(i, q, newton_var::rad_energy) = q_trial;
        trial_z(i, q, newton_var::rad_flux) = h_trial;
        trial_z(i, q, newton_var::momentum) =
            z(i, q, newton_var::momentum) +
            alpha * direction(blk, row + newton_var::momentum);
        trial_z(i, q, newton_var::energy) =
            z(i, q, newton_var::energy) +
            alpha * direction(blk, row + newton_var::energy);
      });
}

void ImplicitRadiationMomentsPackage::perturb_trial(
    AthelasArray2D<double> direction, const double eps) {
  const auto &ctx = *stage_ctx_;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  auto z = scratch_.coordinates;
  auto trial_z = scratch_.trial_coordinates;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Jacobian probe", DevExecSpace(),
      ib.s, ib.e, 0, nq - 1, KOKKOS_LAMBDA(int i, int q) {
        for (int var = 0; var < newton_var::nvars; ++var) {
          trial_z(i, q, var) =
              z(i, q, var) +
              eps * direction(i - ib.s, detail::newton_index(q, var));
        }
      });
}

void ImplicitRadiationMomentsPackage::accept_trial() {
  auto &s = scratch_;
  Kokkos::deep_copy(s.coordinates, s.trial_coordinates);
  Kokkos::deep_copy(s.state, s.trial);
  Kokkos::deep_copy(s.temperature, s.trial_temperature);
}

auto ImplicitRadiationMomentsPackage::decode(const implicit::Iterate iterate)
    -> bool {
  auto &s = scratch_;
  if (iterate == implicit::Iterate::Current) {
    return decode_state(*stage_ctx_, s.coordinates, s.state, s.temperature);
  }
  return decode_state(*stage_ctx_, s.trial_coordinates, s.trial,
                      s.trial_temperature);
}

// Residual -R of the implicit system in the solver rows at the decoded
// iterate. P0 cells use the P0 rows.
void ImplicitRadiationMomentsPackage::residual(const implicit::Iterate iterate,
                                               const implicit::LaggedData data,
                                               AthelasArray2D<double> out) {
  const auto &ctx = *stage_ctx_;
  const auto &s = scratch_;
  const bool current = iterate == implicit::Iterate::Current;
  const auto state = current ? s.state : s.trial;
  const auto temperature = current ? s.temperature : s.trial_temperature;
  const auto physics = data == implicit::LaggedData::Frozen ? s.frozen : s.raw;
  evaluate_residual(out, state, ctx.predictor, ctx.stage, ctx.dt_aii,
                    temperature, physics);
  p0_residual_rows(ctx, out, state);
}

// Decode coordinates to the physical state and its node temperatures. Return
// false when a node is not admissible. With ionization, the coupled
// temperature/Saha solve gives the temperature and rejects nodes outside its
// domain. Without it, invert the EOS at the frozen lambda and check each
// node. Faces are not checked: the inner residual reads node temperatures
// only, and the constitutive refresh sets the face states from the nodes.
auto ImplicitRadiationMomentsPackage::decode_state(
    StageContext &ctx, AthelasArray3D<double> coordinates,
    AthelasArray3D<double> state, AthelasArray2D<double> temperature) -> bool {
  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  constexpr double inv_c2 = 1.0 / c2;

  const auto &eos = ctx.stage.eos();
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const double floor = controls_.floor;
  const auto bern = ctx.bern;
  const auto phi = ctx.phi;
  auto scale = scratch_.energy_scale;
  auto u = scratch_.state;
  auto lambda_view = scratch_.eos_lambda;

  int invalid = 0;
  athelas::par_reduce(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: decode", DevExecSpace(),
      ib.s, ib.e,
      KOKKOS_LAMBDA(int i, int &bad) {
        Kokkos::Array<detail::RadiationCoefficients, max_nodes> coefficients;
        for (int j = 0; j < nq; ++j) {
          coefficients[j] = detail::decode_radiation(
              scale(i), coordinates(i, j, newton_var::rad_energy),
              coordinates(i, j, newton_var::rad_flux));
          // Only the energy floor is imposed; the flux cone is restored by
          // the bound limiter after the implicit solve.
          if (!detail::admissible(coefficients[j], floor)) {
            ++bad;
            return;
          }
        }

        for (int p = 0; p < nq; ++p) {
          double er = 0.0;
          double fr = 0.0;
          for (int j = 0; j < nq; ++j) {
            er += bern(p, j) * coefficients[j].b;
            fr += bern(p, j) * coefficients[j].g;
          }
          state(i, p, state_var::specific_volume) =
              u(i, p, state_var::specific_volume);
          state(i, p, state_var::velocity) =
              coordinates(i, p, newton_var::momentum) - fr * inv_c2;
          state(i, p, state_var::total_energy) =
              coordinates(i, p, newton_var::energy) - er;
          state(i, p, state_var::rad_energy) = er;
          state(i, p, state_var::rad_flux) = fr;
        }
      },
      Kokkos::Sum<int>(invalid));

  if (invalid != 0) {
    return false;
  }

  if (ctx.stage.enabled("ionization")) {
    if (!solve_trial_ionization(ctx, state)) {
      return false;
    }

    // The Saha solve clamps a node below the temperature floor to the floor
    // and reports success. Reject a node whose energy is below the minimum
    // energy at its Saha state, as the fixed EOS check below does.
    int fails = 0;
    athelas::par_reduce(
        DEFAULT_LOOP_PATTERN, "ImplicitMoments :: trial minimum energy",
        DevExecSpace(), ib.s, ib.e, 1, nq,
        KOKKOS_LAMBDA(int i, int q, int &bad) {
          eos::EOSLambda lambda;
          for (int k = 0; k < eos::EOS_LAMBDA_SIZE; ++k) {
            lambda.data[k] = lambda_view(i, q, k);
          }
          const double rho =
              1.0 /
              basis::basis_eval(phi, state, i, state_var::specific_volume, q);
          const double sie = fluid::specific_internal_energy_at_point(
              phi, state, i, q, nq, state_var::velocity,
              state_var::total_energy);
          if (!(sie >= eos::min_sie(eos, rho, lambda.ptr()))) {
            ++bad;
          }
        },
        Kokkos::Sum<int>(fails));

    if (fails != 0) {
      return false;
    }

    detail::temperature_from_lambda(lambda_view, temperature, ib, nq);
    return true;
  }

  // The EOS root finder does not report a failure: it returns a bracket end
  // or its last iterate. The round trip sie -> T -> sie detects that.
  // TODO(astrobarker): This can be removed by having the EOS root finder
  // report a failure.

  athelas::par_reduce(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: fixed EOS", DevExecSpace(),
      ib.s, ib.e, 1, nq,
      KOKKOS_LAMBDA(int i, int q, int &bad) {
        eos::EOSLambda lambda;
        for (int k = 0; k < eos::EOS_LAMBDA_SIZE; ++k) {
          lambda.data[k] = lambda_view(i, q, k);
        }

        const double rho =
            1.0 /
            basis::basis_eval(phi, state, i, state_var::specific_volume, q);
        const double sie = fluid::specific_internal_energy_at_point(
            phi, state, i, q, nq, state_var::velocity, state_var::total_energy);
        const double emin = eos::min_sie(eos, rho, lambda.ptr());

        if (sie < emin) {
          ++bad;
          return;
        }

        const double t =
            eos::temperature_from_density_sie(eos, rho, sie, lambda.ptr());
        const double recovered =
            eos::sie_from_density_temperature(eos, rho, t, lambda.ptr());

        if (!std::isfinite(t) || !std::isfinite(recovered) ||
            t < eos::temperature_floor(eos) ||
            std::abs(recovered - sie) >
                detail::eos_inversion_tol *
                    std::max(std::abs(sie), std::abs(emin))) {
          ++bad;
          return;
        }

        temperature(i, q - 1) = t;
      },
      Kokkos::Sum<int>(invalid));
  return invalid == 0;
}

// The inner residual needs only the EOS lambda. The opacities stay frozen,
// and the outer residual check refreshes them.
auto ImplicitRadiationMomentsPackage::solve_trial_ionization(
    StageContext &ctx, AthelasArray3D<double> state) -> bool {
  auto &stage = ctx.stage;
  if (!compute_candidate_saha_state(state, stage)) {
    return false;
  }

  const auto saha = detail::SahaLambdaViews::from(stage);
  auto derived = stage.get_field("derived");
  const int itgas = stage.var_index("derived", "gas_temperature");
  auto lambda = scratch_.eos_lambda;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: trial ionization",
      DevExecSpace(), ctx.ib.s, ctx.ib.e, 0, ctx.nq + 1,
      KOKKOS_LAMBDA(int i, int q) {
        eos::EOSLambda point;
        saha.fill(point.ptr(), i, q);
        point.data[eos::EOS_LAMBDA_TEMPERATURE] = derived(i, q, itgas);
        for (int k = 0; k < eos::EOS_LAMBDA_SIZE; ++k) {
          lambda(i, q, k) = point.data[k];
        }
      });
  return true;
}

// The P0 row operations. In a P0 cell, row k of node 0 carries the cell sum
// of equation k (Er, Fr, total momentum, total energy), and row k of node
// q > 0 requires U_q = U_0: R = m_q (U_q - U_0). The
// residual and the Jacobian (physical columns) apply the same operation.
// Row block b of the Jacobian uses lower(b - 1), diag(b) and upper(b).
void ImplicitRadiationMomentsPackage::p0_residual_rows(
    const StageContext &ctx, AthelasArray2D<double> out,
    AthelasArray3D<double> state) const {
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const auto mass = ctx.mass;
  auto p0 = scratch_.p0_radiation;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: P0 rows", DevExecSpace(),
      ib.s, ib.e, KOKKOS_LAMBDA(int i) {
        if (!detail::is_p0(p0(i, 0))) {
          return;
        }
        const int blk = i - ib.s;
        // The state column of the physical variable in each Newton row.
        constexpr Kokkos::Array<int, newton_var::nvars> column = {
            state_var::rad_energy, state_var::rad_flux, state_var::velocity,
            state_var::total_energy};
        for (int k = 0; k < newton_var::nvars; ++k) {
          const int v = column[k];
          for (int q = 1; q < nq; ++q) {
            const int row = detail::newton_index(q, k);
            out(blk, k) += out(blk, row);
            out(blk, row) = -mass(i, q) * (state(i, q, v) - state(i, 0, v));
          }
        }
      });
}

void ImplicitRadiationMomentsPackage::p0_jacobian_rows(
    const StageContext &ctx) const {
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const int blocks = ctx.blocks;
  const int size = ctx.size;
  const auto mass = ctx.mass;
  auto p0 = scratch_.p0_radiation;

  auto diag = views_.diag;
  auto lower = views_.lower;
  auto upper = views_.upper;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: P0 Jacobian",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(int i) {
        if (!detail::is_p0(p0(i, 0))) {
          return;
        }
        const int blk = i - ib.s;
        for (int k = 0; k < newton_var::nvars; ++k) {
          for (int q = 1; q < nq; ++q) {
            const int row = detail::newton_index(q, k);
            for (int col = 0; col < size; ++col) {
              diag(blk, k, col) += diag(blk, row, col);
              diag(blk, row, col) = 0.0;
              if (blk > 0) {
                lower(blk - 1, k, col) += lower(blk - 1, row, col);
                lower(blk - 1, row, col) = 0.0;
              }
              if (blk + 1 < blocks) {
                upper(blk, k, col) += upper(blk, row, col);
                upper(blk, row, col) = 0.0;
              }
            }
            diag(blk, row, row) = mass(i, q);
            diag(blk, row, k) = -mass(i, q);
          }
        }
      });
}

// The cell with a radiation point nearest the flux cone |Fr| = c Er, if one is
// within cone_jam_tol of it, otherwise -1.
// The closure is C1 across the cone (eddington_factor), but its second
// derivative and the wave speed of the face dissipation have a kink there, so
// a Newton line that crosses the cone can stall.
auto ImplicitRadiationMomentsPackage::stall_cell() const -> int {
  const auto &ctx = *stage_ctx_;
  constexpr double cone_jam_tol = 1.0e-3;
  constexpr double inv_c = 1.0 / constants::c_cgs;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  auto u = scratch_.state;
  auto z = scratch_.coordinates;
  auto scale = scratch_.energy_scale;
  Kokkos::MinLoc<double, int>::value_type nearest;
  Kokkos::parallel_reduce(
      "ImplicitMoments :: cone jam cell",
      Kokkos::RangePolicy<DevExecSpace>(ib.s, ib.e + 1),
      KOKKOS_LAMBDA(int i, Kokkos::MinLoc<double, int>::value_type &v) {
        for (int q = 0; q < nq; ++q) {
          const double node =
              std::abs(std::abs(inv_c * u(i, q, state_var::rad_flux)) /
                           u(i, q, state_var::rad_energy) -
                       1.0);
          const auto [b, g] = detail::decode_radiation(
              scale(i), z(i, q, newton_var::rad_energy),
              z(i, q, newton_var::rad_flux));
          const double control = std::abs(inv_c * std::abs(g) / b - 1.0);
          const double distance = std::min(node, control);
          if (distance < v.val) {
            v.val = distance;
            v.loc = i;
          }
        }
      },
      Kokkos::MinLoc<double, int>(nearest));
  return nearest.val < cone_jam_tol ? nearest.loc : -1;
}

auto ImplicitRadiationMomentsPackage::feasible_constraint_name() const
    -> std::string_view {
  return "energy";
}

auto ImplicitRadiationMomentsPackage::stall_constraint_name() const
    -> std::string_view {
  return "cone";
}

// Commit the accepted solution as the stage value and its implicit rate.
void ImplicitRadiationMomentsPackage::commit() {
  const auto &ctx = *stage_ctx_;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const double dt_aii = ctx.dt_aii;
  const int stage_index = ctx.info.stage;
  const auto indices = ctx.indices;
  auto predictor = ctx.predictor;
  auto u = scratch_.state;
  auto delta = delta_;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Commit stage", DevExecSpace(), ib.s, ib.e, 0,
      nq - 1, KOKKOS_LAMBDA(int i, int q) {
        for (int k = state_var::velocity; k < state_var::nvars; ++k) {
          delta(stage_index, i, q, k - state_var::velocity) =
              (u(i, q, k) - predictor(i, q, indices[k])) / dt_aii;
          predictor(i, q, indices[k]) = u(i, q, k);
        }
      });
}
} // namespace athelas::radiation
