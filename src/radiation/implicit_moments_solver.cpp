#include "radiation/implicit_moments_package.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <expected>
#include <print>
#include <tuple>
#include <utility>
#include <vector>

#include "basis/bernstein.hpp"
#include "composition/saha.hpp"
#include "fluid/thermodynamic_reconstruction.hpp"
#include "limiters/bound_enforcing_limiter.hpp"
#include "radiation/implicit_moments_solver.hpp"
#include "radiation/newton_coordinates.hpp"
#include "radiation/rad_utilities.hpp"
#include "utils/error.hpp"

namespace athelas::radiation {
namespace {
namespace newton_var = detail::newton_var;
namespace state_var = detail::state_var;
using detail::max_nodes;
constexpr int max_block = newton_var::nvars * max_nodes;

// Copy the shared arrays that an implicit solve writes, and copy them back
// when the solve does not call keep() (a failure return or an exception).
// Then a failed solve leaves the stage data as it was at entry, and a P0
// re-solve or a step retry starts from the same data.
class SharedFieldRollback {
 public:
  SharedFieldRollback(StageData &stage, const SipgScratch &sipg,
                      RollbackBuffers &buffers)
      : buffers_(buffers) {
    save(stage.get_field("derived"));
    // The outer check writes the face velocity (refresh_frame_velocity).
    save(stage.get_field<AthelasArray2D<double>>("interface"));
    for (auto v : {
             sipg.tau_cell,
             sipg.theta_cell,
             sipg.theta_blend,
             sipg.jump,
             sipg.avg,
             sipg.wk_l,
             sipg.wk_r,
             sipg.eta,
         }) {
      save(v);
    }
    for (auto v : {sipg.k_node, sipg.d_face, sipg.inv_jacobian}) {
      save(v);
    }
    if (stage.enabled("ionization")) {
      const auto *ion = stage.ionization_state();
      save(ion->zbar());
      for (auto v : {
               ion->free_ye(),
               ion->ybar(),
               ion->e_ion_corr(),
               ion->sigma1(),
               ion->sigma2(),
               ion->sigma3(),
               stage.comps()->electron_number_density(),
           }) {
        save(v);
      }
    }
  }
  ~SharedFieldRollback() {
    if (!kept_) {
      std::apply([this](auto &...fields) { (restore(fields), ...); }, fields_);
    }
  }
  SharedFieldRollback(const SharedFieldRollback &) = delete;
  auto operator=(const SharedFieldRollback &) -> SharedFieldRollback & = delete;

  // Keep the current values of the shared arrays (the solve succeeded).
  void keep() { kept_ = true; }

 private:
  template <typename View>
  auto buffers() -> std::vector<View> & {
    if constexpr (View::rank == 1) {
      return buffers_.rank1;
    } else if constexpr (View::rank == 2) {
      return buffers_.rank2;
    } else {
      return buffers_.rank3;
    }
  }

  // The k-th saved array of a rank uses the k-th buffer of that rank.
  template <typename View>
  void save(View v) {
    if (v.size() == 0) {
      return;
    }
    auto &fields = std::get<std::vector<View>>(fields_);
    auto &pool = buffers<View>();
    if (pool.size() == fields.size()) {
      pool.emplace_back();
    }
    View &copy = pool[fields.size()];
    bool same_shape = copy.size() != 0;
    for (int r = 0; r < static_cast<int>(View::rank); ++r) {
      same_shape = same_shape && copy.extent(r) == v.extent(r);
    }
    if (!same_shape) {
      copy = Kokkos::create_mirror(DevMemSpace(), v);
    }
    Kokkos::deep_copy(copy, v);
    fields.push_back(v);
  }
  template <typename View>
  void restore(const std::vector<View> &fields) {
    const auto &pool = buffers<View>();
    for (std::size_t k = 0; k < fields.size(); ++k) {
      Kokkos::deep_copy(fields[k], pool[k]);
    }
  }

  RollbackBuffers &buffers_;
  std::tuple<std::vector<AthelasArray1D<double>>,
             std::vector<AthelasArray2D<double>>,
             std::vector<AthelasArray3D<double>>>
      fields_;
  bool kept_ = false;
};

// The Saha candidate and coupled cv caches hold data of this implicit solve
// only.
class SahaCacheScope {
 public:
  explicit SahaCacheScope(SolveScratch &scratch) : s_(scratch) {
    s_.saha_cache_active = true;
    s_.saha_candidate_valid = false;
    if (s_.coupled_cv_temperature.extent(0) != 0) {
      Kokkos::deep_copy(s_.coupled_cv_temperature, 0.0);
    }
  }
  ~SahaCacheScope() {
    s_.saha_cache_active = false;
    s_.saha_candidate_valid = false;
  }
  SahaCacheScope(const SahaCacheScope &) = delete;
  auto operator=(const SahaCacheScope &) -> SahaCacheScope & = delete;

 private:
  SolveScratch &s_;
};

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

// The implicit solve: an outer constitutive fixed point around an inner
// Newton solve at frozen constitutive data.
auto ImplicitRadiationMomentsPackage::solve_implicit(
    StageData &stage, AthelasArray3D<double> predictor,
    const TimeStepInfo &info) -> UpdateStatus {
  SahaCacheScope saha_cache_scope(scratch_);
  SharedFieldRollback rollback(stage, sipg_, scratch_.rollback);

  auto ctx = SolveContext::from(stage, predictor, info, controls_.rtol_max);
  if (ctx.nq > max_nodes) {
    throw_athelas_error(std::format(
        "The implicit radiation solver supports at most {} nodes", max_nodes));
  }

  auto &s = scratch_;
  s.diagnostics = {};
  const auto fail = [&](const NewtonFailure reason) -> UpdateStatus {
    classify_jam(ctx, reason);
    report_failure(ctx, reason);
    return UpdateStatus::Failure;
  };
  assert(info.dt_coef > 0.0 && "dt_aii must be positive!");
  if (!initial_guess(ctx)) {
    return fail(NewtonFailure::InadmissibleState);
  }

  // Set when the SIPG coefficients already match the frozen data: the outer
  // residual check computes them from the raw data, and a Picard update freezes
  // exactly that data.
  bool sipg_current = false;

  // Set after a sweep whose inner solve used the frame velocity of an earlier
  // candidate. The scaled residual cannot detect a lagged frame velocity: its
  // effect per step is far below the outer tolerance, but it accumulates to a
  // first-order error in time. On a moving mesh, accept a stage only after
  // one sweep with the frame velocity of the stage.
  bool frame_velocity_current = false;

  // Outer iteration
  for (ctx.outer = 0; ctx.outer < controls_.max_outer; ++ctx.outer) {
    if (hybrid_ && !sipg_current) {
      compute_sipg_coefficients(stage, s.frozen.rosseland);
    }

    sipg_current = false;

    // Inner Newton Raphson solve.
    if (const auto result = inner_solve(ctx); !result) {
      return fail(result.error());
    }

    OuterCheck check;
    if (const auto result = check_outer_residual(ctx, check); !result) {
      return fail(result.error());
    }

    // The report prints the outer correction, so it is computed before the
    // convergence test. A converged sweep does not use it: a failure of that
    // solve is then reported (correction NaN) but does not fail the step, so
    // the report does not change the result.
    SolveResult correction{};
    if (controls_.report) {
      correction = outer_correction(ctx, check);
      if (!correction) {
        check.correction_max = std::numeric_limits<double>::quiet_NaN();
      }
    }
    report_outer(ctx, check); // no-op when diagnostics are disabled

    if (check.residual_max <= controls_.outer_tol &&
        (frame_velocity_current || !check.frame_velocity_changed)) {
      commit_stage(ctx);
      rollback.keep();
      return UpdateStatus::Success;
    }

    // The last sweep: no further inner solve uses a correction or a Picard
    // update, and a failure of that unused work would replace the reason.
    if (ctx.outer + 1 == controls_.max_outer) {
      break;
    }

    // The full residual is the residual at the start of the next inner
    // solve. Ask the next inner solve to reduce it by forcing_factor.
    ctx.rtol = detail::adaptive_inner_rtol(
        ctx.rtol, check.residual_rms, controls_.forcing_factor,
        controls_.rtol_min, controls_.rtol_max);

    if (!controls_.report) {
      correction = outer_correction(ctx, check);
    }
    if (!correction) {
      return fail(correction.error());
    }

    // Picard update: freeze the raw data of this sweep. check_outer_residual
    // already set the frame velocity of this sweep. With constant data (e.g.,
    // constant opacity on a static mesh) no sweep is stale, and
    // outer_correction skips its Jacobian and solve.
    freeze_raw_constitutive();
    frame_velocity_current = true;

    ctx.direction_ready = true;
    sipg_current = true;
  }
  return fail(NewtonFailure::OuterMaxIterations);
}

// Choose the P0 jam cell of a failed solve. Set
// scratch_.diagnostics.jam_cell to -1 when the failure names no cell.
void ImplicitRadiationMomentsPackage::classify_jam(const SolveContext &ctx,
                                                   const NewtonFailure reason) {
  auto &diagnostics = scratch_.diagnostics;
  const bool stalled = reason == NewtonFailure::LineSearchExhausted ||
                       reason == NewtonFailure::InnerMaxIterations;
  // The line search sets jam_cell on every Newton line. Only a jam or a
  // stall fails. After any other fail the value can come
  // from an earlier line, and it would send an unrelated cell to P0.
  if (reason != NewtonFailure::Jammed && !stalled) {
    diagnostics.jam_cell = -1;
  }

  // A Newton line that stalls without a collapsed feasible step can sit on
  // the flux cone, where the clamped closure has a kink.
  if (diagnostics.jam_cell < 0 && stalled) {
    diagnostics.jam_cell = locate_cone_jam(ctx);
    if (diagnostics.jam_cell >= 0) {
      diagnostics.jam_kind = JamKind::Cone;
    }
  }

  // Otherwise a stall or an outer failure goes to the P0 re-solve at the
  // cell with the largest scaled residual. At a breakout front the energy
  // floor can stop Newton before the feasible step collapses.
  if (diagnostics.jam_cell < 0 &&
      (stalled || reason == NewtonFailure::OuterMaxIterations)) {
    diagnostics.jam_cell =
        locate_residual_jam(ctx, reason == NewtonFailure::OuterMaxIterations
                                     ? scratch_.trial_residual
                                     : scratch_.residual);
    if (diagnostics.jam_cell >= 0) {
      diagnostics.jam_kind = JamKind::Residual;
    }
  }
}

auto SolveContext::from(StageData &stage, AthelasArray3D<double> predictor,
                        const TimeStepInfo &info, const double rtol)
    -> SolveContext {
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
      .rtol = rtol,
  };
}

SolveScratch::SolveScratch(const int nx, const int nq,
                           const bool flux_limiter, const bool ionization) {
  const int cells = nx + 2;
  const int points = nq + 2; // The nodes and both face traces.
  const int size = newton_var::nvars * nq;

  for (auto *v : {&state, &trial}) {
    *v = AthelasArray3D<double>("solver state", cells, nq, state_var::nvars);
  }
  node_velocity = AthelasArray2D<double>("solver node velocity", cells, nq);
  for (auto *v : {&coordinates, &trial_coordinates}) {
    *v = AthelasArray3D<double>("solver coordinates", cells, nq,
                                newton_var::nvars);
  }
  for (auto *v : {&temperature, &trial_temperature}) {
    *v = AthelasArray2D<double>("solver temperature", cells, nq);
  }
  for (auto *v : {&residual, &trial_residual, &variable_scale, &residual_scale,
                  &correction}) {
    *v = AthelasArray2D<double>("implicit system scratch", nx, size);
  }
  energy_scale = AthelasArray1D<double>("solver radiation scale", cells);
  cell_energy = AthelasArray1D<double>("solver cell energy", cells);
  p0_volume = AthelasArray2D<double>("P0 specific volume", nx, nq);
  coordinate_jacobian = AthelasArray3D<double>("dU/dz", nx, size, size);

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
auto ImplicitRadiationMomentsPackage::initial_guess(SolveContext &ctx) -> bool {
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
  // The first sweep moves the nodes with the guess velocity. The outer check
  // refreshes it with the face velocity.
  auto node_velocity = scratch_.node_velocity;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: initial node velocity",
      DevExecSpace(), ib.s, ib.e, 0, nq - 1, KOKKOS_LAMBDA(int i, int q) {
        node_velocity(i, q) = u(i, q, state_var::velocity);
      });
  set_initial_coordinates(ctx);
  set_variable_scales(ctx);
  set_p0_guess(ctx);
  if (!refresh_raw_constitutive(stage, true)) {
    return false;
  }
  freeze_raw_constitutive();
  return true;
}

// Set the energy scale S and the coordinates of each cell from the limited
// guess. Raise the internal energy to a small margin above the EOS minimum,
// and replace (Er, Fr) by the decoded coordinates. Store the energy
// reference of each cell for set_variable_scales.
void ImplicitRadiationMomentsPackage::set_initial_coordinates(
    const SolveContext &ctx) {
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
          // most. The solve does not impose the cone, but the closure clamps
          // the flux factor at one, so a start on the cone is on its kink.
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
    const SolveContext &ctx) {
  constexpr double c = constants::c_cgs;

  auto &stage = ctx.stage;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const auto indices = ctx.indices;
  const auto predictor = ctx.predictor;
  const double floor = controls_.floor;
  auto u = scratch_.state;
  auto cell_energy = scratch_.cell_energy;
  auto variable_scale = scratch_.variable_scale;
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
void ImplicitRadiationMomentsPackage::set_p0_guess(const SolveContext &ctx) {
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

// The inner Newton solve at frozen constitutive data. Return success on
// convergence, otherwise the failure reason.
auto ImplicitRadiationMomentsPackage::inner_solve(SolveContext &ctx)
    -> SolveResult {
  auto &s = scratch_;
  ctx.alpha_accepted = 0.0;
  ctx.correction_rms = std::numeric_limits<double>::infinity();
  ctx.correction_max = std::numeric_limits<double>::infinity();

  if (!decode_state(ctx, s.coordinates, s.state, s.temperature)) {
    return std::unexpected(NewtonFailure::InadmissibleState);
  }
  solver_residual(ctx, s.residual, s.state, s.temperature, s.frozen);
  // The outer correction solved for the first direction at this state with
  // the same data.
  bool reuse_direction = std::exchange(ctx.direction_ready, false);

  const double residual_tol = controls_.inner_atol + ctx.rtol;
  int previous_jam = -1;
  for (ctx.iteration = 0; ctx.iteration < controls_.max_inner;
       ++ctx.iteration) {
    // The line search evaluated the residual at the accepted iterate. Test it
    // before the next direction: a converged iterate then costs no Jacobian
    // and no block solve. The stagnation test needs the correction, so it
    // follows the direction below.
    if (ctx.iteration > 0 && ctx.residual_rms <= residual_tol) {
      report_inner(ctx);
      // A collapsed step in a converged solve is not a jam. The jam rules
      // apply only to the inner solve that fails.
      s.diagnostics.jam_cell = -1;
      return {};
    }

    if (reuse_direction) {
      reuse_direction = false;
      ctx.residual_rms =
          math::linalg::weighted_rms_norm(s.residual, s.residual_scale);
      ctx.correction_rms =
          math::linalg::weighted_rms_norm(s.correction, s.variable_scale);
      ctx.correction_max =
          math::linalg::weighted_max_norm(s.correction, s.variable_scale);
      ctx.correction_current = true;
    } else {
      if (auto result = newton_direction(ctx); !result) {
        return result;
      }
    }

    report_inner(ctx);
    // Take at least one Newton step.
    const bool within_tolerance = ctx.residual_rms <= residual_tol ||
                                  ctx.correction_rms <= controls_.step_tol;
    if (ctx.iteration > 0 && within_tolerance) {
      s.diagnostics.jam_cell = -1;
      return {};
    }
    if (controls_.check_jacobian) {
      check_direction(ctx, solver_.b);
    }
    if (!line_search(ctx, within_tolerance)) {
      return std::unexpected(NewtonFailure::LineSearchExhausted);
    }
    // A converged iterate is not a jam. The test at the top of the loop, or
    // the test after the loop on the last iteration, accepts it.
    if (ctx.residual_rms <= residual_tol) {
      continue;
    }
    // The same cell collapsed the feasible step on two Newton lines in a row:
    // the implicit system has no admissible root there. Each further step
    // only moves a fraction of the way to the floor, so stop now and let the
    // P0 re-solve take the cell.
    const int jam = s.diagnostics.jam_cell;
    if (jam >= 0 && jam == previous_jam) {
      return std::unexpected(NewtonFailure::Jammed);
    }
    previous_jam = jam;
  }
  // The line search of the last iteration evaluated the residual at the
  // accepted iterate. Accept it if it converged.
  if (ctx.iteration > 0 && ctx.residual_rms <= residual_tol) {
    report_inner(ctx);
    s.diagnostics.jam_cell = -1;
    return {};
  }
  return std::unexpected(NewtonFailure::InnerMaxIterations);
}

// Assemble the Jacobian at the current iterate, transform it to the Newton
// coordinates, and solve for the direction in solver_.b. Set the scaled
// residual and the scaled predicted physical correction.
auto ImplicitRadiationMomentsPackage::newton_direction(SolveContext &ctx)
    -> SolveResult {
  auto &s = scratch_;

  assemble_physical_jacobian(ctx, s.frozen);
  if (!ctx.scales_initialized) {
    ctx.scales_initialized = true;
    residual_scales(ctx);
  }

  ctx.residual_rms =
      math::linalg::weighted_rms_norm(s.residual, s.residual_scale);
  if (!std::isfinite(ctx.residual_rms)) {
    return std::unexpected(NewtonFailure::NonfiniteResidual);
  }

  transform_jacobian(ctx.stage);
  if (auto result = solve_correction(ctx, s.residual); !result) {
    return result;
  }

  ctx.correction_rms =
      math::linalg::weighted_rms_norm(s.correction, s.variable_scale);
  ctx.correction_max =
      math::linalg::weighted_max_norm(s.correction, s.variable_scale);

  if (!std::isfinite(ctx.correction_rms)) {
    return std::unexpected(NewtonFailure::NonfiniteDirection);
  }
  ctx.correction_current = true;
  return {};
}

// Assemble dR/dU of the solver rows at scratch_.state with the given
// constitutive data, in physical columns: the operator Jacobian, then the P0
// row operations.
void ImplicitRadiationMomentsPackage::assemble_physical_jacobian(
    const SolveContext &ctx, FrozenRadiationPhysics physics) {
  Kokkos::deep_copy(solver_.mat_diag, 0.0);
  Kokkos::deep_copy(solver_.mat_upper, 0.0);
  Kokkos::deep_copy(solver_.mat_lower, 0.0);
  physics.state = scratch_.state;
  physics.temperature = scratch_.temperature;
  assemble_jacobian(ctx.stage, ctx.dt_aii, physics);
  p0_jacobian_rows(ctx);
}

// Transform the assembled blocks to the Newton coordinates, J_z = J_U dU/dz
void ImplicitRadiationMomentsPackage::transform_jacobian(
    const StageData &stage) {
  const int nq = stage.mesh().n_nodes();
  const int blocks = stage.mesh().n_elements();
  const int first = stage.mesh().domain<Domain::Interior>().first;
  const int size = newton_var::nvars * nq;
  auto jac = scratch_.coordinate_jacobian;
  auto z = scratch_.coordinates;
  auto scale = scratch_.energy_scale;
  auto bern = stage.basis().bernstein_to_nodal();

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: coordinate map",
      DevExecSpace(), 0, blocks - 1, KOKKOS_LAMBDA(int blk) {
        detail::fill_coordinate_jacobian(jac, z, bern, scale, first, blk, nq);
      });

  // Each block takes dU/dz of its column block. Stored block s of diag
  // couples row block s to column block s, of upper to column block s + 1,
  // and of lower (row block s + 1) to column block s.
  using math::linalg::right_multiply_blocks;
  right_multiply_blocks<max_block>(solver_.mat_diag, jac, blocks, 0, size);
  right_multiply_blocks<max_block>(solver_.mat_upper, jac, blocks - 1, 1, size);
  right_multiply_blocks<max_block>(solver_.mat_lower, jac, blocks - 1, 0, size);
}

// Residual scales d_r = sum_j |J_rj| s_j at the first Newton iterate of the
// implicit solve, bounded below by the mass-matrix term of the row.
void ImplicitRadiationMomentsPackage::residual_scales(const SolveContext &ctx) {
  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  constexpr double inv_c2 = 1.0 / c2;

  const IndexRange ib = ctx.ib;
  const int blocks = ctx.blocks;
  const int size = ctx.size;
  const auto mass = ctx.mass;
  auto variable_scale = scratch_.variable_scale;
  auto residual_scale = scratch_.residual_scale;
  auto u = scratch_.state;
  auto diag = solver_.mat_diag;
  auto upper = solver_.mat_upper;
  auto lower = solver_.mat_lower;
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

// Solve the assembled, transformed system for the right-hand side.
auto ImplicitRadiationMomentsPackage::solve_correction(
    SolveContext &ctx, AthelasArray2D<double> rhs) -> SolveResult {
  auto &s = scratch_;
  const int blocks = ctx.blocks;
  const int size = ctx.size;
  math::linalg::ThomasScratch scratch{
      .W = solver_.W,
      .Y = solver_.Y,
      .Bi_lu = solver_.Bi_lu,
      .piv = solver_.piv,
      .factor_info = solver_.factor_info,
      .min_relative_pivot = solver_.min_relative_pivot,
      .row_scale = solver_.row_scale,
      .col_scale = solver_.col_scale,
  };
  if (controls_.check_jacobian) {
    // The block solve factors the matrix in place. Keep a copy for the
    // check.
    if (solver_.mat_diag0.extent(0) == 0) {
      solver_.mat_diag0 = AthelasArray3D<double>(
          "ImplicitMoments::solver.mat_diag0", blocks, size, size);
      solver_.mat_upper0 = AthelasArray3D<double>(
          "ImplicitMoments::solver.mat_upper0", blocks - 1, size, size);
      solver_.mat_lower0 = AthelasArray3D<double>(
          "ImplicitMoments::solver.mat_lower0", blocks - 1, size, size);
    }
    Kokkos::deep_copy(solver_.mat_diag0, solver_.mat_diag);
    Kokkos::deep_copy(solver_.mat_upper0, solver_.mat_upper);
    Kokkos::deep_copy(solver_.mat_lower0, solver_.mat_lower);
  }

  Kokkos::deep_copy(solver_.b, rhs);
  math::linalg::block_thomas_solve(blocks, size, solver_.mat_lower,
                                   solver_.mat_diag, solver_.mat_upper,
                                   solver_.b, scratch);
  ++ctx.linear_solves;
  const auto factors_h = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), solver_.factor_info);
  const int nb = static_cast<int>(factors_h.extent(0));
  for (int blk = 0; blk < nb; ++blk) {
    if (factors_h(blk) != 0) {
      return std::unexpected(NewtonFailure::SingularLinearSystem);
    }
  }

  // The predicted physical correction dU = (dU/dz) dz.
  auto correction = s.correction;
  math::linalg::multiply_blocks_vector(s.coordinate_jacobian, solver_.b,
                                       correction, blocks, size);

  // Hold the gas row as the internal energy change, d(sie) = d(E) - v d(v),
  // the measure of variable_scale.
  auto u = s.state;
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

  return {};
}

// Feasible-step globalization along the Newton direction. The
// Newton line leaves the realizable set (the energy floor) at a step every
// Bernstein coefficient can compute exactly.
// Start the Armijo search from that step instead of discovering the bound
// by repeated halving. EOS domain rejections halve the step.
auto ImplicitRadiationMomentsPackage::line_search(SolveContext &ctx,
                                                  const bool within_tolerance)
    -> bool {
  auto &s = scratch_;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const double floor = controls_.floor;
  const double fraction = controls_.fraction_to_boundary;
  auto scale = s.energy_scale;
  auto z = s.coordinates;
  auto direction = solver_.b;

  // The feasible step and the cell that clips it. That cell is the jam cell
  // for the P0 re-solve when the step collapses.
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
  double alpha_feasible = clip.val;
  const int clip_cell = alpha_feasible < 1.0 ? clip.loc : -1;

  // A step below jam_step is a collapsed Newton line. The clipped cell is
  // then the jam cell: either the floor itself collapses the step, or the
  // Armijo test cuts it because the line crosses the floor in that cell.
  constexpr double jam_step = 1.0e-3;
  s.diagnostics.jam_cell = alpha_feasible < jam_step ? clip_cell : -1;
  if (!(alpha_feasible > 0.0)) {
    // Nothing admissible along the line, or a degenerate coordinate. Let the
    // decode reject the trials.
    alpha_feasible = 1.0;
  }

  TrialProbe probe;
  if (controls_.report) {
    probe = make_trial_probe(ctx);
  }

  auto trial_z = s.trial_coordinates;
  double alpha = alpha_feasible;
  for (int ls = 0; ls < controls_.max_line_search; ++ls, alpha *= 0.5) {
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

    const bool decoded =
        decode_state(ctx, trial_z, s.trial, s.trial_temperature);
    double trial_norm = std::numeric_limits<double>::quiet_NaN();
    bool accepted = false;
    if (decoded) {
      solver_residual(ctx, s.trial_residual, s.trial, s.trial_temperature,
                      s.frozen);
      trial_norm =
          math::linalg::weighted_rms_norm(s.trial_residual, s.residual_scale);
      accepted = (within_tolerance || trial_norm * trial_norm <=
                                          (1.0 - 2.0 * controls_.armijo * alpha) *
                                              ctx.residual_rms *
                                              ctx.residual_rms) &&
                 std::isfinite(trial_norm);
    }

    if (controls_.report) {
      report_trial(ctx, probe, ls, alpha, decoded, trial_norm, accepted);
    }

    if (accepted) {
      Kokkos::deep_copy(z, trial_z);
      Kokkos::deep_copy(s.state, s.trial);
      Kokkos::deep_copy(s.temperature, s.trial_temperature);
      Kokkos::deep_copy(s.residual, s.trial_residual);
      ctx.alpha_accepted = alpha;
      // The iterate moved: the stored direction and its norms no longer
      // belong to it.
      ctx.residual_rms = trial_norm;
      ctx.correction_current = false;
      ctx.correction_rms = std::numeric_limits<double>::quiet_NaN();
      ctx.correction_max = std::numeric_limits<double>::quiet_NaN();
      if (alpha < jam_step) {
        s.diagnostics.jam_cell = clip_cell;
      }
      return true;
    }
  }
  return false;
}

// Decode coordinates to the physical state and its node temperatures. Return
// false when a point is not admissible. With ionization, the coupled
// temperature/Saha solve gives the temperature and rejects points outside its
// domain. Without it, invert the EOS at the frozen lambda and check each
// point.
auto ImplicitRadiationMomentsPackage::decode_state(
    SolveContext &ctx, AthelasArray3D<double> coordinates,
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
    detail::temperature_from_lambda(lambda_view, temperature, ib, nq);
    return true;
  }

  // The EOS root finder does not report a failure: it returns a bracket end
  // or its last iterate. The round trip sie -> T -> sie detects that.
  // TODO(astrobarker): This can be removed by having the EOS root finder
  // report a failure.

  athelas::par_reduce(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: fixed EOS", DevExecSpace(),
      ib.s, ib.e, 0, nq + 1,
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

        if (q > 0 && q <= nq) {
          temperature(i, q - 1) = t;
        }
      },
      Kokkos::Sum<int>(invalid));
  return invalid == 0;
}

// The inner residual needs only the EOS lambda. The opacities stay frozen,
// and the outer residual check refreshes them.
auto ImplicitRadiationMomentsPackage::solve_trial_ionization(
    SolveContext &ctx, AthelasArray3D<double> state) -> bool {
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

// Residual -R of the implicit system in the solver rows. P0 cells use the P0
// rows.
void ImplicitRadiationMomentsPackage::solver_residual(
    SolveContext &ctx, AthelasArray2D<double> out, AthelasArray3D<double> state,
    AthelasArray2D<double> temperature, FrozenRadiationPhysics physics) {
  evaluate_residual(out, state, ctx.predictor, ctx.stage, ctx.dt_aii,
                    temperature, physics);
  p0_residual_rows(ctx, out, state);
}

// The P0 row operations. In a P0 cell, row k of node 0 carries the cell sum
// of equation k (Er, Fr, total momentum, total energy), and row k of node
// q > 0 requires U_q = U_0: R = m_q (U_q - U_0). The
// residual and the Jacobian (physical columns) apply the same operation.
// Row block b of the Jacobian uses lower(b - 1), diag(b) and upper(b).
void ImplicitRadiationMomentsPackage::p0_residual_rows(
    const SolveContext &ctx, AthelasArray2D<double> out,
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
    const SolveContext &ctx) const {
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const int blocks = ctx.blocks;
  const int size = ctx.size;
  const auto mass = ctx.mass;
  auto p0 = scratch_.p0_radiation;

  auto diag = solver_.mat_diag;
  auto lower = solver_.mat_lower;
  auto upper = solver_.mat_upper;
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
// flux_factor clamps f at one, so the closure has a kink on
// the cone and a Newton line that crosses it is not a descent direction.
auto ImplicitRadiationMomentsPackage::locate_cone_jam(
    const SolveContext &ctx) const -> int {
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

// The interior cell with the largest scaled residual entry, or -1 when no
// entry is positive.
auto ImplicitRadiationMomentsPackage::locate_residual_jam(
    const SolveContext &ctx, AthelasArray2D<double> residual) const -> int {
  const int size = ctx.size;
  const int first = ctx.ib.s;
  auto scale = scratch_.residual_scale;
  Kokkos::MaxLoc<double, int>::value_type largest;
  Kokkos::parallel_reduce(
      "ImplicitMoments :: residual jam cell",
      Kokkos::RangePolicy<DevExecSpace>(0, ctx.blocks),
      KOKKOS_LAMBDA(int blk, Kokkos::MaxLoc<double, int>::value_type &v) {
        for (int r = 0; r < size; ++r) {
          const double value = std::abs(residual(blk, r) / scale(blk, r));
          if (value > v.val) {
            v.val = value;
            v.loc = first + blk;
          }
        }
      },
      Kokkos::MaxLoc<double, int>(largest));
  return largest.val > 0.0 ? largest.loc : -1;
}

// Commit the accepted solution as the stage value and its implicit rate.
void ImplicitRadiationMomentsPackage::commit_stage(SolveContext &ctx) {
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
