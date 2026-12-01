#include "solvers/implicit_stage_solver.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <expected>
#include <format>
#include <iostream>
#include <limits>
#include <print>
#include <utility>

#include "geometry/mesh.hpp"
#include "utils/error.hpp"

namespace athelas::implicit {
namespace {

// A host snapshot of a device view. It is a copy, also on a host build: the
// trial probe must keep the line-search base state.
auto host_copy(auto view) {
  auto host = Kokkos::create_mirror(view);
  Kokkos::deep_copy(host, view);
  return host;
}

auto square(const double x) -> double { return x * x; }

// End a solve of the system on every return path: on success, failure and an
// exception. Declare it before the solve's FieldRollback, so the rollback
// restores the shared arrays first.
class SolveScope {
 public:
  explicit SolveScope(ImplicitSystem &system) : system_(system) {}
  ~SolveScope() { system_.end_solve(); }
  SolveScope(const SolveScope &) = delete;
  auto operator=(const SolveScope &) -> SolveScope & = delete;

 private:
  ImplicitSystem &system_;
};
} // namespace

auto ImplicitStageSolver::solve(const std::vector<ImplicitSystem *> &systems,
                                StageData &stage,
                                AthelasArray3D<double> predictor,
                                const TimeStepInfo &info) -> UpdateStatus {
  if (systems.empty()) {
    return UpdateStatus::Success;
  }
  athelas_requires(systems.size() == 1,
                   "The implicit stage solver supports one implicit system.");
  auto &system = *systems.front();
  controls_ = &system.newton_controls();

  const auto &mesh = stage.mesh();
  const int nq = mesh.n_nodes();
  const int size = system.vars_per_node() * nq;
  athelas_requires(size <= max_block_size,
                   std::format("The implicit stage solver supports at most {} "
                               "unknowns per cell",
                               max_block_size));
  shape_ = {.info = info,
            .ib = IndexRange(mesh.domain<Domain::Interior>()),
            .nq = nq,
            .blocks = mesh.n_elements(),
            .size = size,
            .dt_aii = info.dt_coef};
  allocate(shape_.blocks, size);

  system.begin_stage(stage, predictor, info, views_);
  return solve_with_reductions(system);
}

void ImplicitStageSolver::allocate(const int blocks, const int size) {
  if (b_.extent(0) == static_cast<std::size_t>(blocks) &&
      b_.extent(1) == static_cast<std::size_t>(size)) {
    return;
  }
  views_.diag =
      AthelasArray3D<double>("ImplicitStage::diag", blocks, size, size);
  views_.upper =
      AthelasArray3D<double>("ImplicitStage::upper", blocks - 1, size, size);
  views_.lower =
      AthelasArray3D<double>("ImplicitStage::lower", blocks - 1, size, size);
  for (auto *v : {&views_.residual, &views_.trial_residual,
                  &views_.variable_scale, &views_.residual_scale,
                  &views_.correction}) {
    *v = AthelasArray2D<double>("ImplicitStage::vector", blocks, size);
  }
  views_.coordinate_jacobian =
      AthelasArray3D<double>("ImplicitStage::dU/dz", blocks, size, size);
  b_ = AthelasArray2D<double>("ImplicitStage::b", blocks, size);
  W_ = AthelasArray3D<double>("ImplicitStage::W", blocks - 1, size, size);
  Y_ = AthelasArray2D<double>("ImplicitStage::Y", blocks - 1, size);
  Bi_lu_ = AthelasArray2D<double>("ImplicitStage::Bi_lu", size, size);
  piv_ = math::linalg::PivotStore("ImplicitStage::piv", size);
  factor_info_ = AthelasArray1D<int>("ImplicitStage::factor_info", 1);
  min_relative_pivot_ =
      AthelasArray1D<double>("ImplicitStage::min_relative_pivot", 1);
  row_scale_ = AthelasArray2D<double>("ImplicitStage::row_scale", blocks, size);
  col_scale_ = AthelasArray2D<double>("ImplicitStage::col_scale", blocks, size);
  diag0_ = {};
  upper0_ = {};
  lower0_ = {};
}

// A posteriori order reduction. A flagged cell is solved at a lower order by
// its system. A cell whose reduction did not help ends the re-solves.
auto ImplicitStageSolver::solve_with_reductions(ImplicitSystem &system)
    -> UpdateStatus {
  const int max_resolves = controls_->max_reduction_resolves;
  system.age_reductions();
  for (int resolve = 0;; ++resolve) {
    system.apply_reductions();
    const auto status = solve_once(system);
    system.undo_reductions();
    const int cell = diagnostics_.jam_cell;
    if (status == UpdateStatus::Success || cell < 0 ||
        resolve == max_resolves) {
      return status;
    }
    if (!system.reduce_cell(cell)) {
      report_refused_reduction(system, cell);
      return status;
    }
    report_reduction(system, cell);
  }
}

// The implicit solve: an outer lagged-data fixed point around an inner Newton
// solve at frozen data.
auto ImplicitStageSolver::solve_once(ImplicitSystem &system) -> UpdateStatus {
  SolveScope scope(system);
  FieldRollback rollback(rollback_);
  system.begin_solve(rollback);

  iter_ = {.rtol = controls_->rtol_max};

  diagnostics_ = {};
  const auto fail = [&](const NewtonFailure reason) -> UpdateStatus {
    classify_jam(system, reason);
    report_failure(reason);
    return UpdateStatus::Failure;
  };
  assert(shape_.dt_aii > 0.0 && "dt_aii must be positive!");
  if (!system.initial_guess()) {
    return fail(NewtonFailure::InadmissibleState);
  }

  // Set when the system's lagged-data coefficients already match the frozen
  // data: the outer residual check computes them from the raw data, and a
  // Picard update freezes exactly that data.
  bool data_current = false;

  // Set after a sweep whose inner solve used lagged data that the scaled
  // residual cannot see from an earlier candidate. Its
  // effect per step is far below the outer tolerance, but it accumulates to
  // a first-order error in time. Accept a stage only after one sweep with
  // the data of the stage.
  bool swept_with_refreshed_data = false;

  // Outer iteration
  for (iter_.outer = 0; iter_.outer < controls_->max_outer; ++iter_.outer) {
    system.prepare_sweep(data_current);
    data_current = false;

    // Inner Newton Raphson solve.
    if (const auto result = inner_solve(system); !result) {
      return fail(result.error());
    }

    OuterCheck check;
    if (const auto result = check_outer_residual(system, check); !result) {
      return fail(result.error());
    }

    // The report prints the outer correction, so it is computed before the
    // convergence test. A converged sweep does not use it: a failure of that
    // solve is then reported (correction NaN) but does not fail the step, so
    // the report does not change the result.
    SolveResult correction{};
    if (controls_->report) {
      correction = outer_correction(system, check);
      if (!correction) {
        check.correction_max = std::numeric_limits<double>::quiet_NaN();
      }
    }
    report_outer(check); // no-op when diagnostics are disabled

    if (check.residual_max <= controls_->outer_tol &&
        (swept_with_refreshed_data || !check.residual_blind_change)) {
      system.commit();
      rollback.keep();
      return UpdateStatus::Success;
    }

    // The last sweep: no further inner solve uses a correction or a Picard
    // update, and a failure of that unused work would replace the reason.
    if (iter_.outer + 1 == controls_->max_outer) {
      break;
    }

    // The full residual is the residual at the start of the next inner
    // solve. Ask the next inner solve to reduce it by forcing_factor.
    iter_.rtol = adaptive_inner_rtol(iter_.rtol, check.residual_rms,
                                   controls_->forcing_factor,
                                   controls_->rtol_min, controls_->rtol_max);

    if (!controls_->report) {
      correction = outer_correction(system, check);
    }

    if (!correction) {
      return fail(correction.error());
    }

    // Picard update: freeze the raw data of this sweep. refresh_lagged
    // already set the data that the residual cannot see. With constant data
    // no sweep is stale, and outer_correction skips its Jacobian and solve.
    system.freeze_lagged();
    swept_with_refreshed_data = true;

    iter_.direction_ready = true;
    data_current = true;
  }
  return fail(NewtonFailure::OuterMaxIterations);
}

// Choose the order-reduction cell of a failed solve. Set
// diagnostics_.jam_cell to -1 when the failure names no cell.
void ImplicitStageSolver::classify_jam(ImplicitSystem &system,
                                       const NewtonFailure reason) {
  auto &diagnostics = diagnostics_;
  const bool stalled = reason == NewtonFailure::LineSearchExhausted ||
                       reason == NewtonFailure::InnerMaxIterations;
  // The line search sets jam_cell on every Newton line. Only a jam or a
  // stall fails. After any other fail the value can come
  // from an earlier line, and it would send an unrelated cell to reduction.
  if (reason != NewtonFailure::Jammed && !stalled) {
    diagnostics.jam_cell = -1;
  }

  // A Newton line that stalls without a collapsed feasible step can sit at a
  // system-specific obstacle, for example a kink of a closure.
  if (diagnostics.jam_cell < 0 && stalled) {
    diagnostics.jam_cell = system.stall_cell();
    if (diagnostics.jam_cell >= 0) {
      diagnostics.jam_kind = JamKind::Stall;
    }
  }

  // Otherwise a stall or an outer failure goes to the re-solve at the cell
  // with the largest scaled residual. A constraint can stop Newton before the
  // feasible step collapses.
  if (diagnostics.jam_cell < 0 &&
      (stalled || reason == NewtonFailure::OuterMaxIterations)) {
    diagnostics.jam_cell = locate_residual_jam(
        reason == NewtonFailure::OuterMaxIterations ? views_.trial_residual
                                                    : views_.residual);
    if (diagnostics.jam_cell >= 0) {
      diagnostics.jam_kind = JamKind::Residual;
    }
  }
}

// The inner Newton solve at frozen data. Return success on convergence,
// otherwise the failure reason.
auto ImplicitStageSolver::inner_solve(ImplicitSystem &system) -> SolveResult {
  iter_.alpha_accepted = 0.0;
  iter_.correction_rms = std::numeric_limits<double>::infinity();
  iter_.correction_max = std::numeric_limits<double>::infinity();

  if (!system.decode(Iterate::Current)) {
    return std::unexpected(NewtonFailure::InadmissibleState);
  }
  system.residual(Iterate::Current, LaggedData::Frozen, views_.residual);
  // The outer correction solved for the first direction at this state with
  // the same data.
  bool reuse_direction = std::exchange(iter_.direction_ready, false);

  const double residual_tol = controls_->inner_atol + iter_.rtol;
  int previous_jam = -1;
  for (iter_.iteration = 0; iter_.iteration < controls_->max_inner;
       ++iter_.iteration) {
    // The line search evaluated the residual at the accepted iterate. Test it
    // before the next direction: a converged iterate then costs no Jacobian
    // and no block solve. The stagnation test needs the correction, so it
    // follows the direction below.
    if (iter_.iteration > 0 && iter_.residual_rms <= residual_tol) {
      report_inner();
      // A collapsed step in a converged solve is not a jam. The jam rules
      // apply only to the inner solve that fails.
      diagnostics_.jam_cell = -1;
      return {};
    }

    if (reuse_direction) {
      reuse_direction = false;
      iter_.residual_rms = math::linalg::weighted_rms_norm(
          views_.residual, views_.residual_scale);
      iter_.correction_rms = math::linalg::weighted_rms_norm(
          views_.correction, views_.variable_scale);
      iter_.correction_max = math::linalg::weighted_max_norm(
          views_.correction, views_.variable_scale);
      iter_.correction_current = true;
    } else {
      if (auto result = newton_direction(system); !result) {
        return result;
      }
    }

    report_inner();
    // Take at least one Newton step.
    const bool within_tolerance = iter_.residual_rms <= residual_tol ||
                                  iter_.correction_rms <= controls_->step_tol;
    if (iter_.iteration > 0 && within_tolerance) {
      diagnostics_.jam_cell = -1;
      return {};
    }
    if (controls_->check_jacobian) {
      check_direction(system, b_);
    }
    if (!line_search(system, within_tolerance)) {
      return std::unexpected(NewtonFailure::LineSearchExhausted);
    }
    // A converged iterate is not a jam. The test at the top of the loop, or
    // the test after the loop on the last iteration, accepts it.
    if (iter_.residual_rms <= residual_tol) {
      continue;
    }
    // The same cell collapsed the feasible step on two Newton lines in a row:
    // the implicit system has no admissible root there. Each further step
    // only moves a fraction of the way to the boundary, so stop now and let
    // the re-solve reduce the cell.
    const int jam = diagnostics_.jam_cell;
    if (jam >= 0 && jam == previous_jam) {
      return std::unexpected(NewtonFailure::Jammed);
    }
    previous_jam = jam;
  }
  // The line search of the last iteration evaluated the residual at the
  // accepted iterate. Accept it if it converged.
  if (iter_.iteration > 0 && iter_.residual_rms <= residual_tol) {
    report_inner();
    diagnostics_.jam_cell = -1;
    return {};
  }
  return std::unexpected(NewtonFailure::InnerMaxIterations);
}

// Assemble the Jacobian at the current iterate, transform it to the Newton
// coordinates, and solve for the direction in b_. Set the scaled residual and
// the scaled predicted physical correction.
auto ImplicitStageSolver::newton_direction(ImplicitSystem &system)
    -> SolveResult {
  assemble_jacobian(system, LaggedData::Frozen);
  if (!iter_.scales_initialized) {
    iter_.scales_initialized = true;
    system.set_residual_scales();
  }

  iter_.residual_rms =
      math::linalg::weighted_rms_norm(views_.residual, views_.residual_scale);
  if (!std::isfinite(iter_.residual_rms)) {
    return std::unexpected(NewtonFailure::NonfiniteResidual);
  }

  transform_jacobian(system);
  if (auto result = solve_correction(system, views_.residual); !result) {
    return result;
  }

  iter_.correction_rms =
      math::linalg::weighted_rms_norm(views_.correction, views_.variable_scale);
  iter_.correction_max =
      math::linalg::weighted_max_norm(views_.correction, views_.variable_scale);

  if (!std::isfinite(iter_.correction_rms)) {
    return std::unexpected(NewtonFailure::NonfiniteDirection);
  }
  iter_.correction_current = true;
  return {};
}

// Assemble dR/dU of the system rows at the current iterate with the given
// data, in physical columns.
void ImplicitStageSolver::assemble_jacobian(ImplicitSystem &system,
                                            const LaggedData data) {
  Kokkos::deep_copy(views_.diag, 0.0);
  Kokkos::deep_copy(views_.upper, 0.0);
  Kokkos::deep_copy(views_.lower, 0.0);
  system.assemble_jacobian(data);
}

// Transform the assembled blocks to the Newton coordinates, J_z = J_U dU/dz.
void ImplicitStageSolver::transform_jacobian(ImplicitSystem &system) {
  const int blocks = shape_.blocks;
  const int size = shape_.size;
  system.fill_coordinate_jacobian();

  // Each block takes dU/dz of its column block. Stored block s of diag
  // couples row block s to column block s, of upper to column block s + 1,
  // and of lower (row block s + 1) to column block s.
  using math::linalg::right_multiply_blocks;
  auto jac = views_.coordinate_jacobian;
  right_multiply_blocks<max_block_size>(views_.diag, jac, blocks, 0, size);
  right_multiply_blocks<max_block_size>(views_.upper, jac, blocks - 1, 1,
                                        size);
  right_multiply_blocks<max_block_size>(views_.lower, jac, blocks - 1, 0,
                                        size);
}

// Solve the assembled, transformed system for the right-hand side.
auto ImplicitStageSolver::solve_correction(ImplicitSystem &system,
                                           AthelasArray2D<double> rhs)
    -> SolveResult {
  const int blocks = shape_.blocks;
  const int size = shape_.size;
  math::linalg::ThomasScratch scratch{
      .W = W_,
      .Y = Y_,
      .Bi_lu = Bi_lu_,
      .piv = piv_,
      .factor_info = factor_info_,
      .min_relative_pivot = min_relative_pivot_,
      .row_scale = row_scale_,
      .col_scale = col_scale_,
  };
  if (controls_->check_jacobian) {
    // The block solve factors the matrix in place. Keep a copy for the
    // check.
    if (diag0_.extent(0) == 0) {
      diag0_ = AthelasArray3D<double>("ImplicitStage::diag0", blocks, size,
                                      size);
      upper0_ = AthelasArray3D<double>("ImplicitStage::upper0", blocks - 1,
                                       size, size);
      lower0_ = AthelasArray3D<double>("ImplicitStage::lower0", blocks - 1,
                                       size, size);
    }
    Kokkos::deep_copy(diag0_, views_.diag);
    Kokkos::deep_copy(upper0_, views_.upper);
    Kokkos::deep_copy(lower0_, views_.lower);
  }

  Kokkos::deep_copy(b_, rhs);
  math::linalg::block_thomas_solve(blocks, size, views_.lower, views_.diag,
                                   views_.upper, b_, scratch);
  ++iter_.linear_solves;
  const auto factors_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), factor_info_);
  const int nb = static_cast<int>(factors_h.extent(0));
  for (int blk = 0; blk < nb; ++blk) {
    if (factors_h(blk) != 0) {
      return std::unexpected(NewtonFailure::SingularLinearSystem);
    }
  }

  // The predicted physical correction dU = (dU/dz) dz, in the measure of the
  // variable scales.
  math::linalg::multiply_blocks_vector(views_.coordinate_jacobian, b_,
                                       views_.correction, blocks, size);
  system.measure_correction();
  return {};
}

// Feasible-step globalization along the Newton direction. The system computes
// the step at which the Newton line leaves its admissible set. Start the
// Armijo search from that step instead of discovering the bound by repeated
// halving. Inadmissible decodes halve the step.
auto ImplicitStageSolver::line_search(ImplicitSystem &system,
                                      const bool within_tolerance) -> bool {
  auto direction = b_;

  // The feasible step and the cell that clips it. That cell is the jam cell
  // for the re-solve when the step collapses.
  const auto feasible =
      system.feasible_step(direction, controls_->fraction_to_boundary);
  double alpha_feasible = feasible.alpha;
  const int clip_cell = feasible.cell;

  // A step below jam_step is a collapsed Newton line. The clipped cell is
  // then the jam cell: either the boundary itself collapses the step, or the
  // Armijo test cuts it because the line crosses the boundary in that cell.
  constexpr double jam_step = 1.0e-3;
  diagnostics_.jam_cell = alpha_feasible < jam_step ? clip_cell : -1;
  if (!(alpha_feasible > 0.0)) {
    // Nothing admissible along the line, or a degenerate coordinate. Let the
    // decode reject the trials.
    alpha_feasible = 1.0;
  }

  TrialProbe probe;
  if (controls_->report) {
    probe = make_trial_probe(system);
  }

  // Armijo line search.
  double alpha = alpha_feasible;
  for (int ls = 0; ls < controls_->max_line_search; ++ls, alpha *= 0.5) {
    system.set_trial(direction, alpha);

    const bool decoded = system.decode(Iterate::Trial);
    double trial_norm = std::numeric_limits<double>::quiet_NaN();
    bool accepted = false;
    if (decoded) {
      system.residual(Iterate::Trial, LaggedData::Frozen,
                      views_.trial_residual);
      trial_norm = math::linalg::weighted_rms_norm(views_.trial_residual,
                                                   views_.residual_scale);
      accepted =
          (within_tolerance ||
           trial_norm * trial_norm <= (1.0 - 2.0 * controls_->armijo * alpha) *
                                          iter_.residual_rms *
                                          iter_.residual_rms) &&
          std::isfinite(trial_norm);
    }

    if (controls_->report) {
      report_trial(system, probe, ls, alpha, decoded, trial_norm, accepted);
    }

    if (accepted) {
      system.accept_trial();
      Kokkos::deep_copy(views_.residual, views_.trial_residual);
      iter_.alpha_accepted = alpha;
      // The iterate moved: the stored direction and its norms no longer
      // belong to it.
      iter_.residual_rms = trial_norm;
      iter_.correction_current = false;
      iter_.correction_rms = std::numeric_limits<double>::quiet_NaN();
      iter_.correction_max = std::numeric_limits<double>::quiet_NaN();
      if (alpha < jam_step) {
        diagnostics_.jam_cell = clip_cell;
      }
      return true;
    }
  }
  return false;
}

// --- Diagnostics below ---

// The outer convergence check: the residual of an inner-converged candidate
// with refreshed lagged data. Return success, otherwise the failure reason.
auto ImplicitStageSolver::check_outer_residual(ImplicitSystem &system,
                                               OuterCheck &check)
    -> SolveResult {
  const auto refreshed = system.refresh_lagged();
  if (!refreshed) {
    return std::unexpected(refreshed.error());
  }
  check.residual_blind_change = refreshed->residual_blind_change;
  check.residual_max = math::linalg::weighted_max_norm(views_.trial_residual,
                                                       views_.residual_scale);
  check.residual_rms = math::linalg::weighted_rms_norm(views_.trial_residual,
                                                       views_.residual_scale);
  if (!std::isfinite(check.residual_max)) {
    return std::unexpected(NewtonFailure::NonfiniteResidual);
  }
  check.stale = refreshed->stale;
  return {};
}

// The total Newton correction of a checked candidate: the Newton step of
// the full problem at the candidate, with the raw data.
auto ImplicitStageSolver::outer_correction(ImplicitSystem &system,
                                           OuterCheck &check) -> SolveResult {
  if (!check.stale && iter_.correction_current) {
    check.correction_max = iter_.correction_max;
  } else {
    assemble_jacobian(system, LaggedData::Raw);
    transform_jacobian(system);
    if (auto result = solve_correction(system, views_.trial_residual);
        !result) {
      return result;
    }
    check.correction_max = math::linalg::weighted_max_norm(
        views_.correction, views_.variable_scale);
  }
  if (!std::isfinite(check.correction_max)) {
    return std::unexpected(NewtonFailure::NonfiniteDirection);
  }
  return {};
}

// The interior cell with the largest scaled residual entry, or -1 when no
// entry is positive.
auto ImplicitStageSolver::locate_residual_jam(
    AthelasArray2D<double> residual) const -> int {
  const int size = shape_.size;
  const int first = shape_.ib.s;
  auto scale = views_.residual_scale;
  Kokkos::MaxLoc<double, int>::value_type largest;
  Kokkos::parallel_reduce(
      "ImplicitStage :: residual jam cell",
      Kokkos::RangePolicy<DevExecSpace>(0, shape_.blocks),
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

// The driver also reports the rejected step. This line gives the reason.
void ImplicitStageSolver::report_failure(const NewtonFailure reason) const {
  if (!controls_->report) {
    return;
  }
  std::println(std::cerr, "# Newton failed   cycle={} stage={} reason={}",
               shape_.info.cycle, shape_.info.stage, failure_name(reason));
}

void ImplicitStageSolver::report_inner() const {
  if (!controls_->report) {
    return;
  }
  std::println(std::cerr,
               "# Newton inner    cycle={} stage={} outer={} iter={} "
               "residual={:.6e} correction={:.6e} alpha={:.6e} "
               "linear_solves={} dt={:.6e}",
               shape_.info.cycle, shape_.info.stage, iter_.outer + 1,
               iter_.iteration,
               iter_.residual_rms, iter_.correction_rms, iter_.alpha_accepted,
               iter_.linear_solves, shape_.dt_aii);
}

void ImplicitStageSolver::report_outer(const OuterCheck &check) const {
  if (!controls_->report) {
    return;
  }
  std::println(std::cerr,
               "# Newton outer    cycle={} stage={} outer={} inner={} "
               "residual={:.6e} residual_max={:.6e} correction={:.6e}",
               shape_.info.cycle, shape_.info.stage, iter_.outer + 1,
               iter_.iteration,
               check.residual_rms, check.residual_max, check.correction_max);
}

void ImplicitStageSolver::report_reduction(const ImplicitSystem &system,
                                           const int cell) const {
  if (!controls_->report) {
    return;
  }
  std::string_view constraint = "residual";
  if (diagnostics_.jam_kind == JamKind::Feasible) {
    constraint = system.feasible_constraint_name();
  } else if (diagnostics_.jam_kind == JamKind::Stall) {
    constraint = system.stall_constraint_name();
  }
  std::println(std::cerr,
               "# Newton {:<9}cycle={} stage={} cell={} constraint={}",
               system.reduction_name(), shape_.info.cycle, shape_.info.stage,
               cell,
               constraint);
}

// The failed solve named a cell that was already reduced in it, so the
// re-solves end.
void ImplicitStageSolver::report_refused_reduction(
    const ImplicitSystem &system, const int cell) const {
  if (!controls_->report) {
    return;
  }
  std::string_view constraint = "residual";
  if (diagnostics_.jam_kind == JamKind::Feasible) {
    constraint = system.feasible_constraint_name();
  } else if (diagnostics_.jam_kind == JamKind::Stall) {
    constraint = system.stall_constraint_name();
  }
  std::println(std::cerr,
               "# Newton {:<9}cycle={} stage={} cell={} constraint={} "
               "refused=already_reduced",
               system.reduction_name(), shape_.info.cycle, shape_.info.stage,
               cell, constraint);
}

auto ImplicitStageSolver::make_trial_probe(ImplicitSystem &system) const
    -> TrialProbe {
  system.probe_iterate();
  return {.base_rhs = host_copy(views_.residual),
          .residual_scale = host_copy(views_.residual_scale),
          .variable_scale = host_copy(views_.variable_scale)};
}

// One line-search trial: the scaled residual, the error of the linear model,
// and the physical step. line_search supplies the trial norm and the
// acceptance, so the report shows its decision.
void ImplicitStageSolver::report_trial(
    const ImplicitSystem &system, const TrialProbe &probe, const int ls,
    const double alpha, const bool decoded, const double trial_norm,
    const bool accepted) const {
  const int blocks = shape_.blocks;
  const int size = shape_.size;
  const double norm = iter_.residual_rms;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  double model_error = nan;
  double merit_slope = nan;
  double trial_step = nan;

  if (decoded) {
    trial_step = system.trial_step(probe.variable_scale);

    const auto trial_rhs = host_copy(views_.trial_residual);
    double error = 0.0;
    for (int b = 0; b < blocks; ++b) {
      for (int r = 0; r < size; ++r) {
        error += square(
            (trial_rhs(b, r) - (1.0 - alpha) * probe.base_rhs(b, r)) /
            probe.residual_scale(b, r));
      }
    }

    if (norm > 0.0 && alpha > 0.0) {
      model_error = std::sqrt(error / (blocks * size)) / (alpha * norm);
      merit_slope =
          (trial_norm - norm) * (trial_norm + norm) / (alpha * norm * norm);
    }
  }

  const char *result =
      !decoded ? "inadmissible" : (accepted ? "accepted" : "rejected");
  std::println(std::cerr,
               "# Newton trial    cycle={} stage={} outer={} iter={} ls={} "
               "alpha={:.6e} result={} residual={:.6e} residual_trial={:.6e} "
               "model_error={:.6e} merit_slope={:.6e} step={:.6e}",
               shape_.info.cycle, shape_.info.stage, iter_.outer + 1,
               iter_.iteration, ls,
               alpha, result, norm, trial_norm, model_error, merit_slope,
               trial_step);
}

// Check the assembled direction against the residual itself: the linear
// system error and a central difference of the residual along the
// direction.
void ImplicitStageSolver::check_direction(ImplicitSystem &system,
                                          AthelasArray2D<double> direction) {
  const int blocks = shape_.blocks;
  const int size = shape_.size;
  const int nvars = system.vars_per_node();
  const auto &info = shape_.info;
  const int outer = iter_.outer;
  const int iteration = iter_.iteration;

  math::linalg::newton_block_tridiag_matvec(blocks, size, lower0_, diag0_,
                                            upper0_, direction,
                                            views_.trial_residual);

  const auto action = host_copy(views_.trial_residual);
  const auto rhs = host_copy(views_.residual);
  const auto weights = host_copy(views_.residual_scale);
  double linear_error = 0.0;
  double rhs2 = 0.0;

  for (int b = 0; b < blocks; ++b) {
    for (int r = 0; r < size; ++r) {
      linear_error += square((action(b, r) - rhs(b, r)) / weights(b, r));
      rhs2 += square(rhs(b, r) / weights(b, r));
    }
  }

  if (rhs2 == 0.0) {
    return;
  }

  std::println(std::cerr,
               "# Newton linear   cycle={} stage={} outer={} iter={} "
               "error={:.6e}",
               info.cycle, info.stage, outer + 1, iteration,
               std::sqrt(linear_error / rhs2));

  for (double h : {1e-4, 1e-5, 1e-6}) {
    std::array<AthelasArray2D<double>::HostMirror, 2> samples;
    bool valid = true;
    for (int side = 0; side < 2; ++side) {
      const double eps = side == 0 ? h : -h;
      system.perturb_trial(direction, eps);
      if (!system.decode(Iterate::Trial)) {
        valid = false;
        break;
      }

      system.residual(Iterate::Trial, LaggedData::Frozen,
                      views_.trial_residual);
      samples[side] = host_copy(views_.trial_residual);
    }

    if (!valid) {
      std::println(std::cerr,
                   "# Newton jacobian cycle={} stage={} outer={} iter={} "
                   "h={:.1e} status=inadmissible_probe",
                   info.cycle, info.stage, outer + 1, iteration, h);
      continue;
    }

    double error = 0.0;
    double fd2 = 0.0;
    double slope = 0.0;
    double max_error = 0.0;
    int worst_cell = 0;
    int worst_row = 0;
    for (int b = 0; b < blocks; ++b) {
      for (int r = 0; r < size; ++r) {
        const double fd = -(samples[0](b, r) - samples[1](b, r)) / (2 * h);
        const double defect = (fd - action(b, r)) / weights(b, r);
        error += defect * defect;
        fd2 += square(fd / weights(b, r));
        slope += fd * rhs(b, r) / (weights(b, r) * weights(b, r));
        if (std::abs(defect) > max_error) {
          max_error = std::abs(defect);
          worst_cell = b;
          worst_row = r;
        }
      }
    }

    std::println(
        std::cerr,
        "# Newton jacobian cycle={} stage={} outer={} iter={} h={:.1e} "
        "error={:.6e} slope_ratio={:.6e} cell={} node={} row={}",
        info.cycle, info.stage, outer + 1, iteration, h,
        std::sqrt(error / std::max(rhs2, fd2)), slope / rhs2,
        shape_.ib.s + worst_cell, worst_row / nvars, worst_row % nvars);
  }

  // Restore every residual-dependent cache, including face traces, before
  // the ordinary line search.
  system.decode(Iterate::Current);
  system.residual(Iterate::Current, LaggedData::Frozen, views_.residual);
}

} // namespace athelas::implicit
