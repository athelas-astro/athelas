#pragma once

/**
 * @file implicit_stage_solver.hpp
 * @brief The Newton solve of an implicit stage.
 */

#include <algorithm>
#include <limits>
#include <vector>

#include "basic_types.hpp"
#include "interface/state.hpp"
#include "kokkos_types.hpp"
#include "math/linear_algebra.hpp"
#include "solvers/field_rollback.hpp"
#include "solvers/implicit_system.hpp"

namespace athelas::implicit {

/// The largest block (unknowns per cell) that the solve supports. It sizes
/// the per-row stack arrays of the block products.
inline constexpr int max_block_size = 32;

/**
 * @brief The inner relative tolerance of the next inner solve: forcing_factor
 * times the outer residual, in [rtol_min, rtol_max], and not above the
 * current tolerance.
 */
constexpr auto adaptive_inner_rtol(const double current_rtol,
                                   const double outer_residual,
                                   const double forcing_factor,
                                   const double rtol_min, const double rtol_max)
    -> double {
  const double requested =
      std::clamp(forcing_factor * outer_residual, rtol_min, rtol_max);
  return std::min(current_rtol, requested);
}

/// What located the order-reduction cell of a failed solve.
enum class JamKind { Feasible, Stall, Residual };

struct SolveDiagnostics {
  /// Cell whose constraint set a collapsed feasible step (< 1e-3) on the last
  /// Newton iteration, or -1. After a stall with no such cell, the system's
  /// stall cell. Otherwise, after a stall or the outer limit, the cell with
  /// the largest scaled residual. Any other failure leaves -1: it names no
  /// cell.
  int jam_cell = -1;
  JamKind jam_kind = JamKind::Feasible;
};

/**
 * @brief The shape of the stage. Fixed for one stage.
 */
struct StageShape {
  TimeStepInfo info;
  IndexRange ib;
  int nq = 0;
  int blocks = 0;
  int size = 0;
  double dt_aii = 0.0; ///< a_ii dt of the stage.
};

/**
 * @brief Iteration state of one solve of a stage. Each solve starts from the
 * defaults.
 */
struct NewtonIteration {
  int outer = 0; ///< Outer (lagged data) sweep.
  int iteration = 0; ///< Inner Newton iteration.
  double rtol = 0.0; ///< Current inner relative tolerance.
  double residual_rms = 0.0; ///< Scaled RMS residual at the current iterate.
  /// Scaled RMS and max norms of the last predicted physical correction.
  double correction_rms = std::numeric_limits<double>::infinity();
  double correction_max = std::numeric_limits<double>::infinity();
  double alpha_accepted = 0.0; ///< Step length of the last accepted line.
  /// The direction and correction hold the Newton direction at the current
  /// coordinates for the frozen data. The next inner solve uses it as its
  /// first direction.
  bool direction_ready = false;
  /// The direction and correction hold the Newton direction at the current
  /// iterate for the frozen data. An accepted line step clears it.
  bool correction_current = false;
  bool scales_initialized = false; ///< The residual scales are set.
  int linear_solves = 0; ///< Block solves in this solve.
};

/**
 * @brief The outer convergence check of an inner-converged candidate.
 */
struct OuterCheck {
  double residual_max = 0.0; ///< The acceptance test.
  double residual_rms = 0.0; ///< Sets the next inner forcing.
  /// The scaled max norm of the Newton correction at the candidate. Set only
  /// when outer_correction runs (for the report).
  double correction_max = 0.0;
  /// The lagged data at the candidate differs from the frozen data.
  bool stale = false;
  /// The refresh changed lagged data that the residual cannot see.
  bool residual_blind_change = false;
};

/**
 * @brief Host copies of the line-search base state. Only the trial report
 * uses them.
 */
struct TrialProbe {
  AthelasArray2D<double>::HostMirror base_rhs;
  AthelasArray2D<double>::HostMirror residual_scale;
  AthelasArray2D<double>::HostMirror variable_scale;
};

/**
 * @brief The Newton solve of the implicit systems of a stage.
 *
 * The solve is an outer fixed-point iteration on the systems' lagged data
 * around an inner Newton solve at frozen data, with a feasible-step Armijo
 * line search and a block-tridiagonal linear solve. A cell where the stage
 * has no admissible root is reduced by its system and the stage is solved
 * again. The controls come from the system.
 */
class ImplicitStageSolver {
 public:
  /**
   * @brief Solve the implicit stage of the systems. At most one system is
   * supported.
   */
  [[nodiscard]] auto solve(const std::vector<ImplicitSystem *> &systems,
                           StageData &stage, AthelasArray3D<double> predictor,
                           const TimeStepInfo &info) -> UpdateStatus;

 private:
  void allocate(int blocks, int size);
  [[nodiscard]] auto solve_with_reductions(ImplicitSystem &system)
      -> UpdateStatus;
  [[nodiscard]] auto solve_once(ImplicitSystem &system) -> UpdateStatus;
  [[nodiscard]] auto inner_solve(ImplicitSystem &system) -> SolveResult;
  [[nodiscard]] auto newton_direction(ImplicitSystem &system) -> SolveResult;
  void assemble_jacobian(ImplicitSystem &system, LaggedData data);
  void transform_jacobian(ImplicitSystem &system);
  [[nodiscard]] auto solve_correction(ImplicitSystem &system,
                                      AthelasArray2D<double> rhs)
      -> SolveResult;
  [[nodiscard]] auto line_search(ImplicitSystem &system, bool within_tolerance)
      -> bool;
  [[nodiscard]] auto check_outer_residual(ImplicitSystem &system,
                                          OuterCheck &check) -> SolveResult;
  [[nodiscard]] auto outer_correction(ImplicitSystem &system,
                                      OuterCheck &check) -> SolveResult;
  void classify_jam(ImplicitSystem &system, NewtonFailure reason);
  [[nodiscard]] auto locate_residual_jam(AthelasArray2D<double> residual) const
      -> int;
  void check_direction(ImplicitSystem &system,
                       AthelasArray2D<double> direction);
  [[nodiscard]] auto make_trial_probe(ImplicitSystem &system) const
      -> TrialProbe;
  void report_failure(NewtonFailure reason) const;
  void report_inner() const;
  void report_outer(const OuterCheck &check) const;
  void report_trial(const ImplicitSystem &system, const TrialProbe &probe,
                    int ls, double alpha, bool decoded, double trial_norm,
                    bool accepted) const;
  void report_reduction(const ImplicitSystem &system, int cell) const;
  void report_refused_reduction(const ImplicitSystem &system, int cell) const;

  const NewtonControls *controls_ = nullptr;
  StageShape shape_;
  NewtonIteration iter_;
  SolveDiagnostics diagnostics_;
  RollbackBuffers rollback_;

  NewtonViews views_;
  /// The right-hand side, then the Newton direction after a solve.
  AthelasArray2D<double> b_;
  /// Block-Thomas workspace.
  AthelasArray3D<double> W_;
  AthelasArray2D<double> Y_;
  AthelasArray2D<double> Bi_lu_;
  math::linalg::PivotStore piv_;
  AthelasArray1D<int> factor_info_;
  AthelasArray1D<double> min_relative_pivot_;
  AthelasArray2D<double> row_scale_;
  AthelasArray2D<double> col_scale_;
  /// Copy of the assembled Jacobian for the Jacobian check, taken
  /// immediately before the Thomas solve consumes it. Allocated on first use.
  AthelasArray3D<double> diag0_, upper0_, lower0_;
};

} // namespace athelas::implicit
