#pragma once

/**
 * @file implicit_system.hpp
 * @brief The interface between the implicit stage solver and a package that
 * contributes an implicit system.
 *
 * The stage solver owns the Newton iteration, the block-tridiagonal linear
 * solve, the line search, the outer iteration on lagged data, the
 * order-reduction re-solves, and the diagnostics. A system owns the
 * physics: its unknowns and Newton coordinates, the residual and the
 * Jacobian, its admissible set, its lagged constitutive data, and its order
 * reduction.
 *
 * The unknowns of the stage are blocks of block_size = vars_per_node * nq rows,
 * one block per interior cell: block b is cell ib.s + b. Row q * vars_per_node
 * + k is variable k of node q.
 */

#include <expected>
#include <string_view>

#include "basic_types.hpp"
#include "interface/state.hpp"
#include "kokkos_types.hpp"
#include "solvers/field_rollback.hpp"
#include "solvers/newton_failure.hpp"

namespace athelas::implicit {

/**
 * @brief Controls of the Newton solve of an implicit stage.
 */
struct NewtonControls {
  bool report = false;
  bool check_jacobian = false;
  int max_inner = 0;
  int max_outer = 0;
  int max_line_search = 0;
  double armijo = 0.0;
  double fraction_to_boundary = 0.0;
  double step_tol = 0.0;
  double inner_atol = 0.0;
  double outer_tol = 0.0; // outer atol + rtol
  double rtol_min = 0.0;
  double rtol_max = 0.0;
  double forcing_factor = 0.0;
  // The largest number of order-reduction re-solves of one implicit stage.
  int max_reduction_resolves = 0;
};

/**
 * @brief Views of the solver workspace that a system reads and writes.
 *
 * Kokkos views are handles: a copy refers to the same storage.
 */
struct NewtonViews {
  /// Jacobian blocks dR/dU in physical columns, then in Newton coordinates.
  /// diag(b) couples row block b to column block b, upper(b) to column block
  /// b + 1, and lower(b) (row block b + 1) to column block b.
  AthelasArray3D<double> diag, upper, lower;

  /// -R at the current iterate and at the trial (or the outer check).
  AthelasArray2D<double> residual, trial_residual;

  /// The scales of the Newton variables and of the residual rows.
  AthelasArray2D<double> variable_scale, residual_scale;

  /// The predicted physical correction dU = (dU/dz) dz.
  AthelasArray2D<double> correction;

  /// dU/dz of each block.
  AthelasArray3D<double> coordinate_jacobian;
};

/// The iterate a hook acts on.
enum class Iterate { Current, Trial };

/// The constitutive data of a residual or a Jacobian: the data frozen for the
/// inner solve, or the raw data at the current iterate.
enum class LaggedData { Frozen, Raw };

/// The largest admissible step along a Newton direction, and the cell that
/// limits it (-1 when no cell limits it below one).
struct FeasibleStep {
  double alpha = 1.0;
  int cell = -1;
};

/// The result of the outer refresh of the lagged data.
struct LaggedRefresh {
  /// Lagged data at the current iterate differs from the frozen data.
  bool stale = false;
  /// The refresh changed lagged data whose effect the scaled residual cannot
  /// detect, for example a mesh velocity whose lag is small per step but
  /// accumulates over steps. Accept the stage only after an inner solve that
  /// used the refreshed data.
  bool residual_blind_change = false;
};

/**
 * @brief A package's implicit system of one stage.
 *
 * The stage solver calls the hooks in this order:
 *   - begin_stage, then age_reductions;
 *   - for each solve: apply_reductions, begin_solve, initial_guess, sweeps of
 *     {prepare_sweep, the inner Newton iteration, refresh_lagged,
 *     freeze_lagged}, commit on success, end_solve, and undo_reductions;
 *   - after a failed solve that names a cell: reduce_cell, then the next
 *     solve.
 */
class ImplicitSystem {
 public:
  ImplicitSystem() = default;
  ImplicitSystem(const ImplicitSystem &) = default;
  ImplicitSystem(ImplicitSystem &&) = default;
  auto operator=(const ImplicitSystem &) -> ImplicitSystem & = default;
  auto operator=(ImplicitSystem &&) -> ImplicitSystem & = default;
  virtual ~ImplicitSystem() = default;

  [[nodiscard]] virtual auto newton_controls() const
      -> const NewtonControls & = 0;
  /// Unknowns per node.
  [[nodiscard]] virtual auto vars_per_node() const -> int = 0;

  /// @name Stage
  /// @{
  /// Start the solve of a stage. predictor is U*; the system writes the stage
  /// value there in commit. views stay valid until the stage ends.
  virtual void begin_stage(StageData &stage, AthelasArray3D<double> predictor,
                           const TimeStepInfo &info,
                           const NewtonViews &views) = 0;
  /// Commit the accepted solution as the stage value.
  virtual void commit() = 0;
  /// @}

  /// @name Order reduction
  /// A cell where the stage has no admissible root can be solved again at a
  /// lower order.
  /// @{
  /// The name of the reduction in the report.
  [[nodiscard]] virtual auto reduction_name() const -> std::string_view = 0;
  /// Once per stage: advance the age of the reductions.
  virtual void age_reductions() = 0;
  /// Before and after each solve: apply and undo the reduced cells' changes
  /// to the stage data.
  virtual void apply_reductions() = 0;
  virtual void undo_reductions() = 0;
  /// Reduce the cell. Return false when it was reduced already: then a
  /// re-solve would repeat the same failure.
  virtual auto reduce_cell(int cell) -> bool = 0;
  /// @}

  /// @name Solve
  /// @{
  /// Start one solve: save the shared arrays it may write.
  virtual void begin_solve(FieldRollback &rollback) = 0;
  /// End one solve (success or failure).
  virtual void end_solve() = 0;
  /// Set the current iterate, its coordinates, the variable scales and the
  /// lagged data. Return false when the guess is not admissible.
  virtual auto initial_guess() -> bool = 0;
  /// Before an inner solve. data_current: the lagged-data coefficients
  /// already match the frozen data.
  virtual void prepare_sweep(bool data_current) = 0;
  /// Decode the coordinates of the iterate to its physical state. Return
  /// false when a point is not admissible.
  virtual auto decode(Iterate iterate) -> bool = 0;
  /// Write -R at the decoded iterate.
  virtual void residual(Iterate iterate, LaggedData data,
                        AthelasArray2D<double> out) = 0;
  /// Assemble dR/dU at the current iterate into the zeroed diag, upper and
  /// lower blocks, in physical columns.
  virtual void assemble_jacobian(LaggedData data) = 0;
  /// Fill coordinate_jacobian (dU/dz) at the current coordinates.
  virtual void fill_coordinate_jacobian() = 0;
  /// Set residual_scale from the physical Jacobian and the variable scales.
  virtual void set_residual_scales() = 0;
  /// Convert correction to the measure of variable_scale.
  virtual void measure_correction() = 0;
  /// The largest step along direction that keeps the fraction of the
  /// distance to the admissible boundary.
  [[nodiscard]] virtual auto feasible_step(AthelasArray2D<double> direction,
                                           double fraction) const
      -> FeasibleStep = 0;
  /// Set the trial coordinates at step alpha along direction.
  virtual void set_trial(AthelasArray2D<double> direction, double alpha) = 0;
  /// Set the trial coordinates z + eps direction (the Jacobian check).
  virtual void perturb_trial(AthelasArray2D<double> direction,
                             double eps) = 0;
  /// Make the trial the current iterate.
  virtual void accept_trial() = 0;
  /// Refresh the lagged data at the current iterate and write the residual
  /// with that data to trial_residual.
  [[nodiscard]] virtual auto refresh_lagged()
      -> std::expected<LaggedRefresh, NewtonFailure> = 0;
  /// Freeze the data of the last refresh for the next inner solve.
  virtual void freeze_lagged() = 0;
  /// @}

  /// @name Diagnostics
  /// @{
  /// The name of the constraint that feasible_step enforces.
  [[nodiscard]] virtual auto feasible_constraint_name() const
      -> std::string_view = 0;
  /// The name of the constraint that stall_cell locates.
  [[nodiscard]] virtual auto stall_constraint_name() const
      -> std::string_view = 0;
  /// After a stalled inner solve with no collapsed feasible step: the cell
  /// at a system-specific obstacle, or -1.
  [[nodiscard]] virtual auto stall_cell() const -> int = 0;
  /// Report support: keep a host copy of the current iterate, and measure the
  /// trial step from it in the variable scales.
  virtual void probe_iterate() = 0;
  [[nodiscard]] virtual auto
  trial_step(const AthelasArray2D<double>::HostMirror &variable_scale) const
      -> double = 0;
  /// @}
};

} // namespace athelas::implicit
