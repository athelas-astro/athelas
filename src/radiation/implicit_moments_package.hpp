#pragma once

#include <algorithm>
#include <vector>

#include "Kokkos_Macros.hpp"
#include "basic_types.hpp"
#include "bc/boundary_conditions_base.hpp"
#include "geometry/mesh.hpp"
#include "interface/packages_base.hpp"
#include "interface/params.hpp"
#include "interface/state.hpp"
#include "math/linear_algebra.hpp"
#include "pgen/problem_in.hpp"
#include "radiation/newton_failure.hpp"
#include "radiation/rad_utilities.hpp"

namespace athelas::radiation {

namespace detail {
constexpr auto adaptive_inner_rtol(const double current_rtol,
                                   const double outer_residual,
                                   const double forcing_factor,
                                   const double rtol_min, const double rtol_max)
    -> double {
  const double requested =
      std::clamp(forcing_factor * outer_residual, rtol_min, rtol_max);
  return std::min(current_rtol, requested);
}

// Columns of the face traces TransportFaceScratch::u_f_l and u_f_r.
namespace face_var {
inline constexpr int specific_volume = 0;
inline constexpr int rad_energy = 1; // specific Er
inline constexpr int rad_flux = 2; // specific Fr
inline constexpr int velocity = 3;
inline constexpr int nvars = 4;
} // namespace face_var

// A cell is P0 while its "radiation_p0" flag, the number of implicit stages
// that remain, is positive.
KOKKOS_INLINE_FUNCTION
constexpr auto is_p0(const double flag) -> bool { return flag > 0.0; }
} // namespace detail

struct SolveContext;
struct OuterCheck;
struct TrialProbe;

using bc::BoundaryConditions;

// Scratch views of the implicit transport solver, grouped by purpose. All are
// allocated once in the package constructor and reused across calls.

// Face states (filled by evaluate_residual) and the per-face flux Jacobian
// blocks used by the matrix-build kernel.
struct TransportFaceScratch {
  // Face traces, (face, detail::face_var). The velocity trace is only needed
  // by the hybrid operator, whose comoving flux F_0 = F - (E + P) v uses the
  // fluid velocity rather than the mesh velocity vstar.
  AthelasArray2D<double> u_f_l; // left  side at face i
  AthelasArray2D<double> u_f_r; // right side at face i
  AthelasArray2D<double> flux_num; // numerical fluxes at faces
  // Numerical flux derivatives per face: A_left = dF_hat/dU_L (left state) and
  // A_right = dF_hat/dU_R (right state). Rows and columns are in
  // detail::newton_var order: rows (Er, Fr), columns (Er, Fr, v).
  AthelasArray3D<double> A_left;
  AthelasArray3D<double> A_right;
};

// Coefficients of the hybrid M1-SIPG radiation-energy operator. Only
// populated when radiation.model = "m1_sipg". It is a function of the density
// and the frozen Rosseland opacity. The implicit solve rebuilds it when the
// frozen opacities change (each outer sweep), and the Newton linearization
// treats it as constant.
//
// The face quantities are computed once per face and consumed with equal and
// opposite signs by the two adjacent elements. That, and not any symmetry of
// the assembly, is what makes the operator exactly conservative.
struct SipgScratch {
  // Per element.
  AthelasArray1D<double> tau_cell; // resolution optical depth tau_K
  AthelasArray1D<double> theta_cell; // thick weight theta_K = theta(tau_K)
  AthelasArray2D<double> k_node; // K = theta D at volume nodes: (cell, node)
  // Bare diffusion coefficient D (no theta) at the cell's own two face
  // traces: (cell, 0 = left | 1 = right). The face terms weight this by the
  // shared theta_f rather than by each cell's own theta, so that a
  // thick-thin face switches the diffusive branch off on both sides at once.
  AthelasArray2D<double> d_face;
  // 1 / (dr/deta) at the volume nodes and the two face traces: (cell, point),
  // with point 0 the left face, 1..nq the nodes, and nq + 1 the right face.
  // The SIPG gradients use it in place of 1 / dr. The nodes sit at fixed mass
  // (Mesh::reconstruct_mesh), so the cell map r(eta) is not affine once the
  // density varies inside a cell: the volume coordinate
  // X(eta) = X_L + int mu tau deta, with dX/dr = sqrt(g), gives
  // dr/deta = mu tau / sqrt(g).
  AthelasArray2D<double> inv_jacobian;

  // Per face. Index i is the face between cells i-1 (L) and i (R).
  //
  // The SIPG face terms (wk_l, wk_r, eta, jump, avg) are zero at the two
  // physical faces, where the diffusive branch has no second side.
  //
  // theta_blend weights the hyperbolic energy-flux blend. On interior faces it
  // is theta_f = theta(harmonic mean of tau_L, tau_R), the same weight the face
  // conductivities use. At a physical InteriorFlux face it is the adjacent
  // cell's theta_K, so the boundary fades F_0 by the same weight as that
  // cell's volume term. Elsewhere at a physical face it is zero.
  AthelasArray1D<double> theta_blend; // hyperbolic blend weight
  AthelasArray1D<double> jump; // [[E]] = E^L - E^R (volumetric)
  AthelasArray1D<double> avg; // {K dE/dr}_omega, resistance weighted
  AthelasArray1D<double> wk_l; // omega_L K_L
  AthelasArray1D<double> wk_r; // omega_R K_R
  AthelasArray1D<double> eta; // interior penalty coefficient eta_f
};

// Block-tridiagonal Newton system and Thomas-solver workspace.
struct BlockTridiagSolver {
  AthelasArray3D<double> mat_diag;
  AthelasArray3D<double> mat_upper;
  AthelasArray3D<double> mat_lower;
  AthelasArray2D<double> b; // rhs / Newton step delta after solve
  AthelasArray3D<double> W; // Thomas scratch
  AthelasArray2D<double> Y;
  AthelasArray2D<double> Bi_lu;
  math::linalg::PivotStore piv;
  AthelasArray1D<int> factor_info;
  AthelasArray1D<double> min_relative_pivot;
  AthelasArray2D<double> row_scale;
  AthelasArray2D<double> col_scale;

  // Copy of the assembled Jacobian for the newton.check_jacobian diagnostic,
  // taken immediately before the Thomas solve consumes it. Allocated on
  // first use.
  AthelasArray3D<double> mat_diag0;
  AthelasArray3D<double> mat_upper0;
  AthelasArray3D<double> mat_lower0;
};

// Controls of the implicit solve, read once from the input deck.
struct SolverControls {
  double floor = 0.0; // specific radiation energy floor
  double fmax = 0.0; // flux factor maximum
  bool thick_flux_limiter = false;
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
  // Order reduction: the largest number of re-solves of one implicit stage,
  // and the number of implicit stages that a flagged cell stays P0.
  int p0_max_resolves = 0;
  int p0_lifetime = 0;
};

// Frozen constitutive input of the residual and Jacobian. All point arrays
// include both face traces. state and temperature are the Jacobian iterate.
struct FrozenRadiationPhysics {
  AthelasArray2D<double> planck, rosseland;
  // Optional opacity (cm^2 / g) of the thick-limit flux limiter. It is added
  // to kappa_R in the radiation-matter sources only: the momentum exchange
  // and the work of the radiation force in the energy source. SIPG and theta
  // keep the true Rosseland mean.
  AthelasArray2D<double> limiter_opacity;
  AthelasArray3D<double> state;
  AthelasArray2D<double> temperature;
};

// What located the P0 candidate cell of a failed implicit solve.
enum class JamKind { Energy, Cone, Residual };

struct SolveDiagnostics {
  // Cell whose control set a collapsed feasible step (< 1e-3) on the last
  // Newton iteration, or -1. After a stall with no such cell, the cell with
  // a radiation point on the flux cone. Otherwise, after a stall or the
  // outer limit, the cell with the largest scaled residual. Any other
  // failure leaves -1: it names no P0 candidate.
  int jam_cell = -1;
  JamKind jam_kind = JamKind::Energy;
};

// Device copies for SharedFieldRollback (implicit_moments_solver.cpp). They
// persist across implicit solves, so an implicit solve does not allocate
// them.
struct RollbackBuffers {
  std::vector<AthelasArray1D<double>> rank1;
  std::vector<AthelasArray2D<double>> rank2;
  std::vector<AthelasArray3D<double>> rank3;
};

struct SolveScratch {
  SolveScratch() = default;
  // Allocate the views for nx interior cells with nq nodes. flux_limiter:
  // allocate the thick flux limiter data. ionization: allocate the coupled
  // temperature/Saha data.
  SolveScratch(int nx, int nq, bool flux_limiter, bool ionization);

  SolveDiagnostics diagnostics;
  RollbackBuffers rollback;
  AthelasArray3D<double> state, trial;
  // Mesh velocity at the volume nodes, (cell, node). Frozen in each inner
  // solve and refreshed with the face velocity (refresh_frame_velocity).
  AthelasArray2D<double> node_velocity;
  // Per node/control: q, h, Pi, H. Pi and H remain nodal.
  AthelasArray3D<double> coordinates, trial_coordinates;
  AthelasArray1D<double> energy_scale;
  // max_q (|E| + |Er|) of each cell at the initial guess: the energy
  // reference of the variable scales.
  AthelasArray1D<double> cell_energy;
  AthelasArray2D<double> temperature, trial_temperature;
  AthelasArray2D<double> residual, trial_residual;
  AthelasArray2D<double> variable_scale, residual_scale, correction;
  AthelasArray3D<double> coordinate_jacobian;
  FrozenRadiationPhysics frozen, raw;
  // The "radiation_p0" field, (cell, 0): the cells whose implicit variables
  // are P0. This is an a posteriori order reduction for a cell where the P1
  // implicit system has no admissible root (an unresolved front). The value
  // is the remaining number of implicit stages; P0 applies while it is
  // positive. update_implicit sets this handle. The field is OneCopy, so a
  // checkpoint keeps the flags and a rejected step restores them.
  AthelasArray2D<double> p0_radiation;
  // The specific volume of a P0 cell before the implicit solve.
  AthelasArray2D<double> p0_volume;
  // d sie / dT of the coupled temperature/Saha map at each point (both face
  // traces), and the temperature of each value. The inner Newton Jacobian
  // uses it. Reset at the start of each implicit solve.
  AthelasArray2D<double> coupled_cv, coupled_cv_temperature;
  // EOS data (eos::EOSLambda per point, both face traces) at the last
  // decoded or refreshed state. refresh_raw_constitutive writes it, and with
  // ionization decode_state also writes it. The residual and the Jacobian
  // read it, so evaluate them only at the state that wrote it last. It is
  // not frozen data: with ionization the inner Newton solve includes the
  // temperature/Saha state.
  AthelasArray3D<double> eos_lambda;
  // (tau, v, e) at the nodes of the candidate of the last Saha solve in
  // this implicit solve. A refresh of the same candidate skips the solve.
  // The cache is active only inside an implicit solve.
  AthelasArray3D<double> saha_candidate;
  bool saha_cache_active = false;
  bool saha_candidate_valid = false;
};

/**
 * @brief Implicit radiation moments.
 *
 * Solves the gray radiation moments (E, F) implicitly: transport and the
 * radiation-matter exchange together, one nonlinear system per implicit
 * ESDIRK stage. The fluid velocity and total energy are unknowns of the same
 * system, through the total momentum and total energy rows, so the exchange
 * conserves both. radiation.model selects the transport operator: "m1" (the
 * M1 closure with an LLF flux) or "m1_sipg" (the hybrid M1-SIPG operator, which
 * fades the M1 nonequilibrium flux in optically thick cells and supplies the
 * diffusion limit with an SIPG operator).
 *
 * The solve is an outer Picard iteration on the constitutive data
 * (opacities, flux limiter, frame velocity) around an inner Newton solve in
 * Bernstein coordinates (implicit_moments_solver.cpp,
 * implicit_moments_outer.cpp). A cell where the stage has no admissible root
 * is reduced to P0 and the stage is solved again (update_implicit).
 */
class ImplicitRadiationMomentsPackage {
 public:
  ImplicitRadiationMomentsPackage(const ProblemIn * /*pin*/, int n_stages,
                                  int nq, BoundaryConditions *bcs, int nx,
                                  bool active = true);

  // Solve the implicit system of this stage in total energy/momentum and
  // Bernstein coordinates.
  // Each inner solve freezes the opacities and the flux limiter. With
  // ionization it solves the temperature/Saha state at every decoded state.
  // Outer acceptance uses the complete residual with raw constitutive data.
  [[nodiscard]] auto update_implicit(StageData &stage_data,
                                     AthelasArray3D<double> ustar,
                                     const TimeStepInfo &dt_info)
      -> UpdateStatus;

  // Compute the implicit-transport residual out = -R(U), where
  // R = M (U - U*) - dt_aii * (T(U) + S(U)), T is the DG transport operator
  // (volume + surface), and S are the sources. U is the compact solver state
  // (detail::state_var columns), U* the predictor (evolved-field columns),
  // and temperature the gas temperature of U at scratch_.eos_lambda. Rows per
  // node are in detail::newton_var order: radiation energy, radiation flux,
  // total momentum, total energy. The caller computes the SIPG coefficients
  // from the frozen Rosseland opacity.
  // Side effect: refills faces_ (u_f_l, u_f_r, flux_num) from U after
  // refreshing copy-only halo cells.
  void evaluate_residual(AthelasArray2D<double> out,
                         AthelasArray3D<double> state,
                         AthelasArray3D<double> predictor,
                         const StageData &stage_data, double dt_aii,
                         AthelasArray2D<double> temperature,
                         FrozenRadiationPhysics frozen);

  void apply_delta(AthelasArray3D<double> lhs,
                   const TimeStepInfo &dt_info) const;

  void zero_delta() const noexcept;

  // Evaluate the known implicit RHS G(U^n) for an ESDIRK tableau that uses
  // its explicit first stage in later implicit rows. This is not a nonlinear
  // solve because U^(0) = U^n is already known.
  void initialize_stage_zero_rhs(StageData &stage_data,
                                 AthelasArray3D<double> state);

  // Side effect: stores the current radiation state as the history for the
  // next call. The driver calls it once per cycle.
  [[nodiscard]] auto min_timestep(const StageData &stage_data,
                                  const TimeStepInfo &dt_info) const -> double;

  [[nodiscard]] auto restart_scalars() const -> PackageRestartScalars;
  void load_restart_scalars(const PackageRestartScalars &scalars);

  [[nodiscard]] auto name() const noexcept -> std::string_view;

  [[nodiscard]] auto is_active() const noexcept -> bool;

  void fill_derived(StageData &stage_data, const TimeStepInfo &dt_info) const;

  void set_active(bool active);

  [[nodiscard]] static constexpr auto num_vars() noexcept -> int {
    return NUM_VARS_;
  }

 private:
  // Fill sipg_.* for the current solver state. Frozen across the Newton
  // loop: every coefficient depends only on the density and the frozen
  // Rosseland opacity.
  void compute_sipg_coefficients(const StageData &stage_data,
                                 AthelasArray2D<double> frozen_rosseland);

  // Replace the specific volume of each P0 cell in the evolved field with its
  // cell average, and keep the nodal values. See implicit_moments_solver.cpp.
  void project_p0_volume(StageData &stage);
  // Restore the nodal specific volume that project_p0_volume kept.
  void restore_p0_volume(StageData &stage);
  // Recompute the coupled temperature/Saha state for one residual candidate,
  // and the coupled cv in scratch_.coupled_cv. The evolved field is only
  // temporary storage for the existing Saha solver; restore it before
  // returning. The constitutive fields remain at the candidate state so
  // residual evaluation and Jacobian assembly use the same local equilibrium
  // map. A candidate equal to the last one solved in this implicit solve is
  // not solved again. Return false when the Saha solve fails at a point: the
  // candidate is outside the domain of the coupled solve.
  [[nodiscard]] auto
  compute_candidate_saha_state(AthelasArray3D<double> candidate,
                               StageData &stage_data) -> bool;

  // Assemble dR/dU at frozen.state into solver_.mat_diag/upper/lower, in
  // physical columns (Er, Fr, v, specific total fluid energy) per node and
  // with the total-momentum and total-energy rows. The caller zeroes the
  // matrices and evaluates the residual first, which fills the face traces in
  // faces_ that this reads.
  void assemble_jacobian(const StageData &stage_data, double dt_aii,
                         FrozenRadiationPhysics frozen);

  auto solve_implicit(StageData &stage_data, AthelasArray3D<double> predictor,
                      const TimeStepInfo &dt_info) -> UpdateStatus;
  // Steps of the implicit solve: the inner Newton solve
  // (implicit_moments_solver.cpp), the outer constitutive iteration
  // (implicit_moments_outer.cpp) and the diagnostics
  // (implicit_moments_solver_report.cpp). They share a SolveContext.
  auto initial_guess(SolveContext &ctx) -> bool;
  void set_initial_coordinates(const SolveContext &ctx);
  void set_variable_scales(const SolveContext &ctx);
  void set_p0_guess(const SolveContext &ctx);
  void classify_jam(const SolveContext &ctx, NewtonFailure reason);
  void assemble_physical_jacobian(const SolveContext &ctx,
                                  FrozenRadiationPhysics physics);
  auto decode_state(SolveContext &ctx, AthelasArray3D<double> coordinates,
                    AthelasArray3D<double> state,
                    AthelasArray2D<double> temperature) -> bool;
  void solver_residual(SolveContext &ctx, AthelasArray2D<double> out,
                       AthelasArray3D<double> state,
                       AthelasArray2D<double> temperature,
                       FrozenRadiationPhysics physics);
  void p0_residual_rows(const SolveContext &ctx, AthelasArray2D<double> out,
                        AthelasArray3D<double> state) const;
  void p0_jacobian_rows(const SolveContext &ctx) const;
  void residual_scales(const SolveContext &ctx);
  [[nodiscard]] auto inner_solve(SolveContext &ctx) -> SolveResult;
  [[nodiscard]] auto newton_direction(SolveContext &ctx) -> SolveResult;
  [[nodiscard]] auto solve_correction(SolveContext &ctx,
                                      AthelasArray2D<double> rhs)
      -> SolveResult;
  auto line_search(SolveContext &ctx, bool within_tolerance) -> bool;
  [[nodiscard]] auto locate_cone_jam(const SolveContext &ctx) const -> int;
  [[nodiscard]] auto locate_residual_jam(const SolveContext &ctx,
                                         AthelasArray2D<double> residual) const
      -> int;
  // Solve the coupled temperature/Saha state at a decoded trial state and
  // freeze its EOS lambda for the inner residual.
  auto solve_trial_ionization(SolveContext &ctx, AthelasArray3D<double> state)
      -> bool;
  // Set the frame (face and node) velocity of the stage from the velocity of
  // scratch_.state. Return true when it changed.
  auto refresh_frame_velocity(const StageData &stage) -> bool;
  [[nodiscard]] auto check_outer_residual(SolveContext &ctx, OuterCheck &check)
      -> SolveResult;
  [[nodiscard]] auto outer_correction(SolveContext &ctx, OuterCheck &check)
      -> SolveResult;
  void commit_stage(SolveContext &ctx);
  void check_direction(SolveContext &ctx, AthelasArray2D<double> direction);
  auto make_trial_probe(const SolveContext &ctx) const -> TrialProbe;
  void report_failure(const SolveContext &ctx, NewtonFailure reason) const;
  void report_inner(const SolveContext &ctx) const;
  void report_trial(const SolveContext &ctx, const TrialProbe &probe, int ls,
                    double alpha, bool decoded, double trial_norm,
                    bool accepted) const;
  void report_outer(const SolveContext &ctx, const OuterCheck &check) const;
  // Freeze the constitutive data and transport coefficients at U (evolved
  // column order); scratch_.state and scratch_.temperature hold U.
  auto freeze_constitutive_at(StageData &stage_data, AthelasArray3D<double> U)
      -> bool;
  // Refresh the raw constitutive data at scratch_.state. flux_limiter: also
  // evaluate the thick flux limiter (once per implicit solve).
  bool refresh_raw_constitutive(StageData &stage_data,
                                bool flux_limiter = false);
  // Freeze the raw constitutive data of the last refresh (a copy).
  void freeze_raw_constitutive();
  void transform_jacobian(const StageData &stage_data);
  SolveScratch scratch_;

  bool active_;
  bool spherical_;
  bool hybrid_; // radiation.model = "m1_sipg"

  BoundaryConditions *bcs_;

  // Grouped scratch (see struct definitions above).
  TransportFaceScratch faces_;
  SipgScratch sipg_;
  BlockTridiagSolver solver_;
  // The caller's evolved (v, e, E, F) while compute_candidate_saha_state
  // copies a candidate there for the Saha solve.
  AthelasArray3D<double> saha_entry_;
  mutable bool dt_cache_initialized_ = false;

  // Implicit rates, (stage, cell, node, var). var 0..3 are the specific
  // rates of the velocity, the specific total fluid energy, Er and Fr: the
  // evolved columns 1..4 (see apply_delta).
  AthelasArray4D<double> delta_;

  SolverControls controls_;

  // package params
  Params params_;

  // constants
  static constexpr int NUM_VARS_ = 4;
};
} // namespace athelas::radiation
