/**
 * @file timestepper.hpp
 * --------------
 *
 * @brief Primary time marching routine.
 *
 * @details Timestppers for hydro and rad hydro.
 *          Uses explicit for transport terms and implicit for coupling.
 */

#pragma once

#include <string>
#include <unordered_map>
#include <variant>

#include "basic_types.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_types.hpp"
#include "solvers/implicit_stage_solver.hpp"
#include "timestepper/tableau.hpp"

namespace athelas {

class MeshState;
class LimiterSuite;
class PackageManager;
class ProblemIn;
class StageData;
struct IndexRange;
struct TimeStepInfo;

class TimeStepper {

 public:
  explicit TimeStepper(const ProblemIn *pin);

  void initialize_timestepper();

  /**
   * Update fluid solution with SSPRK methods
   **/
  void step(PackageManager *pkgs, MeshState &mesh_state, TimeStepInfo &dt_info,
            LimiterSuite *limiters);

  /**
   * Explicit fluid update with SSPRK methods
   **/
  void update_fluid_explicit(PackageManager *pkgs, MeshState &mesh_state,
                             TimeStepInfo &dt_info, LimiterSuite *limiters);

  /**
   * Update rad hydro solution with an IMEX method
   *
   * Returns Failure if the implicit solve of any stage failed to converge.
   **/
  [[nodiscard]] auto step_imex(PackageManager *pkgs, MeshState &mesh_state,
                               TimeStepInfo &dt_info, LimiterSuite *limiters)
      -> UpdateStatus;

  /**
   * Fully coupled IMEX rad hydro update
   **/
  [[nodiscard]] auto
  update_rad_hydro_imex(PackageManager *pkgs, MeshState &mesh_state,
                        TimeStepInfo &dt_info, LimiterSuite *limiters)
      -> UpdateStatus;

  /**
   * Roll back after a failure.
   **/
  void restore_step_entry_state(PackageManager *pkgs, MeshState &mesh_state);

  [[nodiscard]] auto n_stages() const noexcept -> int;
  [[nodiscard]] static auto nvars_evolved(const ProblemIn *pin) noexcept -> int;

 private:
  void reset_stage_sumvar(AthelasArray3D<double> u0, const IndexRange &ib,
                          const IndexRange &qb, const IndexRange &vb,
                          const char *label);
  void update_stage_mesh(MeshState &mesh_state, int stage,
                         AthelasArray3D<double> evolved);

  // Apply the radiation and fluid bound-enforcing limiters to a stage, then
  // rebuild that stage's mesh from the bounded tau. The fluid limiter keeps
  // each cell's mass-weighted tau average, so the cell widths change only at
  // roundoff, but the node positions inside each cell follow the new tau.
  void enforce_bounds_and_rebuild_mesh(LimiterSuite *limiters,
                                       MeshState &mesh_state,
                                       StageData &stage_data, int stage,
                                       AthelasArray3D<double> evolved);

  // Inner-face radius buffer for mesh reconstruction. The interior grid is
  // recovered from tau; the inner face is the single position degree of freedom
  // tau cannot supply, so it is advanced Lagrangianly by v*(ilo) with the same
  // RK accumulation as the state (one scalar per stage).
  void reset_x_inner_buffer(const Mesh &mesh, int stage);
  void accumulate_x_inner_buffer(MeshState &mesh_state, int sum_stage,
                                 int data_stage, double dt_coef);
  [[nodiscard]] auto x_inner_buffer(int stage) -> double;
  void snapshot_onecopy_fields(const MeshState &mesh_state);
  void restore_onecopy_fields(const MeshState &mesh_state);
  void snapshot_microphysics(const MeshState &mesh_state);
  void restore_microphysics(const MeshState &mesh_state);

  int nvars_evolved_;
  int mSize_;
  int nNodes_;

  // tableaus
  RKIntegrator integrator_;

  // The Newton solve of the packages' implicit systems in an IMEX stage.
  implicit::ImplicitStageSolver stage_solver_;

  int nStages_;
  int tOrder_;

  // Hold stage data
  AthelasArray3D<double> SumVar_U_;
  // State before step_imex applies its entry limiters.
  AthelasArray3D<double> u0_entry_;
  // Post-limiter state used as the base for the current attempt.
  AthelasArray3D<double> u0_buffer_;
  // Previous stage value. It is the initial guess for the implicit variables
  // of a stage, whose predictor U* is an algebraic quantity and not a state.
  AthelasArray3D<double> stage_guess_;

  // A step attempt can modify all OneCopy fields through fill_derived and the
  // limiters. Keep them with the evolved state. This includes
  // derived, composition, EOS-lambda, and timestep-history fields.
  // This is a mess. We need a better way for restoring.
  using OneCopySnapshot =
      std::variant<AthelasArray1D<double>, AthelasArray2D<double>,
                   AthelasArray3D<double>, AthelasArray4D<double>,
                   AthelasArray5D<double>>;
  std::unordered_map<std::string, OneCopySnapshot> onecopy_entry_;

  // CompositionData and IonizationState own mutable arrays outside the field
  // registry. Saha updates these arrays while it evaluates an implicit
  // candidate. A rejected candidate must not seed the retry.
  AthelasArray2D<double> composition_ye_entry_;
  AthelasArray2D<double> composition_abar_entry_;
  AthelasArray2D<double> composition_number_density_entry_;
  AthelasArray2D<double> composition_ne_entry_;
  AthelasArray3D<double> ionization_zbar_entry_;
  AthelasArray2D<double> ionization_free_ye_entry_;
  AthelasArray2D<double> ionization_ybar_entry_;
  AthelasArray2D<double> ionization_e_ion_corr_entry_;
  AthelasArray2D<double> ionization_sigma1_entry_;
  AthelasArray2D<double> ionization_sigma2_entry_;
  AthelasArray2D<double> ionization_sigma3_entry_;
  bool composition_enabled_{false};
  bool ionization_enabled_{false};

  AthelasArray3D<double> interface_entry_;
  Mesh mesh_entry_;

  // Per-stage accumulated inner-face radius for mesh reconstruction.
  AthelasArray1D<double> x_inner_sumvar_;
};

} // namespace athelas
