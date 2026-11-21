#pragma once

/**
 * @file implicit_moments_solver.hpp
 * @brief Solve state shared by implicit_moments_solver.cpp,
 * implicit_moments_outer.cpp, implicit_moments_solver_report.cpp and
 * radiation_operator.cpp. Do not include it outside the package.
 */

#include <limits>

#include "basic_types.hpp"
#include "eos/eos.hpp"
#include "interface/state.hpp"
#include "kokkos_types.hpp"

namespace athelas::radiation {

namespace detail {
/**
 * @brief Columns of the solver state arrays (scratch_.state, scratch_.trial
 * and the operator's U).
 *
 * The solver keeps a compact copy of the evolved variables it needs.
 * SolveContext::indices maps each column to its evolved-field column.
 */
namespace state_var {
inline constexpr int specific_volume = 0;
inline constexpr int velocity = 1;
inline constexpr int total_energy = 2; // specific total fluid energy
inline constexpr int rad_energy = 3;
inline constexpr int rad_flux = 4;
inline constexpr int nvars = 5;
} // namespace state_var

/// The largest number of nodes per cell that the solve supports. It sizes the
/// per-cell stack arrays of the kernels.
inline constexpr int max_nodes = 8;

/// The evolved-field column of each state_var column of the stage.
auto state_indices(const StageData &stage)
    -> Kokkos::Array<int, state_var::nvars>;

/// Relative tolerance of the EOS round trip sie -> T -> sie. A point outside
/// it is outside the EOS domain.
inline constexpr double eos_inversion_tol = 1.0e-8;

/**
 * @brief Copy the temperature slot of the EOS lambda to the node temperatures
 * of the interior cells.
 *
 * eos_lambda holds both face traces, so node q is point q + 1.
 */
void temperature_from_lambda(AthelasArray3D<double> eos_lambda,
                             AthelasArray2D<double> temperature, IndexRange ib,
                             int nq);

/**
 * @brief Device views of the Saha state that fill the Paczynski EOS lambda.
 *
 * The Saha solve fills slots eos::paczynski_lambda. Copy by
 * value into kernels. The caller sets eos::EOS_LAMBDA_TEMPERATURE.
 */
struct SahaLambdaViews {
  AthelasArray2D<double> number_density, free_ye, ybar, sigma1, sigma2, sigma3,
      e_ion_corr;

  /// The views of the stage. Ionization must be enabled.
  static auto from(const StageData &stage) -> SahaLambdaViews;

  /// Fill the Saha slots of lambda at point (i, q) of the (cell, point)
  /// arrays.
  KOKKOS_INLINE_FUNCTION
  void fill(double *lambda, const int i, const int q) const {
    namespace slot = eos::paczynski_lambda;
    lambda[slot::number_density] = number_density(i, q);
    lambda[slot::free_ye] = free_ye(i, q);
    lambda[slot::ybar] = ybar(i, q);
    lambda[slot::sigma1] = sigma1(i, q);
    lambda[slot::sigma2] = sigma2(i, q);
    lambda[slot::sigma3] = sigma3(i, q);
    lambda[slot::e_ion_corr] = e_ion_corr(i, q);
  }
};
} // namespace detail

/**
 * @brief Views and iteration state of one implicit stage solve.
 */
struct SolveContext {
  /**
   * @brief The context of a solve of the stage.
   * @param rtol The relative tolerance of the first inner solve.
   */
  static auto from(StageData &stage, AthelasArray3D<double> predictor,
                   const TimeStepInfo &info, double rtol) -> SolveContext;

  /// @name Fixed for one solve
  /// @{
  StageData stage; ///< A handle: copies refer to the same storage.
  AthelasArray3D<double> predictor; ///< The stage predictor U*.
  TimeStepInfo info;
  IndexRange ib;
  int nq = 0;
  int blocks = 0;
  int size = 0;
  AthelasArray2D<double> bern; ///< Bernstein coefficients to nodal values.
  AthelasArray2D<double> inverse; ///< Nodal values to Bernstein coefficients.
  AthelasArray3D<double> phi;
  AthelasArray2D<double> mass;
  /// Evolved-field column of each state_var column.
  Kokkos::Array<int, detail::state_var::nvars> indices;
  double dt_aii = 0.0; ///< a_ii dt of the stage.
  /// @}

  /// @name Iteration state
  /// @{
  int outer = 0; ///< Outer (constitutive) sweep.
  int iteration = 0; ///< Inner Newton iteration.
  double rtol = 0.0; ///< Current inner relative tolerance.
  double residual_rms = 0.0; ///< Scaled RMS residual at the current iterate.
  /// Scaled RMS and max norms of the last predicted physical correction.
  double correction_rms = std::numeric_limits<double>::infinity();
  double correction_max = std::numeric_limits<double>::infinity();
  double alpha_accepted = 0.0; ///< Step length of the last accepted line.
  /// solver_.b and scratch_.correction hold the Newton direction at the
  /// current coordinates for the frozen data. The next inner solve uses it as
  /// its first direction.
  bool direction_ready = false;
  /// solver_.b and scratch_.correction hold the Newton direction at the
  /// current iterate for the frozen data. An accepted line step clears it.
  bool correction_current = false;
  bool scales_initialized = false; ///< The residual scales are set.
  int linear_solves = 0; ///< Block solves in this stage solve.
  /// @}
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
  /// A frozen opacity differs from the raw data, or the frame velocity changed.
  bool stale = false;
  /// The refresh changed the frame (face or node) velocity of the stage.
  bool frame_velocity_changed = false;
};

/**
 * @brief Host copies of the line-search base state. Only the trial report
 * uses them.
 */
struct TrialProbe {
  AthelasArray2D<double>::HostMirror base_rhs;
  AthelasArray3D<double>::HostMirror state;
  AthelasArray2D<double>::HostMirror residual_scale;
  AthelasArray2D<double>::HostMirror variable_scale;
};

} // namespace athelas::radiation
