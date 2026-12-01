#pragma once

/**
 * @file implicit_moments_solver.hpp
 * @brief Stage state shared by the implicit radiation package sources:
 * implicit_moments_solver.cpp, implicit_moments_outer.cpp,
 * implicit_moments_solver_report.cpp and radiation_operator.cpp.
 */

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
 * StageContext::indices maps each column to its evolved-field column.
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
 * @brief Views of the Saha state that fill the Paczynski EOS lambda.
 *
 * The Saha solve fills slots eos::paczynski_lambda. Copy by value into
 * kernels. The caller sets eos::EOS_LAMBDA_TEMPERATURE. View is the device
 * view type; host_copy() gives the same struct on host copies.
 */
template <typename View>
struct SahaLambdaViewsT {
  View number_density, free_ye, ybar, sigma1, sigma2, sigma3, e_ion_corr;

  /// The views of the stage. Ionization must be enabled.
  static auto from(const StageData &stage) -> SahaLambdaViewsT;

  /// Host copies of the views.
  [[nodiscard]] auto host_copy() const {
    const auto copy = [](const View &view) {
      return Kokkos::create_mirror_view_and_copy(HostMemSpace(), view);
    };
    using HostView = decltype(copy(number_density));
    return SahaLambdaViewsT<HostView>{.number_density = copy(number_density),
                                      .free_ye = copy(free_ye),
                                      .ybar = copy(ybar),
                                      .sigma1 = copy(sigma1),
                                      .sigma2 = copy(sigma2),
                                      .sigma3 = copy(sigma3),
                                      .e_ion_corr = copy(e_ion_corr)};
  }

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

using SahaLambdaViews = SahaLambdaViewsT<AthelasArray2D<double>>;
} // namespace detail

/**
 * @brief Views of the implicit stage of the radiation system. Fixed for one
 * stage; the iteration state belongs to the stage solver.
 */
struct StageContext {
  /// The context of the stage.
  static auto from(StageData &stage, AthelasArray3D<double> predictor,
                   const TimeStepInfo &info) -> StageContext;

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
};

} // namespace athelas::radiation
