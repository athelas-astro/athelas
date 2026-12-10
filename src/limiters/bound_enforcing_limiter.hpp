#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "Kokkos_Macros.hpp"
#include "eos/eos_variant.hpp"
#include "interface/state.hpp"

namespace athelas {
class ProblemIn;
} // namespace athelas

namespace athelas::bel {

struct BoundLimiterConfig {
  double specific_volume_floor{1.0e-30};
  double specific_internal_energy_margin{0.0};
  double specific_radiation_energy_floor{1.0e-13};
  double flux_factor_max{1.0 - 1.0e-6};

  // Read the limiter.bound.* parameters.
  [[nodiscard]] static auto from(const ProblemIn *pin) -> BoundLimiterConfig;
};

/**
 * @brief Everything the limiters need from the mesh and basis.
 */
struct LimiterContext {
  AthelasArray3D<double> phi;
  // Nodal -> Bernstein control coefficients on the reference cell.
  AthelasArray2D<double> nodal_to_bernstein;
  AthelasArray2D<double> dm_deta;
  AthelasArray2D<double> sqrt_gm;
  AthelasArray1D<double> weights;
  AthelasArray1D<double> widths;
  int n_nodes;
  BoundLimiterConfig config{};

  [[nodiscard]] static auto from(const StageData &stage_data,
                                 BoundLimiterConfig config = {})
      -> LimiterContext;
};

void limit_specific_volume(AthelasArray3D<double> U, const LimiterContext &ctx);
void limit_mass_fractions(AthelasArray3D<double> mass_fractions,
                          const LimiterContext &ctx);
void limit_nonnegative_scalars(AthelasArray3D<double> tracers,
                               const LimiterContext &ctx);
template <IonizationPhysics Ionization>
void limit_internal_energy(AthelasArray3D<double> U, const LimiterContext &ctx,
                           const eos::EOS &eos,
                           AthelasArray2D<double> number_density,
                           AthelasArray2D<double> free_ye,
                           AthelasArray2D<double> ybar,
                           AthelasArray2D<double> e_ion_corr);
void limit_rad_energy(AthelasArray3D<double> U, const LimiterContext &ctx);

void limit_rad_momentum(AthelasArray3D<double> U, const LimiterContext &ctx);
void apply_bound_enforcing_limiter(StageData &stage_data,
                                   BoundLimiterConfig config = {});
// Limit the fluid variables of U on the mesh and ionization data of
// stage_data.
void apply_bound_enforcing_limiter(AthelasArray3D<double> U,
                                   const StageData &stage_data,
                                   BoundLimiterConfig config = {});
void apply_bound_enforcing_limiter_rad(StageData &stage_data,
                                       BoundLimiterConfig config = {});
void apply_bound_enforcing_limiter_rad(AthelasArray3D<double> U,
                                       const LimiterContext &ctx);

/**
 * @brief Find the largest admissible theta along a monotone decreasing
 * function.
 *
 * Specialized bisection for Zhang–Shu-style positivity limiting in DG:
 * assumes target(0) >= 0 (cell average admissible) and target(upper) < 0
 * (violating), with one sign change in [0, upper]. Returns a scaled value
 * slightly inside the admissible set to ensure strict positivity.
 *
 * @tparam F Type of the callable object (lambda, functor) representing f(theta)
 * = e(theta) - e_min
 * @param target Callable returning f(theta)
 * @param upper Upper end of the bracket, in (0, 1]
 * @return Largest admissible theta in [0, upper] scaled by SAFETY (<1) to stay
 * strictly positive
 *
 * @note Monotone assumption allows skipping sign checks.
 */
template <typename F>
KOKKOS_INLINE_FUNCTION auto bisection(F target, const double upper = 1.0)
    -> double {
  constexpr static double TOL = 1e-10;
  constexpr static int MAX_ITERS = 64;
  constexpr static double SAFETY = 0.99; // stay inside admissible set

  double a = 0.0; // lower bound (cell average, admissible)
  double b = upper; // upper bound (violating)
  double c = 0.5 * (a + b);

  int n = 0;
  while (n < MAX_ITERS) {
    c = 0.5 * (a + b);
    const double fc = target(c);

    if (fc >= 0.0) {
      // still admissible: can move up
      a = c;
    } else {
      // violation: reduce upper bound
      b = c;
    }

    if ((b - a) < TOL) {
      break;
    }

    n++;
  }

  // return a scaled value slightly inside admissible set
  return SAFETY * a;
}

/**
 * @brief Limiting factor for a constraint that is quadratic in theta.
 *
 * The constraint is g(theta) = c0 + c1 theta + c2 theta^2 >= 0, with
 * g(0) = c0 the value at the cell average. The function returns a theta such
 * that g >= 0 on all of [0, theta]: 1 when g >= 0 on [0, 1], and otherwise a
 * value just below the first root of g in (0, 1].
 *
 * The whole interval matters. The cell takes the smallest theta of all its
 * points, so each point must be admissible at every theta below its own. For
 * c2 <= 0 (concave), g >= 0 on [0, 1] when g(1) >= 0. For c2 > 0 (convex), g
 * can be non-negative at both ends and negative between them, with its minimum
 * at the vertex -c1 / (2 c2).
 * A caller whose points are all admissible at theta = 1 keeps theta = 1 and
 * does not need this interval check.
 *
 * @return 0 when the cell average violates the constraint (c0 < 0 or NaN).
 */
KOKKOS_INLINE_FUNCTION
auto quadratic_admissible_theta(const double c0, const double c1,
                                const double c2) -> double {
  if (!(c0 >= 0.0)) {
    return 0.0;
  }

  const auto g = [=](const double t) -> double {
    return c0 + (t * (c1 + (t * c2)));
  };

  if (g(1.0) < 0.0) {
    return bisection(g);
  }

  if (c2 > 0.0) {
    const double vertex = -c1 / (2.0 * c2);
    if (vertex > 0.0 && vertex < 1.0 && g(vertex) < 0.0) {
      return bisection(g, vertex);
    }
  }

  return 1.0;
}

KOKKOS_FORCEINLINE_FUNCTION
auto zhang_shu_theta_lower_bound(const double ubar, const double u_min,
                                 const double lower_bound) -> double {
  if (u_min >= lower_bound) {
    return 1.0;
  }

  const double denom = ubar - u_min;
  // If ubar < u_min the average is inadmissible. Return 0.0 to flatten to
  // the average. But we are probably in trouble.
  if (denom <= 0.0) {
    return 0.0;
  }
  // If lower_bound is many orders of magnitude smaller than ubar, the
  // subtraction ubar - lower_bound can round back to ubar. The resulting
  // theta is exactly one and leaves a zero or negative point unchanged. Use a
  // scale-aware target that is representable relative to the cell average.
  constexpr double roundoff_factor = 64.0;
  const double roundoff_floor = roundoff_factor *
                                std::numeric_limits<double>::epsilon() *
                                std::max(std::abs(ubar), std::abs(lower_bound));
  const double effective_bound =
      std::min(ubar, std::max(lower_bound, roundoff_floor));
  return std::clamp((ubar - effective_bound) / denom, 0.0, 1.0);
}

} // namespace athelas::bel
