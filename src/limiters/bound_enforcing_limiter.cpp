/**
 * @file bound_enforcing_limiter.cpp
 * --------------
 *
 * @brief Implementation of bound enforcing limiters for enforcing physicality.
 *
 * @details This file implements a suite of bound enforcing limiters based on
 *          Zhang and Shu approach for nodal DG. These limiters ensure
 *          physicality of the solution by preventing negative values of key
 *          physical quantities using the formulation:
 *          u_q = (1 - theta) * u_avg + theta * u_q
 *
 *          - limit_specific_volume: Prevents negative specific volume (and so
 *            keeps density positive and finite) by limiting at each node
 *          - limit_internal_energy: Maintains positive internal energy using
 *            root-finding algorithms at each node
 *          - limit_rad_energy: Ensures physical radiation energy values
 *          - limit_rad_momentum: Ensures physical radiation momentum values
 *
 *          The limiters are expected to be applied in the above order.
 *
 * @note Refactored from modal to nodal DG representation where the second
 *       dimension of U is now a nodal index rather than a modal coefficient.
 */

#include <algorithm> // std::min, std::max
#include <cmath>
#include <cstdlib> /* abs */

#include "basic_types.hpp"
#include "basis/bernstein.hpp"
#include "basis/polynomial_basis.hpp"
#include "eos/eos_variant.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "limiters/bound_enforcing_limiter.hpp"
#include "limiters/slope_limiter_utilities.hpp"
#include "loop_layout.hpp"
#include "math/utils.hpp"
#include "pgen/problem_in.hpp"

namespace athelas::bel {

using basis::NodalBasis, basis::basis_eval, basis::bernstein_coefficient;
using math::utils::ratio;

/**
 * @brief Zhang–Shu positivity limiter for specific volume (tau = 1/rho).
 *
 * Enforces tau >= EPSILON at all DG nodes by rescaling the polynomial
 * toward the cell average:
 *
 *   U_new(x) = U_avg + theta (U(x) - U_avg),
 *
 * where a single theta in [0,1] is computed per cell using the
 * minimum nodal value. The cell average is preserved exactly.
 *
 * Assumes:
 *   - Cell average tau_avg > 0
 *   - Density limiter applied before dependent limiters
 */
void limit_specific_volume(AthelasArray3D<double> U,
                           const LimiterContext &ctx) {
  const double epsilon = ctx.config.specific_volume_floor;

  const int n_nodes = ctx.n_nodes;
  auto dm_deta = ctx.dm_deta;
  auto weights = ctx.weights;
  auto phi = ctx.phi;
  constexpr int idx_tau = 0;

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "BEL :: Limit specific volume", DevExecSpace(),
      1, U.extent(0) - 2, KOKKOS_LAMBDA(const int i) {
        // Compute cell average
        const double avg = cell_average_mass(U, dm_deta, weights, idx_tau, i);
        // Compute minimum over collocation and face evaluation points.
        double u_min = avg;
        for (int q = 0; q < n_nodes + 2; ++q) {
          u_min = std::min(u_min, basis_eval(phi, U, i, idx_tau, q));
        }

        const double theta = zhang_shu_theta_lower_bound(avg, u_min, epsilon);

        // 4. Rescale polynomial
        if (theta < 1.0) {
          for (int q = 0; q < n_nodes; ++q) {
            const double nodal = U(i, q, idx_tau);

            U(i, q, idx_tau) = (1.0 - theta) * avg + theta * nodal;
          }
        }
      });
}

/**
 * @brief Zhang-Shu lower-bound limiter for evolved mass fractions.
 *
 * Uses one theta per cell for the whole composition vector. This preserves
 * every species' mass-weighted cell average and also preserves the pointwise
 * simplex constraint sum_k X_k = 1 whenever the incoming nodal polynomial
 * satisfies it.
 */
void limit_mass_fractions(AthelasArray3D<double> mass_fractions,
                          const LimiterContext &ctx) {
  constexpr static double X_FLOOR = 1.0e-99;

  const int nNodes = ctx.n_nodes;
  if (nNodes <= 1) {
    return;
  }

  auto dm_deta = ctx.dm_deta;
  auto weights = ctx.weights;
  auto phi = ctx.phi;
  const int ncomps = static_cast<int>(mass_fractions.extent(2));

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "BEL :: Limit mass fractions", DevExecSpace(),
      1, mass_fractions.extent(0) - 2, KOKKOS_LAMBDA(const int i) {
        double theta = 1.0;

        for (int e = 0; e < ncomps; ++e) {
          const double avg =
              cell_average_mass(mass_fractions, dm_deta, weights, e, i);
          double x_min = avg;
          for (int q = 0; q < nNodes + 2; ++q) {
            x_min = std::min(x_min,
                             basis::basis_eval(phi, mass_fractions, i, e, q));
          }
          theta =
              std::min(theta, zhang_shu_theta_lower_bound(avg, x_min, X_FLOOR));
        }

        if (theta < 1.0) {
          for (int e = 0; e < ncomps; ++e) {
            const double avg =
                cell_average_mass(mass_fractions, dm_deta, weights, e, i);
            for (int q = 0; q < nNodes; ++q) {
              mass_fractions(i, q, e) =
                  avg + theta * (mass_fractions(i, q, e) - avg);
            }
          }
        }
      });
}

/**
 * @brief Zhang-Shu lower-bound limiter for specific scalars (the tracers and
 *        the package scalars): each scalar >= 0.
 *
 * The scalars are independent, so each one has its own theta. The limiter
 * keeps each scalar's mass-weighted cell average.
 */
void limit_nonnegative_scalars(AthelasArray3D<double> tracers,
                               const LimiterContext &ctx) {
  constexpr static double TRACER_FLOOR = 0.0;

  const int nNodes = ctx.n_nodes;
  if (nNodes <= 1) {
    return;
  }

  auto dm_deta = ctx.dm_deta;
  auto weights = ctx.weights;
  auto phi = ctx.phi;
  const int ntracers = static_cast<int>(tracers.extent(2));

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "BEL :: Limit tracers", DevExecSpace(), 1,
      tracers.extent(0) - 2, 0, ntracers - 1,
      KOKKOS_LAMBDA(const int i, const int t) {
        const double avg = cell_average_mass(tracers, dm_deta, weights, t, i);
        double x_min = avg;
        for (int q = 0; q < nNodes + 2; ++q) {
          x_min = std::min(x_min, basis::basis_eval(phi, tracers, i, t, q));
        }
        const double theta =
            zhang_shu_theta_lower_bound(avg, x_min, TRACER_FLOOR);
        if (theta < 1.0) {
          for (int q = 0; q < nNodes; ++q) {
            tracers(i, q, t) = avg + theta * (tracers(i, q, t) - avg);
          }
        }
      });
}

/**
 * @brief Nonlinear Zhang–Shu limiter for specific internal energy.
 *
 * Enforces e >= e_min(rho) at all DG nodes and at both face traces, using a
 * convex rescaling of the full conserved state:
 *
 *   U_new = U_avg + theta (U - U_avg).
 *
 * The internal energy at a point x is the one the EOS sees there:
 *
 *   e(x) = sum_p phi_p(x) (E_p - 0.5 v_p^2).
 *
 * At a node this is E - 0.5 v^2. At a face it is the extrapolated nodal
 * internal energy (fluid::specific_internal_energy_at_point), not
 * E_f - 0.5 v_f^2 of the face traces.
 *
 * Under the rescaling, e(x) is exactly quadratic in theta:
 *
 *   e(x; theta) = e_bar + theta sum_p phi_p (dE_p - v_avg dv_p)
 *                 - 0.5 theta^2 sum_p phi_p dv_p^2,
 *
 * with dX_p = X_p - X_avg and e_bar = E_avg - 0.5 v_avg^2. At a node the
 * theta^2 coefficient is <= 0. At a face the extrapolation weights phi_p can
 * be negative (degree >= 1), so the coefficient can be positive. The bound
 * e_min is interpolated linearly between the average and the point, as
 * before, and quadratic_admissible_theta gives each point's factor.
 *
 * When every point is admissible at theta = 1, the cell is left unchanged.
 * A convex g can dip below zero between theta = 0 and 1 while g(1) >= 0;
 * that dip only matters when some other point forces theta below 1.
 */
template <IonizationPhysics Ionization>
void limit_internal_energy(AthelasArray3D<double> U, const LimiterContext &ctx,
                           const eos::EOS &eos,
                           AthelasArray2D<double> number_density,
                           AthelasArray2D<double> free_ye,
                           AthelasArray2D<double> ybar,
                           AthelasArray2D<double> e_ion_corr) {
  const int n_nodes = ctx.n_nodes;
  auto dm_deta = ctx.dm_deta;
  auto sqrt_gm = ctx.sqrt_gm;
  auto weights = ctx.weights;
  auto widths = ctx.widths;
  constexpr int idx_tau = 0;
  constexpr int idx_vel = 1;
  constexpr int idx_ener = 2;

  auto phi = ctx.phi;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "BEL :: Limit internal energy", DevExecSpace(),
      1, U.extent(0) - 2, KOKKOS_LAMBDA(const int i) {
        // Compute cell-averaged conserved quantities for reconstruction
        const double tau_avg =
            cell_average_mass(U, dm_deta, weights, idx_tau, i);
        const double v_avg = cell_average_mass(U, dm_deta, weights, idx_vel, i);
        const double etot_avg =
            cell_average_mass(U, dm_deta, weights, idx_ener, i);

        eos::EOSLambda lambda_avg;
        if constexpr (Ionization == IonizationPhysics::Active) {
          lambda_avg.data[eos::paczynski_lambda::number_density] =
              cell_average(number_density, sqrt_gm, weights, widths(i), i);
          lambda_avg.data[eos::paczynski_lambda::free_ye] =
              cell_average(free_ye, sqrt_gm, weights, widths(i), i);
          lambda_avg.data[eos::paczynski_lambda::ybar] =
              cell_average(ybar, sqrt_gm, weights, widths(i), i);
          lambda_avg.data[eos::paczynski_lambda::e_ion_corr] =
              cell_average(e_ion_corr, sqrt_gm, weights, widths(i), i);
        }
        const double energy_margin = ctx.config.specific_internal_energy_margin;
        const double e_min_avg =
            min_sie(eos, 1.0 / tau_avg, lambda_avg.ptr()) + energy_margin;

        // --- Compute global theta ---
        // Each point (nodes and both faces) gives the quadratic
        // g(theta) = c0 + c1 theta + c2 theta^2 of e(x; theta) - e_min.
        const double c0 = etot_avg - (0.5 * v_avg * v_avg) - e_min_avg;
        double theta_cell = 1.0;
        bool admissible_at_one = c0 >= 0.0;
        for (int q = 0; q < n_nodes + 2; ++q) {
          const double tau_q = basis_eval(phi, U, i, idx_tau, q);
          const double rho_q = 1.0 / tau_q;

          eos::EOSLambda lambda_q;
          if constexpr (Ionization == IonizationPhysics::Active) {
            lambda_q.data[eos::paczynski_lambda::number_density] =
                number_density(i, q);
            lambda_q.data[eos::paczynski_lambda::free_ye] = free_ye(i, q);
            lambda_q.data[eos::paczynski_lambda::ybar] = ybar(i, q);
            lambda_q.data[eos::paczynski_lambda::e_ion_corr] = e_ion_corr(i, q);
          }

          const double e_min_q =
              min_sie(eos, rho_q, lambda_q.ptr()) + energy_margin;

          double c1 = e_min_avg - e_min_q;
          double c2 = 0.0;
          for (int p = 0; p < n_nodes; ++p) {
            const double weight = phi(i, q, p);
            const double dv = U(i, p, idx_vel) - v_avg;
            const double de = U(i, p, idx_ener) - etot_avg;
            c1 += weight * (de - (v_avg * dv));
            c2 -= 0.5 * weight * dv * dv;
          }

          admissible_at_one = admissible_at_one && (c0 + c1 + c2 >= 0.0);
          theta_cell =
              std::min(theta_cell, quadratic_admissible_theta(c0, c1, c2));
        }
        if (admissible_at_one) {
          theta_cell = 1.0;
        }

        // --- Scale polynomials ---
        if (theta_cell < 1.0) {
          for (int q = 0; q < n_nodes; ++q) {
            U(i, q, idx_tau) =
                tau_avg + theta_cell * (U(i, q, idx_tau) - tau_avg);
            U(i, q, idx_vel) = v_avg + theta_cell * (U(i, q, idx_vel) - v_avg);
            U(i, q, idx_ener) =
                etot_avg + theta_cell * (U(i, q, idx_ener) - etot_avg);
          }
        }
      });
}

template void limit_internal_energy<IonizationPhysics::Active>(
    AthelasArray3D<double> U, const LimiterContext &ctx, const eos::EOS &eos,
    AthelasArray2D<double> number_density, AthelasArray2D<double> free_ye,
    AthelasArray2D<double> ybar, AthelasArray2D<double> e_ion_corr);
template void limit_internal_energy<IonizationPhysics::Inactive>(
    AthelasArray3D<double> U, const LimiterContext &ctx, const eos::EOS &eos,
    AthelasArray2D<double> number_density, AthelasArray2D<double> free_ye,
    AthelasArray2D<double> ybar, AthelasArray2D<double> e_ion_corr);

auto BoundLimiterConfig::from(const ProblemIn *pin) -> BoundLimiterConfig {
  const auto *const params = pin->param();
  return {.specific_volume_floor =
              params->get<double>("limiter.bound.fluid.specific_volume_floor"),
          .specific_internal_energy_margin = params->get<double>(
              "limiter.bound.fluid.specific_internal_energy_margin"),
          .specific_radiation_energy_floor = params->get<double>(
              "limiter.bound.radiation.specific_energy_floor"),
          .flux_factor_max =
              params->get<double>("limiter.bound.radiation.flux_factor_max")};
}

auto LimiterContext::from(const StageData &stage_data,
                          const BoundLimiterConfig config) -> LimiterContext {
  const auto &basis = stage_data.basis();
  const auto &mesh = stage_data.mesh();
  return LimiterContext{.phi = basis.phi(),
                        .nodal_to_bernstein = basis.nodal_to_bernstein(),
                        .dm_deta = mesh.dm_deta(),
                        .sqrt_gm = mesh.sqrt_gm(),
                        .weights = mesh.weights(),
                        .widths = mesh.widths(),
                        .n_nodes = mesh.n_nodes(),
                        .config = config};
}

/**
 * @brief Apply bound enforcing limiters for fluid variables
 *
 * @param stage_data The stage data containing solution arrays
 * @param config Bounds and safety factors
 */
void apply_bound_enforcing_limiter(StageData &stage_data,
                                   const BoundLimiterConfig config) {
  apply_bound_enforcing_limiter(stage_data.get_field("evolved"), stage_data,
                                config);
}

void apply_bound_enforcing_limiter(AthelasArray3D<double> U,
                                   const StageData &stage_data,
                                   const BoundLimiterConfig config) {
  const auto &mesh = stage_data.mesh();
  if (mesh.n_nodes() <= 1) {
    return;
  }
  const auto ctx = LimiterContext::from(stage_data, config);

  limit_specific_volume(U, ctx);
  if (stage_data.enabled("ionization")) {
    const auto *const ionization_state = stage_data.ionization_state();
    limit_internal_energy<IonizationPhysics::Active>(
        U, ctx, stage_data.eos(), stage_data.comps()->number_density(),
        ionization_state->free_ye(), ionization_state->ybar(),
        ionization_state->e_ion_corr());
  } else {
    // The ionization arrays are never touched in the Inactive case.
    limit_internal_energy<IonizationPhysics::Inactive>(
        U, ctx, stage_data.eos(), AthelasArray2D<double>(),
        AthelasArray2D<double>(), AthelasArray2D<double>(),
        AthelasArray2D<double>());
  }
  const auto &layout = stage_data.evolved_layout();
  for (const auto &block : {layout.tracers(), layout.package_scalars()}) {
    if (!block.empty()) {
      limit_nonnegative_scalars(
          Kokkos::subview(U, Kokkos::ALL, Kokkos::ALL,
                          Kokkos::make_pair(block.s, block.e + 1)),
          ctx);
    }
  }
  // Mixing changes the mass fractions every stage. Nickel decay keeps them in
  // bounds by construction, so only mixing needs the per-stage limiter.
  const auto mass_fractions = layout.composition();
  if (!mass_fractions.empty() && stage_data.enabled("mix")) {
    limit_mass_fractions(
        Kokkos::subview(
            U, Kokkos::ALL, Kokkos::ALL,
            Kokkos::make_pair(mass_fractions.s, mass_fractions.e + 1)),
        ctx);
  }
}

/**
 * @brief Apply bound enforcing limiters for radiation variables
 *
 * @param stage_data The stage data containing solution arrays
 * @param config Bounds and safety factors
 */
void apply_bound_enforcing_limiter_rad(StageData &stage_data,
                                       const BoundLimiterConfig config) {
  apply_bound_enforcing_limiter_rad(stage_data.get_field("evolved"),
                                    LimiterContext::from(stage_data, config));
}

void apply_bound_enforcing_limiter_rad(AthelasArray3D<double> U,
                                       const LimiterContext &ctx) {
  if (ctx.n_nodes <= 1) {
    return;
  }
  // Order matters: limit_rad_momentum rescales toward the cell average and
  // needs E_avg > 0 to land inside the cone.
  limit_rad_energy(U, ctx);
  limit_rad_momentum(U, ctx);
}

/**
 * @brief Zhang–Shu positivity limiter for specific radiation energy.
 *
 * Enforces E_rad/rho >= EPSILON at every Bernstein control coefficient, and
 * so over the whole cell, via linear scaling:
 *
 *   E_new = E_avg + theta (E - E_avg),
 *
 * where theta is computed once per cell from the minimum control
 * coefficient. The cell average is preserved.
 */
void limit_rad_energy(AthelasArray3D<double> U, const LimiterContext &ctx) {
  const double epsilon = ctx.config.specific_radiation_energy_floor;

  const int n_nodes = ctx.n_nodes;
  auto dm_deta = ctx.dm_deta;
  auto weights = ctx.weights;
  auto nodal_to_bernstein = ctx.nodal_to_bernstein;
  constexpr int idx_rad_energy = 3;

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "BEL :: Limit rad energy", DevExecSpace(), 1,
      U.extent(0) - 2, KOKKOS_LAMBDA(const int i) {
        const double E_avg =
            cell_average_mass(U, dm_deta, weights, idx_rad_energy, i);

        // Bail out if the state average is genuinely inadmissible.
        if (!(E_avg >= epsilon) || !std::isfinite(E_avg)) {
          return;
        }

        // --- Compute minimum over the Bernstein control coefficients ---
        // The polynomial lies in the convex hull of its control coefficients,
        // so bounding them bounds E_rad over the whole cell -- not only at the
        // nodes and the two faces.
        double theta = 1.0;
        for (int j = 0; j < n_nodes; ++j) {
          const double E_q = bernstein_coefficient(nodal_to_bernstein, U, i,
                                                   idx_rad_energy, j);
          theta =
              std::min(theta, zhang_shu_theta_lower_bound(E_avg, E_q, epsilon));
        }

        // --- Rescale ---
        if (theta < 1.0) {
          for (int q = 0; q < n_nodes; ++q) {
            const double E_q = U(i, q, idx_rad_energy);
            U(i, q, idx_rad_energy) = E_avg + theta * (E_q - E_avg);
          }
        }
      });
}

/**
 * @brief Zhang–Shu convex limiter enforcing |F| <= c E for radiation.
 *
 * Enforces the realizability constraint
 *
 *   |F| <= c E
 *
 * at every Bernstein control coefficient, and so over the whole cell, using
 * convex rescaling of the radiation state:
 *
 *   (E,F)_new = (E,F)_avg + theta [(E,F) - (E,F)_avg].
 *
 * The admissible set { E > 0, |F| <= cE } is convex; therefore
 * a single theta per cell guarantees realizability everywhere.
 * The required theta is obtained analytically from the linear
 * intersection with the boundary |F| = cE.
 *
 * Exception: if the cell-average flux is outside the cone, F is first scaled
 * so that the average sits on the cone. This step is not Zhang-Shu: it
 * changes the cell average of F, and so the radiation momentum F / c^2.
 * The energy does not change.
 *
 * The bound carries a safety factor: the constraint enforced is
 * |F| <= flux_factor_max c E with flux_factor_max < 1, so a limited cell
 * lands strictly inside the cone, where the closure is the Levermore closure
 * and not its continuation (see eddington_factor).
 */
void limit_rad_momentum(AthelasArray3D<double> U, const LimiterContext &ctx) {
  constexpr static double c = constants::c_cgs;
  // The implicit radiation solve reads the same parameter (initial_guess).
  const double flux_factor_max = ctx.config.flux_factor_max;

  const int n_nodes = ctx.n_nodes;
  auto dm_deta = ctx.dm_deta;
  auto weights = ctx.weights;
  auto nodal_to_bernstein = ctx.nodal_to_bernstein;
  constexpr int idx_rad_energy = 3;
  constexpr int idx_rad_flux = 4;

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "BEL :: Limit rad momentum", DevExecSpace(), 1,
      U.extent(0) - 2, KOKKOS_LAMBDA(const int i) {
        // Mass-weighted average: the quantity the DG mass matrix conserves.
        // Rescaling toward any other average changes the conserved state.
        const double E_avg =
            cell_average_mass(U, dm_deta, weights, idx_rad_energy, i);
        double F_avg = cell_average_mass(U, dm_deta, weights, idx_rad_flux, i);

        // Bail out if the state average is genuinely inadmissible.
        // TODO(astrobarker): [bel] This should just be a failure.
        if (!(E_avg > 0.0)) {
          return;
        }

        // Convex rescaling can only reach states between the polynomial and
        // the cell average. An implicit stage at an unresolved front can
        // return an average outside the cone (a diffusion flux larger than
        // the free-streaming limit). Project it: scale F so the average sits
        // on the cone.
        // TODO(astrobarker): [bel, radiation] This is not ideal, seems hacky.
        // TODO(astrobarker): [bel, radiation] Perhaps move to a pre-limiter
        // fixup call.
        const double cone_avg = flux_factor_max * c * E_avg;
        if (!(cone_avg > std::abs(F_avg))) {
          const double shrink = cone_avg / std::abs(F_avg);
          for (int q = 0; q < n_nodes; ++q) {
            U(i, q, idx_rad_flux) *= shrink;
          }
          F_avg *= shrink;
        }

        // --- Compute theta over the Bernstein control coefficients ---
        // The cone is convex and the Bernstein basis is a non-negative
        // partition of unity, so |g_j| <= tau c b_j at every control
        // coefficient gives |F| <= tau c E over the whole cell.
        double theta_cell = 1.0;
        for (int j = 0; j < n_nodes; ++j) {
          const double E_q = bernstein_coefficient(nodal_to_bernstein, U, i,
                                                   idx_rad_energy, j);
          const double F_q =
              bernstein_coefficient(nodal_to_bernstein, U, i, idx_rad_flux, j);

          const double s = math::utils::sgn(F_q);
          const double violation = s * F_q - flux_factor_max * c * E_q;
          if (violation <= 0.0) {
            continue;
          }

          // s F(theta) <= tau c E(theta) with the linear parameterization
          // gives theta <= numerator / denominator. The denominator is the
          // violation minus the (non-positive) average slack, hence strictly
          // positive here; the guard is defensive only.
          const double numerator = cone_avg - s * F_avg;
          const double denominator =
              violation - (s * F_avg - flux_factor_max * c * E_avg);
          if (denominator > 0.0) {
            const double theta_q = numerator / denominator;
            theta_cell = std::min(theta_cell, std::clamp(theta_q, 0.0, 1.0));
          }
        }

        // --- Rescale the volume-node coefficients. ---
        if (theta_cell < 1.0) {
          for (int q = 0; q < n_nodes; ++q) {
            U(i, q, idx_rad_energy) =
                E_avg + theta_cell * (U(i, q, idx_rad_energy) - E_avg);

            U(i, q, idx_rad_flux) =
                F_avg + theta_cell * (U(i, q, idx_rad_flux) - F_avg);
          }
        }
      });
}

} // namespace athelas::bel
