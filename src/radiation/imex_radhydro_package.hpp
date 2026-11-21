#pragma once

#include <algorithm>
#include <cmath>

#include "basic_types.hpp"
#include "bc/boundary_conditions_base.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "limiters/bound_enforcing_limiter.hpp"
#include "pgen/problem_in.hpp"
#include "radiation/rad_utilities.hpp"
#include "solvers/root_finder_opts.hpp"

namespace athelas::radiation {

// Ionization state at one node, for the EOS lambda of the source solve.
struct RadHydroSolverIonizationContent {
  double number_density{};
  double free_ye{};
  double ybar{};
  double sigma1{};
  double sigma2{};
  double sigma3{};
  double e_ion_corr{};
  double X{};
  double Z{};
};

// Solve U = U* + dt a_ii S(U) at each node. Store the rate in delta and U in
// stage_value. Return the number of nodes where the solve failed; there the
// stage keeps U* and the step must be rejected.
[[nodiscard]] auto radiation_source_implicit(const StageData &stage_data,
                                             AthelasArray3D<double> ustar,
                                             AthelasArray3D<double> stage_value,
                                             AthelasArray4D<double> delta,
                                             const Mesh &mesh,
                                             const TimeStepInfo &dt_info)
    -> int;

// Store the source rate S(state) in delta(stage).
void radiation_source_rate(const StageData &stage_data,
                           AthelasArray3D<double> state,
                           AthelasArray4D<double> delta, int stage,
                           const Mesh &mesh);

using bc::BoundaryConditions;

class RadHydroPackage {
 public:
  RadHydroPackage(const ProblemIn * /*pin*/, int n_stages, int nq,
                  BoundaryConditions *bcs, double cfl, int nx,
                  bool active = true);

  [[nodiscard]] auto update_explicit(const StageData &stage_data,
                                     const TimeStepInfo &dt_info) const
      -> UpdateStatus;
  // The local source keeps the nodal total energy and momentum of U*, so U*
  // must be admissible. Solve from a bounded copy; write U into ustar.
  [[nodiscard]] auto update_implicit(StageData &stage_data,
                                     AthelasArray3D<double> ustar,
                                     const TimeStepInfo &dt_info)
      -> UpdateStatus;

  // S(U^n) for the later implicit rows of an ESDIRK tableau.
  void initialize_stage_zero_rhs(StageData &stage_data,
                                 AthelasArray3D<double> state);

  void apply_delta(AthelasArray3D<double> lhs,
                   const TimeStepInfo &dt_info) const;

  void zero_delta() const noexcept;

  void radhydro_divergence(const StageData &stage_data, const Mesh &mesh,
                           int stage) const;

  [[nodiscard]] auto min_timestep(const StageData &stage_data,
                                  const TimeStepInfo & /*dt_info*/) const
      -> double;

  [[nodiscard]] auto name() const noexcept -> std::string_view;

  [[nodiscard]] auto is_active() const noexcept -> bool;

  void fill_derived(StageData &stage_data, const TimeStepInfo &dt_info) const;

  void set_active(bool active);

  [[nodiscard]] static constexpr auto num_vars() noexcept -> int {
    return NUM_VARS_;
  }

 private:
  bool active_;

  double cfl_;
  double llf_damping_coefficient_;

  BoundaryConditions *bcs_;

  // package storage
  AthelasArray2D<double> dFlux_num_; // stores Riemann solutions
  AthelasArray2D<double> u_f_l_; // left faces
  AthelasArray2D<double> u_f_r_; // right faces

  AthelasArray4D<double> delta_; // rhs delta [nstages, nx, order, nvars]
  AthelasArray4D<double> delta_im_; // rhs delta

  // Bounded copy of U* for the local source solve.
  AthelasArray3D<double> ustar_bounded_;
  bel::BoundLimiterConfig bel_config_;
  bool fluid_bel_enabled_;
  bool radiation_bel_enabled_;

  // constants
  static constexpr int NUM_VARS_ = 5;
};

/**
 * @brief Solve the local radiation-matter exchange at one node,
 *   e = e* + dt a_ii s_e(e, v),   v = v* + dt a_ii s_v(e, v),
 * with E and F set by conservation of the total energy and momentum:
 *   erad = erad* - (e - e*),   frad = frad* - c^2 (v - v*).
 *
 * Newton iteration on (e, v) with a finite-difference Jacobian and a
 * backtracking line search:
 *   - A trial is admissible when E > 0, |F| < c E and sie > emin.
 *   - The merit function is the scaled residual
 *     (f_e / e_scale)^2 + (f_v / v_scale)^2, with e_scale = e* + erad* and
 *     v_scale = sqrt(2 e_scale), the scales of the convergence test. The
 *     Newton direction is a descent direction for any such weighted norm.
 *   - An admissible trial is accepted on the Armijo condition, or when it
 *     already meets the convergence test.
 *   - Once the residual meets the convergence test, one more full Newton step
 *     is taken when it is admissible. The test is relative to the total
 *     energy, which the gas usually dominates, so the converged split of
 *     energy between gas and radiation can still be off by rtol e. The final
 *     step, at quadratic convergence, removes that error.
 *
 * Each source evaluation starts from the same EOS lambda, so the result does
 * not depend on the order of the evaluations.
 *
 * @return true on convergence, with the solution in scratch. false when no
 *         admissible descent step exists, a value is not finite, or the
 *         iteration limit is reached. scratch then keeps U*, and the caller
 *         must reject the step.
 *
 * TODO(astrobarker): With ionization, the ionization state (and so the EOS
 * lambda) is frozen at its value of the last derived fill. The implicit
 * moments package instead solves temperature and Saha together, so the
 * ionization energy takes part in the exchange. Parity needs the coupled
 * Saha solve here, and that will likely need an outer loop as in the implicit
 * package.
 */
template <typename T, typename G>
KOKKOS_INLINE_FUNCTION auto
newton_radhydro_fd(const double dt_a_ii, const double emin, T ustar,
                   const RadHydroSolverIonizationContent &content, G &scratch,
                   const eos::EOS &eos, const Opacity &opac,
                   const eos::EOSLambda &lambda, const int idx_tau,
                   const int idx_vel, const int idx_ener,
                   const int idx_rad_energy, const int idx_rad_flux) -> bool {
  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  constexpr double inv_c2 = 1.0 / c2;
  constexpr double armijo = 1.0e-4;
  constexpr int max_line_search = 16;
  constexpr double rtol = 1.0e-9;

  const double v_star = ustar(idx_vel);
  const double rho = 1.0 / ustar(idx_tau);
  const double e_star = ustar(idx_ener);
  const double er_star = ustar(idx_rad_energy);
  const double fr_star = ustar(idx_rad_flux);
  const double etot = e_star + er_star;
  const double e_scale = etot;
  const double v_scale = std::sqrt(2.0 * etot);

  RadSourceInputs base;
  base.rho = rho;
  base.etot = etot;
  base.m_tot = v_star + fr_star * inv_c2; // total specific momentum
  base.X = content.X;
  base.Z = content.Z;
  base.eos = &eos;
  base.opac = &opac;

  // The radiation variables are perturbations off the start,
  // erad = erad* - (e - e*), not etot - e: when e* >> erad*, etot loses the
  // small radiation part to cancellation.
  const auto inputs_at = [&](const double e, const double v) -> RadSourceInputs {
    RadSourceInputs in = base;
    in.e = e;
    in.v = v;
    in.erad = er_star - (e - e_star);
    in.frad = fr_star - c2 * (v - v_star);
    return in;
  };

  const auto admissible = [&](const double e, const double v) -> bool {
    const double er = er_star - (e - e_star);
    const double fr = fr_star - c2 * (v - v_star);
    return er > 0.0 && std::abs(fr) < c * er && e - 0.5 * v * v > emin;
  };

  const auto residual = [&](const double e, const double v) -> Kokkos::Array<double, 2> {
    eos::EOSLambda fresh = lambda;
    const auto [se, sv] = compute_rad_sources(inputs_at(e, v), fresh.ptr());
    return Kokkos::Array<double, 2>{e - e_star - dt_a_ii * se,
                                    v - v_star - dt_a_ii * sv};
  };

  const auto merit = [&](const Kokkos::Array<double, 2> &f) -> double {
    const double a = f[0] / e_scale;
    const double b = f[1] / v_scale;
    return a * a + b * b;
  };

  const auto converged = [&](const Kokkos::Array<double, 2> &f) -> bool {
    return std::abs(f[0]) <= rtol * e_scale && std::abs(f[1]) <= rtol * v_scale;
  };

  double e = e_star;
  double v = v_star;
  if (!admissible(e, v)) {
    return false;
  }
  auto f = residual(e, v);

  for (unsigned int n = 0; n < root_finders::MAX_ITERS; ++n) {
    const double f0 = merit(f);
    if (!std::isfinite(f0)) {
      return false;
    }

    // Jacobian by finite differences.
    eos::EOSLambda fresh = lambda;
    const auto [dsede, dsedv, dsvde, dsvdv] =
        finite_diff_source<DiffScheme::Forward>(inputs_at(e, v), fresh.ptr());
    const double j11 = 1.0 - dt_a_ii * dsede;
    const double j12 = -dt_a_ii * dsedv;
    const double j21 = -dt_a_ii * dsvde;
    const double j22 = 1.0 - dt_a_ii * dsvdv;

    // Solve J d = -f with each row scaled by its largest entry.
    const double r1 = std::max({std::abs(j11), std::abs(j12), 1.0e-14});
    const double r2 = std::max({std::abs(j21), std::abs(j22), 1.0e-14});
    const double a1 = j11 / r1;
    const double b1 = j12 / r1;
    const double c1 = j21 / r2;
    const double d1 = j22 / r2;
    const double rhs1 = f[0] / r1;
    const double rhs2 = f[1] / r2;
    const double det = a1 * d1 - b1 * c1;
    const double delta_e = -(d1 * rhs1 - b1 * rhs2) / det;
    const double delta_v = -(a1 * rhs2 - c1 * rhs1) / det;

    if (!std::isfinite(delta_e) || !std::isfinite(delta_v)) {
      return false;
    }

    if (converged(f)) {
      if (admissible(e + delta_e, v + delta_v)) {
        e += delta_e;
        v += delta_v;
      }
      scratch[idx_vel] = v;
      scratch[idx_ener] = e;
      scratch[idx_rad_energy] = er_star - (e - e_star);
      scratch[idx_rad_flux] = fr_star - c2 * (v - v_star);
      return true;
    }

    bool accepted = false;
    double lam = 1.0;
    for (int ls = 0; ls < max_line_search; ++ls, lam *= 0.5) {
      const double e_trial = e + lam * delta_e;
      const double v_trial = v + lam * delta_v;
      if (!admissible(e_trial, v_trial)) {
        continue;
      }
      const auto f_trial = residual(e_trial, v_trial);
      const double merit_trial = merit(f_trial);
      if (std::isfinite(merit_trial) &&
          (merit_trial <= (1.0 - 2.0 * armijo * lam) * f0 ||
           converged(f_trial))) {
        e = e_trial;
        v = v_trial;
        f = f_trial;
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      return false;
    }
  }
  return false;
}

} // namespace athelas::radiation
