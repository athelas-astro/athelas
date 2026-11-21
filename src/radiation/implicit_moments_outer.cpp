#include "radiation/implicit_moments_package.hpp"

#include <algorithm>
#include <cmath>
#include <expected>

#include "basis/nodal_basis.hpp"
#include "basis/polynomial_basis.hpp"
#include "bc/boundary_conditions.hpp"
#include "composition/saha.hpp"
#include "fluid/fluid_utilities.hpp"
#include "fluid/thermodynamic_reconstruction.hpp"
#include "radiation/implicit_moments_solver.hpp"

// The outer constitutive iteration of the implicit radiation solve: the outer
// convergence check, the total correction, the refresh and freeze of the
// constitutive data, and the coupled temperature/Saha state of a candidate.
// See implicit_moments_solver.cpp for the inner Newton solve.

namespace athelas::radiation {
namespace {
namespace state_var = detail::state_var;

// A frame velocity change counts only above this fraction of the local sound
// speed. A change below it, left in a stage, is a relative error below about
// this fraction per sound-crossing time. On a nearly static mesh it avoids a
// second sweep for a rounding-level change.
constexpr double frame_velocity_tolerance = 1.0e-8;
} // namespace

// Set the frame velocity of the stage from the velocity of scratch_.state: the
// face velocity vstar in the stage interface field, and the node velocity in
// scratch_.node_velocity. Return true when either changed by more than
// frame_velocity_tolerance times the local sound speed.
//
// The radiation fluxes are written relative to the moving mesh, so the
// implicit stage needs the mesh velocity of its own solution.
//
// Faces move with the hydro face velocity vstar. Hydro sets it from the stage
// state, but only after the implicit solve: the solve starts with the vstar of
// the same stage in the previous step, and the implicit velocity also changes
// vstar. Either lag is a first-order error in time (see
// test_rad_smooth_flow). This refresh solves the hydro face Riemann
// problems with the velocity and specific volume traces of the candidate. The
// face pressure and sound speed are those of the stage state before the
// solve: the implicit solve changes them only through the gas temperature,
// and they enter vstar only through the pressure jump and the impedances.
//
// Nodes sit at fixed mass (Mesh::reconstruct_mesh), so they move with the
// fluid. Their velocity, the time derivative of the reconstructed node
// position, equals the nodal fluid velocity to the order of the scheme, so
// the node velocity is the nodal fluid velocity of the candidate.
auto ImplicitRadiationMomentsPackage::refresh_frame_velocity(
    const StageData &stage) -> bool {
  const IndexRange ib(stage.mesh().domain<Domain::Interior>());
  const int nq = stage.mesh().n_nodes();
  auto state = scratch_.state;
  auto node_velocity = scratch_.node_velocity;
  auto derived = stage.get_field("derived");
  auto interface = stage.get_field<AthelasArray2D<double>>("interface");
  const int idx_vstar = stage.var_index("interface", "interface_velocity");
  const int idx_pressure = stage.var_index("derived", "pressure");
  const int idx_sound_speed = stage.var_index("derived", "sound_speed");
  auto phi = stage.basis().phi();
  const auto fluid_bcs = bc::fluid_bc_data(bcs_);

  int changed = 0;
  athelas::par_reduce(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: node velocity", DevExecSpace(),
      ib.s, ib.e, 0, nq - 1,
      KOKKOS_LAMBDA(const int i, const int q, int &n) {
        const double velocity = state(i, q, state_var::velocity);
        const double tolerance =
            frame_velocity_tolerance * derived(i, q + 1, idx_sound_speed);
        n += std::abs(velocity - node_velocity(i, q)) > tolerance;
        node_velocity(i, q) = velocity;
      },
      Kokkos::Sum<int>(changed));

  bc::ghost_fill(state, stage, bcs_);
  int changed_faces = 0;
  athelas::par_reduce(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: face velocity",
      DevExecSpace(), ib.s, ib.e + 1,
      KOKKOS_LAMBDA(const int i, int &n) {
        using basis::basis_eval;
        const fluid::FluidRiemannState left{
            .tau = basis_eval<Interface::Right>(phi, state, i - 1,
                                                state_var::specific_volume),
            .v = basis_eval<Interface::Right>(phi, state, i - 1,
                                              state_var::velocity),
            .p = derived(i - 1, nq + 1, idx_pressure),
            .cs = derived(i - 1, nq + 1, idx_sound_speed)};
        const fluid::FluidRiemannState right{
            .tau = basis_eval<Interface::Left>(phi, state, i,
                                               state_var::specific_volume),
            .v = basis_eval<Interface::Left>(phi, state, i, state_var::velocity),
            .p = derived(i, 0, idx_pressure),
            .cs = derived(i, 0, idx_sound_speed)};
        const double vstar = fluid::numerical_flux_fluid_with_boundary(
                                 i, ib.s, ib.e + 1, fluid_bcs, left, right)
                                 .u;
        const double tolerance =
            frame_velocity_tolerance * std::max(left.cs, right.cs);
        n += std::abs(vstar - interface(i, idx_vstar)) > tolerance;
        interface(i, idx_vstar) = vstar;
        // The halo faces, as hydro sets them.
        if (i == ib.s) {
          interface(0, idx_vstar) = vstar;
        } else if (i == ib.e + 1) {
          interface(ib.e + 2, idx_vstar) = vstar;
        }
      },
      Kokkos::Sum<int>(changed_faces));
  return changed + changed_faces != 0;
}

// The outer convergence check: the residual of an inner-converged candidate
// with raw constitutive data and the frame velocity of the candidate. It also
// sets stale when a frozen opacity differs from the raw data or the frame
// velocity changed. Acceptance leaves the shared Saha fields at this state.
// Return success, otherwise the failure reason.
auto ImplicitRadiationMomentsPackage::check_outer_residual(SolveContext &ctx,
                                                           OuterCheck &check)
    -> SolveResult {
  auto &stage = ctx.stage;
  auto &s = scratch_;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  if (!refresh_raw_constitutive(stage)) {
    return std::unexpected(NewtonFailure::InadmissibleState);
  }
  check.frame_velocity_changed = refresh_frame_velocity(stage);
  auto raw = s.raw;
  auto temperature = s.temperature;
  auto u = s.state;
  detail::temperature_from_lambda(s.eos_lambda, temperature, ib, nq);
  if (hybrid_) {
    compute_sipg_coefficients(stage, raw.rosseland);
  }
  solver_residual(ctx, s.trial_residual, u, temperature, raw);
  check.residual_max =
      math::linalg::weighted_max_norm(s.trial_residual, s.residual_scale);
  check.residual_rms =
      math::linalg::weighted_rms_norm(s.trial_residual, s.residual_scale);
  if (!std::isfinite(check.residual_max)) {
    return std::unexpected(NewtonFailure::NonfiniteResidual);
  }
  auto frozen = s.frozen;
  int changed = 0;
  athelas::par_reduce(
      DEFAULT_LOOP_PATTERN, "Raw opacity change", DevExecSpace(), ib.s, ib.e, 0,
      nq + 1,
      KOKKOS_LAMBDA(int i, int q, int &n) {
        n += frozen.planck(i, q) != raw.planck(i, q) ||
             frozen.rosseland(i, q) != raw.rosseland(i, q);
      },
      Kokkos::Sum<int>(changed));
  check.stale = changed != 0 || check.frame_velocity_changed;
  return {};
}

// The total Newton correction of a checked candidate: the Newton step of
// the full problem at the candidate, with the raw data. It measures the
// distance to the root in state units, which the scaled residual does not do
// in stiff cells. With current frozen data and a direction at the candidate,
// it is the last correction of the inner solve. Otherwise solve for it. The
// solve leaves the direction in solver_.b. Return success, otherwise the
// failure reason.
auto ImplicitRadiationMomentsPackage::outer_correction(SolveContext &ctx,
                                                       OuterCheck &check)
    -> SolveResult {
  auto &stage = ctx.stage;
  auto &s = scratch_;
  if (!check.stale && ctx.correction_current) {
    check.correction_max = ctx.correction_max;
  } else {
    assemble_physical_jacobian(ctx, s.raw);
    transform_jacobian(stage);
    if (auto result = solve_correction(ctx, s.trial_residual); !result) {
      return result;
    }
    check.correction_max =
        math::linalg::weighted_max_norm(s.correction, s.variable_scale);
  }
  if (!std::isfinite(check.correction_max)) {
    return std::unexpected(NewtonFailure::NonfiniteDirection);
  }
  return {};
}

auto ImplicitRadiationMomentsPackage::compute_candidate_saha_state(
    AthelasArray3D<double> candidate, StageData &stage_data) -> bool {
  const auto &mesh = stage_data.mesh();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const IndexRange qb(mesh.n_nodes());
  auto evolved = stage_data.get_field("evolved");
  const auto indices = detail::state_indices(stage_data);
  const int idx_tau = indices[state_var::specific_volume];
  // The Saha solve reads the fluid state from the evolved field. These are
  // the columns that the candidate replaces there.
  constexpr Kokkos::Array<int, 4> moved = {
      state_var::velocity, state_var::total_energy, state_var::rad_energy,
      state_var::rad_flux};

  // The Saha state depends on (tau, v, e) at the nodes. The outer residual
  // check usually refreshes the state that the last trial decode solved.
  auto &s = scratch_;
  auto cache = s.saha_candidate;
  if (s.saha_cache_active && s.saha_candidate_valid) {
    int changed = 0;
    athelas::par_reduce(
        DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Coupled Saha :: Compare",
        DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
        KOKKOS_LAMBDA(const int i, const int q, int &n) {
          n += cache(i, q, 0) != evolved(i, q, idx_tau) ||
               cache(i, q, 1) != candidate(i, q, state_var::velocity) ||
               cache(i, q, 2) != candidate(i, q, state_var::total_energy);
        },
        Kokkos::Sum<int>(changed));
    if (changed == 0) {
      return true;
    }
  }
  s.saha_candidate_valid = false;

  auto entry = saha_entry_;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Coupled Saha :: Load",
      DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
      KOKKOS_LAMBDA(const int i, const int q) {
        for (int k = 0; k < 4; ++k) {
          entry(i, q, k) = evolved(i, q, indices[moved[k]]);
          evolved(i, q, indices[moved[k]]) = candidate(i, q, moved[k]);
        }
      });
  const auto saha =
      atom::try_compute_temperature_with_saha<eos::EOSInversion::Sie>(
          stage_data, mesh,
          {.coupled_cv = s.coupled_cv,
           .coupled_cv_temperature = s.coupled_cv_temperature});
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Coupled Saha :: Restore",
      DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
      KOKKOS_LAMBDA(const int i, const int q) {
        for (int k = 0; k < 4; ++k) {
          evolved(i, q, indices[moved[k]]) = entry(i, q, k);
        }
      });
  if (!saha) {
    return false;
  }
  if (!s.saha_cache_active) {
    return true;
  }
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Coupled Saha :: Keep",
      DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
      KOKKOS_LAMBDA(const int i, const int q) {
        cache(i, q, 0) = evolved(i, q, idx_tau);
        cache(i, q, 1) = candidate(i, q, state_var::velocity);
        cache(i, q, 2) = candidate(i, q, state_var::total_energy);
      });
  s.saha_candidate_valid = true;
  return true;
}

// Capture the raw opacities and EOS lambda at a candidate, after a coupled
// temperature/Saha solve when ionization is enabled.
auto ImplicitRadiationMomentsPackage::refresh_raw_constitutive(
    StageData &stage, const bool flux_limiter) -> bool {
  const auto &mesh = stage.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const auto &eos = stage.eos();
  const auto &opac = stage.opac();
  auto derived = stage.get_field("derived");
  auto phi = stage.basis().phi();
  auto u = scratch_.state;
  auto raw = scratch_.raw;
  auto eos_lambda = scratch_.eos_lambda;
  const int it = stage.var_index("derived", "gas_temperature");
  const int irho = stage.var_index("derived", "density");
  const bool ionized = stage.enabled("ionization");
  const bool composition = stage.enabled("composition") || ionized;
  AthelasArray3D<double> bulk;
  if (composition) {
    bulk = stage.get_field("bulk_composition");
  }
  if (ionized && !compute_candidate_saha_state(u, stage)) {
    return false;
  }

  const auto saha = ionized ? detail::SahaLambdaViews::from(stage)
                            : detail::SahaLambdaViews{};

  int invalid = 0;
  athelas::par_reduce(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: raw physics", DevExecSpace(),
      ib.s, ib.e, 0, nq + 1,
      KOKKOS_LAMBDA(int i, int q, int &bad) {
        const double rho =
            1.0 / basis::basis_eval(phi, u, i, state_var::specific_volume, q);
        const double sie = fluid::specific_internal_energy_at_point(
            phi, u, i, q, nq, state_var::velocity, state_var::total_energy);
        eos::EOSLambda lambda;
        if (ionized) {
          saha.fill(lambda.ptr(), i, q);
          lambda.data[eos::EOS_LAMBDA_TEMPERATURE] = derived(i, q, it);
        }

        const double temperature = ionized ? derived(i, q, it)
                                           : eos::temperature_from_density_sie(
                                                 eos, rho, sie, lambda.ptr());
        lambda.data[eos::EOS_LAMBDA_TEMPERATURE] = temperature;
        derived(i, q, it) = temperature;
        derived(i, q, irho) = rho;
        const double emin = eos::min_sie(eos, rho, lambda.ptr());
        const double reconstructed = eos::sie_from_density_temperature(
            eos, rho, temperature, lambda.ptr());
        const int bad_eos = !std::isfinite(temperature) || !(rho > 0.0) ||
                            sie < emin || !std::isfinite(reconstructed) ||
                            std::abs(reconstructed - sie) >
                                detail::eos_inversion_tol *
                                    std::max(std::abs(sie), std::abs(emin));
        bad += bad_eos;
        const double X = composition ? bulk(i, q, 0) : 0.0;
        const double Z = composition ? bulk(i, q, 2) : 0.0;
        raw.planck(i, q) =
            opac.planck_mean(rho, temperature, X, Z, lambda.ptr());
        raw.rosseland(i, q) =
            opac.rosseland_mean(rho, temperature, X, Z, lambda.ptr());
        bad += !std::isfinite(raw.planck(i, q)) || raw.planck(i, q) < 0.0 ||
               !std::isfinite(raw.rosseland(i, q)) || raw.rosseland(i, q) < 0.0;
        for (int k = 0; k < eos::EOS_LAMBDA_SIZE; ++k) {
          eos_lambda(i, q, k) = lambda.data[k];
        }
      },
      Kokkos::Sum<int>(invalid));
  // Thick-limit flux limiter (Wilson sum form). The stiff limit of the M1
  // flux equation is Fick's law, which exceeds free streaming across an
  // unresolved front. Adding theta |dEr/dr| / (3 Er) to kappa_R rho in the
  // sources gives Fr = -c dEr/dr / (3 kappa_R rho + |dEr/dr| / Er) at
  // theta = 1, so |Fr| <= c Er in the thick limit. The energy source carries
  // the work of the limited radiation force. The energy transport sees the
  // limiter only through the M1 part (1 - theta) F_0: the SIPG part keeps the
  // unlimited D = c / (3 kappa_R rho). The gradient is the larger one-sided
  // jump of the cell-mean volumetric energy. theta (the SIPG thick weight)
  // keeps optically thin cells pure M1. The limiter is evaluated once per
  // implicit solve, from the starting state, and held fixed: an opacity that
  // moved between outer sweeps would keep the constitutive fixed point from
  // settling.
  // theta must come from this state. A theta left from the previous solve is
  // not in a checkpoint, so a restart would not reproduce the run.
  if (flux_limiter && raw.limiter_opacity.extent(0) != 0 && invalid == 0) {
    compute_sipg_coefficients(stage, raw.rosseland);
    auto limiter_opacity = raw.limiter_opacity;
    auto theta = sipg_.theta_cell;
    auto width = mesh.widths();
    auto weight = mesh.weights();
    // Cell means of the density and the volumetric radiation energy. Divide
    // by the weight sum: the computed weights sum to one only to rounding.
    const auto cell_mean = [=] KOKKOS_FUNCTION(auto value) {
      double sum = 0.0, total = 0.0;
      for (int q = 0; q < nq; ++q) {
        sum += weight(q) * value(q);
        total += weight(q);
      }
      return sum / total;
    };
    const auto mean_density = [=] KOKKOS_FUNCTION(int i) {
      return cell_mean(
          [=](int q) { return 1.0 / u(i, q, state_var::specific_volume); });
    };
    const auto mean_energy = [=] KOKKOS_FUNCTION(int i) {
      return cell_mean([=](int q) {
        return u(i, q, state_var::rad_energy) /
               u(i, q, state_var::specific_volume);
      });
    };
    athelas::par_for(
        DEFAULT_FLAT_LOOP_PATTERN, "Thick flux limiter", DevExecSpace(), ib.s,
        ib.e, KOKKOS_LAMBDA(int i) {
          const double e = mean_energy(i);
          double gradient = 0.0;
          for (int side = -1; side <= 1; side += 2) {
            const int n = i + side;
            if (n < ib.s || n > ib.e) {
              continue;
            }
            gradient = std::max(gradient, std::abs(mean_energy(n) - e) /
                                              (0.5 * (width(i) + width(n))));
          }
          const double value =
              e > 0.0 ? theta(i) * gradient / (3.0 * mean_density(i) * e) : 0.0;
          for (int q = 0; q < nq + 2; ++q) {
            limiter_opacity(i, q) = value;
          }
        });
  }
  return invalid == 0;
}

// Freeze the raw constitutive data of the last refresh: the inner solve then
// uses exactly the data the refresh produced.
void ImplicitRadiationMomentsPackage::freeze_raw_constitutive() {
  auto frozen = scratch_.frozen;
  auto raw = scratch_.raw;
  Kokkos::deep_copy(frozen.planck, raw.planck);
  Kokkos::deep_copy(frozen.rosseland, raw.rosseland);
  if (raw.limiter_opacity.extent(0) != 0) {
    Kokkos::deep_copy(frozen.limiter_opacity, raw.limiter_opacity);
  }
}

// Freeze the constitutive data and the transport coefficients at the state U
// (evolved-field columns), with the temperature that the refresh stores in the
// EOS lambda. The implicit operator can then be evaluated at U outside an
// implicit solve.
auto ImplicitRadiationMomentsPackage::freeze_constitutive_at(
    StageData &stage, AthelasArray3D<double> U) -> bool {
  const auto &mesh = stage.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const auto indices = detail::state_indices(stage);
  auto u = scratch_.state;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Freeze constitutive state", DevExecSpace(), 0,
      static_cast<int>(u.extent(0)) - 1, 0, nq - 1,
      KOKKOS_LAMBDA(int i, int q) {
        for (int k = 0; k < state_var::nvars; ++k) {
          u(i, q, k) = U(i, q, indices[k]);
        }
      });
  if (!refresh_raw_constitutive(stage, true)) {
    return false;
  }
  freeze_raw_constitutive();
  detail::temperature_from_lambda(scratch_.eos_lambda, scratch_.temperature, ib,
                                  nq);
  if (hybrid_) {
    compute_sipg_coefficients(stage, scratch_.frozen.rosseland);
  }
  return true;
}
} // namespace athelas::radiation
