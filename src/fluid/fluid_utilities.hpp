#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <tuple>

#include "Kokkos_Macros.hpp"

#include "bc/boundary_conditions_base.hpp"
#include "geometry/mesh.hpp"
#include "math/utils.hpp"

namespace athelas::fluid {

/**
 * @struct FluidRiemannState
 * @brief Holds the state (i.e., left or right) for the fluid Riemann solver.
 * @note Contains specific volume, velocity, pressure, sound speed.
 */
struct FluidRiemannState {
  double tau;
  double v;
  double p;
  double cs;
};

struct FluidNumericalFlux {
  double u;
  double p;
};

KOKKOS_INLINE_FUNCTION
auto flux_fluid(const double V, const double P)
    -> std::tuple<double, double, double> {
  return {-V, P, P * V};
}

/**
 * Gudonov style numerical flux. Constructs v* and p* states.
 **/
KOKKOS_INLINE_FUNCTION
auto numerical_flux_gudonov(const FluidRiemannState &left,
                            const FluidRiemannState &right)
    -> std::tuple<double, double> {
  const double pL = left.p;
  const double pR = right.p;
  const double vL = left.v;
  const double vR = right.v;
  const double zL = left.cs / left.tau;
  const double zR = right.cs / right.tau;
  assert(pL > 0.0 && pR > 0.0 && "numerical_flux_gudonov :: negative pressure");
  const double Flux_U = (pL - pR + zR * vR + zL * vL) / (zR + zL);
  const double Flux_P = (zR * pL + zL * pR + zL * zR * (vL - vR)) / (zR + zL);
  return {Flux_U, Flux_P};
}

/**
 * @brief Shock-aware Lagrangian impedance for one side of a Riemann problem.
 *
 * The acoustic impedance rho * cs is sufficient for a smooth flow. Across a
 * strong pressure jump or compression it can produce a negative
 * specific volume. We avoid that here.
 *
 * `pressure_jump` is the pressure on the opposite side minus the pressure on
 * this side. `velocity_jump` is always v_right - v_left.
 *
 * This is method 1, equation 42, from Chan et al., Computers & Fluids 229
 * (2021), 105056, doi:10.1016/j.compfluid.2021.105056.
 */
KOKKOS_INLINE_FUNCTION
auto positive_lagrangian_impedance(const double tau, const double cs,
                                   const double pressure_jump,
                                   const double velocity_jump) -> double {
  using math::utils::pos_part;

  assert(tau > 0.0 && "positive_lagrangian_impedance: tau must be positive");
  assert(cs > 0.0 && "positive_lagrangian_impedance: cs must be positive");

  const double rho = 1.0 / tau;
  const double acoustic = cs * rho;
  const double pressure = std::sqrt(pos_part(pressure_jump) * rho);
  const double compression = (-velocity_jump) * rho;
  constexpr double bound_margin =
      1.0 + 16.0 * std::numeric_limits<double>::epsilon();
  return std::max(acoustic, bound_margin * std::max(pressure, compression));
}

/**
 * @brief Eulerian wave speeds tau * z on the two sides of a face.
 */
struct FaceSignalSpeeds {
  double left;
  double right;
};

/**
 * @brief Signal speed on each side of a face, from the shock-aware
 *        impedances of the Riemann solver.
 *
 * The speed on one side bounds the cell on that side only: the acoustic part
 * is its sound speed, the compression part |dv| keeps the faces from
 * crossing in one step, and the pressure part sqrt(dp tau) bounds the face
 * displacement from the pressure kick.
 */
KOKKOS_INLINE_FUNCTION
auto positive_lagrangian_side_speeds(const FluidRiemannState &left,
                                     const FluidRiemannState &right)
    -> FaceSignalSpeeds {
  const double pressure_jump = right.p - left.p;
  const double velocity_jump = right.v - left.v;
  const double z_left = positive_lagrangian_impedance(
      left.tau, left.cs, pressure_jump, velocity_jump);
  const double z_right = positive_lagrangian_impedance(
      right.tau, right.cs, -pressure_jump, velocity_jump);
  return {.left = left.tau * z_left, .right = right.tau * z_right};
}

/**
 * @brief Maximum physical signal speed for the Riemann solver.
 */
KOKKOS_INLINE_FUNCTION
auto positive_lagrangian_signal_speed(const FluidRiemannState &left,
                                      const FluidRiemannState &right)
    -> double {
  const auto [speed_left, speed_right] =
      positive_lagrangian_side_speeds(left, right);
  return std::max(speed_left, speed_right);
}

/**
 * @brief Contact velocity of the Lagrangian Riemann problem,
 *   v* = (z_L v_L + z_R v_R - (p_R - p_L)) / (z_L + z_R),
 * with the impedances z of the two sides.
 */
KOKKOS_INLINE_FUNCTION
auto contact_velocity(const double z_left, const double z_right,
                      const double v_left, const double v_right,
                      const double p_left, const double p_right) -> double {
  const double inv_z_sum = 1.0 / (z_left + z_right);
  return (-(p_right - p_left) + z_right * v_right + z_left * v_left) *
         inv_z_sum;
}

/**
 * @brief Positivity preserving Lagrangian Godunov flux.
 *
 * Constructs the common interface velocity v* and pressure p*. The nonlinear
 * impedances keep the intermediate specific volumes positive. The acoustic
 * solver is recovered in smooth flow.
 */
KOKKOS_INLINE_FUNCTION
auto numerical_flux_gudonov_positivity(const FluidRiemannState &left,
                                       const FluidRiemannState &right)
    -> std::tuple<double, double> {
  const double tauL = left.tau;
  const double tauR = right.tau;
  const double vL = left.v;
  const double vR = right.v;
  const double pL = left.p;
  const double pR = right.p;
  const double csL = left.cs;
  const double csR = right.cs;

  assert(tauL > 0.0 && tauR > 0.0 &&
         "numerical_flux_gudonov_positivity :: nonpositive specific volume");
  assert(csL > 0.0 && csR > 0.0 &&
         "numerical_flux_gudonov_positivity :: nonpositive sound speed");
  assert(pL > 0.0 && pR > 0.0 &&
         "numerical_flux_gudonov_positivity :: nonpositive pressure");

  const double pRmL = pR - pL; // [[p]]
  const double vRmL = vR - vL; // [[v]]
  const double zL = positive_lagrangian_impedance(tauL, csL, pRmL, vRmL);
  const double zR = positive_lagrangian_impedance(tauR, csR, -pRmL, vRmL);
  const double z_sum = zL + zR;
  const double inv_z_sum = 1.0 / z_sum;

  const double v_star = contact_velocity(zL, zR, vL, vR, pL, pR);
  const double p_star = (zR * pL + zL * pR + zL * zR * (vL - vR)) * inv_z_sum;
  return {v_star, p_star};
}

KOKKOS_INLINE_FUNCTION
auto boundary_flux(const Boundary side, const bc::BcType type,
                   const FluidRiemannState &interior,
                   const FluidRiemannState &exterior,
                   const double surface_pressure = 0.0,
                   const bool surface_rarefaction = false)
    -> FluidNumericalFlux {
  switch (type) {
  case bc::BcType::Outflow:
    return {.u = interior.v, .p = interior.p};
  case bc::BcType::Surface: {
    // Free surface against an external pressure: the acoustic Riemann
    // solution with no impedance on the outside. The face carries the
    // external pressure and moves at the trace velocity plus the rarefaction
    // speed (p_interior - p_surface) / z.
    if (!surface_rarefaction) {
      return {.u = interior.v, .p = surface_pressure};
    }
    const double z = interior.cs / interior.tau;
    const double sign = (side == Boundary::Exterior) ? 1.0 : -1.0;
    const double du = (z > 0.0 && std::isfinite(z))
                          ? sign * (interior.p - surface_pressure) / z
                          : 0.0;
    return {.u = interior.v + du, .p = surface_pressure};
  }

  case bc::BcType::Reflecting: {
    const FluidRiemannState wall{.tau = interior.tau,
                                 .v = -interior.v,
                                 .p = interior.p,
                                 .cs = interior.cs};
    const auto flux = (side == Boundary::Interior)
                          ? numerical_flux_gudonov_positivity(wall, interior)
                          : numerical_flux_gudonov_positivity(interior, wall);
    return {.u = 0.0, .p = std::get<1>(flux)};
  }

  case bc::BcType::Periodic: {
    const auto flux =
        (side == Boundary::Interior)
            ? numerical_flux_gudonov_positivity(exterior, interior)
            : numerical_flux_gudonov_positivity(interior, exterior);
    return {.u = std::get<0>(flux), .p = std::get<1>(flux)};
  }

  case bc::BcType::Marshak:
  case bc::BcType::InteriorFlux:
  case bc::BcType::FreeStreaming:
  case bc::BcType::Null:
    break; // radiation-only / invalid for fluid — excluded by runtime
           // validation. No default: a new BcType must be handled explicitly.
  }
  return {.u = 0.0, .p = 0.0};
}

KOKKOS_INLINE_FUNCTION
auto numerical_flux_fluid_with_boundary(
    const int face, const int inner_face, const int outer_face,
    const Kokkos::Array<bc::BoundaryConditionData, 2> &bcs,
    const FluidRiemannState &left, const FluidRiemannState &right)
    -> FluidNumericalFlux {
  if (face == inner_face) {
    return boundary_flux(Boundary::Interior, bcs[0].type, right, left,
                         bcs[0].surface_pressure, bcs[0].surface_rarefaction);
  }
  if (face == outer_face) {
    return boundary_flux(Boundary::Exterior, bcs[1].type, left, right,
                         bcs[1].surface_pressure, bcs[1].surface_rarefaction);
  }

  const auto [flux_u, flux_p] = numerical_flux_gudonov_positivity(left, right);
  return {.u = flux_u, .p = flux_p};
}

/**
 * @brief Signal speed on each side of a face, with the boundary faces.
 *
 * At a reflecting wall the exterior side is the mirrored interior state. At
 * the other boundaries each side has its sound speed.
 */
KOKKOS_INLINE_FUNCTION
auto fluid_side_speeds_with_boundary(
    const int face, const int inner_face, const int outer_face,
    const Kokkos::Array<bc::BoundaryConditionData, 2> &bcs,
    const FluidRiemannState &left, const FluidRiemannState &right)
    -> FaceSignalSpeeds {
  if (face == inner_face) {
    if (bcs[0].type == bc::BcType::Reflecting) {
      const FluidRiemannState wall{
          .tau = right.tau, .v = -right.v, .p = right.p, .cs = right.cs};
      return positive_lagrangian_side_speeds(wall, right);
    }
    if (bcs[0].type == bc::BcType::Periodic) {
      return positive_lagrangian_side_speeds(left, right);
    }
    return {.left = left.cs, .right = right.cs};
  }

  if (face == outer_face) {
    if (bcs[1].type == bc::BcType::Reflecting) {
      const FluidRiemannState wall{
          .tau = left.tau, .v = -left.v, .p = left.p, .cs = left.cs};
      return positive_lagrangian_side_speeds(left, wall);
    }
    if (bcs[1].type == bc::BcType::Periodic) {
      return positive_lagrangian_side_speeds(left, right);
    }
    return {.left = left.cs, .right = right.cs};
  }

  return positive_lagrangian_side_speeds(left, right);
}

} // namespace athelas::fluid
