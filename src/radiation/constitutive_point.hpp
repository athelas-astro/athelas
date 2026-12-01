#pragma once

/**
 * @file constitutive_point.hpp
 * @brief The thermodynamic state at one point of a cell, as the constitutive
 * refresh of the implicit radiation solve evaluates it.
 */

#include <algorithm>
#include <cmath>

#include "basis/polynomial_basis.hpp"
#include "eos/eos_variant.hpp"
#include "fluid/thermodynamic_reconstruction.hpp"
#include "radiation/implicit_moments_solver.hpp"

namespace athelas::radiation::detail {

// The state of one point of a cell: a node (q = 1 .. nq) or a face (q = 0 or
// nq + 1).
struct ConstitutivePoint {
  double rho = 0.0;
  double sie = 0.0;
  double temperature = 0.0;
  double sie_min = 0.0;
  double sie_of_temperature = 0.0;
  eos::EOSLambda lambda;
  bool admissible = false;
};

// The state at point q from the internal energy there. temperature is the
// solved temperature at q when ionization is on (from the coupled Saha
// solve), and ignored otherwise.
template <typename Phi, typename State, typename Saha>
KOKKOS_INLINE_FUNCTION auto
point_from_energy(const eos::EOS &eos, const Phi &phi, const State &u,
                  const Saha &saha, const bool ionized,
                  const double temperature, const int i, const int q,
                  const int nq) -> ConstitutivePoint {
  ConstitutivePoint point;
  point.rho = 1.0 / basis::basis_eval(phi, u, i, state_var::specific_volume, q);
  point.sie = fluid::specific_internal_energy_at_point(
      phi, u, i, q, nq, state_var::velocity, state_var::total_energy);
  if (ionized) {
    saha.fill(point.lambda.ptr(), i, q);
  }
  point.temperature =
      ionized ? temperature
              : eos::temperature_from_density_sie(eos, point.rho, point.sie,
                                                  point.lambda.ptr());
  point.lambda.data[eos::EOS_LAMBDA_TEMPERATURE] = point.temperature;
  point.sie_min = eos::min_sie(eos, point.rho, point.lambda.ptr());
  point.sie_of_temperature = eos::sie_from_density_temperature(
      eos, point.rho, point.temperature, point.lambda.ptr());
  point.admissible = std::isfinite(point.temperature) && point.rho > 0.0 &&
                     point.sie >= point.sie_min &&
                     std::isfinite(point.sie_of_temperature) &&
                     std::abs(point.sie_of_temperature - point.sie) <=
                         eos_inversion_tol * std::max(std::abs(point.sie),
                                                      std::abs(point.sie_min));
  return point;
}

// The state at face q from a face temperature: e = e(rho, T) at the face
// density. temperature is the face temperature and must match the Saha state
// of the face when ionization is on.
template <typename Phi, typename State, typename Saha>
KOKKOS_INLINE_FUNCTION auto
point_from_temperature(const eos::EOS &eos, const Phi &phi, const State &u,
                       const Saha &saha, const bool ionized,
                       const double temperature, const int i, const int q)
    -> ConstitutivePoint {
  ConstitutivePoint point;
  point.rho = 1.0 / basis::basis_eval(phi, u, i, state_var::specific_volume, q);
  point.temperature = temperature;
  if (ionized) {
    saha.fill(point.lambda.ptr(), i, q);
  }
  point.lambda.data[eos::EOS_LAMBDA_TEMPERATURE] = point.temperature;
  point.sie_min = eos::min_sie(eos, point.rho, point.lambda.ptr());
  point.sie_of_temperature = eos::sie_from_density_temperature(
      eos, point.rho, point.temperature, point.lambda.ptr());
  point.sie = point.sie_of_temperature;
  point.admissible = std::isfinite(point.temperature) && point.rho > 0.0 &&
                     std::isfinite(point.sie);
  return point;
}

// The state at point q of cell i. A node is an unknown: its state comes from
// its internal energy.
//
// A face is an evaluation point: within the solve its state sets only the
// face opacity of the SIPG diffusivity, which exists at interior faces only.
// An interior face takes its temperature from the nodes, by extrapolating
// ln T, not from an extrapolated internal energy: where the cell holds an
// ionization front, the ionization energy makes e nonlinear, while T
// stays smooth. With ionization, the face Saha state is the one at that
// temperature (atom::compute_face_saha_states).
//
// A face whose own state is not usable takes the whole state of its adjacent
// node: a domain boundary face (boundary_face), which no SIPG term reads, and
template <typename Phi, typename State, typename Saha, typename Temperature>
KOKKOS_INLINE_FUNCTION auto
constitutive_point(const eos::EOS &eos, const Phi &phi, const State &u,
                   const Saha &saha, const bool ionized,
                   const Temperature &temperature, const int i, const int q,
                   const int nq, const bool boundary_face)
    -> ConstitutivePoint {
  const bool face = (q == 0) || (q == nq + 1);
  if (!face) {
    return point_from_energy(eos, phi, u, saha, ionized, temperature(q), i, q,
                             nq);
  }
  if (!boundary_face) {
    const double face_temperature = fluid::face_temperature_from_nodes(
        phi, temperature, i, q, nq, eos::temperature_floor(eos));
    const auto point = point_from_temperature(eos, phi, u, saha, ionized,
                                              face_temperature, i, q);
    if (point.admissible) {
      return point;
    }
  }
  const int node = (q == 0) ? 1 : nq;
  auto point = point_from_energy(eos, phi, u, saha, ionized, temperature(node),
                                 i, node, nq);
  point.admissible = true;
  return point;
}

} // namespace athelas::radiation::detail
