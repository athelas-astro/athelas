#pragma once

#include "Kokkos_Macros.hpp"

#include "basis/polynomial_basis.hpp"

namespace athelas::fluid {

/**
 * @brief Return the specific internal energy.
 *
 * Evaluate the specific internal energy e = E - v^2 / 2.
 * At a face we extrapolate the nodal specific internal energy
 * instead of getting the face traces for E and v and computing e.
 * The trace form E_f - v_f^2 / 2 is a difference of two extrapolated values
 * and loses accuracy where the kinetic energy dominates. The bound-enforcing
 * limiter (limit_internal_energy) keeps this extrapolated value admissible.
 */
template <typename PhiView, typename StateView>
KOKKOS_INLINE_FUNCTION auto specific_internal_energy_at_point(
    const PhiView &phi, const StateView &evolved, const int cell,
    const int q, const int n_nodes, const int idx_vel,
    const int idx_energy) -> double {
  if (q == 0 || q == n_nodes + 1) {
    double sie = 0.0;
    for (int p = 0; p < n_nodes; ++p) {
      const double vel = evolved(cell, p, idx_vel);
      const double total_energy = evolved(cell, p, idx_energy);
      const double nodal_sie = total_energy - (0.5 * vel * vel);
      sie += phi(cell, q, p) * nodal_sie;
    }
    return sie;
  }

  // interior nodes
  const double vel =
      basis::basis_eval(phi, evolved, cell, idx_vel, q);
  const double total_energy =
      basis::basis_eval(phi, evolved, cell, idx_energy, q);


  return total_energy - (0.5 * vel * vel);
}

} // namespace athelas::fluid
