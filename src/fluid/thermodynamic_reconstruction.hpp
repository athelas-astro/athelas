#pragma once

#include <algorithm>
#include <cmath>

#include "Kokkos_Core.hpp"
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

/**
 * @brief Return the temperature at a face from the nodal temperatures.
 *
 * Extrapolate ln T with the nodal basis, and take the larger of the result
 * and floor. The temperature is smooth across an ionization front, where the
 * internal energy is not: the ionization energy can change e by large factors
 * inside one cell. ln T keeps the face temperature positive.
 */
template <typename PhiView, typename NodeTemperature>
  requires(!Kokkos::is_view<NodeTemperature>::value)
KOKKOS_INLINE_FUNCTION auto
face_temperature_from_nodes(const PhiView &phi,
                            const NodeTemperature &node_temperature,
                            const int cell, const int q, const int n_nodes,
                            const double floor = 0.0) -> double {
  double log_temperature = 0.0;
  for (int p = 0; p < n_nodes; ++p) {
    log_temperature += phi(cell, q, p) * std::log(node_temperature(p + 1));
  }
  // std::max(nan, floor) is nan, so a NaN reaches the caller's checks.
  return std::max(std::exp(log_temperature), floor);
}

/**
 * @brief Return the temperature at a face from the temperatures stored in
 *        field(cell, p, var) at the nodes p = 1 .. n_nodes.
 */
template <typename PhiView, typename FieldView>
  requires Kokkos::is_view<FieldView>::value
KOKKOS_INLINE_FUNCTION auto
face_temperature_from_nodes(const PhiView &phi, const FieldView &field,
                            const int var, const int cell, const int q,
                            const int n_nodes, const double floor = 0.0)
    -> double {
  return face_temperature_from_nodes(
      phi, [&](const int p) { return field(cell, p, var); }, cell, q, n_nodes,
      floor);
}

} // namespace athelas::fluid
