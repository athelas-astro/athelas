#pragma once

#include "Kokkos_Macros.hpp"
#include "constants.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"

namespace athelas::atom {

void paczynski_terms(const StageData &stage_data, int ix, int node,
                     double *lambda);

/**
 * Accumulate isotope mass fractions into the bulk H/He abundances used by
 * opacity models. All isotopes with the same nuclear charge contribute.
 */
KOKKOS_INLINE_FUNCTION
void accumulate_bulk_hydrogen_helium(const int charge,
                                     const double mass_fraction,
                                     double &hydrogen, double &helium) {
  if (charge == 1) {
    hydrogen += mass_fraction;
  } else if (charge == 2) {
    helium += mass_fraction;
  }
}

/**
 * @brief Number of nuclei per unit mass for one species.
 */
KOKKOS_INLINE_FUNCTION
auto element_number_per_mass(const double mass_frac,
                             const double inv_atomic_mass) -> double {
  return mass_frac * inv_atomic_mass * constants::N_A;
}

/**
 * @brief Number density of atomic species in cm^{-3}.
 */
KOKKOS_INLINE_FUNCTION
auto element_number_density(const double mass_frac,
                            const double inv_atomic_mass, const double rho)
    -> double {
  return rho * element_number_per_mass(mass_frac, inv_atomic_mass);
}

/**
 * @brief Fill derived composition quantities
 *
 * Currently, fills number densities and electron fraction.
 */
void fill_derived_comps(StageData &stage_data, const Mesh *mesh);

} // namespace athelas::atom
