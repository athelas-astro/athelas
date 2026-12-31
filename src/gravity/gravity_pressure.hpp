/**
 * @file gravity_pressure.hpp
 * --------------
 *
 * @brief The gravity pressure Pi on a mesh: the discrete variational
 *        derivative of the gravitational potential energy W_h with respect to
 *        the specific volume. Shared by the gravity package and the discrete
 *        hydrostatic equilibrium initializer.
 **/

#pragma once

#include "basic_types.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "loop_layout.hpp"
#include "utils/constants.hpp"

namespace athelas::gravity {

// Fill `pressure` on the interior cells with the pressure Q
// of dQ/dr = rho a, Q = 0 at the outer face, for a body acceleration a.
// accel(i, q) is a device callable that returns a at node q of cell i.
//
// Q is the discrete adjoint of Mesh::reconstruct_mesh, the map from tau to
// the spherical volume coordinate X with tangent J: M Q = J^T M (-a / A). It
// is an inward (outer -> inner) prefix scan whose face accumulator is the
// contribution of all exterior cells, plus the transpose of the within-cell
// node placement (high-order integration matrix, or the frozen mass-fraction
// fallback).
template <class Accel>
inline void hydrostatic_pressure(const Mesh &mesh, const Accel accel,
                                 AthelasArray2D<double> pressure,
                                 const char *label) {
  const int nNodes = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());

  auto sqrt_gm = mesh.sqrt_gm();
  auto dm_deta = mesh.dm_deta();
  auto enclosed_mass = mesh.enclosed_mass();
  auto weights = mesh.weights();

  const auto high_order = mesh.node_placement_high_order();
  const auto integration_matrix = mesh.integration_matrix();
  athelas::par_scan(
      DEFAULT_FLAT_LOOP_PATTERN, label, DevExecSpace(), ib.s, ib.e,
      KOKKOS_LAMBDA(const int k, double &lambda_right, const bool is_final) {
        const int i = ib.e - (k - ib.s);
        Kokkos::Array<double, MAX_ORDER> a;
        double cell_adjoint = 0.0;
        for (int q = 0; q < nNodes; ++q) {
          a[q] = -weights(q) * dm_deta(i, q) * accel(i, q) / sqrt_gm(i, q + 1);
          cell_adjoint += a[q];
        }

        if (is_final) {
          const bool ho = high_order(i) != 0;
          const double mass_left = enclosed_mass(i, 0);
          const double mass_width = enclosed_mass(i, nNodes + 1) - mass_left;
          pressure(i, nNodes + 1) = lambda_right;
          for (int p = 0; p < nNodes; ++p) {
            double local_adjoint = 0.0;
            if (ho) {
              for (int q = 0; q < nNodes; ++q) {
                local_adjoint += integration_matrix(q, p) * a[q];
              }
              pressure(i, p + 1) = lambda_right + local_adjoint / weights(p);
            } else {
              for (int q = 0; q < nNodes; ++q) {
                const double theta =
                    (mass_width > 0.0)
                        ? Kokkos::clamp((enclosed_mass(i, q + 1) - mass_left) /
                                            mass_width,
                                        0.0, 1.0)
                        : 0.5;
                local_adjoint += theta * a[q];
              }
              pressure(i, p + 1) = lambda_right + local_adjoint;
            }
          }
          pressure(i, 0) = lambda_right + cell_adjoint;
        }
        lambda_right += cell_adjoint;
      });
}

// The gravity pressure Pi on the interior cells with Pi = 0 at the outer face.
template <GravityModel Model>
inline void gravity_pressure(const Mesh &mesh, const double gval,
                             AthelasArray2D<double> pi_g) {
  auto r = mesh.nodal_grid();
  auto enclosed_mass = mesh.enclosed_mass();
  const auto accel = KOKKOS_LAMBDA(const int i, const int q)->double {
    if constexpr (Model == GravityModel::Spherical) {
      const double radius = r(i, q + 1);
      return -constants::G_GRAV * enclosed_mass(i, q + 1) / (radius * radius);
    }
    return -gval;
  };
  hydrostatic_pressure(mesh, accel, pi_g, "Gravity :: Adjoint pressure");
}

} // namespace athelas::gravity
