#pragma once

#include "geometry/mesh.hpp"
#include "interface/state.hpp"

namespace athelas::diagnostics {

// Photosphere location and photospheric light-curve components. When no tau
// crossing is found, found is false, cell is -1, and the doubles are NaN.
struct PhotosphereDiagnostics {
  double radius;
  int cell;
  bool found;
  double photospheric_luminosity;
  double exterior_radioactive_luminosity;
};

// One shock found by the shock search. When no compression reaches the
// strength threshold, radius and strength are NaN and cell is -1.
struct ShockLocation {
  double radius;
  double cell;
  double strength; // dimensionless: velocity jump / sound speed
};

// The innermost and the outermost shock.
struct ShockResult {
  ShockLocation inner;
  ShockLocation outer;
};

// Fill the registered "diagnostics" optical_depth field with the Rosseland
// optical depth integrated inward from the outer boundary.
// Host-side sequential integral — call only at output cadence.
void compute_optical_depth(const MeshState &mesh_state, const Mesh &mesh);

// Locate the photosphere (tau == tau_target) from the optical_depth field,
// and estimate the light curve there. L is the cell-average luminosity
//   L_i = 4 pi r_i^2 (integral of F dV) / (integral of dV)
// interpolated linearly in radius between around R_ph.
// Also report the radioactive heating deposited exterior to the photosphere
[[nodiscard]] auto photosphere_diagnostics(const MeshState &mesh_state,
                                           const Mesh &mesh, double tau_target)
    -> PhotosphereDiagnostics;

// Positions of the inner and the outer boundary of the domain: the inner face
// of the first and the outer face of the last interior cell. In spherical
// geometry these are radii.
struct BoundaryRadii {
  double inner;
  double outer;
};
[[nodiscard]] auto boundary_radii(const Mesh &mesh) -> BoundaryRadii;

// Cell-average luminosity in the outermost interior cell. This is
// the luminosity that leaves the grid.
[[nodiscard]] auto outer_luminosity(const MeshState &mesh_state,
                                    const Mesh &mesh) -> double;

// Total radioactive power deposited on the grid. NaN when the nickel package
// has not published specific_nickel_heating_rate.
[[nodiscard]] auto total_radioactive_heating(const MeshState &mesh_state,
                                             const Mesh &mesh) -> double;

// Locate the innermost and the outermost shock in the current state. A shock
// is a run of consecutive nodes and faces where the velocity compression, in
// units of the local sound speed, is at least min_strength; it is reported at
// its strongest point. Host-side; call only at output cadence.
[[nodiscard]] auto detect_shocks(const MeshState &mesh_state, const Mesh &mesh,
                                 double min_strength) -> ShockResult;

} // namespace athelas::diagnostics
