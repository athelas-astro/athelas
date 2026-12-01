#include "composition/mixing.hpp"

#include <cmath>
#include <format>
#include <string_view>
#include <vector>

#include "basic_types.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "utils/constants.hpp"
#include "utils/error.hpp"

namespace athelas::composition::mixing {

auto parse_boxcar_method(const std::string_view name) -> BoxcarMethod {
  if (name == "centered") {
    return BoxcarMethod::Centered;
  }
  if (name == "sweep") {
    return BoxcarMethod::Sweep;
  }
  throw_athelas_error(std::format(
      "[boxcar] block: method must be 'centered' or 'sweep', not '{}'.", name));
}

void boxcar_mix(StageData &stage_data, const Mesh &mesh, const double delta_m,
                const int passes, const bool renormalize_totals,
                const BoxcarMethod method) {
  athelas_requires(delta_m > 0.0 && std::isfinite(delta_m),
                   "Boxcar mixing requires a finite, positive delta_m.");
  athelas_requires(passes >= 1, "Boxcar mixing requires passes >= 1.");

  const int nnodes = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const int n_cells = ib.e - ib.s + 1;

  auto mass_fractions = stage_data.mass_fractions("evolved");
  const int ncomps = static_cast<int>(mass_fractions.extent(2));
  if (ncomps <= 0 || n_cells <= 0) {
    return;
  }

  // We perform boxcar mixing on the host. The algorithm is better suited to it
  // (global window sweep) and it only happens once.
  auto x_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mass_fractions);
  auto dm_deta_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mesh.dm_deta());
  auto weights_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mesh.weights());

  // Cell masses and cell-averaged mass fractions over the interior.
  const double geometry_factor = mesh.do_geometry() ? constants::FOURPI : 1.0;
  std::vector<double> cell_mass(n_cells, 0.0);
  std::vector<double> average(static_cast<std::size_t>(n_cells) * ncomps, 0.0);
  for (int c = 0; c < n_cells; ++c) {
    const int i = c + ib.s;
    double mass = 0.0;
    for (int q = 0; q < nnodes; ++q) {
      mass += weights_h(q) * dm_deta_h(i, q);
    }

    mass *= geometry_factor;
    cell_mass[c] = mass;

    for (int e = 0; e < ncomps; ++e) {
      double weighted = 0.0;
      for (int q = 0; q < nnodes; ++q) {
        weighted += weights_h(q) * dm_deta_h(i, q) * x_h(i, q, e);
      }
      average[(static_cast<std::size_t>(c) * ncomps) + e] = weighted / mass;
    }
  }

  // The sweep is exactly conservative on any grid. The centered pass, with
  // reflection, is exactly conservative on a grid uniform in mass; a
  // nonuniform grid leaves a small residual, which renormalize_totals removes.
  std::vector<double> before;
  if (renormalize_totals) {
    before.resize(ncomps, 0.0);
    for (int e = 0; e < ncomps; ++e) {
      before[e] = total_species_mass(cell_mass, average, ncomps, e);
    }
  }

  boxcar_smooth(cell_mass, average, ncomps, delta_m, passes, method);

  if (renormalize_totals) {
    for (int e = 0; e < ncomps; ++e) {
      const double after = total_species_mass(cell_mass, average, ncomps, e);
      if (!(after > 0.0) || !(before[e] > 0.0)) {
        continue;
      }
      const double scale = before[e] / after;
      for (int c = 0; c < n_cells; ++c) {
        average[(static_cast<std::size_t>(c) * ncomps) + e] *= scale;
      }
    }
  }

  renormalize_simplex(average, n_cells, ncomps);

  // Flatten cells to their averages.
  for (int c = 0; c < n_cells; ++c) {
    const int i = c + ib.s;
    for (int e = 0; e < ncomps; ++e) {
      const double value = average[(static_cast<std::size_t>(c) * ncomps) + e];
      for (int q = 0; q < nnodes; ++q) {
        x_h(i, q, e) = value;
      }
    }
  }

  // copy back to device.
  Kokkos::deep_copy(mass_fractions, x_h);
}

} // namespace athelas::composition::mixing
