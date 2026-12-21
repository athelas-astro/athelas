#include "pgen/ejecta_csm.hpp"

#include <cmath>
#include <print>

#include <string>
#include <vector>

#include "eos/eos_variant.hpp"
#include "geometry/coordinate_provider.hpp"
#include "geometry/grid_spacing.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"

namespace athelas::pgen::ejecta_csm {

void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  athelas_requires(pin->param()->get<std::string>("eos.type") == "ideal",
                   "Ejecta CSM requires ideal gas eos!");

  auto evolved = mesh_state(0).get_field("evolved");
  auto derived = mesh_state(0).get_field("derived");

  const int idx_tau = mesh_state(0).var_index("evolved", "specific_volume");
  const int idx_vel = mesh_state(0).var_index("evolved", "velocity");
  const int idx_ener =
      mesh_state(0).var_index("evolved", "specific_total_fluid_energy");
  const int idx_density = mesh_state(0).var_index("derived", "density");

  static const int nNodes = mesh->n_nodes();
  static const IndexRange ib(mesh->domain<Domain::Interior>());
  static const IndexRange qb(nNodes);

  const auto rstar = pin->param()->get<double>("problem.params.rstar", 0.01);
  const auto vmax =
      pin->param()->get<double>("problem.params.vmax", std::sqrt(10.0 / 3.0));

  const double rstar3 = rstar * rstar * rstar;

  const auto &eos = mesh_state.eos();
  const double gamma = gamma1(eos);
  const double gm1 = gamma - 1.0;

  const auto xl = pin->param()->get<double>("mesh.xl");
  const auto xr = pin->param()->get<double>("mesh.xr");
  athelas_requires(xl < rstar && rstar < xr,
                   "Ejecta CSM requires mesh.xl < rstar < mesh.xr!");

  // problem.params.mesh_override = true: the problem defines the grid, and
  // mesh.variable is not used. The ejecta get exactly n_ejecta cells. In the
  // ejecta the coordinate is linear in radius, and so in velocity: once the
  // reverse shock has moved most of the ejecta mass into the shocked shell,
  // cells of equal mass would leave few cells for the unshocked core. In the
  // CSM the coordinate is linear in enclosed mass. mesh.nx, mesh.type and
  // mesh.tanh set the spacing.
  //
  // Otherwise the mesh settings apply as given. With mesh.variable = "mass"
  // the faces are spaced in enclosed mass.
  if (pin->param()->get<bool>("problem.params.mesh_override", false)) {
    const int nx = pin->param()->get<int>("mesh.nx");
    const int n_ejecta =
        pin->param()->get<int>("problem.params.n_ejecta", nx / 4);
    athelas_requires(n_ejecta > 0 && n_ejecta < nx,
                     "Ejecta CSM requires 0 < n_ejecta < mesh.nx!");

    // Fraction of the coordinate below face n_ejecta.
    std::vector<double> unit_edges;
    const grid::TanhParams tanh = {
        .inner = pin->param()->get<double>("mesh.tanh.inner"),
        .outer = pin->param()->get<double>("mesh.tanh.outer")};
    grid::fill_edges(grid::spacing_type_from_string(
                         pin->param()->get<std::string>("mesh.type")),
                     0.0, 1.0, nx, tanh, unit_edges);
    const double ejecta_fraction = unit_edges[n_ejecta + 1];

    // Both regions have uniform density: interpolation in r spaces the
    // ejecta cells uniformly in radius, and interpolation in r^3 spaces the
    // CSM cells uniformly in enclosed mass.
    const grid::CoordinateProvider warped(
        {xl, rstar, xr}, {0.0, ejecta_fraction, 1.0},
        {grid::RadiusInterp::Linear, grid::RadiusInterp::CubedRadius});
    *mesh = Mesh(pin, warped, grid::MeshVariable::Problem);
    std::println("# Ejecta CSM grid (mesh_override): {} cells linear in radius "
                 "in the ejecta, {} cells linear in enclosed mass in the CSM. "
                 "mesh.variable is not used.",
                 n_ejecta, nx - n_ejecta);
  } else if (pin->param()->get<std::string>("mesh.variable") == "mass") {
    // The enclosed mass of the two uniform-density regions: linear in r^3 in
    // each, so the table is exact with r^3 interpolation.
    const double rho_ejecta = 1.0 / (constants::FOURPI * rstar3 / 3.0);
    const double rho_csm = 1.0;
    const auto shell_mass = [](const double rho, const double r_in,
                               const double r_out) {
      return rho * constants::FOURPI / 3.0 *
             ((r_out * r_out * r_out) - (r_in * r_in * r_in));
    };
    const double m_ejecta = shell_mass(rho_ejecta, xl, rstar);
    const double m_total = m_ejecta + shell_mass(rho_csm, rstar, xr);
    const grid::CoordinateProvider mass_coordinate(
        {xl, rstar, xr}, {0.0, m_ejecta, m_total},
        grid::RadiusInterp::CubedRadius);
    *mesh = Mesh(pin, mass_coordinate);
  }

  // The CSM cells use the volume map (X = r^3 / 3 affine in the reference
  // coordinate).
  // The ejecta keep the radius map, which holds the homologous velocity
  // exactly.
  const auto x_l_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh->x_l());
  constexpr double FACE_TOL = 1.0e-10;
  int i_csm = ib.e + 1;
  for (int i = ib.s; i <= ib.e; ++i) {
    if (x_l_h(i) >= rstar * (1.0 - FACE_TOL)) {
      i_csm = i;
      break;
    }
  }
  if (i_csm <= ib.e) {
    mesh->set_cell_map(i_csm, ib.e, CellMap::Volume);
  }

  // We use cell centers for setting up the profile to avoid intense gradients.
  auto r = mesh->centers();
  auto r_node = mesh->nodal_grid();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Pgen :: EjectaCSM (1)", DevExecSpace(), ib.s,
      ib.e, KOKKOS_LAMBDA(const int i) {
        const double x = r(i);
        for (int q = 0; q < nNodes + 2; q++) {
          if (x <= rstar) {
            derived(i, q, idx_density) =
                1.0 / (constants::FOURPI * rstar3 / 3.0);
          } else {
            derived(i, q, idx_density) = 1.0;
          }
        }
      });

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Pgen :: EjectaCSM (2)", DevExecSpace(), ib.s, ib.e,
      qb.s, qb.e, KOKKOS_LAMBDA(const int i, const int q) {
        const double X1 = r(i);

        if (X1 <= rstar) {
          const double rho = 1.0 / (constants::FOURPI * rstar3 / 3.0);
          const double pressure = 1.0e-5 * rho * vmax * vmax;
          // The homologous velocity is linear in r, so the basis holds it
          // exactly at the nodes. A cell-center value would be a velocity
          // jump at every face, and an outward velocity at the reflecting
          // center.
          const double vel = vmax * (r_node(i, q + 1) / rstar);
          evolved(i, q, idx_tau) = 1.0 / rho;
          evolved(i, q, idx_vel) = vel;
          evolved(i, q, idx_ener) = (pressure / gm1 / rho) + 0.5 * vel * vel;
        } else {
          const double rho = 1.0;
          const double pressure = 1.0e-5 * rho * vmax * vmax;
          evolved(i, q, idx_tau) = 1.0 / rho;
          evolved(i, q, idx_vel) = 0.0;
          evolved(i, q, idx_ener) = (pressure / gm1 / rho);
        }
      });

  // Optional ejecta marker. 1 in the ejecta, 0 in the CSM.
  // Declare it with problem.params.tracers = { "ejecta" }.
  const auto &layout = mesh_state.evolved_layout();
  if (layout.has_tracer(ejecta_tracer)) {
    const int idx_ejecta = layout.tracer_index(ejecta_tracer);
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Pgen :: EjectaCSM :: Ejecta tracer",
        DevExecSpace(), ib.s, ib.e, qb.s, qb.e,
        KOKKOS_LAMBDA(const int i, const int q) {
          evolved(i, q, idx_ejecta) = (r(i) <= rstar) ? 1.0 : 0.0;
        });
  }
}

} // namespace athelas::pgen::ejecta_csm
