#include <string>
#include <utility>

#include "bc/boundary_conditions.hpp"
#include "bc/boundary_conditions_base.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"
#include "loop_layout.hpp"
#include "utils/error.hpp"

namespace athelas::bc {

namespace {
void fill_ghost_zone_range(AthelasArray3D<double> U, const IndexRange &vars,
                           const bool periodic) {
  const int num_nodes = static_cast<int>(U.extent(1));
  const int nx = static_cast<int>(U.extent(0)) - 2;
  const int inner_source = periodic ? nx : 1;
  const int outer_source = periodic ? 1 : nx;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Fill ghosts", DevExecSpace(), vars.s, vars.e,
      KOKKOS_LAMBDA(const int v) {
        for (int k = 0; k < num_nodes; k++) {
          U(0, k, v) = U(inner_source, k, v); // inner ghost
          U(nx + 1, k, v) = U(outer_source, k, v); // outer ghost
        }
      });
}

// Free-surface ghost for the fluid columns (tau, v, E): continue the interior
// gradient into the ghost, node by node.
//
// A copied ghost makes the slope limiter see a zero jump on the outside of
// the edge cell, so minmod flattens that cell on every step. The surface
// flux then moves the boundary face at the cell-average velocity while the
// inner face moves at the Riemann velocity, and the cell expands slower
// than its neighbors.
//
// Extrapolate tau, v and the internal energy, then rebuild the total energy
// from the extrapolated velocity. Extrapolating the total energy directly
// would subtract (dv)^2 from the ghost's internal energy, which can be bad.
void extrapolate_surface_ghost(AthelasArray3D<double> U, const bool inner,
                               const bool outer) {
  const int num_nodes = static_cast<int>(U.extent(1));
  const int nx = static_cast<int>(U.extent(0)) - 2;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Fill surface ghosts", DevExecSpace(), 0,
      num_nodes - 1, KOKKOS_LAMBDA(const int k) {
        // (ghost, edge, next) for each requested side.
        const int ghost[2] = {0, nx + 1};
        const int edge[2] = {1, nx};
        const int next[2] = {2, nx - 1};
        const bool active[2] = {inner, outer};
        for (int s = 0; s < 2; ++s) {
          if (!active[s] || nx < 2) {
            continue;
          }

          const int g = ghost[s];
          const int e = edge[s];
          const int n = next[s];
          const double tau = 2.0 * U(e, k, 0) - U(n, k, 0);
          const double vel = 2.0 * U(e, k, 1) - U(n, k, 1);
          const double sie_e = U(e, k, 2) - 0.5 * U(e, k, 1) * U(e, k, 1);
          const double sie_n = U(n, k, 2) - 0.5 * U(n, k, 1) * U(n, k, 1);
          const double sie = 2.0 * sie_e - sie_n;

          if (tau > 0.0 && sie > 0.0) {
            U(g, k, 0) = tau;
            U(g, k, 1) = vel;
            U(g, k, 2) = sie + 0.5 * vel * vel;
          }
        }
      });
}

void ghost_fill_array(AthelasArray3D<double> U, BoundaryConditions *bcs,
                      const bool radiation_enabled,
                      const bool composition_enabled) {
  const int nvars = static_cast<int>(U.extent(2));
  const bool fluid_periodic = bcs->fluid_bc[0].type == BcType::Periodic;

  fill_ghost_zone_range(U, IndexRange(std::make_pair(0, 2)), fluid_periodic);
  const bool inner_surface = bcs->fluid_bc[0].type == BcType::Surface &&
                             bcs->fluid_bc[0].surface_ghost_extrapolate;
  const bool outer_surface = bcs->fluid_bc[1].type == BcType::Surface &&
                             bcs->fluid_bc[1].surface_ghost_extrapolate;
  if (inner_surface || outer_surface) {
    extrapolate_surface_ghost(U, inner_surface, outer_surface);
  }

  int composition_start = 3;
  if (radiation_enabled) {
    const bool rad_periodic = bcs->rad_bc[0].type == BcType::Periodic;
    fill_ghost_zone_range(U, IndexRange(std::make_pair(3, 4)), rad_periodic);
    composition_start = 5;
  }

  if (composition_enabled && nvars > composition_start) {
    fill_ghost_zone_range(
        U, IndexRange(std::make_pair(composition_start, nvars - 1)),
        fluid_periodic);
  }
}
} // namespace

void ghost_fill(const MeshState &mesh_state, BoundaryConditions *bcs) {
  auto evolved = mesh_state(0).get_field("evolved");
  ghost_fill_array(evolved, bcs, mesh_state.enabled("radiation"),
                   mesh_state.enabled("composition"));
}

void ghost_fill(const StageData &stage_data, BoundaryConditions *bcs) {
  auto evolved = stage_data.get_field("evolved");
  ghost_fill(evolved, stage_data, bcs);
}

void ghost_fill_derived(AthelasArray3D<double> derived,
                        BoundaryConditions *bcs) {
  const int nderived = static_cast<int>(derived.extent(2));
  const bool fluid_periodic = bcs->fluid_bc[0].type == BcType::Periodic;
  // All derived quantities follow the (fluid) domain topology: periodic wraps,
  // otherwise the ghost is a copy of the adjacent interior cell.
  fill_ghost_zone_range(derived, IndexRange(std::make_pair(0, nderived - 1)),
                        fluid_periodic);
}

void ghost_fill(AthelasArray3D<double> U, const StageData &stage_data,
                BoundaryConditions *bcs) {
  ghost_fill_array(U, bcs, stage_data.enabled("radiation"),
                   stage_data.enabled("composition"));
}

auto parse_bc_type(const std::string &name) -> BcType {
  if (name == "outflow") {
    return BcType::Outflow;
  }
  if (name == "interior") {
    return BcType::InteriorFlux;
  }
  if (name == "free_streaming") {
    return BcType::FreeStreaming;
  }
  if (name == "reflecting") {
    return BcType::Reflecting;
  }
  if (name == "periodic") {
    return BcType::Periodic;
  }
  if (name == "marshak") {
    return BcType::Marshak;
  }
  if (name == "surface") {
    return BcType::Surface;
  }
  throw_athelas_error(
      " ! Initialization Error: Bad boundary condition choice. Choose: \n"
      " - outflow \n"
      " - interior \n"
      " - free_streaming \n"
      " - reflecting \n"
      " - periodic \n"
      " - marshak \n"
      " - surface");
  return BcType::Null;
}

void validate_fluid_bc(const BcType type) {
  switch (type) {
  case BcType::Outflow:
  case BcType::Reflecting:
  case BcType::Periodic:
  case BcType::Surface:
    return;
  case BcType::Marshak:
    throw_athelas_error("Marshak is only valid for radiation boundaries.");
  case BcType::InteriorFlux:
  case BcType::FreeStreaming:
    throw_athelas_error("Use 'outflow' for fluid boundaries; 'interior' and "
                        "'free_streaming' are radiation-only.");
  case BcType::Null:
    break;
  }
  throw_athelas_error("Null BC is not valid.");
}

void validate_radiation_bc([[maybe_unused]] const Boundary side,
                           const BcType type) {
  switch (type) {
  case BcType::Reflecting:
  case BcType::Periodic:
  case BcType::InteriorFlux:
  case BcType::FreeStreaming:
  case BcType::Marshak:
    return;
  case BcType::Outflow:
    throw_athelas_error(
        "Use 'interior' or 'free_streaming' for radiation boundaries; "
        "'outflow' is fluid-only.");
  case BcType::Surface:
    throw_athelas_error("Surface is only valid for fluid boundaries.");
  case BcType::Null:
    break;
  }
  throw_athelas_error("Null BC is not valid.");
}

auto make_boundary_conditions(const ProblemIn *pin) -> BoundaryConditions {
  const auto *const params = pin->param();
  BoundaryConditions my_bc;

  // --- Fluid BCs ---
  const BcType f_inner = parse_bc_type(params->get<std::string>("fluid.bc.i"));
  const BcType f_outer = parse_bc_type(params->get<std::string>("fluid.bc.o"));
  const bool surface_rarefaction =
      params->get<bool>("fluid.bc.surface_rarefaction");
  const bool surface_ghost_extrapolate =
      params->get<bool>("fluid.bc.surface_ghost_extrapolate");

  if (f_inner == BcType::Surface) {
    my_bc.fluid_bc[0] =
        make_surface_bc(params->get<double>("fluid.bc.i.surface_pressure"),
                        surface_rarefaction, surface_ghost_extrapolate);
  } else {
    my_bc.fluid_bc[0] = make_bc(f_inner);
  }

  if (f_outer == BcType::Surface) {
    my_bc.fluid_bc[1] =
        make_surface_bc(params->get<double>("fluid.bc.o.surface_pressure"),
                        surface_rarefaction, surface_ghost_extrapolate);
  } else {
    my_bc.fluid_bc[1] = make_bc(f_outer);
  }

  // --- Radiation BCs ---
  if (params->get<bool>("physics.radiation.enabled")) {
    my_bc.do_rad = true;

    const BcType r_inner =
        parse_bc_type(params->get<std::string>("radiation.bc.i"));
    const BcType r_outer =
        parse_bc_type(params->get<std::string>("radiation.bc.o"));

    if (r_inner == BcType::Marshak) {
      my_bc.rad_bc[0] = make_marshak_bc(
          params->get<double>("radiation.bc.i.marshak_incoming_energy"));
    } else {
      my_bc.rad_bc[0] = make_bc(r_inner);
    }

    if (r_outer == BcType::Marshak) {
      my_bc.rad_bc[1] = make_marshak_bc(
          params->get<double>("radiation.bc.o.marshak_incoming_energy"));
    } else {
      my_bc.rad_bc[1] = make_bc(r_outer);
    }
  }

  return my_bc;
}
} // namespace athelas::bc
