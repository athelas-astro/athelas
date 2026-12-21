#include <algorithm>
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
// Fill the ghosts of the variables vars. A periodic domain wraps. A reflecting
// side holds the mirror image of the edge element: the node order reverses
// and the variable odd_var changes sign. Any other side copies the edge
// element.
void fill_ghost_zone_range(AthelasArray3D<double> U, const IndexRange &vars,
                           const bool periodic,
                           const Kokkos::Array<bool, 2> reflecting,
                           const int odd_var) {
  const int num_nodes = static_cast<int>(U.extent(1));
  const int nx = static_cast<int>(U.extent(0)) - 2;
  const int inner_source = periodic ? nx : 1;
  const int outer_source = periodic ? 1 : nx;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Fill ghosts", DevExecSpace(), vars.s, vars.e,
      KOKKOS_LAMBDA(const int v) {
        const double sign = (v == odd_var) ? -1.0 : 1.0;
        for (int k = 0; k < num_nodes; k++) {
          const int mirror = num_nodes - 1 - k;
          U(0, k, v) = reflecting[0] ? sign * U(1, mirror, v)
                                     : U(inner_source, k, v); // inner ghost
          U(nx + 1, k, v) = reflecting[1]
                                ? sign * U(nx, mirror, v)
                                : U(outer_source, k, v); // outer ghost
        }
      });
}

// U has the columns of the evolved field (EvolvedLayout), or its leading
// columns (for example the state of the radiation solve).
void ghost_fill_array(AthelasArray3D<double> U, BoundaryConditions *bcs,
                      const EvolvedLayout &layout) {
  const int nvars = static_cast<int>(U.extent(2));
  const bool fluid_periodic = bcs->fluid_bc[0].type == BcType::Periodic;
  const auto fluid_walls = reflecting_sides(bcs->fluid_bc);
  const auto fill = [&](const IndexRange range, const bool periodic,
                        const Kokkos::Array<bool, 2> reflecting,
                        const int odd_var) {
    const IndexRange columns(range.s, std::min(range.e, nvars - 1));
    if (!columns.empty()) {
      fill_ghost_zone_range(U, columns, periodic, reflecting, odd_var);
    }
  };

  // The velocity and the radiation flux are the second variable of their
  // range, and change sign at a wall.
  fill(layout.fluid(), fluid_periodic, fluid_walls, layout.fluid().s + 1);
  if (!layout.radiation().empty()) {
    fill(layout.radiation(), bcs->rad_bc[0].type == BcType::Periodic,
         reflecting_sides(bcs->rad_bc), layout.radiation().s + 1);
  }
  // The mass fractions and the tracers follow the fluid topology.
  fill(layout.passive(), fluid_periodic, fluid_walls, -1);
}
} // namespace

auto ghost_neighbors(const Kokkos::Array<BoundaryConditionData, 2> &bcs)
    -> Kokkos::Array<bool, 2> {
  const auto neighbor = [](const BoundaryConditionData &side) {
    return side.type == BcType::Periodic || side.type == BcType::Reflecting;
  };
  return {neighbor(bcs[0]), neighbor(bcs[1])};
}

auto reflecting_sides(const Kokkos::Array<BoundaryConditionData, 2> &bcs)
    -> Kokkos::Array<bool, 2> {
  return {bcs[0].type == BcType::Reflecting, bcs[1].type == BcType::Reflecting};
}

void ghost_fill(const MeshState &mesh_state, BoundaryConditions *bcs) {
  auto evolved = mesh_state(0).get_field("evolved");
  ghost_fill_array(evolved, bcs, mesh_state.evolved_layout());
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
                        fluid_periodic, {false, false}, -1);
}

void ghost_fill(AthelasArray3D<double> U, const StageData &stage_data,
                BoundaryConditions *bcs) {
  ghost_fill_array(U, bcs, stage_data.evolved_layout());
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

  if (f_inner == BcType::Surface) {
    my_bc.fluid_bc[0] =
        make_surface_bc(params->get<double>("fluid.bc.i.surface_pressure"),
                        surface_rarefaction);
  } else {
    my_bc.fluid_bc[0] = make_bc(f_inner);
  }

  if (f_outer == BcType::Surface) {
    my_bc.fluid_bc[1] =
        make_surface_bc(params->get<double>("fluid.bc.o.surface_pressure"),
                        surface_rarefaction);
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
