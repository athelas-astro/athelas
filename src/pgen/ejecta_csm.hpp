#pragma once

#include <array>
#include <string_view>

#include "pgen/tracers.hpp"

namespace athelas {
class MeshState;
class Mesh;
class ProblemIn;
} // namespace athelas

namespace athelas::pgen::ejecta_csm {

/// The tracers that init sets (problem.params.tracers).
inline constexpr std::string_view ejecta_tracer = "ejecta";
inline constexpr std::array tracers{
    TracerInfo{.name = ejecta_tracer,
               .description = "1 in the ejecta, 0 in the CSM"},
};

void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin);

} // namespace athelas::pgen::ejecta_csm
