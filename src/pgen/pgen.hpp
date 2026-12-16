/**
 * @file pgen.hpp
 * --------------
 *
 * @brief Top level problem initialization
 *
 * @details Calls specific problem pgen functions.
 */

#pragma once

#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "pgen/advection.hpp"
#include "pgen/barenblatt.hpp"
#include "pgen/ejecta_csm.hpp"
#include "pgen/gas_collapse.hpp"
#include "pgen/hydrostatic_balance.hpp"
#include "pgen/marshak.hpp"
#include "pgen/mix_diffusion.hpp"
#include "pgen/moving_contact.hpp"
#include "pgen/ni_decay.hpp"
#include "pgen/noh.hpp"
#include "pgen/one_zone_ionization.hpp"
#include "pgen/problem_in.hpp"
#include "pgen/progenitor.hpp"
#include "pgen/rad_advection.hpp"
#include "pgen/rad_diffusion.hpp"
#include "pgen/rad_equilibrium.hpp"
#include "pgen/rad_linear_wave.hpp"
#include "pgen/rad_shock.hpp"
#include "pgen/rad_shock_steady.hpp"
#include "pgen/rad_smooth_flow.hpp"
#include "pgen/sedov.hpp"
#include "pgen/shockless_noh.hpp"
#include "pgen/shocktube.hpp"
#include "pgen/shu_osher.hpp"
#include "pgen/smooth_flow.hpp"
#include "pgen/tracers.hpp"
#include "utils/error.hpp"

namespace athelas {

/**
 * Initialize the mesh_state for various problems.
 **/
void initialize_fields(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  std::println("# Running problem generator ...");

  // The problem generators. An entry lists the tracers that its generator
  // sets (pgen/tracers.hpp); an entry without a list sets no tracers.
  struct ProblemGenerator {
    void (*init)(MeshState &, Mesh *, ProblemIn *);
    std::span<const pgen::TracerInfo> tracers{};
  };
  static const std::unordered_map<std::string_view, ProblemGenerator>
      pgen_registry = {
          {"barenblatt", {&pgen::barenblatt::init}},
          {"supernova", {&pgen::progenitor::init}},
          {"shocktube", {&pgen::shocktube::init}},
          {"shu_osher", {&pgen::shu_osher::init}},
          {"moving_contact", {&pgen::moving_contact::init}},
          {"gas_collapse", {&pgen::gas_collapse::init}},
          {"hydrostatic_balance", {&pgen::hydrostatic_balance::init}},
          {"smooth_advection", {&pgen::advection::init}},
          {"sedov", {&pgen::sedov::init}},
          {"noh", {&pgen::noh::init}},
          {"shockless_noh", {&pgen::shockless_noh::init}},
          {"smooth_flow", {&pgen::smooth_flow::init}},
          {"ejecta_csm", {&pgen::ejecta_csm::init, pgen::ejecta_csm::tracers}},
          {"rad_equilibrium", {&pgen::rad_equilibrium::init}},
          {"rad_advection", {&pgen::rad_advection::init}},
          {"rad_diffusion", {&pgen::rad_diffusion::init}},
          {"rad_linear_wave", {&pgen::rad_linear_wave::init}},
          {"rad_smooth_flow", {&pgen::rad_smooth_flow::init}},
          {"rad_shock_steady", {&pgen::rad_shock_steady::init}},
          {"rad_shock", {&pgen::rad_shock::init}},
          {"marshak", {&pgen::marshak::init}},
          {"one_zone_ionization", {&pgen::one_zone_ionization::init}},
          {"ni_decay", {&pgen::ni_decay::init}},
          {"mix_diffusion",
           {&pgen::mix_diffusion::init, pgen::mix_diffusion::tracers}},
      };

  const auto problem_name = pin->param()->get<std::string>("problem.name");
  const auto it = pgen_registry.find(problem_name);
  if (it == pgen_registry.end()) {
    throw_athelas_error("Please choose a valid problem_name!");
  }
  const ProblemGenerator &generator = it->second;
  pgen::check_tracers(problem_name, generator.tracers,
                      mesh_state.evolved_layout().tracer_names());
  generator.init(mesh_state, mesh, pin);

  std::println("# Problem generator complete.\n");
}

} // namespace athelas
