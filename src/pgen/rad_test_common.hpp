#pragma once
/**
 * @file rad_test_common.hpp
 * @brief Shared pieces of the smooth radiation-hydrodynamics test problems:
 *        rad_advection, rad_diffusion, rad_linear_wave, and rad_smooth_flow.
 *
 * Each problem fills the same evolved and derived fields on an ideal gas.
 * This header holds the field indices, the background velocity profiles, and
 * the gas energy of a temperature.
 */

#include <cmath>
#include <string>

#include "eos/eos_variant.hpp"
#include "interface/state.hpp"
#include "pgen/problem_in.hpp"
#include "utils/constants.hpp"
#include "utils/error.hpp"

namespace athelas::pgen::rad_test {

// The field indices that the radiation test problems fill.
struct FieldIndices {
  int tau;
  int velocity;
  int total_energy;
  int rad_energy;
  int rad_flux;
  int density;

  static auto from(MeshState &mesh_state) -> FieldIndices {
    auto stage = mesh_state(0);
    return {
        .tau = stage.var_index("evolved", "specific_volume"),
        .velocity = stage.var_index("evolved", "velocity"),
        .total_energy =
            stage.var_index("evolved", "specific_total_fluid_energy"),
        .rad_energy = stage.var_index("evolved", "specific_radiation_energy"),
        .rad_flux = stage.var_index("evolved", "specific_radiation_flux"),
        .density = stage.var_index("derived", "density"),
    };
  }
};

/**
 * @brief Background velocity profile, problem.params.velocity_profile.
 *   - Constant: v = v0.
 *   - Homologous: v = v0 x / x_R, homologous about x = 0.
 *   - Sine: v = v0 sin(pi (x - x_L) / L), zero at both walls. A smooth flow
 *     with a curved velocity profile between reflecting boundaries.
 */
enum class VelocityProfile { Constant, Homologous, Sine };

inline auto velocity_profile(const ProblemIn *pin) -> VelocityProfile {
  const auto name = pin->param()->get<std::string>(
      "problem.params.velocity_profile", "constant");
  if (name == "constant") {
    return VelocityProfile::Constant;
  }
  if (name == "homologous") {
    return VelocityProfile::Homologous;
  }
  athelas_requires(name == "sine",
                   "problem.params.velocity_profile must be 'constant', "
                   "'homologous', or 'sine'.");
  return VelocityProfile::Sine;
}

KOKKOS_INLINE_FUNCTION
auto profile_velocity(const VelocityProfile profile, const double v0,
                      const double x, const double x_left, const double x_right)
    -> double {
  switch (profile) {
  case VelocityProfile::Homologous:
    return v0 * x / x_right;
  case VelocityProfile::Sine:
    return v0 * std::sin(constants::PI * (x - x_left) / (x_right - x_left));
  case VelocityProfile::Constant:
    break;
  }
  return v0;
}

// Mean molecular weight of the ideal-gas EOS.
inline constexpr double ideal_gas_mu = 1.0 + constants::m_e / constants::m_p;

// Specific internal energy of the ideal gas at a temperature.
KOKKOS_INLINE_FUNCTION
auto ideal_gas_sie(const double temperature, const double gamma) -> double {
  return constants::k_B * temperature /
         ((gamma - 1.0) * ideal_gas_mu * constants::m_p);
}

// The test problems use the ideal gas. Return its adiabatic index.
inline auto ideal_gas_gamma(const ProblemIn *pin, MeshState &mesh_state)
    -> double {
  athelas_requires(pin->param()->get<std::string>("eos.type") == "ideal",
                   "The radiation test problems require the ideal gas EOS.");
  return gamma1(mesh_state.eos());
}

} // namespace athelas::pgen::rad_test
