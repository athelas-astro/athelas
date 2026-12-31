#include "pgen/rad_linear_wave.hpp"

#include <cmath>

#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"
#include "pgen/rad_test_common.hpp"
#include "utils/constants.hpp"

namespace athelas::pgen::rad_linear_wave {

/**
 * @brief A linear radiation wave: a cosine perturbation of the radiation
 *        energy density on a uniform medium, with zero comoving flux.
 *
 * E = amp (1 + perturbation cos(k (x - x_L))), k = mode pi / L. The comoving
 * flux is initially zero. To first order in v/c the lab-frame flux is then
 * F = F_0 + (E + P) v = (4/3) v E, with P = E / 3.
 *
 * About F = 0 the Eddington factor is 1/3 to second order in F / (c E), so
 * the linearized M1 equations are the P1 equations.
 *
 * problem.params: amp, perturbation, mode, rho, T_gas, v0, velocity_profile.
 */
void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  const double gamma = rad_test::ideal_gas_gamma(pin, mesh_state);
  const auto idx = rad_test::FieldIndices::from(mesh_state);
  auto evolved = mesh_state(0).get_field("evolved");
  auto derived = mesh_state(0).get_field("derived");

  auto *const params = pin->param();
  const auto v0 = params->get<double>("problem.params.v0", 0.0);
  const auto velocity_profile = rad_test::velocity_profile(pin);
  const auto rho = params->get<double>("problem.params.rho", 1.0);
  const auto amp = params->get<double>("problem.params.amp", 1.0);
  const auto perturbation =
      params->get<double>("problem.params.perturbation", 1.0e-3);
  const auto mode = params->get<int>("problem.params.mode", 1);
  const auto t_gas = params->get<double>("problem.params.T_gas", 1.0e4);
  const auto x_left = params->get<double>("mesh.xl");
  const auto x_right = params->get<double>("mesh.xr");
  const double length = x_right - x_left;

  athelas_requires(rho > 0.0, "rad_linear_wave requires rho > 0.");
  athelas_requires(mode > 0, "rad_linear_wave requires mode > 0.");
  athelas_requires(perturbation > -1.0 && perturbation < 1.0,
                   "rad_linear_wave requires |perturbation| < 1.");
  athelas_requires(length > 0.0, "rad_linear_wave requires xr > xl.");

  const double wave_number = static_cast<double>(mode) * constants::PI / length;

  const IndexRange ib(mesh->domain<Domain::Interior>());
  const IndexRange qb(mesh->n_nodes());
  auto r = mesh->nodal_grid();
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Pgen :: RadLinearWave", DevExecSpace(), ib.s, ib.e,
      qb.s, qb.e, KOKKOS_LAMBDA(const int i, const int q) {
        const double x = r(i, q + 1);
        const double velocity = rad_test::profile_velocity(velocity_profile, v0,
                                                           x, x_left, x_right);
        const double phase = wave_number * (x - x_left);
        const double radiation_energy =
            amp * (1.0 + perturbation * std::cos(phase));
        const double radiation_flux = (4.0 / 3.0) * velocity * radiation_energy;

        evolved(i, q, idx.rad_energy) = radiation_energy / rho;
        evolved(i, q, idx.rad_flux) = radiation_flux / rho;
        evolved(i, q, idx.tau) = 1.0 / rho;
        evolved(i, q, idx.velocity) = velocity;
        evolved(i, q, idx.total_energy) =
            rad_test::ideal_gas_sie(t_gas, gamma) + 0.5 * velocity * velocity;
        derived(i, q, idx.density) = rho;
      });
}

} // namespace athelas::pgen::rad_linear_wave
