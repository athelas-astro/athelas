#include "pgen/rad_smooth_flow.hpp"

#include <cmath>

#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"
#include "pgen/rad_test_common.hpp"
#include "utils/constants.hpp"

namespace athelas::pgen::rad_smooth_flow {

/**
 * @brief Radiation in a smooth flow between reflecting walls.
 *
 * The density rho and the temperature T_gas are uniform, and the radiation is
 * in LTE with the gas, E = a T_gas^4, with zero comoving flux: F = (4/3) v E
 * to first order in v/c. The velocity is v = v0 sin(pi (x - x_L) / L), zero
 * at both walls. With a large opacity the radiation is trapped and the flow
 * is adiabatic (test_rad_smooth_flow).
 *
 * problem.params: v0, rho, T_gas.
 */
void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  const double gamma = rad_test::ideal_gas_gamma(pin, mesh_state);
  const auto idx = rad_test::FieldIndices::from(mesh_state);
  auto evolved = mesh_state(0).get_field("evolved");
  auto derived = mesh_state(0).get_field("derived");

  const auto params = pin->param();
  const auto v0 = params->get<double>("problem.params.v0", 0.0);
  const auto rho = params->get<double>("problem.params.rho", 1.0);
  const auto t_gas = params->get<double>("problem.params.T_gas", 1.0e6);
  const double x_left = params->get<double>("mesh.xl");
  const double x_right = params->get<double>("mesh.xr");
  athelas_requires(rho > 0.0, "rad_smooth_flow requires rho > 0.");
  athelas_requires(t_gas > 0.0, "rad_smooth_flow requires T_gas > 0.");
  athelas_requires(x_right > x_left, "rad_smooth_flow requires xr > xl.");

  const double radiation_energy = constants::a * std::pow(t_gas, 4.0);
  const double sie = rad_test::ideal_gas_sie(t_gas, gamma);

  const IndexRange ib(mesh->domain<Domain::Interior>());
  const IndexRange qb(mesh->n_nodes());
  auto r = mesh->nodal_grid();
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Pgen :: RadSmoothFlow", DevExecSpace(), ib.s, ib.e,
      qb.s, qb.e, KOKKOS_LAMBDA(const int i, const int q) {
        const double x = r(i, q + 1);
        const double velocity = rad_test::profile_velocity(
            rad_test::VelocityProfile::Sine, v0, x, x_left, x_right);
        const double radiation_flux = (4.0 / 3.0) * velocity * radiation_energy;

        evolved(i, q, idx.rad_energy) = radiation_energy / rho;
        evolved(i, q, idx.rad_flux) = radiation_flux / rho;
        evolved(i, q, idx.tau) = 1.0 / rho;
        evolved(i, q, idx.velocity) = velocity;
        evolved(i, q, idx.total_energy) = sie + 0.5 * velocity * velocity;
        derived(i, q, idx.density) = rho;
      });
}

} // namespace athelas::pgen::rad_smooth_flow
