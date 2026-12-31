#include "pgen/rad_advection.hpp"

#include <algorithm>
#include <cmath>

#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"
#include "pgen/rad_test_common.hpp"
#include "utils/constants.hpp"

namespace athelas::pgen::rad_advection {

/**
 * @brief Advection of a radiation pulse by a background flow.
 *
 * The radiation energy density is a Gaussian, E = amp max(g, floor) with
 * g = exp(-((x - x0) / width)^2 / 2), and the flux has a fixed flux factor,
 * F = flux_factor c E. The gas is at T_gas and density rho.
 *
 * problem.params: amp, x0, width, floor (relative to amp), flux_factor, rho,
 * T_gas, v0, velocity_profile (rad_test_common.hpp).
 */
void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  const double gamma = rad_test::ideal_gas_gamma(pin, mesh_state);
  const auto idx = rad_test::FieldIndices::from(mesh_state);
  auto evolved = mesh_state(0).get_field("evolved");
  auto derived = mesh_state(0).get_field("derived");

  const auto params = pin->param();
  const auto v0 = params->get<double>("problem.params.v0", 1.0);
  const auto velocity_profile = rad_test::velocity_profile(pin);
  const auto rho = params->get<double>("problem.params.rho", 1.0);
  const auto amp = params->get<double>("problem.params.amp", 1.0);
  const auto x0 = params->get<double>("problem.params.x0", 0.5);
  const auto width = params->get<double>("problem.params.width", 0.05);
  const auto floor = params->get<double>("problem.params.floor", 1.0e-8);
  const auto flux_factor =
      params->get<double>("problem.params.flux_factor", 0.5);
  const auto t_gas = params->get<double>("problem.params.T_gas", 1.0e4);
  const double x_left = params->get<double>("mesh.xl");
  const double x_right = params->get<double>("mesh.xr");
  athelas_requires(rho > 0.0, "rad_advection requires rho > 0.");
  athelas_requires(flux_factor >= 0.0 && flux_factor < 1.0,
                   "rad_advection requires 0 <= flux_factor < 1.");
  athelas_requires(x_right > x_left, "rad_advection requires xr > xl.");

  const IndexRange ib(mesh->domain<Domain::Interior>());
  const IndexRange qb(mesh->n_nodes());
  auto r = mesh->nodal_grid();
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Pgen :: RadAdvection", DevExecSpace(), ib.s, ib.e,
      qb.s, qb.e, KOKKOS_LAMBDA(const int i, const int q) {
        const double x = r(i, q + 1);
        const double velocity = rad_test::profile_velocity(velocity_profile, v0,
                                                           x, x_left, x_right);
        const double radiation_energy =
            amp *
            std::max(std::exp(-std::pow((x - x0) / width, 2.0) / 2.0), floor);
        const double radiation_flux =
            flux_factor * constants::c_cgs * radiation_energy;

        evolved(i, q, idx.rad_energy) = radiation_energy / rho;
        evolved(i, q, idx.rad_flux) = radiation_flux / rho;
        evolved(i, q, idx.tau) = 1.0 / rho;
        evolved(i, q, idx.velocity) = velocity;
        evolved(i, q, idx.total_energy) =
            rad_test::ideal_gas_sie(t_gas, gamma) + 0.5 * velocity * velocity;
        derived(i, q, idx.density) = rho;
      });
}

} // namespace athelas::pgen::rad_advection
