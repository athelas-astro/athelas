#include "pgen/rad_diffusion.hpp"

#include <cmath>
#include <string>

#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"
#include "pgen/rad_test_common.hpp"
#include "utils/constants.hpp"

namespace athelas::pgen::rad_diffusion {

/**
 * @brief Radiation diffusion tests, problem.params.profile:
 *
 *   - "mode": a cosine mode on a uniform medium,
 *     E = amp (1 + perturbation cos(k (x - x_L))), k = mode pi / L, with the
 *     diffusive flux F_0 = -D dE/dx, D = c / (3 rho kappa_R). In a moving
 *     medium the lab-frame flux adds the trapped part: to first order in v/c,
 *     F = F_0 + (E + P) v with P = E / 3. The gas is at T_gas.
 *
 *   - "pulse": a Gaussian radiation pulse on the background energy density,
 *     E = background + (amp - background) exp(-((x - x0) / width)^2 / 2), in
 *     LTE with the gas. The density makes the total pressure p_gas + P_rad
 *     uniform: a pure entropy mode.
 *     F = (4/3) v E - D dE/dx with the local D.
 */
void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  const double gamma = rad_test::ideal_gas_gamma(pin, mesh_state);
  const auto idx = rad_test::FieldIndices::from(mesh_state);
  auto evolved = mesh_state(0).get_field("evolved");
  auto derived = mesh_state(0).get_field("derived");

  const auto params = pin->param();
  const auto profile =
      params->get<std::string>("problem.params.profile", "mode");
  athelas_requires(profile == "mode" || profile == "pulse",
                   "rad_diffusion: problem.params.profile must be 'mode' or "
                   "'pulse'.");
  const bool pulse = profile == "pulse";

  const auto v0 = params->get<double>("problem.params.v0", 0.0);
  const auto velocity_profile = rad_test::velocity_profile(pin);
  const auto rho = params->get<double>("problem.params.rho", 1.0);
  const auto amp = params->get<double>("problem.params.amp", 1.0);
  const auto perturbation =
      params->get<double>("problem.params.perturbation", 1.0e-3);
  const auto mode = params->get<int>("problem.params.mode", 1);
  const auto t_gas = params->get<double>("problem.params.T_gas", 1.0e4);
  const auto background =
      params->get<double>("problem.params.background", 1.0e-8);
  const auto x0 = params->get<double>("problem.params.x0", 0.0);
  const auto width = params->get<double>("problem.params.width", 0.05);
  const auto kappa_r = params->get<double>("opacity.kR", 1.0);
  const auto x_left = params->get<double>("mesh.xl");
  const auto x_right = params->get<double>("mesh.xr");
  const double length = x_right - x_left;

  athelas_requires(rho > 0.0, "rad_diffusion requires rho > 0.");
  athelas_requires(kappa_r > 0.0, "rad_diffusion requires opacity.kR > 0.");
  athelas_requires(length > 0.0, "rad_diffusion requires xr > xl.");

  if (pulse) {
    athelas_requires(background > 0.0 && amp > background,
                     "rad_diffusion pulse requires amp > background > 0 (a "
                     "background equilibrium plus a positive pulse).");
    athelas_requires(width > 0.0, "rad_diffusion pulse requires width > 0.");
  } else {
    athelas_requires(mode > 0, "rad_diffusion mode requires mode > 0.");
    athelas_requires(perturbation > -1.0 && perturbation < 1.0,
                     "rad_diffusion mode requires |perturbation| < 1.");
  }

  const double wave_number = static_cast<double>(mode) * constants::PI / length;
  const double diffusion_coeff = constants::c_cgs / (3.0 * rho * kappa_r);
  constexpr double mu = rad_test::ideal_gas_mu;
  if (pulse) {
    // The pulse holds the total pressure at its background value, so the gas
    // pressure at the peak is p_gas,background - (amp - background) / 3. The
    // density there is positive only if that is positive.
    const double t_background = std::pow(background / constants::a, 0.25);
    const double background_gas_pressure =
        rho * constants::k_B * t_background / (mu * constants::m_p);
    athelas_requires(background_gas_pressure > (amp - background) / 3.0,
                     "rad_diffusion pulse requires the background gas pressure "
                     "to exceed (amp - background) / 3, or the density at the "
                     "peak is not positive.");
  }

  const IndexRange ib(mesh->domain<Domain::Interior>());
  const IndexRange qb(mesh->n_nodes());
  auto r = mesh->nodal_grid();
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Pgen :: RadDiffusion", DevExecSpace(), ib.s, ib.e,
      qb.s, qb.e, KOKKOS_LAMBDA(const int i, const int q) {
        const double x = r(i, q + 1);
        const double velocity = rad_test::profile_velocity(velocity_profile, v0,
                                                           x, x_left, x_right);
        double radiation_energy = 0.0;
        double radiation_flux = 0.0;
        double gas_temperature = t_gas;
        double density = rho;

        if (pulse) {
          const double gaussian =
              std::exp(-0.5 * std::pow((x - x0) / width, 2.0));

          radiation_energy = background + (amp - background) * gaussian;
          gas_temperature = std::pow(radiation_energy / constants::a, 0.25);

          const double t_background = std::pow(background / constants::a, 0.25);
          const double p_total =
              rho * constants::k_B * t_background / (mu * constants::m_p) +
              background / 3.0;
          density = (p_total - radiation_energy / 3.0) * mu * constants::m_p /
                    (constants::k_B * gas_temperature);

          const double d_local = constants::c_cgs / (3.0 * density * kappa_r);
          const double gradient =
              -(x - x0) * (radiation_energy - background) / (width * width);

          radiation_flux =
              (4.0 / 3.0) * velocity * radiation_energy - d_local * gradient;
        } else {
          const double phase = wave_number * (x - x_left);
          radiation_energy = amp * (1.0 + perturbation * std::cos(phase));
          radiation_flux = (4.0 / 3.0) * velocity * radiation_energy +
                           diffusion_coeff * amp * perturbation * wave_number *
                               std::sin(phase);
        }

        evolved(i, q, idx.rad_energy) = radiation_energy / density;
        evolved(i, q, idx.rad_flux) = radiation_flux / density;
        evolved(i, q, idx.tau) = 1.0 / density;
        evolved(i, q, idx.velocity) = velocity;
        evolved(i, q, idx.total_energy) =
            rad_test::ideal_gas_sie(gas_temperature, gamma) +
            0.5 * velocity * velocity;
        derived(i, q, idx.density) = density;
      });
}

} // namespace athelas::pgen::rad_diffusion
