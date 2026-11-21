/**
 * @file barenblatt.cpp
 * @brief Nonlinear radiation diffusion pulse -- Barenblatt solution
 *
 * @details The fluid is static and in LTE, with the marshak EOS (gas energy
 * density a T^4, so the total energy density is 2 E) and a power law opacity
 * kappa = k rho^p T^b with b < 0. In the diffusion limit,
 *
 *   dE/dt = div(K E^n grad E),  n = -b / 4,  K = c / (6 rho k_rho a^n),
 *
 * with k_rho = k rho^p. This is the porous medium equation. Its point-source
 * solution in d dimensions (d = 1 planar, d = 3 spherical) is
 *
 *   E = E_c(t) (1 - (r / r_f(t))^2)_+^(1/n),
 *   r_f ~ t^alpha, E_c ~ t^(-d alpha), alpha = 1 / (n d + 2).
 *
 * The run starts on the exact profile at the similarity time
 *
 *   t0 = alpha n r_f0^2 / (2 K E_c0^n),
 *
 * so the solution at run time t is the similarity solution at t0 + t. The
 * flux starts at the diffusion flux F = -2 K E^n dE/dr. Outside the front,
 * the state is cold..
 *
 * The opacity grows without bound toward the cold front. One run thus spans
 * the thin and thick limits.
 */

#include "pgen/barenblatt.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"
#include "utils/constants.hpp"

namespace athelas::pgen::barenblatt {

void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  const auto *params = pin->param();
  athelas_requires(params->get<std::string>("eos.type") == "marshak",
                   "Barenblatt requires marshak eos!");
  athelas_requires(params->get<bool>("physics.radiation.enabled"),
                   "Barenblatt requires radiation enabled!");
  athelas_requires(params->get<std::string>("opacity.type") == "powerlaw",
                   "Barenblatt requires powerlaw opacity!");

  const auto rho = params->get<double>("problem.params.rho");
  const auto T_center = params->get<double>("problem.params.T_center");
  const auto r_front = params->get<double>("problem.params.r_front");
  const auto T_floor = params->get<double>("problem.params.T_floor");
  const auto k_R = params->get<double>("opacity.kR");
  const auto rho_exp = params->get<double>("opacity.rho_exp");
  const auto t_exp = params->get<double>("opacity.t_exp");

  athelas_requires(rho > 0.0 && T_center > 0.0 && r_front > 0.0,
                   "Barenblatt requires rho, T_center and r_front > 0.");
  athelas_requires(T_floor > 0.0 && T_floor < T_center,
                   "Barenblatt requires 0 < T_floor < T_center.");
  athelas_requires(k_R > 0.0 && t_exp < 0.0,
                   "Barenblatt requires opacity.kR > 0 and opacity.t_exp < 0.");
  athelas_requires(params->get<double>("opacity.kR_offset") == 0.0,
                   "Barenblatt requires opacity.kR_offset = 0.");
  athelas_requires(params->get<double>("mesh.xl") == 0.0,
                   "Barenblatt requires mesh.xl = 0 (the pulse center).");

  const double n = -t_exp / 4.0;
  const double k_rho = k_R * std::pow(rho, rho_exp);
  const double K =
      constants::c_cgs / (6.0 * rho * k_rho * std::pow(constants::a, n));
  const double E_center = constants::a * std::pow(T_center, 4.0);
  const double E_floor = constants::a * std::pow(T_floor, 4.0);

  auto evolved = mesh_state(0).get_field("evolved");
  auto derived = mesh_state(0).get_field("derived");

  const int idx_tau = mesh_state(0).var_index("evolved", "specific_volume");
  const int idx_vel = mesh_state(0).var_index("evolved", "velocity");
  const int idx_ener =
      mesh_state(0).var_index("evolved", "specific_total_fluid_energy");
  const int idx_rad_energy =
      mesh_state(0).var_index("evolved", "specific_radiation_energy");
  const int idx_rad_flux =
      mesh_state(0).var_index("evolved", "specific_radiation_flux");
  const int idx_density = mesh_state(0).var_index("derived", "density");

  const int nNodes = mesh->n_nodes();
  const IndexRange ib(mesh->domain<Domain::Interior>());
  const IndexRange qb(nNodes);

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Pgen :: Barenblatt", DevExecSpace(), ib.s, ib.e,
      qb.s, qb.e, KOKKOS_LAMBDA(const int i, const int q) {
        const double r = mesh->node_coordinate(i, q);
        const double s2 = (r / r_front) * (r / r_front);
        double energy = E_floor;
        double flux = 0.0;
        if (s2 < 1.0) {
          const double profile = std::pow(1.0 - s2, 1.0 / n);
          energy = std::max(E_center * profile, E_floor);
          // F = -2 K E^n dE/dr, with E^n = E_c^n (1 - s^2) and
          // dE/dr = -E_c (2 r / (n r_f^2)) (1 - s^2)^(1/n - 1).
          flux = 2.0 * K * std::pow(E_center, n + 1.0) * 2.0 * r /
                 (n * r_front * r_front) * profile;
        }

        evolved(i, q, idx_tau) = 1.0 / rho;
        evolved(i, q, idx_vel) = 0.0;

        // the marshak EOS gas energy density is a T^4 = E.
        evolved(i, q, idx_ener) = energy / rho;
        evolved(i, q, idx_rad_energy) = energy / rho;
        evolved(i, q, idx_rad_flux) = flux / rho;

        derived(i, q, idx_density) = rho;
      });
}

} // namespace athelas::pgen::barenblatt
