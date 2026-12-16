#include "pgen/mix_diffusion.hpp"

#include <cmath>
#include <string>

#include "eos/eos_variant.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "kokkos_abstraction.hpp"
#include "mixing/mix_model.hpp"
#include "pgen/rad_test_common.hpp"
#include "utils/constants.hpp"
#include "utils/error.hpp"

namespace athelas::pgen::mix_diffusion {

void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  auto *params = pin->param();
  athelas_requires(params->get<std::string>("eos.type") == "ideal",
                   "mix_diffusion requires the ideal gas eos.");
  athelas_requires(params->get<bool>("physics.mix.enabled"),
                   "mix_diffusion requires physics.mix = true.");
  for (const char *key : {"mix.A", "mix.B", "mix.D"}) {
    athelas_requires(params->get<double>(key) == 0.0,
                     "mix_diffusion requires mix.A = mix.B = mix.D = 0 (no "
                     "kappa source).");
  }
  athelas_requires(params->get<double>("mix.length_scale") > 0.0,
                   "mix_diffusion requires mix.length_scale > 0 (constant "
                   "eta per unit kappa).");

  auto evolved = mesh_state(0).get_field("evolved");
  auto derived = mesh_state(0).get_field("derived");
  const int idx_tau = mesh_state(0).var_index("evolved", "specific_volume");
  const int idx_vel = mesh_state(0).var_index("evolved", "velocity");
  const int idx_ener =
      mesh_state(0).var_index("evolved", "specific_total_fluid_energy");
  const int idx_density = mesh_state(0).var_index("derived", "density");
  const int idx_kappa =
      mesh_state.evolved_layout().package_scalar_index(mixing::KAPPA);

  const int nnodes = mesh->n_nodes();
  const IndexRange ib(mesh->domain<Domain::Interior>());

  const auto rho0 = params->get<double>("problem.params.rho0", 1.0);
  const auto p0 = params->get<double>("problem.params.p0", 0.6);
  const auto gm1 = gamma1(mesh_state.eos()) - 1.0;
  const auto x0 = params->get<double>("problem.params.x0", 0.5);
  const auto profile =
      params->get<std::string>("problem.params.profile", "gaussian");

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Pgen :: MixDiffusion :: gas", DevExecSpace(),
      ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        for (int q = 0; q < nnodes + 2; ++q) {
          derived(i, q, idx_density) = rho0;
        }
        for (int q = 0; q < nnodes; ++q) {
          evolved(i, q, idx_tau) = 1.0 / rho0;
          evolved(i, q, idx_vel) = 0.0;
          evolved(i, q, idx_ener) = p0 / (gm1 * rho0);
        }
      });

  if (profile == "gaussian") {
    const auto sigma0 = params->get<double>("problem.params.sigma0", 0.05);
    const auto kappa0 = params->get<double>("problem.params.kappa0", 0.01);
    const auto &layout = mesh_state.evolved_layout();
    athelas_requires(layout.has_tracer(gaussian_tracer),
                     "mix_diffusion (gaussian) requires the tracer "
                     "\"gaussian\" (problem.params.tracers).");
    const int idx_x = layout.tracer_index(gaussian_tracer);
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Pgen :: MixDiffusion :: gaussian",
        DevExecSpace(), ib.s, ib.e, 0, nnodes - 1,
        KOKKOS_LAMBDA(const int i, const int q) {
          const double d = mesh->node_coordinate(i, q) - x0;
          evolved(i, q, idx_x) = std::exp(-d * d / (2.0 * sigma0 * sigma0));
          evolved(i, q, idx_kappa) = kappa0;
        });
  } else if (profile == "barenblatt") {
    const auto c0 = params->get<double>("problem.params.c0", 1.0e-3);
    const auto tau0 = params->get<double>("problem.params.tau0", 1.0);
    // A background kappa removes the front (no exact solution then).
    const auto background =
        params->get<double>("problem.params.kappa_background", 0.0);
    athelas_requires(c0 > 0.0 && tau0 > 0.0,
                     "mix_diffusion (barenblatt) requires c0 > 0 and "
                     "tau0 > 0.");
    const double scale = std::cbrt(tau0);
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Pgen :: MixDiffusion :: barenblatt",
        DevExecSpace(), ib.s, ib.e, 0, nnodes - 1,
        KOKKOS_LAMBDA(const int i, const int q) {
          const double d = mesh->node_coordinate(i, q) - x0;
          const double inner = c0 - d * d / (12.0 * scale * scale);
          evolved(i, q, idx_kappa) =
              background + (inner > 0.0 ? inner / scale : 0.0);
        });
  } else if (profile == "homologous") {
    athelas_requires(mesh->do_geometry(),
                     "mix_diffusion (homologous) requires spherical "
                     "geometry.");
    const auto v0 = params->get<double>("problem.params.v0", 0.1);
    const auto kappa0 = params->get<double>("problem.params.kappa0", 0.01);
    const auto r_max = params->get<double>("mesh.xr");
    const double e0 = p0 / (gm1 * rho0);
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Pgen :: MixDiffusion :: homologous",
        DevExecSpace(), ib.s, ib.e, 0, nnodes - 1,
        KOKKOS_LAMBDA(const int i, const int q) {
          const double v = v0 * mesh->node_coordinate(i, q) / r_max;
          evolved(i, q, idx_vel) = v;
          evolved(i, q, idx_ener) = e0 + 0.5 * v * v;
          evolved(i, q, idx_kappa) = kappa0;
        });
  } else if (profile == "cosine") {
    // kappa = background + kappa0 (1 + cos(2 pi (x - x0) / L)) / 2: smooth,
    // with zero slope at the walls (compatible with the no-flux mixing
    // boundary).
    athelas_requires(!mesh->do_geometry(),
                     "mix_diffusion (cosine) requires planar geometry.");
    const auto kappa0 = params->get<double>("problem.params.kappa0", 0.01);
    const auto background =
        params->get<double>("problem.params.kappa_background", 0.0);
    const double length =
        params->get<double>("mesh.xr") - params->get<double>("mesh.xl");
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Pgen :: MixDiffusion :: cosine", DevExecSpace(),
        ib.s, ib.e, 0, nnodes - 1, KOKKOS_LAMBDA(const int i, const int q) {
          const double d = (mesh->node_coordinate(i, q) - x0) / length;
          evolved(i, q, idx_kappa) =
              background + 0.5 * kappa0 * (1.0 + std::cos(2.0 * M_PI * d));
        });
  } else {
    throw_athelas_error("mix_diffusion: problem.params.profile must be "
                        "'gaussian', 'barenblatt', 'homologous' or "
                        "'cosine'.");
  }

  // An optional smooth planar velocity v = a sin(2 pi (x - xl) / (xr - xl)):
  // the gas compresses and expands, so the coefficients of the mixing change
  // in time (a test of the time order).
  const auto amplitude =
      params->get<double>("problem.params.velocity_amplitude", 0.0);
  if (amplitude != 0.0) {
    athelas_requires(!mesh->do_geometry(),
                     "mix_diffusion: velocity_amplitude requires planar "
                     "geometry.");
    const auto xl = params->get<double>("mesh.xl");
    const double length = params->get<double>("mesh.xr") - xl;
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Pgen :: MixDiffusion :: velocity",
        DevExecSpace(), ib.s, ib.e, 0, nnodes - 1,
        KOKKOS_LAMBDA(const int i, const int q) {
          const double x = (mesh->node_coordinate(i, q) - xl) / length;
          const double v = amplitude * std::sin(2.0 * M_PI * x);
          evolved(i, q, idx_vel) = v;
          evolved(i, q, idx_ener) += 0.5 * v * v;
        });
  }

  // With radiation: LTE with the gas, E = a T^4, and zero comoving flux,
  // F = (4/3) v E to first order in v / c.
  if (params->get<bool>("physics.radiation.enabled")) {
    const int idx_er =
        mesh_state(0).var_index("evolved", "specific_radiation_energy");
    const int idx_fr =
        mesh_state(0).var_index("evolved", "specific_radiation_flux");
    const double sie_per_kelvin = rad_test::ideal_gas_sie(1.0, gm1 + 1.0);
    // false: F = 0 (a uniform radiation field at rest in the lab frame).
    const double flux_factor =
        params->get<bool>("problem.params.comoving_flux", true) ? 1.0 : 0.0;
    athelas::par_for(
        DEFAULT_LOOP_PATTERN, "Pgen :: MixDiffusion :: radiation",
        DevExecSpace(), ib.s, ib.e, 0, nnodes - 1,
        KOKKOS_LAMBDA(const int i, const int q) {
          const double tau = evolved(i, q, idx_tau);
          const double v = evolved(i, q, idx_vel);
          const double temperature =
              (evolved(i, q, idx_ener) - 0.5 * v * v) / sie_per_kelvin;
          const double energy = constants::a * std::pow(temperature, 4.0);
          evolved(i, q, idx_er) = energy * tau;
          evolved(i, q, idx_fr) = flux_factor * (4.0 / 3.0) * v * energy * tau;
        });
  }
}

} // namespace athelas::pgen::mix_diffusion
