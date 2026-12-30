#include "gravity/discrete_equilibrium.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <print>
#include <string>
#include <vector>

#include "basic_types.hpp"
#include "composition/saha.hpp"
#include "eos/eos.hpp"
#include "eos/eos_variant.hpp"
#include "geometry/mesh.hpp"
#include "gravity/gravity_pressure.hpp"
#include "kokkos_types.hpp"
#include "radiation/closure.hpp"
#include "radiation/rad_utilities.hpp"
#include "utils/constants.hpp"
#include "utils/error.hpp"

namespace athelas::gravity {
namespace {

using Vector = std::vector<double>;

// The initial state with the gravity pressure Pi and the radiation anisotropy
// pressure Psi, shared by the equilibrium paths. Node arrays are indexed
// (i - ilo) * nnodes + q.
struct Equilibrium {
  Equilibrium(MeshState &mesh_state, const ProblemIn *pin);

  [[nodiscard]] auto index(const int i, const int q) const -> std::size_t {
    return static_cast<std::size_t>(((i - ilo) * nn) + q);
  }

  // The gas pressure at a node. With ionization the EOS needs the Saha state,
  // so the pressure is the nodal pressure that the problem generator left in
  // `derived`.
  [[nodiscard]] auto node_pressure(const int i, const int q) -> double {
    if (ionization) {
      return derived_h(i, q + 1, idx_pressure);
    }
    return eos::pressure_from_conserved(
        eos, evolved_h(i, q, idx_tau), evolved_h(i, q, idx_vel),
        evolved_h(i, q, idx_ener), lambda.ptr());
  }

  // The volumetric radiation energy and flux and the closure pressure at a
  // node, and the closure pressure of radiation in LTE at temperature t.
  [[nodiscard]] auto rad_energy(const int i, const int q) const -> double {
    return evolved_h(i, q, idx_rad_energy) / evolved_h(i, q, idx_tau);
  }
  [[nodiscard]] auto rad_flux(const int i, const int q) const -> double {
    return evolved_h(i, q, idx_rad_flux) / evolved_h(i, q, idx_tau);
  }
  [[nodiscard]] auto rad_pressure(const int i, const int q) const -> double {
    return radiation::closure::pressure(rad_energy(i, q), rad_flux(i, q));
  }
  [[nodiscard]] auto lte_rad_pressure(const int i, const int q,
                                      const double t) const -> double {
    return radiation::closure::pressure(radiation::rad_energy(t),
                                        rad_flux(i, q));
  }

  // Pi on the mesh that the first stage reconstructs from tau, for the host
  // state.
  void update_gravity_pressure();

  // Psi for the device state: dPsi/dr = (3 P_rr - E) / r, Psi = 0 at the outer
  // face. It is zero without radiation and in planar geometry.
  void update_psi();

  // Set the gas pressure p at every node through e: with ionization by the
  // coupled Saha pressure inversion and e from T, else from P(rho, e).
  void set_gas_pressure(const Vector &p);

  Mesh &mesh;
  Mesh &work;
  StageData sd0;
  AthelasArray3D<double> evolved;
  AthelasArray3D<double> derived;
  AthelasArray3D<double>::HostMirror evolved_h;
  AthelasArray3D<double>::HostMirror derived_h;
  AthelasArray2D<double> pi;
  AthelasArray2D<double> psi;
  AthelasArray2D<double>::HostMirror pi_h;
  AthelasArray2D<double>::HostMirror psi_h;
  eos::EOS eos;
  eos::EOSLambda lambda;

  GravityModel model;
  double gval;
  bool radiation;
  bool ionization;
  int nn;
  int ilo;
  int ihi;
  int n;
  int idx_tau;
  int idx_vel;
  int idx_ener;
  int idx_pressure;
  int idx_tgas;
  int idx_rad_energy;
  int idx_rad_flux;
  double x_inner;
};

Equilibrium::Equilibrium(MeshState &mesh_state, const ProblemIn *pin)
    : mesh(mesh_state.mesh()), work(mesh_state.mesh_stage()),
      sd0(mesh_state(0)), evolved(sd0.get_field("evolved")),
      derived(sd0.get_field("derived")),
      evolved_h(Kokkos::create_mirror_view(evolved)),
      derived_h(Kokkos::create_mirror_view(derived)),
      pi("Discrete equilibrium gravity pressure", mesh.n_elements() + 2,
         mesh.n_nodes() + 2),
      psi("Discrete equilibrium radiation anisotropy", mesh.n_elements() + 2,
          mesh.n_nodes() + 2),
      pi_h(Kokkos::create_mirror_view(pi)),
      psi_h(Kokkos::create_mirror_view(psi)), eos(mesh_state.eos()),
      nn(mesh.n_nodes()), ilo(Mesh::get_ilo()), ihi(mesh.get_ihi()),
      n(mesh.n_elements() * mesh.n_nodes()) {
  auto *params = pin->param();
  model = params->get<std::string>("gravity.model") == "constant"
              ? GravityModel::Constant
              : GravityModel::Spherical;
  gval = params->get<double>("gravity.gval", 1.0);
  radiation = params->get<bool>("physics.radiation.enabled");
  ionization = params->get<bool>("physics.ionization.enabled");

  idx_tau = sd0.var_index("evolved", "specific_volume");
  idx_vel = sd0.var_index("evolved", "velocity");
  idx_ener = sd0.var_index("evolved", "specific_total_fluid_energy");
  idx_pressure = sd0.var_index("derived", "pressure");
  idx_tgas = sd0.var_index("derived", "gas_temperature");
  idx_rad_energy =
      radiation ? sd0.var_index("evolved", "specific_radiation_energy") : 0;
  idx_rad_flux =
      radiation ? sd0.var_index("evolved", "specific_radiation_flux") : 0;

  Kokkos::deep_copy(evolved_h, evolved);
  Kokkos::deep_copy(derived_h, derived);
  Kokkos::deep_copy(psi_h, 0.0);
  const auto x_l_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.x_l());
  x_inner = x_l_h(ilo);
}

void Equilibrium::update_gravity_pressure() {
  Kokkos::deep_copy(evolved, evolved_h);
  work.copy_from(mesh);
  work.reconstruct_mesh(evolved, x_inner);
  if (model == GravityModel::Spherical) {
    gravity_pressure<GravityModel::Spherical>(work, gval, pi);
  } else {
    gravity_pressure<GravityModel::Constant>(work, gval, pi);
  }
  Kokkos::deep_copy(pi_h, pi);
}

void Equilibrium::update_psi() {
  if (!radiation || !mesh.do_geometry()) {
    return;
  }
  auto r = work.nodal_grid();
  auto state = evolved;
  const int i_tau = idx_tau;
  const int i_energy = idx_rad_energy;
  const int i_flux = idx_rad_flux;
  const auto anisotropy = KOKKOS_LAMBDA(const int i, const int q)->double {
    const double rho = 1.0 / state(i, q, i_tau);
    const double e_rad = rho * state(i, q, i_energy);
    const double p =
        radiation::closure::pressure(e_rad, rho * state(i, q, i_flux));
    return (3.0 * p - e_rad) / (rho * r(i, q + 1));
  };
  hydrostatic_pressure(work, anisotropy, psi,
                       "Gravity :: Radiation anisotropy pressure");
  Kokkos::deep_copy(psi_h, psi);
}

void Equilibrium::set_gas_pressure(const Vector &p) {
  if (ionization) {
    for (int i = ilo; i <= ihi; ++i) {
      for (int q = 0; q < nn; ++q) {
        derived_h(i, q + 1, idx_pressure) = p[index(i, q)];
      }
    }
    Kokkos::deep_copy(derived, derived_h);
    atom::compute_temperature_with_saha<eos::EOSInversion::Pressure>(sd0, mesh);
    atom::set_energy_from_saha_temperature(sd0, mesh);
    Kokkos::deep_copy(evolved_h, evolved);
    return;
  }
  for (int i = ilo; i <= ihi; ++i) {
    for (int q = 0; q < nn; ++q) {
      const double rho = 1.0 / evolved_h(i, q, idx_tau);
      const double v = evolved_h(i, q, idx_vel);
      const double sie = eos::sie_from_density_pressure(
          eos, rho, p[index(i, q)], lambda.ptr());
      athelas_requires(std::isfinite(sie) &&
                           sie >= eos::min_sie(eos, rho, lambda.ptr()),
                       "gravity.discrete_equilibrium: no admissible specific "
                       "internal energy for the equilibrium pressure.");
      evolved_h(i, q, idx_ener) = sie + 0.5 * v * v;
    }
  }
  Kokkos::deep_copy(evolved, evolved_h);
}

// Gas only, with an EOS whose pressure depends on e: Pi does not depend on e,
// so set P = Pi + c in one pass. A node whose target is not positive keeps its
// state.
void equilibrium_gas(Equilibrium &eq, const double c) {
  Vector p(static_cast<std::size_t>(eq.n));
  double change = 0.0;
  int kept = 0;
  for (int i = eq.ilo; i <= eq.ihi; ++i) {
    for (int q = 0; q < eq.nn; ++q) {
      const double p_old = eq.node_pressure(i, q);
      double target = eq.pi_h(i, q + 1) + c;
      if (!(target > 0.0 && std::isfinite(target))) {
        target = p_old;
        ++kept;
      }
      change = std::max(change, std::abs(target - p_old) / p_old);
      p[eq.index(i, q)] = target;
    }
  }
  eq.set_gas_pressure(p);
  std::println("# Discrete hydrostatic equilibrium: c = {:.6e}, max relative "
               "gas pressure change {:.3e}, {} nodes kept",
               c, change, kept);
  if (!eq.ionization) {
    double mismatch = 0.0;
    for (int i = eq.ilo; i <= eq.ihi; ++i) {
      for (int q = 0; q < eq.nn; ++q) {
        const double t = p[eq.index(i, q)];
        mismatch = std::max(mismatch, std::abs(eq.node_pressure(i, q) - t) / t);
      }
    }
    std::println("#   max |P - target| / target = {:.3e}", mismatch);
  }
}

// With radiation: the radiation stays in LTE with the gas, E = a T^4, with
// the flux unchanged. Each node splits Pi + c - Psi between the gas and the
// closure pressure P_rr(a T^4, F) (atom::split_total_pressure). Psi depends on
// E at all nodes, so iterate. A node whose equilibrium total is not positive
// keeps its total pressure. Requires ionization.
void equilibrium_radiation(Equilibrium &eq, const double c) {
  constexpr int max_outer = 30;
  constexpr double tolerance = 1.0e-12;
  const auto n_points = static_cast<std::size_t>(eq.n);

  Vector p_old(n_points);
  Vector e_old(n_points);
  Vector total_old(n_points);
  for (int i = eq.ilo; i <= eq.ihi; ++i) {
    for (int q = 0; q < eq.nn; ++q) {
      const std::size_t k = eq.index(i, q);
      p_old[k] = eq.node_pressure(i, q);
      e_old[k] = eq.rad_energy(i, q);
      total_old[k] = p_old[k] + eq.rad_pressure(i, q);
    }
  }

  Vector total(n_points);
  int kept = 0;
  int outer = 0;
  for (; outer < max_outer; ++outer) {
    kept = 0;
    for (int i = eq.ilo; i <= eq.ihi; ++i) {
      for (int q = 0; q < eq.nn; ++q) {
        const std::size_t k = eq.index(i, q);
        total[k] = eq.pi_h(i, q + 1) + c - eq.psi_h(i, q + 1);
        if (!(total[k] > 0.0 && std::isfinite(total[k]))) {
          total[k] = total_old[k];
          ++kept;
        }
      }
    }
    atom::split_total_pressure(eq.sd0, eq.mesh, total,
                               [&](const int i, const int q, const double t) {
                                 return eq.lte_rad_pressure(i, q, t);
                               });
    Kokkos::deep_copy(eq.derived_h, eq.derived);
    for (int i = eq.ilo; i <= eq.ihi; ++i) {
      for (int q = 0; q < eq.nn; ++q) {
        eq.evolved_h(i, q, eq.idx_rad_energy) =
            radiation::rad_energy(eq.derived_h(i, q + 1, eq.idx_tgas)) *
            eq.evolved_h(i, q, eq.idx_tau);
      }
    }
    Kokkos::deep_copy(eq.evolved, eq.evolved_h);
    auto psi_previous = Kokkos::create_mirror(eq.psi_h);
    Kokkos::deep_copy(psi_previous, eq.psi_h);
    eq.update_psi();
    double psi_change = 0.0;
    for (int i = eq.ilo; i <= eq.ihi; ++i) {
      for (int q = 0; q < eq.nn; ++q) {
        psi_change = std::max(
            psi_change, std::abs(eq.psi_h(i, q + 1) - psi_previous(i, q + 1)) /
                            total[eq.index(i, q)]);
      }
    }
    if (psi_change < tolerance) {
      ++outer;
      break;
    }
  }
  // The split leaves the Saha state and the gas pressure at the solution.
  atom::set_energy_from_saha_temperature(eq.sd0, eq.mesh);
  Kokkos::deep_copy(eq.evolved_h, eq.evolved);
  Kokkos::deep_copy(eq.derived_h, eq.derived);

  double gas_change = 0.0;
  double rad_change = 0.0;
  for (int i = eq.ilo; i <= eq.ihi; ++i) {
    for (int q = 0; q < eq.nn; ++q) {
      const std::size_t k = eq.index(i, q);
      gas_change = std::max(
          gas_change, std::abs(eq.node_pressure(i, q) - p_old[k]) / p_old[k]);
      rad_change = std::max(
          rad_change, std::abs(eq.rad_energy(i, q) - e_old[k]) / e_old[k]);
    }
  }
  std::println("# Discrete hydrostatic equilibrium: c = {:.6e}, max relative "
               "gas pressure change {:.3e}, {} nodes kept",
               c, gas_change, kept);
  std::println("#   M1 radiation support in LTE: {} outer iterations, max "
               "relative radiation energy change {:.3e}",
               outer, rad_change);
}

} // namespace

void impose_discrete_equilibrium(MeshState &mesh_state, const ProblemIn *pin,
                                 bc::BoundaryConditions *bcs) {
  auto *params = pin->param();
  athelas_requires(!params->get<bool>("physics.gravity.split"),
                   "gravity.discrete_equilibrium requires coupled gravity.");
  athelas_requires(params->get<std::string>("eos.type") != "polytropic",
                   "gravity.discrete_equilibrium needs a pressure that depends "
                   "on the specific internal energy; the polytropic EOS is "
                   "barotropic. Use the ideal EOS.");

  Equilibrium eq(mesh_state, pin);
  athelas_requires(!eq.radiation || eq.ionization,
                   "gravity.discrete_equilibrium with radiation requires "
                   "ionization.");
  if (eq.radiation) {
    for (int i = eq.ilo; i <= eq.ihi; ++i) {
      for (int q = 0; q < eq.nn; ++q) {
        athelas_requires(eq.rad_energy(i, q) > 0.0,
                         "gravity.discrete_equilibrium: the radiation energy "
                         "must be positive.");
      }
    }
  }
  eq.update_gravity_pressure();
  eq.update_psi();

  // The constant c. With radiation, c keeps the total pressure of the
  // outermost node: the surface pressure of a surface boundary balances the
  // gas only. Else c is the surface pressure of a surface boundary, or keeps
  // the pressure of the outermost node.
  const int i = eq.ihi;
  const int q = eq.nn - 1;
  const auto outer_bc = bc::fluid_bc_data(bcs)[1];
  double c = 0.0;
  if (eq.radiation) {
    c = eq.node_pressure(i, q) + eq.rad_pressure(i, q) + eq.psi_h(i, q + 1) -
        eq.pi_h(i, q + 1);
  } else if (outer_bc.type == bc::BcType::Surface) {
    c = outer_bc.surface_pressure;
  } else {
    c = eq.node_pressure(i, q) - eq.pi_h(i, q + 1);
  }
  athelas_requires(std::isfinite(c), "gravity.discrete_equilibrium: the "
                                     "pressure constant must be finite.");

  if (eq.radiation) {
    equilibrium_radiation(eq, c);
  } else {
    equilibrium_gas(eq, c);
  }
}

} // namespace athelas::gravity
