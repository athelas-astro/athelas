#include "history/diagnostics.hpp"

#include <algorithm>
#include <limits>
#include <vector>

#include "eos/eos.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "utils/constants.hpp"

namespace athelas::diagnostics {

namespace {

struct PhotosphereBracket {
  double radius = std::numeric_limits<double>::quiet_NaN();
  int cell = -1;
  int q_outer = -1;
  int q_inner = -1;
  double theta = 0.0;
  bool found = false;
};

auto find_photosphere_bracket(const MeshState &mesh_state, const Mesh &mesh,
                              const double tau_target) -> PhotosphereBracket {
  PhotosphereBracket bracket;
  if (!mesh_state.has_field("diagnostics")) {
    return bracket;
  }

  const int nnodes = mesh.n_nodes();
  const auto field =
      mesh_state.get_field<AthelasArray3D<double>>("diagnostics");
  const auto field_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), field);
  const auto grid_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.nodal_grid());
  const int idx_tau = mesh_state.var_index("diagnostics", "optical_depth");

  const int ilo = Mesh::get_ilo();
  const int ihi = mesh.get_ihi();
  for (int i = ihi; i >= ilo; --i) {
    for (int q_outer = nnodes + 1; q_outer > 0; --q_outer) {
      const int q_inner = q_outer - 1;
      const double tau_outer = field_h(i, q_outer, idx_tau);
      const double tau_inner = field_h(i, q_inner, idx_tau);
      if (tau_outer <= tau_target && tau_target <= tau_inner) {
        const double denom = tau_inner - tau_outer;
        const double theta =
            denom > 0.0 ? (tau_target - tau_outer) / denom : 0.0;
        bracket.radius = grid_h(i, q_outer) +
                         theta * (grid_h(i, q_inner) - grid_h(i, q_outer));
        bracket.cell = i;
        bracket.q_outer = q_outer;
        bracket.q_inner = q_inner;
        bracket.theta = theta;
        bracket.found = true;
        return bracket;
      }
    }
  }
  return bracket;
}

/**
 * @brief Luminosity from the cell-average radiation flux.
 */
class CellLuminosity {
 public:
  CellLuminosity(const MeshState &mesh_state, const Mesh &mesh)
      : nnodes_(mesh.n_nodes()), geometry_(mesh.do_geometry()),
        evolved_(Kokkos::create_mirror_view_and_copy(
            HostMemSpace(), mesh_state(0).get_field("evolved"))),
        grid_(Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                  mesh.nodal_grid())),
        weights_(Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                     mesh.weights())),
        dm_deta_(Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                     mesh.dm_deta())),
        idx_tau_(mesh_state.var_index("evolved", "specific_volume")),
        idx_flux_(mesh_state.var_index("evolved", "specific_radiation_flux")) {}

  [[nodiscard]] auto center(const int i) const -> double {
    return 0.5 * (grid_(i, 0) + grid_(i, nnodes_ + 1));
  }

  auto operator()(const int i) const -> double {
    double flux_integral = 0.0;
    double volume = 0.0;
    for (int q = 0; q < nnodes_; ++q) {
      const double dm = weights_(q) * dm_deta_(i, q);
      flux_integral += dm * evolved_(i, q, idx_flux_);
      volume += dm * evolved_(i, q, idx_tau_);
    }
    const double r = center(i);
    const double area = geometry_ ? constants::FOURPI * r * r : 1.0;
    return area * flux_integral / volume;
  }

 private:
  int nnodes_;
  bool geometry_;
  AthelasArray3D<double>::HostMirror evolved_;
  AthelasArray2D<double>::HostMirror grid_;
  AthelasArray1D<double>::HostMirror weights_;
  AthelasArray2D<double>::HostMirror dm_deta_;
  int idx_tau_;
  int idx_flux_;
};

} // namespace

void compute_optical_depth(const MeshState &mesh_state, const Mesh &mesh) {
  if (!mesh_state.has_field("diagnostics")) {
    return;
  }
  const int nnodes = mesh.n_nodes();

  const auto derived = mesh_state.get_field<AthelasArray3D<double>>("derived");
  const auto h_derived =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), derived);
  const auto h_dr =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.widths());
  const auto weights_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.weights());
  const auto integration_matrix_h = Kokkos::create_mirror_view_and_copy(
      HostMemSpace(), mesh.integration_matrix());

  const bool composition_enabled = mesh_state.enabled("composition") &&
                                   mesh_state.has_field("bulk_composition");
  AthelasArray3D<double>::HostMirror h_bulk;
  if (composition_enabled) {
    const auto bulk =
        mesh_state.get_field<AthelasArray3D<double>>("bulk_composition");
    h_bulk = Kokkos::create_mirror_view_and_copy(HostMemSpace(), bulk);
  }

  const int idx_rho = mesh_state.var_index("derived", "density");
  const int idx_tgas = mesh_state.var_index("derived", "gas_temperature");
  const auto &opac = mesh_state.opac();

  auto field = mesh_state.get_field<AthelasArray3D<double>>("diagnostics");
  auto field_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), field);
  const int idx_tau = mesh_state.var_index("diagnostics", "optical_depth");
  // Zero only the optical_depth column: the diagnostics field may hold other
  // variables (e.g., specific_nickel_heating_rate) that must be preserved.
  for (std::size_t i = 0; i < field_h.extent(0); ++i) {
    for (std::size_t q = 0; q < field_h.extent(1); ++q) {
      field_h(i, q, idx_tau) = 0.0;
    }
  }

  const int ilo = Mesh::get_ilo();
  const int ihi = mesh.get_ihi();
  double cumulative_tau = 0.0;

  std::vector<double> alpha(static_cast<std::size_t>(nnodes), 0.0);
  for (int i = ihi; i >= ilo; --i) {
    double cell_tau = 0.0;
    for (int p = 0; p < nnodes; ++p) {
      const int node = p + 1;
      const double rho = h_derived(i, node, idx_rho);
      const double T = h_derived(i, node, idx_tgas);
      double X = 0.0;
      double Z = 0.0;
      if (composition_enabled) {
        X = h_bulk(i, node, 0);
        Z = h_bulk(i, node, 2);
      }
      eos::EOSLambda lambda;
      alpha[static_cast<std::size_t>(p)] =
          rho * opac.rosseland_mean(rho, T, X, Z, lambda.ptr());
      cell_tau += weights_h(p) * alpha[static_cast<std::size_t>(p)] * h_dr(i);
    }

    field_h(i, nnodes + 1, idx_tau) = cumulative_tau; // outer face
    field_h(i, 0, idx_tau) = cumulative_tau + cell_tau; // inner face

    for (int q = 0; q < nnodes; ++q) {
      double partial_left = 0.0;
      for (int p = 0; p < nnodes; ++p) {
        partial_left +=
            integration_matrix_h(q, p) * alpha[static_cast<std::size_t>(p)];
      }
      field_h(i, q + 1, idx_tau) =
          cumulative_tau + cell_tau - h_dr(i) * partial_left;
    }

    cumulative_tau += cell_tau;
  }

  Kokkos::deep_copy(field, field_h);
}

auto photosphere_diagnostics(const MeshState &mesh_state, const Mesh &mesh,
                             const double tau_target)
    -> PhotosphereDiagnostics {
  const auto bracket = find_photosphere_bracket(mesh_state, mesh, tau_target);
  PhotosphereDiagnostics result{.radius = bracket.radius,
                                .cell = bracket.cell,
                                .found = bracket.found,
                                .photospheric_luminosity =
                                    std::numeric_limits<double>::quiet_NaN(),
                                .exterior_radioactive_luminosity =
                                    std::numeric_limits<double>::quiet_NaN()};

  if (!bracket.found) {
    return result;
  }

  // Use cell averages
  const auto lum = CellLuminosity(mesh_state, mesh);
  const int ilo = Mesh::get_ilo();
  const int ihi = mesh.get_ihi();
  const double radius = bracket.radius;
  const int cell = bracket.cell;
  int i_in = radius >= lum.center(cell) ? cell : cell - 1;
  i_in = std::clamp(i_in, ilo, std::max(ilo, ihi - 1));

  const int i_out = std::min(i_in + 1, ihi);
  const double r_in = lum.center(i_in);
  const double r_out = lum.center(i_out);
  const double weight =
      r_out > r_in ? std::clamp((radius - r_in) / (r_out - r_in), 0.0, 1.0)
                   : 0.0;
  result.photospheric_luminosity =
      lum(i_in) + (weight * (lum(i_out) - lum(i_in)));
  const int nnodes = mesh.n_nodes();

  result.exterior_radioactive_luminosity = 0.0;
  if (mesh_state.has_variable("diagnostics", "specific_nickel_heating_rate")) {
    const int idx_heating =
        mesh_state.var_index("diagnostics", "specific_nickel_heating_rate");
    const auto diag =
        mesh_state.get_field<AthelasArray3D<double>>("diagnostics");
    const auto diag_h =
        Kokkos::create_mirror_view_and_copy(HostMemSpace(), diag);
    const auto weights_h =
        Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.weights());
    const auto dm_deta_h =
        Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.dm_deta());
    const auto grid_h =
        Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.nodal_grid());

    double exterior_power = 0.0;
    for (int i = cell + 1; i <= ihi; ++i) {
      for (int q = 0; q < nnodes; ++q) {
        exterior_power +=
            weights_h(q) * dm_deta_h(i, q) * diag_h(i, q + 1, idx_heating);
      }
    }

    double photosphere_cell_power = 0.0;
    for (int q = 0; q < nnodes; ++q) {
      photosphere_cell_power +=
          weights_h(q) * dm_deta_h(cell, q) * diag_h(cell, q + 1, idx_heating);
    }
    const double r_inner = grid_h(cell, 0);
    const double r_outer = grid_h(cell, nnodes + 1);
    const double exterior_fraction =
        std::clamp((r_outer - radius) / (r_outer - r_inner), 0.0, 1.0);
    exterior_power += exterior_fraction * photosphere_cell_power;

    result.exterior_radioactive_luminosity =
        (mesh.do_geometry() ? constants::FOURPI : 1.0) * exterior_power;
  }

  return result;
}

auto boundary_radii(const Mesh &mesh) -> BoundaryRadii {
  const auto grid =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.nodal_grid());
  return {.inner = grid(Mesh::get_ilo(), 0),
          .outer = grid(mesh.get_ihi(), mesh.n_nodes() + 1)};
}

auto outer_luminosity(const MeshState &mesh_state, const Mesh &mesh) -> double {
  return CellLuminosity(mesh_state, mesh)(mesh.get_ihi());
}

auto total_radioactive_heating(const MeshState &mesh_state, const Mesh &mesh)
    -> double {
  if (!mesh_state.has_variable("diagnostics", "specific_nickel_heating_rate")) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  const int idx_heating =
      mesh_state.var_index("diagnostics", "specific_nickel_heating_rate");
  const auto diag_h = Kokkos::create_mirror_view_and_copy(
      HostMemSpace(),
      mesh_state.get_field<AthelasArray3D<double>>("diagnostics"));
  const auto weights_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.weights());
  const auto dm_deta_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.dm_deta());

  const int nnodes = mesh.n_nodes();
  double power = 0.0;
  for (int i = Mesh::get_ilo(); i <= mesh.get_ihi(); ++i) {
    for (int q = 0; q < nnodes; ++q) {
      power += weights_h(q) * dm_deta_h(i, q) * diag_h(i, q + 1, idx_heating);
    }
  }
  return (mesh.do_geometry() ? constants::FOURPI : 1.0) * power;
}

auto detect_shocks(const MeshState &mesh_state, const Mesh &mesh,
                   const double min_strength) -> ShockResult {
  constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
  const ShockLocation none{.radius = NaN, .cell = -1.0, .strength = NaN};
  ShockResult result{.inner = none, .outer = none};

  const auto evolved = Kokkos::create_mirror_view_and_copy(
      HostMemSpace(), mesh_state(0).get_field("evolved"));
  const auto derived = Kokkos::create_mirror_view_and_copy(
      HostMemSpace(), mesh_state.get_field<AthelasArray3D<double>>("derived"));
  const auto grid =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh.nodal_grid());
  const auto diff = Kokkos::create_mirror_view_and_copy(
      HostMemSpace(), mesh_state.basis().differentiation_matrix());
  const auto phi = Kokkos::create_mirror_view_and_copy(
      HostMemSpace(), mesh_state.basis().phi());

  const int idx_vel = mesh_state.var_index("evolved", "velocity");
  const int idx_cs = mesh_state.var_index("derived", "sound_speed");
  const int nnodes = mesh.n_nodes();
  const int ilo = Mesh::get_ilo();
  const int ihi = mesh.get_ihi();

  // Candidates in order of increasing radius: the inner face of each cell
  // (from the velocity jump across it), then the cell's nodes (from the
  // polynomial derivative). The strength is the compression across the
  // candidate in units of the sound speed: -(v_R - v_L) / c_s at a face,
  // -(dv / deta) / c_s at a node, with eta the reference coordinate of the
  // cell. It does not depend on the cell width.
  //
  // A shock is a run of consecutive candidates with strength >= min_strength;
  // it is reported at its strongest candidate. The first run is the inner
  // shock and the last run is the outer shock.
  bool in_run = false;
  bool found = false;
  ShockLocation run_peak = none;
  const auto close_run = [&]() {
    if (!in_run) {
      return;
    }
    if (!found) {
      result.inner = run_peak;
      found = true;
    }
    result.outer = run_peak;
    in_run = false;
  };
  const auto consider = [&](const double strength, const double radius,
                            const int cell) {
    if (!(strength >= min_strength)) {
      close_run();
      return;
    }
    if (!in_run || strength > run_peak.strength) {
      run_peak = {.radius = radius,
                  .cell = static_cast<double>(cell),
                  .strength = strength};
    }
    in_run = true;
  };

  for (int i = ilo; i <= ihi; ++i) {
    if (i > ilo) {
      double v_left = 0.0;
      double v_right = 0.0;
      for (int p = 0; p < nnodes; ++p) {
        v_left += phi(i - 1, nnodes + 1, p) * evolved(i - 1, p, idx_vel);
        v_right += phi(i, 0, p) * evolved(i, p, idx_vel);
      }
      const double cs =
          std::max(derived(i - 1, nnodes + 1, idx_cs), derived(i, 0, idx_cs));
      consider(cs > 0.0 ? -(v_right - v_left) / cs : 0.0, grid(i, 0), i);
    }
    for (int q = 0; q < nnodes; ++q) {
      double dv_deta = 0.0;
      for (int p = 0; p < nnodes; ++p) {
        dv_deta += diff(q, p) * evolved(i, p, idx_vel);
      }
      const double cs = derived(i, q + 1, idx_cs);
      consider(cs > 0.0 ? -dv_deta / cs : 0.0, grid(i, q + 1), i);
    }
  }
  close_run();
  return result;
}

} // namespace athelas::diagnostics
