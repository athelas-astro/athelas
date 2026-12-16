#include "mixing/mix_operator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>

#include "basic_types.hpp"
#include "basis/polynomial_basis.hpp"
#include "geometry/mesh.hpp"
#include "interface/evolved_layout.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "loop_layout.hpp"
#include "math/sipg.hpp"
#include "radiation/rad_utilities.hpp"
#include "utils/error.hpp"

namespace athelas::mixing {

namespace {

// The sound speed in eta and in the decay, the trapping weight w and the
// trapped radiation pressure at point `point` of cell i (0 and nq + 1 are the
// face traces, 1..nq the nodes). Without radiation: c_s, w = 0, P = 0.
struct FluidSoundSpeed {
  double cs;
  double weight;
  double rad_pressure;
};

template <typename EvolvedView, typename DerivedView, typename PhiView>
KOKKOS_INLINE_FUNCTION auto
fluid_sound_speed(const SoundSpeedIndices &sound_idx, const int i,
                  const int point, const int nq, const EvolvedView &evolved,
                  const DerivedView &derived, const PhiView &phi)
    -> FluidSoundSpeed {
  const double cs = derived(i, point, sound_idx.cs);
  if (!sound_idx.enabled) {
    return {.cs = cs, .weight = 0.0, .rad_pressure = 0.0};
  }
  double e = 0.0;
  double f = 0.0;
  for (int j = 0; j < nq; ++j) {
    e += phi(i, point, j) * evolved(i, j, sound_idx.er);
    f += phi(i, point, j) * evolved(i, j, sound_idx.fr);
  }
  const double rho = derived(i, point, sound_idx.rho);
  const auto trapped = radiation::trapped_radiation(rho * e, rho * f);
  return {.cs = radiation::effective_sound_speed(cs, rho, trapped),
          .weight = trapped.weight,
          .rad_pressure = trapped.pressure};
}

// r at point `point` of cell i with `scaled` (the deviatoric operator in
// spherical geometry), else 1. Points 0 and nq + 1 are the faces.
template <typename GridView>
KOKKOS_INLINE_FUNCTION auto radial_scale(const GridView &grid,
                                         const bool scaled, const int i,
                                         const int point) -> double {
  return scaled ? grid(i, point) : 1.0;
}

// One coefficient set of a (set, cell, point) array, read as (cell, point).
template <typename View>
struct SetSlice {
  View view;
  int kset;
  KOKKOS_INLINE_FUNCTION auto operator()(const int i, const int q) const
      -> double {
    return view(kset, i, q);
  }
};

} // namespace

MixOperator::MixOperator(const ProblemIn *pin) {
  const auto *params = pin->param();
  const int nx = params->get<int>("mesh.nx");
  const int nq = params->get<int>("basis.nnodes");

  constants_ = {.A = params->get<double>("mix.A"),
                .B = params->get<double>("mix.B"),
                .C = params->get<double>("mix.C"),
                .D = params->get<double>("mix.D")};
  penalty_ = params->get<double>("mix.penalty");
  length_scale_ = params->get<double>("mix.length_scale");
  radiation_ = params->get<bool>("physics.radiation.enabled");

  // Mixed quantities, in the order of the evolved layout: the specific
  // volume, the velocity, the specific total fluid energy, the
  // specific radiation energy, the mass fractions, the tracers and the
  // package scalars (kappa).
  const EvolvedLayout layout(*params);
  const auto add = [this](const int v) -> int {
    mixed_vars_host_.push_back(v);
    return static_cast<int>(mixed_vars_host_.size()) - 1;
  };

  const int fluid = layout.fluid().s;
  add(fluid);

  var_indices_.velocity = add(fluid + 1);
  var_indices_.energy = add(fluid + 2);
  if (!layout.radiation().empty()) {
    var_indices_.radiation = add(layout.radiation().s);
  }

  for (const auto &block : {layout.composition(), layout.tracers()}) {
    for (int v = block.s; v <= block.e; ++v) {
      add(v);
    }
  }

  const int kappa = layout.package_scalar_index(KAPPA);
  const auto scalars = layout.package_scalars();
  for (int v = scalars.s; v <= scalars.e; ++v) {
    const int index = add(v);
    if (v == kappa) {
      var_indices_.kappa = index;
    }
  }

  const int nmixed = static_cast<int>(mixed_vars_host_.size());
  mixed_vars_ = AthelasArray1D<int>("mix :: mixed vars", nmixed);
  auto mixed_host = Kokkos::create_mirror_view(mixed_vars_);
  for (int k = 0; k < nmixed; ++k) {
    mixed_host(k) = mixed_vars_host_[k];
  }
  Kokkos::deep_copy(mixed_vars_, mixed_host);

  // Coefficient sets: K (0), K_rad (1, with radiation), and the realizable
  // stress coefficient (last).
  stress_set_ = radiation_ ? 2 : 1;
  const int nsets = stress_set_ + 1;
  auto set_host = Kokkos::create_mirror_view(
      coefficient_set_ = AthelasArray1D<int>("mix :: coefficient set", nmixed));
  for (int k = 0; k < nmixed; ++k) {
    set_host(k) = k == var_indices_.radiation ? 1 : 0;
  }
  Kokkos::deep_copy(coefficient_set_, set_host);
  k_node_ = AthelasArray3D<double>("mix :: k_node", nsets, nx + 2, nq);
  k_face_ = AthelasArray3D<double>("mix :: k_face", nsets, nx + 2, 2);
  inv_jacobian_ = AthelasArray2D<double>("mix :: inv_jacobian", nx + 2, nq + 2);
  wk_l_ = AthelasArray2D<double>("mix :: wk_l", nsets, nx + 2);
  wk_r_ = AthelasArray2D<double>("mix :: wk_r", nsets, nx + 2);
  pen_ = AthelasArray2D<double>("mix :: penalty", nsets, nx + 2);
  jump_ = AthelasArray2D<double>("mix :: jump", nx + 2, nmixed);
  avg_ = AthelasArray2D<double>("mix :: avg", nx + 2, nmixed);
  ln_rho_node_ = AthelasArray2D<double>("mix :: ln_rho_node", nx + 2, nq);
  p_node_ = AthelasArray2D<double>("mix :: p_node", nx + 2, nq);
  source_rate_ = AthelasArray2D<double>("mix :: source_rate", nx + 2, nq);
  stress_factor_ = AthelasArray2D<double>("mix :: stress factor", nx + 2, nq);
  source_scratch_ =
      AthelasArray4D<double>("mix :: source scratch", 1, nx + 2, nq, 1);
  field_jump_ = AthelasArray1D<double>("mix :: field jump", nx + 2);
  field_avg_ = AthelasArray1D<double>("mix :: field avg", nx + 2);
  sigma_node_ = AthelasArray2D<double>("mix :: sigma node", nx + 2, nq);
  sigma_face_ = AthelasArray1D<double>("mix :: sigma face", nx + 2);
  velocity_ = AthelasArray2D<double>("mix :: velocity", nx + 2, nq);
  internal_energy_ =
      AthelasArray2D<double>("mix :: internal energy", nx + 2, nq);
  rates_ = AthelasArray2D<double>("mix :: rates", nx + 2, nq);
  work_ = AthelasArray2D<double>("mix :: work", nx + 2, nq);
}

auto MixOperator::sound_speed_indices(const StageData &stage_data) const
    -> SoundSpeedIndices {
  SoundSpeedIndices sound_idx{
      .enabled = radiation_,
      .cs = stage_data.var_index("derived", "sound_speed"),
      .rho = stage_data.var_index("derived", "density")};
  if (radiation_) {
    sound_idx.er = stage_data.var_index("evolved", "specific_radiation_energy");
    sound_idx.fr = stage_data.var_index("evolved", "specific_radiation_flux");
  }
  return sound_idx;
}

void MixOperator::compute_coefficients(const StageData &stage_data) const {
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const int nsets = static_cast<int>(k_node_.extent(0));

  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const int idx_kappa = stage_data.evolved_layout().package_scalar_index(KAPPA);
  const int idx_vel = stage_data.var_index("evolved", "velocity");
  const auto sound_idx = sound_speed_indices(stage_data);
  const int stress_set = stress_set_;
  const bool spherical = mesh.do_geometry();

  auto evolved = stage_data.get_field("evolved");
  auto derived = stage_data.get_field("derived");
  auto dr = mesh.widths();
  auto dm_deta = mesh.dm_deta();
  auto sqrt_gm = mesh.sqrt_gm();
  auto grid = mesh.nodal_grid();
  auto high_order_nodes = mesh.node_placement_high_order();
  const auto &basis = stage_data.basis();
  auto phi = basis.phi();
  auto dphi = basis.dphi();
  auto stress_factor = stress_factor_;

  auto k_node = k_node_;
  auto k_face = k_face_;
  auto inv_jacobian = inv_jacobian_;
  auto wk_l = wk_l_;
  auto wk_r = wk_r_;
  auto pen = pen_;
  const double c_eta = constants_.C;
  const double c_pen = penalty_;
  const double length_scale = length_scale_;

  // K = rho eta, eta = C kappa c_s l, with c_s the effective sound speed of
  // gas and trapped radiation. Set 1 is K_rad = w K. The
  // stress set is f K, with f the realizability factor of the stress.
  // A negative kappa (before the bound limiter) does not mix.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: cell coefficients", DevExecSpace(),
      ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        sipg::fill_inverse_jacobian(i, nq, idx_tau, evolved, dm_deta, phi,
                                    sqrt_gm, high_order_nodes(i) == 1, dr(i),
                                    inv_jacobian);
        for (int point = 0; point < nq + 2; ++point) {
          const bool face = point == 0 || point == nq + 1;
          double kappa = 0.0;
          double rho = 0.0;
          if (face) {
            for (int j = 0; j < nq; ++j) {
              kappa += phi(i, point, j) * evolved(i, j, idx_kappa);
            }
            rho = derived(i, point, sound_idx.rho);
          } else {
            kappa = evolved(i, point - 1, idx_kappa);
            rho = 1.0 / evolved(i, point - 1, idx_tau);
          }
          const auto sound =
              fluid_sound_speed(sound_idx, i, point, nq, evolved, derived, phi);
          const double length = mix_length(length_scale, grid(i, point));
          const double k =
              rho * c_eta * std::max(kappa, 0.0) * sound.cs * length;
          // D = r d(v/r)/dr at the point (dv/dx in planar geometry).
          double du = 0.0;
          for (int j = 0; j < nq; ++j) {
            du += dphi(i, point, j) * evolved(i, j, idx_vel) /
                  radial_scale(grid, spherical, i, j + 1);
          }
          const double strain = radial_scale(grid, spherical, i, point) *
                                inv_jacobian(i, point) * du;
          const double factor = realizable_stress_factor(
              k, strain, rho * std::max(kappa, 0.0) * sound.cs * sound.cs);
          for (int kset = 0; kset < nsets; ++kset) {
            const double value = kset == stress_set ? factor * k
                                 : kset == 0        ? k
                                                    : sound.weight * k;
            if (face) {
              k_face(kset, i, point == 0 ? 0 : 1) = value;
            } else {
              k_node(kset, i, point - 1) = value;
            }
          }
          if (!face) {
            stress_factor(i, point - 1) = factor;
          }
        }
      });

  // Face coefficients (see mix_operator.hpp): the arithmetic face average of
  // K (sipg::ArithmeticAverage). The physical faces have none.
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Mix :: face coefficients", DevExecSpace(), 0,
      nsets - 1, ib.s, ib.e + 1, KOKKOS_LAMBDA(const int kset, const int i) {
        if (i == ib.s || i == ib.e + 1) {
          wk_l(kset, i) = 0.0;
          wk_r(kset, i) = 0.0;
          pen(kset, i) = 0.0;
          return;
        }
        const auto face = sipg::face_coefficients<sipg::ArithmeticAverage>(
            k_face(kset, i - 1, 1),
            sipg::face_width(inv_jacobian(i - 1, nq + 1), dr(i - 1), nq),
            k_face(kset, i, 0), sipg::face_width(inv_jacobian(i, 0), dr(i), nq),
            c_pen, nq);
        wk_l(kset, i) = face.wk_left;
        wk_r(kset, i) = face.wk_right;
        pen(kset, i) = face.eta;
      });
}

void MixOperator::diffusion_rates(const StageData &stage_data,
                                  AthelasArray4D<double> delta,
                                  const int stage) const {
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const int nmixed = static_cast<int>(mixed_vars_host_.size());

  auto evolved = stage_data.get_field("evolved");
  auto sqrt_gm = mesh.sqrt_gm();
  auto weights = mesh.weights();
  const auto &basis = stage_data.basis();
  auto phi = basis.phi();
  auto dphi = basis.dphi();
  auto inv_mkk = basis.inv_mass_matrix();

  auto mixed_vars = mixed_vars_;
  auto coefficient_set = coefficient_set_;
  auto k_node = k_node_;
  auto inv_jacobian = inv_jacobian_;
  auto wk_l = wk_l_;
  auto wk_r = wk_r_;
  auto pen = pen_;
  auto jump = jump_;
  auto avg = avg_;
  // fluid_rates sets the velocity and the energy rates (deviatoric stress), so
  // this scalar pass skips them.
  const auto indices = var_indices_;

  // Face jump [[f]] and average flux {K df/dr} of every scalar mixed
  // quantity. Zero at the physical faces.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: face traces", DevExecSpace(), ib.s,
      ib.e + 1, KOKKOS_LAMBDA(const int i) {
        for (int k = 0; k < nmixed; ++k) {
          if (k == indices.velocity || k == indices.energy) {
            continue;
          }
          if (i == ib.s || i == ib.e + 1) {
            jump(i, k) = 0.0;
            avg(i, k) = 0.0;
            continue;
          }
          const int v = mixed_vars(k);
          double f_left = 0.0;
          double grad_left = 0.0;
          double f_right = 0.0;
          double grad_right = 0.0;
          for (int j = 0; j < nq; ++j) {
            f_left += phi(i - 1, nq + 1, j) * evolved(i - 1, j, v);
            grad_left += dphi(i - 1, nq + 1, j) * evolved(i - 1, j, v);
            f_right += phi(i, 0, j) * evolved(i, j, v);
            grad_right += dphi(i, 0, j) * evolved(i, j, v);
          }
          grad_left *= inv_jacobian(i - 1, nq + 1);
          grad_right *= inv_jacobian(i, 0);
          jump(i, k) = f_left - f_right;
          const int kset = coefficient_set(k);
          avg(i, k) = wk_l(kset, i) * grad_left + wk_r(kset, i) * grad_right;
        }
      });

  // S_f = -a_h(f, phi_q) / m_q.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: sources", DevExecSpace(), ib.s, ib.e,
      KOKKOS_LAMBDA(const int i) {
        for (int k = 0; k < nmixed; ++k) {
          if (k == indices.velocity || k == indices.energy) {
            continue;
          }
          const int v = mixed_vars(k);
          Kokkos::Array<double, MAX_ORDER> dfdr{};
          for (int p = 0; p < nq; ++p) {
            double sum = 0.0;
            for (int j = 0; j < nq; ++j) {
              sum += dphi(i, p + 1, j) * evolved(i, j, v);
            }
            dfdr[p] = inv_jacobian(i, p + 1) * sum;
          }
          const int kset = coefficient_set(k);
          const SetSlice<decltype(k_node)> k_set{.view = k_node, .kset = kset};
          for (int q = 0; q < nq; ++q) {
            double rhs = sipg::sipg_residual_volume_term(
                i, q, nq, weights, sqrt_gm, k_set, dphi, dfdr);
            rhs += sipg::sipg_residual_face_term<Interface::Right>(
                avg(i + 1, k), jump(i + 1, k), wk_l(kset, i + 1),
                pen(kset, i + 1), phi(i, nq + 1, q), dphi(i, nq + 1, q),
                inv_jacobian(i, nq + 1), sqrt_gm(i, nq + 1));
            rhs += sipg::sipg_residual_face_term<Interface::Left>(
                avg(i, k), jump(i, k), wk_r(kset, i), pen(kset, i),
                phi(i, 0, q), dphi(i, 0, q), inv_jacobian(i, 0), sqrt_gm(i, 0));
            delta(stage, i, q, k) = rhs * inv_mkk(i, q);
          }
        }
      });

  // The velocity and the fluid energy use the deviatoric stress.
  fluid_rates(stage_data, delta, stage);
}

void MixOperator::add_kappa_source(const StageData &stage_data,
                                   AthelasArray4D<double> delta,
                                   const int stage, const int index) const {
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const int idx_kappa = stage_data.evolved_layout().package_scalar_index(KAPPA);
  const int idx_pressure = stage_data.var_index("derived", "pressure");
  const auto sound_idx = sound_speed_indices(stage_data);

  auto evolved = stage_data.get_field("evolved");
  auto derived = stage_data.get_field("derived");
  auto sqrt_gm = mesh.sqrt_gm();
  auto grid = mesh.nodal_grid();
  auto dr = mesh.widths();
  auto dm_deta = mesh.dm_deta();
  auto mass = mesh.mass();
  const auto &basis = stage_data.basis();
  auto phi = basis.phi();
  auto dphi = basis.dphi();

  auto inv_jacobian = inv_jacobian_;
  auto ln_rho_node = ln_rho_node_;
  auto p_node = p_node_;
  auto source_rate = source_rate_;
  auto stress_factor = stress_factor_;
  const double length_scale = length_scale_;
  const auto constants = constants_;

  const bool write_diagnostics = stage_data.has_field("mix");
  auto diagnostics = write_diagnostics ? stage_data.get_field("mix")
                                       : AthelasArray3D<double>{};

  // Nodal ln(rho) and the pressure of the fluid (gas and trapped radiation)
  // for growth_rate.
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Mix :: nodal ln rho and P", DevExecSpace(), ib.s,
      ib.e, 0, nq - 1, KOKKOS_LAMBDA(const int i, const int q) {
        ln_rho_node(i, q) = -std::log(evolved(i, q, idx_tau));
        p_node(i, q) = derived(i, q + 1, idx_pressure);
        if (sound_idx.enabled) {
          const auto sound =
              fluid_sound_speed(sound_idx, i, q + 1, nq, evolved, derived, phi);
          p_node(i, q) += sound.weight * sound.rad_pressure;
        }
      });

  // Growth rate Gamma = sqrt(max(0, g d(ln rho)/dr)) at the nodes
  // (growth_rate), and the kappa growth and decay. The cells next to a
  // physical face have no growth.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: kappa source", DevExecSpace(), ib.s,
      ib.e, KOKKOS_LAMBDA(const int i) {
        const bool interior = i > ib.s && i < ib.e;
        for (int q = 0; q < nq; ++q) {
          const double gamma =
              interior ? growth_rate(i, q, nq, ln_rho_node, p_node, phi, dphi,
                                     inv_jacobian, dm_deta, sqrt_gm, dr, mass)
                       : 0.0;
          const double kappa = std::max(evolved(i, q, idx_kappa), 0.0);
          const double cs =
              fluid_sound_speed(sound_idx, i, q + 1, nq, evolved, derived, phi)
                  .cs;
          const double length = mix_length(length_scale, grid(i, q + 1));
          delta(stage, i, q, index) +=
              kappa_source(constants, kappa, gamma, cs, length);
          source_rate(i, q) = kappa_source_rate(constants, gamma, cs, length);

          if (write_diagnostics) {
            diagnostics(i, q, 0) = constants.C * kappa * cs * length;
            diagnostics(i, q, 1) = gamma;
            // kappa = <du^2> / c_s^2: turbulent kinetic energy per unit mass.
            diagnostics(i, q, 2) = 0.5 * kappa * cs * cs;
            diagnostics(i, q, 3) = stress_factor(i, q);
          }
        }
      });
  source_rate_ready_ = true;
}

auto MixOperator::max_source_rate(const StageData &stage_data) const -> double {
  // Before the first stage (a new run or a restart) the rates come from the
  // current state.
  if (!source_rate_ready_) {
    compute_coefficients(stage_data);
    add_kappa_source(stage_data, source_scratch_, 0, 0);
  }
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  auto source_rate = source_rate_;
  double rate = 0.0;
  athelas::par_reduce(
      DEFAULT_LOOP_PATTERN, "Mix :: max source rate", DevExecSpace(), ib.s,
      ib.e, 0, nq - 1,
      KOKKOS_LAMBDA(const int i, const int q, double &lmax) {
        lmax = std::max(lmax, source_rate(i, q));
      },
      Kokkos::Max<double>(rate));
  return rate;
}

auto MixOperator::max_diffusion_rate(const StageData &stage_data) const
    -> double {
  // The coefficients of the current state.
  compute_coefficients(stage_data);

  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const bool spherical = mesh.do_geometry();
  auto weights = mesh.weights();
  auto sqrt_gm = mesh.sqrt_gm();
  auto dm_deta = mesh.dm_deta();
  auto grid = mesh.nodal_grid();
  const auto &basis = stage_data.basis();
  auto phi = basis.phi();
  auto dphi = basis.dphi();
  auto inv_jacobian = inv_jacobian_;

  // Set 0 (K) bounds the other sets: w K and f K have smaller entries.
  auto k_node = Kokkos::subview(k_node_, 0, Kokkos::ALL, Kokkos::ALL);
  auto wk_l = Kokkos::subview(wk_l_, 0, Kokkos::ALL);
  auto wk_r = Kokkos::subview(wk_r_, 0, Kokkos::ALL);
  auto pen = Kokkos::subview(pen_, 0, Kokkos::ALL);

  // The largest Gershgorin row sum of the scalar operator
  // bounds the largest eigenvalue of M^-1 A.
  double rate = 0.0;
  athelas::par_reduce(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: diffusion rate", DevExecSpace(), ib.s,
      ib.e,
      KOKKOS_LAMBDA(const int i, double &lmax) {
        double row_max = 0.0;
        for (int q = 0; q < nq; ++q) {
          row_max = Kokkos::max(
              row_max,
              sipg::gershgorin_row_sum(i, q, nq, inv_jacobian, weights, sqrt_gm,
                                       k_node, phi, dphi, wk_l, wk_r, pen,
                                       dm_deta, i > ib.s, i < ib.e));
        }
        // The deviatoric (momentum) operator has the metric r^4: near the
        // origin its largest eigenvalue grows by (r_face / r_node)^2 over
        // the scalar one.
        const double ratio = spherical ? grid(i, nq + 1) / grid(i, 1) : 1.0;
        lmax = Kokkos::max(lmax, row_max * ratio * ratio);
      },
      Kokkos::Max<double>(rate));
  return rate;
}

void MixOperator::face_traces(const StageData &stage_data,
                              AthelasArray2D<double> f, const int kset,
                              const bool deviatoric) const {
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const bool scaled = deviatoric && mesh.do_geometry();

  auto grid = mesh.nodal_grid();
  const auto &basis = stage_data.basis();
  auto phi = basis.phi();
  auto dphi = basis.dphi();
  auto inv_jacobian = inv_jacobian_;
  auto wk_l = wk_l_;
  auto wk_r = wk_r_;
  auto jump = field_jump_;
  auto avg = field_avg_;

  // Face jump [[u]] and {K du/dr} of u = f / r (scaled) or u = f. Zero at the
  // physical faces.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: field face traces", DevExecSpace(),
      ib.s, ib.e + 1, KOKKOS_LAMBDA(const int i) {
        if (i == ib.s || i == ib.e + 1) {
          jump(i) = 0.0;
          avg(i) = 0.0;
          return;
        }
        double u_left = 0.0;
        double grad_left = 0.0;
        double u_right = 0.0;
        double grad_right = 0.0;
        for (int j = 0; j < nq; ++j) {
          const double ul =
              f(i - 1, j) / radial_scale(grid, scaled, i - 1, j + 1);
          const double ur = f(i, j) / radial_scale(grid, scaled, i, j + 1);
          u_left += phi(i - 1, nq + 1, j) * ul;
          grad_left += dphi(i - 1, nq + 1, j) * ul;
          u_right += phi(i, 0, j) * ur;
          grad_right += dphi(i, 0, j) * ur;
        }
        grad_left *= inv_jacobian(i - 1, nq + 1);
        grad_right *= inv_jacobian(i, 0);
        jump(i) = u_left - u_right;
        avg(i) = wk_l(kset, i) * grad_left + wk_r(kset, i) * grad_right;
      });
}

void MixOperator::sipg_rates(const StageData &stage_data,
                             AthelasArray2D<double> f, const int kset,
                             const bool deviatoric,
                             AthelasArray2D<double> out) const {
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const bool scaled = deviatoric && mesh.do_geometry();

  auto sqrt_gm = mesh.sqrt_gm();
  auto weights = mesh.weights();
  auto grid = mesh.nodal_grid();
  const auto &basis = stage_data.basis();
  auto phi = basis.phi();
  auto dphi = basis.dphi();
  auto k_node = k_node_;
  auto inv_jacobian = inv_jacobian_;
  auto wk_l = wk_l_;
  auto wk_r = wk_r_;
  auto pen = pen_;
  auto jump = field_jump_;
  auto avg = field_avg_;

  face_traces(stage_data, f, kset, deviatoric);

  // -a(u, phi_q) with the metric sqrt(g) r^2 (scaled) or sqrt(g), divided by
  // r_q (scaled).
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: field rates", DevExecSpace(), ib.s,
      ib.e, KOKKOS_LAMBDA(const int i) {
        const auto metric = [&](const int point) {
          const double rs = radial_scale(grid, scaled, i, point);
          return sqrt_gm(i, point) * rs * rs;
        };
        Kokkos::Array<double, MAX_ORDER> dudr{};
        for (int p = 0; p < nq; ++p) {
          double sum = 0.0;
          for (int j = 0; j < nq; ++j) {
            sum += dphi(i, p + 1, j) * f(i, j) /
                   radial_scale(grid, scaled, i, j + 1);
          }
          dudr[p] = inv_jacobian(i, p + 1) * sum;
        }
        for (int q = 0; q < nq; ++q) {
          double rhs = 0.0;
          for (int p = 0; p < nq; ++p) {
            rhs -= weights(p) * metric(p + 1) * k_node(kset, i, p) *
                   dphi(i, p + 1, q) * dudr[p];
          }
          rhs += sipg::sipg_residual_face_term<Interface::Right>(
              avg(i + 1), jump(i + 1), wk_l(kset, i + 1), pen(kset, i + 1),
              phi(i, nq + 1, q), dphi(i, nq + 1, q), inv_jacobian(i, nq + 1),
              metric(nq + 1));
          rhs += sipg::sipg_residual_face_term<Interface::Left>(
              avg(i), jump(i), wk_r(kset, i), pen(kset, i), phi(i, 0, q),
              dphi(i, 0, q), inv_jacobian(i, 0), metric(0));
          out(i, q) = rhs / radial_scale(grid, scaled, i, q + 1);
        }
      });
}

void MixOperator::scalar_rates(const StageData &stage_data,
                               AthelasArray2D<double> f, const int kset,
                               AthelasArray2D<double> out) const {
  sipg_rates(stage_data, f, kset, false, out);
}

void MixOperator::velocity_rates(const StageData &stage_data,
                                 AthelasArray2D<double> v,
                                 AthelasArray2D<double> out) const {
  sipg_rates(stage_data, v, stress_set_, true, out);
}

void MixOperator::stress(const StageData &stage_data,
                         AthelasArray2D<double> b) const {
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const bool scaled = mesh.do_geometry();

  // The face traces of u = b / r: field_jump_, field_avg_.
  const int kset = stress_set_;
  face_traces(stage_data, b, kset, true);

  auto grid = mesh.nodal_grid();
  auto dphi = stage_data.basis().dphi();
  auto k_node = k_node_;
  auto inv_jacobian = inv_jacobian_;
  auto pen = pen_;
  auto jump = field_jump_;
  auto avg = field_avg_;
  auto sigma_node = sigma_node_;
  auto sigma_face = sigma_face_;

  // The numerical flux of velocity_rates, {K du/dr} - penalty [[u]], times
  // r: sigma = K r du/dr = K D. Zero at the physical faces.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: face stress", DevExecSpace(), ib.s,
      ib.e + 1, KOKKOS_LAMBDA(const int i) {
        sigma_face(i) = radial_scale(grid, scaled, i, 0) *
                        (avg(i) - pen(kset, i) * jump(i));
      });

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: node stress", DevExecSpace(), ib.s,
      ib.e, KOKKOS_LAMBDA(const int i) {
        for (int p = 0; p < nq; ++p) {
          double sum = 0.0;
          for (int j = 0; j < nq; ++j) {
            sum += dphi(i, p + 1, j) * b(i, j) /
                   radial_scale(grid, scaled, i, j + 1);
          }
          sigma_node(i, p) = k_node(kset, i, p) *
                             radial_scale(grid, scaled, i, p + 1) *
                             inv_jacobian(i, p + 1) * sum;
        }
      });
}

void MixOperator::work_rates(const StageData &stage_data,
                             AthelasArray2D<double> a, AthelasArray2D<double> b,
                             AthelasArray2D<double> out) const {
  stress(stage_data, b);

  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  auto sqrt_gm = mesh.sqrt_gm();
  auto weights = mesh.weights();
  const auto &basis = stage_data.basis();
  auto phi = basis.phi();
  auto dphi = basis.dphi();
  auto sigma_node = sigma_node_;
  auto sigma_face = sigma_face_;

  // The weak form of (1 / rho r^2) d/dr (r^2 a sigma): the volume term and
  // the face flux {a} sigma_face, which enters the two cells of a face with
  // opposite signs (conservative). The physical faces have no flux.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mix :: work rates", DevExecSpace(), ib.s,
      ib.e, KOKKOS_LAMBDA(const int i) {
        double a_right = 0.0;
        double a_left = 0.0;
        if (i < ib.e) {
          for (int j = 0; j < nq; ++j) {
            a_right += 0.5 * (phi(i, nq + 1, j) * a(i, j) +
                              phi(i + 1, 0, j) * a(i + 1, j));
          }
        }
        if (i > ib.s) {
          for (int j = 0; j < nq; ++j) {
            a_left += 0.5 * (phi(i - 1, nq + 1, j) * a(i - 1, j) +
                             phi(i, 0, j) * a(i, j));
          }
        }
        for (int q = 0; q < nq; ++q) {
          double rhs = 0.0;
          for (int p = 0; p < nq; ++p) {
            rhs -= weights(p) * sqrt_gm(i, p + 1) * a(i, p) * sigma_node(i, p) *
                   dphi(i, p + 1, q);
          }
          rhs += sqrt_gm(i, nq + 1) * a_right * sigma_face(i + 1) *
                 phi(i, nq + 1, q);
          rhs -= sqrt_gm(i, 0) * a_left * sigma_face(i) * phi(i, 0, q);
          out(i, q) = rhs;
        }
      });
}

void MixOperator::fluid_rates(const StageData &stage_data,
                              AthelasArray4D<double> delta,
                              const int stage) const {
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  const int idx_vel = stage_data.var_index("evolved", "velocity");
  const int idx_energy =
      stage_data.var_index("evolved", "specific_total_fluid_energy");
  const auto indices = var_indices_;
  auto evolved = stage_data.get_field("evolved");
  auto inv_mkk = stage_data.basis().inv_mass_matrix();
  auto v = velocity_;
  auto e = internal_energy_;
  auto rates = rates_;
  auto work = work_;

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Mix :: fluid fields", DevExecSpace(), ib.s, ib.e,
      0, nq - 1, KOKKOS_LAMBDA(const int i, const int q) {
        v(i, q) = evolved(i, q, idx_vel);
        e(i, q) = evolved(i, q, idx_energy) - 0.5 * v(i, q) * v(i, q);
      });

  velocity_rates(stage_data, v, rates);
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Mix :: velocity delta", DevExecSpace(), ib.s, ib.e,
      0, nq - 1, KOKKOS_LAMBDA(const int i, const int q) {
        delta(stage, i, q, indices.velocity) = rates(i, q) * inv_mkk(i, q);
      });

  // Energy: diffusion of the specific internal energy and the work of the
  // stress.
  scalar_rates(stage_data, e, 0, rates);
  work_rates(stage_data, v, v, work);
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Mix :: energy delta", DevExecSpace(), ib.s, ib.e,
      0, nq - 1, KOKKOS_LAMBDA(const int i, const int q) {
        delta(stage, i, q, indices.energy) =
            (rates(i, q) + work(i, q)) * inv_mkk(i, q);
      });
}
} // namespace athelas::mixing
