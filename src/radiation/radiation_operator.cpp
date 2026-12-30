// The implicit radiation operator: the residual, its Jacobian in physical
// columns, and the frozen SIPG transport coefficients.

#include <cmath>

#include "basic_types.hpp"
#include "basis/polynomial_basis.hpp"
#include "bc/boundary_conditions.hpp"
#include "eos/eos_variant.hpp"
#include "fluid/fluid_utilities.hpp"
#include "fluid/thermodynamic_reconstruction.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "loop_layout.hpp"
#include "math/sipg.hpp"
#include "math/utils.hpp"
#include "radiation/closure.hpp"
#include "radiation/flux_limiter.hpp"
#include "radiation/implicit_moments_package.hpp"
#include "radiation/implicit_moments_solver.hpp"
#include "radiation/newton_coordinates.hpp"
#include "radiation/rad_utilities.hpp"
#include "radiation/sipg_diffusion.hpp"

namespace athelas::radiation {
using basis::basis_eval, basis::geometric_weak_eta_derivative;

namespace {
namespace face_var = detail::face_var;
namespace newton_var = detail::newton_var;
namespace state_var = detail::state_var;
using detail::newton_index;

// The equilibrium face speed a_eq is smoothed at this fraction of the face
// gas sound speed.
constexpr double equilibrium_speed_smoothing = 1.0e-3;

// The gas pressure at a face trace of the iterate u, and its derivative with
// respect to the specific internal energy (with_derivative). The pressure is
// the EOS trace plus the face pressure offset of the stage (the hydrostatic
// face reconstruction of coupled gravity, zero otherwise); the offset is fixed
// over the solve, so it does not change the derivative. A trace without a
// valid gas state (face_gas_state) takes the lagged pressure of the last
// refresh, which already includes the offset, with zero derivative: the
// residual and the Jacobian take the same branch at the same state.
struct FacePressure {
  double pressure;
  double d_pressure_d_sie;
};

template <typename Phi, typename State, typename Lambda>
KOKKOS_INLINE_FUNCTION auto
face_pressure(const eos::EOS &eos, const Phi &phi, const State &u,
              const Lambda &eos_lambda, const int i, const int q, const int nq,
              const double pressure_offset, const double lagged_pressure,
              const bool with_derivative) -> FacePressure {
  const auto gas = detail::face_gas_state(eos, phi, u, eos_lambda, i, q, nq,
                                          with_derivative);
  if (!gas.valid) {
    return {.pressure = lagged_pressure, .d_pressure_d_sie = 0.0};
  }
  return {.pressure = gas.pressure + pressure_offset,
          .d_pressure_d_sie = gas.d_pressure_d_sie};
}

// The traces on both sides of face i: density, fluid velocity and the
// volumetric radiation moments.
struct FaceTraces {
  double rho_left;
  double rho_right;
  double v_left;
  double v_right;
  RadState left;
  RadState right;
};

KOKKOS_INLINE_FUNCTION
auto face_traces(const TransportFaceScratch &faces, const int i) -> FaceTraces {
  const double rho_left = 1.0 / faces.u_f_l(i, face_var::specific_volume);
  const double rho_right = 1.0 / faces.u_f_r(i, face_var::specific_volume);
  return {.rho_left = rho_left,
          .rho_right = rho_right,
          .v_left = faces.u_f_l(i, face_var::velocity),
          .v_right = faces.u_f_r(i, face_var::velocity),
          .left = {.E = faces.u_f_l(i, face_var::rad_energy) * rho_left,
                   .F = faces.u_f_l(i, face_var::rad_flux) * rho_left},
          .right = {.E = faces.u_f_r(i, face_var::rad_energy) * rho_right,
                    .F = faces.u_f_r(i, face_var::rad_flux) * rho_right}};
}

// Add value to the radiation row (q, var) of a Jacobian block, and to the
// total row that contains that radiation equation
KOKKOS_INLINE_FUNCTION
void add_transport(const AthelasArray3D<double> &matrix, const int blk,
                   const int q, const int var, const int col,
                   const double value) {
  constexpr double inv_c2 = 1.0 / (constants::c_cgs * constants::c_cgs);
  matrix(blk, newton_index(q, var), col) += value;
  if (var == newton_var::rad_energy) {
    matrix(blk, newton_index(q, newton_var::energy), col) += value;
  } else {
    matrix(blk, newton_index(q, newton_var::momentum), col) += inv_c2 * value;
  }
}

// Add the flux limiter terms of one node to its radiation rows in a Jacobian
// block. The columns are the radiation energies of cell k. e_row, f_row: the
// derivatives of the two rows with respect to the limit. d_limit_d_energy: the
// derivative of the limit with respect to the radiation energy of cell k,
// integrated over the cell mass.
KOKKOS_INLINE_FUNCTION
void add_limiter_block(const AthelasArray3D<double> &matrix, const int blk,
                       const int q, const int k, const int nq,
                       const AthelasArray1D<double> &weights,
                       const AthelasArray2D<double> &dm_deta,
                       const double e_row, const double f_row,
                       const double d_limit_d_energy) {
  for (int p = 0; p < nq; ++p) {
    const int col = newton_index(p, newton_var::rad_energy);
    const double d_limit = d_limit_d_energy * weights(p) * dm_deta(k, p);
    matrix(blk, newton_index(q, newton_var::rad_energy), col) +=
        e_row * d_limit;
    matrix(blk, newton_index(q, newton_var::rad_flux), col) += f_row * d_limit;
  }
}

// The data of the radiation-matter sources at the nodes. Copy by value into
// kernels.
struct SourceData {
  AthelasArray3D<double> evolved;
  int idx_tau = 0;
  AthelasArray3D<double> eos_lambda;
  AthelasArray3D<double> bulk; // only with ionization
  FrozenRadiationPhysics frozen;
  bool ionization = false;
  double dt_aii = 0.0;

  // The source inputs at node q of cell i for the given state and
  // temperature. limiter_opacity: the flux limiter opacity of the node, added
  // to the frozen Rosseland mean. Fills lambda with the EOS lambda of the
  // node.
  KOKKOS_INLINE_FUNCTION
  auto inputs(const int i, const int q, const AthelasArray3D<double> &state,
              const double temperature, const eos::EOS *eos,
              const Opacity *opac, double *lambda,
              const double limiter_opacity) const -> RadSourceInputs {
    double X = 0.0;
    double Z = 0.0;
    if (ionization) {
      X = bulk(i, q + 1, 0);
      Z = bulk(i, q + 1, 2);
    }

    for (int k = 0; k < eos::EOS_LAMBDA_SIZE; ++k) {
      lambda[k] = eos_lambda(i, q + 1, k);
    }

    return {
        .rho = 1.0 / evolved(i, q, idx_tau),
        .e = state(i, q, state_var::total_energy),
        .v = state(i, q, state_var::velocity),
        .erad = state(i, q, state_var::rad_energy),
        .frad = state(i, q, state_var::rad_flux),
        .etot = 0.0,
        .m_tot = 0.0,
        .X = X,
        .Z = Z,
        .dt_a_ii = dt_aii,
        .eos = eos,
        .opac = opac,
        .use_temperature_override = true,
        .temperature_override = temperature,
        .kappa_planck = frozen.planck(i, q + 1),
        .kappa_rosseland = frozen.rosseland(i, q + 1) + limiter_opacity,
    };
  }
};

auto make_source_data(const StageData &stage, const double dt_aii,
                      const AthelasArray3D<double> eos_lambda,
                      const FrozenRadiationPhysics &frozen) -> SourceData {
  const bool ionization = stage.enabled("ionization");
  return {.evolved = stage.get_field("evolved"),
          .idx_tau = stage.var_index("evolved", "specific_volume"),
          .eos_lambda = eos_lambda,
          .bulk = ionization ? stage.get_field("bulk_composition")
                             : AthelasArray3D<double>{},
          .frozen = frozen,
          .ionization = ionization,
          .dt_aii = dt_aii};
}

// The flux limiter of the stage.
auto make_flux_limiter(const StageData &stage,
                       const AthelasArray1D<double> theta, const bool enabled)
    -> flux_limiter::FluxLimiter {
  const auto &mesh = stage.mesh();
  return {.enabled = enabled,
          .spherical = mesh.do_geometry(),
          .ib = IndexRange(mesh.domain<Domain::Interior>()),
          .idx_tau = stage.var_index("evolved", "specific_volume"),
          .idx_rad_energy = state_var::rad_energy,
          .evolved = stage.get_field("evolved"),
          .theta = theta,
          .weights = mesh.weights(),
          .dm_deta = mesh.dm_deta(),
          .x_l = mesh.x_l()};
}
} // namespace

void ImplicitRadiationMomentsPackage::compute_sipg_coefficients(
    const StageData &stage_data, AthelasArray2D<double> frozen_rosseland) {
  const auto &mesh = stage_data.mesh();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());

  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const int idx_rho = stage_data.var_index("derived", "density");

  auto evolved = stage_data.get_field("evolved");
  auto derived = stage_data.get_field("derived");
  auto dr = mesh.widths();
  auto dm_deta = mesh.dm_deta();
  auto sqrt_gm = mesh.sqrt_gm();
  auto high_order_nodes = mesh.node_placement_high_order();
  auto phi = stage_data.basis().phi();
  auto sipg = sipg_;

  const auto thick_exponent = params_.get<int>("sipg.thick_exponent");
  const auto penalty = params_.get<double>("sipg.penalty");

  // Per-element weight and per-node conductivity. theta is a single value per
  // element. It uses the quadrature-weighted harmonic mean of the extinction
  // over the volume nodes, so one thin node makes the cell thin, as at faces.
  // D is evaluated per node so the volume term sees the real spatial variation
  // of the diffusivity. The extinction sigma = kappa_R rho uses the frozen
  // Rosseland mean (both face traces included), the same one as the sources,
  // so the coefficients change only with the frozen data.
  auto quad_weights = mesh.weights();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: SIPG :: cell coefficients",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        // Store D first; theta is applied once the cell mean is known.
        // sigma_cell = sum_q w_q / sum_q (w_q / sigma_q).
        double resistance = 0.0;
        double total = 0.0;
        bool transparent = false;
        for (int q = 0; q < nq; ++q) {
          const double rho = 1.0 / evolved(i, q, idx_tau);
          const double sigma = rho * frozen_rosseland(i, q + 1);
          sipg.k_node(i, q) = diffusion_coefficient(sigma);
          total += quad_weights(q);
          if (sigma <= 0.0) {
            transparent = true;
          } else {
            resistance += quad_weights(q) / sigma;
          }
        }
        const double sigma_cell = transparent ? 0.0 : total / resistance;
        const double tau_cell = resolution_optical_depth(sigma_cell, dr(i), nq);
        const double theta = thick_weight(tau_cell, thick_exponent);
        sipg.tau_cell(i) = tau_cell;
        sipg.theta_cell(i) = theta;
        for (int q = 0; q < nq; ++q) {
          sipg.k_node(i, q) *= theta;
        }

        // Bare diffusivity at the cell's own face traces. theta is applied
        // later, per face, from the shared theta_f.
        const double rho_l = derived(i, 0, idx_rho);
        const double rho_r = derived(i, nq + 1, idx_rho);
        sipg.d_face(i, 0) =
            diffusion_coefficient(rho_l * frozen_rosseland(i, 0));
        sipg.d_face(i, 1) =
            diffusion_coefficient(rho_r * frozen_rosseland(i, nq + 1));

        // Metric of the cell map (SipgScratch::inv_jacobian).
        sipg::fill_inverse_jacobian(i, nq, idx_tau, evolved, dm_deta, phi,
                                    sqrt_gm, high_order_nodes(i) == 1, dr(i),
                                    sipg.inv_jacobian);
      });

  // Per-face coefficients. The SIPG face branch is switched off at the two
  // physical boundaries, where the diffusive operator has no second side. The
  // adjacent cell keeps its SIPG volume term, which is the homogeneous Neumann
  // closure.
  //
  // The hyperbolic blend is handled separately. A physical InteriorFlux face
  // evaluates the M1 flux from the interior trace alone, so it must fade F_0
  // by the adjacent cell's own theta_K; otherwise that face transports the
  // full F_0 while the cell's volume term retains only (1 - theta) of it. At
  // theta -> 1 the faded boundary flux is G_eq, i.e. zero normal comoving
  // flux, which is exactly what the retained SIPG volume term already
  // imposes -- the two branches then agree instead of contradicting.
  // NB: a thick InteriorFlux face thus insulates diffusion; transmissive TODO.
  //
  // Physical incoming-radiation conditions (Marshak, free-streaming) and the
  // reflecting closure are left alone: fading F_0 there would delete the
  // physical boundary transport those conditions exist to supply.
  const auto rad_bcs = bc::radiation_bc_data(bcs_);
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: SIPG :: face coefficients",
      DevExecSpace(), ib.s, ib.e + 1, KOKKOS_LAMBDA(const int i) {
        if (i == ib.s || i == ib.e + 1) {
          const bool inner = (i == ib.s);
          const auto bc_type = inner ? rad_bcs[0].type : rad_bcs[1].type;
          const int adjacent = inner ? ib.s : ib.e;
          const bool interior_flux = bc_type == bc::BcType::InteriorFlux;
          sipg.theta_blend(i) = interior_flux ? sipg.theta_cell(adjacent) : 0.0;
          sipg.wk_l(i) = 0.0;
          sipg.wk_r(i) = 0.0;
          sipg.eta(i) = 0.0;
          return;
        }

        // Local widths at the face traces (sipg::face_width).
        const double h_l =
            sipg::face_width(sipg.inv_jacobian(i - 1, nq + 1), dr(i - 1), nq);
        const double h_r = sipg::face_width(sipg.inv_jacobian(i, 0), dr(i), nq);

        // A single face value used by both sides.
        // Blend the two optical depths and then evaluate theta once,
        // rather than combining the two thetas: theta saturates at 1 well
        // before tau does, so combining the saturated values loses the
        // information about which side is thinner.
        // The harmonic mean is at most 2 min(tau_L, tau_R): the thinner side
        // controls, so one thin neighbor turns on the M1 branch.
        const double tau_f =
            math::utils::harmonic_mean(sipg.tau_cell(i - 1), sipg.tau_cell(i));
        const double theta_f = thick_weight(tau_f, thick_exponent);

        // Interior faces blend with the same shared weight the SIPG face
        // coefficients use, so the two branches switch over together.
        sipg.theta_blend(i) = theta_f;

        // Weight the face conductivities by the shared theta_f
        const double k_l = theta_f * sipg.d_face(i - 1, 1);
        const double k_r = theta_f * sipg.d_face(i, 0);

        const auto face = sipg::face_coefficients<sipg::HarmonicAverage>(
            k_l, h_l, k_r, h_r, penalty, nq);
        sipg.wk_l(i) = face.wk_left;
        sipg.wk_r(i) = face.wk_right;
        sipg.eta(i) = face.eta;
      });
}

void ImplicitRadiationMomentsPackage::evaluate_residual(
    AthelasArray2D<double> out, AthelasArray3D<double> state,
    AthelasArray3D<double> predictor, const StageData &stage_data,
    const double dt_aii, AthelasArray2D<double> temperature,
    FrozenRadiationPhysics frozen) {
  constexpr double c2 = constants::c_cgs * constants::c_cgs;
  constexpr double inv_c2 = 1.0 / c2;
  const auto &mesh = stage_data.mesh();
  const auto &basis = stage_data.basis();
  const int nq = mesh.n_nodes();
  const IndexRange ib(mesh.domain<Domain::Interior>());

  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const int idx_vstar = stage_data.var_index("interface", "interface_velocity");

  // The predictor is in evolved-field columns.
  const auto indices = detail::state_indices(stage_data);

  auto evolved = stage_data.get_field("evolved");
  auto interface = stage_data.get_field<AthelasArray2D<double>>("interface");
  auto pressure_offset =
      stage_data.get_field<AthelasArray2D<double>>("face_pressure_offset");
  const auto &eos = stage_data.eos();
  const auto &opac = stage_data.opac();
  const bool spherical = spherical_;
  const bool hybrid = hybrid_;

  const auto sources =
      make_source_data(stage_data, dt_aii, scratch_.eos_lambda, frozen);
  auto faces = faces_;
  auto sipg = sipg_;
  const auto limiter = make_flux_limiter(stage_data, sipg_.theta_cell,
                                         controls_.flux_limiter && hybrid);

  auto phi = basis.phi();
  auto dphi = basis.dphi();
  auto mkk = basis.mass_matrix();
  auto dr = mesh.widths();
  auto weights = mesh.weights();
  auto sqrt_gm = mesh.sqrt_gm();
  const auto rad_bcs = bc::radiation_bc_data(bcs_);
  // The frame velocity of the iterate (refresh_frame_velocity).
  auto lagged_contact = lagged_contact_;
  auto eos_lambda = scratch_.eos_lambda;

  // Refresh halo cells so face states have valid stencil data.
  bc::ghost_fill(state, stage_data, bcs_);

  // Face traces: u_f_l is the state at the right edge of cell i - 1, u_f_r at
  // the left edge of cell i.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: residual :: faces",
      DevExecSpace(), ib.s, ib.e + 1, KOKKOS_LAMBDA(const int i) {
        constexpr Kokkos::Array<int, face_var::nvars> column = {
            state_var::specific_volume, state_var::rad_energy,
            state_var::rad_flux, state_var::velocity};
        for (int k = 0; k < face_var::nvars; ++k) {
          faces.u_f_l(i, k) =
              basis_eval<Interface::Right>(phi, state, i - 1, column[k]);
          faces.u_f_r(i, k) =
              basis_eval<Interface::Left>(phi, state, i, column[k]);
        }
      });

  // SIPG face traces of the volumetric radiation energy and of its physical
  // gradient dE/dr.
  //
  // Building E node-by-node as U * rho and then interpolating makes the
  // constant-state null property exact: for uniform volumetric E the trace is
  // E0 * sum_j phi_j = E0 on both side and the gradient
  // is E0 * sum_j dphi_j = 0. The interpolated-density form has
  // neither identity.
  if (hybrid) {
    athelas::par_for(
        DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: SIPG :: face traces",
        DevExecSpace(), ib.s, ib.e + 1, KOKKOS_LAMBDA(const int i) {
          if (i == ib.s || i == ib.e + 1) {
            sipg.jump(i) = 0.0;
            sipg.avg(i) = 0.0;
            return;
          }

          double e_left = 0.0;
          double grad_left = 0.0;
          for (int j = 0; j < nq; ++j) {
            const double e_vol = state(i - 1, j, state_var::rad_energy) /
                                 evolved(i - 1, j, idx_tau);
            e_left += phi(i - 1, nq + 1, j) * e_vol;
            grad_left += dphi(i - 1, nq + 1, j) * e_vol;
          }
          grad_left *= sipg.inv_jacobian(i - 1, nq + 1);

          double e_right = 0.0;
          double grad_right = 0.0;
          for (int j = 0; j < nq; ++j) {
            const double e_vol =
                state(i, j, state_var::rad_energy) / evolved(i, j, idx_tau);
            e_right += phi(i, 0, j) * e_vol;
            grad_right += dphi(i, 0, j) * e_vol;
          }
          grad_right *= sipg.inv_jacobian(i, 0);

          sipg.jump(i) = e_left - e_right;
          sipg.avg(i) = sipg.wk_l(i) * grad_left + sipg.wk_r(i) * grad_right;
        });
  }

  // Numerical flux at every face.
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: residual :: flux_num",
      DevExecSpace(), ib.s, ib.e + 1, KOKKOS_LAMBDA(const int i) {
        const auto face = face_traces(faces, i);
        const bool iterate_frame = i > ib.s && i < ib.e + 1;
        double vstar = interface(i, idx_vstar);
        if (iterate_frame) {
          const double p_l =
              face_pressure(eos, phi, state, eos_lambda, i - 1, nq + 1, nq,
                            pressure_offset(i - 1, 1),
                            lagged_contact.pressure_left(i), false)
                  .pressure;
          const double p_r =
              face_pressure(eos, phi, state, eos_lambda, i, 0, nq,
                            pressure_offset(i, 0),
                            lagged_contact.pressure_right(i), false)
                  .pressure;
          vstar = fluid::contact_velocity(lagged_contact.z_left(i),
                                          lagged_contact.z_right(i),
                                          face.v_left, face.v_right, p_l, p_r);
        }

        const auto flux = numerical_flux_rad_with_boundary(
            i, ib.s, ib.e + 1, rad_bcs, face.left, face.right, vstar);
        faces.flux_num(i, 0) = flux.e;
        faces.flux_num(i, 1) = flux.f;

        // The hybrid operator replaces the energy flux where the face weight
        // is positive. A physical face uses the one-sided flux of its
        // interior trace.
        const double theta = hybrid ? sipg.theta_blend(i) : 0.0;
        if (!(theta > 0.0)) {
          return;
        }
        if (i == ib.s) {
          faces.flux_num(i, 0) = hybrid_boundary_energy_flux(
              face.right, face.v_right, vstar, theta);
        } else if (i == ib.e + 1) {
          faces.flux_num(i, 0) =
              hybrid_boundary_energy_flux(face.left, face.v_left, vstar, theta);
        } else {
          faces.flux_num(i, 0) = hybrid_face_energy_flux(
              face.left, face.right, face.v_left, face.v_right, vstar, theta,
              iterate_frame
                  ? equilibrium_speed_smoothing * lagged_contact.sound_speed(i)
                  : 0.0);
        }
      });

  // Assemble the residual, out = -R = -(M (U - U*) - dt_aii (T + S)).
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: residual :: assemble",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        const int blk = i - ib.s;

        const double limit = limiter.cell_limit(i, state).value;

        // Physical gradient of the volumetric radiation energy at the volume
        // nodes, for the SIPG volume term.
        Kokkos::Array<double, detail::max_nodes> dEdr{};
        if (hybrid) {
          for (int p = 0; p < nq; ++p) {
            double sum = 0.0;
            for (int j = 0; j < nq; ++j) {
              sum += dphi(i, p + 1, j) * state(i, j, state_var::rad_energy) /
                     evolved(i, j, idx_tau);
            }
            dEdr[p] = sipg.inv_jacobian(i, p + 1) * sum;
          }
        }

        for (int q = 0; q < nq; ++q) {
          // Surface contribution.
          double rhs_e = -(faces.flux_num(i + 1, 0) * phi(i, nq + 1, q) *
                               sqrt_gm(i, nq + 1) -
                           faces.flux_num(i, 0) * phi(i, 0, q) * sqrt_gm(i, 0));
          double rhs_f = -(faces.flux_num(i + 1, 1) * phi(i, nq + 1, q) *
                               sqrt_gm(i, nq + 1) -
                           faces.flux_num(i, 1) * phi(i, 0, q) * sqrt_gm(i, 0));

          // Volume contribution. The mesh velocity at a node is the node
          // velocity of the iterate.
          for (int p = 0; p < nq; ++p) {
            const double vstar = state(i, p, state_var::velocity);
            const double rho = 1.0 / evolved(i, p, idx_tau);
            const double e_rad = state(i, p, state_var::rad_energy) * rho;
            const double f_rad = state(i, p, state_var::rad_flux) * rho;
            const double p_rad = closure::pressure(e_rad, f_rad);
            auto [flux_e, flux_f] = flux_rad(e_rad, f_rad, p_rad, vstar);
            // Fade the nonequilibrium content of the energy flux, keeping the
            // equilibrium ALE transport G_eq = (v - w) E + P v intact.
            // Evaluate the blended flux directly to avoid cancellation when
            // theta rounds to one.
            if (hybrid) {
              const double theta_k = sipg.theta_cell(i);
              if (theta_k > 0.0) {
                const double v = state(i, p, state_var::velocity);
                flux_e =
                    equilibrium_flux_rad(e_rad, p_rad, v, vstar) +
                    (1.0 - theta_k) * comoving_flux_f0(e_rad, f_rad, p_rad, v);
              }
            }
            const double w_dphi_sqrtgm =
                weights(p) * dphi(i, p + 1, q) * sqrt_gm(i, p + 1);
            rhs_e += w_dphi_sqrtgm * flux_e;
            rhs_f += w_dphi_sqrtgm * flux_f;
          }

          // Unlike for hydro, the geometric source is included here and not
          // in a separate package.
          if (spherical) {
            const double rho = 1.0 / evolved(i, q, idx_tau);
            const double e_rad = state(i, q, state_var::rad_energy) * rho;
            const double f_rad = state(i, q, state_var::rad_flux) * rho;
            const double geom_source = geometric_weak_eta_derivative(
                phi, dphi, sqrt_gm, weights, i, q, nq);
            rhs_f += c2 * closure::pressure_perp(e_rad, f_rad) * geom_source;
          }

          // SIPG diffusion, -a_h(E, phi_q). Four terms for p > 0. At
          // p = 0 the basis is constant, dphi vanishes identically, and only
          // the penalty survives giving the two-point stencil.
          //
          // Face convention: face f separates cell f-1 (L) and cell f (R),
          // with [[X]] = X^L - X^R. Cell i is the L side of its right face and
          // the R side of its left face, so the consistency and penalty terms
          // (which carry [[phi_q]]) flip sign between the two faces while the
          // symmetry term (which carries [[E]]) does not.
          if (hybrid) {
            rhs_e += sipg::sipg_residual_volume_term(i, q, nq, weights, sqrt_gm,
                                                     sipg.k_node, dphi, dEdr);

            // Right face: cell i is the L side.
            rhs_e += sipg::sipg_residual_face_term<Interface::Right>(
                sipg.avg(i + 1), sipg.jump(i + 1), sipg.wk_l(i + 1),
                sipg.eta(i + 1), phi(i, nq + 1, q), dphi(i, nq + 1, q),
                sipg.inv_jacobian(i, nq + 1), sqrt_gm(i, nq + 1));

            // Left face: cell i is the R side.
            rhs_e += sipg::sipg_residual_face_term<Interface::Left>(
                sipg.avg(i), sipg.jump(i), sipg.wk_r(i), sipg.eta(i),
                phi(i, 0, q), dphi(i, 0, q), sipg.inv_jacobian(i, 0),
                sqrt_gm(i, 0));
          }

          const double tau_q = evolved(i, q, idx_tau);
          const double sigma = frozen.rosseland(i, q + 1) / tau_q;
          const double limiter_opacity =
              flux_limiter::larsen_extinction(sigma, limit).value * tau_q;
          eos::EOSLambda lambda;
          const RadHydroSources src(
              sources.inputs(i, q, state, temperature(i, q), &eos, &opac,
                             lambda.ptr(), limiter_opacity),
              lambda.ptr());
          const int row_er = newton_index(q, newton_var::rad_energy);
          const int row_fr = newton_index(q, newton_var::rad_flux);
          const int row_momentum = newton_index(q, newton_var::momentum);
          const int row_energy = newton_index(q, newton_var::energy);

          // U - U*
          const auto change = [&](const int var) -> double {
            return state(i, q, var) - predictor(i, q, indices[var]);
          };

          const double m = mkk(i, q);
          out(blk, row_er) = -(m * change(state_var::rad_energy) -
                               dt_aii * rhs_e - dt_aii * m * src.s_er);

          // The flux moment always evolves under its own unblended M1
          // equation, with the full central pressure divergence retained. That
          // is what makes stiff relaxation deliver F -> F_drift - D grad E
          out(blk, row_fr) = -(m * change(state_var::rad_flux) -
                               dt_aii * rhs_f - dt_aii * m * src.s_fr);

          // Total-momentum row
          // Because s_fr = -c^2 s_v, the stiff exchange cancels.
          out(blk, row_momentum) =
              -(m * change(state_var::velocity) +
                (m * inv_c2) * change(state_var::rad_flux) -
                (dt_aii * inv_c2) * rhs_f);

          // Total-energy row
          // Because s_er = -s_eg, the stiff exchange cancels.
          out(blk, row_energy) =
              -(m * change(state_var::total_energy) +
                m * change(state_var::rad_energy) - dt_aii * rhs_e);
        }
      });
}

void ImplicitRadiationMomentsPackage::assemble_operator_jacobian(
    const StageData &stage_data, const double dt_aii,
    FrozenRadiationPhysics frozen) {
  using math::utils::sgn;
  using newton_var::rad_energy, newton_var::rad_flux, newton_var::momentum,
      newton_var::energy;

  constexpr double c = constants::c_cgs;
  constexpr double c2 = c * c;
  constexpr double inv_c2 = 1.0 / c2;

  const auto &mesh = stage_data.mesh();
  const auto &basis = stage_data.basis();

  const int nq = mesh.n_nodes();
  const int blocks = mesh.n_elements();
  const IndexRange ib(mesh.domain<Domain::Interior>());

  auto evolved = stage_data.get_field("evolved");
  auto interface = stage_data.get_field<AthelasArray2D<double>>("interface");
  auto pressure_offset =
      stage_data.get_field<AthelasArray2D<double>>("face_pressure_offset");
  const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  const int idx_vstar = stage_data.var_index("interface", "interface_velocity");

  const auto &eos = stage_data.eos();
  const auto &opac = stage_data.opac();

  auto phi = basis.phi();
  auto dphi = basis.dphi();
  auto mkk = basis.mass_matrix();
  auto dr = mesh.widths();
  auto weights = mesh.weights();
  auto dm_deta = mesh.dm_deta();
  auto sqrt_gm = mesh.sqrt_gm();
  auto lagged_contact = lagged_contact_;
  auto eos_lambda = scratch_.eos_lambda;

  const auto sources =
      make_source_data(stage_data, dt_aii, scratch_.eos_lambda, frozen);
  const bool ionization = sources.ionization;

  const auto work = frozen.state;
  const auto temperature = frozen.temperature;

  // With ionization the inner residual includes the Saha response, so the
  // temperature derivative uses the cv of the last Saha solve.
  auto coupled_cv = scratch_.coupled_cv;
  auto coupled_cv_temperature = scratch_.coupled_cv_temperature;

  auto faces = faces_;
  auto sipg = sipg_;
  const bool spherical = spherical_;
  const bool hybrid = hybrid_;
  const auto limiter = make_flux_limiter(stage_data, sipg_.theta_cell,
                                         controls_.flux_limiter && hybrid);

  auto diag = views_.diag;
  auto upper = views_.upper;
  auto lower = views_.lower;

  const auto rad_bcs = bc::radiation_bc_data(bcs_);

  // --- Face Jacobians ---
  // TODO(astrobarker): We may want to support other Riemann solvers..
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "ImplicitMoments :: Newton :: Face Jacobians",
      DevExecSpace(), ib.s, ib.e + 1, KOKKOS_LAMBDA(const int i) {
        const int f = i - ib.s;
        const auto face = face_traces(faces, i);
        const double rho_L = face.rho_left;
        const double rho_R = face.rho_right;
        const bool interior = i > ib.s && i < ib.e + 1;
        double vstar = interface(i, idx_vstar);
        FacePressure gas_l{};
        FacePressure gas_r{};
        if (interior) {
          gas_l = face_pressure(eos, phi, work, eos_lambda, i - 1, nq + 1, nq,
                                pressure_offset(i - 1, 1),
                                lagged_contact.pressure_left(i), true);
          gas_r = face_pressure(eos, phi, work, eos_lambda, i, 0, nq,
                                pressure_offset(i, 0),
                                lagged_contact.pressure_right(i), true);
          vstar = fluid::contact_velocity(
              lagged_contact.z_left(i), lagged_contact.z_right(i), face.v_left,
              face.v_right, gas_l.pressure, gas_r.pressure);
        }

        const auto llf_jacobian =
            numerical_flux_llf_rad_jacobian(face.left, face.right, vstar);
        // d flux / d vstar of the energy and flux rows.
        double d_energy_dw = llf_jacobian.d_vstar[0];
        const double d_flux_dw = llf_jacobian.d_vstar[1];

        for (int v = rad_energy; v <= rad_flux; ++v) {
          for (int w = rad_energy; w <= rad_flux; ++w) {
            faces.A_left(f, v, w) = llf_jacobian.left[v][w] * rho_L;
            faces.A_right(f, v, w) = llf_jacobian.right[v][w] * rho_R;
          }
          faces.A_left(f, v, momentum) = 0.0;
          faces.A_right(f, v, momentum) = 0.0;
          faces.A_left(f, v, energy) = 0.0;
          faces.A_right(f, v, energy) = 0.0;
        }

        if (hybrid && i != ib.s && i != ib.e + 1) {
          const double theta_f = sipg.theta_blend(i);
          if (theta_f > 0.0) {
            // Replace the energy row by the hybrid flux derivative.
            const auto energy = hybrid_face_energy_flux_jacobian(
                face.left, face.right, face.v_left, face.v_right, vstar,
                theta_f,
                interior ? equilibrium_speed_smoothing *
                               lagged_contact.sound_speed(i)
                         : 0.0);
            faces.A_left(f, rad_energy, rad_energy) = energy.left.d_E * rho_L;
            faces.A_left(f, rad_energy, rad_flux) = energy.left.d_F * rho_L;
            faces.A_left(f, rad_energy, momentum) = energy.left.d_v;
            faces.A_right(f, rad_energy, rad_energy) = energy.right.d_E * rho_R;
            faces.A_right(f, rad_energy, rad_flux) = energy.right.d_F * rho_R;
            faces.A_right(f, rad_energy, momentum) = energy.right.d_v;
            d_energy_dw = energy.d_vstar;
          }
        }

        // The frame velocity w of the iterate enters both rows: the
        // central -w {U} and the dissipation speeds. w depends on the
        // velocity traces and, through the gas pressure, on the face internal
        // energy sum_p phi_p (E_p - v_p^2 / 2). The energy column holds
        // d flux / d sie_side (d sie / dE_p = phi_p). The node velocities
        // enter through d sie / dv_p = -phi_p v_p: face_rows adds
        // -A(energy) v_p to the velocity column at each node.
        if (interior) {
          const double inv_z_sum =
              1.0 / (lagged_contact.z_left(i) + lagged_contact.z_right(i));
          const double dw_dv_l = lagged_contact.z_left(i) * inv_z_sum;
          const double dw_dv_r = lagged_contact.z_right(i) * inv_z_sum;
          const double dw_de_l = gas_l.d_pressure_d_sie * inv_z_sum;
          const double dw_de_r = -gas_r.d_pressure_d_sie * inv_z_sum;

          faces.A_left(f, rad_energy, momentum) += d_energy_dw * dw_dv_l;
          faces.A_right(f, rad_energy, momentum) += d_energy_dw * dw_dv_r;
          faces.A_left(f, rad_flux, momentum) += d_flux_dw * dw_dv_l;
          faces.A_right(f, rad_flux, momentum) += d_flux_dw * dw_dv_r;
          faces.A_left(f, rad_energy, energy) += d_energy_dw * dw_de_l;
          faces.A_right(f, rad_energy, energy) += d_energy_dw * dw_de_r;
          faces.A_left(f, rad_flux, energy) += d_flux_dw * dw_de_l;
          faces.A_right(f, rad_flux, energy) += d_flux_dw * dw_de_r;
        }
      });

  // --- Volume, source and face-coupling Jacobian ---
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Newton :: Assemble solver_mat",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        const int blk = i - ib.s;

        const flux_limiter::CellLimit limit = limiter.cell_limit(i, work);

        // Mass matrix and sources.
        for (int q = 0; q < nq; ++q) {
          const double m = mkk(i, q);
          for (int v = 0; v < newton_var::nvars; ++v) {
            const int row = newton_index(q, v);
            diag(blk, row, row) += m;
          }

          // Total-energy and total-momentum rows.
          diag(blk, newton_index(q, energy), newton_index(q, rad_energy)) += m;
          diag(blk, newton_index(q, momentum), newton_index(q, rad_flux)) +=
              m * inv_c2;

          const double tau_q = evolved(i, q, idx_tau);
          const double sigma = frozen.rosseland(i, q + 1) / tau_q;
          const auto larsen =
              flux_limiter::larsen_extinction(sigma, limit.value);
          eos::EOSLambda lambda;
          auto src_in =
              sources.inputs(i, q, work, temperature(i, q), &eos, &opac,
                             lambda.ptr(), larsen.value * tau_q);
          src_in.cv = ionization && coupled_cv_temperature(i, q + 1) > 0.0
                          ? coupled_cv(i, q + 1)
                          : 0.0;
          const RadHydroSourceDerivatives src_d(src_in, lambda.ptr());

          const int row_er = newton_index(q, rad_energy);
          const int row_fr = newton_index(q, rad_flux);
          const int row_v = newton_index(q, momentum);
          const int col_er = newton_index(q, rad_energy);
          const int col_fr = newton_index(q, rad_flux);
          const int col_v = newton_index(q, momentum);
          const int col_eg = newton_index(q, energy);

          // Physical columns (Er, Fr, v, Eg): the velocity column is at
          // fixed specific total fluid energy, as the source derivatives are.
          // The total rows carry no exchange terms.
          diag(blk, row_er, col_er) += dt_aii * m * src_d.dseder;
          diag(blk, row_er, col_fr) += dt_aii * m * src_d.dsedfr;
          diag(blk, row_er, col_v) += dt_aii * m * src_d.dsedv;
          diag(blk, row_er, col_eg) += dt_aii * m * src_d.dsedeg;

          diag(blk, row_fr, col_er) += dt_aii * m * c2 * src_d.dsvder;
          diag(blk, row_fr, col_fr) += dt_aii * m * c2 * src_d.dsvdfr;
          diag(blk, row_fr, col_v) += dt_aii * m * c2 * src_d.dsvdv;
          diag(blk, row_fr, col_eg) += dt_aii * m * c2 * src_d.dsvdeg;

          // The flux limiter: its opacity at node q is a function of the limit
          // of the cell, and the limit depends on the volume-average radiation
          // energy of this cell and of its neighbors.
          if (limiter.enabled) {
            const double dkr_dlimit = larsen.d_sigma_d_limit * tau_q;
            const double e_row = dt_aii * m * src_d.dsedkr * dkr_dlimit;
            const double f_row = dt_aii * m * c2 * src_d.dsvdkr * dkr_dlimit;
            add_limiter_block(diag, blk, q, i, nq, weights, dm_deta, e_row,
                              f_row, limit.d_self);
            if (i > ib.s) {
              add_limiter_block(lower, blk - 1, q, i - 1, nq, weights, dm_deta,
                                e_row, f_row, limit.d_left);
            }
            if (i < ib.e) {
              add_limiter_block(upper, blk, q, i + 1, nq, weights, dm_deta,
                                e_row, f_row, limit.d_right);
            }
          }

          if (spherical) {
            const double rho = 1.0 / evolved(i, q, idx_tau);
            const double e_rad = work(i, q, state_var::rad_energy) * rho;
            const double f_rad = work(i, q, state_var::rad_flux) * rho;
            const auto p_perp =
                closure::pressure_perp_with_derivatives(e_rad, f_rad);
            const double geom_source = geometric_weak_eta_derivative(
                phi, dphi, sqrt_gm, weights, i, q, nq);
            diag(blk, row_fr, col_er) -=
                dt_aii * c2 * geom_source * rho * p_perp.d_pressure_dE;
            diag(blk, row_fr, col_fr) -=
                dt_aii * c2 * geom_source * rho * p_perp.d_pressure_dF;
            diag(blk, row_v, col_er) -=
                dt_aii * geom_source * rho * p_perp.d_pressure_dE;
            diag(blk, row_v, col_fr) -=
                dt_aii * geom_source * rho * p_perp.d_pressure_dF;
          }
        }

        // Volume transport. The mesh velocity at node p is the frozen node
        // velocity, as in the residual.
        const double theta_k = hybrid ? sipg.theta_cell(i) : 0.0;
        for (int q = 0; q < nq; ++q) {
          for (int p = 0; p < nq; ++p) {
            const double vstar = work(i, p, state_var::velocity);
            const double rhop = 1.0 / evolved(i, p, idx_tau);
            const double er = work(i, p, state_var::rad_energy);
            const double fr = work(i, p, state_var::rad_flux);
            const double f = closure::flux_factor(er, fr);
            const double chi = closure::eddington_factor(f);
            const double sp2 = c2 * chi;
            const double chi_prime = closure::eddington_factor_prime(f);
            const double sgn_f = sgn(fr);
            const auto energy_flux = hybrid_energy_flux_jacobian(
                er * rhop, fr * rhop, work(i, p, state_var::velocity), vstar,
                theta_k);

            // d(flux_e, flux_f) / d(E, F) at node p: the blended energy flux
            // and the M1 flux of the flux moment.
            const double jacobian[2][2] = {
                {energy_flux.d_E, energy_flux.d_F},
                {sp2 - c2 * f * chi_prime, c * chi_prime * sgn_f - vstar}};

            for (int v = rad_energy; v <= rad_flux; ++v) {
              for (int w = rad_energy; w <= rad_flux; ++w) {
                const double volume = dt_aii * dphi(i, p + 1, q) * weights(p) *
                                      sqrt_gm(i, p + 1) * jacobian[v][w] * rhop;
                add_transport(diag, blk, q, v, newton_index(p, w), -volume);
              }
            }

            // Velocity column: the equilibrium flux (theta > 0) and the frame
            // velocity w = v of the iterate, d(-w U)/dw = -U.
            double d_energy_dv = theta_k > 0.0 ? energy_flux.d_v : 0.0;
            double d_flux_dv = 0.0;
            d_energy_dv -= er * rhop;
            d_flux_dv -= fr * rhop;
            const double velocity_scale =
                dt_aii * dphi(i, p + 1, q) * weights(p) * sqrt_gm(i, p + 1);
            if (d_energy_dv != 0.0) {
              add_transport(diag, blk, q, rad_energy, newton_index(p, momentum),
                            -velocity_scale * d_energy_dv);
            }
            if (d_flux_dv != 0.0) {
              add_transport(diag, blk, q, rad_flux, newton_index(p, momentum),
                            -velocity_scale * d_flux_dv);
            }
          }
        }

        // Face coupling. The surface term of rhs is
        //   -(F_hat(i + 1) phi_q(right) g_R - F_hat(i) phi_q(left) g_L),
        // and R = M (U - U*) - dt a_ii (rhs + S). Thus the right face enters
        // the Jacobian with +dt a_ii and the left face with -dt a_ii. The face
        // flux depends on the traces of both cells at that face: the trace of
        // this cell goes into diag, and the trace of the neighbor goes into
        // upper (right face) or lower (left face).
        //
        // The terms of interior face `face`. node and nbr_node are the trace
        // nodes (0 or nq + 1) of this cell and of the neighbor nbr at that
        // face. A_self and A_nbr are the flux derivatives for the side of the
        // face that this cell and the neighbor occupy. The neighbor terms go
        // into block nbr_blk of nbr_matrix. sign is +1 for the right face and
        // -1 for the left face.
        const auto face_rows =
            [&](const int face, const int node, const double sign,
                const AthelasArray3D<double> &A_self,
                const AthelasArray3D<double> &A_nbr, const int nbr,
                const int nbr_node, const AthelasArray3D<double> &nbr_matrix,
                const int nbr_blk) -> void {
          const int f = face - ib.s;
          const double g = sqrt_gm(i, node);
          for (int q = 0; q < nq; ++q) {
            const double scale = sign * dt_aii * phi(i, node, q) * g;
            for (int p = 0; p < nq; ++p) {
              const double ell_p = phi(i, node, p);
              const double ell_p_nbr = phi(nbr, nbr_node, p);
              for (int v = rad_energy; v <= rad_flux; ++v) {
                for (int w = rad_energy; w <= energy; ++w) {
                  const int col = newton_index(p, w);
                  double a_self = A_self(f, v, w);
                  double a_nbr = A_nbr(f, v, w);
                  if (w == momentum) {
                    // The node velocity in the face internal energy.
                    a_self -=
                        A_self(f, v, energy) * work(i, p, state_var::velocity);
                    a_nbr -=
                        A_nbr(f, v, energy) * work(nbr, p, state_var::velocity);
                  }
                  add_transport(diag, blk, q, v, col, scale * a_self * ell_p);
                  add_transport(nbr_matrix, nbr_blk, q, v, col,
                                scale * a_nbr * ell_p_nbr);
                }
              }
            }
          }
        };

        // The right face: this cell is its left state.
        if (i < ib.e) {
          face_rows(i + 1, nq + 1, 1.0, faces.A_left, faces.A_right, i + 1, 0,
                    upper, blk);
        }

        // The left face: this cell is its right state.
        if (i > ib.s) {
          face_rows(i, 0, -1.0, faces.A_right, faces.A_left, i - 1, nq + 1,
                    lower, blk - 1);
        }

        // SIPG diffusion of the radiation energy.
        if (hybrid) {
          const double gL = sqrt_gm(i, 0);
          const double gR = sqrt_gm(i, nq + 1);
          // 1 / (dr/deta) of this cell at its faces.
          const double ij_left = sipg.inv_jacobian(i, 0);
          const double ij_right = sipg.inv_jacobian(i, nq + 1);
          for (int q = 0; q < nq; ++q) {
            for (int j = 0; j < nq; ++j) {
              const int col = newton_index(j, rad_energy);
              const double rho_j = 1.0 / evolved(i, j, idx_tau);
              const double volume = sipg::sipg_volume_bilinear_entry(
                  i, q, j, nq, sipg.inv_jacobian, weights, sqrt_gm, sipg.k_node,
                  dphi);
              add_transport(diag, blk, q, rad_energy, col,
                            dt_aii * rho_j * volume);
              if (i < ib.e) {
                const int f = i + 1;
                const double wkl = sipg.wk_l(f);
                const double wkr = sipg.wk_r(f);
                const double eta = sipg.eta(f);
                const double ij_nbr = sipg.inv_jacobian(i + 1, 0);
                const double rho_j_nbr = 1.0 / evolved(i + 1, j, idx_tau);
                const double right_self =
                    sipg::sipg_face_bilinear_entry<Interface::Right,
                                                   Interface::Right>(
                        phi(i, nq + 1, q), dphi(i, nq + 1, q), ij_right, wkl,
                        phi(i, nq + 1, j), dphi(i, nq + 1, j), ij_right, wkl,
                        eta, gR);
                add_transport(diag, blk, q, rad_energy, col,
                              dt_aii * rho_j * right_self);
                const double right_neighbor =
                    sipg::sipg_face_bilinear_entry<Interface::Right,
                                                   Interface::Left>(
                        phi(i, nq + 1, q), dphi(i, nq + 1, q), ij_right, wkl,
                        phi(i + 1, 0, j), dphi(i + 1, 0, j), ij_nbr, wkr, eta,
                        gR);
                add_transport(upper, blk, q, rad_energy, col,
                              dt_aii * rho_j_nbr * right_neighbor);
              }
              if (i > ib.s) {
                const int f = i;
                const double wkl = sipg.wk_l(f);
                const double wkr = sipg.wk_r(f);
                const double eta = sipg.eta(f);
                const double ij_nbr = sipg.inv_jacobian(i - 1, nq + 1);
                const double rho_j_nbr = 1.0 / evolved(i - 1, j, idx_tau);
                const double left_self =
                    sipg::sipg_face_bilinear_entry<Interface::Left,
                                                   Interface::Left>(
                        phi(i, 0, q), dphi(i, 0, q), ij_left, wkr, phi(i, 0, j),
                        dphi(i, 0, j), ij_left, wkr, eta, gL);
                add_transport(diag, blk, q, rad_energy, col,
                              dt_aii * rho_j * left_self);
                const double left_neighbor =
                    sipg::sipg_face_bilinear_entry<Interface::Left,
                                                   Interface::Right>(
                        phi(i, 0, q), dphi(i, 0, q), ij_left, wkr,
                        phi(i - 1, nq + 1, j), dphi(i - 1, nq + 1, j), ij_nbr,
                        wkl, eta, gL);
                add_transport(lower, blk - 1, q, rad_energy, col,
                              dt_aii * rho_j_nbr * left_neighbor);
              }
            }
          }
        }
      });

  // --- Physical boundary rows ---
  // One thread: the two boundary cells add their one-sided face terms.
  athelas::par_for(
      DEFAULT_LOOP_PATTERN,
      "ImplicitMoments :: Newton :: Assemble solver_mat :: boundaries",
      DevExecSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
        // Energy-row derivative of the faded one-sided boundary flux,
        // G_eq + (1 - theta) F_0, in the specific variables.
        const auto blended_energy_row =
            [](const RadState &s, const double vel, const double v_mesh,
               const double rho, const double theta, const int w) -> double {
          const auto d =
              hybrid_energy_flux_jacobian(s.E, s.F, vel, v_mesh, theta);
          if (w == rad_energy) {
            return rho * d.d_E;
          }
          if (w == rad_flux) {
            return rho * d.d_F;
          }
          return d.d_v;
        };

        // The rows of block blk from the physical face `face` of cell `cell`.
        // node is the face trace of the cell at that face (0 or nq + 1), and
        // sign is the outward orientation of the face (-1 inner, +1 outer).
        const auto boundary_rows = [&](const int blk, const int cell,
                                       const int face, const int node,
                                       const double sign, const Boundary side,
                                       const auto &bc) -> void {
          const auto &trace =
              side == Boundary::Interior ? faces.u_f_r : faces.u_f_l;
          const double vstar = interface(face, idx_vstar);
          const double rho = 1.0 / trace(face, face_var::specific_volume);
          const double g = sqrt_gm(cell, node);
          const double theta = hybrid ? sipg.theta_blend(face) : 0.0;
          const double vel = trace(face, face_var::velocity);
          const RadState state{.E = trace(face, face_var::rad_energy) * rho,
                               .F = trace(face, face_var::rad_flux) * rho};
          for (int q = 0; q < nq; ++q) {
            const double ell_q = phi(cell, node, q);
            for (int p = 0; p < nq; ++p) {
              const double ell_p = phi(cell, node, p);
              for (int v = rad_energy; v <= rad_flux; ++v) {
                for (int w = rad_energy; w <= momentum; ++w) {
                  double A_vw = 0.0;
                  if (v == rad_energy && theta > 0.0) {
                    A_vw = blended_energy_row(state, vel, vstar, rho, theta, w);
                  } else if (w < momentum) {
                    A_vw = boundary_flux_jacobian(side, bc.type, state, vstar,
                                                  rho, v, w,
                                                  bc.marshak_incoming_energy);
                  }
                  const double bnd = dt_aii * ell_q * g * A_vw * ell_p;
                  add_transport(diag, blk, q, v, newton_index(p, w),
                                sign * bnd);
                }
              }
            }
          }
        };

        boundary_rows(0, ib.s, ib.s, 0, -1.0, Boundary::Interior, rad_bcs[0]);
        boundary_rows(blocks - 1, ib.e, ib.e + 1, nq + 1, 1.0,
                      Boundary::Exterior, rad_bcs[1]);
      });
}
} // namespace athelas::radiation
