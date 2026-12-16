#pragma once
/**
 * @file mix_model.hpp
 * --------------
 * @brief Duffell (2016) turbulent mixing model for Rayleigh-Taylor
 *        instability: the model equations and their pointwise terms.
 *
 * Duffell, P. C. 2016, ApJ 821, 76 (arXiv:1504.02200), Eqs. 31-39. The model
 * evolves kappa = <du^2> / c_s^2, a specific scalar (the package scalar
 * "mix.kappa"), and mixes every conserved quantity with the diffusivity
 *
 *   eta = C kappa c_s l,
 *
 * with l the radius r in spherical geometry and the fixed mix.length_scale in
 * planar geometry or when it is set (mix_length).
 *
 * In the Lagrangian frame each cell keeps its mass. Every specific scalar f
 * then gets the same diffusive source,
 *
 *   S_f = (1 / rho) A^-1 d/dr ( A rho eta df/dr ),
 *
 * with A = sqrt(g) the area factor (r^2 spherical, 1 planar),
 * for f in {tau (mass mixing), X_e, tracers, kappa}, and, with radiation, the
 * specific radiation energy with the coefficient w rho eta.
 *
 * There is one major deviation from the model presented by Duffell:
 * The momentum and the energy use the turbulent viscous stress of the
 * deviatoric strain rate D = dv/dr - v/r = r d(v/r)/dr (planar: dv/dx):
 *
 *   sigma = (4/3) rho nu D,  nu = (3/4) eta,
 *   S_v = (1 / rho r^3) d/dr (r^3 sigma),
 *   S_E = (1 / rho r^2) d/dr (r^2 [rho eta de/dr + v sigma]),
 *
 * with e the specific internal energy. The internal energy gets eta D^2 >= 0.
 * A homologous flow (v ~ r) has D = 0, so no force and no heat. In planar
 * geometry the typical form is recovered, so the calibration applies.
 * nu = (3/4) eta is a fixed part of the model.
 * kappa also has the growth and decay sources (per unit mass)
 *
 *   (A + B kappa) sqrt(max(0, -P' rho')) / rho  -  D kappa c_s / l.
 *
 * With radiation, the pressure in the instability is P_gas + w P_rad and the
 * sound speed in eta and in the decay is radiation::effective_sound_speed:
 * trapped radiation is part of the fluid.
 */

#include <string_view>

#include "Kokkos_Core.hpp"
#include "interface/evolved_layout.hpp"

namespace athelas::mixing {

/// The package scalar kappa (interface/evolved_layout.hpp).
inline constexpr std::string_view KAPPA = package_scalar::mix_kappa;

/**
 * @struct MixConstants
 * @brief The dimensionless constants of the Duffell model.
 */
struct MixConstants {
  double A;
  double B;
  double C;
  double D;
};

/**
 * @brief The length scale l in eta = C kappa c_s l and in the
 *        decay D kappa c_s / l.
 *
 * By default spherical geometry uses the radius r (Duffell 2016, Eq. 22: the
 * largest coherent scale is sqrt(kappa) r). Planar geometry has no radius, so
 * it needs the fixed scale mix.length_scale. A length_scale > 0 replaces the
 * radius in any geometry. length_scale = 0 selects the radius.
 */
KOKKOS_INLINE_FUNCTION
auto mix_length(const double length_scale, const double r) -> double {
  return length_scale > 0.0 ? length_scale : r;
}

/**
 * @brief The kappa source per unit mass (Duffell 2016, Eqs. 35-36):
 *        (A + B kappa) Gamma - D kappa c_s / l,
 *        with Gamma = sqrt(max(0, -P' rho')) / rho the instability growth rate
 *        and l the length of mix_length. A negative kappa counts as zero.
 */
KOKKOS_INLINE_FUNCTION
auto kappa_source(const MixConstants &constants, const double kappa,
                  const double growth_rate, const double cs,
                  const double length) -> double {
  const double k = kappa > 0.0 ? kappa : 0.0;
  return (constants.A + constants.B * k) * growth_rate -
         constants.D * k * cs / length;
}

/**
 * @brief Rate bound of the kappa source: B Gamma + D c_s / l.
 *
 * Linear in kappa, the source is dkappa/dt = A Gamma + (B Gamma - D c_s / l)
 * kappa. B Gamma is the e-folding rate of kappa under the instability, and
 * D c_s / l the decay rate (dissipation on the sound-crossing time of l). An
 * explicit update of the source needs dt |B Gamma - D c_s / l| of order 1 or
 * less; the sum bounds that rate.
 */
KOKKOS_INLINE_FUNCTION
auto kappa_source_rate(const MixConstants &constants, const double growth_rate,
                       const double cs, const double length) -> double {
  return (constants.B * growth_rate) + (constants.D * cs / length);
}

/**
 * @brief Realizability factor f in [0, 1] of the turbulent stress
 *        sigma = K D: the stress is f K D.
 *
 * With the Reynolds stress R = (2/3) k I - tau / rho and k = kappa c_s^2 / 2,
 * the normal components must be >= 0: <u_r^2> = (2/3) k - sigma / rho and
 * <u_theta^2> = (2/3) k + sigma / (2 rho). So
 *
 *   -(2/3) rho kappa c_s^2 <= sigma <= (1/3) rho kappa c_s^2.
 *
 * f limits |K D| to the bound on its side; f = 1 inside the bounds. The bound
 * acts where the strain rate exceeds the rate of the turbulence
 * (C l |D| > c_s / 3 or 2 c_s / 3), where an eddy viscosity does not hold,
 * for example across a shock.
 *
 * @param k K = rho eta
 * @param strain D
 * @param turbulent rho kappa c_s^2
 */
KOKKOS_INLINE_FUNCTION
auto realizable_stress_factor(const double k, const double strain,
                              const double turbulent) -> double {
  const double stress = k * (strain < 0.0 ? -strain : strain);
  const double bound = (strain > 0.0 ? 1.0 / 3.0 : 2.0 / 3.0) * turbulent;
  return stress > bound ? bound / stress : 1.0;
}

/**
 * @brief The face-jump part of the lifted gradient of u in cell i:
 *        (Delta_L + Delta_R) / span, with Delta the trace of the neighbor
 *        minus the trace of cell i at that face (the jump in the +r
 *        direction). Cell i must have two neighbors.
 *
 * The full DG gradient of a discontinuous u is the broken gradient inside
 * the cell plus a lifting of the face jumps. This term is the cell average
 * of a BR1-type lifting: each face jump enters the cell as a constant, the
 * same at every node. It divides by the span between the centers of the two
 * neighbors, not by the cell width, so with nq = 1 the lifted gradient is
 * the central (secant) difference (u_{i+1} - u_{i-1}) / span, also on a
 * nonuniform mesh. A full lifting would put more of each jump at the nodes
 * near its face; the cell average is sufficient for a source term.
 */
template <typename UView, typename PhiView>
KOKKOS_INLINE_FUNCTION auto secant_face_term(const int i, const int nq,
                                             const UView &u, const PhiView &phi,
                                             const double span) -> double {
  double own_left = 0.0;
  double own_right = 0.0;
  double left = 0.0;
  double right = 0.0;
  for (int j = 0; j < nq; ++j) {
    own_left += phi(i, 0, j) * u(i, j);
    own_right += phi(i, nq + 1, j) * u(i, j);
    left += phi(i - 1, nq + 1, j) * u(i - 1, j);
    right += phi(i + 1, 0, j) * u(i + 1, j);
  }
  return ((own_left - left) + (right - own_right)) / span;
}

/**
 * @brief Instability growth rate Gamma at node q of cell i:
 *        Gamma^2 = max(0, g d(ln rho)/dr), g = -(1 / rho) dP/dr = -A dP/dm.
 *
 * This is sqrt(max(0, -P' rho')) / rho written as the effective gravity g
 * times the logarithmic density gradient. Each factor is a lifted gradient:
 * the gradient inside the element plus the lifting of the face jumps
 * (secant_face_term). A Lagrangian contact sits at a face, where the density
 * jumps and the gradient inside each cell is small; the lifting makes the
 * contact drive the growth. The spans are:
 *   - d(ln rho)/dr: span h_{i-1}/2 + h_i + h_{i+1}/2 in radius.
 *   - dP/dm: span m_{i-1}/2 + m_i + m_{i+1}/2 in mass. At a contact P is
 *     continuous and dP/dm = -a / A is continuous (a the acceleration of the
 *     interface), so g has no kink there.
 *
 * In smooth flow the face jumps are O(h^(p+1)), so both factors keep the
 * O(h^p) accuracy of the DG gradient. With nq = 1 they are central
 * differences of the cell values. Cell i must have two neighbors.
 *
 * ln_rho(cell, node) and pressure(cell, node) hold the nodal values;
 * inv_jacobian(cell, point) is 1 / (dr/deta) with nodes at points 1..nq;
 * dm_deta(cell, node), sqrt_gm(cell, point), dr(cell) and mass(cell) are the
 * mesh measures.
 */
template <typename UView, typename PhiView, typename DPhiView,
          typename InvJacobianView, typename DmDetaView, typename MetricView,
          typename WidthView, typename MassView>
KOKKOS_INLINE_FUNCTION auto
growth_rate(const int i, const int q, const int nq, const UView &ln_rho,
            const UView &pressure, const PhiView &phi, const DPhiView &dphi,
            const InvJacobianView &inv_jacobian, const DmDetaView &dm_deta,
            const MetricView &sqrt_gm, const WidthView &dr,
            const MassView &mass) -> double {
  double dln_rho = 0.0;
  double dp_deta = 0.0;
  for (int j = 0; j < nq; ++j) {
    dln_rho += dphi(i, q + 1, j) * ln_rho(i, j);
    dp_deta += dphi(i, q + 1, j) * pressure(i, j);
  }

  const double span_r = 0.5 * dr(i - 1) + dr(i) + 0.5 * dr(i + 1);
  const double span_m = 0.5 * mass(i - 1) + mass(i) + 0.5 * mass(i + 1);
  dln_rho = inv_jacobian(i, q + 1) * dln_rho +
            secant_face_term(i, nq, ln_rho, phi, span_r);

  const double dp_dm =
      dp_deta / dm_deta(i, q) + secant_face_term(i, nq, pressure, phi, span_m);
  const double g = -sqrt_gm(i, q + 1) * dp_dm;
  const double product = g * dln_rho;
  return product > 0.0 ? Kokkos::sqrt(product) : 0.0;
}

} // namespace athelas::mixing
