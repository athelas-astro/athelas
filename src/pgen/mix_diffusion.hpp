#pragma once

#include <array>
#include <string_view>

#include "pgen/tracers.hpp"
/**
 * @file mix_diffusion.hpp
 * --------------
 * @brief Verification problems for the mixing operator (mixing/mix_package).
 *
 * A uniform gas at rest (rho0, p0) with A = B = D = 0 stays at rest: the
 * mixing of tau, v and e has nothing to act on, and kappa has no source. Two
 * profiles have exact solutions:
 *
 *   - "gaussian": uniform kappa0 and a tracer "gaussian". With
 *     mix.length_scale = l, eta = C kappa0 c_s l is constant and the tracer
 *     obeys dX/dt = eta Laplacian(X):
 *       planar:    X = (s0 / s) exp(-(x - x0)^2 / (2 s^2)),
 *       spherical: X = (s0 / s)^3 exp(-r^2 / (2 s^2))      (x0 = 0),
 *     with s^2 = s0^2 + 2 eta t.
 *
 *   - "barenblatt" (planar): kappa diffuses itself with eta = D0 kappa,
 *     D0 = C c_s l, so dkappa/dt = (D0 / 2) d^2(kappa^2)/dx^2. With
 *     T = tau0 + D0 t / 2 the solution is the Barenblatt profile of the
 *     porous-medium equation dk/dT = d^2(k^2)/dx^2:
 *       kappa = T^(-1/3) max(0, c0 - (x - x0)^2 / (12 T^(2/3))).
 *     With radiation the radiation starts in LTE with the gas (E = a T^4,
 *     T from the ideal gas energy) with zero comoving flux, or with F = 0
 *     (problem.params.comoving_flux = false).
 *     problem.params.velocity_amplitude a (planar, any profile) sets
 *     v = a sin(2 pi (x - xl) / (xr - xl)): a smooth compression, so the
 *     mixing coefficients change in time.
 *   cosine (planar): kappa = kappa_background + kappa0 (1 + cos(2 pi (x -
 *     x0) / L)) / 2, smooth with zero slope at the walls.
 *     problem.params.kappa_background > 0 adds a uniform background: the
 *     diffusion stays nonlinear but has no front (and no exact solution), a
 *     smooth test of the time order.
 *
 *   - "homologous" (spherical): uniform kappa0 and v = v0 r / r_max, a free
 *     expansion. Its deviatoric strain D = r d(v/r)/dr is zero, so the
 *     momentum and energy mixing (the deviatoric stress) add no force and
 *     no heat: the run equals the run without mixing to roundoff.
 */

namespace athelas {
class MeshState;
class Mesh;
class ProblemIn;
} // namespace athelas

namespace athelas::pgen::mix_diffusion {

/// The tracers that init sets (problem.params.tracers).
inline constexpr std::string_view gaussian_tracer = "gaussian";
inline constexpr std::array tracers{
    TracerInfo{.name = gaussian_tracer,
               .description = "the Gaussian profile of the gaussian test"},
};

void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin);

} // namespace athelas::pgen::mix_diffusion
