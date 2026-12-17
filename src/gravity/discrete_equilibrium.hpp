/**
 * @file discrete_equilibrium.hpp
 * --------------
 *
 * @brief Replace the initial thermodynamic state with the discrete hydrostatic
 *        equilibrium of coupled gravity.
 *
 * @details The coupled gravity scheme holds a state still to roundoff when
 *          the nodal gas pressure satisfies P_q = Pi_q + c, with Pi the
 *          gravity pressure (gravity_pressure.hpp) on the mesh that the first
 *          stage reconstructs from tau, and c one constant. A problem
 *          generator that sets a continuum hydrostatic profile satisfies this
 *          only to truncation order. This step corrects the state:
 *
 *          tau and the velocity do not change. The gas pressure is set at
 *          every node, then e from it (with ionization: the coupled Saha
 *          pressure inversion, then e from T). Pi does not depend on e, so one
 *          pass is exact. The EOS pressure must depend on e, so the barotropic
 *          polytropic EOS is not supported.
 *
 *          With radiation the gas pressure is P = Pi + c - P_rr - Psi: P_rr
 *          is the M1 closure pressure chi(f) E and dPsi/dr = (3 P_rr - E) / r
 *          is the anisotropic part of the radiation stress divergence. The
 *          radiation stays in LTE with the gas, E = a T^4, with the flux
 *          unchanged, so each node solves for T. The radiation force acts
 *          through the radiation operator, so the balance is not exact to
 *          roundoff. A node whose equilibrium pressure is not positive keeps
 *          its total pressure. Radiation requires ionization.
 *
 *          c keeps the total pressure of the outermost node with radiation,
 *          else it is the surface pressure for a surface outer boundary, else
 *          the value that keeps the outermost node's pressure.
 **/

#pragma once

#include "bc/boundary_conditions_base.hpp"
#include "interface/state.hpp"
#include "pgen/problem_in.hpp"

namespace athelas::gravity {

/**
 * @brief Impose the discrete hydrostatic equilibrium on the initial state.
 *
 * Call after the enclosed mass is final (mass cut included) and before the
 * first fill_derived.
 */
void impose_discrete_equilibrium(MeshState &mesh_state, const ProblemIn *pin,
                                 bc::BoundaryConditions *bcs);

} // namespace athelas::gravity
