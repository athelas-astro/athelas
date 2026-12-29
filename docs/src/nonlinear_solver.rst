Nonlinear Solver
================

``Athelas`` solves the implicit radiation system with a Newton-Raphson method in
conserved variables nested inside an outer constitutive Picard iteration.

Implicit system
---------------

For a known stage predictor :math:`\widetilde{\mathbf{U}}`, the solver finds a
root of

.. math::

   R(\mathbf{U}) = M(\mathbf{U}-\widetilde{\mathbf{U}})
   - a_{ii}\Delta t\,[T(\mathbf{U})+S(\mathbf{U})] = 0.

Here, :math:`M` is the DG mass matrix, :math:`T` is the transport operator,
and :math:`S` is the local material-radiation source. The implicit variables
are the specific radiation moments :math:`\tau E_r` and :math:`\tau F_r`
(:doc:`radiation`), the velocity :math:`u`, and the specific total fluid
energy :math:`E`.

Equation rows
-------------

The solver uses conserved rows at each node:

#. The radiation energy equation.
#. The radiation flux equation.
#. The total momentum equation, :math:`u + \tau F_r/c^2`.
#. The total energy equation, :math:`E + \tau E_r`.

The stiff exchange terms cancel analytically in the total rows. The solver
never forms these terms in the total rows, so no digits are lost to
cancellation.

Newton coordinates
------------------

The Newton unknowns at each node or control point are

.. math::

   q_j,\qquad h_j,\qquad \Pi = u + \tau F_r/c^2,\qquad H = E + \tau E_r.

The radiation pair is carried at the cell's **Bernstein control points**. The
radiation control coefficients are

.. math::

   b_j = S_i\left(\exp(q_j)-1\right),\qquad
   g_j = c\,(S_i+b_j)h_j,

and the nodal state follows from the linear map
:math:`(\tau E_r,\tau F_r)(\eta_p)=\sum_j B^k_j(s_p)(b_j,g_j)`. The scale :math:`S_i` is
fixed for one implicit solve. :math:`q_j=\log(1+b_j/S_i)` is a shifted log energy, and
:math:`h_j=g_j/(c(S_i+b_j))` is a shifted reduced flux: inside the flux cone,
:math:`|h_j|<b_j/(S_i+b_j)<1`. The map is logarithmic when :math:`b_j\gg S_i`
and linear when :math:`b_j\ll S_i`. Thus, the energy column does not vanish at
a sharp radiation front. Because :math:`\partial g_j/\partial h_j=c(S_i+b_j)`,
the flux column also does not vanish when :math:`b_j` is small.

The total momentum :math:`\Pi` and total energy :math:`H` are nodal. They are
linear in the conserved state.

Because the Bernstein basis is non-negative and sums to one, the energy floor
on the control coefficients holds over the whole cell, including the face
traces.

The coordinates change the linear system, not the Newton direction. The
solver solves :math:`J_z\,\delta z=-R` with
:math:`J_z=J_{\mathbf{U}}\,\partial \mathbf{U}/\partial z`. Mapped back to the
physical variables,

.. math::

   \delta \mathbf{U} = \frac{\partial \mathbf{U}}{\partial z}\,\delta z
   = -J_{\mathbf{U}}^{-1}R,

which is the Newton direction in :math:`\mathbf{U}`. The map scales each radiation
column by :math:`S_i+b_j`, so it acts as a right preconditioner. The line
search then moves along the physical direction,
:math:`b_j(\alpha)=b_j+\alpha\,\delta b_j` and
:math:`g_j(\alpha)=g_j+\alpha\,\delta g_j`, and not along the curved line
:math:`q_j+\alpha\,\delta q_j`. The curvature of the map does not enter the
trial states, and the energy floor gives the largest step in closed form. The
method is thus a column-scaled Newton method on the physical coefficients,
with a fraction-to-boundary step.

Inner Newton iteration
----------------------

The inner iteration holds the Planck and Rosseland opacity means fixed. The
flux limiter is a function of the iterate, and the residual and the Jacobian
include it. When ionization is enabled, the ionization
is part of the inner iteration: each decoded state gets a coupled
temperature and Saha solve. At each Newton iterate, the solver does these
operations:

#. Decode the physical state from the coordinates.
#. When ionization is enabled, solve the coupled temperature and Saha state.
   Reject a trial state with a node below the minimum specific internal
   energy of its Saha state.
#. Without ionization, invert the EOS for the temperature. With ionization,
   the coupled solve of the previous step gives it.
#. Evaluate the residual.
#. Assemble the Jacobian in physical columns. Transform the columns to the
   Newton coordinates. With ionization, the temperature derivative uses the
   heat capacity of the coupled map, :math:`de_{\mathrm{int}}/dT` along the Saha
   equilibrium. A one-sided difference of the coupled map gives it. A point
   keeps its value while its temperature changes by less than
   :math:`10^{-4}` relative.
#. Solve the block-tridiagonal system.
#. Compute the largest step that keeps every radiation control coefficient
   above the energy floor. The step keeps the fraction
   ``inner.fraction_to_boundary`` of the distance to the floor.
#. Do a backtracking Armijo line search from that step, with at most
   ``inner.max_line_search`` halvings.

The Jacobian includes the mesh velocity of the iterate
(:doc:`radiation_numerics`). At a face it depends on the velocity traces and,
through the gas pressure, on the specific internal energy of the traces.

The flux cone is not imposed in the solve. The bound-enforcing limiter
restores it after the implicit solve. Line-search trial states move linearly in the
physical radiation coefficients (see `Newton coordinates`_), so the energy
floor bounds the step exactly.

The solver always takes at least one Newton step. The inner iteration
converges when the scaled residual is within tolerance. The line search has
already evaluated that residual, so the solver tests it before it computes the
next Newton direction, and also after the last allowed iteration. A converged
iterate then costs no Jacobian assembly and no linear solve, and it is never
counted as a jam. The iteration also stops when the scaled predicted physical
correction is below ``inner.step_tol``. That limit is near rounding level: it
stops a solve whose residual cannot decrease more.

Outer constitutive iteration
----------------------------

After the inner solve converges, the solver evaluates the raw constitutive
data at the candidate state. The outer iteration converges the opacities.
The solver accepts the candidate when the largest scaled full residual with
the raw data is within the outer tolerance. The max norm is used, so one
point that is not converged keeps the candidate from acceptance. The solver
does not test the constitutive data directly. The accepted candidate keeps
the raw data, and the residual test measures the effect of the data on the
solution.

If the candidate is not accepted, the solver does a Picard update and a new
inner solve.

The radiation fluxes are written relative to the moving mesh, so the
implicit stage needs the mesh velocity of its own solution. The residual
takes the mesh velocity from the iterate, with lagged Lagrangian
impedances at the faces (:doc:`radiation_numerics`). The solve starts with
the impedances at the initial guess, and the outer check refreshes them at
the candidate.

Scaling and convergence
-----------------------

The solver builds a variable scale :math:`s_j` for each unknown. For the
radiation and the velocity it is the larger of the initial guess and the
predictor, with a floor: :math:`c` times the energy scale for the flux, and
the sound speed for the velocity. For the gas energy it is the specific
internal energy of the initial guess (see below). It builds the residual scale from the absolute
Jacobian row action at the first Newton iterate:

.. math::

   d_i = \sum_j |J_{ij}|s_j.

The scaled residual :math:`R_i/d_i` is then a weighted relative state error.
This is true only if each :math:`s_j` is the size of the quantity that the
physics depends on. The gas energy is therefore scaled by the specific
internal energy. The gas columns are measured in
:math:`(u, e_{\mathrm{int}})`: the velocity column is
:math:`\partial R/\partial u + u\,\partial R/\partial E`.
The Newton correction is measured in the same variables, with
:math:`\delta e_{\mathrm{int}} = \delta E - u\,\delta u`.

The inner convergence metric is the root-mean-square of :math:`R_i/d_i`. The
outer tests use the maximum of :math:`|R_i/d_i|`. The inner solve uses
``inner.rtol`` and ``inner.atol``. The inner tolerance starts at
``inner.rtol_max``. After each outer sweep, the solver sets the inner
tolerance to ``forcing_factor`` times the RMS full residual of the outer check,
limited to the interval from ``inner.rtol`` to ``inner.rtol_max``. The
tolerance does not increase.

Order reduction
---------------

At an unresolved front, the P1 implicit system can have no admissible root. A
typical case is the first cell ahead of a steep radiation front. Its linear
profile must undershoot to fill the cell, so the Newton correction drives one
control coefficient below zero. The Newton line then jams in one cell. The
solver selects that cell in one of three ways:

#. **Energy floor.** On two consecutive Newton iterations, the feasible or
   accepted step is less than :math:`10^{-3}`, and the same cell clips it.
   The solver stops the inner solve at once with the reason ``jammed``.
#. **Flux cone.** The closure clamps :math:`|F_r|/(cE_r)` at one, so the
   residual has a kink on the cone. A Newton line that crosses the kink is not
   a descent direction, and the line search fails. When an inner solve fails
   without a floor jam, the solver selects the cell with a node or control
   point within :math:`10^{-3}` of the cone.
#. **Residual.** The energy floor can also stop Newton before the feasible
   step collapses, for example at a breakout front. When the line search
   fails, the inner iteration limit is reached, or the outer iteration limit
   is reached, and no cell is selected above, the solver selects the cell
   with the largest scaled residual.

The solver then solves the implicit system again with the jammed cell
reduced to a
finite-volume (P0) cell, as a safety fallback. In a P0 cell:

* The radiation energy, the radiation flux, the velocity and the total
  energy are constant across the cell. Row 0 of each equation carries the
  cell sum, so the cell conserves momentum and energy.
* During the solve, the specific volume in the evolved field is the cell mean
  at every node. The density, the ionization data, the temperature, the
  opacities and the minimum internal energy are then constant across the
  cell, and the internal energy can reach equilibrium with the radiation
  energy.
* The cell mean keeps the cell volume. The solve commits only the implicit
  variables, and the solver restores the specific volume after the solve.
  The hydro keeps its own specific volume.

A reduced cell stays P0 for ``radiation.newton.p0_lifetime`` implicit
stages (default 32). One stage does at most
``radiation.newton.p0_max_resolves`` such re-solves (default 4; 0 disables
order reduction). If a failed solve names a cell that is already P0, from
this stage or an earlier one, the implicit solve fails and the timestepper
retries the step.

The remaining P0 stages of each cell are in the field ``radiation_p0``. A
checkpoint keeps them, so a restart continues the same P0 cells. A rejected
step restores them, so the retry starts from the P0 cells at step entry.

Code structure
--------------

Two parts make the solve:

* The **stage solver** (``implicit::ImplicitStageSolver``,
  ``src/solvers/implicit_stage_solver.cpp``). The timestepper owns it. It
  runs the order-reduction re-solves, the outer iteration, the inner Newton
  iteration, the line search, and the block-tridiagonal linear solve. It also
  classifies failures, restores the shared arrays after a failed solve, and
  prints the diagnostics.
* An **implicit system** (``implicit::ImplicitSystem``,
  ``src/solvers/implicit_system.hpp``). A package implements this interface.
  The system supplies the physics: the unknowns and their Newton coordinates,
  the residual and the Jacobian, the feasible step of its admissible set, its
  lagged constitutive data, and its order reduction.


The implicit radiation moments package is the only implicit system. The
stage solver supports one system. A package that solves a local implicit
problem by itself, for example the explicit-transport radiation-hydrodynamics
package, keeps its own ``update_implicit`` method. The timestepper calls those
methods first, and then the stage solver.

Configuration
-------------

All controls are in ``radiation.newton``:

.. code-block:: lua

   radiation = {
     newton = {
       report_statistics = false,
       check_jacobian = false,
       outer = {
         max_iter = 16,
         rtol = 5.0e-3,
         atol = 0.0,
       },
       inner = {
         max_iter = 16,
         rtol = 1.0e-6,
         -- rtol_max = 1.0e-3, -- optional; defaults to rtol (no forcing)
         forcing_factor = 0.5,
         atol = 0.0,
         step_tol = 1.0e-12,
         max_line_search = 18,
         armijo = 1.0e-4,
         fraction_to_boundary = 0.99,
       },
     },
   }

The values shown are the defaults. ``report_statistics`` prints the solver
diagnostics to stderr. It does not change the converged solution, but it adds
host copies and is slow. Set ``check_jacobian = true`` to run the
finite-difference Jacobian diagnostic. That diagnostic adds residual
evaluations and is not suitable for production runs.

See :doc:`schema_reference` for the generated input reference.
