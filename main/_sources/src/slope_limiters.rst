Slope Limiters
==============

Slope limiters are a critical component of a discontinuous Galerkin method.
High order numerical methods applied to non-smooth problems (e.g., effectively
all interesting hydrodynamic phenomena) are prone to Gibbs phenomena -- 
artificial oscillations in the solution. It is the responsibility of a scheme 
to prevent spurious oscillations while not limiting smooth, physical extrema.

Athelas damps spurious oscillations in the discontinuous Galerkin solution with
*slope limiters*. A slope limiter modifies the modal (Legendre) coefficients
of the solution.

.. todo::
   Discuss the nodal to modal mapping.

Athelas has two independent slope limiters:

* The fluid limiter acts on :math:`(\tau,v,e)`. ``fluid.enabled`` turns it
  on. See `Fluid limiter variables`_.
* The radiation limiter acts on the volumetric radiation energy and flux
  :math:`(E_{\rm rad},F_{\rm rad})`. ``radiation.enabled`` turns it on. This
  flag has no effect when radiation physics is disabled. See
  `Radiation limiter variables`_.

When both flags are false, slope limiting is disabled. Both limiters use the
same method, the same ``characteristic`` setting, and the same troubled-cell
mask. Limiting is not applied to a first-order (``basis.nnodes = 1``) run.

Limiter order
-------------

Each limiter conserves the cell-integrated fluid energy, radiation energy,
and their sum. It can change their nodal sum because limiting modifies the
nonconstant polynomial modes.

Athelas limits each explicit stage and the final update. When both limiters
are enabled, the fluid limiter runs first. For an IMEX stage with an implicit
solve, Athelas applies no slope limiter before the solve, and all enabled
limiters after it. A limiter before the solve would change the gas internal
energy immediately before the stiff material-source solve.

Boundary elements
-----------------

A limiter compares an element with its neighbor elements. An element at a
boundary has a neighbor element on one side only.
Each limiter forms the slopes from an element to its two neighbors.

Fluid limiter variables
-----------------------

The fluid limiter acts on :math:`(\tau,v,e)`, where
:math:`e=E_{\rm fluid}-v^2/2` is the specific internal energy. It does not
act on the total energy :math:`E_{\rm fluid}`. In a kinetic energy dominated
gas, :math:`e` can be :math:`10^{-5}` of :math:`v^2/2` or less. A limiter that
acts on :math:`v` and :math:`E_{\rm fluid}` independently then gives their
difference :math:`e` a large error.

The limiter preserves the mass-weighted cell averages of :math:`\tau`,
:math:`v`, and :math:`e`. A limited velocity slope removes kinetic energy from
the cell. Athelas adds this energy to :math:`E_{\rm fluid}` at every node of
the cell, so the cell keeps its total energy. This is the heat of the limiter
dissipation. The kinetic energy of the cell is that of its mean velocity plus
that of the velocity fluctuations about it, and the limiter keeps the mean.
Component-wise ``minmod`` and ``moment`` only reduce the fluctuations.
Athelas then scales the velocity fluctuations back to their kinetic
energy before limiting. The heat is therefore never negative.

The characteristic eigenvectors use the same variables. In
:math:`(\tau,v,e)`, they do not depend on :math:`v`:

.. math::

   r_0 = \left(1,\;0,\;-\frac{p_\tau}{p_e}\right),\qquad
   r_\pm = \left(1,\;\mp z,\;-p\right),

with :math:`z=\rho c_s`, :math:`p_e=(\partial p/\partial e)_\tau`, and
:math:`p_\tau=(\partial p/\partial\tau)_e`.

Radiation limiter variables
---------------------------

Athelas evolves the specific radiation energy and flux,
:math:`e_r=E_{\rm rad}\tau` and :math:`f_r=F_{\rm rad}\tau`. The radiation
limiter acts on the volumetric :math:`(E_{\rm rad},F_{\rm rad})` instead.
Where the radiation is smooth and the density is not, :math:`e_r` has the
extrema of the density. A limiter that acts on :math:`e_r` then moves
radiation energy and momentum in the cell with the density at every call. In
a radiation-dominated supernova envelope, gas pressure is small and opposes
the resulting density perturbations only weakly. The perturbations then grow
with the number of steps.

The limiter preserves the mass-weighted cell average of :math:`E_{\rm rad}`.
The conserved radiation energy of a cell is the mass integral of :math:`e_r`,
which is the volume integral of :math:`E_{\rm rad}`. Athelas adds a constant
to :math:`e_r` and to :math:`f_r` at every node of the cell, so the cell
keeps its radiation energy and momentum. The radiation bound-enforcing
limiter runs after the slope limiter.

The characteristic eigenvectors of the radiation system depend only on the
reduced flux :math:`F_{\rm rad}/(cE_{\rm rad})`. They are the same in the
specific and the volumetric variables.

Available limiters
------------------

``minmod`` -- TVD minmod
   The classic Cockburn & Shu TVD(B) limiter. It limits the cell *slope*
   (mode ``k = 1``) with a minmod of the slope against the forward/backward
   differences of the neighboring cell averages, and **zeros every higher
   mode** when the slope is touched. Robust, but it clips smooth extrema and
   degrades the order of the scheme when it activates.

``moment`` -- hierarchical moment limiter
   Limits from the highest mode downward and stops as soon as a mode is
   left unchanged, so it leaves resolved smooth data alone while
   still controlling oscillations at discontinuities.

``weno`` -- WENO
   Weighted essentially non-oscillatory reconstruction. It has smaller errors
   than the other methods in smooth flow, but it is not TVD. Experimental.

All three methods support optional characteristic-variable limiting. Set
``characteristic = true`` to enable it. The default is false.

All slope methods support one shared troubled-cell indicator. The indicator
restricts limiting to flagged cells.

The TVD minmod limiter
----------------------

The minmod limiter is the total-variation-diminishing slope limiter of the
Runge-Kutta DG framework of `Cockburn & Shu (1989)
<https://doi.org/10.1090/S0025-5718-1989-0983311-4>`__, with the TVB
relaxation of `Shu (1987)
<https://doi.org/10.1090/S0025-5718-1987-0890256-5>`__. Writing the cell
average as :math:`\bar{u}_i = u_i^{(0)}` and the slope coefficient as
:math:`u_i^{(1)}`, the limited slope on a non-uniform mesh is

.. math::

   \tilde{u}_i^{(1)} = \widetilde{m}\!\left(
       u_i^{(1)},\;
       b\,{h_i \over 2}\,{(\bar{u}_{i+1} - \bar{u}_i) \over d_{i,+}},\;
       b\,{h_i \over 2}\,{(\bar{u}_i - \bar{u}_{i-1}) \over d_{i,-}}
   \right),

where :math:`h_i = \Delta x_i` is the local cell width,
:math:`d_{i,+} = (h_i + h_{i+1})/2`, and
:math:`d_{i,-} = (h_i + h_{i-1})/2`. Neighbor differences are first formed as
physical slopes between cell centroids and then rescaled by the half width of
the target cell. The factor :math:`b` is the compression parameter
(``b_tvd``), and the
TVB-modified minmod function is

.. math::

   \widetilde{m}(a_1, a_2, a_3) =
   \begin{cases}
     a_1 & \text{if } |a_1| \le M\,h_i^2, \\
     \mathrm{minmod}(a_1, a_2, a_3) & \text{otherwise,}
   \end{cases}

with the standard minmod returning :math:`s\,\min_j |a_j|` when all three
arguments share the sign :math:`s` and zero otherwise. The threshold
:math:`M` (``m_tvb``) is the TVB constant: when it is comparable to the local
second derivative of the solution the limiter leaves genuine smooth extrema
untouched, recovering full accuracy there; with :math:`M = 0` the scheme is
strictly TVD and clips extrema.

When the slope is modified the limiter discards every higher mode
(:math:`k \ge 2`), so a limited cell falls back to a (limited) linear profile.
This local-width form is what makes the limiter appropriate for the moving
Lagrangian mesh, where neighboring zones generally do not have equal widths.

The hierarchical moment limiter
-------------------------------

The moment limiter follows `Krivodonova (2007)
<https://doi.org/10.1016/j.jcp.2007.05.011>`__. Writing the solution on a cell
as an expansion in Legendre modes :math:`u_i = \sum_k u_i^{(k)} P_k`, it limits
the coefficients from the highest mode down to the slope :math:`k = 1`,
comparing mode :math:`k` against the differences of the *next-lower* mode in
the neighboring cells:

.. math::

   \tilde{u}_i^{(k)} = \widetilde{m}\!\left(
       u_i^{(k)},\;
       b\,\beta_k\,{h_i \over 2}\,
         {(u_{i+1}^{(k-1)} - u_i^{(k-1)}) \over d_{i,+}},\;
       b\,\beta_k\,{h_i \over 2}\,
         {(u_i^{(k-1)} - u_{i-1}^{(k-1)}) \over d_{i,-}}
   \right).

Here :math:`\beta_k = 1/(2k-1)` for the un-normalized Legendre coefficients.
On a uniform mesh the half-width scaling gives
the usual inter-mode factor :math:`1/[2(2k-1)]`. At :math:`k = 1`,
:math:`\beta_k = 1`, so this reduces exactly to the TVD minmod slope step
above.

The cascade stops the moment a coefficient is returned unchanged: if the
highest mode is already acceptable the cell is deemed smooth and all lower
modes are kept. This is the key difference from the TVD minmod limiter, which
unconditionally discards every mode above the slope. By limiting only the modes
that fail the hierarchical test, the moment limiter preserves high-order
accuracy at smooth extrema. The ``b_tvd`` and ``m_tvb`` controls carry the same
meaning as in the TVD minmod limiter; the TVB threshold is applied to each modal
coefficient with the local width :math:`h_i`. The limiter does not limit the
cell average (:math:`k = 0`). The conservative correction then resets it to
keep the mass-weighted average (see `Conservation on the reference-mass
mesh`_).

At a reflecting boundary the ghost element is the mirror image of the boundary
element. Mode :math:`k` of the ghost is :math:`s(-1)^k u_i^{(k)}`, with
:math:`s = -1` for the velocity and the radiation flux and :math:`s = 1` for
the other variables. For the velocity and the radiation flux at an even
:math:`k`, the difference of mode :math:`k-1` across the wall is therefore
zero by symmetry. It is not a bound, and the limiter does not use that side
for these modes.


The WENO limiter
----------------

.. todo::

   Fill out this section.

The WENO limiter is the compact limiter of Zhu, Qiu & Zhu (2020).

The limiter is not TVD. Small oscillations behind a shock are possible. Use
``characteristic = true`` for problems with shocks.


The Fu--Shu troubled-cell indicator
-----------------------------------

The optional troubled-cell indicator uses the method of `Fu & Shu (2017)
<https://doi.org/10.1016/j.jcp.2017.06.046>`__. For target cell :math:`i`, let
:math:`\bar{u}_i` be its cell average. Let
:math:`\overline{u}_{j\rightarrow i}` be the average over cell :math:`i` of
the polynomial from neighbor cell :math:`j`, extended into cell :math:`i`.
The one-dimensional indication variable is

.. math::

   I_i =
   { |\bar{u}_i - \overline{u}_{i-1\rightarrow i}|
     + |\bar{u}_i - \overline{u}_{i+1\rightarrow i}| \over
     \max(|\bar{u}_{i-1}|,|\bar{u}_i|,|\bar{u}_{i+1}|) }.

The limiter flags the cell when :math:`I_i` is greater than
``troubled_cell.threshold``. It
computes each extended average by mapping the target-cell quadrature points
into the neighbor cell. Thus, the calculation includes the local widths of a
nonuniform or moving mesh. For a degree-:math:`k` smooth solution,
:math:`I_i=O(h^{k+1})`. Near a discontinuity, :math:`I_i=O(1)`.

Athelas makes one cell decision for all enabled limiters. The indicator skips
velocity and radiation flux. With only the fluid limiter, it uses
:math:`\tau` and :math:`E_{\rm fluid}`. With only the radiation limiter, it
uses :math:`E_{\rm rad}`. With both limiters, it uses :math:`\tau`,
:math:`E_{\rm fluid}`, and :math:`E_{\rm rad}`. Thus, the fluid and
radiation limiters use the same troubled-cell mask. The radiation sensor
uses the volumetric :math:`E_{\rm rad}`, as the radiation limiter does (see
`Radiation limiter variables`_).


Conservation on the reference-mass mesh
---------------------------------------

Leaving the modal cell average :math:`u^{(0)}_i` untouched is not by itself
enough to make a limiter conservative in ``Athelas``. Conserved quantities here
are mass integrals over the reference-mass measure,

.. math::

   Q = \int U \, \mathrm{d}m = \sum_i \sum_q w_q \, \mu_q \, U_{i,q} ,
   \qquad \mu_q = \sqrt{\gamma}\,\rho\,J ,

whereas preserving :math:`u^{(0)}_i` preserves the *plain* quadrature average
:math:`\sum_q w_q U_{i,q}`. These two functionals differ whenever :math:`\mu_q`
varies across a cell --- which it always does in spherical geometry, where
:math:`\mu \propto r^2`.

``conservative_correction`` addresses this by
adjusting the cell average coefficient so that the post-limiting mass-weighted
integral equals the pre-limiting one exactly,

.. math::

   u^{(0)}_i \leftarrow \frac{1}{m_i}
     \Big( \sum_q w_q \mu_q U_{i,q}
           - \sum_{k \ge 1} \sum_q w_q \mu_q P_k(2\eta_q) \, u^{(k)}_i \Big) ,

with the Legendre polynomials :math:`P_k` evaluated at :math:`2\eta_q`, because
:math:`\eta \in [-\frac{1}{2}, \frac{1}{2}]`.

This matters twice over for the specific volume :math:`\tau`. Beyond ordinary
conservation, the cell volume increment is
:math:`\Delta X_i = \sum_q w_q \mu_q \tau_q`, so a limiter that fails to
preserve the mass-weighted average changes :math:`\Delta X_i` and, through the
mesh reconstruction, displaces every cell face outward
of the limited cell. See :doc:`gravity` for the energy consequences.


Input Deck
----------
A single table configures slope and bound limiters. The slope methods read only
their matching option table. The example below shows one configuration, not
the defaults: the troubled-cell indicator is off by default. See :doc:`schema_reference` for all defaults.

.. code:: lua

   config.limiter = {
     slope = {
       method = "moment", -- "minmod", "moment", or "weno" (experimental)
       characteristic = false,
       fluid = { enabled = true },
       radiation = { enabled = true },
       troubled_cell = {
         enabled = true,
         method = "fu_shu",
         threshold = 0.05,
       },
       minmod = { b_tvd = 1.0, m_tvb = 0.0 },
       moment = { b_tvd = 1.0, m_tvb = 0.0 },
       weno = {
         gamma_i = 0.998,
         gamma_l = 0.001,
         gamma_r = 0.001,
         jump_scale = 0.1,
       },
     },
     bound = {
       fluid = {
         enabled = true,
         specific_volume_floor = 1.0e-30,
         specific_internal_energy_margin = 0.0,
       },
       radiation = {
         enabled = true,
         specific_energy_floor = 1.0e-13,
         flux_factor_max = 1.0 - 1.0e-6,
       },
     },
   }

The controls are:

* ``b_tvd`` -- minmod compression factor on the neighbor-difference arguments.
* ``m_tvb`` -- TVB threshold :math:`M`; coefficients with
  :math:`|u_i^{(k)}| \le M\,h_i^2` are left untouched, which prevents
  limiting of genuine smooth extrema. A suitable :math:`M` scales with the
  second derivative of the solution; too large a value disables limiting at
  real discontinuities, so it should be tuned per problem.
* ``characteristic`` -- limit the complete active system in characteristic
  variables rather than component variables.
* ``troubled_cell.enabled`` and ``troubled_cell.threshold`` -- enable the
  shared troubled-cell mask and set its threshold.

See :doc:`bound_enforcing_limiters` for the ``bound`` controls.
