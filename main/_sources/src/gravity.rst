Gravity
=======

Overview
--------

Athelas provides Newtonian gravity as an explicit physics package. The default
*coupled* formulation is designed for spherical self-gravity: it holds a
discrete hydrostatic equilibrium to roundoff and conserves fluid plus
gravitational energy in the semi-discrete limit. A constant acceleration model
is also available for test problems.

Enable gravity with ``physics.gravity = true``. Coupled gravity is the
recommended mode. ``gravity.operator_split = true`` is a deliberately simpler
compatibility mode; it uses a direct velocity kick and gives up well-balancing
and total-energy conservation. The available options are summarized in
:ref:`gravity-configuration`.

Physical model
--------------

Gravity enters through the Newtonian potential :math:`\varphi`. In spherical
symmetry,

.. math::

   \varphi(r) = -\frac{G M(r)}{r},

where :math:`M(r)` is the mass enclosed within :math:`r`; the ``constant``
model uses :math:`\varphi(r) = g_{\rm val}\,r`. The acceleration is minus its
gradient,

.. math::

   g = -\frac{\partial\varphi}{\partial r},

recovering :math:`g = -GM/r^2` and :math:`g = -g_{\rm val}` respectively.

Gravity contributes acceleration and work to the Lagrangian fluid equations:

.. math::

   \frac{\partial u}{\partial t} = -\frac{\partial\varphi}{\partial r} ,
   \qquad
   \frac{\partial E}{\partial t} = -u\,\frac{\partial\varphi}{\partial r} .

Here :math:`u` is velocity and :math:`E` is specific total fluid energy. The
two right-hand sides are the gravitational sources :math:`S^\Phi_u` and
:math:`S^\Phi_E` of the hydrodynamic equations (:doc:`hydro`).

Numerical model
---------------

Weak form gravity
^^^^^^^^^^^^^^^^^

A pointwise discretization of these source terms would neither preserve
hydrostatic balance nor conserve the discrete potential energy.
We seek a representation of gravitational sources that is consistent with the
operators used for the hydrodynamic flux divergence and geometric source.
Moreover, in the Lagrangian picture, the gravitational potential evolves
through mesh advection, so any treatment of gravity must be consistent with
mesh motion.
We construct a *gravity pressure* :math:`\tilde\Pi`, defined in
the continuum by

.. math::

   \frac{\partial\tilde\Pi}{\partial r}
     = -\rho\,\frac{\partial\varphi}{\partial r} .

This is precisely the equation of hydrostatic equilibrium: :math:`\tilde\Pi` is
the pressure profile that balances the potential :math:`\varphi`. Equilibrium is
therefore the statement :math:`P = \tilde\Pi + \text{constant}`.
In the mass coordinate, dropping factors of :math:`4\pi` so that
:math:`\mathrm{d}m = \rho\sqrt{\gamma}\,\mathrm{d}r` and :math:`\sqrt{\gamma}=r^2`
in spherical geometry, this reads

.. math::

   \partial_m \tilde\Pi = -\rho\,\partial_m\varphi .

Discretely, :math:`\tilde\Pi` is built as the gravitational analogue of a
pressure. A gas pressure is how the internal energy resists compression;
:math:`\tilde\Pi` is how the *gravitational* energy resists it. Let
:math:`W_h=\sum_q M_q\,\varphi(r_q)` be the discrete gravitational energy
(nodal mass :math:`M_q=w_q\mu_q` times the potential at each node), and define

.. math::

   M\tilde\Pi = \frac{\partial W_h}{\partial\tau} .

Nudging the specific volume :math:`\tau` in a cell repacks the gas, which moves
the nodes and so shifts where mass sits in the potential; :math:`\tilde\Pi` is
precisely how much :math:`W_h` responds. That is exactly the sense in which the
gas and gravity pressures balance in equilibrium.

Computing that response is a single **inward sweep**.
The change in :math:`W_h` at a cell accumulates the
gravitational pull of everything exterior to it, which the package assembles as
one surface-to-centre running sum. Formally that sum is the transpose of the
mesh reconstruction :math:`r(\tau)` -- the map that integrates :math:`\mu\tau`
to the volume coordinate :math:`X=r^3/3`. Writing
:math:`J_X=\partial X/\partial\tau` for its tangent (the same object that
advances the grid, :math:`\dot r=J_X\dot\tau/r^2`) and
:math:`f=\rho\,\partial_m\varphi=\partial\varphi/\partial X` for the force per
unit volume coordinate,

.. math::

   M\tilde\Pi = J_X^{\mathsf T} M f ,

which is the **adjoint** of the reconstruction.

Building :math:`\tilde\Pi` this way is what makes the scheme *conservative*.
Any :math:`\tilde\Pi` obeying the
continuum relation above would balance the momentum equation for a hydrostatic
state, but only the exact adjoint satisfies
:math:`\dot W_h=\tilde\Pi^{\mathsf T} M\dot\tau`: the gravity work returned to the
fluid then equals the rate of change of the discrete potential energy, term for
term. That identity is the engine of the energy source below.

Well-balancing
~~~~~~~~~~~~~~

The momentum source applies the same weak divergence operator to
:math:`\tilde\Pi` that hydro applies to fluid pressure :math:`P`. For a discrete
state satisfying

.. math::

   P_h - \tilde\Pi_h = \mathrm{constant} ,

the interior (volume) and curvature parts of the two operators cancel term for
term to roundoff -- the payoff of building :math:`\tilde\Pi` as the exact
adjoint. The face parts cancel when the hydro face pressure :math:`p^*` equals
:math:`\tilde\Pi` plus the same constant at every face.

Hydrostatic face reconstruction
"""""""""""""""""""""""""""""""

The EOS pressure at an extrapolated face state does not satisfy this condition.
The two traces at a face differ at truncation order, so the Riemann solve gives
:math:`v^*\neq0` and :math:`p^*\neq\tilde\Pi+\text{constant}` in equilibrium.
Coupled gravity therefore replaces the face-trace pressures that hydro reads
with a hydrostatic reconstruction. With :math:`\delta_q = P_q - \tilde\Pi_q` at
the nodes of a cell,

.. math::

   P_{\rm face} = \tilde\Pi_{\rm face} + \sum_q \phi_q(\eta_{\rm face})\,\delta_q .

In equilibrium :math:`\delta_q` is the same constant :math:`c` in every cell,
and :math:`\sum_q\phi_q = 1`. Both traces at a face are then
:math:`\tilde\Pi_{\rm face}+c`, so :math:`v^*=0` and
:math:`p^*=\tilde\Pi_{\rm face}+c`. The specific-volume, momentum and energy
right-hand sides are zero to roundoff. Away from equilibrium the
reconstruction is a consistent face pressure of the same order as the EOS
trace. The fluxes stay conservative, and the gravity energy identity does not
change.

The gravity package does this in its ``fill_derived``. It runs after the hydro
``fill_derived`` and before the explicit update:

1. Compute :math:`\tilde\Pi`. The explicit update reuses it.
2. Write the reconstructed traces into the face columns of the ``pressure``
   derived field. Hydro and rad-hydro read their Riemann inputs from these
   columns, so they need no change.
3. Store the reconstructed trace minus the EOS trace in the
   ``face_pressure_offset`` field. The implicit radiation frame velocity adds
   this offset to the EOS traces of its iterate, so its contact velocity uses
   the same face pressure. Without coupled gravity the offset is zero.

The reconstruction uses the gas pressure only, so it does not balance a
radiation pressure gradient.

Gauge choice
~~~~~~~~~~~~

:math:`\tilde\Pi` is defined up to a constant. Both the momentum and energy
operators are invariant under :math:`\tilde\Pi\to\tilde\Pi+c`: the constant
cancels in the weak momentum operator, and the energy contribution reduces to
the discrete specific-volume identity. We take
:math:`\tilde\Pi=0` at the stellar surface, where :math:`P\to0`; this avoids
subtractive cancellation in :math:`P-\tilde\Pi`.

Energy conservation
~~~~~~~~~~~~~~~~~~~

The coupled energy source uses a weak product rule,

.. math::

   M\dot E_g = \mathcal{D}_h(\sqrt{\gamma}\,u\tilde\Pi)
                - M(\tilde\Pi\dot\tau),

assembled as ``(face - volume - dilatation)``. The face term telescopes across
cells, the summed volume term vanishes, and the dilatation term is
:math:`\tilde\Pi^{\mathsf T}M\dot\tau`. Therefore the total gravity work is
exactly :math:`-\mathrm{d}W_h/\mathrm{d}t` in the semi-discrete sense.

The hydro or IMEX rad-hydro package publishes the complete mass-matrix-scaled
specific-volume RHS in ``dtau_dt`` earlier in the same Runge--Kutta stage.
Hydro must be registered before coupled gravity. This same-stage dependency is
why the weak source cannot be used as an operator-split package.

Operator-split gravity
^^^^^^^^^^^^^^^^^^^^^^

Split gravity holds the mesh fixed and applies a direct kick after the hydro
step. With :math:`g` evaluated on that post-hydro mesh, it uses

.. math::

   u^{n+1}=u^n+g\Delta t, \qquad
   E^{n+1}=E^n+\tfrac12\big[(u^{n+1})^2-(u^n)^2\big].

This leaves specific internal energy unchanged to roundoff. It does *not* move
the mesh or update :math:`W_h`, so it is not well-balanced and does not conserve
fluid plus gravitational energy. The limiter-energy correction is unavailable
in split mode.

.. note::

   Operator splitting is not recommended for gravity. The gravity update is not
   a large computational expense, so there is no real gain and a demonstrable
   loss of accuracy.

Diagnostics and conservation
----------------------------

The history file reports ``Total Gravitational Energy [erg]`` as the discrete
form of :math:`W = \int\varphi\,\mathrm{d}m`, using the same potential
:math:`\varphi` as the source. Together with total fluid and radiation energy,
this is the conservation audit for coupled gravity.

Limiter mesh work
^^^^^^^^^^^^^^^^^

Limiters preserve each cell's mass-weighted average, so they do not move cell
faces. They can nevertheless reshape :math:`\tau` within a cell, relocate its
interior nodes, and change :math:`W_h` without a physical energy source.
``Cumulative Limiter Mesh Work [erg]`` measures this change for the
end-of-step limiter block on the committed state.

Limiter energy correction
^^^^^^^^^^^^^^^^^^^^^^^^^

``gravity.limiter_energy_correction`` returns the committed limiter's potential
change to the fluid. For each cell it computes

.. math::

   \delta W_i = 4\pi\sum_q w_q\mu_q
      \left[\varphi(r_q^{\rm new})-\varphi(r_q^{\rm old})\right]

and adds :math:`-\delta W_i/m_i` uniformly to the cell's specific energy. The
correction is clamped at the EOS internal-energy floor. The associated history
columns are ``Cumulative Limiter Energy Correction [erg]`` and
``Cumulative Limiter Energy Clamp Residual [erg]``. They satisfy

.. math::

   \text{correction}+\text{clamp residual}=-\text{mesh work}.

.. _gravity-configuration:

Configuration
-------------

Enable the package and select a model:

.. code-block:: lua

   config.physics = { gravity = true }
   config.gravity = {
     model = "spherical",               -- or "constant"
     gval = 1000.0,                     -- acceleration [cm s^-2], for "constant"
     operator_split = false,            -- coupled gravity is recommended
     limiter_energy_correction = false, -- opt-in
     discrete_equilibrium = false,      -- opt-in; for a static initial star
   }

See :doc:`schema_reference` for the complete option table.
