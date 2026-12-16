Bound-Enforcing Limiters
========================

Overview
--------

A discontinuous Galerkin polynomial can be perfectly well behaved in the mean
and still take unphysical values somewhere inside its cell. A realizable cell
average does not imply positive density at every node, and a realizable
average radiation state does not imply a realizable one at every evaluation
point.

Bound-enforcing limiters remove that possibility. Each physics package
declares a set of realizability constraints, an admissible set
:math:`\mathcal{G}` of states that are physically meaningful, and the limiter's
job is to guarantee that the cell polynomial lies in :math:`\mathcal{G}` at
every evaluation point, not merely on average. The sets
:math:`\mathcal{G}` defined below are all convex, which is what makes a single
rescaling parameter per cell sufficient.

Following Zhang and Shu, each limiter rescales a cell's polynomial toward its
own cell average,

.. math::

   U_{\rm new}(x) = \bar U + \theta \left( U(x) - \bar U \right),
   \qquad \theta \in [0, 1],

with a single :math:`\theta` per cell chosen so that every evaluation point
lies in :math:`\mathcal{G}`. Convexity is what makes this work: if
:math:`\bar U \in \mathcal{G}`, then every point on the segment between
:math:`\bar U` and an admissible rescaling of :math:`U(x)` is in
:math:`\mathcal{G}` too. It also means the limiter can do nothing when
:math:`\bar U \notin \mathcal{G}` -- rescaling only reaches states between the
polynomial and its average, so if the average is inadmissible, so is
everything reachable.

The essential property is that :math:`\theta = 1` leaves the polynomial alone
and :math:`\theta = 0` collapses it to its average, and the cell average is
unchanged either way. The limiter therefore alters the representation inside
a cell without altering the conserved state.

Which average
-------------

.. note::

   The average must be the **mass-weighted** one,

   .. math::

      \bar U_i = \frac{\sum_q w_q\,(\partial m/\partial\eta)_{i,q}\,U_{i,q}}
                      {\sum_q w_q\,(\partial m/\partial\eta)_{i,q}} ,

   because that is the quantity the DG mass matrix conserves. Rescaling toward
   a volume-weighted average instead preserves the wrong invariant, and the
   limiter silently becomes non-conservative.

Where constraints are evaluated
-------------------------------

The fluid limiters evaluate their constraints at every collocation node
and at both faces. Checking nodes alone is not sufficient: the
reconstruction can undershoot at a face while every node is admissible.

The radiation limiters instead bound the cell's Bernstein control
coefficients. Writing the cell polynomial of degree :math:`k` as

.. math::

   p(\eta) = \sum_{j=0}^{k} c_j\,B^k_j(s), \qquad s = \eta + \tfrac12,
   \qquad B^k_j(s) = \binom{k}{j}s^j(1-s)^{k-j},

the basis is non-negative and sums to one, so :math:`p` lies in the convex
hull of the :math:`c_j`. A bound satisfied by every control coefficient is
therefore satisfied by the polynomial **everywhere in the cell**, not only at
the sampled points.

At :math:`k = 1` the control coefficients *are* the two face traces, so this
is identical to the sampled test. At :math:`k \ge 2` it is strictly stronger:
a quadratic can be positive at both faces and at all three Gauss-Legendre
nodes and still dip negative between them. It is also the criterion the
implicit solver's control-point Newton coordinates require, so a limited
state is guaranteed representable there.

The rescaling itself is unchanged. A constant polynomial has all control
coefficients equal to that constant, so

.. math::

   c_j(\theta) = \bar U + \theta\,(c_j - \bar U)

corresponds exactly to :math:`p_\theta = \bar U + \theta\,(p - \bar U)`:
only the sampled set changes, not the family of candidate states, the
analytic :math:`\theta`, or the conserved cell average.


Fluid limiters
--------------

The fluid admissible set is

.. math::

   \mathcal{G}_{\rm fluid} = \left\{\,(\tau, e) \;:\;
     \tau > 0 \;\; \text{and} \;\; e \ge e_{\min}(\rho) \,\right\},

where :math:`\tau = 1/\rho` is the specific volume and :math:`e` the specific
internal energy. Positive :math:`\tau` keeps the density finite and positive.
The EOS supplies :math:`e_{\min}`.

``apply_bound_enforcing_limiter`` enforces these in order, specific volume
first, because the energy floor depends on the density.

Internal energy at the faces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The internal energy at a face is the one the equation of state uses there:
the extrapolation of the nodal internal energy,
:math:`e_f = \sum_p \ell_p(\pm\tfrac12)\,(E_p - \tfrac12 u_p^2)`
(:doc:`hydro_numerics`). Under the rescaling, the internal energy at a point
:math:`x` is exactly quadratic in :math:`\theta`:

.. math::

   e_x(\theta) = \bar e
   + \theta \sum_p \ell_p(x)\left(\Delta E_p - \bar u\,\Delta u_p\right)
   - \frac{\theta^2}{2} \sum_p \ell_p(x)\,\Delta u_p^2,

with :math:`\Delta X_p = X_p - \bar X` and
:math:`\bar e = \bar E - \tfrac12 \bar u^2`. At a node,
:math:`\ell_p(x) = \delta_{xp}`, the :math:`\theta^2` coefficient is not
positive, and :math:`e_x` is concave. At a face with :math:`k \ge 1`, some
:math:`\ell_p(\pm\tfrac12)` are negative, and the coefficient can be positive.
The convexity argument above applies to one state, and the face energy
combines several nodal states with weights of both signs, so it does not
apply here. A convex :math:`e_x` can satisfy the bound at :math:`\theta = 0`
and :math:`\theta = 1` and violate it between them.

The cell takes the smallest :math:`\theta` of all its points, so each point
must be admissible on the whole interval :math:`[0, \theta_x]`. The limiter
therefore takes :math:`\theta_x` just below the first root of
:math:`e_x(\theta) - e_{\min}` in :math:`(0, 1]`. For a convex parabola it
checks the vertex as well as :math:`\theta = 1`. The bound :math:`e_{\min}` is
interpolated linearly between its values at the average and at the point.

Tracer limiter
--------------

Each tracer and each package scalar :math:`X` (:doc:`tracers`) has the
admissible set :math:`X \ge 0`. The limiter takes one :math:`\theta` per
scalar and per cell. It evaluates the scalar at the nodes and at the two
faces. The fluid limiters call it after the energy limiter. The scalars are
independent of the fluid state, so the order has no effect on them.

Mass fraction limiter
---------------------

Mixing (:doc:`mixing`) evolves the mass fractions. When mixing
and composition are both on, the fluid limiters also call the mass fraction
limiter after the tracer limiter. It keeps each mass fraction :math:`\ge 0`
with one :math:`\theta` for all the mass fractions of a cell, so the sum of
the mass fractions does not change.

Radiation limiters
------------------

The M1 admissible set is the causality cone,

.. math::

   \mathcal{G}_{\rm rad} = \left\{\,(E, F) \;:\;
     E > 0 \;\; \text{and} \;\; |F| < c\,E \,\right\},

that is, a positive radiation energy carrying a flux no larger than free
streaming. Equivalently the flux factor :math:`f = |F| / cE` satisfies
:math:`f < 1`. Outside this set the M1 closure has no valid Eddington factor,
so the transport operator is undefined rather than merely inaccurate.

``apply_bound_enforcing_limiter_rad`` enforces the two conditions in order:

1. **Energy positivity**, :math:`E \ge \varepsilon`. The admissible
   :math:`\theta` follows directly from the smallest control coefficient.
2. **Causality**, :math:`|F| < c E`.

The causality limiter
^^^^^^^^^^^^^^^^^^^^^

Let :math:`s = \operatorname{sgn}(F_q)` at a violating evaluation point.
Requiring :math:`s F(\theta) \le \tau_f\, c\, E(\theta)` along the rescaling
line gives

.. math::

   \theta \;\le\;
   \frac{\tau_f\,c\,\bar E - s\,\bar F}
        {\left(s F_q - \tau_f\,c\,E_q\right)
         - \left(s \bar F - \tau_f\,c\,\bar E\right)} ,

and the cell takes the smallest such :math:`\theta` over all evaluation points.
The denominator is the violation at the point minus the (non-positive) slack
at the average, so it is strictly positive whenever the point violates and the
average does not.

.. note::

   The default bound uses :math:`\tau_f = 1 - 10^{-6}`, so a limited cell lands
   strictly *inside* the cone rather than on it. The
   ``flux_factor_max`` setting controls this value.

   The implicit radiation solver does not impose the cone during an implicit
   solve (see :doc:`nonlinear_solver`). It starts each implicit solve from a
   state strictly inside the cone, and this limiter restores the cone after
   the solve.

Convex rescaling can only reach states between the polynomial and the
average, so it cannot repair an inadmissible average. The two cases are
treated differently:

* If :math:`\bar E \le 0`, the limiter leaves the cell unchanged.
* If :math:`\bar E > 0` but :math:`|\bar F| \ge \tau_f c \bar E`, the limiter
  first scales :math:`F` at every node so that the average lies on
  :math:`|\bar F| = \tau_f c \bar E`, and then applies the rescaling above.
  An implicit stage at an unresolved front can return such an average. This
  step is not Zhang--Shu: it keeps :math:`E`, and thus the energy, but it
  changes the cell-average radiation momentum :math:`F/c^2`.

Configuration
-------------

Bound-enforcing limiters use the ``config.limiter.bound`` table. They remain
separate from slope limiters. A slope-limiter decision does not activate a
bound limiter, and a bound violation does not activate the troubled-cell
indicator.

.. code:: lua

   config.limiter = {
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

The fluid enable flag controls the specific-volume and internal-energy
limiters. The radiation enable flag controls radiation-energy positivity and
the flux-factor bound. Radiation bounds are ignored when radiation physics is
disabled.
