.. _time-integration:

Time integration
================

``Athelas`` advances the semi-discrete equations forward in time
with Runge-Kutta methods. We employ either fully explicit or implicit-explicit
methods as needed. The input key ``time.integrator`` selects the method.

The IMEX step
-------------

Write the semi-discrete system as

.. math::

   \frac{d\mathbf{U}}{dt} = F(\mathbf{U}) + G(\mathbf{U}).

:math:`F` holds the explicit terms: the hydrodynamics, the gravity, the
nickel heating, and the explicit radiation. :math:`G` holds the implicit
terms: the implicit radiation transport and the radiation-matter coupling,
which the implicit stage solve treats together
(:doc:`nonlinear_solver`). Each package adds its terms to one of the two.

An IMEX method with :math:`s` stages pairs an explicit tableau
:math:`(\tilde{a}_{ij}, \tilde{b}_i, \tilde{c}_i)` with an implicit tableau
:math:`(a_{ij}, b_i, c_i)`. The explicit tableau is strictly lower
triangular and the implicit tableau is taken to be lower triangular.
In Butcher form, one step from :math:`t^n` to :math:`t^{n+1} = t^n + \Delta t`
is

.. math::
   :label: imex_step

   \begin{aligned}
   \mathbf{U}^{(0)} &= \mathbf{U}^n, \\
   \mathbf{U}^{(i)} &= \mathbf{U}^n
     + \Delta t \sum_{j=0}^{i-1} \tilde{a}_{ij}\,F(\mathbf{U}^{(j)})
     + \Delta t \sum_{j=0}^{i} a_{ij}\,G(\mathbf{U}^{(j)}),
     \qquad i = 1, \dots, s - 1, \\
   \mathbf{U}^{n+1} &= \mathbf{U}^n
     + \Delta t \sum_{i=0}^{s-1} \tilde{b}_i\,F(\mathbf{U}^{(i)})
     + \Delta t \sum_{i=0}^{s-1} b_i\,G(\mathbf{U}^{(i)}).
   \end{aligned}

Stage :math:`i` is an implicit equation for :math:`\mathbf{U}^{(i)}`. Collect
the known terms in

.. math::

   \mathbf{U}^{*(i)} = \mathbf{U}^n
     + \Delta t \sum_{j=0}^{i-1}
       \left[\tilde{a}_{ij}\,F(\mathbf{U}^{(j)})
       + a_{ij}\,G(\mathbf{U}^{(j)})\right].

The stage solve then finds

.. math::

   \mathbf{U}^{(i)} - \Delta t\, a_{ii}\,G(\mathbf{U}^{(i)})
   = \mathbf{U}^{*(i)}.

One stage does these operations in order:

#. Form :math:`\mathbf{U}^{*(i)}` from the stored rates of the earlier
   stages. The stage time is :math:`t^n + \tilde{c}_i\,\Delta t`.
#. Solve the stage equation for the implicit variables (velocity, gas
   energy, radiation energy and flux), from the previous stage value.
#. Store the implicit rate
   :math:`G_i = (\mathbf{U}^{(i)} - \mathbf{U}^{*(i)}) / (\Delta t\, a_{ii})`.
   This is the rate that the solve gives. It is not a new evaluation of
   :math:`G`, so a stiff rate stays bounded.
#. Apply the bound-enforcing and slope limiters to the stage.
#. Evaluate the explicit rate :math:`F(\mathbf{U}^{(i)})` and store it.

The final sum uses the stored rates. The limiters then act on
:math:`\mathbf{U}^{n+1}`.

Tableaux
----------

.. list-table::
   :header-rows: 1
   :widths: 24 8 12 12 44

   * - ``time.integrator``
     - stages
     - explicit order
     - implicit order
     - notes
   * - ``EX_SSPRK11``
     - 1
     - 1
     - —
     - forward Euler
   * - ``EX_SSPRK22``, ``EX_SSPRK33``
     - 2, 3
     - 2, 3
     - —
     - strong-stability preserving (SSP)
   * - ``EX_SSPRK52``, ``EX_SSPRK53``, ``EX_SSPRK54``
     - 5
     - 2, 3, 4
     - —
     - SSP, larger SSP coefficients
   * - ``IMEX_SSPRK11``
     - 1
     - 1
     - 1
     - forward and backward Euler
   * - ``IMEX_SSPRK22_DIRK``
     - 2
     - 2
     - 2
     -
   * - ``IMEX_ARK32_ESDIRK``
     - 3
     - 2
     - 2
     - not stiffly accurate; not recommended for the implicit radiation
   * - ``IMEX_PDARS_ESDIRK``
     - 3
     - 2
     - 1
     - Chu et al. (2019); first order in time with implicit radiation
   * - ``IMEX_ARS222``
     - 3
     - 2
     - 2
     - Ascher, Ruuth and Spiteri (1997) ARS(2,2,2); globally stiffly
       accurate, L-stable; recommended for the implicit radiation
   * - ``IMEX_ARS443``
     - 5
     - 3
     - 3
     - ARS(4,4,3); globally stiffly accurate, L-stable; see below
