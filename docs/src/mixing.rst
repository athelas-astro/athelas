Mixing
======

Overview
--------

A 1D Lagrangian code cannot produce the three-dimensional hydrodynamic
instabilities that mix a real star. Rayleigh--Taylor and Richtmyer--Meshkov
growth at composition interfaces is intrinsically multi-dimensional. In one
dimension a composition interface stays as sharp as the initial profile makes
it, frequently one cell wide, for the full duration of the simulation.

Athelas therefore provides *mixing models*: prescriptions that stand in for the
mixing a 1D calculation cannot produce.

.. note::
   In these docs we use "mixing" as an umbrella to refer to two different
   approaches for mimicing mixing -- a smoothing applied in the problem
   generator and an active, diffusive model for incorporating mixing effects.


Only the pre-processing boxcar model is implemented.

.. warning::
   The two mixing prescriptions may, in principle, be used in tandem.
   You probably should not do so unless you have good reason, lest you
   over mix your star!


Boxcar smoothing
----------------

.. note::
   The boxcar smoothing approach is simple and intended primarily for
   comparison to other results.

Motivation
^^^^^^^^^^

A typical, simple 1D substitute for mixing is a so-called *boxcar*: move a
window of fixed width through the star in mass coordinate, and replace the
composition with the average over that window. The method is common in the
supernova light-curve literature (for example `Kasen & Woosley 2009`_ and
`Morozova et al. 2015`_). ``Athelas`` provides two implementations of boxcar
smoothing:

``centered``
   Each cell takes the average over a window centered on it. All cells use
   the values of the previous pass. One pass is a symmetric top hat.

``sweep``
   The window starts at the inner edge of each cell and moves outward. Each
   window uses the values that the windows before it already changed.
   This acts to dredge up material from the inner
   core and mix it outwards an dprovides less inwards mixing.

Physical model
^^^^^^^^^^^^^^

The operator changes mass fractions only. It does not change density or
velocity. The progenitor problem generator then rebuilds the energy for the
new composition (see `Limitations`_).

Let :math:`\bar X_{i,e}` be the mass-weighted average of species :math:`e` in
cell :math:`i`, and let :math:`m_i` be the mass of cell :math:`i`. Write
:math:`M_i^{L}` and :math:`M_i^{R}` for the cumulative mass at the cell edges,
and :math:`c_i = \tfrac12(M_i^{L} + M_i^{R})` for the cell mass midpoint.

Centered
~~~~~~~~

One centered pass replaces each cell average with

.. math::

   X_{i,e}^{\rm new}
     = \frac{\sum_j o_{ij}\,\bar X_{j,e}}{\sum_j o_{ij}} ,

where the weight :math:`o_{ij}` is the mass of cell :math:`j` that lies inside
the window centered on cell :math:`i`:

.. math::

   o_{ij} = \left| \left[M_j^{L},\, M_j^{R}\right]
     \cap \left[c_i - \tfrac{\Delta M}{2},\,
                c_i + \tfrac{\Delta M}{2}\right] \right| .

Applying :math:`n` successive passes converges toward a Gaussian. One pass is
the top hat itself.

Sweep
~~~~~

The sweep visits the cells from the inner edge outward and updates the mass
fractions in place. For cell :math:`i` the window starts at the inner edge of
the cell, :math:`[M_i^{L},\, M_i^{L} + \Delta M]`. With :math:`w_j` the mass
of cell :math:`j` inside the window, the window mean is

.. math::

   \tilde X_e = \frac{\sum_j w_j\, X_{j,e}}{\sum_j w_j},

and each cell in the window moves toward it:

.. math::

   X_{j,e} \leftarrow X_{j,e} + s\,\frac{w_j}{m_j}
     \left(\tilde X_e - X_{j,e}\right),
   \qquad s = \min\!\left(1,\; \frac{1}{\max_j (w_j / m_j)}\right).

A cell inside the window takes the window mean. A cell that the window covers
in part moves by that fraction. The next window then uses these new values,
so material from the inner cells is carried outward. For a fine grid, one
sweep is an exponential filter with memory :math:`\Delta M` that reads
:math:`\Delta M` ahead.

Because the update uses the weights of the mean, each update conserves every
species exactly. The factor :math:`s` is 1 except where a
reflected window counts a cell twice (see below). There it keeps the update a
convex combination.

Properties
~~~~~~~~~~~~~~~~~

**Partial overlap.** A cell is weighted by how much of its mass falls inside
the window, not by whether its center falls inside. A window that grows by half
a cell then changes the result by half a cell of material, instead of by a
whole cell at once. This makes the result smooth and largely independent of the
grid resolution.

**Reflection at the boundaries.** At the edges of the domain the window is
reflected, not clipped. A clipped window is narrower than :math:`\Delta M`, so
near-edge cells over-weight their outward neighbours and species concentrated
at an edge drain steadily outward. Reflection keeps every window exactly
:math:`\Delta M` wide. A ``sweep`` window starts at a cell edge and looks
outward, so only the outer boundary reflects it.

Numerical model
^^^^^^^^^^^^^^^

The cell average is the mass-weighted average over the volume nodes,

.. math::

   \bar X_{i,e} = \frac{\sum_q w_q \,
     \left(\partial m / \partial\eta\right)_{i,q} X_{i,q,e}}
     {\sum_q w_q \left(\partial m / \partial\eta\right)_{i,q}} ,

which is the quantity the DG mass matrix conserves.

After smoothing, every volume node in a cell takes the mixed cell average. The
composition is flat within each cell. The mass fractions are then renormalized
so that :math:`\sum_e X_{i,e} = 1`. A convex combination of points on the
simplex is already on the simplex, so this step only absorbs roundoff, unless
``renormalize_totals`` is enabled.

Conservation
~~~~~~~~~~~~

The ``sweep`` method conserves species mass exactly on any mesh.

The ``centered`` method conserves species mass exactly on a mesh that is
uniform in mass. On a nonuniform mass mesh, such as the tanh supernova grid,
the species totals drift slightly.

Set ``renormalize_totals = true`` to rescale each species to its total before
smoothing, then renormalize the simplex again. The default is off.

Limitations
^^^^^^^^^^^

**The energy changes at mixed interfaces.** The progenitor problem generator
mixes the composition after it projects the density and pressure, and before
it solves the EOS. It keeps the projected density and pressure, and it
rebuilds the temperature, the fluid energy, and the equilibrium radiation
energy for the mixed composition. The star stays in hydrostatic balance, but
the temperature and the internal energy change wherever the mean molecular
weight changed.

**It is one-shot.** The model runs once, in the problem generator, and never
again.

.. _boxcar-configuration:

Configuration
^^^^^^^^^^^^^

``delta_m`` is a width in grams. You may define a local ``msun`` and
write the window as a multiple of it:

.. code-block:: lua

   local msun = 1.989e33 -- g

   config.physics = { composition = true }
   config.boxcar = {
     enabled = true,
     method = "sweep",         -- or "centered" (the default)
     delta_m = 0.4 * msun,     -- window width [g]
     passes = 4,               -- the default
     renormalize_totals = false,
   }

See :doc:`schema_reference` for the complete option table.

Active mixing prescriptions
---------------------------
Not yet implemented!

.. _Kasen & Woosley 2009: https://iopscience.iop.org/article/10.1088/0004-637X/703/2/2205
.. _Morozova et al. 2015: https://iopscience.iop.org/article/10.1088/0004-637X/814/1/63
