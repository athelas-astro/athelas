Progenitor Problem Generator
============================

Overview
--------

The supernova ``progenitor`` problem generator initializes the star from two tabulated
profiles produced by a stellar evolution code:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Contents
   * - ``profile_hydro.dat``
     - Mass, radius, and the hydrodynamic state. One row per zone.
   * - ``profile_comps.dat``
     - Two metadata rows, then mass fractions. One row per zone.

The files are row-indexed against each other. Row *i* of the composition file
describes the same zone as row *i* of the hydro file, offset by the two
metadata rows. ``profile_comps.dat`` therefore has exactly two more rows than
``profile_hydro.dat``, and the problem generator checks this.

The script ``scripts/python/mesa_to_athelas.py`` is provided to write both
files from a MESA model. Care is required when providing an initial model
to guarantee that it is faithful to the intended progenitor.

.. warning::
   The script requires more work to handle MESA runs with large reaction
   networks as it does not lump any species or isotopes together.

File format
-----------

Hydro profile
^^^^^^^^^^^^^

Seven whitespace-separated columns, in this order. Lines beginning with ``#``
are comments.

.. list-table::
   :header-rows: 1
   :widths: 8 22 20

   * - Col
     - Quantity
     - Units
   * - 0
     - enclosed mass
     - g
   * - 1
     - radius
     - cm
   * - 2
     - density
     - g cm\ :sup:`-3`
   * - 3
     - velocity
     - cm s\ :sup:`-1`
   * - 4
     - pressure
     - erg cm\ :sup:`-3`
   * - 5
     - temperature
     - K
   * - 6
     - luminosity
     - erg s\ :sup:`-1`

Rows run from the centre outward. Every row must have all seven columns, and
every value must be finite.

Composition profile
^^^^^^^^^^^^^^^^^^^

One column per species, and ``[composition.ncomps]`` must match that count.

* Row 0: proton number :math:`Z` of each species.
* Row 1: neutron number :math:`N` of each species.
* Rows 2 onward: mass fractions, one row per hydro zone.

The problem generator renormalizes each row so the species sum to one,
and rejects a row whose sum is not positive.

Initialization
--------------

Projection
^^^^^^^^^^

Fields are not sampled pointwise onto the Athelas mesh. For each cell, nodal
values are chosen so that their *discrete* spherical moments, taken with the
solver's own DG quadrature, match the moments of the tabulated profile:

.. math::

   \int_{r_L}^{r_R} f(r)\, r^2 P_m(r)\, \mathrm{d}r
   \;=\; \sum_q w_q\, r_q^2\, P_m(r_q)\, f_q .

Here :math:`f` is the tabulated field, :math:`[r_L, r_R]` is the Athelas cell,
:math:`P_m` is the Legendre polynomial of degree :math:`m` on that cell, and
:math:`r_q`, :math:`w_q` are the cell's DG nodes and quadrature weights.

``RadialProfile::evaluate`` interpolates the tabulated values **linearly in
radius** between adjacent knots (a knot is one input progenitor sampling
point, that is, one row of ``profile_hydro.dat``). The source :math:`f(r)` is
therefore piecewise linear in :math:`r` -- linear in radius, not in mass --
continuous, with a slope discontinuity at each knot.

The integral is split at every knot inside the cell. Within one knot interval
the integrand :math:`f(r)\,r^2 P_m(r)` is a polynomial of degree :math:`m+3`,
and the projection uses :math:`n=\max(8,\,\text{order}+4)` Gauss points, exact
to degree :math:`2n-1 \ge 15`, so each sub-interval is exact to roundoff. One
rule across the whole cell would instead straddle the kinks, where the
integrand is not a polynomial at all and no number of points recovers the
accuracy.

This is what makes the cell masses correct: the :math:`m=0` moment is the cell
mass, so an exact density integral gives a cell whose mass matches the profile
rather than a quadrature approximation to it.

.. note::

   Composition uses a **different knot set**: the profile radii plus one knot
   inserted at the nickel injection boundary, which is a jump rather than a
   kink.

Density, pressure, and temperature are projected directly. Composition is
projected as the partial densities :math:`\rho X_k`, so each species' mass is
conserved by the remap -- with one exception, described next.

Simplex closure
^^^^^^^^^^^^^^^

The node sums must satisfy :math:`\sum_k \rho X_k = \rho` exactly, or the mass
fractions do not close. The locally dominant species is therefore reconstructed
from the density minus the others, and absorbs the whole projection
discrepancy. Every other species is conserved.

Two guards apply. Species are clamped at zero first, because a high-order
projection of a steep interface can undershoot, and a negative mass fraction is
not physical. If the remaining species already exceed the total
density at a node, no nonnegative closure value exists; the closure species is
set to zero and the others are rescaled to sum to :math:`\rho`. That branch
reports itself::

   # Progenitor composition: closure rescale fired at N of M nodes;
   # worst overshoot X of rho.

Silence means it did not fire.

Mass cut
^^^^^^^^

``problem.params.mass_cut`` removes the inner region, standing in for the
compact remnant. The cut mass is converted to a radius by interpolating
:math:`r^3` linearly in the **tabulated mass column** -- exact at the knots, and
exact for a uniform-density shell. It deliberately does not invert the density
integral, which carries the discretization error described above.

The mesh is rebuilt from the cut radius outward, and the generator reports
where the cut landed::

   # Progenitor mass cut: 1.4000 Msun at r = 1.363725e+08 cm
   #   (rho = 3.9392e+07 g/cm^3, T = 5.0943e+09 K); 10.6000 Msun remains.

Check that this sits at the interface you intended rather than mid-shell.

Nickel injection
^^^^^^^^^^^^^^^^

``ni_mass`` is distributed uniformly in mass out to ``ni_boundary``. It
replaces the progenitor's own Ni56, and the other species are rescaled to
preserve closure. The progenitor's Co56 is also removed. In a pre-collapse
model, Ni56 and Co56 are NSE and QSE abundances of the silicon shell at
several :math:`10^9` K. The shock burns this material again, so these
abundances are not the radioactive content of the ejecta. The ejecta contain
no Co56 at the start of the explosion; Co56 forms only from the decay of the
injected Ni56.
The injection boundary is inserted as an extra profile knot, so the projection
integrates the resulting discontinuity exactly instead of smearing it across a
cell.

``mass_cut`` must be strictly less than ``ni_boundary``, and ``ni_mass`` cannot
exceed the mass of the injection region.

.. _progenitor-configuration:

Configuration
-------------

.. code-block:: lua

   config.problem = {
     name = "supernova",
     params = {
       -- Paths are relative to the working directory.
       fn_hydro = "../inputs/profiles/profile_hydro.dat",
       fn_comps = "../inputs/profiles/profile_comps.dat",
       mass_cut = 1.4,     -- Msun; removed from the inner boundary
       ni_mass = 0.07,     -- Msun of Ni56 to inject
       ni_boundary = 3.0,  -- Msun; outer edge of the injection region
     },
   }

   config.composition = {
     ncomps = 21, -- must match the column count of profile_comps.dat
   }

The problem generator requires ``eos.type = "paczynski"``. Ni56, Co56, and Fe56
must all be present in the composition when nickel heating is enabled; Ni56
alone is required when injecting without heating.

See :doc:`schema_reference` for the complete option table.
