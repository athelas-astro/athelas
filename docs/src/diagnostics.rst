Diagnostics
===========

``Athelas`` supports optional diagnostics for derived quantities that are useful
for interpreting a run but are not part of the evolved state. Diagnostics are
opt-in and are configured under ``config.diagnostics`` in the input deck.

The current diagnostics are:

``optical_depth``
   Computes the Rosseland optical depth from the outer boundary inward. The
   profile is written to the HDF5 ``.ath`` output in a field named
   ``diagnostics/optical_depth``.

``photosphere``
   Tracks the radius where the optical depth crosses a chosen threshold,
   defaulting to :math:`\tau = 2/3`. The tracker is written to the history
   output.

``shock``
   Tracks the strongest velocity compression and records its radius, cell
   index, and compression strength in the history output.

``outer_luminosity``
   Records the luminosity of the outermost cell in the history output.

Optical Depth
-------------

The optical depth diagnostic computes

.. math::

   \tau(r) = \int_r^{R_\mathrm{out}} \rho \kappa_R \, dr,

where :math:`\kappa_R` is the Rosseland mean opacity provided by the active
opacity model. The integration is performed from the outer boundary inward, so
the outermost boundary has :math:`\tau = 0` and deeper points have larger
optical depth.

When enabled, the optical-depth profile is stored in the HDF5 checkpoint output
as a diagnostic field.

.. note::

   Optical depth requires opacity data, so it is only valid when radiation
   physics is enabled. The input parser rejects ``diagnostics.optical_depth`` if
   ``physics.radiation = false``.

Photosphere Tracker
-------------------

The photosphere tracker uses the optical-depth profile to locate the radius
where

.. math::

   \tau(r_\mathrm{ph}) = \tau_\mathrm{ph}.

The threshold ``tau`` is configurable and defaults to ``2.0 / 3.0``. If the
threshold is bracketed by the computed optical-depth profile, the tracker
linearly interpolates between neighboring diagnostic samples and writes the
photosphere radius to the history output.

The history quantities are:

* ``Photosphere Radius [cm]``
* ``Photosphere Cell Index``
* ``Photosphere Valid``

``Photosphere Valid`` is ``1`` when the requested optical depth was found and
``0`` otherwise.

.. note::

   The photosphere tracker depends on the optical-depth diagnostic. The input
   parser rejects ``diagnostics.photosphere`` unless
   ``diagnostics.optical_depth.enabled = true``.

Shock Tracker
-------------

The shock tracker locates the innermost and the outermost shock. The tracker
computes a strength (defined below) at every node and every interior cell face,
in order of radius. A shock is a run of consecutive nodes and faces whose
strength is at least ``diagnostics.shock.min_strength`` (default ``0.1``), so
one shock spread over a few cells counts once. Each shock is reported at its
strongest node or face. The first shock is the inner shock and the last is the
outer shock; when there is only one shock, the two are the same. When no
compression reaches the threshold, the radii and strengths are ``NaN`` and the
cell indices are ``-1``.

Within each cell, the velocity is treated as the DG polynomial represented by
the nodal values in that element. At each node the tracker applies the basis
differentiation matrix to those values,

.. math::

   \left.{\partial v \over \partial \eta}\right|_{i,q}
     = \sum_p D_{q p} v_{i,p},

which is the change of velocity across the cell in the reference coordinate
:math:`\eta`. The nodal strength is

.. math::

   s_{i,q} = -{1 \over c_{s,i,q}}
             \left.{\partial v \over \partial \eta}\right|_{i,q}.

At each interior face the tracker evaluates the left cell polynomial at the
outer face and the right cell polynomial at the inner face, and the face
strength is

.. math::

   s_f = - {v_R - v_L \over \max(c_{s,L}, c_{s,R})}.

Both strengths are dimensionless and do not depend on the cell width, so small
cells or smooth compressions do not dominate. A strength of order one or more
is a velocity jump comparable to the sound speed. The face test catches a jump
at an element interface, where a purely interior nodal derivative can miss the
sharpest part of the jump.

The tracker does not select a particular shock. In a supernova, for example,
the outermost shock is the forward shock until breakout, and the innermost is
often a reverse shock. This is a lightweight tracker rather than a
troubled-cell indicator or limiter; it does not modify the solution.

The history quantities are:

* ``Inner Shock Radius [cm]``, ``Inner Shock Cell Index``,
  ``Inner Shock Strength``
* ``Outer Shock Radius [cm]``, ``Outer Shock Cell Index``,
  ``Outer Shock Strength``

Outer Luminosity
----------------

The outer luminosity diagnostic records the luminosity that leaves the grid.
It uses the cell-average radiation flux of the outermost interior cell:

.. math::

   L = 4 \pi r_c^2 \, {\int F \, dV \over \int dV},

where :math:`r_c` is the radius of the cell center.

The history quantity is:

* ``Outer Luminosity (cell avg) [erg / s]``

.. note::

   The outer luminosity requires ``physics.radiation = true`` and
   ``mesh.geometry = "spherical"``. In planar geometry the value is a flux,
   not a luminosity, so the input parser rejects the diagnostic.

The value is useful only when the outer radiation boundary lets radiation
leave the grid, for example ``free_streaming``. The value is the
luminosity through a sphere at rest at the outer cell, which a distant
observer receives (use it with the observer time, see
``History.observer_time``). The outer face moves, so the grid loses energy at
a different rate. Use ``Radiation Boundary Energy Rate [erg / s]`` (see
:doc:`history`) for the energy budget. With a ``reflecting`` outer
boundary, the value does not show a luminosity that leaves the grid.

Frame and observer time
^^^^^^^^^^^^^^^^^^^^^^^

The radiation flux is a lab-frame quantity, so the outer luminosity is the
lab-frame luminosity. Outside the ejecta there is no matter and thus no
comoving frame. The lab-frame luminosity is the luminosity that a distant
observer measures. The comoving luminosity at the outer cell is smaller by a
factor of about :math:`1 - 2\beta` for radiation that streams nearly freely,
with :math:`\beta = u / c` at the outer cell. It depends on where the grid
ends and is not an observable. A code without :math:`O(v/c)` terms, such as a
Newtonian flux-limited diffusion code, gives a luminosity that corresponds to
the comoving luminosity.

The history time is the code time :math:`t`. Light that leaves the outer
boundary at radius :math:`r_{\rm out}(t)` arrives at a distant observer at
:math:`t - r_{\rm out}(t)/c`, plus a constant. Measured from the arrival of
the shock-breakout light, the observer time is

.. math::

   t_{\rm obs} = (t - t_{\rm bo})
     - \frac{r_{\rm out}(t) - r_{\rm out}(t_{\rm bo})}{c},

where :math:`t_{\rm bo}` is the breakout time and
:math:`r_{\rm out}(t_{\rm bo})` is the radius of the outer boundary at that
time, which is close to the stellar radius. The ``Outer Boundary Radius [cm]``
history column gives :math:`r_{\rm out}(t)`.

This correction does two things:

* It removes the time that the light needs to cross the nearly transparent
  layer between the photosphere and the outer boundary,
  :math:`(r_{\rm out} - r_{\rm ph})/c`. This time increases as the ejecta
  expand. For a red supergiant at 100 days it is about 2 days.
* It applies the physical light-travel effect, about
  :math:`(r_{\rm ph} - r_{\rm out}(t_{\rm bo}))/c`. The emitting surface moves
  toward the observer, so the observed light curve is shorter than the light
  curve at the source.

The result does not depend on the position of the outer boundary. The
correction assumes that the radiation streams freely between the outer cell
and the observer. It does not include the spread of arrival times across the
visible disk, which is up to :math:`r_{\rm ph}/c`.

To compare with a code that computes the luminosity from the instantaneous
temperature gradient, which has no light-travel time inside the grid, use the
photospheric luminosity at code time, or apply the observer time to both
codes with their own emission radii.

``athelas_tools.athelas.History.observer_time()`` computes
:math:`t_{\rm obs}`, and ``supernova.py --time-origin observer`` plots the
light curve against it.

Shock Breakout
--------------

The shock and photosphere trackers are most useful together. *Shock breakout*
-- the point at which the shock reaches the stellar surface and its radiation is
no longer trapped behind an optically thick layer -- corresponds to the shock
position crossing the photosphere. In terms of the tracked quantities, breakout
is the first time

.. math::

   r_\mathrm{shock} \gtrsim r_\mathrm{ph},

i.e. when ``Outer Shock Radius [cm]`` first reaches or exceeds ``Photosphere
Radius [cm]``. Before breakout the shock sits below the photosphere
(:math:`r_\mathrm{shock} < r_\mathrm{ph}`); the ordering reverses at breakout.

Breakout is also detected when ``Outer Shock Cell Index`` first reaches
``Photosphere Cell Index``. This test is necessary when the photosphere is in
the outermost cell: the shock then leaves the grid before its radius passes the
photosphere radius.

Breakout is detected in post-processing rather than flagged by the solver:
enable both ``shock`` and ``photosphere`` (and therefore ``optical_depth``), and
the Python ``athelas_tools`` interface locates the crossing from the history
file. The breakout time is often a convenient analysis ``t = 0`` reference.

.. code-block:: python

   from athelas_tools.athelas import Athelas

   ds = Athelas("model_final.ath")
   t_breakout = ds.breakout_time()    # None if breakout never occurs
   t_rel = ds.time_since_breakout     # this checkpoint's time minus t_breakout

When the radii cross between two history samples, the crossing time is
linearly interpolated between them (pass ``interpolate=False`` for the first
breakout sample time). A breakout found by the cell test uses the sample time.
Only rows with a valid photosphere and finite shock radius are considered.

Plotting Trackers
-----------------

The Python ``athelas_tools`` plotting interface can overplot tracker positions
from the history file on checkpoint profiles:

.. code-block:: python

   from athelas_tools.athelas import Athelas

   ds = Athelas("sod_final.ath")
   ax = ds.plot("density", overlay_trackers=True)

By default, this overlays all known trackers that are present in the history
output. Tracker lines use black dashed vertical markers with labels such as
``Shock`` and ``Photosphere``.

Input Deck
----------

Diagnostics are configured in a dedicated input-deck table:

.. code-block:: lua

   config.diagnostics = {
     optical_depth = {
       enabled = true,
     },
     photosphere = {
       enabled = true,
       tau = 2.0 / 3.0,
     },
     shock = {
       enabled = true,
     },
     outer_luminosity = {
       enabled = true,
     },
   }

The controls are:

* ``optical_depth.enabled`` -- compute and write the optical-depth profile.
  Requires ``physics.radiation = true``.
* ``photosphere.enabled`` -- write photosphere tracker quantities to the
  history output. Requires ``optical_depth.enabled = true``.
* ``photosphere.tau`` -- optical-depth threshold for the photosphere tracker.
  Must be positive. Defaults to ``2.0 / 3.0``.
* ``shock.enabled`` -- write shock tracker quantities to the history output.
* ``outer_luminosity.enabled`` -- write the outer-cell luminosity to the
  history output. Requires ``physics.radiation = true`` and
  ``mesh.geometry = "spherical"``.
