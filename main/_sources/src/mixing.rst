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


Two prescriptions are implemented: the one-shot boxcar smoothing of the
initial composition, and the active Duffell (2016) Rayleigh--Taylor model.

.. warning::
   The two mixing prescriptions may, in principle, be used in tandem.
   You probably should not do so unless you have good reason, lest you
   over mix your star!


Active mixing prescriptions
---------------------------

Duffell (2016) Rayleigh--Taylor model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Physical model
~~~~~~~~~~~~~~

The model of `Duffell 2016`_ adds one scalar, the turbulent strength

.. math::

   \kappa = \frac{\langle \delta u^2 \rangle}{c_s^2},

and mixes every evolved quantity with the diffusivity

.. math::

   \eta = C \kappa c_s r .

:math:`\kappa` has the source per unit mass

.. math::

   \frac{S_\kappa}{\rho} = (A + B\kappa) \frac{\sqrt{\max(0, -\partial_r P\,
   \partial_r \rho)}}{\rho} - D \kappa \frac{c_s}{r} .

The growth term is active only where the pressure and density gradients have
opposite signs, the Rayleigh--Taylor unstable configuration.

The radius in :math:`\eta` and in the decay term comes from the largest
coherent scale of the turbulence, :math:`\lambda = \sqrt{\kappa}\, r`, which
is derived for a spherical flow that expands at about the sound speed.
Planar geometry has no radius -- there the model
uses a fixed length :math:`l` (``mix.length_scale``) in place of :math:`r`:
:math:`\eta = C \kappa c_s l` and a decay rate :math:`D \kappa c_s / l`.

Each ``Athelas`` cell keeps its mass, and every specific quantity :math:`f`
gets the same diffusive source

.. math::

   S_f = \frac{1}{\rho r^2} \frac{\partial}{\partial r}
         \left( r^2 \rho \eta \frac{\partial f}{\partial r} \right),

for :math:`f` in

* :math:`\tau = 1/\rho`, the specific volume,
* :math:`X_e`, the mass fractions,
* every tracer, and the turbulent strength :math:`\kappa`,
* with radiation, the specific radiation energy (see `Radiation`_).

The velocity and the energy do not use this scalar form. They use a turbulent
viscous stress (see `Momentum and energy: the deviatoric stress`_).

Momentum and energy: the deviatoric stress
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. note::

   In this document :math:`tau` is used to refer to a stress tensor,
   not the specific volume.

Duffell's model diffuses the momentum like the other conserved quantities: a
scalar diffusion of :math:`v` with the coefficient :math:`\eta`. In planar
geometry this is a turbulent viscosity. In spherical geometry it is not. A
scalar diffusion of :math:`v` acts on any radial velocity gradient, also in a
homologous flow :math:`v = r/t`, which has no shear. There it moves momentum
and heats the gas although no turbulence can do so. ``Athelas`` therefore
mixes the momentum and the energy with a turbulent stress that acts
on the deviatoric (trace-free) strain rate only.

For a spherical radial flow the strain rate has the
components :math:`\partial_r v` and :math:`v/r` (twice). Its trace-free part
has one degree of freedom,

.. math::

   D = \frac{\partial v}{\partial r} - \frac{v}{r}
     = r \frac{\partial}{\partial r}\left(\frac{v}{r}\right),

and the deviatoric stress is :math:`\tau_{rr} = \sigma`,
:math:`\tau_{\theta\theta} = \tau_{\phi\phi} = -\sigma/2`, with

.. math::

   \sigma = \tfrac{4}{3}\, \rho \nu D, \qquad \nu = \tfrac{3}{4}\, \eta .

Per unit mass,

.. math::

   S_v = \frac{1}{\rho r^3} \frac{\partial}{\partial r}
         \left( r^3 \sigma \right), \qquad
   S_E = \frac{1}{\rho r^2} \frac{\partial}{\partial r}
         \left( r^2 \left[ \rho \eta \frac{\partial e}{\partial r}
         + v \sigma \right] \right),

with :math:`e` the specific internal energy and :math:`E = e + v^2/2`. The
energy flux has two parts: the turbulent heat flux
:math:`\rho\eta\, \partial_r e` and the work of the stress :math:`v\sigma`.
The internal energy gets

.. math::

   S_E - v\, S_v = \frac{1}{\rho r^2} \frac{\partial}{\partial r}
   \left( r^2 \rho \eta \frac{\partial e}{\partial r} \right)
   + \frac{\sigma D}{\rho}, \qquad
   \frac{\sigma D}{\rho} = \eta D^2 \ge 0 :

its own diffusion and a heating that is never negative and vanishes.

.. admonition:: Planar limit

   In planar geometry :math:`D = \partial_x v`, so
   :math:`\sigma = \rho\eta\, \partial_x v`, and the energy flux is
   :math:`\rho\eta\, \partial_x e + v \rho\eta\, \partial_x v = \rho\eta\,
   \partial_x E`, matching the original form.

.. admonition:: Homologous flow

   In a homologous flow :math:`v/r` is uniform, so
   :math:`D = 0`, :math:`\sigma = 0`, and the mixing adds no force and no heat.
   The scalar form adds the force :math:`S_v = (3 - n)\, C\kappa c_s/t` (for
   :math:`\rho \propto r^{-n}`) and the heating :math:`\eta/t^2`. Relative to the
   kinetic energy, the heating per dynamical time is :math:`2C\kappa\,
   c_s/v`. Supernova ejecta expand almost homologously, so the scalar form heats
   them where the deviatoric form adds only the heating of the departures from
   homologous flow.

Realizability of the stress
~~~~~~~~~~~~~~~~~~~~~~~~~~~

An eddy viscosity assumes that the mean flow changes slowly over an eddy.
Across a shock this fails: :math:`D \approx \Delta v / h` at the grid scale,
and :math:`\sigma = \rho\eta D` grows without bound. The stress then
broadens the shock to the width :math:`\eta / \Delta v` and heats the gas
ahead of it. The Reynolds stress has an exact limit, which ``Athelas``
applies.

With :math:`k = \kappa c_s^2 / 2` the turbulent kinetic energy per unit mass
(:math:`\kappa = \langle \delta u^2 \rangle / c_s^2`), the Reynolds stress is
:math:`R = \langle u u \rangle = \tfrac23 k\, I - \tau/\rho`. Its normal
components cannot be negative:

.. math::

   \langle u_r^2 \rangle = \tfrac23 k - \frac{\sigma}{\rho} \ge 0, \qquad
   \langle u_\theta^2 \rangle = \tfrac23 k + \frac{\sigma}{2\rho} \ge 0,

so

.. math::

   -\tfrac23\, \rho \kappa c_s^2 \;\le\; \sigma \;\le\;
   \tfrac13\, \rho \kappa c_s^2 .

The stress is :math:`\sigma = f K D` with the factor
:math:`f = \min(1, \sigma_{\rm bound} / |K D|)`,
evaluated at the nodes and the face traces from the stage state, like
:math:`K`. With :math:`K = \rho C \kappa c_s l`, the bound acts where
:math:`C l |D| > c_s/3` (:math:`D > 0`) or :math:`2c_s/3` (:math:`D < 0`):
where the strain rate is larger than the rate of the turbulence. This is the
realizability bound on eddy viscosities (`Durbin 1996`_), here exact and without a free constant.

Properties:

* In a homologous flow :math:`D = 0` and :math:`f = 1`.
* In a smooth mixing layer :math:`f = 1` unless the strain rate is larger
  than the turbulence can follow.
* Across a shock the stress is at most of the order of the turbulent
  pressure: the shock keeps the width of the hydro.
* The heating :math:`f K D^2` stays :math:`\ge 0`, and the total energy stays
  conserved: :math:`f` only changes the coefficient of the stress.
* :math:`f` applies only to the stress (the momentum and the work of the
  energy). The scalar mixing, the heat flux of :math:`e` and the mixing of
  the composition keep the full :math:`K`.

Output files contain :math:`f` at the nodes as the ``mix`` variable
``mix.stress_factor``.

Radiation
~~~~~~~~~

In optically thick material the radiation moves with the gas. Its pressure
gradient accelerates the gas like a gas pressure (the diffusion limit of the
radiation force), and turbulent eddies carry its energy, because the
radiation diffuses through the gas far more slowly than the eddies turn over.
Trapped radiation is mixed along with the fluid.

The trapping weight

.. math::

   w = 1 - \min\left(1, \frac{|F|}{c E}\right)

is 1 where the radiation is trapped (:math:`|F| \ll cE`) and 0 where it streams
freely. With radiation:

* The instability uses the pressure :math:`P = P_{\rm gas} + w P_{\rm rad}`,
  with :math:`P_{\rm rad}` from the M1 closure.
* :math:`\eta`, the decay term, and the time step use the effective sound speed
  :math:`c_{\rm eff}^2 = c_s^2 + w\, \tfrac43 P_{\rm rad} / \rho`.
* The specific radiation energy :math:`E/\rho` is mixed with the coefficient
  :math:`w \rho \eta`. This is a flux form, so the total energy (gas and
  radiation) is conserved. The radiation flux is not mixed.

.. _mix-numerical-model:

Numerical model
~~~~~~~~~~~~~~~

The operator :math:`(1/\mu)\, \partial_r (r^2 K\, \partial_r f)` with
:math:`K = \rho \eta` is discretized with the symmetric interior penalty
Galerkin (SIPG) method of ``math/sipg.hpp``, with the arithmetic face
average (``sipg::ArithmeticAverage``). :math:`K` is evaluated at
the nodes and at the face traces from the stage state. At a face the operator
uses the arithmetic mean of the two sides: the average flux
:math:`\{K \partial_r f\} = \tfrac12 (K_L \partial_r f_L + K_R \partial_r f_R)`
and the penalty conductance :math:`\max(K_L/h_L,\, K_R/h_R)` for
``nnodes > 1``.

The SIPG face terms are zero at the two physical faces (homogeneous Neumann
closure).

The growth term uses the instability growth rate written as an effective
gravity times a logarithmic density gradient,

.. math::

   \Gamma = \frac{\sqrt{\max(0, -\partial_r P\, \partial_r \rho)}}{\rho}
          = \sqrt{\max\left(0,\; g\, \partial_r \ln\rho\right)},
   \qquad g = -\frac{1}{\rho}\frac{\partial P}{\partial r}
            = -A\, \frac{\partial P}{\partial m},

with :math:`A` the area factor.
The two forms are equal in the continuum. The second form
suits a contact discontinuity. A Lagrangian contact sits at a face. Across it
:math:`P` is continuous but has a kink: on each side
:math:`\partial_r P = -\rho a`, with :math:`a` the acceleration of the
interface, so :math:`\partial_r P` changes with the density ratio. The mass
derivative :math:`\partial_m P = -a/A` and so :math:`g` are continuous
across the contact. The logarithm makes the density jump a bounded quantity,
:math:`\ln(\rho_1/\rho_2)`, which both sides see the same.

Each gradient is the DG gradient inside the cell plus a lifted secant face term,

.. math::

   \partial_r \ln\rho \big|_q = \left(\partial_r \ln\rho\right)_q^{\rm DG}
     + \frac{\Delta_L + \Delta_R}{\tfrac12 h_{i-1} + h_i + \tfrac12 h_{i+1}},

where :math:`\Delta` is the trace of the neighbor minus the trace of cell
:math:`i` at that face. :math:`\partial_m P` uses the same form, with the cell
masses in place of the widths. Properties:

* In smooth flow the face jumps are :math:`O(h^{p+1})`, so :math:`\Gamma` has
  the :math:`O(h^p)` accuracy of the DG gradient.
* With ``nnodes = 1`` the gradients are central differences of the cell values.
* At a contact with :math:`P` linear in mass, :math:`g` is exact in every cell,
  and the log density jump counts in the two cells next to the face over the
  span of three cells.

The diffusion and the :math:`\kappa` source are explicit. The bound
limiters keep :math:`\tau > 0`, the internal energy above its floor, every
tracer and :math:`\kappa` :math:`\ge 0`, and the mass fractions
:math:`\ge 0` (:doc:`bound_enforcing_limiters`).

.. note::
   For ``nnodes > 1`` the DG diffusion operator has no maximum principle. A
   tracer that marks material with values in :math:`[0, 1]` can exceed 1 by a
   few percent near a sharp front. The mass fractions stay on the simplex
   because the limiter keeps them :math:`\ge 0` and the mixing keeps their
   sum.

Timestep
~~~~~~~~

The explicit update has the diffusive limit

.. math::

   \Delta t_{\rm mix} = {\rm cfl}_{\rm mix}\, \frac{2}{\lambda_G},
   \qquad
   \lambda_G = \max_i \sum_j \frac{|A_{ij}|}{\sqrt{M_i M_j}} ,

where :math:`{\rm cfl}_{\rm mix}` is ``mix.cfl`` (in :math:`(0, 1]`),
:math:`A` is the SIPG matrix of the mixing operator with the coefficient
:math:`K = \rho\eta` of the current state, and :math:`M` is the mass
matrix. :math:`\Delta t \le 2/\lambda_{\max}` is the stability limit of
:math:`M^{-1} A`. The factor 2 is the length of the real stability interval of
forward Euler and a lower bound for every explicit integrator. :math:`M^{-1} A`
has the eigenvalues of :math:`M^{-1/2} A M^{-1/2}`, so by the Gershgorin circle
theorem :math:`\lambda_{\max} \le \lambda_G`.

The bound uses the entries of the operator itself, so it holds on any mesh,
for any penalty constant, and for cell maps that are not affine.

Source time step
~~~~~~~~~~~~~~~~

Linear in :math:`\kappa`, the source is

.. math::

   \frac{d\kappa}{dt} = A\Gamma + \left(B\Gamma - D\frac{c_s}{l}\right)\kappa .

:math:`\Gamma` is the linear Rayleigh--Taylor growth rate (the inverse
buoyancy time). :math:`A\Gamma` seeds :math:`\kappa` from zero.
:math:`B\Gamma` is the e-folding rate of :math:`\kappa` under the
instability: :math:`\kappa` is quadratic in the perturbation amplitude, so
linear growth alone gives :math:`2\Gamma`. :math:`D c_s/l` is the decay rate:
the turbulence dissipates on the sound-crossing time of :math:`l`. Where the
decay wins, :math:`\kappa` relaxes to
:math:`A\Gamma/(D c_s/l - B\Gamma)`. Where the growth wins, :math:`\kappa`
grows until the mixing flattens the density gradient and :math:`\Gamma`
falls.

The source is explicit. The package limits the step to

.. math::

   \Delta t_{\rm source} = \frac{{\rm cfl}_{\rm mix}}
     {\max_q \left(B\Gamma + D c_s/l\right)} ,

with the rates of the last stage. The limit rarely binds: in a supernova
:math:`B\Gamma \lesssim 0.5\ {\rm s^{-1}}` while the hydro step is far
shorter.

Constants
~~~~~~~~~

The deck sets :math:`A`, :math:`B`, :math:`C` and :math:`D` directly. The
defaults are the 3D calibration of `Paxton et al. 2018`_. The 2D calibration
of `Duffell 2016`_ is used only to verify the implementation against that
paper (``inputs/ejecta_csm.lua`` and the regression test
``test_ejecta_csm_mix``).

.. list-table::
   :header-rows: 1

   * - Calibration
     - :math:`A`
     - :math:`B`
     - :math:`C`
     - :math:`D`
   * - 3D (default)
     - :math:`10^{-3}`
     - 2.5
     - 0.2
     - 2
   * - 2D (verification only)
     - :math:`1.18 \times 10^{-5}`
     - 1.2
     - 0.102
     - 0

Configuration
~~~~~~~~~~~~~

.. code-block:: lua

   config.physics = { mix = true }
   config.mix = {
     A = 1.0e-3,          -- growth seed
     B = 2.5,             -- growth rate
     C = 0.2,             -- diffusivity, eta = C kappa c_s r
     D = 2.0,             -- decay
     penalty = 1.0,       -- SIPG penalty constant
     cfl = 1.0,           -- CFL number of the mixing step, in (0, 1]
     -- length_scale = 1.0e9, -- planar geometry only [cm]
   }

In planar geometry also set ``length_scale`` (in cm). The model owns the
package scalar ``mix.kappa`` (:doc:`tracers`), which starts at 0. Output files
also contain the field ``mix`` at the nodes, with the diffusivity
``mix.eta``, the instability rate ``mix.growth_rate`` :math:`\Gamma`, the
turbulent kinetic energy per unit mass
``mix.specific_turbulent_kinetic_energy`` (:math:`\kappa c_s^2/2`), and the
realizability factor ``mix.stress_factor`` of the stress. The history file has the largest :math:`\Gamma` and
the total turbulent kinetic energy (:doc:`history`).

See :doc:`schema_reference` for the complete option table.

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

.. _Duffell 2016: https://iopscience.iop.org/article/10.3847/0004-637X/821/2/76
.. _Durbin 1996: https://doi.org/10.1016/0142-727X(95)00073-Y
.. _Paxton et al. 2018: https://iopscience.iop.org/article/10.3847/1538-4365/aaa5a8

.. _Kasen & Woosley 2009: https://iopscience.iop.org/article/10.1088/0004-637X/703/2/2205
.. _Morozova et al. 2015: https://iopscience.iop.org/article/10.1088/0004-637X/814/1/63
