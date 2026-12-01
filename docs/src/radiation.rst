Radiation Transport
===================

``Athelas`` evolves gray radiation with two angular moments, the radiation
energy density :math:`E_r` and the radiation flux :math:`F_r`, closed with
the M1 closure. We use a mixed frame approach:
the moments are written in the lab frame and the radiation-matter
exchange uses comoving-frame opacities and emission, transformed to the lab
frame (see `Radiation-matter source`_).
The discretization is described in :doc:`radiation_numerics`.

Governing equations
-------------------

The radiation moment equations are written in the same Lagrangian mass
coordinate :math:`m` as the hydrodynamics (:doc:`hydro`), with
:math:`dm = \rho r^\nu dr`. The evolved variables are the specific moments
:math:`\tau E_r` and :math:`\tau F_r`, with :math:`\tau = 1/\rho`:

.. math::

   \begin{aligned}
   \frac{\partial (\tau E_r)}{\partial t}
   + \frac{\partial}{\partial m}\left[r^\nu (F_r - u E_r)\right]
   &= -S^G_E, \\[8pt]
   \frac{\partial (\tau F_r)}{\partial t}
   + \frac{\partial}{\partial m}\left[r^\nu (c^2 P_r - u F_r)\right]
   &= - c^2 S^G_u + S^\nu_F.
   \end{aligned}

Here :math:`u` is the fluid velocity and :math:`P_r \equiv P_r^\parallel`
is the component of the radiation pressure tensor along the flux, which in one
dimension is the radial-radial component (see `Closure`_). The fluxes are
the lab-frame fluxes relative to the moving fluid. In vector form, with
:math:`\mathbf{U}_r = (\tau E_r, \tau F_r)^T`,

.. math::

   \frac{\partial \mathbf{U}_r}{\partial t}
   + \frac{\partial}{\partial m}\left(r^\nu \mathcal{F}(\mathbf{U}_r)\right)
   = S^\nu_r - S^G_r,
   \qquad
   \mathcal{F}(\mathbf{U}_r) = \begin{pmatrix} F_r - u E_r \\
                                      c^2 P_r - u F_r \end{pmatrix}.

The right-hand side has two source vectors:

* :math:`S^\nu_r = (0, S^\nu_F)^T`, the geometric source (see
  `Geometric source`_),
* :math:`S^G_r = (S^G_E, c^2 S^G_u)^T`, the radiation-matter source (see
  `Radiation-matter source`_).

Closure
-------

The M1 closure gives the radiation pressure tensor from :math:`E_r` and
:math:`F_r`, with the assumption that the radiation is symmetric about the
direction of the flux, :math:`\mathbf{n} = \mathbf{F}_r/|\mathbf{F}_r|`:

.. math::

   \mathbf{P}_r = E_r\left[\frac{1-\chi}{2}\,\mathbf{I}
                + \frac{3\chi-1}{2}\,\mathbf{n}\otimes\mathbf{n}\right].

The tensor has trace :math:`E_r` for every :math:`\chi`. Following Levermore
(`1984`_), the Eddington factor is a function of the flux factor
:math:`f = |F_r|/(cE_r)`:

.. math::

   \chi(f) = \frac{3 + 4f^2}{5 + 2\sqrt{4 - 3f^2}},

so :math:`\chi(0) = 1/3` gives the isotropic thick limit,
:math:`\mathbf{P}_r = E_r\mathbf{I}/3`, and :math:`\chi(1) = 1` gives the
free-streaming limit, :math:`\mathbf{P}_r = E_r\,\mathbf{n}\otimes\mathbf{n}`.

In one dimension the flux is radial, so :math:`\mathbf{n} = \pm\mathbf{e}_r`
and the tensor is diagonal. Its component along the flux and its two equal
components perpendicular to the flux are

.. math::

   P_r^\parallel = \chi\,E_r,
   \qquad
   P_r^\perp = \frac{1-\chi}{2}\,E_r = \frac{E_r - P_r^\parallel}{2}.

Only the geometric source uses :math:`P_r^\perp`.

Geometric source
----------------

The radiation momentum has a geometric source:

.. math::

   S^\nu_F = \nu\,c^2\,\frac{P_r^\perp\,\tau}{r}.

As for the gas (:doc:`hydro`), the source corrects the conservative flux
:math:`r^\nu c^2 P_r`. In curvilinear coordinates the divergence of the
pressure tensor is
:math:`r^{-\nu}\partial_r(r^\nu P_r^\parallel) - \nu P_r^\perp/r`. The
conservative flux gives the first term, and the second term, the hoop
stress, appears as the source. The source thus uses the perpendicular
component. For the isotropic gas pressure the two components are equal,
which gives the hydrodynamic source :math:`\nu P\tau/r`.

For Cartesian geometry (:math:`\nu = 0`) the source vanishes. For spherical
geometry (:math:`\nu = 2`) it becomes

.. math::

   S^\nu_F = \frac{c^2\,(E_r - P_r^\parallel)\,\tau}{r}.

Radiation-matter source
-----------------------

Radiation and matter exchange energy and momentum through the radiation
four-force :math:`G^\mu`. :math:`S^G_E` and :math:`S^G_u` are its temporal
and spatial components. They are lab-frame rates per unit mass.
The radiation equations subtract them, and the hydrodynamic equations
(:doc:`hydro`) add them.

The four-force is expressed in the comoving frame and boosted into the lab
frame to all orders in :math:`v/c`, :math:`\beta = u/c` and
:math:`\gamma = (1 - \beta^2)^{-1/2}`. The radiation is gray. The flux-mean
opacity is taken to be the Rosseland mean :math:`\kappa_R`, and the energy
(absorption) mean is the Planck mean :math:`\kappa_P`.
:math:`T` is the gas temperature and :math:`a` the radiation constant.
The comoving moments of the lab moments are

.. math::

   E_0 = \gamma^2\left(E_r - \frac{2uF_r}{c^2} + \beta^2 P_r\right), \qquad
   F_0 = \gamma^2\left[(1 + \beta^2)F_r - u(E_r + P_r)\right].


Above :math:`\beta = u/c` and :math:`\gamma = (1 - \beta^2)^{-1/2}`.

This gives the following sources.

.. math::

   S^G_E = \gamma\left[c\kappa_P\left(E_0 - aT^4\right)
         + \frac{u\,\kappa_R F_0}{c}\right].

   S^G_u = \frac{\gamma}{c}\left[\kappa_R F_0
         + \kappa_P\,u\left(E_0 - aT^4\right)\right].

or, with :math:`E_0` and :math:`F_0` expanded:

.. math::

   S^G_E = \gamma^3 c\kappa_P\left(E_r - \frac{2uF_r}{c^2} + \beta^2 P_r\right)
         - \gamma\,c\kappa_P aT^4
         + \gamma^3\frac{u\,\kappa_R}{c}
           \left[(1 + \beta^2)F_r - u(E_r + P_r)\right],

.. math::

   S^G_u = \frac{\gamma^3}{c}\,\kappa_R
           \left[(1 + \beta^2)F_r - u(E_r + P_r)\right]
         + \frac{\gamma^3}{c}\,\kappa_P u
           \left(E_r - \frac{2uF_r}{c^2} + \beta^2 P_r\right)
         - \frac{\gamma}{c}\,\kappa_P u\, aT^4.

Both sources vanish at any comoving equilibrium, :math:`E_0 = aT^4` and
:math:`F_0 = 0`, for any :math:`\kappa_P/\kappa_R`.

Equilibrium limits
^^^^^^^^^^^^^^^^^^

Where the opacity is large the sources are stiff, and the radiation relaxes
to the gas. The energy source drives the comoving radiation energy density
:math:`E_0` to :math:`aT^4`, and the momentum source drives the flux to

.. math::

   F_r \to u\,(E_r + P_r)
          - \frac{c}{3\kappa_R\rho}\frac{\partial E_r}{\partial r},

the advection of trapped radiation with the gas plus Fick diffusion. The
``m1_sipg`` model gives this diffusion limit a dedicated operator
(:doc:`radiation_numerics`).

Opacities
---------

.. todo::

   Eventually move these to a dedicated page under microphysics models.

:math:`\kappa_P` and :math:`\kappa_R` (in cm\ :sup:`2`/g) come from the
opacity model, ``opacity.type``. Three models are available:

* ``constant``: fixed :math:`\kappa_P` and :math:`\kappa_R` (``kP``, ``kR``).
  This model is for test problems.
* ``powerlaw``: :math:`\kappa = k\,\rho^{a}\,T^{b} + \kappa_0` for each mean,
  with the coefficients ``kP`` and ``kR``, the shared exponents
  :math:`a` (``rho_exp``) and :math:`b` (``t_exp``), and the offsets
  ``kP_offset`` and ``kR_offset``.
* ``tabular``: Planck and Rosseland means from an HDF5 table (``filename``)
  on the axes :math:`\log T` and :math:`\log R`, with
  :math:`R = \rho/T_6^3` and :math:`T_6 = T/10^6\,\mathrm{K}`, and on the
  hydrogen and metal mass fractions :math:`X` and :math:`Z`. The
  interpolation is bicubic in :math:`(\log T, \log R)`, with monotone
  (PCHIP) slopes, and bilinear in :math:`X` and :math:`Z`. Queries outside
  the table use the value at its edge.

  ``base_metallicity`` sets the largest metallicity of the table lookup.
  The table is then evaluated at :math:`(X,\, \min(Z, Z_{\rm base}))`, and
  the metals above :math:`Z_{\rm base}` are counted as helium. The floors
  use the true :math:`Z`. Unset, the lookup uses :math:`Z`.

  For example, a table with a fixed metal mixture (such as a solar-scaled
  one) gives more iron-group metals at a larger :math:`Z`. In a supernova
  core most of the metals are carbon and oxygen, and the
  iron-group content stays at about its initial value. With
  ``base_metallicity`` set to the initial metallicity of the star, the core
  does not get the opacity of a metal-rich mixture that it does not have.

The ``powerlaw`` and ``tabular`` models apply an opacity floor
(``opacity.floors``) with a smooth maximum, so that the opacity and its
temperature derivative stay continuous. The default ``core_envelope`` floor
is linear in the metallicity :math:`Z`. It is ``env_rosseland`` and
``env_planck`` at the solar value :math:`Z = 0.02`, and ``core_rosseland``
and ``core_planck`` at :math:`Z = 1`. The ``constant`` floor uses one value
for each mean.

.. _1984: https://doi.org/10.1016/0022-4073(84)90112-2
