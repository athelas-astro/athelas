
Discontinuous Galerkin Lagrangian Hydrodynamics
=================================================

Recall that the one-dimensional Lagrangian equations of compressible
hydrodynamics can be written as

.. math::
   :label: leuler

   \partial_t \mathbf{U} + \partial_m \left( r^\nu F(\mathbf{U}) \right)
   = S^\nu + S^\Phi + S^G + S^H.

In the above, :math:`r^\nu` is the coordinate metric term,
:math:`\mathbf{U} = (\tau, u, E)^T`, source terms
:math:`S^\nu`, :math:`S^\Phi`, :math:`S^G`, :math:`S^H`, and
flux vector :math:`F(\mathbf{U}) = \left( -u, P, P u \right)^T`.

In ``Athelas`` we employ a Runge Kutta discontinuous Galerkin (RKDG) method to
solve Equation :eq:`leuler`. To begin, let the computational domain
:math:`\mathcal{D}` be divided into a union of elements
:math:`\mathcal{K}_i=[m_{i-1/2}, m_{i+1/2}]`. There are a number of good
resources on RKDG methods: `Cockburn & Shu 2001`_ is a good start.

We define, on each element, a local approximation space :math:`\mathbb{V}^k`
consisting of functions :math:`\psi` of degree :math:`k`. These functions are
element-local and may be discontinuous across interfaces. In ``Athelas`` we use
the Lagrange interpolating polynomials

.. math::
   :label: lagrange

   \ell_p(\eta)
   = \prod_{\substack{q=1\\q\neq p}}^{k+1} \frac{\eta - \eta_q}{\eta_p - \eta_q}

with :math:`\eta \in [-\frac{1}{2}, \frac{1}{2}]` denoting the element
local reference coordinates.
Note that the Lagrange polynomials have the quality
:math:`\ell_p(\eta_q) = \delta_{pq}` for Kronecker delta :math:`\delta_{pq}`.

The nodes :math:`\eta_q` are the :math:`k+1` Gauss-Legendre points on
:math:`[-\frac{1}{2}, \frac{1}{2}]`, with weights :math:`\omega_q` that sum to
one. The same points are the quadrature nodes of every element integral, so
the solution and the quadrature are collocated. Gauss-Legendre quadrature on
:math:`k+1` points is exact for polynomials of degree :math:`2k+1`. The nodes
are interior to the element, so the face values are found by evaluation of
:math:`\ell_q` at :math:`\eta = \pm\frac{1}{2}`.

The mass measure
----------------

Before we proceed, we seek a relationship between the geometry of an element
:math:`(r^\nu)`, the coordinates :math:`(r, m, \eta)`, and the density
:math:`\rho`.

Let :math:`A = r^\nu` and let :math:`J = \partial_\eta r` be the Jacobian of
the map from the reference coordinate to the radius. Because
:math:`dm = \rho\,r^\nu\,dr`, the mass per unit :math:`\eta` is

.. math::
   :label: mass_measure

   \mu(\eta) = \partial_\eta m = \rho\,A\,J.

Each point of fixed :math:`\eta` moves with the fluid and keeps its mass, so
:math:`\partial_t \mu = 0`.
With :math:`\tau = 1/\rho`, Equation
:eq:`mass_measure` gives the identity

.. math::
   :label: mu_tau

   A\,J = \mu\,\tau.

The left side is the current volume per unit :math:`\eta`. The right side
holds only the fixed measure and the evolved specific volume, so the
identity gives the element Jacobians, volumes, and radial coordinates from
the solution. The element volume is
:math:`\int_{-1/2}^{1/2} \mu\,\tau\,d\eta`, and the node radii follow from the
partial integrals of :math:`\mu\tau`.

``Athelas`` uses this identity to keep the mesh consistent with the evolved
specific volume (:ref:`hydro-gcl`).

.. note::

   These considerations are unique to Lagrangian DG -- Eulerian methods,
   which do not need to update a mesh, are simpler in this regard.

The reference form
------------------

Before we write down the DG method, notice that, with
:math:`\partial_m = \mu^{-1}\partial_\eta`, we may write Equation
:eq:`leuler` as

.. math::
   :label: leuler_eta

   \mu\,\partial_t \mathbf{U} + \partial_\eta \left( A\,F(\mathbf{U}) \right)
   = \mu S,

where :math:`\mu` is the reference mass measure of Equation
:eq:`mass_measure` and :math:`S = S^\nu + S^\Phi + S^G + S^H`. This is the
form of the equations that we will primarily use.

The weak form
-------------

We are now equipped to write down the DG method.
We first approximate the solution to :math:`\mathbf{U}` on each
element as :math:`\mathbf{U}_h` given by a basis expansion of functions in
:math:`\mathbb{V}^k`:

.. math::
   :label: u_H

   \mathbf{U}_h(\eta, t) = \sum_{q=1}^{k + 1}\mathbf{U}_{q}(t) \ell_{q}(\eta).

On an element :math:`\mathcal{K}`, let

.. math::
   :label: inner_product

   \langle f, g \rangle_\mathcal{K} = \int_{-1/2}^{1/2} f\,g\,d\eta

denote the inner product in the reference coordinate.

We are now ready to state the DG formulation used in ``Athelas``. We seek
:math:`\mathbf{U}_h \in \mathbb{V}^k` such that, for every element
:math:`\mathcal{K}` and every :math:`\psi \in \mathbb{V}^k`,

.. math::
   :label: weak_form

   \langle \mu\,\partial_t \mathbf{U}_h, \psi \rangle_\mathcal{K}
   - \langle A\,F(\mathbf{U}_h), \partial_\eta \psi \rangle_\mathcal{K}
   + \Big[ A\,\widehat{F}\,\psi \Big]_{-1/2}^{1/2}
   = \langle \mu\,S, \psi \rangle_\mathcal{K}.

Equation :eq:`weak_form` follows from multiplication of Equation
:eq:`leuler_eta` by :math:`\psi`, integration over the element, and
integration by parts of the flux term. The solution is discontinuous at the
faces, so the face term uses a numerical flux,
:math:`\widehat{F} = (-u^*, P^*, P^* u^*)^T`, with the contact velocity
:math:`u^*` and pressure :math:`P^*` from a Riemann solver for the Lagrangian
equations.

The test functions :math:`\psi` come from the same space :math:`\mathbb{V}^k`
as the solution :math:`\mathbf{U}_h`. A method with this property is a
*Galerkin* method. A method whose test space is different from the solution
space is a *Petrov-Galerkin* method.

We proceed by identifying the test functions :math:`\psi` with our
DG basis functions :math:`\ell_p`. We evaluate each inner product with
the Gauss-Legendre quadrature on the nodes :math:`\eta_q`. Because the
solution and the quadrature are collocated, the Kronecker delta property
of the Lagrange basis collapses many of the integrals in
Equation :eq:`weak_form`. For example, with the expansion :eq:`u_H`, the time
derivative term becomes

.. math::
   :label: mass_term

   \begin{aligned}
   \langle \mu\,\partial_t \mathbf{U}_h, \ell_p \rangle_\mathcal{K}
   &= \int_{-1/2}^{1/2} \mu(\eta)
      \sum_{j=1}^{k+1} \frac{d\mathbf{U}_j}{dt}\,\ell_j(\eta)\,\ell_p(\eta)\,
      d\eta \\
   &\approx \sum_{q=1}^{k+1} \omega_q\,\mu_q
      \sum_{j=1}^{k+1} \frac{d\mathbf{U}_j}{dt}\,
      \ell_j(\eta_q)\,\ell_p(\eta_q) \\
   &= \sum_{q=1}^{k+1} \omega_q\,\mu_q\,\frac{d\mathbf{U}_q}{dt}\,
      \delta_{pq} \\
   &= \omega_p\,\mu_p\,\frac{d\mathbf{U}_p}{dt}.
   \end{aligned}

The second line is the quadrature, with :math:`\mu_q = \mu(\eta_q)`. The
third line uses :math:`\ell_j(\eta_q) = \delta_{jq}` and
:math:`\ell_p(\eta_q) = \delta_{pq}`. This is the time derivative of the
:math:`p`-th component of the basis expansion. For a nodal basis, as we have
adopted with our basis :math:`\ell_p`, this corresponds to the solution at
a element local quadrature point!

The product :math:`\ell_j\ell_p` has
degree :math:`2k`, so the quadrature is exact where :math:`\mu` is constant
or linear in the element. The mass matrix

.. math::
   :label: mass_matrix

   M_{pj} = \langle \mu\,\ell_j, \ell_p \rangle_\mathcal{K}
   \approx \omega_p\,\mu_p\,\delta_{pj}

is thus diagonal, and it is fixed in time because :math:`\mu` is fixed.

Doing the same for the rest of the terms in Equation :eq:`weak_form`,
noting that the volume integral containing the flux does not collapse,
we reach a set of evolution equations for the nodal values on the element
:math:`\mathcal{K}_i`:

.. math::
   :label: semi_discrete

   \begin{aligned}
   \frac{d\mathbf{U}_p}{dt}
   = \frac{1}{\omega_p\,\mu_p} \Bigg[\,
     &\sum_{q=1}^{k+1} \omega_q\,A_q\,F(\mathbf{U}_q)\,
       \partial_\eta \ell_p(\eta_q) \\
     &- A_{i+1/2}\,\widehat{F}_{i+1/2}\,\ell_p\!\left(\tfrac{1}{2}\right)
     + A_{i-1/2}\,\widehat{F}_{i-1/2}\,\ell_p\!\left(-\tfrac{1}{2}\right)
     \Bigg]
   + S_p.
   \end{aligned}

The first term is the volume integral of the flux.
The flux is evaluated at the nodes, :math:`F(\mathbf{U}_q)`.
This term describes *intra-cell fluxes*.
The second and third terms are the face fluxes, with
:math:`A_{i\pm1/2} = r_{i\pm1/2}^\nu` and the numerical flux
:math:`\widehat{F}_{i\pm1/2}` of each face. These terms, familiar from finite
volume methods, describe *inter-cell fluxes*.
The Gauss-Legendre nodes are interior, so :math:`\ell_p(\pm\frac{1}{2})`
is not zero and every node receives a part of each face flux.
The sources are, in principle, evaluated nodally, but some exceptions exist.
The geometric source uses the weak form of :ref:`hydro-geometric-source`. The gravitational
source applies the same weak pressure operator to a gravitational pressure,
so that a hydrostatic state is in exact balance (:doc:`gravity`).

.. admonition:: Remark

   The semi-discrete form above has a close relation to finite volume
   methods. For :math:`k = 0` there is one node, at :math:`\eta = 0`, with
   :math:`\omega_1 = 1` and :math:`\ell_1 = 1`. Then
   :math:`\partial_\eta \ell_1 = 0`, :math:`\omega_1\mu_1 = \Delta m_i` is the
   mass of the element, and Equation :eq:`semi_discrete` becomes

   .. math::

      \frac{d\mathbf{U}_i}{dt}
      = -\frac{(A\widehat{F})_{i+1/2} - (A\widehat{F})_{i-1/2}}{\Delta m_i}
      + S_i,

   the first-order Godunov scheme in mass coordinates. Whereas higher-order
   finite volume methods reconstructs a polynomial from the neighboring cells,
   DG methods evolve the high-order representation of each element directly.

   For every :math:`k`, the cell average follows a finite volume style
   conservation law. Multiply Equation :eq:`semi_discrete` by
   :math:`\omega_p\mu_p` and sum over :math:`p`. Because
   :math:`\sum_p \ell_p = 1`, the volume term sums to zero and each face term
   sums to the face flux:

   .. math::
      :label: cell_average

      \Delta m_i\,\frac{d\overline{\mathbf{U}}_i}{dt}
      = -(A\widehat{F})_{i+1/2} + (A\widehat{F})_{i-1/2}
      + \sum_{p=1}^{k+1} \omega_p\,\mu_p\,S_p,

   with :math:`\overline{\mathbf{U}}_i` the mass-weighted average of
   :math:`\mathbf{U}_h` on the element. 

   The intra-cell flux (volume term) has no
   finite volume equivalent. It moves the solution between the nodes of an
   element, and so evolves its slope and higher modes, but it does not change
   the element total. Only the inter-cell (face) fluxes move a conserved
   quantity between elements.

   **The cell average is a conserved quantity.** Each face flux leaves one
   element and enters its neighbor with the opposite sign, so in the sum of
   Equation :eq:`cell_average` over all elements the interior faces cancel.
   Without sources, the total over the domain changes only through the
   fluxes at the two physical boundaries. The DG method is thus conservative
   of the cell average in the same sense as a finite volume method.

The numerical flux
------------------

At each interior face, the traces of the two elements define a Riemann
problem. The specific volume and the velocity at the face come from
evaluation of the expansion :eq:`u_H` at :math:`\eta = \pm\frac{1}{2}`, and
the pressure and the sound speed :math:`c_s` come from the equation of state.
The internal energy at the face is the extrapolation of the nodal internal
energy, :math:`e_f = \sum_p \ell_p(\pm\frac{1}{2})\,(E_p - \frac{1}{2}u_p^2)`,
and not :math:`E - \frac{1}{2}u^2` of the face values. Where the kinetic
energy dominates, the latter is a small difference of two extrapolated values
and loses accuracy.
``Athelas`` solves the Riemann problem with an acoustic Godunov solver. With
the Lagrangian impedance :math:`z` on each side, the contact velocity and
pressure are

.. math::
   :label: riemann

   \begin{aligned}
   u^* &= \frac{P_L - P_R + z_L u_L + z_R u_R}{z_L + z_R}, \\[6pt]
   P^* &= \frac{z_R P_L + z_L P_R + z_L z_R\,(u_L - u_R)}{z_L + z_R}.
   \end{aligned}

The acoustic impedance is :math:`z = \rho c_s`. Across a strong shock or a
strong compression, the acoustic impedance can give a negative intermediate
specific volume. ``Athelas`` therefore uses the impedance

.. math::
   :label: impedance

   z = \max\left(\rho c_s,\; \sqrt{\rho\,[P]_+},\; -\rho\,[u]\right),

with :math:`[P]` the pressure on the opposite side minus the pressure on
this side, :math:`[u] = u_R - u_L`, and :math:`[x]_+ = \max(x, 0)`
(Chan et al. `2021`_, method 1). In smooth flow :math:`z = \rho c_s`,
and the solver is the acoustic solver.
For a uniform state, :math:`u^* = u` and :math:`P^* = P`.

All three components of the numerical flux,
:math:`\widehat{F} = (-u^*, P^*, P^* u^*)^T`, use the same :math:`u^*` and
:math:`P^*`. The flux :math:`-A u^*` of the specific volume is the rate at
which the face sweeps volume. The energy flux :math:`P^* u^*` is the work done
at the face. The face itself moves with :math:`u^*`
(:ref:`hydro-gcl`). The radiation uses the same :math:`u^*` as its mesh
velocity at the faces (:doc:`radiation_numerics`).

.. _2021: https://doi.org/10.1016/j.compfluid.2021.105056

.. _hydro-timestep:

The time step
-------------

The time step must keep the cell average of each element admissible
and ensure stability of the explicit solution.
The hydrodynamics time step is

.. math::
   :label: hydro_dt

   \Delta t = \frac{\mathrm{CFL}}{2k + 1}\,
   \min_i \frac{\Delta r_i}{S_i},

with :math:`k` the polynomial degree, :math:`\Delta r_i` the width of
element :math:`i`, and :math:`S_i` its signal speed. The factor
:math:`1/(2k+1)` is the stability limit of the DG method.

The signal speed is the largest of three speeds:

* the sound speed :math:`c_s` at the nodes and at the two faces of
  the element;
* at each face, the Eulerian wave speed :math:`\tau z` on the side of
  element :math:`i`, with the impedance :math:`z` of Equation
  :eq:`impedance` from the trace of element :math:`i`.

With Equation :eq:`impedance`,

.. math::

   \tau z = \max\left(c_s,\; \sqrt{\tau\,[P]_+},\; -[u]\right).

Each term bounds one failure of the update:

* **Acoustic,** :math:`c_s`. A sound wave does not cross the element in
  one step. In smooth flow this term sets the step.
* **Compression,** :math:`-[u]`. The specific volume changes by the
  velocity difference of the faces,
  :math:`\Delta\tau = \Delta t\,(u^*_{i+1/2} - u^*_{i-1/2})/\Delta m_i`.
  If the faces approach at :math:`|[u]|`, the bound
  :math:`\Delta t < \Delta r / |[u]|` keeps the faces from crossing in one
  step.
* **Pressure,** :math:`\sqrt{\tau\,[P]_+}`. A pressure jump accelerates the
  element. The bound keeps the face displacement from this acceleration
  smaller than :math:`\Delta r` in one step. The term is non-zero only on
  the side with the lower pressure.

At a strong shock into cold gas, :math:`c_s` of the cold side is small,
but :math:`|[u]|` and :math:`[P]` are large. The acoustic term alone then
gives a step that can invert the cold element.

With radiation, the sound speed includes the trapped radiation,

.. math::

   c_{\mathrm{eff}}^2 = c_s^2 + \frac{4}{9}\,e_r,

with :math:`e_r` the specific radiation energy, at the nodes and faces.
Above we have assumed fully trapped radiation with an adiabatic indec for
radiation of 4/3.

.. _hydro-gcl:

Mesh motion and the geometric conservation law
----------------------------------------------

On a moving mesh, the volume of each element must agree with its evolved
specific volume. This requirement is the geometric conservation law (GCL).
With the volume coordinate :math:`X`, with :math:`dX = A\,dr` (:math:`X = r`
in planar and :math:`X = r^3/3` in spherical geometry), the volume of
element :math:`\mathcal{K}_i` is :math:`V_i = X_{i+1/2} - X_{i-1/2}`. The faces
move with the fluid, :math:`\partial_t r_{i\pm1/2} = u^*_{i\pm1/2}`, so
:math:`\partial_t X_{i\pm1/2} = A_{i\pm1/2}\,u^*_{i\pm1/2}` and

.. math::
   :label: gcl_mesh

   \frac{dV_i}{dt} = (A u^*)_{i+1/2} - (A u^*)_{i-1/2}.

The specific volume component of Equation :eq:`cell_average` has the flux
:math:`-u` and no source:

.. math::
   :label: gcl_tau

   \Delta m_i\,\frac{d\overline{\tau}_i}{dt}
   = (A u^*)_{i+1/2} - (A u^*)_{i-1/2}.

The element volume is :math:`V_i = \int_{-1/2}^{1/2}\mu\,\tau\,d\eta =
\Delta m_i\,\overline{\tau}_i`, so Equations :eq:`gcl_mesh` and
:eq:`gcl_tau` give the same change of volume. The discrete specific volume
equation and the motion of the faces agree because one :math:`u^*` is both
the flux of :math:`\tau` and the velocity of the face.

``Athelas`` satisfies the GCL by construction. It does not integrate the
face positions separately. It advances only the inner boundary face with
:math:`u^*`. All other faces and nodes come from the cumulative integral

.. math::
   :label: mesh_from_tau

   X(\eta) = X_\mathrm{inner} + \int \mu\,\tau\,d\eta,

which follows from Equation :eq:`mu_tau`, and from inversion of
:math:`X(r)`. The mesh thus cannot drift away from the evolved specific
volume, also not through the errors of the time integrator.

.. _hydro-geometric-source:

The geometric source
--------------------

The geometric source of the momentum equation is :math:`S^\nu_u = \nu P
\tau/r` (:doc:`hydro`). In the reference form it has a simpler shape. Because
:math:`\partial_\eta A = \nu r^{\nu-1}\partial_\eta r = \nu A J/r`, Equation
:eq:`mu_tau` gives

.. math::
   :label: geom_eta

   \mu\,S^\nu_u = \frac{\nu P\,\mu\tau}{r} = \frac{\nu P\,A J}{r}
   = P\,\partial_\eta A.

The momentum equation is then

.. math::
   :label: momentum_eta

   \mu\,\partial_t u + \partial_\eta (A P) - P\,\partial_\eta A = \cdots,

and the flux and the source together leave the force :math:`A\,\partial_\eta
P`. A uniform pressure gives no force.

The discrete form must keep this balance. In the weak form the source is
:math:`\left< P\,\partial_\eta A, \ell_p \right>_\mathcal{K}`. ``Athelas``
takes the nodal pressure :math:`P_p` out of the integral and integrates the
remainder by parts:

.. math::
   :label: geom_weak

   \left< P\,\partial_\eta A, \ell_p \right>_\mathcal{K}
   \approx P_p \left< \partial_\eta A, \ell_p \right>_\mathcal{K}
   = P_p \left( \Big[ A\,\ell_p \Big]_{-1/2}^{1/2}
   - \left< A, \partial_\eta \ell_p \right>_\mathcal{K} \right).

The right side needs :math:`A` only at the nodes and the faces.

For a uniform pressure at rest, :math:`P^* = P`. The flux terms of Equation
:eq:`weak_form` for the momentum, moved to the right side, are

.. math::

   \left< A P, \partial_\eta \ell_p \right>_\mathcal{K}
   - \Big[ A\,P\,\ell_p \Big]_{-1/2}^{1/2}
   = -P \left( \Big[ A\,\ell_p \Big]_{-1/2}^{1/2}
   - \left< A, \partial_\eta \ell_p \right>_\mathcal{K} \right).

This is the negative of Equation :eq:`geom_weak`. Both use the same
quadrature, so the two cancel exactly, for any degree and any placement of
the nodes. A uniform pressure at rest thus stays at rest in spherical
geometry.

.. _Cockburn & Shu 2001: https://doi.org/10.1023/A:1012873910884
