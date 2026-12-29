Radiation Discretization
========================

Recall that the radiation moment equations (:doc:`radiation`) evolve the
specific moments :math:`\mathbf{U}_r = (\tau E_r, \tau F_r)^T`. In the
reference form of :doc:`hydro_numerics`, with :math:`A = r^\nu` and the mass
measure :math:`\mu`, they read

.. math::
   :label: rad_eta

   \mu\,\partial_t \mathbf{U}_r + \partial_\eta \left( A\,\mathcal{F} \right)
   = \mu\,S^\nu_r - \mu\,S^G_r,
   \qquad
   \mathcal{F} = \begin{pmatrix} F_r - u E_r \\ c^2 P_r - u F_r \end{pmatrix},

with the volumetric lab-frame moments :math:`E_r`, :math:`F_r`, and
:math:`P_r`, the geometric source :math:`S^\nu_r = (0, S^\nu_F)^T`, and the
radiation-matter source :math:`S^G_r = (S^G_E, c^2 S^G_u)^T`.

We use the DG method of :doc:`hydro_numerics`, with the same elements,
Lagrange basis, Gauss-Legendre nodes, and diagonal mass matrix. This page
first gives the DG form of the M1 model and shows why that form fails in the
optically thick limit. It then gives the M1-SIPG model that ``Athelas`` uses
in production, and its discretization.

The DG form of the M1 model
---------------------------

The radiation moves with the mesh, so the fluxes are evaluated relative to
the mesh velocity :math:`u^*`:

.. math::
   :label: rad_mesh_flux

   \mathcal{F}^* = \begin{pmatrix} F_r - u^* E_r \\ c^2 P_r - u^* F_r
   \end{pmatrix}.

At a face, :math:`u^*` is the contact velocity of the hydrodynamic Riemann
solver, the velocity with which the face moves (:doc:`hydro_numerics`). At a
node, :math:`u^*` is the nodal fluid velocity, because the nodes sit at fixed
mass and move with the fluid.

The implicit solve evaluates :math:`u^*` at the Newton iterate. At a node it
is the velocity of the iterate. At an interior face it is the contact
velocity of the Riemann solver with the traces of the iterate,

.. math::
   :label: rad_frame_velocity

   u^* = \frac{Z_L u_L + Z_R u_R - (p_R - p_L)}{Z_L + Z_R}.

The gas pressure of a trace comes from the EOS at the trace density and
specific internal energy. The Lagrangian impedances :math:`Z_L` and
:math:`Z_R` are lagged: the outer iteration refreshes them
(:doc:`nonlinear_solver`). Thus the converged stage uses the contact velocity
of its own solution. A physical face uses the contact velocity of the
boundary condition at the last refresh.

The specific internal energy of a face trace is extrapolated from the nodes.
In a Newton iterate it can be below the EOS minimum at a face while every
node is admissible. Such a trace uses the gas pressure of the last refresh.
The residual and the Jacobian use the same rule.

The geometric source takes the same shape as for the hydrodynamics,

.. math::
   :label: rad_geom_eta

   \mu\,S^\nu_F = \frac{\nu c^2 P_r^\perp\,\mu\tau}{r}
   = c^2 P_r^\perp\,\partial_\eta A.

The weak form and its reduction to nodal equations follow
:doc:`hydro_numerics` term by term. On the element :math:`\mathcal{K}_i`, the
nodal values evolve as

.. math::
   :label: rad_semi_discrete

   \begin{aligned}
   \frac{d\mathbf{U}_{r,p}}{dt}
   = \frac{1}{\omega_p\,\mu_p} \Bigg[\,
     &\sum_{q=1}^{k+1} \omega_q\,A_q\,\mathcal{F}^*_q\,
       \partial_\eta \ell_p(\eta_q) \\
     &- A_{i+1/2}\,\widehat{\mathcal{F}}_{i+1/2}\,
        \ell_p\!\left(\tfrac{1}{2}\right)
     + A_{i-1/2}\,\widehat{\mathcal{F}}_{i-1/2}\,
        \ell_p\!\left(-\tfrac{1}{2}\right) \\
     &+ \begin{pmatrix} 0 \\
        c^2 P^\perp_{r,p}\,\langle \partial_\eta A, \ell_p \rangle_\mathcal{K}
        \end{pmatrix}
     \Bigg]
   - S^G_{r,p}.
   \end{aligned}

The geometric source uses the weak operator of Equation :eq:`geom_weak` of
:doc:`hydro_numerics`. For a uniform isotropic field,
:math:`P_r = P_r^\perp = E_r/3`, and the source cancels the volume and face
terms of :math:`c^2 P_r` exactly, as for a uniform gas pressure. The
radiation-matter source is evaluated at the nodes. In the implicit
discretization it is part of the same nonlinear solve as the transport
(:doc:`nonlinear_solver`).

The numerical flux
------------------

We use a local Lax-Friedrichs (LLF) flux on the volumetric face
values :math:`U = (E_r, F_r)`:

.. math::
   :label: rad_llf

   \widehat{\mathcal{F}} = \{\mathcal{F}^*\} + \frac{\alpha}{2}\,[\![U]\!],
   \qquad
   \{X\} = \frac{X_L + X_R}{2},
   \qquad
   [\![X]\!] = X_L - X_R.

The speed :math:`\alpha` is the largest :math:`|\lambda - u^*|` of the two
face states. The eigenvalues of the M1 flux Jacobian have a closed form for
the Levermore closure. With the signed reduced flux :math:`r = F_r/(cE_r)`
and :math:`s = \sqrt{4 - 3r^2}`,

.. math::
   :label: rad_eigenvalues

   \lambda_\pm = c\,\frac{r \pm \frac{2}{\sqrt3}(s - 1)}{s}.

This form has no cancellation as :math:`|r| \to 1`, where the two
eigenvalues meet at :math:`c\,\mathrm{sgn}(r)`.

The thick limit
---------------

Where :math:`\sigma = \kappa_R\rho` is large, the stiff momentum source
drives the flux to :math:`F_r \to u(E_r + P_r) - D\,\partial_r E_r`, with
:math:`D = c/(3\sigma)` (:doc:`radiation`). The energy equation then becomes
a diffusion equation. In a supernova envelope the mean free path is many
orders of magnitude smaller than any practical element, so the scheme must
give the correct diffusion on a mesh that does not resolve the mean free
path. A scheme with this property is *asymptotic preserving* (AP)
(Jin `1999`_). The measure of resolution is the element optical depth

.. math::
   :label: rad_tau_h

   \tau_h = \frac{\sigma\,h}{k+1},

with :math:`h` the element width.

The DG form of the M1 model is not AP. The stiff relaxation gives the
correct diffusive flux, but the jump term of the LLF energy flux,
:math:`\frac{\alpha}{2}[\![E_r]\!]`, adds dissipation at the radiation wave
speed, and :math:`\alpha \to c/\sqrt3` in the thick limit. At :math:`k = 0`
the jump is :math:`O(h\,\partial_r E_r)`, so the jump term is a numerical
diffusivity :math:`\alpha h/2`, with

.. math::
   :label: rad_numerical_diffusion

   \frac{D_\mathrm{num}}{D} = \frac{\sqrt3}{2}\,\tau_h.

On an unresolved mesh the numerical diffusion is larger than the physical
diffusion. At :math:`k \ge 1` the jump is smaller for a smooth solution, but
the jump term still acts with the speed :math:`c`, which is larger than the
diffusive scale :math:`D/h` by a factor of order :math:`\tau_h`. The scheme
approximates diffusion well only where the mean free path is resolved.

The explicit discretization can scale :math:`\alpha` by
:math:`1/(1 + C\tau_f)` (``radiation.llf_damping_coefficient``), with
:math:`\tau_f` the face average of the element optical depths
:math:`\sigma h`. This removes the excess diffusion but also removes the
damping of the grid-scale mode, and no value of :math:`C` does both well.
The M1-SIPG model (below) separates the two roles: the diffusion limit gets an
operator whose dissipation scales with :math:`D`, and the M1 dissipation
remains where the radiation is not diffusive.

The M1-SIPG model
-----------------

Inspired by issues retaining the asymptotic limit, ``Athelas`` implements
a modification of the M1 fluxes: blend the M1 transport fluxes with an
asymptotic diffusion flux in the thick limit. This leads to the
scheme outlined below.

The ``m1_sipg`` model keeps the M1 flux equation unchanged. The stiff
relaxation in that equation still gives the correct flux and the correct
momentum exchange with the gas. Only the energy equation changes.

We split the energy flux relative to the mesh into an equilibrium part and
the comoving flux,

.. math::
   :label: rad_flux_split

   G_\mathrm{eq} = (u - u^*)E_r + P_r u,
   \qquad
   F_0 = F_r - (E_r + P_r)u.

:math:`G_\mathrm{eq}` is the advection and pressure work of radiation that is
trapped in the gas. :math:`F_0` is the part that the stiff relaxation turns
into diffusion, :math:`F_0 \to -D\,\partial_r E_r`. With a thick weight
:math:`\theta \in [0, 1]` and the reduced diffusivity
:math:`D_\theta = \theta D`, the M1-SIPG energy flux is

.. math::
   :label: rad_hybrid_flux

   G = G_\mathrm{eq} + (1 - \theta)F_0 - D_\theta\,\partial_r E_r.

At :math:`\theta = 0` this is the M1 flux. At :math:`\theta = 1` the energy
transport is :math:`G_\mathrm{eq}` plus diffusion. Where the relaxation
holds, :math:`(1-\theta)F_0 - \theta D\,\partial_r E_r = -D\,\partial_r E_r`
for every :math:`\theta`, so the diffusion is not counted twice.

The thick weight of the element :math:`\mathcal{K}_i` comes from its optical
depth :math:`\tau_h` (Equation :eq:`rad_tau_h`), with :math:`\sigma` the
quadrature-weighted harmonic mean of :math:`\kappa_R\rho` over the nodes:

.. math::
   :label: rad_theta

   \theta_i = \frac{\tau_h^m}{1 + \tau_h^m}, \qquad m \ge 2

(``radiation.sipg.thick_exponent``, usually 2). The weight goes to 0 in
transparent elements and to 1 in opaque elements. The exponent
:math:`m \ge 2` makes :math:`D_\theta` go to zero as :math:`\sigma \to 0`,
because :math:`\theta \sim \tau_h^m` and :math:`D \sim 1/\sigma`. The face
weight :math:`\theta_{i+1/2}` uses the harmonic mean of the two elements'
:math:`\tau_h`, so one thin neighbor is enough to make the face M1.

The M1-SIPG energy equation
---------------------------

On the element :math:`\mathcal{K}_i`, the energy equation of the M1-SIPG
model is

.. math::
   :label: rad_hybrid_semi_discrete

   \begin{aligned}
   \frac{d(\tau E_r)_p}{dt}
   = \frac{1}{\omega_p\,\mu_p} \Bigg[\,
     &\sum_{q=1}^{k+1} \omega_q\,A_q\,
       \left[G_\mathrm{eq} + (1 - \theta_i)F_0\right]_q\,
       \partial_\eta \ell_p(\eta_q) \\
     &- A_{i+1/2}\,\widehat{G}_{i+1/2}\,\ell_p\!\left(\tfrac{1}{2}\right)
     + A_{i-1/2}\,\widehat{G}_{i-1/2}\,\ell_p\!\left(-\tfrac{1}{2}\right)
     - a_h(E_r, \ell_p)
     \Bigg]
   - S^G_{E,p}.
   \end{aligned}

It has the form of the energy row of Equation :eq:`rad_semi_discrete`, with
two changes. The volume and face fluxes carry only
:math:`G_\mathrm{eq} + (1-\theta)F_0`, and the diffusion enters through the
SIPG bilinear form :math:`a_h` of the next section. The face flux is

.. math::
   :label: rad_hybrid_face_flux

   \widehat{G} = \{G_\mathrm{eq}\} + (1 - \theta_{i+1/2})\{F_0\}
   + \frac{1}{2}\left[(1 - \theta_{i+1/2})\,\alpha
   + \theta_{i+1/2}\,a_\mathrm{eq}\right][\![E_r]\!].

Each branch has its own dissipation. The M1 branch uses the LLF speed
:math:`\alpha`. The equilibrium branch uses the characteristic speed of
:math:`G_\mathrm{eq}` at :math:`\chi = 1/3`,

.. math::
   :label: rad_a_eq

   a_\mathrm{eq} = \min\left(\alpha,\;
   \left|(u_f - u^*) + u_f/3\right|\right),
   \qquad u_f = \frac{u_L + u_R}{2}.

The :math:`u_f/3` part is needed: without it, :math:`k = 1` converges at
first order on a moving, thick mesh. It makes
the :math:`k = 0` dissipation depend on the frame.

The absolute value has a kink where its argument changes sign. With the mesh
velocity of the iterate, the argument changes sign where the flow reverses,
and the kink limits the time order of IMEX integrators above second order. At
an interior face the solver therefore uses :math:`\sqrt{x^2 + s^2}` in place of
:math:`|x|`, with :math:`s` equal to :math:`10^{-3}` times the larger gas sound
speed of the two traces. This adds at most the dissipation
:math:`s\,[\![E_r]\!]/2`.

The SIPG operator
-----------------

The term :math:`a_h(E_r, \ell_p)` is the symmetric interior penalty Galerkin
(SIPG) discretization of the diffusion term
:math:`-\partial_r(A\,D_\theta\,\partial_r E_r)`. With the physical gradient
:math:`\partial_r = J^{-1}\partial_\eta` and :math:`J = \mu\tau/A`
(:doc:`hydro_numerics`),

.. math::
   :label: rad_sipg

   \begin{aligned}
   a_h(E, \phi) = {}&\sum_i
     \langle A\,D_\theta\,J^{-1}\,\partial_\eta E,\;
     \partial_\eta \phi \rangle_{\mathcal{K}_i} \\
   &- \sum_{i+1/2} A_{i+1/2}\Big(
     \{D_\theta\,\partial_r E\}\,[\![\phi]\!]
     + \{D_\theta\,\partial_r \phi\}\,[\![E]\!]
     - \gamma_{i+1/2}\,[\![E]\!]\,[\![\phi]\!]\Big).
   \end{aligned}

The first sum is over the elements, with the quadrature of the other volume
terms. The second sum is over the interior faces. Its three terms are the
consistency, the symmetry, and the penalty terms. :math:`E` is the
volumetric energy, built at each node as :math:`(\tau E_r)_q/\tau_q` and then
interpolated, so a uniform :math:`E_r` has zero gradient and zero jump, and
:math:`a_h` is exactly zero on it. The form is symmetric in :math:`E` and
:math:`\phi`. Because :math:`\sum_p \ell_p = 1`,
:math:`\sum_p a_h(E, \ell_p) = 0`: the diffusion changes the cell average of
the energy only through the face fluxes, and conserves the total. There are
no face terms at the physical boundaries. This is the homogeneous Neumann
closure for the diffusion part, and the boundary conditions of the M1 part
supply the boundary transport.

In the volume, :math:`D_{\theta,q} = \theta_i D_q`, with :math:`D` at each
node. On each side of a face, :math:`D_{\theta,L} = \theta_{i+1/2} D_L` and
:math:`D_{\theta,R} = \theta_{i+1/2} D_R`, with :math:`D` at that side's face
value. The face average is weighted by resistance,

.. math::
   :label: rad_face_average

   \{D_\theta\,\partial_r E\}
   = w_L\,D_{\theta,L}\,(\partial_r E)_L + w_R\,D_{\theta,R}\,(\partial_r E)_R,
   \qquad
   w_L = \frac{\delta_R}{\delta_L + \delta_R},
   \quad
   w_R = \frac{\delta_L}{\delta_L + \delta_R},

with :math:`\delta = D_\theta/h`. The side with the smaller conductance per
length thus controls the average. The penalty is

.. math::
   :label: rad_penalty

   \gamma_{i+1/2} = C_\mathrm{pen}\,(k+1)^2\,
   \frac{2\,D_{\theta,L}\,D_{\theta,R}}{h_L D_{\theta,R} + h_R D_{\theta,L}},

the series conductance of the two half elements, scaled by
:math:`C_\mathrm{pen}` (``radiation.sipg.penalty``, usually 1) and the usual
:math:`(k+1)^2`. At :math:`k \ge 1` the penalty controls only the jumps.

The coefficients depend only on the density and the frozen Rosseland mean.
For frozen coefficients, :math:`a_h` is linear in :math:`E_r`.

.. admonition:: Remark

   At :math:`k = 0` the basis is constant, so
   :math:`\partial_\eta \ell_1 = 0`, and the volume, consistency, and symmetry
   terms of Equation :eq:`rad_sipg` vanish. Only the penalty remains, and
   with :math:`C_\mathrm{pen} = 1` the diffusive flux through the face
   :math:`i+1/2` is

   .. math::

      A_{i+1/2}\,
      \frac{2\,D_{\theta,L}\,D_{\theta,R}}{h_L D_{\theta,R} + h_R D_{\theta,L}}
      \left(E_{r,i} - E_{r,i+1}\right).

   This is the two-point finite volume diffusion flux, with the harmonic
   face conductance. In planar geometry it gives the exact steady flux for a
   piecewise constant diffusivity on a nonuniform mesh. The SIPG operator is
   thus a high-order extension of the standard finite volume radiation
   diffusion stencil. It also explains the choice of the series conductance
   in the penalty: a penalty of the usual form
   :math:`\max(D_{\theta,L}/h_L, D_{\theta,R}/h_R)` would set the wrong
   diffusivity at :math:`k = 0`.

Flux limiter
------------

Where :math:`\theta` is near one, the SIPG operator sets :math:`E_r`, and the
flux moment relaxes to Fick's law. This exceeds free streaming where
:math:`E_r` changes on a length shorter than a mean free path: in cells with an
optical depth near one, and at unresolved fronts in thick cells. In thin cells
the limiter goes to zero with :math:`\theta`, and the M1 equations keep the
flux causal. The limiter
(``radiation.sipg.flux_limiter``, usually on, ``m1_sipg`` only) replaces the
Rosseland extinction :math:`\sigma = \kappa_R\rho` in the radiation-matter
source with the Larsen (:math:`n = 2`) extinction

.. math::
   :label: rad_larsen

   \sigma_\text{eff} = \sqrt{\sigma^2 + L^2},
   \qquad L = \frac{\theta\,|\partial_r E_r|}{3E_r}.

At :math:`\theta = 1` this gives

.. math::

   F_r = -\frac{c\,\partial_r E_r}
   {\sqrt{(3\kappa_R\rho)^2 + (|\partial_r E_r|/E_r)^2}},
   \qquad |F_r| \le cE_r.

For :math:`R = |\partial_r E_r|/(\sigma E_r)`, the diffusion coefficient is
smaller than the Fick value by the fraction :math:`R^2/18` at small
:math:`R`. Thus the limiter does not change resolved diffusive flow to first
order in :math:`R`, and it acts only where :math:`E_r` changes on a length
near a mean free path.

The solver evaluates :math:`\sigma_\text{eff}` at each node from the frozen
Rosseland extinction :math:`\sigma` of the node. :math:`L` is constant in a
cell. Thus :math:`\sigma_\text{eff} \ge L` at every node, also where the
opacity changes steeply in a cell. :math:`L = \theta\,G/(3\bar E)`, where
:math:`\bar E` is the volume average of the radiation energy of the cell, and
:math:`G` is a smooth form of the larger one-sided difference of the volume
averages:

.. math::

   G = \left(g_L^4 + g_R^4 + s^4\right)^{1/4} - s,
   \qquad g_{L,R} = \frac{\Delta \bar E}{\Delta r_V},
   \qquad s = 10^{-3}\,\frac{\bar E}{\Delta r}.

:math:`\Delta r_V` is the distance between the volume centroids of the two
cells. For a linear profile, the volume average is the value at the volume
centroid, so each difference is exact for a linear profile. In planar
geometry the centroid is the midpoint of the cell.

:math:`G` is at least the larger one-sided difference less :math:`s`, and at
most :math:`2^{1/4}` times it. At a front one cell wide, :math:`G` is the
full jump. A central difference gives about half of it, and the flux at the
front nodes then comes near :math:`|F_r| = cE_r`. Where :math:`\bar E` is
constant, :math:`G = 0`.

:math:`G` is a smooth function of the volume averages of the cell and its
two neighbors. :math:`\sigma` is frozen in the implicit solve. Thus the
limiter is part of the residual and the Jacobian of the implicit solve, and
it couples only neighbor cells. It is not lagged data, and the time
integration keeps its order.

The SIPG coefficients and :math:`\theta` keep the true Rosseland mean. Thus the
limiter bounds the flux moment and the radiation force, and the energy
transport sees it only through the M1 part :math:`(1-\theta)F_0`.

.. _1999: https://doi.org/10.1137/S1064827598334599
