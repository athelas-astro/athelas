
Lagrangian Hydrodynamics Equations
==================================

The one-dimensional Lagrangian equations of compressible hydrodynamics
are written in terms of the specific volume :math:`\tau = 1/\rho`,
the velocity :math:`u`, and the specific total energy :math:`E`.

The governing equations are

.. math::

   \begin{aligned}
   \frac{\partial \tau}{\partial t}
   - \frac{\partial}{\partial m}(r^\nu u) &= 0, \\[8pt]
   \frac{\partial u}{\partial t}
   + \frac{\partial}{\partial m}(r^\nu P)
   &= S^\nu_u + S^\Phi_u + S^G_u, \\[8pt]
   \frac{\partial E}{\partial t}
   + \frac{\partial}{\partial m}(r^\nu P u)
   &= S^\Phi_E + S^G_E + S^H_E.
   \end{aligned}

In vector form, with :math:`\mathbf{U} = (\tau, u, E)^T`,

.. math::

   \frac{\partial \mathbf{U}}{\partial t}
   + \frac{\partial}{\partial m}\left(r^\nu F(\mathbf{U})\right)
   = S^\nu + S^\Phi + S^G + S^H,
   \qquad
   F(\mathbf{U}) = \begin{pmatrix} -u \\ P \\ P u \end{pmatrix}.

The right-hand side has four source vectors:

* :math:`S^\nu`, the geometric source (see `Geometric source`_),
* :math:`S^\Phi`, the gravitational source (see :doc:`gravity`),
* :math:`S^G`, the radiation-matter source: the momentum and energy that the
  gas exchanges with the radiation (see :doc:`radiation`),
* :math:`S^H`, the heating source: energy deposited in the gas by radioactive
  decay of nickel and cobalt, and by the thermal engine (see :doc:`engines`).

Here :math:`m` is the Lagrangian mass coordinate, :math:`r` is the
spatial coordinate, and :math:`\nu` is the geometric parameter:

.. math::

   \nu =
   \begin{cases}
   0 & \text{Cartesian geometry},\\
   1 & \text{Cylindrical geometry},\\
   2 & \text{Spherical geometry}.
   \end{cases}

.. note::
   ``Athelas`` does not currently support Cylindrical symmetry, but it is
   an easy lift.

The Lagrangian mass coordinate is defined by

.. math::

   dm = \rho r^\nu dr.

The corresponding kinematic relations are

.. math::

   \frac{\partial r}{\partial t} = u,
   \qquad
   \frac{\partial r}{\partial m} = r^{-\nu}\tau.

The specific total energy is defined as

.. math::

   E = e + \frac{u^2}{2},

where :math:`e` is the specific internal energy.

The system is closed by an equation of state

.. math::

   P = P(\tau,e, ..).

.. todo::
   Write up the equation of state models.

Geometric source
----------------

The momentum equation is expressed in conservative form, with the
geometric contribution appearing explicitly as a source term. The flux
:math:`r^\nu P` gives

.. math::

   \frac{\partial}{\partial m}(r^\nu P)
   = r^\nu\frac{\partial P}{\partial m}
   + \nu r^{\nu-1}P\frac{\partial r}{\partial m},

and the geometric source balances the second term, so the net force is the
pressure gradient :math:`-r^\nu\,\partial P/\partial m`:

.. math::

   S^\nu =
   \begin{pmatrix} 0 \\ S^\nu_u \\ 0 \end{pmatrix},
   \qquad
   S^\nu_u = \nu r^{\nu-1}P\frac{\partial r}{\partial m}
           = \frac{\nu P\tau}{r},

with :math:`\partial r/\partial m = r^{-\nu}\tau` in the last step.

The geometric source acts only on tensorial quantities: the momenta.
The radiation flux is also a momentum, and
it has its own geometric source (see :doc:`radiation`).

For Cartesian geometry (:math:`\nu=0`), the geometric source vanishes.
For spherical geometry (:math:`\nu=2`), it becomes

.. math::

   S^\nu_u = 2rP\frac{\partial r}{\partial m} = \frac{2P\tau}{r}.

.. note::

   We have omitted factors of :math:`4\pi` in the spherical enclosed mass,
   for example. This omission is mirrored in most of the ``Athelas``
   internals as well.
