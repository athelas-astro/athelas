.. _Zaghloul: https://iopscience.iop.org/article/10.1088/0022-3727/33/8/314/pdf
.. _More: https://doi.org/10.1016/S0065-2199(08)60145-1

Saha Ionization Model
=====================

``Athelas`` models ionization equilibrium with the non-degenerate
Saha-Boltzmann equations. The model calculates the ionization fractions and
mean charge of each selected atomic species. The ionization state changes the
electron pressure and the gas internal energy. Therefore, Athelas solves the
ionization state during each temperature inversion.

Equations
---------

The Saha-Boltzmann equation for ionization state :math:`s` is

.. math::
   :label: saha

   \frac{n_{k,s+1}n_e}{n_{k,s}} = K_{k,s}(T)
   = \frac{2g_{k,s+1}}{g_{k,s}}
   \left(\frac{2\pi m_e k_B T}{h^2}\right)^{3/2}
   \exp\left(-\frac{\chi_{k,s}}{k_B T}\right).

Here, :math:`n_{k,s}` is the number density of species :math:`k` in charge
state :math:`s`. The value :math:`n_e` is the total electron number density.
The value :math:`\chi_{k,s}` is the energy required to change the ion from
state :math:`s` to state :math:`s+1`.

Define :math:`y_{k,s}=n_{k,s}/n_k`, where :math:`n_k` is the number density of
nuclei. Conservation of nuclei gives

.. math::

   \sum_{s=0}^{Z_k}y_{k,s}=1.

The Saha recurrence and mean charge are

.. math::

   \frac{y_{k,s+1}}{y_{k,s}} = \frac{K_{k,s}(T)}{n_e},
   \qquad
   \bar Z_k = \sum_{s=0}^{Z_k}s\,y_{k,s}.

All detailed Saha species use the same electron density. Charge neutrality
gives

.. math::
   :label: charge_neutrality

   n_e = n_{e,\mathrm{mean}} + \sum_k n_k\bar Z_k(T,n_e).

The first term is the electron density from species that use the mean-charge
model.

Numerical Method
----------------

Athelas evaluates each ionization ladder in logarithmic space. For one
element, define the unnormalized log weights

.. math::

   \ell_{k,0} = 0,
   \qquad
   \ell_{k,s} = \sum_{j=0}^{s-1}
   \left[\ln K_{k,j}(T)-\ln n_e\right].

The code uses log-sum-exp to normalize the weights:

.. math::

   y_{k,s} = \exp\left[
   \ell_{k,s}-\operatorname{LSE}
   (\ell_{k,0},\ldots,\ell_{k,Z_k})\right].

This form prevents overflow for high-charge species. A bracketed scalar solve
finds :math:`x=\ln n_e` from

.. math::

   G(x) = e^x - n_{e,\mathrm{mean}}
   - \sum_k n_k\bar Z_k(T,e^x) = 0.

This residual is monotone. The neutral and fully ionized limits give a
physical bracket. Isotopes with the same atomic number share one electronic
ladder.

The electron-density solve is part of a bracketed temperature inversion. Each
temperature trial updates the ionization state and the EOS terms. The outer
residual uses either specific internal energy or pressure, as required by the
caller.

Heavy-Species Mean Charge
-------------------------

Species outside the detailed Saha set use the `More`_ fit to the
finite-temperature Thomas-Fermi model. The fit supplies a continuous mean
charge as a function of temperature, density, nuclear charge, and atomic mass.
It includes pressure ionization. It approaches full ionization at high
temperature.

The model represents a continuous charge between integer states with two
adjacent diagnostic fractions. These fractions preserve the mean charge. They
are not a statistical charge distribution.

The fit is an average-atom closure. It does not represent shell structure or a
detailed distribution of charge states. Use detailed Saha species when those
features are important and the non-degenerate Saha assumptions are valid.

Ionization Energy Reference
---------------------------

All atomic species use the neutral atom as the ionization-energy reference.
For a mean charge between integer states, Athelas linearly interpolates the
next ionization potential. This construction is continuous. The same mean
charge supplies the free-electron density and the ionization energy.

The nuclear electron fraction from the composition remains available for
nuclear bookkeeping. The Paczynski electron pressure and degeneracy terms use
the free-electron fraction from the ionization model. The ion number density,
free-electron fraction, and ionization energy all use the same atomic-mass
reference, :math:`N_A/A`.

Thermodynamic Derivatives
-------------------------

The Paczynski heat capacity :math:`c_v`, :math:`(\partial p/\partial T)_\rho`,
and :math:`(\partial p/\partial\rho)_T` include the response of the
ionization state. Three sums, :math:`\sigma_1`, :math:`\sigma_2`, and
:math:`\sigma_3`, supply this response.

.. note::

   The response enters through the nondegenerate electron pressure and the
   ionization energy. The derivatives treat the degenerate electron pressure,
   which depends on the free electron fraction, at a fixed free electron
   fraction. The omitted terms are small: where the ionization state changes,
   the electrons are nondegenerate, and where the electrons are degenerate,
   the gas is heavily ionized.

Let :math:`\Phi_{k,s}` be the cumulative ionization energy of charge state
:math:`s`:

.. math::

   \Phi_{k,0} = 0,
   \qquad
   \Phi_{k,s} = \sum_{j=0}^{s-1}\chi_{k,j}.

Let :math:`\nu_k = \bar A X_k / A_k` be the number fraction of species
:math:`k`. Then

.. math::
   :label: saha_sigmas

   \sigma_1 = \sum_k \nu_k \operatorname{Var}_k(s),
   \qquad
   \sigma_2 = \sum_k \nu_k \operatorname{Cov}_k(s, \Phi),
   \qquad
   \sigma_3 = \sum_k \nu_k \operatorname{Var}_k(\Phi),

with the moments taken over the populations :math:`y_{k,s}`. For example,
:math:`\operatorname{Cov}_k(s,\Phi) = \sum_s y_{k,s}(s-\bar Z_k)
(\Phi_{k,s}-\bar\Phi_k)`.

These sums are the exact linear response of the Saha populations. The log
weight of state :math:`s` is

.. math::

   \ln y_{k,s} = \tfrac{3}{2}s\ln T - \frac{\Phi_{k,s}}{k_B T} - s\ln n_e
   + \text{const},

so

.. math::

   \frac{\partial\bar Z_k}{\partial\ln T}\bigg|_{n_e}
   = \tfrac{3}{2}\operatorname{Var}_k(s)
     + \frac{\operatorname{Cov}_k(s,\Phi)}{k_B T},
   \qquad
   \frac{\partial\bar Z_k}{\partial\ln n_e}\bigg|_T
   = -\operatorname{Var}_k(s).

The derivatives of the ionization energy :math:`\bar\Phi_k` are the same,
with :math:`s` replaced by :math:`\Phi` in the first argument of each moment.
The charge-neutrality constraint couples all species through :math:`n_e`.
This gives the :math:`\sigma_1 + \bar y` denominators in the Paczynski
expressions.

For one active transition between states :math:`r` and :math:`r+1`, with
upper fraction :math:`y`, the sums reduce to the standard Paczynski form:
:math:`\nu y(1-y)`, :math:`\nu\chi_r y(1-y)`, and :math:`\nu\chi_r^2 y(1-y)`.

.. note::

   Atomic level :math:`j` holds :math:`\chi_{k,j}` for the transition
   :math:`j\to j+1`. State :math:`s` is reached through level :math:`s-1`, so
   :math:`\Phi_{k,s}` is the prefix sum through level :math:`s-1`. The code
   computes central moments about :math:`\bar Z_k` and :math:`\bar\Phi_k`. This
   keeps the variance of a nearly single-state species free of cancellation.

Species that use the mean-charge model do not contribute to the sums. Their
mean charge follows the fit, but the derivatives omit its response.

Atomic Data
-----------

Athelas reads ionization potentials and statistical weights from data files.
The repository supplies data based on the NIST database:

* ``data/atomic_data_ionization.dat``
* ``data/atomic_data_degeneracy_factors.dat``

The current model uses ground-state statistical weights. It does not include
temperature-dependent partition functions.

Configuration
-------------

Enable ionization in the ``physics`` table. Set the atomic data paths and the
detailed Saha species in the ``ionization`` table:

.. code:: lua

   config.physics = {
     -- ...
     ionization = true,
   }

   config.ionization = {
     fn_ionization = "../data/atomic_data_ionization.dat",
     fn_degeneracy = "../data/atomic_data_degeneracy_factors.dat",
     saha_species = { { 1, 1 }, { 2, 3 }, { 2, 4 } },
   }

Each selector is a ``{Z, A}`` pair. It must match exactly one composition
species. The example selects H1, He3, and He4. Athelas applies the detailed
Saha model to these species. All remaining atomic species use the More
finite-temperature Thomas-Fermi mean-charge model.

The mean-charge model supplies one continuous charge ``Zbar``. Athelas uses
this charge for the free-electron density and the Paczynski degeneracy terms.
It also interpolates the atomic ionization potentials between adjacent integer
charge states. Thus, the same charge defines the ionization-energy reservoir.
