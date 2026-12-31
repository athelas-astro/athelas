Introduction
============

``Athelas`` is a one dimensional radiation hydrodynamics code built upon
discontinuous Galerkin finite element methods and specialized for simulating
light curves from astrophysical transients -- primarily core collapse
supernovae. ``Athelas`` is intended to be accurate, extensible, and community
oriented, driving science and facilitating methods exploration.

Key features
------------

* Gray two-moment (M1) radiation transport, with the M1-SIPG model for the
  optically thick limit

  * Implicit and explicit radiation within IMEX time integration
  * Symmetric interior penalty Galerkin (SIPG) method for the diffusion
    operator

* Lagrangian hydrodynamics
* High order discontinuous Galerkin methods
* Fully coupled implicit-explicit time integration
* Radioactive heating from Nickel and Cobalt decay including gammas and
  positrons.
* Saha ionization with feedback into the equation of state
* Shared memory parallelism with `Kokkos`_
* A ``thermal engine`` for artificially driving supernovae.
* A novel Newtonian self gravity implementation.
* A modular ``package`` system that automatically threads new physics into the
  timestepper.

.. _Kokkos: https://github.com/kokkos/kokkos

Getting Started
----------------

* :doc:`building` to compile and run.
* :doc:`configuration` for the structure of an input deck.
* :doc:`progenitor` to set up a supernova from a stellar evolution model.
