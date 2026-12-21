Tracers
=======

A tracer is a passive specific scalar :math:`X` (a quantity per unit mass)
that the fluid carries. ``Athelas`` is Lagrangian, so each cell keeps its mass.
Without mixing every nodal value of a tracer stays constant. With mixing
(``physics.mix``, :doc:`mixing`) a tracer diffuses between cells, and its
total mass stays constant. Use a tracer to mark material, for example the
ejecta in an ejecta--CSM interaction.

Configuration
-------------

A tracer belongs to the problem generator that sets its initial values.
Declare the tracers of a run in the problem parameters:

.. code-block:: lua

   config.problem = {
     name = "ejecta_csm",
     params = {
       tracers = { "ejecta" },
       -- ...
     },
   }

Each name must be unique and must be a tracer that the problem sets.
Unrecognized tracer names throw an error.

.. list-table::
   :header-rows: 1

   * - Problem
     - Tracer
     - Initial value
   * - ``ejecta_csm``
     - ``ejecta``
     - 1 in the ejecta, 0 in the CSM
   * - ``mix_diffusion``
     - ``gaussian``
     - a Gaussian profile (``profile = "gaussian"``)

To add a tracer to a problem:

#. List it in the ``tracers`` array of the problem generator's header (see
   ``src/pgen/ejecta_csm.hpp``).
#. Give the problem's entry in the problem generator table
   (``src/pgen/pgen.hpp``) that list. An entry without a list sets no
   tracers.
#. Set the tracer in the problem generator. Find its index with
   ``EvolvedLayout::tracer_index``. The ``ejecta_csm`` problem generator
   provides a good example.

Storage
-------

Tracers are columns of the ``evolved`` field, after the mass fractions:

.. code-block:: text

   specific_volume, velocity, specific_total_fluid_energy,
   [specific_radiation_energy, specific_radiation_flux],
   [mass_fraction_0, ...],
   [tracer.<name>, ...],
   [package scalars, <package>.<name>, for example mix.kappa]

The evolved layout (``EvolvedLayout``) holds the blocks of the field and the
tracer names; code finds a tracer there by its name.

A package scalar is a specific scalar that a package owns: the package adds
it to the layout when it is on, and evolves it with its own sources. Mixing
owns ``mix.kappa``. Find a package scalar with
``EvolvedLayout::package_scalar_index``.

Limiters
--------

The slope limiter does not change tracers. If the bound-enforcing limiter is
on, a Zhang--Shu limiter keeps each tracer and each package scalar
:math:`\ge 0` at the nodes and the cell faces.

History
-------

The history file has one column per tracer, ``Total Tracer <name> Mass [g]``.
This is :math:`\int X\,dm`. It is constant: mixing moves tracer mass between
cells and conserves the total.
