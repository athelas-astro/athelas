Tracers
=======

A tracer is a passive specific scalar :math:`X` (a quantity per unit mass)
that the fluid carries. ``Athelas`` is Lagrangian, so each cell keeps its mass
and every nodal value of a tracer stays constant: no package changes a
tracer. Use a tracer to mark material, for example the ejecta in an
ejecta--CSM interaction.

.. note::

   The discussion here will change when mixing is added -- tracers can be mixed.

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
   [tracer_<name>, ...]

The evolved layout (``EvolvedLayout``) holds the blocks of the field and the
tracer names; code finds a tracer there by its name. In output and restart
files the variable of tracer ``ejecta`` is ``tracer_ejecta``. The prefix keeps
a tracer name apart from the variables of the other fields.

Limiters
--------

The slope limiter does not change tracers. If the bound-enforcing limiter is
on, a Zhang--Shu limiter keeps each tracer :math:`\ge 0` at the nodes and the
cell faces. It keeps the mass-weighted cell average of each tracer. See
:doc:`bound_enforcing_limiters`.

History
-------

The history file has one column per tracer, ``Total Tracer <name> Mass [g]``.
This is :math:`\int X\,dm`. With no tracer sources it is constant.
