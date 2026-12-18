Limiters
========

Athelas includes slope and realizability enforcing limiters.

*Slope limiters* control oscillations. They reduce the high-order content of a
cell's polynomial where the solution is not smooth.

*Bound-enforcing limiters* control realizability. They rescale a cell's
polynomial toward its cell average until every evaluation point satisfies a
physical constraint, such as a positive density or the M1 condition
:math:`|F| \le cE`. They preserve the cell average exactly, so they change the
representation without changing the conserved state.

.. toctree::
   :maxdepth: 2

   slope_limiters
   bound_enforcing_limiters
