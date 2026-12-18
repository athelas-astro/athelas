Input Deck Reference
====================

Auto-generated from ``schema.lua``. Each table below documents one section of the ``config`` table.


``config.basis``
----------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``nnodes``
     - double
     - —
     - Yes
     - Number of DG nodes per cell.


``config.bc``
-------------

``fluid``
~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``bc_i``
     - string
     - —
     - Yes
     - Inner fluid boundary condition. Options: 'reflecting', 'outflow', 'surface', 'periodic'.
   * - ``bc_o``
     - string
     - —
     - Yes
     - Outer fluid boundary condition. Options: 'reflecting', 'outflow', 'surface', 'periodic'.
   * - ``surface_pressure_i``
     - number
     - —
     - No
     - Prescribed pressure at an inner surface boundary. Defaults to zero.
   * - ``surface_pressure_o``
     - number
     - —
     - No
     - Prescribed pressure at an outer surface boundary. Defaults to zero.
   * - ``surface_rarefaction``
     - bool
     - ``false``
     - No
     - At a surface boundary, move the face at the acoustic rarefaction velocity v + (p - p_surface) / (rho c) instead of the trace velocity. Default: false.


``radiation``
~~~~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``bc_i``
     - string
     - —
     - When ``physics.radiation`` is true
     - Inner radiation boundary condition. Options: 'reflecting', 'interior', 'free_streaming', 'marshak', 'periodic'. 'interior' uses the interior-state physical flux, analogous to fluid outflow but not a no-incoming-characteristics condition.
   * - ``bc_o``
     - string
     - —
     - When ``physics.radiation`` is true
     - Outer radiation boundary condition. Options: 'reflecting', 'interior', 'free_streaming', 'marshak', 'periodic'. 'interior' uses the interior-state physical flux, analogous to fluid outflow but not a no-incoming-characteristics condition.
   * - ``marshak_incoming_energy_i``
     - number
     - —
     - When ``bc.radiation.bc_i`` = ``marshak``
     - Energy density a T^4 of the isotropic bath outside an inner Marshak boundary. The bath sends the incoming partial flux c E / 4 into the domain. The boundary flux sets the incoming M1 characteristic from this condition and keeps the outgoing characteristic of the interior.
   * - ``marshak_incoming_energy_o``
     - number
     - —
     - When ``bc.radiation.bc_o`` = ``marshak``
     - Energy density a T^4 of the isotropic bath outside an outer Marshak boundary. See marshak_incoming_energy_i.


``config.boxcar``
-----------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``delta_m``
     - double
     - —
     - When ``boxcar.enabled`` is true
     - Full width of the boxcar window. Must be > 0.
   * - ``enabled``
     - bool
     - ``false``
     - No
     - Enable boxcar composition smoothing. Requires physics.composition = true.
   * - ``method``
     - string
     - ``centered``
     - No
     - Boxcar algorithm.
   * - ``passes``
     - int
     - ``4``
     - No
     - Number of successive boxcar applications. Must be >= 1.
   * - ``renormalize_totals``
     - bool
     - ``false``
     - No
     - Rescale each species to restore its pre-smoothing total mass, then renormalize the simplex. Default: false.


``config.composition``
----------------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``ncomps``
     - int
     - —
     - When ``physics.composition`` is true
     - Number of composition species.


``config.diagnostics``
----------------------

``optical_depth``
~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``false``
     - No
     - Enable Rosseland optical depth output integrated inward from the outer boundary.


``outer_luminosity``
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``false``
     - No
     - Write the cell-average luminosity of the outermost cell to the history output. Requires physics.radiation = true and mesh.geometry = 'spherical'.


``photosphere``
~~~~~~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``false``
     - No
     - Enable photosphere history tracking from the optical-depth profile.
   * - ``tau``
     - double
     - ``0.6666666666666666``
     - No
     - Optical-depth threshold used by the photosphere tracker. Must be > 0.


``shock``
~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``false``
     - No
     - Enable shock history tracking: the innermost and the outermost velocity compression at least min_strength.
   * - ``min_strength``
     - double
     - ``0.1``
     - No
     - Smallest shock strength the tracker reports: the velocity compression across a face or a cell, in units of the local sound speed. Must be > 0.


``config.engine``
-----------------

``thermal``
~~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - —
     - When ``physics.engine`` is true
     - Enable thermal energy injection engine.
   * - ``energy``
     - double
     - —
     - When ``engine.thermal.enabled`` is true
     - Total injected energy in erg.
   * - ``mend``
     - double
     - —
     - When ``engine.thermal.enabled`` is true
     - Mass coordinate of injection upper boundary in Msun. Must be > 0.
   * - ``mode``
     - string
     - —
     - When ``engine.thermal.enabled`` is true
     - Injection mode. Options: 'direct', 'asymptotic'.
   * - ``operator_split``
     - bool
     - ``false``
     - No
     - Apply engine as operator-split source.
   * - ``ratio_mass``
     - double
     - ``100.0``
     - No
     - Factor by which the thermal engine's deposition profile decays across the injection region, so a = ln(ratio_mass) / mend. Must be > 1.
   * - ``ratio_time``
     - double
     - ``100.0``
     - No
     - Factor by which the thermal engine's deposition rate decays over the injection window, so c = ln(ratio_time) / tend. Must be > 1.
   * - ``tend``
     - double
     - —
     - When ``engine.thermal.enabled`` is true
     - End time for energy injection. Must be > 0.


``config.eos``
--------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``gamma``
     - double
     - ``1.4``
     - No
     - Adiabatic index. Default: 1.4.
   * - ``k``
     - double
     - —
     - When ``eos.type`` = ``polytropic``
     - Polytropic constant K. Required for polytropic EOS.
   * - ``n``
     - double
     - —
     - When ``eos.type`` = ``polytropic``
     - Polytropic index n. Required for polytropic EOS.
   * - ``temperature_floor``
     - double
     - ``500.0``
     - No
     - Lower end of the Paczynski EOS temperature domain [K]. Must be > 0. Default: 500.
   * - ``type``
     - string
     - —
     - Yes
     - Equation of state type. Options:. 'ideal', 'paczynski', 'marshak', 'polytropic'.


``config.gravity``
------------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``discrete_equilibrium``
     - bool
     - ``false``
     - No
     - Correct the initial state to the discrete hydrostatic equilibrium of coupled gravity, P = Pi + c at every node. Sets the specific internal energy at fixed density, with the Saha pressure inversion when ionization is on. With radiation (requires ionization), the M1 closure radiation pressure supports the star and the radiation is kept in LTE with the gas. Not supported with the polytropic EOS.
   * - ``gval``
     - double
     - —
     - When ``gravity.model`` = ``constant``
     - Acceleration [cm s^-2] for the constant gravity model. Must be > 0.
   * - ``limiter_energy_correction``
     - bool
     - ``false``
     - No
     - Experimental. Return to the fluid the gravitational potential energy that the end-of-step limiter moves by relocating interior mesh nodes.
   * - ``model``
     - string
     - —
     - When ``physics.gravity`` is true
     - Gravity model. Options: 'constant', 'spherical'.
   * - ``operator_split``
     - bool
     - ``false``
     - No
     - Apply gravity as an operator-split source. Uses a self-contained direct source (pointwise g and g*v) instead of the coupled weak form, giving up well-balancing and exact energy conservation. Incompatible with limiter_energy_correction.


``config.heating``
------------------

``nickel``
~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``cfl``
     - double
     - ``0.5``
     - No
     - Nickel heating CFL coefficient. Limits the heating source to changing the specific internal energy by this fraction per step: dt <= cfl * min(sie / q_heating). Must be > 0.
   * - ``enabled``
     - bool
     - —
     - When ``physics.heating`` is true
     - Enable Ni56 decay heating.
   * - ``model``
     - string
     - —
     - When ``physics.heating`` is true
     - Nickel heating model. Options: 'full_trapping' (all decay energy deposited locally) or 'gray_escape' (positrons deposited locally; gamma rays deposited locally with fraction 1 - P_esc from an absorption-only gray opacity).
   * - ``n_angles``
     - int
     - —
     - When ``heating.nickel.model`` = ``gray_escape``
     - Number of directions in the gray_escape escape probability: the midpoints of equal bins in theta on [0, pi]. Must be > 0.
   * - ``n_shells``
     - int
     - —
     - No
     - Number of radial shells in the gray_escape optical depth. Consecutive elements merge into shells with the volume-weighted kappa_gamma rho. The cost per ray is proportional to n_shells. Default: mesh.nx (one shell per element). Must be in [1, mesh.nx].
   * - ``operator_split``
     - bool
     - ``false``
     - No
     - Apply nickel heating as operator-split source.


``config.ionization``
---------------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``fn_degeneracy``
     - string
     - —
     - When ``physics.ionization`` is true
     - Path to degeneracy factors atomic data file.
   * - ``fn_ionization``
     - string
     - —
     - When ``physics.ionization`` is true
     - Path to ionization atomic data file.
   * - ``saha_species``
     - table
     - —
     - When ``physics.ionization`` is true
     - List of {Z, A} species selectors for the detailed Saha solver. All other atomic species use the More finite-temperature Thomas-Fermi mean-charge model.


``config.limiter``
------------------

``bound``
~~~~~~~~~

``fluid``
^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``true``
     - No
     - Enable fluid Zhang-Shu bound enforcement.
   * - ``specific_internal_energy_margin``
     - double
     - ``0.0``
     - No
     - Nonnegative margin added to the EOS minimum specific internal energy.
   * - ``specific_volume_floor``
     - double
     - ``1.000000e-30``
     - No
     - Minimum specific volume.


``radiation``
^^^^^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``true``
     - No
     - Enable radiation Zhang-Shu bound enforcement when radiation physics is active.
   * - ``flux_factor_max``
     - double
     - ``0.999999``
     - No
     - Maximum radiation flux factor. Must be in (0, 1).
   * - ``specific_energy_floor``
     - double
     - ``1.000000e-13``
     - No
     - Minimum specific radiation energy.


``slope``
~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``characteristic``
     - bool
     - ``false``
     - No
     - Limit the active system in characteristic variables.
   * - ``method``
     - string
     - ``minmod``
     - No
     - Slope limiter method. Options: 'minmod', 'moment', 'weno' (experimental).


``fluid``
^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``true``
     - No
     - Include the fluid variables in slope limiting.


``minmod``
^^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``b_tvd``
     - double
     - ``1.0``
     - No
     - Minmod TVD parameter b.
   * - ``m_tvb``
     - double
     - ``0.0``
     - No
     - Minmod TVB parameter M.


``moment``
^^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``b_tvd``
     - double
     - ``1.0``
     - No
     - Moment-limiter TVD parameter b.
   * - ``m_tvb``
     - double
     - ``0.0``
     - No
     - Moment-limiter TVB parameter M.


``radiation``
^^^^^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``true``
     - No
     - Include the radiation variables in slope limiting when radiation physics is active.


``troubled_cell``
^^^^^^^^^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``enabled``
     - bool
     - ``false``
     - No
     - Enable one shared troubled-cell mask for the active slope-limiter system.
   * - ``method``
     - string
     - ``fu_shu``
     - No
     - Troubled-cell method. The supported value is 'fu_shu'.
   * - ``threshold``
     - double
     - ``0.05``
     - No
     - Fu-Shu troubled-cell threshold.


``weno``
^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``exponent``
     - double
     - ``2.0``
     - No
     - WENO smoothness exponent.
   * - ``gamma_i``
     - double
     - ``0.998``
     - No
     - WENO central weight.
   * - ``gamma_l``
     - double
     - ``0.001``
     - No
     - WENO left weight.
   * - ``gamma_r``
     - double
     - ``0.001``
     - No
     - WENO right weight.


``config.mesh``
---------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``geometry``
     - string
     - —
     - Yes
     - Domain geometry. Options: 'planar', 'spherical'.
   * - ``nx``
     - double
     - —
     - Yes
     - Number of grid cells. Must be > 0.
   * - ``type``
     - string
     - —
     - Yes
     - How the domain is subdivided. Options: 'uniform', 'logarithmic', 'tanh'. Orthogonal to variable: any type may be applied to any variable.
   * - ``variable``
     - string
     - ``radius``
     - No
     - Which monotone quantity the grid faces are placed in. Options: 'radius', 'mass'. Any value other than 'radius' requires a problem generator that installs a coordinate provider.
   * - ``xl``
     - double
     - —
     - Yes
     - Left boundary of the domain.
   * - ``xr``
     - double
     - —
     - Yes
     - Right boundary of the domain. Must be > xl.


``tanh``
~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``inner``
     - double
     - ``0.0``
     - No
     - Tanh grading strength toward the inner boundary. 0 disables.
   * - ``outer``
     - double
     - ``0.0``
     - No
     - Tanh grading strength toward the outer boundary. 0 disables.


``config.mix``
--------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``A``
     - double
     - ``0.001``
     - No
     - Growth seed constant A. Must be >= 0. The default is the 3D calibration (A = 1e-3, B = 2.5, C = 0.2, D = 2).
   * - ``B``
     - double
     - ``2.5``
     - No
     - Growth rate constant B. Must be >= 0.
   * - ``C``
     - double
     - ``0.2``
     - No
     - Diffusivity constant C in eta = C kappa c_s r. Must be >= 0.
   * - ``D``
     - double
     - ``2.0``
     - No
     - Decay constant D. Must be >= 0.
   * - ``cfl``
     - double
     - ``1.0``
     - No
     - CFL number of the mixing package, in (0, 1]. It replaces problem.cfl for mixing. The diffusive step is cfl times the stability limit 2 / lambda, with 2 a lower bound on the real stability interval of the integrators and lambda the Gershgorin bound on the largest eigenvalue of the mixing operator; the kappa source step is cfl / (B Gamma + D c_s / l).
   * - ``length_scale``
     - double
     - ``0.0``
     - No
     - Length l [cm] in eta = C kappa c_s l and in the decay D kappa c_s / l. Required (> 0) in planar geometry. In spherical geometry 0 (the default) uses the radius; a value > 0 replaces the radius (for verification problems).
   * - ``mix_mass``
     - bool
     - ``true``
     - No
     - Mix the specific volume (mass mixing). The other mixed quantities are the velocity, the specific total fluid energy, the specific radiation energy (with radiation), the mass fractions, the tracers, and kappa.
   * - ``model``
     - string
     - ``duffell``
     - No
     - Mixing model. 'duffell': the Duffell (2016) kappa model, with diffusivity eta = C kappa c_s r.
   * - ``penalty``
     - double
     - ``1.0``
     - No
     - Penalty constant C_pen of the SIPG mixing operator. Must be > 0. The value 1 gives the exact two-point stencil at nnodes = 1.


``config.opacity``
------------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``base_metallicity``
     - double
     - —
     - No
     - Tabular opacity only. Largest metallicity of the table lookup -- metals above it are counted as helium.
   * - ``filename``
     - string
     - —
     - When ``opacity.type`` = ``tabular``
     - Path to tabular opacity HDF5 file.
   * - ``kP``
     - double
     - —
     - When ``opacity.type`` = ``constant``
     - Planck mean opacity (cm^2/g). Required for constant and powerlaw.
   * - ``kP_offset``
     - double
     - ``0.0``
     - No
     - Planck opacity additive offset. Powerlaw only.
   * - ``kR``
     - double
     - —
     - When ``opacity.type`` = ``constant``
     - Rosseland mean opacity (cm^2/g). Required for constant and powerlaw.
   * - ``kR_offset``
     - double
     - ``0.0``
     - No
     - Rosseland opacity additive offset. Powerlaw only.
   * - ``rho_exp``
     - double
     - —
     - When ``opacity.type`` = ``powerlaw``
     - Density exponent for powerlaw opacity.
   * - ``t_exp``
     - double
     - —
     - When ``opacity.type`` = ``powerlaw``
     - Temperature exponent for powerlaw opacity.
   * - ``type``
     - string
     - —
     - When ``physics.radiation`` is true
     - Opacity model. Options: 'tabular', 'constant', 'powerlaw'.


``floors``
~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``core_planck``
     - double
     - ``0.24``
     - No
     - Core Planck floor. Used with core_envelope model.
   * - ``core_rosseland``
     - double
     - ``0.24``
     - No
     - Core Rosseland floor. Used with core_envelope model.
   * - ``env_planck``
     - double
     - ``0.01``
     - No
     - Envelope Planck floor. Used with core_envelope model.
   * - ``env_rosseland``
     - double
     - ``0.01``
     - No
     - Envelope Rosseland floor. Used with core_envelope model.
   * - ``planck``
     - double
     - ``0.001``
     - No
     - Planck floor value. Used with constant floor model.
   * - ``rosseland``
     - double
     - ``0.001``
     - No
     - Rosseland floor value. Used with constant floor model.
   * - ``smoothing``
     - double
     - ``0.01``
     - No
     - Width of the smooth blend replacing max(floor, kappa). Set to 0 for the hard max.
   * - ``type``
     - string
     - ``core_envelope``
     - No
     - Opacity floor model. Options: 'core_envelope', 'constant'.


``config.output``
-----------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``basename``
     - string
     - ``""``
     - No
     - Optional prefix for HDF5 output filenames; prepended to the problem name.
   * - ``dt_fixed``
     - double
     - —
     - No
     - Fixed timestep override. Optional.
   * - ``dt_growth_frac``
     - double
     - ``1.05``
     - No
     - Initial timestep growth factor. Must be > 1.
   * - ``dt_hdf5``
     - double
     - —
     - No
     - Time interval between HDF5 outputs. Default: t_end / 100.
   * - ``dt_init``
     - double
     - ``1.000000e-16``
     - No
     - Initial timestep. Must be > 0.
   * - ``ncycle_out``
     - double
     - ``100``
     - No
     - Number of cycles between stdout output.


``history``
~~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``dt``
     - double
     - —
     - No
     - Time interval between history writes. Default: dt_hdf5 / 10.
   * - ``fn``
     - string
     - ``athelas.hst``
     - No
     - History output filename.


``config.physics``
------------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``composition``
     - bool
     - ``false``
     - No
     - Enable multi-species composition.
   * - ``engine``
     - bool
     - ``false``
     - No
     - Enable energy injection engine.
   * - ``gravity``
     - bool
     - ``false``
     - No
     - Enable gravitational source terms.
   * - ``heating``
     - bool
     - ``false``
     - No
     - Enable nuclear heating sources.
   * - ``ionization``
     - bool
     - ``false``
     - No
     - Enable Saha ionization. Requires composition = true.
   * - ``mix``
     - bool
     - —
     - Yes
     - Enable the Duffell (2016) Rayleigh-Taylor mixing model. See the [mix] block.
   * - ``radiation``
     - bool
     - ``false``
     - No
     - Enable radiation transport.


``config.problem``
------------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``cfl``
     - double
     - —
     - Yes
     - Courant number for timestep control. Must be > 0. Each package scales it by the stability factor of its own discretization: 1 / (2p + 1) for the explicit DG hydro and explicit radiation packages (capped at 0.95). The gravity package uses it unscaled.
   * - ``name``
     - string
     - —
     - Yes
     - Unique identifier for this simulation problem.
   * - ``params``
     - —
     - —
     - Yes
     - Problem-specific parameters. Validated by the problem generator. A value is a boolean, a number, a string, or a list of strings.


``config.radiation``
--------------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``implicit``
     - bool
     - —
     - When ``physics.radiation`` is true
     - Time treatment of the radiation transport. true: implicit, in the implicit radiation solve (needs an IMEX integrator). false: explicit.
   * - ``llf_damping_coefficient``
     - double
     - ``0.0``
     - No
     - Coefficient C in the LLF damping factor 1 / (1 + C tau). Implicit transport requires C = 0.
   * - ``model``
     - string
     - ``m1``
     - No
     - Radiation transport model. 'm1' uses the pure M1 operator. 'm1_sipg' (the hybrid M1-SIPG model) requires radiation.implicit = true; it fades the M1 nonequilibrium energy flux by the thick weight theta and supplies the diffusion limit with a complete SIPG operator.


``newton``
~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``check_jacobian``
     - bool
     - ``false``
     - No
     - Run and print the finite-difference Jacobian diagnostic. This adds residual evaluations and is not suitable for production runs.
   * - ``p0_lifetime``
     - int
     - ``32``
     - No
     - Number of implicit stages that a cell stays P0 after order reduction. A cell flagged again after its flag expires is reduced again.
   * - ``p0_max_resolves``
     - int
     - ``4``
     - No
     - Maximum re-solves of one implicit stage with order reduction. 0 disables order reduction.
   * - ``report_statistics``
     - bool
     - ``false``
     - No
     - Print inner Newton and outer Picard diagnostics to stderr.


``inner``
^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``armijo``
     - double
     - ``1.000000e-04``
     - No
     - Armijo sufficient-decrease coefficient for the scaled residual merit. Must be in (0, 0.5).
   * - ``atol``
     - double
     - ``0.0``
     - No
     - Absolute scaled RMS residual tolerance added to inner.rtol.
   * - ``forcing_factor``
     - double
     - ``0.5``
     - No
     - Factor that converts the refreshed outer residual into the next inner relative tolerance. The result is limited to [rtol, rtol_max]. Must be in (0, 1).
   * - ``fraction_to_boundary``
     - double
     - ``0.99``
     - No
     - Fraction of the distance to a realizability bound (flux factor, energy floor, temperature floor) that one Newton step may cover. Must be in (0, 1).
   * - ``max_iter``
     - int
     - ``16``
     - No
     - Maximum inner Newton iterations for each outer Picard iteration.
   * - ``max_line_search``
     - int
     - ``18``
     - No
     - Maximum Armijo backtracking trials per Newton iteration. Each trial halves the step. Must be in [1, 32].
   * - ``rtol``
     - double
     - ``1.000000e-06``
     - No
     - Minimum relative tolerance for the scaled residual for the inner Newton Raphson.
   * - ``rtol_max``
     - double
     - —
     - No
     - Initial and maximum inner relative tolerance. If omitted, it equals rtol and disables adaptive forcing. Must be greater than or equal to rtol and less than 1.
   * - ``step_tol``
     - double
     - ``1.000000e-12``
     - No
     - Stagnation limit: the inner solve also stops when the scaled RMS predicted physical correction is below this value. Set it near rounding level.


``outer``
^^^^^^^^^

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``atol``
     - double
     - ``0.0``
     - No
     - Absolute scaled residual tolerance added to outer.rtol.
   * - ``max_iter``
     - int
     - ``16``
     - No
     - Maximum outer Picard iterations.
   * - ``rtol``
     - double
     - ``0.005``
     - No
     - Tolerance for the largest scaled full residual.


``sipg``
~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``flux_limiter``
     - bool
     - —
     - When ``radiation.model`` = ``m1_sipg``
     - Thick-limit flux limiter: adds the opacity theta \|dE/dr\| / (3 rho E) to kappa_R in the radiation-matter source, so the diffusive flux does not exceed free streaming across an unresolved front. The usual value is true.
   * - ``penalty``
     - double
     - —
     - When ``radiation.model`` = ``m1_sipg``
     - Penalty constant C_pen in the SIPG interior penalty. Must be > 0. The value 1 gives the exact two-point diffusion stencil at nnodes = 1.
   * - ``thick_exponent``
     - int
     - —
     - When ``radiation.model`` = ``m1_sipg``
     - Exponent m in the SIPG thick weight theta = tau^m / (1 + tau^m). Must be >= 2. The usual value is 2.


``timestep``
~~~~~~~~~~~~

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``energy_change_scale``
     - double
     - ``1.000000e-10``
     - No
     - Specific radiation energy scale used in the implicit transport relative-change timestep controller.
   * - ``max_change_f``
     - double
     - —
     - When ``radiation.implicit`` is true
     - Maximum allowed absolute change in radiation reduced flux. Timestep control for implicit transport.
   * - ``max_fractional_change_e``
     - double
     - —
     - When ``radiation.implicit`` is true
     - Maximum allowed fractional change in cell-average radiation energy. Timestep control for implicit transport.
   * - ``max_fractional_change_e_mode``
     - double
     - ``0.2``
     - No
     - Maximum allowed change in the nonconstant radiation-energy polynomial, normalized by the cell-average energy scale.


``config.time``
---------------

.. list-table::
   :widths: 10 8 12 20 50
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Required
     - Description
   * - ``integrator``
     - string
     - —
     - Yes
     - Time integration method. Explicit: 'EX_SSPRK11', 'EX_SSPRK22', 'EX_SSPRK33', 'EX_SSPRK52', 'EX_SSPRK53', 'EX_SSPRK54'. IMEX: 'IMEX_SSPRK11', 'IMEX_SSPRK22_DIRK', 'IMEX_ARK32_ESDIRK', 'IMEX_PDARS_ESDIRK', 'IMEX_ARS222', 'IMEX_ARS443'. An implicit package (radiation.implicit = true) needs an IMEX method. See the time integration page of the documentation.
   * - ``max_step_retries``
     - int
     - ``6``
     - No
     - Maximum number of times a step whose implicit solve fails at any stage is rejected and retried at a smaller dt before the run aborts. 0 disables retries. Must be >= 0.
   * - ``nlim``
     - double
     - ``-1``
     - No
     - Maximum number of cycles. -1 for unlimited.
   * - ``rejection_cap_factor``
     - double
     - ``0.8``
     - No
     - After a rejected step at dt_fail, later steps are capped at this fraction of dt_fail. The cap relaxes by rejection_cap_relax per accepted step. Must be in (0, 1]; 1 disables the cap.
   * - ``rejection_cap_relax``
     - double
     - ``1.01``
     - No
     - Factor by which the rejection cap on dt grows after each accepted step. Must be >= 1.
   * - ``step_retry_factor``
     - double
     - ``0.5``
     - No
     - Factor applied to dt on each step retry. The retry dt is also capped at rejection_cap_factor times the failed dt, so dt shrinks by the smaller of the two factors. Must be in (0, 1).
   * - ``t_end``
     - double
     - —
     - Yes
     - End time of the simulation.

