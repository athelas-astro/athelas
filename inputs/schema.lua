-- schema.lua
-- ----------
-- Athelas input deck schema.
--
-- Leaf nodes are tables containing a `doc` key. All other tables are
-- interior nodes that the validator recurses into.
--
-- Leaf fields:
--   doc      (string, required, may be empty) -- human-readable description
--   type     (string, optional)               -- for documentation only
--   default  (any,    optional)               -- inserted into config if key absent
--   required (bool or table, optional)
--     true                                    -- always required
--     { when = "section.key", equals = val }  -- required when another key equals val
--     { when = "section.key", is_true = true } -- required when another key is true
--   ignore   (bool, optional)                 -- skip this subtable entirely (no validation)
--   allow_unknown (bool, optional)            -- allow arbitrary contents and skip
--                                                generic validation below this node

local schema = {}

-- -------------------------
-- problem
-- -------------------------
schema.problem = {
  name = {
    type = "string",
    required = true,
    doc = "Unique identifier for this simulation problem.",
  },
  cfl = {
    type = "double",
    required = true,
    doc = "Courant number for timestep control. Must be > 0. Each package scales it by the stability factor of its own discretization: 1 / (2p + 1) for the explicit DG hydro and explicit radiation packages (capped at 0.95). The gravity package uses it unscaled.",
  },
  params = {
    required = true,
    allow_unknown = true,
    doc = "Problem-specific parameters. Validated by the problem generator. A value is a boolean, a number, a string, or a list of strings.",
  },
}

-- -------------------------
-- mesh
-- -------------------------
schema.mesh = {
  geometry = {
    type = "string",
    required = true,
    doc = "Domain geometry. Options: 'planar', 'spherical'.",
  },
  nx = {
    type = "double",
    required = true,
    doc = "Number of grid cells. Must be > 0.",
  },
  xl = {
    type = "double",
    required = true,
    doc = "Left boundary of the domain.",
  },
  xr = {
    type = "double",
    required = true,
    doc = "Right boundary of the domain. Must be > xl.",
  },
  type = {
    type = "string",
    required = true,
    doc = "How the domain is subdivided. Options: 'uniform', 'logarithmic', 'tanh'. Orthogonal to variable: any type may be applied to any variable.",
  },
  variable = {
    type = "string",
    default = "radius",
    doc = "Which monotone quantity the grid faces are placed in. Options: 'radius', 'mass'. Any value other than 'radius' requires a problem generator that installs a coordinate provider.",
  },
  tanh = {
    inner = {
      type = "double",
      default = 0.0,
      doc = "Tanh grading strength toward the inner boundary. 0 disables.",
    },
    outer = {
      type = "double",
      default = 0.0,
      doc = "Tanh grading strength toward the outer boundary. 0 disables.",
    },
  },
}

-- -------------------------
-- physics
-- -------------------------
-- Should these be required?
schema.physics = {
  radiation = {
    type = "bool",
    default = false,
    doc = "Enable radiation transport.",
  },
  gravity = {
    type = "bool",
    default = false,
    doc = "Enable gravitational source terms.",
  },
  composition = {
    type = "bool",
    default = false,
    doc = "Enable multi-species composition.",
  },
  ionization = {
    type = "bool",
    default = false,
    doc = "Enable Saha ionization. Requires composition = true.",
  },
  heating = {
    type = "bool",
    default = false,
    doc = "Enable nuclear heating sources.",
  },
  engine = {
    type = "bool",
    default = false,
    doc = "Enable energy injection engine.",
  },
  mix = {
    type = "bool",
    required = true,
    doc = "Enable the Duffell (2016) Rayleigh-Taylor mixing model. See the [mix] block.",
  },
}

-- -------------------------
-- basis
-- -------------------------
schema.basis = {
  nnodes = {
    type = "double",
    required = true,
    doc = "Number of DG nodes per cell.",
  },
}

-- -------------------------
-- time
-- -------------------------
schema.time = {
  t_end = {
    type = "double",
    required = true,
    doc = "End time of the simulation.",
  },
  nlim = {
    type = "double",
    default = -1,
    doc = "Maximum number of cycles. -1 for unlimited.",
  },
  integrator = {
    type = "string",
    required = true,
    doc = "Time integration method. Explicit: 'EX_SSPRK11', 'EX_SSPRK22', 'EX_SSPRK33', 'EX_SSPRK52', 'EX_SSPRK53', 'EX_SSPRK54'. IMEX: 'IMEX_SSPRK11', 'IMEX_SSPRK22_DIRK', 'IMEX_ARK32_ESDIRK', 'IMEX_PDARS_ESDIRK', 'IMEX_ARS222', 'IMEX_ARS443'. An implicit package (radiation.implicit = true) needs an IMEX method. See the time integration page of the documentation.",
  },
  max_step_retries = {
    type = "int",
    default = 6,
    doc = "Maximum number of times a step whose implicit solve fails at any stage is rejected and retried at a smaller dt before the run aborts. 0 disables retries. Must be >= 0.",
  },
  rejection_cap_factor = {
    type = "double",
    default = 0.8,
    doc = "After a rejected step at dt_fail, later steps are capped at this fraction of dt_fail. The cap relaxes by rejection_cap_relax per accepted step. Must be in (0, 1]; 1 disables the cap.",
  },
  rejection_cap_relax = {
    type = "double",
    default = 1.01,
    doc = "Factor by which the rejection cap on dt grows after each accepted step. Must be >= 1.",
  },
  step_retry_factor = {
    type = "double",
    default = 0.5,
    doc = "Factor applied to dt on each step retry. The retry dt is also capped at rejection_cap_factor times the failed dt, so dt shrinks by the smaller of the two factors. Must be in (0, 1).",
  },
}

-- -------------------------
-- eos
-- -------------------------
schema.eos = {
  type = {
    type = "string",
    required = true,
    doc = "Equation of state type. Options:. 'ideal', 'paczynski', 'marshak', 'polytropic'.",
  },
  gamma = {
    type = "double",
    default = 1.4,
    doc = "Adiabatic index. Default: 1.4.",
  },
  temperature_floor = {
    type = "double",
    default = 500.0,
    doc = "Lower end of the Paczynski EOS temperature domain [K]. Must be > 0. Default: 500.",
  },
  k = {
    type = "double",
    required = { when = "eos.type", equals = "polytropic" },
    doc = "Polytropic constant K. Required for polytropic EOS.",
  },
  n = {
    type = "double",
    required = { when = "eos.type", equals = "polytropic" },
    doc = "Polytropic index n. Required for polytropic EOS.",
  },
}

-- -------------------------
-- limiter
-- -------------------------
schema.limiter = {
  slope = {
    method = {
      type = "string",
      default = "minmod",
      options = { "minmod", "moment", "weno" },
      doc = "Slope limiter method. Options: 'minmod', 'moment', 'weno' (experimental).",
    },
    characteristic = {
      type = "bool",
      default = false,
      doc = "Limit the active system in characteristic variables.",
    },
    fluid = {
      enabled = {
        type = "bool",
        default = true,
        doc = "Include the fluid variables in slope limiting.",
      },
    },
    radiation = {
      enabled = {
        type = "bool",
        default = true,
        doc = "Include the radiation variables in slope limiting when radiation physics is active.",
      },
    },
    troubled_cell = {
      enabled = {
        type = "bool",
        default = false,
        doc = "Enable one shared troubled-cell mask for the active slope-limiter system.",
      },
      method = {
        type = "string",
        default = "fu_shu",
        options = { "fu_shu" },
        doc = "Troubled-cell method. The supported value is 'fu_shu'.",
      },
      threshold = {
        type = "double",
        default = 0.05,
        doc = "Fu-Shu troubled-cell threshold.",
      },
    },
    minmod = {
      b_tvd = {
        type = "double",
        default = 1.0,
        doc = "Minmod TVD parameter b.",
      },
      m_tvb = {
        type = "double",
        default = 0.0,
        doc = "Minmod TVB parameter M.",
      },
    },
    moment = {
      b_tvd = {
        type = "double",
        default = 1.0,
        doc = "Moment-limiter TVD parameter b.",
      },
      m_tvb = {
        type = "double",
        default = 0.0,
        doc = "Moment-limiter TVB parameter M.",
      },
    },
    weno = {
      gamma_i = {
        type = "double",
        default = 0.998,
        doc = "WENO central weight.",
      },
      gamma_l = {
        type = "double",
        default = 0.001,
        doc = "WENO left weight.",
      },
      gamma_r = {
        type = "double",
        default = 0.001,
        doc = "WENO right weight.",
      },
      exponent = {
        type = "double",
        default = 2.0,
        doc = "WENO smoothness exponent.",
      },
    },
  },
  bound = {
    fluid = {
      enabled = {
        type = "bool",
        default = true,
        doc = "Enable fluid Zhang-Shu bound enforcement.",
      },
      specific_volume_floor = {
        type = "double",
        default = 1.0e-30,
        doc = "Minimum specific volume.",
      },
      specific_internal_energy_margin = {
        type = "double",
        default = 0.0,
        doc = "Nonnegative margin added to the EOS minimum specific internal energy.",
      },
    },
    radiation = {
      enabled = {
        type = "bool",
        default = true,
        doc = "Enable radiation Zhang-Shu bound enforcement when radiation physics is active.",
      },
      specific_energy_floor = {
        type = "double",
        default = 1.0e-13,
        doc = "Minimum specific radiation energy.",
      },
      flux_factor_max = {
        type = "double",
        default = 1.0 - 1.0e-6,
        doc = "Maximum radiation flux factor. Must be in (0, 1).",
      },
    },
  },
}

-- -------------------------
-- radiation
-- -------------------------
schema.radiation = {
  implicit = {
    type = "bool",
    required = { when = "physics.radiation", is_true = true },
    doc = "Time treatment of the radiation transport. true: implicit, in the implicit radiation solve (needs an IMEX integrator). false: explicit.",
  },
  model = {
    type = "string",
    default = "m1",
    options = { "m1", "m1_sipg" },
    doc = "Radiation transport model. 'm1' uses the pure M1 operator. 'm1_sipg' (the hybrid M1-SIPG model) requires radiation.implicit = true; it fades the M1 nonequilibrium energy flux by the thick weight theta and supplies the diffusion limit with a complete SIPG operator.",
  },
  llf_damping_coefficient = {
    type = "double",
    default = 0.0,
    doc = "Coefficient C in the LLF damping factor 1 / (1 + C tau). Implicit transport requires C = 0.",
  },
  sipg = {
    thick_exponent = {
      type = "int",
      required = { when = "radiation.model", equals = "m1_sipg" },
      doc = "Exponent m in the SIPG thick weight theta = tau^m / (1 + tau^m). Must be >= 2. The usual value is 2.",
    },
    penalty = {
      type = "double",
      required = { when = "radiation.model", equals = "m1_sipg" },
      doc = "Penalty constant C_pen in the SIPG interior penalty. Must be > 0. The value 1 gives the exact two-point diffusion stencil at nnodes = 1.",
    },
    flux_limiter = {
      type = "bool",
      required = { when = "radiation.model", equals = "m1_sipg" },
      doc = "Thick-limit flux limiter: adds the opacity theta |dE/dr| / (3 rho E) to kappa_R in the radiation-matter source, so the diffusive flux does not exceed free streaming across an unresolved front. The usual value is true.",
    },
  },
  timestep = {
    max_fractional_change_e = {
      type = "double",
      required = { when = "radiation.implicit", is_true = true },
      doc = "Maximum allowed fractional change in cell-average radiation energy. Timestep control for implicit transport.",
    },
    max_fractional_change_e_mode = {
      type = "double",
      default = 0.2,
      doc = "Maximum allowed change in the nonconstant radiation-energy polynomial, normalized by the cell-average energy scale.",
    },
    energy_change_scale = {
      type = "double",
      default = 1.0e-10,
      doc = "Specific radiation energy scale used in the implicit transport relative-change timestep controller.",
    },
    max_change_f = {
      type = "double",
      required = { when = "radiation.implicit", is_true = true },
      doc = "Maximum allowed absolute change in radiation reduced flux. Timestep control for implicit transport.",
    },
  },
  newton = {
    report_statistics = {
      type = "bool",
      default = false,
      doc = "Print inner Newton and outer Picard diagnostics to stderr.",
    },
    check_jacobian = {
      type = "bool",
      default = false,
      doc = "Run and print the finite-difference Jacobian diagnostic. This adds residual evaluations and is not suitable for production runs.",
    },
    p0_max_resolves = {
      type = "int",
      default = 4,
      doc = "Maximum re-solves of one implicit stage with order reduction. 0 disables order reduction.",
    },
    p0_lifetime = {
      type = "int",
      default = 32,
      doc = "Number of implicit stages that a cell stays P0 after order reduction. A cell flagged again after its flag expires is reduced again.",
    },
    outer = {
      max_iter = {
        type = "int",
        default = 16,
        doc = "Maximum outer Picard iterations.",
      },
      rtol = {
        type = "double",
        default = 5.0e-3,
        doc = "Tolerance for the largest scaled full residual.",
      },
      atol = {
        type = "double",
        default = 0.0,
        doc = "Absolute scaled residual tolerance added to outer.rtol.",
      },
    },
    inner = {
      max_iter = {
        type = "int",
        default = 16,
        doc = "Maximum inner Newton iterations for each outer Picard iteration.",
      },
      rtol = {
        type = "double",
        default = 1.0e-6,
        doc = "Minimum relative tolerance for the scaled residual for the inner Newton Raphson.",
      },
      rtol_max = {
        type = "double",
        doc = "Initial and maximum inner relative tolerance. If omitted, it equals rtol and disables adaptive forcing. Must be greater than or equal to rtol and less than 1.",
      },
      forcing_factor = {
        type = "double",
        default = 0.5,
        doc = "Factor that converts the refreshed outer residual into the next inner relative tolerance. The result is limited to [rtol, rtol_max]. Must be in (0, 1).",
      },
      atol = {
        type = "double",
        default = 0.0,
        doc = "Absolute scaled RMS residual tolerance added to inner.rtol.",
      },
      step_tol = {
        type = "double",
        default = 1.0e-12,
        doc = "Stagnation limit: the inner solve also stops when the scaled RMS predicted physical correction is below this value. Set it near rounding level.",
      },
      max_line_search = {
        type = "int",
        default = 18,
        doc = "Maximum Armijo backtracking trials per Newton iteration. Each trial halves the step. Must be in [1, 32].",
      },
      armijo = {
        type = "double",
        default = 1.0e-4,
        doc = "Armijo sufficient-decrease coefficient for the scaled residual merit. Must be in (0, 0.5).",
      },
      fraction_to_boundary = {
        type = "double",
        default = 0.99,
        doc = "Fraction of the distance to a realizability bound (flux factor, energy floor, temperature floor) that one Newton step may cover. Must be in (0, 1).",
      },
    },
  },
}

-- -------------------------
-- bc
-- -------------------------
schema.bc = {
  fluid = {
    bc_i = {
      type = "string",
      required = true,
      doc = "Inner fluid boundary condition. Options: 'reflecting', 'outflow', 'surface', 'periodic'.",
    },
    bc_o = {
      type = "string",
      required = true,
      doc = "Outer fluid boundary condition. Options: 'reflecting', 'outflow', 'surface', 'periodic'.",
    },
    surface_pressure_i = {
      type = "number",
      doc = "Prescribed pressure at an inner surface boundary. Defaults to zero.",
    },
    surface_pressure_o = {
      type = "number",
      doc = "Prescribed pressure at an outer surface boundary. Defaults to zero.",
    },
    surface_rarefaction = {
      type = "bool",
      default = false,
      doc = "At a surface boundary, move the face at the acoustic rarefaction velocity v + (p - p_surface) / (rho c) instead of the trace velocity. Default: false.",
    },
  },
  radiation = {
    bc_i = {
      type = "string",
      required = { when = "physics.radiation", is_true = true },
      doc = "Inner radiation boundary condition. Options: 'reflecting', 'interior', 'free_streaming', 'marshak', 'periodic'. 'interior' uses the interior-state physical flux, analogous to fluid outflow but not a no-incoming-characteristics condition.",
    },
    bc_o = {
      type = "string",
      required = { when = "physics.radiation", is_true = true },
      doc = "Outer radiation boundary condition. Options: 'reflecting', 'interior', 'free_streaming', 'marshak', 'periodic'. 'interior' uses the interior-state physical flux, analogous to fluid outflow but not a no-incoming-characteristics condition.",
    },
    marshak_incoming_energy_i = {
      type = "number",
      required = { when = "bc.radiation.bc_i", equals = "marshak" },
      doc = "Energy density a T^4 of the isotropic bath outside an inner Marshak boundary. The bath sends the incoming partial flux c E / 4 into the domain. The boundary flux sets the incoming M1 characteristic from this condition and keeps the outgoing characteristic of the interior.",
    },
    marshak_incoming_energy_o = {
      type = "number",
      required = { when = "bc.radiation.bc_o", equals = "marshak" },
      doc = "Energy density a T^4 of the isotropic bath outside an outer Marshak boundary. See marshak_incoming_energy_i.",
    },
  },
}

-- -------------------------
-- output
-- -------------------------
schema.output = {
  basename = {
    type = "string",
    default = "",
    doc = "Optional prefix for HDF5 output filenames; prepended to the problem name.",
  },
  ncycle_out = {
    type = "double",
    default = 100,
    doc = "Number of cycles between stdout output.",
  },
  dt_hdf5 = {
    type = "double",
    doc = "Time interval between HDF5 outputs. Default: t_end / 100.",
  },
  dt_init = {
    type = "double",
    default = 1.0e-16,
    doc = "Initial timestep. Must be > 0.",
  },
  dt_growth_frac = {
    type = "double",
    default = 1.05,
    doc = "Initial timestep growth factor. Must be > 1.",
  },
  dt_fixed = {
    type = "double",
    doc = "Fixed timestep override. Optional.",
  },
  history = {
    fn = {
      type = "string",
      default = "athelas.hst",
      doc = "History output filename.",
    },
    dt = {
      type = "double",
      doc = "Time interval between history writes. Default: dt_hdf5 / 10.",
    },
  },
}

-- -------------------------
-- diagnostics
-- -------------------------
schema.diagnostics = {
  optical_depth = {
    enabled = {
      type = "bool",
      default = false,
      doc = "Enable Rosseland optical depth output integrated inward from the outer boundary.",
    },
  },
  photosphere = {
    enabled = {
      type = "bool",
      default = false,
      doc = "Enable photosphere history tracking from the optical-depth profile.",
    },
    tau = {
      type = "double",
      default = 2.0 / 3.0,
      doc = "Optical-depth threshold used by the photosphere tracker. Must be > 0.",
    },
  },
  shock = {
    enabled = {
      type = "bool",
      default = false,
      doc = "Enable shock history tracking: the innermost and the outermost velocity compression at least min_strength.",
    },
    min_strength = {
      type = "double",
      default = 0.1,
      doc = "Smallest shock strength the tracker reports: the velocity compression across a face or a cell, in units of the local sound speed. Must be > 0.",
    },
  },
  outer_luminosity = {
    enabled = {
      type = "bool",
      default = false,
      doc = "Write the cell-average luminosity of the outermost cell to the history output. Requires physics.radiation = true and mesh.geometry = 'spherical'.",
    },
  },
}

-- -------------------------
-- boxcar
-- -------------------------
schema.boxcar = {
  enabled = {
    type = "bool",
    default = false,
    doc = "Enable boxcar composition smoothing. Requires physics.composition = true.",
  },
  delta_m = {
    type = "double",
    required = { when = "boxcar.enabled", is_true = true },
    doc = "Full width of the boxcar window. Must be > 0.",
  },
  method = {
    type = "string",
    default = "centered",
    options = { "centered", "sweep" },
    doc = "Boxcar algorithm.",
  },
  passes = {
    type = "int",
    default = 4,
    doc = "Number of successive boxcar applications. Must be >= 1.",
  },
  renormalize_totals = {
    type = "bool",
    default = false,
    doc = "Rescale each species to restore its pre-smoothing total mass, then renormalize the simplex. Default: false.",
  },
}

-- -------------------------
-- gravity
-- -------------------------
schema.gravity = {
  model = {
    type = "string",
    doc = "Gravity model. Options: 'constant', 'spherical'.",
    required = { when = "physics.gravity", is_true = true },
  },
  operator_split = {
    type = "bool",
    default = false,
    doc = "Apply gravity as an operator-split source. Uses a self-contained direct source (pointwise g and g*v) instead of the coupled weak form, giving up well-balancing and exact energy conservation. Incompatible with limiter_energy_correction.",
  },
  limiter_energy_correction = {
    type = "bool",
    default = false,
    doc = "Experimental. Return to the fluid the gravitational potential energy that the end-of-step limiter moves by relocating interior mesh nodes.",
  },
  discrete_equilibrium = {
    type = "bool",
    default = false,
    doc = "Correct the initial state to the discrete hydrostatic equilibrium of coupled gravity, P = Pi + c at every node. Sets the specific internal energy at fixed density, with the Saha pressure inversion when ionization is on. With radiation (requires ionization), the M1 closure radiation pressure supports the star and the radiation is kept in LTE with the gas. Not supported with the polytropic EOS.",
  },
  gval = {
    type = "double",
    --    default = 1.0,
    doc = "Acceleration [cm s^-2] for the constant gravity model. Must be > 0.",
    required = { when = "gravity.model", equals = "constant" },
  },
}

-- -------------------------
-- composition
-- -------------------------
-- -------------------------
-- mix
-- -------------------------
schema.mix = {
  model = {
    type = "string",
    default = "duffell",
    options = { "duffell" },
    doc = "Mixing model. 'duffell': the Duffell (2016) kappa model, with diffusivity eta = C kappa c_s r.",
  },
  A = {
    type = "double",
    default = 1.0e-3,
    doc = "Growth seed constant A. Must be >= 0. The default is the 3D calibration (A = 1e-3, B = 2.5, C = 0.2, D = 2).",
  },
  B = {
    type = "double",
    default = 2.5,
    doc = "Growth rate constant B. Must be >= 0.",
  },
  C = {
    type = "double",
    default = 0.2,
    doc = "Diffusivity constant C in eta = C kappa c_s r. Must be >= 0.",
  },
  D = {
    type = "double",
    default = 2.0,
    doc = "Decay constant D. Must be >= 0.",
  },
  cfl = {
    type = "double",
    default = 1.0,
    doc = "CFL number of the mixing package, in (0, 1]. It replaces problem.cfl for mixing. The diffusive step is cfl times the stability limit 2 / lambda, with 2 a lower bound on the real stability interval of the integrators and lambda the Gershgorin bound on the largest eigenvalue of the mixing operator; the kappa source step is cfl / (B Gamma + D c_s / l).",
  },
  mix_mass = {
    type = "bool",
    default = true,
    doc = "Mix the specific volume (mass mixing). The other mixed quantities are the velocity, the specific total fluid energy, the specific radiation energy (with radiation), the mass fractions, the tracers, and kappa.",
  },
  length_scale = {
    type = "double",
    default = 0.0,
    doc = "Length l [cm] in eta = C kappa c_s l and in the decay D kappa c_s / l. Required (> 0) in planar geometry. In spherical geometry 0 (the default) uses the radius; a value > 0 replaces the radius (for verification problems).",
  },
  penalty = {
    type = "double",
    default = 1.0,
    doc = "Penalty constant C_pen of the SIPG mixing operator. Must be > 0. The value 1 gives the exact two-point stencil at nnodes = 1.",
  },
}

schema.composition = {
  ncomps = {
    type = "int",
    required = { when = "physics.composition", is_true = true },
    doc = "Number of composition species.",
  },
}

-- -------------------------
-- ionization
-- -------------------------
schema.ionization = {
  fn_ionization = {
    type = "string",
    required = { when = "physics.ionization", is_true = true },
    doc = "Path to ionization atomic data file.",
  },
  fn_degeneracy = {
    type = "string",
    required = { when = "physics.ionization", is_true = true },
    doc = "Path to degeneracy factors atomic data file.",
  },
  saha_species = {
    type = "table",
    required = { when = "physics.ionization", is_true = true },
    doc = "List of {Z, A} species selectors for the detailed Saha solver. All other atomic species use the More finite-temperature Thomas-Fermi mean-charge model.",
  },
}

-- -------------------------
-- heating
-- -------------------------
schema.heating = {
  nickel = {
    enabled = {
      type = "bool",
      required = { when = "physics.heating", is_true = true },
      doc = "Enable Ni56 decay heating.",
    },
    model = {
      type = "string",
      required = { when = "physics.heating", is_true = true },
      doc = "Nickel heating model. Options: 'full_trapping' (all decay energy deposited locally) or 'gray_escape' (positrons deposited locally; gamma rays deposited locally with fraction 1 - P_esc from an absorption-only gray opacity).",
    },
    n_angles = {
      type = "int",
      required = { when = "heating.nickel.model", equals = "gray_escape" },
      doc = "Number of directions in the gray_escape escape probability: the midpoints of equal bins in theta on [0, pi]. Must be > 0.",
    },
    n_shells = {
      type = "int",
      doc = "Number of radial shells in the gray_escape optical depth. Consecutive elements merge into shells with the volume-weighted kappa_gamma rho. The cost per ray is proportional to n_shells. Default: mesh.nx (one shell per element). Must be in [1, mesh.nx].",
    },
    operator_split = {
      type = "bool",
      default = false,
      doc = "Apply nickel heating as operator-split source.",
    },
    cfl = {
      type = "double",
      default = 0.5,
      doc = "Nickel heating CFL coefficient. Limits the heating source to changing the specific internal energy by this fraction per step: dt <= cfl * min(sie / q_heating). Must be > 0.",
    },
  },
}

-- -------------------------
-- engine
-- -------------------------
schema.engine = {
  thermal = {
    enabled = {
      type = "bool",
      required = { when = "physics.engine", is_true = true },
      doc = "Enable thermal energy injection engine.",
    },
    mode = {
      type = "string",
      required = { when = "engine.thermal.enabled", is_true = true },
      doc = "Injection mode. Options: 'direct', 'asymptotic'.",
    },
    energy = {
      type = "double",
      required = { when = "engine.thermal.enabled", is_true = true },
      doc = "Total injected energy in erg.",
    },
    tend = {
      type = "double",
      required = { when = "engine.thermal.enabled", is_true = true },
      doc = "End time for energy injection. Must be > 0.",
    },
    ratio_time = {
      type = "double",
      default = 100.0,
      doc = "Factor by which the thermal engine's deposition rate decays over the injection window, so c = ln(ratio_time) / tend. Must be > 1.",
    },
    ratio_mass = {
      type = "double",
      default = 100.0,
      doc = "Factor by which the thermal engine's deposition profile decays across the injection region, so a = ln(ratio_mass) / mend. Must be > 1.",
    },
    mend = {
      type = "double",
      required = { when = "engine.thermal.enabled", is_true = true },
      doc = "Mass coordinate of injection upper boundary in Msun. Must be > 0.",
    },
    operator_split = {
      type = "bool",
      default = false,
      doc = "Apply engine as operator-split source.",
    },
  },
}

-- -------------------------
-- opacity
-- -------------------------
schema.opacity = {
  type = {
    type = "string",
    required = { when = "physics.radiation", is_true = true },
    options = { "tabular", "constant", "powerlaw" },
    doc = "Opacity model. Options: 'tabular', 'constant', 'powerlaw'.",
  },
  filename = {
    type = "string",
    required = { when = "opacity.type", equals = "tabular" },
    doc = "Path to tabular opacity HDF5 file.",
  },
  base_metallicity = {
    type = "double",
    doc = "Tabular opacity only. Largest metallicity of the table lookup -- metals above it are counted as helium.",
  },
  kR = {
    type = "double",
    required = { when = "opacity.type", equals = "constant" },
    doc = "Rosseland mean opacity (cm^2/g). Required for constant and powerlaw.",
  },
  kP = {
    type = "double",
    required = { when = "opacity.type", equals = "constant" },
    doc = "Planck mean opacity (cm^2/g). Required for constant and powerlaw.",
  },
  rho_exp = {
    type = "double",
    required = { when = "opacity.type", equals = "powerlaw" },
    doc = "Density exponent for powerlaw opacity.",
  },
  t_exp = {
    type = "double",
    required = { when = "opacity.type", equals = "powerlaw" },
    doc = "Temperature exponent for powerlaw opacity.",
  },
  kR_offset = {
    type = "double",
    default = 0.0,
    doc = "Rosseland opacity additive offset. Powerlaw only.",
  },
  kP_offset = {
    type = "double",
    default = 0.0,
    doc = "Planck opacity additive offset. Powerlaw only.",
  },
  floors = {
    type = {
      type = "string",
      default = "core_envelope",
      options = { "core_envelope", "constant" },
      doc = "Opacity floor model. Options: 'core_envelope', 'constant'.",
    },
    core_rosseland = {
      type = "double",
      default = 0.24,
      doc = "Core Rosseland floor. Used with core_envelope model.",
    },
    core_planck = {
      type = "double",
      default = 0.24,
      doc = "Core Planck floor. Used with core_envelope model.",
    },
    env_rosseland = {
      type = "double",
      default = 0.01,
      doc = "Envelope Rosseland floor. Used with core_envelope model.",
    },
    env_planck = {
      type = "double",
      default = 0.01,
      doc = "Envelope Planck floor. Used with core_envelope model.",
    },
    rosseland = {
      type = "double",
      default = 1.0e-3,
      doc = "Rosseland floor value. Used with constant floor model.",
    },
    smoothing = {
      type = "double",
      default = 1.0e-2,
      doc = "Width of the smooth blend replacing max(floor, kappa). Set to 0 for the hard max.",
    },
    planck = {
      type = "double",
      default = 1.0e-3,
      doc = "Planck floor value. Used with constant floor model.",
    },
  },
}

return schema
