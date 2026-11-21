local msun = 1.98840987e+33 -- g
local foe = 1.0e51 -- erg
local day = 86400.0 -- s

local config = {}

config.problem = {
  name = "supernova",
  cfl = 0.5,

  -- Parameters unique to a setup.
  params = {
    -- Paths are relative to executable.
    fn_hydro = "../inputs/profiles/profile_hydro.dat",
    fn_comps = "../inputs/profiles/profile_comps.dat",
    mass_cut = 1.4,
    ni_mass = 0.07,
    ni_boundary = 3.0,
  },
}

-- Note: The domain bounds xl and xr are overwritten.
config.mesh = {
  geometry = "spherical",
  nx = 512,
  xl = 100.0,
  xr = 7.0e5,
  variable = "mass", -- radius | mass
  type = "tanh", -- uniform | logarithmic | tanh
  tanh = { inner = 1.0, outer = 4.0 },
}

-- Enable physics units. Their individual controls appear in tables below.
config.physics = {
  radiation = true,
  gravity = true,
  composition = true,
  ionization = true,
  heating = true,
  engine = true,
}

-- Simulation time and integration scheme.
config.time = {
  t_end = 200 * day,
  nlim = -1,
  integrator = "IMEX_ARS222",
}

config.basis = {
  nnodes = 2,
}

config.output = {
  dt_hdf5 = config.time.t_end / 250.0,
  basename = "run",
  ncycle_out = 5,
  dt_growth_frac = 1.05,
  dt_init = 1.0e-16,
  history = {
    fn = config.problem.name .. ".hst",
    dt = config.time.t_end / 10000.0,
  },
}

-- Thermal engine
config.engine = {
  thermal = {
    enabled = true,
    mode = "asymptotic", -- asymptotic | direct
    energy = 1.0 * foe,
    tend = 0.1,
    mend = 0.2,
    ratio_mass = 100.0,
    ratio_time = 100.0,
  },
}

-- Set the number of compositional species. Must match number of columns
-- in the input profile (checked).
config.composition = {
  ncomps = 21,
}

config.boxcar = {
  enabled = true,
  delta_m = 0.4 * msun,
  passes = 4,
  renormalize_totals = false,
  method = "sweep", -- "sweep" | "centered"
}

config.ionization = {
  fn_ionization = "../data/atomic_data_ionization.dat",
  fn_degeneracy = "../data/atomic_data_degeneracy_factors.dat",
  saha_species = { { 1, 1 }, { 2, 4 }, { 6, 12 }, { 8, 16 } },
}

config.bc = {
  fluid = {
    bc_i = "reflecting",
    bc_o = "surface",
    -- Fill the surface ghost by extrapolating the interior gradient.
    surface_ghost_extrapolate = true,
    -- Acoustic rarefaction velocity v + p/(rho c) at the surface face.
    surface_rarefaction = true,
  },
  radiation = { bc_i = "reflecting", bc_o = "free_streaming" },
}

config.limiter = {
  slope = {
    method = "minmod",
    characteristic = false,
    fluid = { enabled = true },
    radiation = { enabled = true },
    troubled_cell = {
      enabled = false,
      method = "fu_shu",
      threshold = 0.05,
    },
    minmod = { b_tvd = 1.0, m_tvb = 0.0 },
    -- moment = { b_tvd = 1.0, m_tvb = 0.0 },
  },
}

config.radiation = {
  discretization = "implicit",
  timestep = {
    max_fractional_change_e = 0.075,
    max_fractional_change_e_mode = 0.075,
    max_change_f = 0.05,
    energy_change_scale = 1.0e12,
  },
  model = "m1_sipg",
  llf_damping_coefficient = 0.0,
  newton = {
    report_statistics = false,
    check_jacobian = false,
    outer = {
      max_iter = 64,
      rtol = 1.0e-3,
    },
    inner = {
      max_iter = 16,
      -- Start at rtol_max while the transport coefficients are provisional.
      -- Tighten toward rtol only when the refreshed outer residual requires
      -- it.
      rtol = 1.0e-4,
      rtol_max = 1.0e-3,
      forcing_factor = 0.5,
      step_tol = 1.0e-12,
    },
  },
}

config.heating = {
  nickel = {
    enabled = true,
    model = "full_trapping",
    operator_split = false,
    cfl = 0.4, -- must be small (~0.1) for operator split heating
  },
}

config.gravity = {
  model = "spherical",
  operator_split = false,
  limiter_energy_correction = true,
}

config.eos = {
  type = "paczynski",
  temperature_floor = 10.0,
}

config.opacity = {
  type = "tabular",
  filename = "../data/opac_op.h5",
  -- Initial metallicity of the progenitor. Metals above it (the C/O core)
  -- are counted as helium in the table lookup.
  base_metallicity = 0.0143,
  floors = {
    type = "core_envelope",
    core_rosseland = 0.24,
    core_planck = 0.24,
    env_rosseland = 0.01,
    env_planck = 0.01,
  },
}

-- Useful diagnostics: optical depth calculation, shock & photosphere detectors,
-- and the luminosity that leaves the grid
config.diagnostics = {
  optical_depth = {
    enabled = true,
  },
  photosphere = {
    enabled = true,
    tau = 2.0 / 3.0, -- We can choose the value of tau for the photosphere.
  },
  shock = {
    enabled = true,
    min_strength = 0.1,
  },
  outer_luminosity = {
    enabled = true,
  },
}

return config
