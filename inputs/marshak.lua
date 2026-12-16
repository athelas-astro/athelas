local config = {}

config.problem = {
  name = "marshak",
  cfl = 0.3,

  params = {
    v0 = 0.0,
    rho0 = 10.0,
    T0 = 1.0e4,
    epsilon = 1.0,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 512,
  xl = 0.0,
  xr = 3.466205e-3,
  type = "uniform",
}

config.physics = {
  radiation = true,
  gravity = false,
  composition = false,
  ionization = false,
  heating = false,
  engine = false,
  mix = false,
}

config.time = {
  t_end = 5.781e-14,
  nlim = -1,
  -- integrator = "IMEX_ARS222",
  integrator = "IMEX_ARS222",
  -- integrator = "IMEX_SSPRK11",
}

config.basis = {
  nnodes = 2,
}

config.bc = {
  fluid = {
    bc_i = "outflow",
    bc_o = "outflow",
  },
  radiation = {
    bc_i = "marshak",
    bc_o = "interior",
    marshak_incoming_energy_i = 1.1113063385e12,
  },
}

config.output = {
  ncycle_out = 100,
  dt_growth_frac = 1.01,
  dt_init = 1.0e-18,
  history = {
    fn = config.problem.name .. ".hst",
  },
}

config.limiter = {
  slope = {
    method = "minmod",
  },
}

config.radiation = {
  implicit = true,
  model = "m1_sipg",
  sipg = {
    penalty = 1.0,
    thick_exponent = 2,
    flux_limiter = true,
  },
  llf_damping_coefficient = 0.0,
  timestep = {
    max_fractional_change_e = 0.05,
    max_change_f = 0.05,
  },
  newton = {
    inner = {
      max_iter = 16,
      rtol = 1.0e-7,
    },
  },
}

config.eos = {
  type = "marshak",
  gamma = 5.0 / 3.0, -- default: 1.4
}

config.opacity = {
  type = "constant",
  kP = 577.0, -- cm^2 / g
  kR = 577.0, -- cm^2 / g
}

return config
