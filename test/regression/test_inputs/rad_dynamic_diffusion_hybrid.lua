local config = {}

config.problem = {
  name = "rad_diffusion",
  cfl = 0.8,

  params = {
    profile = "pulse",
    v0 = 0.0,
    rho = 8.0,
    background = 7.5657e13,
    amp = 8.32227e13,
    x0 = 0.0,
    width = 2.0e9,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 64,
  xl = -2.0e10,
  xr = 2.0e10,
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
  t_end = 1125.0,
  --t_end = 1500.0,
  nlim = -1,
  integrator = "IMEX_ARS222",
}

config.basis = {
  nnodes = 1,
}

config.bc = {
  fluid = {
    bc_i = "outflow",
    bc_o = "outflow",
  },
  radiation = {
    bc_i = "interior",
    bc_o = "interior",
  },
}

config.output = {
  basename = "rad_dynamic_static",
  dt_hdf5 = config.time.t_end,
  ncycle_out = 1000,
  dt_init = 1.0,
}

config.limiter = {
  slope = {
    fluid = { enabled = false },
    radiation = { enabled = false },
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
    max_fractional_change_e = 0.2,
    max_change_f = 0.2,
    energy_change_scale = 1.0e-12,
  },
  newton = {
    outer = {
      max_iter = 10,
      rtol = 1.0e-8,
    },
    inner = {
      max_iter = 10,
      rtol = 1.0e-10,
    },
  },
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

-- The pulse diffuses by a large fraction of its width before t_end: the
-- variance grows by about 0.4 width^2. Every cell stays optically thick:
-- kappa rho dx is about 125 at nx = 64.
config.opacity = {
  type = "constant",
  kP = 2.5e-8,
  kR = 2.5e-8,
}

return config
