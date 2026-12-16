local config = {}

config.problem = {
  name = "rad_linear_wave",
  cfl = 0.8,
  params = {
    v0 = 1.0e7,
    rho = 1.0,
    amp = 1.0,
    perturbation = 1.0e-4,
    mode = 2,
    T_gas = 1.0e6,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 12,
  xl = 0.0,
  xr = 1.0,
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
  t_end = 2.0e-11,
  nlim = -1,
  integrator = "IMEX_ARS222",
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
    bc_i = "reflecting",
    bc_o = "reflecting",
  },
}

config.output = {
  basename = "restart_rad",
  dt_hdf5 = 1.0e-11,
  dt_init = 2.0e-13,
  dt_growth_frac = 1.3,
  ncycle_out = 1000,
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
    max_fractional_change_e = 0.1,
    max_change_f = 0.1,
    energy_change_scale = 1.0e-12,
  },
  newton = {
    outer = {
      max_iter = 4,
      rtol = 1.0e-10,
    },
    inner = {
      max_iter = 16,
      rtol = 1.0e-10,
    },
  },
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

config.opacity = {
  type = "constant",
  kP = 0.1,
  kR = 10.0,
}

return config
