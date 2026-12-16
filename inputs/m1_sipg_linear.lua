local config = {}

config.problem = {
  name = "rad_linear_wave",
  cfl = 0.8,
  params = {
    v0 = 0.0,
    rho = 1.0,
    amp = 1.0,
    perturbation = 1.0e-4,
    mode = 2,
    T_gas = 1.0e6,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 64,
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
  t_end = 6.671281903963041e-12,
  nlim = -1,
  integrator = "IMEX_ARS222",
}

config.basis = {
  nnodes = 2,
}

config.bc = {
  fluid = {
    bc_i = "reflecting",
    bc_o = "reflecting",
  },
  radiation = {
    bc_i = "reflecting",
    bc_o = "reflecting",
  },
}

config.output = {
  basename = "m1_sipg_linear_transition_p1_static",
  dt_hdf5 = config.time.t_end / 20.0,
  dt_init = config.time.t_end / 80.0,
  dt_fixed = config.time.t_end / 80.0,
  ncycle_out = 20,
  history = {
    fn = "m1_sipg_linear_transition_p1_static.hst",
    dt = config.time.t_end / 80.0,
  },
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
    inner = {
      max_iter = 12,
      rtol = 1.0e-11,
    },
  },
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

config.opacity = {
  type = "constant",
  kP = 0.0,
  kR = 128.0,
}

return config
