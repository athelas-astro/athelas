local config = {}

config.problem = {
  name = "rad_shock",
  cfl = 0.5,

  params = {
    vL = 5.19e+07,
    vR = 1.7294118231e+07,
    rhoL = 5.69,
    rhoR = 1.7075805545e+01,
    T_L = 2.18e+06,
    T_R = 7.9735871443e+06,
    x_d = 0.013,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 256,
  xl = 0.0,
  xr = 0.01575,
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
  t_end = 1.0e-10,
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
    bc_i = "interior",
    bc_o = "interior",
  },
}

config.output = {
  dt_growth_frac = 1.1,
  ncycle_out = 100,
  dt_init = 1.0e-17,
  history = {
    fn = config.problem.name .. ".hst",
  },
}

config.limiter = {
  slope = {
    method = "minmod",
    troubled_cell = { enabled = true, threshold = 0.45 },
    minmod = { m_tvb = 0.5 },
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
  timestep = {
    max_fractional_change_e = 0.05,
    max_change_f = 0.05,
  },
  newton = {
    inner = {
      max_iter = 9,
      rtol = 1.0e-8,
    },
  },
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

config.opacity = {
  type = "constant",
  kP = 577.0,
  kR = 577.0,
}

return config
