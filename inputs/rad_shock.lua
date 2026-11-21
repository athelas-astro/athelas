local config = {}

config.problem = {
  name = "rad_shock",
  cfl = 0.5,

  params = {
    vL = 5.19e+07,
    vR = 1.73e+07,
    rhoL = 5.69,
    rhoR = 17.1,
    T_L = 2.18e+06,
    T_R = 7.98e+06,
    x_d = 0.0132,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 512,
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
}

config.time = {
  t_end = 2.0e-10,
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
  ncycle_out = 100,
  dt_growth_frac = 1.01,
  dt_init = 1.0e-20,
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
  model = "m1_sipg",
  discretization = "implicit",
  timestep = {
    max_fractional_change_e = 0.025,
    max_change_f = 0.1,
  },
  newton = {
    report_statistics = false,
    outer = {
      max_iter = 16,
      rtol = 1.0e-8,
    },
    inner = {
      max_iter = 32,
      rtol = 1.0e-8,
      step_tol = 1.0e-12,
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
