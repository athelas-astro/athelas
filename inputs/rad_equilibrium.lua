local config = {}

config.problem = {
  name = "rad_equilibrium",
  cfl = 0.8,
  params = {
    v0 = 0.0,
    logrho = -7.0,
    logE_gas = 10.0,
    logE_rad = 12.0,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 2,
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
  t_end = 1.0e-07,
  nlim = -1,
  -- integrator = "IMEX_SSPRK11",
  integrator = "IMEX_ARS222",
}

config.basis = {
  nnodes = 3,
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
  dt_growth_frac = 1.005,
  history = {
    fn = "rad_equilibrium.hst",
  },
}

config.limiter = {
  slope = {
    method = "minmod",
  },
}

config.radiation = {
  implicit = true,
  timestep = {
    max_fractional_change_e = 0.01,
    max_change_f = 0.01,
  },
  newton = {
    report_statistics = false,
    check_jacobian = false,
    outer = {
      max_iter = 64,
      rtol = 1.0e-10,
    },
    inner = {
      max_iter = 16,
      rtol = 1.0e-10,
      rtol_max = 1.0e-8,
      forcing_factor = 0.1,
      step_tol = 1.0e-12,
    },
  },
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

config.opacity = {
  type = "powerlaw",
  kP = 4.0e-08,
  kR = 4.0e-08,
  rho_exp = -1.0,
  t_exp = 0.0,
}

return config
