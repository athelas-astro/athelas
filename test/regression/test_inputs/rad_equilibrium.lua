local config = {}

config.problem = {
  name = "rad_equilibrium",
  cfl = 0.9,

  params = {
    v0 = 0.0,
    logrho = -7.0,
    logE_gas = 10.0,
    logE_rad = 12.0,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 1,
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
  integrator = "IMEX_ARS222",
}

config.basis = {
  nnodes = 3,
}

-- A closed box: reflecting walls keep the total energy of the zone.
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
  ncycle_out = 100,
}

config.limiter = {
  slope = {
    method = "minmod",
  },
}

config.radiation = {
  implicit = false,
}

config.eos = {
  type = "ideal",
  gamma = 1.66666666666667,
}

config.opacity = {
  type = "powerlaw",
  kP = 4.000000e-08,
  kR = 4.000000e-08,
  rho_exp = -1.0,
  t_exp = 0.0,
}

return config
