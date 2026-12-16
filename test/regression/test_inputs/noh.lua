local config = {}

config.problem = {
  name = "noh",
  cfl = 0.1,

  params = {
    v0 = -1.0,
    rho0 = 1.0,
    p0 = 1.0e-06,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 128,
  xl = 0.0,
  xr = 1.0,
  type = "uniform",
}

config.physics = {
  radiation = false,
  gravity = false,
  composition = false,
  ionization = false,
  heating = false,
  engine = false,
  mix = false,
}

config.basis = {
  nnodes = 2,
}

config.bc = {
  fluid = {
    bc_i = "reflecting",
    bc_o = "surface",
  },
}

config.output = {
  ncycle_out = 100000,
  dt_hdf5 = 1.0,
}

config.limiter = {
  slope = {
    method = "moment",
    characteristic = true,
  },
}

config.time = {
  t_end = 0.5,
  nlim = -1,
  integrator = "EX_SSPRK22",
}

config.eos = {
  type = "ideal",
}

return config
