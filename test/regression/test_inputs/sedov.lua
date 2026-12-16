local config = {}

config.problem = {
  name = "sedov",
  cfl = 0.25,

  params = {
    v0 = 0.0,
    rho0 = 1.0,
    E0 = 0.5,
  },
}

config.mesh = {
  geometry = "spherical",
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
  nnodes = 3,
}

config.bc = {
  fluid = {
    bc_i = "reflecting",
    bc_o = "outflow",
  },
}

config.output = {
  basename = "regression",
  ncycle_out = 100,
  dt_hdf5 = 0.05,
}

config.limiter = {
  slope = {
    method = "minmod",
    troubled_cell = { enabled = true, threshold = 0.1 },
  },
}

config.time = {
  t_end = 0.05,
  nlim = -1,
  integrator = "EX_SSPRK33",
}

config.eos = {
  type = "ideal",
  gamma = 1.4,
}

return config
