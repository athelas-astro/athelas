local config = {}

config.problem = {
  name = "moving_contact",
  cfl = 0.35,

  params = {
    v0 = 0.1,
    rhoL = 1.4,
    rhoR = 1.0,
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
  nnodes = 1,
}

config.bc = {
  fluid = {
    bc_i = "periodic",
    bc_o = "periodic",
  },
}

config.output = {
  ncycle_out = 100,
  dt_hdf5 = 0.1,
  history = {
    fn = "moving_contact.hst",
  },
}

config.limiter = {
  slope = {
    method = "minmod",
    characteristic = true,
  },
}

config.time = {
  t_end = 1.0,
  nlim = -1,
  integrator = "EX_SSPRK11",
}

config.eos = {
  type = "ideal",
}

return config
