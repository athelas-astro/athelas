local config = {}

config.problem = {
  name = "shocktube",
  cfl = 0.5,

  params = {
    vL = 0.0,
    vR = 0.0,
    rhoL = 1.0,
    rhoR = 0.125,
    pL = 1.0,
    pR = 0.1,
    x_d = 0.5,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 1024,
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

config.time = {
  t_end = 0.2,
  nlim = -1,
  integrator = "EX_SSPRK33",
}

config.basis = {
  nnodes = 3,
}

config.output = {
  ncycle_out = 100,
  dt_hdf5 = 2.5e-2, -- default: 100 outputs
  dt_growth_frac = 1.1,

  history = {
    fn = config.problem.name .. ".hst",
  },
}

config.diagnostics = {
  shock = {
    enabled = true,
  },
}

config.bc = {
  fluid = { bc_i = "outflow", bc_o = "outflow" },
}

config.limiter = {
  slope = {
    method = "moment",
    characteristic = true,
    troubled_cell = { enabled = true, threshold = 0.075 },
    minmod = { m_tvb = 10.0 },
  },
}

config.eos = {
  type = "ideal",
  gamma = 1.4,
}

return config
