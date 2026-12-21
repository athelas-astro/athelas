local config = {}

config.problem = {
  name = "ejecta_csm",
  cfl = 0.5,
  params = {
    rstar = 0.01,
    vmax = math.sqrt(10.0 / 3.0),
    -- The problem defines the grid: n_ejecta cells linear in radius in the
    -- ejecta, the rest linear in enclosed mass in the CSM. mesh.variable is
    -- not used. The CSM cells use the volume map, so their nodes have equal
    -- masses.
    mesh_override = true,
    n_ejecta = 256,
  },
}

config.mesh = {
  geometry = "spherical",
  nx = 1024,
  xl = 0.0,
  xr = 1.2,
  variable = "mass",
  type = "uniform",
  tanh = { inner = 4.0, outer = 0.0 },
}

config.physics = {
  radiation = false,
  gravity = false,
  composition = false,
  ionization = false,
  heating = false,
  engine = false,
  mix = true,
}

config.basis = {
  nnodes = 3,
}

config.mix = {
  A = 1.18e-5,
  B = 1.2,
  C = 0.102,
  D = 0.0,
}

config.bc = {
  fluid = {
    bc_i = "reflecting",
    bc_o = "outflow",
  },
}

config.output = {
  ncycle_out = 100,
  dt_growth_frac = 1.01,
  history = {
    fn = "ejecta_csm.hst",
    dt = 0.001,
  },
}

config.limiter = {
  slope = {
    method = "moment",
    troubled_cell = {
      enabled = false,
      method = "fu_shu",
      threshold = 0.10,
    },
  },
}

config.time = {
  t_end = 1.0,
  nlim = -1,
  integrator = "EX_SSPRK33",
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

return config
