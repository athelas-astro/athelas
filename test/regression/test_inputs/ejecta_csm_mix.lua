-- Duffell (2016) Test 1 with the Rayleigh-Taylor mixing model: cold ejecta
-- (M = 1, E = 1) inside r = 0.01 expand into a uniform CSM (rho = 1). The
-- tracer "ejecta" marks the ejecta. The CSM cells are uniform in enclosed
-- mass and use the volume map, so their nodes have equal masses.
local config = {}

config.problem = {
  name = "ejecta_csm",
  cfl = 0.5,
  params = {
    rstar = 0.01,
    vmax = math.sqrt(10.0 / 3.0),
    mesh_override = true,
    n_ejecta = 64,
    tracers = { "ejecta" },
  },
}

config.mesh = {
  geometry = "spherical",
  nx = 256,
  xl = 0.0,
  xr = 1.2,
  variable = "radius",
  type = "uniform",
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

-- The 2D calibration of Duffell (2016), for verification against that paper.
config.mix = {
  A = 1.18e-5,
  B = 1.2,
  C = 0.102,
  D = 0.0,
}

config.basis = {
  nnodes = 2,
}

config.bc = {
  fluid = {
    bc_i = "reflecting",
    bc_o = "outflow",
  },
}

config.output = {
  ncycle_out = 10000,
  dt_hdf5 = 1.0,
  dt_growth_frac = 1.01,
  history = {
    fn = "ejecta_csm_mix.hst",
    dt = 0.01,
  },
}

config.limiter = {
  slope = {
    method = "moment",
    troubled_cell = {
      enabled = false,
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
