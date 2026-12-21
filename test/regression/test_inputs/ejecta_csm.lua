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
  nx = 512,
  xl = 0.0,
  xr = 1.25,
  variable = "radius",
  type = "tanh",
  tanh = { inner = 4.0, outer = 0.0 },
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
  ncycle_out = 100,
  history = {
    fn = "ejecta_csm.hst",
    dt = 0.001,
  },
}

config.limiter = {
  slope = {
    method = "moment",
  },
}

config.time = {
  t_end = 0.1,
  nlim = -1,
  integrator = "EX_SSPRK33",
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

return config
