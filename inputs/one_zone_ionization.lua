local config = {}

config.problem = {
  name = "one_zone_ionization",
  cfl = 0.8,

  params = {
    temperature = 20000.0,
    rho = 1.000000e-04,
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
  radiation = false,
  gravity = false,
  composition = true,
  ionization = true,
  heating = false,
  engine = false,
  mix = false,
}

config.basis = {
  nnodes = 1,
}

config.composition = {
  ncomps = 3,
}

config.ionization = {
  fn_ionization = "../data/atomic_data_ionization.dat",
  fn_degeneracy = "../data/atomic_data_degeneracy_factors.dat",
  saha_species = { { 6, 12 } }, --{ { 1, 1 }, { 2, 4 }, { 6, 12 } },
}

config.bc = {
  fluid = {
    bc_i = "outflow",
    bc_o = "outflow",
  },
}

config.output = {
  ncycle_out = 1,
  dt_growth_frac = 1.005,
  history = {
    fn = "one_zone_ionization.hst",
  },
}

config.limiter = {
  slope = {
    fluid = { enabled = false },
  },
}

config.time = {
  t_end = 1.0,
  nlim = 2,
  integrator = "EX_SSPRK11",
}

config.eos = {
  type = "ideal",
  gamma = 1.4,
}

return config
