local config = {}

config.problem = {
  name = "one_zone_ionization",
  cfl = 0.8,
  params = {
    temperature = 10000.0,
    rho = 2.800000e-09,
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
  nnodes = 2,
}

config.ionization = {
  fn_ionization = "../../../data/atomic_data_ionization.dat",
  fn_degeneracy = "../../../data/atomic_data_degeneracy_factors.dat",
  saha_species = { { 1, 1 }, { 2, 4 }, { 6, 12 } },
}

config.composition = {
  ncomps = 3,
}

config.bc = {
  fluid = {
    bc_i = "outflow",
    bc_o = "outflow",
  },
}

config.output = {
  ncycle_out = 1,
  dt_fixed = 1.0e-4,
  dt_hdf5 = 1.0e-3,
}

config.limiter = {
  slope = {
    fluid = { enabled = false },
  },
}

config.time = {
  t_end = 0.005,
  nlim = 20,
  integrator = "EX_SSPRK11",
}

config.eos = {
  type = "ideal",
  gamma = 1.66666666666667,
}

return config
