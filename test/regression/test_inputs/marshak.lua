-- Su-Olson Marshak wave with explicit M1 transport (test_marshak.py).
local config = {}

config.problem = {
  name = "marshak",
  cfl = 0.3,

  params = {
    v0 = 0.0,
    rho0 = 10.0,
    T0 = 10000.0,
    epsilon = 1.0,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 128,
  xl = 0.0,
  xr = 0.003466205,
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
  t_end = 5.781e-14, -- tau = eps c kappa rho t = 10
  nlim = -1,
  integrator = "IMEX_ARK32_ESDIRK",
}

config.basis = {
  nnodes = 2,
}

config.bc = {
  fluid = {
    bc_i = "outflow",
    bc_o = "outflow",
  },
  radiation = {
    bc_i = "marshak",
    bc_o = "free_streaming",
    marshak_incoming_energy_i = 1.1113063385e+12,
  },
}

config.output = {
  ncycle_out = 100,
  dt_hdf5 = config.time.t_end,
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
  type = "marshak",
  gamma = 1.66666666666667,
}

config.opacity = {
  type = "constant",
  kP = 577.0,
  kR = 577.0,
}

return config
