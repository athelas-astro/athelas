-- Static ideal-gas polytrope (gamma = 5/3) for the discrete hydrostatic
-- equilibrium test. The test overrides the structure index and
-- gravity.discrete_equilibrium per case.
local config = {}

local rho_c = 150.0
local poly_k = 1.0e15
local poly_n = 1.5
local p_threshold = poly_k * rho_c ^ (1.0 + 1.0 / poly_n) / 1.0e6

config.problem = {
  name = "hydrostatic_balance",
  cfl = 0.5,

  params = {
    rho_c = rho_c,
    p_threshold = p_threshold,
    k = poly_k,
    n = poly_n,
  },
}

config.mesh = {
  geometry = "spherical",
  nx = 64,
  xl = 0.0,
  xr = 7.0e+08,
  type = "uniform",
}

config.physics = {
  radiation = false,
  gravity = true,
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
    bc_o = "surface",
    surface_pressure_o = p_threshold,
  },
}

config.output = {
  ncycle_out = 100000,
  history = {
    fn = "hydrostatic_balance.hst",
    dt = 1.0,
  },
}

config.limiter = {
  slope = {
    method = "minmod",
    fluid = { enabled = false },
  },
}

config.gravity = {
  model = "spherical",
  discrete_equilibrium = true,
}

config.time = {
  t_end = 10.0,
  nlim = -1,
  integrator = "EX_SSPRK54",
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

return config
