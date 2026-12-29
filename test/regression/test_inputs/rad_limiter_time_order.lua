-- Coarse cosine mode of the radiation energy near the thin limit, for the time
-- order of the thick flux limiter. The energy changes by a large factor from
-- cell to cell at a node optical depth of one, so the limiter is active.
local config = {}

local c = 2.99792458e10
local a = 7.5657332502800007e-15

local nx = 16
local nnodes = 2
local rho = 1.0e-4
local T_gas = 1.0e6
local dr = 1.0 / nx
-- rho kappa dr / nnodes = 1
local kappa = nnodes / (rho * dr)

config.problem = {
  name = "rad_diffusion",
  cfl = 0.8,
  params = {
    profile = "mode",
    velocity_profile = "sine",
    v0 = 0.03 * c,
    rho = rho,
    amp = a * T_gas ^ 4,
    perturbation = 0.9,
    mode = 4,
    T_gas = T_gas,
  },
}

config.mesh = {
  geometry = "planar",
  nx = nx,
  xl = 0.0,
  xr = 1.0,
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
  t_end = 8.0 * dr / c, -- 8 light-crossing times of a cell
  nlim = -1,
  integrator = "IMEX_ARS443",
}

config.basis = { nnodes = nnodes }

config.bc = {
  fluid = { bc_i = "reflecting", bc_o = "reflecting" },
  radiation = { bc_i = "reflecting", bc_o = "reflecting" },
}

config.output = {
  basename = "rad_limiter",
  dt_hdf5 = config.time.t_end,
  ncycle_out = 100000,
  -- The test sets the step.
  dt_fixed = config.time.t_end / 256,
}

config.limiter = {
  slope = {
    fluid = { enabled = false },
    radiation = { enabled = false },
  },
}

config.radiation = {
  implicit = true,
  model = "m1_sipg",
  sipg = {
    penalty = 1.0,
    thick_exponent = 2,
    flux_limiter = true,
  },
  llf_damping_coefficient = 0.0,
  timestep = {
    max_fractional_change_e = 0.2,
    max_change_f = 0.2,
    energy_change_scale = 1.0e-12,
  },
  newton = {
    inner = { max_iter = 40, rtol = 1.0e-12 },
    outer = { max_iter = 60, rtol = 1.0e-10 },
  },
}

config.eos = { type = "ideal", gamma = 5.0 / 3.0 }

config.opacity = { type = "constant", kP = kappa, kR = kappa }

return config
