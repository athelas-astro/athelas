-- Nonlinear radiation diffusion pulse (Barenblatt solution) with
-- kappa = k T^-3
local config = {}

local c = 2.99792458e10
local a = 7.5657332502800007e-15

local rho = 1.0
local T_center = 1.0e6
local r_front = 0.3
-- rho kappa = 50 / cm at T_center. The flux factor at the front is then
-- 0.89 / (rho kappa r_front) = 0.06, and the center cell has tau_K = 0.1.
local kR = 50.0 / rho * T_center ^ 3
local t_exp = -3.0

-- Similarity start time for d = 1. The run ends when the front reaches
-- r_end, at (t0 + t_end) / t0 = (r_end / r_front)^(1 / alpha).
local n = -t_exp / 4.0
local K = c / (6.0 * rho * kR * a ^ n)
local alpha = 1.0 / (n + 2.0)
local t0 = alpha * n * r_front ^ 2 / (2.0 * K * (a * T_center ^ 4) ^ n)
local r_end = 0.65

config.problem = {
  name = "barenblatt",
  cfl = 0.3,
  params = {
    rho = rho,
    T_center = T_center,
    r_front = r_front,
    T_floor = T_center / 100.0,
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
  radiation = true,
  gravity = false,
  composition = false,
  ionization = false,
  heating = false,
  engine = false,
  mix = false,
}

config.time = {
  t_end = t0 * ((r_end / r_front) ^ (1.0 / alpha) - 1.0),
  nlim = -1,
  integrator = "IMEX_ARK32_ESDIRK",
}

config.basis = {
  nnodes = 3,
}

config.bc = {
  fluid = {
    bc_i = "reflecting",
    bc_o = "reflecting",
  },
  radiation = {
    bc_i = "reflecting",
    bc_o = "reflecting",
  },
}

config.output = {
  basename = "barenblatt",
  ncycle_out = 50,
  dt_hdf5 = config.time.t_end / 10.0,
  dt_init = 1.0e-3 * t0,
  dt_growth_frac = 1.2,

  history = {
    fn = config.problem.name .. ".hst",
  },
}

config.limiter = {
  slope = {
    fluid = { enabled = true },
    radiation = { enabled = true },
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
  timestep = {
    max_fractional_change_e = 0.05,
    max_change_f = 0.05,
    -- Measure energy changes against 1e-4 of the central energy, so that
    -- the cold background ahead of the front does not limit dt.
    energy_change_scale = 1.0e-4 * a * T_center ^ 4 / rho,
  },
}

config.eos = {
  type = "marshak",
  gamma = 5.0 / 3.0,
}

-- The constant floors are far below every opacity in the problem.
config.opacity = {
  type = "powerlaw",
  kR = kR,
  kP = kR,
  rho_exp = 0.0,
  t_exp = t_exp,
  floors = {
    type = "constant",
    rosseland = 1.0e-30,
    planck = 1.0e-30,
  },
}

return config
