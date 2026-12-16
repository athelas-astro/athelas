local config = {}

config.problem = {
  name = "rad_smooth_flow",
  cfl = 0.8,
  params = {
    v0 = 5.8e6,
    rho = 1.0e-6,
    T_gas = 1.0e6, -- the radiation starts in LTE, E = a T_gas^4
  },
}

config.mesh = {
  geometry = "planar",
  nx = 64,
  xl = 0.0,
  xr = 2.0e10,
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
  t_end = 200.0,
  nlim = -1,
  integrator = "IMEX_ARS222",
}

config.basis = { nnodes = 2 }

config.bc = {
  fluid = { bc_i = "reflecting", bc_o = "reflecting" },
  radiation = { bc_i = "reflecting", bc_o = "reflecting" },
}

config.output = {
  basename = "rad_smooth_flow",
  dt_hdf5 = config.time.t_end,
  ncycle_out = 100000,
  -- The test scales the step with the cell width: dt = 120 s / nx.
  dt_fixed = 1.875,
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
    inner = { max_iter = 20, rtol = 1.0e-12 },
  },
}

config.eos = { type = "ideal", gamma = 5.0 / 3.0 }

config.opacity = { type = "constant", kP = 2.5e8, kR = 2.5e8 }

return config
