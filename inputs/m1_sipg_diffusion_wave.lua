-- Smooth thick P1 diffusion wave for interactive M1-SIPG validation.
local config = {}

config.problem = {
  name = "rad_diffusion",
  cfl = 0.8,
  params = {
    profile = "mode",
    v0 = 0.0,
    rho = 1.0,
    amp = 1.0,
    perturbation = 1.0e-3,
    mode = 1,
    T_gas = 1.0e6,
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
  t_end = 2.0e-8,
  nlim = -1,
  integrator = "IMEX_ARS222",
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
    bc_i = "reflecting",
    bc_o = "reflecting",
  },
}

config.output = {
  basename = "m1_sipg_diffusion_wave_p1",
  dt_hdf5 = config.time.t_end / 20.0,
  dt_init = 1.0e-10,
  dt_growth_frac = 1.2,
  ncycle_out = 20,
  history = {
    fn = "m1_sipg_diffusion_wave_p1.hst",
    dt = config.time.t_end / 100.0,
  },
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
    inner = {
      max_iter = 10,
      rtol = 1.0e-10,
    },
  },
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

config.opacity = {
  type = "constant",
  kP = 0.0,
  kR = 6400.0,
}

return config
