local config = {}

config.problem = {
  name = "rad_shock",
  cfl = 0.5,

  -- Mach 5 radiative shock (Lowrie & Edwards 2008; Ferguson, Morel &
  -- Lowrie 2017): rho0 = 1 g/cm^3, T0 = 100 eV, gamma = 5/3, and a
  -- constant cross section sigma_a = sigma_t = 577.35 / cm. vL is 5 times
  -- the upstream sound speed. The downstream state (rhoR, T_R, vR)
  -- satisfies the radiative jump conditions for the upstream state, with
  -- E = a T^4 on both sides (see test/regression/rad_shock_integrals.py).
  --
  -- The shock is supercritical: the precursor heats the gas ahead of the
  -- shock to near T_R. The downstream gas supplies the energy of the
  -- precursor and cannot leave the Lagrangian domain, so the shock moves
  -- slowly to the right. In the frame of the shock the structure becomes
  -- steady. The upstream boundary moves right at vL: t_end keeps it out of
  -- the precursor.
  params = {
    vL = 6.3158593972e+07,
    vR = 1.7571471185e+07,
    rhoL = 1.0,
    rhoR = 3.5943828100e+00,
    T_L = 1.16045181e+06,
    T_R = 9.9491360219e+06,
    x_d = 0.0,
  },
}

config.mesh = {
  geometry = "planar",
  nx = 1872,
  xl = -0.25,
  xr = 0.03,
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
  t_end = 3.0e-9,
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
    bc_i = "interior",
    bc_o = "interior",
  },
}

config.output = {
  basename = "rad_shock_mach5",
  ncycle_out = 100,
  dt_hdf5 = 2.5e-10,
  dt_growth_frac = 1.01,
  dt_init = 1.0e-20,
  history = {
    fn = "rad_shock_mach5.hst",
  },
}

config.limiter = {
  slope = {
    method = "minmod",
  },
}

config.radiation = {
  model = "m1_sipg",
  sipg = {
    penalty = 1.0,
    thick_exponent = 2,
    flux_limiter = true,
  },
  implicit = true,
  timestep = {
    max_fractional_change_e = 0.025,
    max_change_f = 0.1,
  },
  newton = {
    report_statistics = false,
    outer = {
      max_iter = 16,
      rtol = 1.0e-8,
    },
    inner = {
      max_iter = 32,
      rtol = 1.0e-8,
      step_tol = 1.0e-12,
    },
  },
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

config.opacity = {
  -- kappa = 577.35 / rho: the cross section kappa rho is constant.
  type = "powerlaw",
  kP = 577.35,
  kR = 577.35,
  rho_exp = -1.0,
  t_exp = 0.0,
}

return config
