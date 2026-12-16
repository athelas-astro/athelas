-- Verification of the mixing operator: a Gaussian tracer diffuses in a
-- uniform gas at rest with uniform kappa and no kappa source. With a fixed
-- mix.length_scale l, eta = C kappa0 c_s l is constant and the tracer obeys
-- dX/dt = eta Laplacian(X):
--   planar:    X = (s0 / s) exp(-(x - x0)^2 / (2 s^2))
--   spherical: X = (s0 / s)^3 exp(-r^2 / (2 s^2))  (x0 = 0, xl = 0)
-- with s^2 = s0^2 + 2 eta t. Here c_s = sqrt(gamma p0 / rho0) = 1 and
-- eta = 0.1 * 0.0125 * 1 * 1 = 1.25e-3, so s^2 doubles by t = 1.
local config = {}

config.problem = {
  name = "mix_diffusion",
  cfl = 0.5,
  params = {
    profile = "gaussian",
    rho0 = 1.0,
    p0 = 0.6,
    x0 = 0.5,
    sigma0 = 0.05,
    kappa0 = 0.0125,
    tracers = { "gaussian" },
  },
}

config.mesh = {
  geometry = "planar",
  nx = 64,
  xl = 0.0,
  xr = 1.0,
  type = "uniform",
}

config.physics = {
  radiation = false,
  gravity = false,
  composition = false,
  ionization = false,
  heating = false,
  engine = false,
  mix = true,
}

config.mix = {
  -- No sources or decay
  A = 0.0,
  B = 0.0,
  C = 0.1,
  D = 0.0,
  length_scale = 1.0,
}

config.time = {
  t_end = 1.0,
  nlim = -1,
  integrator = "EX_SSPRK33",
}

config.basis = {
  nnodes = 2,
}

config.output = {
  ncycle_out = 100,
  dt_hdf5 = config.time.t_end / 100,
  history = {
    fn = "mix_gaussian.hst",
    dt = config.time.t_end / 1000,
  },
}

config.bc = {
  fluid = { bc_i = "reflecting", bc_o = "reflecting" },
}

config.limiter = {
  slope = {
    method = "minmod",
    troubled_cell = { enabled = false },
  },
}

config.eos = {
  type = "ideal",
  gamma = 5.0 / 3.0,
}

return config
