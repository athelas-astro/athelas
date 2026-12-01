local config = dofile("../inputs/sod.lua")
-- NOTE: This relies on the path. We may want to embed this logic into the C++.

-- Override key pieces. LeBlanc: domain [0, 9], interface at 3, t_end = 6.
config.mesh.xr = 9.0
config.mesh.nx = 1024
config.time.t_end = 6.0
config.output.dt_hdf5 = 0.5
config.problem.params = {
  vL = 0.0,
  vR = 0.0,
  rhoL = 1.0,
  rhoR = 1.0e-3,
  pL = 0.066666667,
  pR = 0.666666667e-10,
  x_d = 3.0,
}

config.basis.nnodes = 2
config.time.integrator = "EX_SSPRK54"
config.eos.gamma = 5.0 / 3.0

return config
