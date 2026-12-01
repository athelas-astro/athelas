local config = dofile("../inputs/sod.lua")
-- NOTE: This relies on the path. We may want to embed this logic into the C++.

-- Override key pieces
config.mesh.xr = 1.0
config.mesh.nx = 2048

config.problem.params = {
  vL = -2.0,
  vR = 2.0,
  rhoL = 1.0,
  rhoR = 1.0,
  pL = 0.4,
  pR = 0.4,
  x_d = 0.5,
}

config.basis.nnodes = 3
config.time.integrator = "EX_SSPRK54"

config.limiter = {
  slope = {
    method = "minmod",
    troubled_cell = { enabled = true, threshold = 0.1 },
    minmod = { m_tvb = 5.0 },
  },
}

return config
