#!/usr/bin/env python3
"""Gray M1 reference solution for the Su-Olson Marshak wave.

test_marshak.py calls solve() at run time to make its M1 reference. This
module is an independent finite-volume solver for the same model that Athelas
solves: gray M1 moments with the Levermore closure, Su-Olson coupling to the
material (c_v proportional to T^3, eps = 1), and the characteristic Marshak
inflow boundary.

The solver is not an analytic solution. It shares the closure and the boundary
model with Athelas, so it tests the convergence of the discretization, not the
model. scripts/python/marshak.dat is the analytic non-equilibrium diffusion
solution of the same problem; the M1 and diffusion solutions differ near the
front.

Units: c = 1, x = kappa rho z (mean free paths), tau = c kappa rho t,
U = E / (a T_H^4), V = T^4 / T_H^4, f = F / (c a T_H^4).

Equations:
  U_tau + f_x = V - U
  f_tau + (chi U)_x = -f
  V_tau = U - V

Method:
  - Second-order MUSCL reconstruction (minmod) of U and f.
  - LLF flux with the largest M1 eigenvalue of the two face states, from the
    analytic flux Jacobian of the Levermore closure.
  - SSP-RK2 for transport; Strang splitting with an exact implicit update for
    the linear exchange terms. All steps are equal and end at tau_end.
  - Inner boundary: the outgoing wave keeps its interior amplitude, and the
    incoming amplitude is set by c E_b / 4 + F_b / 2 = c E_inc / 4, with the
    characteristics of the isotropic bath (speeds +/- 1 / sqrt(3)).
  - Outer boundary: zero gradient. At tau = 10 radiation reaches x <= 10.

The front limits the convergence order to about 1.2 to 1.4. The run time
increases as cells^2, because the step is proportional to the cell width.

Usage:
  python marshak_m1_reference.py [--cells 4000] [--output marshak_m1.dat]
"""

import argparse

import numpy as np

T_INITIAL_OVER_T_H = 1.0e4 / 3.481334e6
SQRT3 = np.sqrt(3.0)


def closure(U: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Return the Levermore pressure P = chi U and the largest |eigenvalue| of
  the flux Jacobian [[0, 1], [chi - xi chi', chi']], with xi = f / U.
  """
  xi = np.clip(f / U, -1.0, 1.0)
  xi2 = xi * xi
  root_xi = np.sqrt(4.0 - 3.0 * xi2)
  numerator = 3.0 + 4.0 * xi2
  denominator = 5.0 + 2.0 * root_xi
  chi = numerator / denominator
  dchi = (
    xi
    * (8.0 * denominator + 6.0 * numerator / root_xi)
    / (denominator * denominator)
  )
  discriminant = np.maximum(dchi * dchi + 4.0 * (chi - xi * dchi), 0.0)
  speed = 0.5 * (np.abs(dchi) + np.sqrt(discriminant))
  return chi * U, speed


def minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  return np.where(
    a * b > 0.0, np.copysign(np.minimum(np.abs(a), np.abs(b)), a), 0.0
  )


def marshak_boundary_flux(U: float, f: float) -> tuple[float, float]:
  """Characteristic Marshak flux at the inner boundary for E_inc = 1."""
  a = 1.0 / SQRT3
  w_out = 0.5 * (U - f / a)
  w_in = (0.25 - w_out * (0.25 - 0.5 * a)) / (0.25 + 0.5 * a)
  U_b = w_in + w_out
  f_b = a * (w_in - w_out)
  P_b, _ = closure(np.array([U_b]), np.array([f_b]))
  return f_b, float(P_b[0])


def transport_rate(
  U: np.ndarray, f: np.ndarray, inv_h: float
) -> tuple[np.ndarray, np.ndarray]:
  dU = np.diff(U)
  df = np.diff(f)
  slope_U = np.zeros_like(U)
  slope_f = np.zeros_like(f)
  slope_U[1:-1] = minmod(dU[:-1], dU[1:])
  slope_f[1:-1] = minmod(df[:-1], df[1:])

  U_east = U + 0.5 * slope_U
  U_west = U - 0.5 * slope_U
  f_east = np.clip(f + 0.5 * slope_f, -U_east, U_east)
  f_west = np.clip(f - 0.5 * slope_f, -U_west, U_west)

  # Face k lies between cells k - 1 and k. Face 0 is the inner boundary; the
  # outer face copies the last cell (zero gradient).
  U_l = np.concatenate([U_west[:1], U_east])
  f_l = np.concatenate([f_west[:1], f_east])
  U_r = np.concatenate([U_west, U_east[-1:]])
  f_r = np.concatenate([f_west, f_east[-1:]])

  P_l, speed_l = closure(U_l, f_l)
  P_r, speed_r = closure(U_r, f_r)
  alpha = np.maximum(speed_l, speed_r)
  flux_U = 0.5 * (f_l + f_r - alpha * (U_r - U_l))
  flux_f = 0.5 * (P_l + P_r - alpha * (f_r - f_l))
  flux_U[0], flux_f[0] = marshak_boundary_flux(U_r[0], f_r[0])

  return -np.diff(flux_U) * inv_h, -np.diff(flux_f) * inv_h


def exchange(
  U: np.ndarray, V: np.ndarray, f: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Backward-Euler update of U' = V - U, V' = U - V, f' = -f."""
  total = U + V
  difference = (U - V) / (1.0 + 2.0 * dt)
  return 0.5 * (total + difference), 0.5 * (total - difference), f / (1.0 + dt)


def solve(
  cells: int = 4000,
  length: float = 20.0,
  tau_end: float = 10.0,
  cfl: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Return the cell centers x and the cell averages U and V at tau_end."""
  h = length / cells
  inv_h = 1.0 / h
  x = (np.arange(cells) + 0.5) * h
  U = np.full(cells, T_INITIAL_OVER_T_H**4)
  V = U.copy()
  f = np.zeros(cells)
  steps = int(np.ceil(tau_end / (cfl * h) - 1.0e-9))
  dt = tau_end / steps
  for _ in range(steps):
    U, V, f = exchange(U, V, f, 0.5 * dt)
    rate_U, rate_f = transport_rate(U, f, inv_h)
    U_1 = U + dt * rate_U
    f_1 = f + dt * rate_f
    rate_U, rate_f = transport_rate(U_1, f_1, inv_h)
    U = 0.5 * (U + U_1 + dt * rate_U)
    f = 0.5 * (f + f_1 + dt * rate_f)
    U, V, f = exchange(U, V, f, 0.5 * dt)
  return x, U, V


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--cells", type=int, default=4000)
  parser.add_argument("--length", type=float, default=20.0)
  parser.add_argument("--tau", type=float, default=10.0)
  parser.add_argument("--cfl", type=float, default=0.3)
  parser.add_argument("--output", default="marshak_m1.dat")
  args = parser.parse_args()

  x, U, V = solve(args.cells, args.length, args.tau, args.cfl)
  header = (
    "Gray M1 Su-Olson Marshak wave, eps = 1, Levermore closure, "
    "characteristic Marshak inflow.\n"
    f"tau = c kappa rho t = {args.tau}, cells = {args.cells}.\n"
    "Generated by marshak_m1_reference.py. Cell averages:\n"
    "x = kappa rho z (cell center)   U = E / (a T_H^4)   V = T^4 / T_H^4"
  )
  np.savetxt(
    args.output, np.column_stack([x, U, V]), fmt="%.10e", header=header
  )
  print(f"Wrote {args.output}")


if __name__ == "__main__":
  main()
