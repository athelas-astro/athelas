import os
import unittest

import numpy as np
from athelas_tools.athelas import Athelas
from marshak_m1_reference import solve as solve_m1_reference
from regression_test import A_RAD, AthelasRegressionTest, run_athelas

BOUNDARY_TEMPERATURE = 3.481334e6

# Positions are in mean free paths, x = kappa rho z. The run ends at
# tau = c kappa rho t = 10, so no radiation passes x = 10.
M1_WINDOW = 12.0

M1_TOLERANCE = 2.0e-2

# Cells of the M1 reference. Its L1 error in T is about 2e-4.
M1_REFERENCE_CELLS = 4096


def temperatures(dataset: Athelas) -> tuple[np.ndarray, np.ndarray]:
  """Gas and radiation temperatures of the cell averages."""
  density = 1.0 / dataset.get("specific_volume")
  velocity = dataset.get("velocity")
  internal_energy = (
    dataset.get("specific_total_fluid_energy") - 0.5 * velocity * velocity
  )
  gas_temperature = np.power(density * internal_energy / A_RAD, 0.25)
  radiation_energy = density * dataset.get("specific_radiation_energy")
  radiation_temperature = np.power(radiation_energy / A_RAD, 0.25)
  return gas_temperature, radiation_temperature


def relative_l1(
  weights: np.ndarray, value: np.ndarray, reference: np.ndarray
) -> float:
  return float(
    np.sum(weights * np.abs(value - reference))
    / np.sum(weights * np.abs(reference))
  )


def optical_position(dataset: Athelas) -> tuple[np.ndarray, np.ndarray]:
  """Cell centers and widths in mean free paths."""
  extinction = float(dataset.params["problem.params.rho0"]) * float(
    dataset.params["opacity.kR"]
  )
  return dataset.r * extinction, dataset.dr * extinction


class MarshakTest(AthelasRegressionTest):
  """Su-Olson Marshak wave with explicit M1 transport at P1.

  The reference is a gray M1 solution of the same model from an independent
  finite-volume solver (marshak_m1_reference.py), computed at run time. It
  shares the closure and the Marshak boundary model with Athelas, so the test
  measures discretization error.
  """

  def __init__(self, methodName="test_marshak", executable_path=None):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))
    infile = os.path.join(regression_dir, "test_inputs", "marshak.lua")
    if executable_path:
      executable = os.path.abspath(executable_path)
      build_required = False
    else:
      executable = "athelas"
      build_required = True
    super().__init__(
      test_name=methodName,
      src_dir=src_dir,
      build_dir="build_marshak",
      executable=executable,
      infile=infile,
      run_dir="run_marshak",
      build_type="Release",
      num_procs=1,
      build_required=build_required,
    )

  def _m1_error(self, dataset: Athelas) -> float:
    """L1 error of T against the M1 reference, on cell averages."""
    x_ref, U_ref, V_ref = solve_m1_reference(cells=M1_REFERENCE_CELLS)
    width = x_ref[1] - x_ref[0]
    edges = np.concatenate([[x_ref[0] - 0.5 * width], x_ref + 0.5 * width])
    integral_U = np.concatenate([[0.0], np.cumsum(U_ref * width)])
    integral_V = np.concatenate([[0.0], np.cumsum(V_ref * width)])

    x, dx = optical_position(dataset)
    left = x - 0.5 * dx
    right = x + 0.5 * dx
    U_cell = (
      np.interp(right, edges, integral_U) - np.interp(left, edges, integral_U)
    ) / dx
    V_cell = (
      np.interp(right, edges, integral_V) - np.interp(left, edges, integral_V)
    ) / dx

    gas, radiation = temperatures(dataset)
    mask = x <= M1_WINDOW
    weights = dx[mask]
    gas_error = relative_l1(
      weights, gas[mask], BOUNDARY_TEMPERATURE * V_cell[mask] ** 0.25
    )
    radiation_error = relative_l1(
      weights, radiation[mask], BOUNDARY_TEMPERATURE * U_cell[mask] ** 0.25
    )
    return max(gas_error, radiation_error)

  def test_marshak(self):
    runtime_executable = self.executable
    if not os.path.isabs(runtime_executable):
      runtime_executable = os.path.abspath(
        os.path.join(self.build_dir, runtime_executable)
      )
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    args = ["-i", os.path.abspath(self.infile)]
    run_athelas(self, runtime_executable, args, ".", "marshak.log")

    dataset = Athelas("marshak_final.ath")
    m1_error = self._m1_error(dataset)
    print(f"Marshak M1: M1_L1={m1_error:.6e}")
    self.assertLess(m1_error, M1_TOLERANCE)


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(MarshakTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description="Run Marshak test")
  parser.add_argument(
    "--executable",
    "-e",
    help="Path to an existing executable to use instead of building",
  )
  args = parser.parse_args()

  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
