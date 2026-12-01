import os
import unittest

from athelas_tools.athelas import Athelas
from regression_test import (
  A_RAD,
  C_LIGHT,
  K_B,
  M_E,
  M_P,
  AthelasRegressionTest,
  run_athelas,
)
from scipy.integrate import solve_ivp

# End times of the runs. The hot gas cools onto the radiation bath: e_gas
# falls from 1e10 to about 2e9, 4e8 and 1e8 erg / cm^3 at the first three,
# and reaches the equilibrium (about 4e7) by the last. On the cooling tail
# e_gas ~ (kappa t)^(-1/3), so an error in the coupling rate in either
# direction moves e_gas at the first three times.
END_TIMES = (1.0e-13, 1.0e-11, 1.0e-9, 1.0e-7)

# Relative tolerance of the gas energy density against the reference. A 10 %
# error in the coupling rate changes e_gas by about 3 %.
GAS_TOLERANCE = 1.0e-3

# Relative tolerance of the total (gas + radiation) energy.
ENERGY_TOLERANCE = 1.0e-10


class RadiationEquilibriumTest(AthelasRegressionTest):
  """One-zone radiation-matter relaxation (Turner & Stone 2001).

  A hot gas cools onto a radiation bath with 100 times its energy. The gas
  energy density at several times through the relaxation is compared with
  the solution of the coupled ODEs

    d e_gas / dt = -c kappa_P rho (a T^4 - E),   d E / dt = -d e_gas / dt,

  which conserve the total energy. The bath gains about 1 % of its energy,
  so a reference with a fixed E is wrong by about 3e-3 at equilibrium.
  """

  def __init__(self, methodName="test_radeq", executable_path=None):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))
    infile = os.path.join(regression_dir, "test_inputs", "rad_equilibrium.lua")

    if executable_path:
      executable = os.path.abspath(executable_path)
      build_required = False
    else:
      executable = "athelas"
      build_required = True

    super().__init__(
      test_name=methodName,
      src_dir=src_dir,
      build_dir="build_rad_equilibrium",
      executable=executable,
      infile=infile,
      run_dir="run_rad_equilibrium",
      build_type="Release",
      num_procs=2,
      build_required=build_required,
    )

  @staticmethod
  def _energies(dataset: Athelas) -> tuple[float, float]:
    """Gas internal and radiation energy densities of the zone."""
    tau = dataset.get("specific_volume")
    velocity = dataset.get("velocity")
    gas = dataset.get("specific_total_fluid_energy") - 0.5 * velocity**2
    radiation = dataset.get("specific_radiation_energy")
    return float(gas[0] / tau[0]), float(radiation[0] / tau[0])

  @staticmethod
  def _reference(params, end_time: float) -> float:
    """Gas energy density of the coupled ODEs at end_time."""
    rho = 10.0 ** float(params["problem.params.logrho"])
    gas_0 = 10.0 ** float(params["problem.params.logE_gas"])
    radiation_0 = 10.0 ** float(params["problem.params.logE_rad"])
    gamma = float(params["eos.gamma"])
    mu = 1.0 + M_E / M_P
    if float(params["opacity.t_exp"]) != 0.0:
      raise ValueError("the reference needs a temperature-independent kappa_P")
    kappa_rho = (
      float(params["opacity.kP"])
      * rho ** float(params["opacity.rho_exp"])
      * rho
    )

    def temperature(gas):
      return (gamma - 1.0) * mu * M_P * gas / (rho * K_B)

    def rates(_, y):
      source = C_LIGHT * kappa_rho * (A_RAD * temperature(y[0]) ** 4 - y[1])
      return [-source, source]

    solution = solve_ivp(
      rates,
      (0.0, end_time),
      [gas_0, radiation_0],
      method="Radau",
      rtol=1.0e-12,
      atol=[1.0e-6, 1.0e-6],
    )
    return float(solution.y[0, -1])

  def test_radeq(self):
    """Compare the gas energy density with the ODEs through the relaxation."""
    runtime_executable = self.executable
    if not os.path.isabs(runtime_executable):
      runtime_executable = os.path.abspath(
        os.path.join(self.build_dir, runtime_executable)
      )
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    for end_time in END_TIMES:
      case_dir = f"t{end_time:.0e}"
      os.mkdir(case_dir)
      args = [
        "-i",
        os.path.abspath(self.infile),
        "-o",
        ".",
        f"--time.t_end={end_time:.17g}",
      ]
      run_athelas(self, runtime_executable, args, case_dir, "radeq.log")
      initial = Athelas(os.path.join(case_dir, "rad_equilibrium_000000.ath"))
      final = Athelas(os.path.join(case_dir, "rad_equilibrium_final.ath"))
      gas, radiation = self._energies(final)
      gas_0, radiation_0 = self._energies(initial)
      reference = self._reference(final.params, final.time)
      gas_error = abs(gas / reference - 1.0)
      energy_error = abs((gas + radiation) / (gas_0 + radiation_0) - 1.0)
      print(
        f"radeq t={end_time:.0e} s: e_gas={gas:.6e}, "
        f"reference={reference:.6e}, error={gas_error:.2e}, "
        f"total energy error={energy_error:.2e}"
      )
      with self.subTest(time=end_time, check="gas energy"):
        self.assertLess(gas_error, GAS_TOLERANCE)
      with self.subTest(time=end_time, check="total energy"):
        self.assertLess(energy_error, ENERGY_TOLERANCE)


def create_test_suite(executable_path=None):
  """Create a test suite for the test"""
  suite = unittest.TestSuite()
  suite.addTest(RadiationEquilibriumTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description="Run rad equilibrium test")
  parser.add_argument(
    "--executable",
    "-e",
    help="Path to an existing executable to use instead of building",
  )
  args = parser.parse_args()

  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
