import os
import shutil
import subprocess
import unittest

import numpy as np


def _read_history(path):
  """Parse an athelas .hst file into a name->column-array dict.

  The header is a single comment line of ``<index> <name with spaces> ...``
  tuples; walk it, splitting whenever the running index appears as a token.
  """
  with open(path) as f:
    header = f.readline().lstrip("#").split()
  columns = {}
  nxt, current = 0, []
  for tok in header:
    if tok == str(nxt) and (nxt == 0 or current):
      if current:
        columns[nxt - 1] = " ".join(current)
      current = []
      nxt += 1
    else:
      current.append(tok)
  if current:
    columns[nxt - 1] = " ".join(current)
  data = np.loadtxt(path, comments="#", ndmin=2)
  return {name: data[:, idx] for idx, name in columns.items()}


class HydrostaticBalanceTest(unittest.TestCase):
  """Static ideal-gas (gamma = 5/3) polytropes with
  gravity.discrete_equilibrium.

  The initial state is corrected to the discrete hydrostatic equilibrium of
  coupled gravity, so the star must stay still to roundoff: the kinetic energy
  relative to the gravitational energy stays at the level of squared roundoff.
  The structure is the isentropic n = 1.5 polytrope and an n = 3 polytrope of
  the same gas. A control run without the correction must move, so the check
  is not vacuous.
  """

  # Roundoff velocities give KE / |W| ~ 1e-31 on this problem. The control run
  # without the correction gives KE / |W| ~ 1e-14.
  STILL = 1.0e-26
  MOVING = 1.0e-20

  def __init__(self, methodName="test_hydrostatic_balance", executable_path=None):
    super().__init__(methodName)
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    self.infile = os.path.join(
      regression_dir, "test_inputs", "hydrostatic_balance.lua"
    )
    self.run_dir = os.path.join(regression_dir, "run_hydrostatic_balance")
    self.hist_name = "hydrostatic_balance.hst"
    self.executable = (
      os.path.abspath(executable_path) if executable_path else None
    )

  def setUp(self):
    if self.executable is None:
      self.skipTest(
        "requires an existing executable (run with -e /path/to/athelas)"
      )

  def tearDown(self):
    if os.path.isdir(self.run_dir):
      shutil.rmtree(self.run_dir)

  def _run(self, tag, overrides):
    out_dir = os.path.join(self.run_dir, tag)
    os.makedirs(out_dir)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    result = subprocess.run(
      [self.executable, "-i", self.infile, "-o", out_dir, *overrides],
      cwd=out_dir,
      env=env,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
      self.fail(
        f"athelas ({tag}) failed:\n{result.stderr.decode(errors='replace')}"
      )
    return result.stdout.decode(errors="replace"), _read_history(
      os.path.join(out_dir, self.hist_name)
    )

  @staticmethod
  def _kinetic_ratio(history):
    w = abs(history["Total Gravitational Energy [erg]"][0])
    return np.max(history["Total Kinetic Energy [erg]"]) / w

  def test_hydrostatic_balance(self):
    os.makedirs(self.run_dir)
    cases = {
      "n1.5": [],
      "n3": ["--problem.params.n=3.0"],
    }
    for tag, overrides in cases.items():
      with self.subTest(check=f"still_{tag}"):
        stdout, history = self._run(tag, overrides)
        self.assertIn("Discrete hydrostatic equilibrium", stdout)
        ratio = self._kinetic_ratio(history)
        self.assertLess(
          ratio, self.STILL, f"{tag}: max KE / |W| = {ratio:.3e}"
        )

    with self.subTest(check="control_moves"):
      _, history = self._run(
        "control", ["--gravity.discrete_equilibrium=false"]
      )
      ratio = self._kinetic_ratio(history)
      self.assertGreater(
        ratio, self.MOVING, f"control: max KE / |W| = {ratio:.3e}"
      )


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(HydrostaticBalanceTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(
    description="Run the discrete hydrostatic equilibrium test"
  )
  parser.add_argument(
    "--executable",
    "-e",
    required=True,
    help="Path to an existing athelas executable",
  )
  args = parser.parse_args()

  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
