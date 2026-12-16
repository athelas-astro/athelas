import os
import shutil
import subprocess
import unittest

import h5py  # type: ignore[import]
import numpy as np

from test_gravity_conservation import _read_history
from test_mix_diffusion import _nodal


class EjectaCSMMixTest(unittest.TestCase):
  """Duffell (2016) Test 1 with the Rayleigh-Taylor mixing model.

  Checks the result at t = 1 against Duffell's 1D-model and 2D results, and
  checks the conservation of the mixing operator. No gold file: the checks are
  physical properties, so the test is robust to benign floating-point changes.
  """

  # Duffell (2016), Sec. 3.1: at r = 0.85 the ejecta fraction is 0.36 in 2D
  # and 0.37 with the 1D model.
  R_PROBE = 0.85
  EJECTA_FRACTION_RANGE = (0.30, 0.50)

  def __init__(self, methodName="test_ejecta_csm_mix", executable_path=None):
    super().__init__(methodName)
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    self.infile = os.path.join(
      regression_dir, "test_inputs", "ejecta_csm_mix.lua"
    )
    self.run_dir = os.path.join(regression_dir, "run_ejecta_csm_mix")
    self.hist_name = "ejecta_csm_mix.hst"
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

  def _run(self):
    os.makedirs(self.run_dir)
    env = dict(os.environ, OMP_NUM_THREADS="2")
    result = subprocess.run(
      [self.executable, "-i", self.infile, "-o", self.run_dir + "/"],
      cwd=self.run_dir,
      env=env,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
      self.fail(f"athelas failed:\n{result.stderr.decode(errors='replace')}")
    return self.run_dir

  def test_ejecta_csm_mix(self):
    out_dir = self._run()
    history = _read_history(os.path.join(out_dir, self.hist_name))

    with h5py.File(os.path.join(out_dir, "ejecta_csm_final.ath"), "r") as f:
      time = f["info/time"][()][0]
      radius = f["mesh/r"][()][1:-1]
      ejecta = _nodal(f, "tracer.ejecta")
      kappa = _nodal(f, "mix.kappa")

    with self.subTest("finite history"):
      self.assertTrue(all(np.all(np.isfinite(v)) for v in history.values()))

    with self.subTest("final time"):
      self.assertAlmostEqual(time, 1.0, places=6)

    with self.subTest("ejecta fraction"):
      cell = int(np.argmin(np.abs(radius - self.R_PROBE)))
      fraction = float(np.mean(ejecta[cell]))
      low, high = self.EJECTA_FRACTION_RANGE
      self.assertGreater(fraction, low)
      self.assertLess(fraction, high)

    with self.subTest("kappa"):
      self.assertGreaterEqual(float(np.min(kappa)), 0.0)
      self.assertGreater(float(np.max(kappa)), 0.02)
      self.assertLess(float(np.max(kappa)), 0.3)

    with self.subTest("tracer bounds"):
      self.assertGreaterEqual(float(np.min(ejecta)), 0.0)
      self.assertLess(float(np.max(ejecta)), 1.01)

    with self.subTest("conservation"):
      energy = history["Total Energy [erg]"]
      self.assertLess(abs(energy[-1] - energy[0]) / abs(energy[0]), 1.0e-10)
      tracer = history["Total Tracer ejecta Mass [g]"]
      self.assertLess(abs(tracer[-1] - tracer[0]) / abs(tracer[0]), 1.0e-12)


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(EjectaCSMMixTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description="Run the EjectaCSM mix test")
  parser.add_argument(
    "--executable",
    "-e",
    help="Path to an existing executable",
  )
  args = parser.parse_args()

  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
