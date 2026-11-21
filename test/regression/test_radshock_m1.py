import os
import unittest
from regression_test import AthelasRegressionTest


class RadShockM1Test(AthelasRegressionTest):
  """Radiative shock with the pure M1 transport model."""

  def __init__(self, methodName="test_radshock_m1", executable_path=None):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))

    build_dir = "build_rad_shock_m1"
    run_dir = "run_rad_shock_m1"

    infile = os.path.join(regression_dir, "test_inputs", "rad_shock.lua")
    goldfile = os.path.join(regression_dir, "goldfiles", "rad_shock_m1.gold")

    if executable_path:
      if not os.path.isabs(executable_path):
        executable_path = os.path.abspath(executable_path)
      executable = executable_path
      build_required = False
    else:
      executable = "athelas"
      build_required = True

    varlist = [
      "mesh/r",
      "mesh/dr",
      "fields/evolved",
    ]

    super().__init__(
      test_name=methodName,
      src_dir=src_dir,
      build_dir=build_dir,
      executable=executable,
      infile=infile,
      varlist=varlist,
      run_dir=run_dir,
      build_type="Release",
      num_procs=2,
      goldfile=goldfile,
      upgold=False,
      tolerance=1.0e-5,
      build_required=build_required,
      compression_factor=2,
      extra_args=['--radiation.model="m1"'],
    )

  def test_radshock_m1(self):
    """Test radiative shock with the M1 model"""
    self.run_code()
    self.assertTrue(self.compare_gold())


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(RadShockM1Test(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(
    description="Run radiative shock test with the M1 model"
  )
  parser.add_argument(
    "--executable",
    "-e",
    help="Path to an existing executable to use instead of building",
  )
  args = parser.parse_args()

  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
