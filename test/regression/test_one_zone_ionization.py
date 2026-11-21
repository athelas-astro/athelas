import os
import unittest
from regression_test import AthelasRegressionTest


class OneZoneIonizationTest(AthelasRegressionTest):
  """Test for the One zone ionization problem"""

  def __init__(
    self, methodName="test_one_zone_ionization", executable_path=None
  ):
    # Get the absolute path to the regression test directory
    regression_dir = os.path.dirname(os.path.abspath(__file__))

    # Set up paths relative to the regression directory
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))

    # Use relative paths for build and run directories to ensure safe cleanup
    build_dir = "build_one_zone_ionization"
    run_dir = "run_one_zone_ionization"

    # Use absolute paths for input and gold files to ensure they can be found
    infile = os.path.join(
      regression_dir, "test_inputs", "one_zone_ionization.lua"
    )
    goldfile = os.path.join(
      regression_dir, "goldfiles", "one_zone_ionization.gold"
    )

    # If executable_path is provided, use it directly
    if executable_path:
      # Convert to absolute path if it's not already
      if not os.path.isabs(executable_path):
        executable_path = os.path.abspath(executable_path)
      executable = executable_path
      # We don't need to build if using an existing executable
      build_required = False
    else:
      # For built executable, use relative path
      executable = "athelas"
      build_required = True

    # The deck's relative atomic-data paths depend on the run directory.
    # Override them with absolute paths.
    data_dir = os.path.join(src_dir, "data")
    fn_ion = os.path.join(data_dir, "atomic_data_ionization.dat")
    fn_deg = os.path.join(data_dir, "atomic_data_degeneracy_factors.dat")
    data_overrides = [
      f'--ionization.fn_ionization="{fn_ion}"',
      f'--ionization.fn_degeneracy="{fn_deg}"',
    ]

    # vars to test. The evolved state of this static zone is fixed by the
    # initial condition; the ionization fields check the Saha solve itself.
    varlist = [
      "mesh/r",
      "mesh/dr",
      "fields/evolved",
      "ionization/zbar",
      "ionization/free_ye",
      "ionization/e_ion_corr",
    ]

    # Initialize the parent class with test-specific parameters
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
      compression_factor=1,
      extra_args=data_overrides,
    )

  def test_one_zone_ionization(self):
    """Test One zone ionization simulation against gold standard data."""
    self.run_code()
    self.assertTrue(self.compare_gold())


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(OneZoneIonizationTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  # Run this test directly if executed as a script
  import argparse

  parser = argparse.ArgumentParser(description="Run One zone ionization test")
  parser.add_argument(
    "--executable",
    "-e",
    help="Path to an existing executable to use instead of building",
  )
  args = parser.parse_args()

  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
