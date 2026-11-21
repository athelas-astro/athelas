"""Restart regression test with ionization enabled.

A Saha-active run resumed from the midpoint checkpoint must end bitwise
equal to the end-to-end run.
"""

import os

from regression_test import RestartTestCase


class RestartIonizationTest(RestartTestCase):
  INPUT = "restart_one_zone_ionization.lua"
  BASENAME = "one_zone_ionization"

  def extra_args(self):
    # The deck's atomic-data paths are relative to a fixed run-directory
    # depth. Absolute paths make the test independent of where it runs.
    data_dir = os.path.join(self.src_dir, "data")
    fn_ion = os.path.join(data_dir, "atomic_data_ionization.dat")
    fn_deg = os.path.join(data_dir, "atomic_data_degeneracy_factors.dat")
    return [
      f'--ionization.fn_ionization="{fn_ion}"',
      f'--ionization.fn_degeneracy="{fn_deg}"',
    ]

  def test_restart_ionization(self):
    self.check_restart()


def create_test_suite(executable_path=None):
  return RestartIonizationTest.suite(executable_path)


if __name__ == "__main__":
  RestartIonizationTest.main("Verify bitwise restart with ionization")
