"""Restart regression test on the Sedov problem.

A run resumed from the midpoint checkpoint must end bitwise equal to the
end-to-end run.
"""

from regression_test import RestartTestCase


class RestartSedovTest(RestartTestCase):
  INPUT = "restart_sedov.lua"
  BASENAME = "sedov"

  def test_restart_sedov(self):
    self.check_restart()


def create_test_suite(executable_path=None):
  return RestartSedovTest.suite(executable_path)


if __name__ == "__main__":
  RestartSedovTest.main("Verify bitwise restart on the Sedov problem")
