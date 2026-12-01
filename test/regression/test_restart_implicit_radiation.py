"""Exact restart and rejected-step rollback for implicit radiation."""

import os
import re

import h5py  # type: ignore[import]
import numpy as np
from regression_test import RestartTestCase

# The first rollback step, and the retry factor. A rejected step retries with
# min(factor dt, cap dt), and the rejection cap factor (0.8) is larger than
# 0.5, so each retry halves dt exactly: dt0 * 0.5^k is bitwise the retried dt.
FIRST_DT = 8.0e-12
RETRY_FACTOR = 0.5
MAX_RETRIES = 8


def evolved_index(checkpoint: h5py.File, name: str) -> int:
  """Index of an evolved variable, from the output metadata."""
  variable = checkpoint[f"metadata/variables/{name}"]
  location = variable["location"][0]
  location = location.decode() if isinstance(location, bytes) else location
  assert location == "evolved", f"{name} is in '{location}', not 'evolved'"
  return int(variable["index"][0])


class RestartImplicitRadiationTest(RestartTestCase):
  """Restart and retry paths must reproduce their direct paths exactly."""

  INPUT = "restart_implicit_radiation.lua"
  BASENAME = "restart_rad_rad_linear_wave"

  def check_midpoint(self, midpoint):
    # The checkpoint must carry the state that only the implicit radiation
    # package restores: the interface state and the previous radiation state.
    with h5py.File(midpoint, "r") as checkpoint:
      interface = np.asarray(checkpoint["fields/interface"])
      history = np.asarray(checkpoint["fields/radiation_timestep_history"])
      evolved = np.asarray(checkpoint["fields/evolved"])
      radiation = [
        evolved_index(checkpoint, "specific_radiation_energy"),
        evolved_index(checkpoint, "specific_radiation_flux"),
      ]
    self.assertTrue(np.any(interface != 0.0), "interface state is trivial")
    self.assertFalse(
      np.array_equal(history[1:-1], evolved[1:-1, :, radiation]),
      "radiation timestep history does not contain a previous state",
    )

  def test_restart_is_bitwise(self):
    """A restart from the midpoint ends bitwise equal to the baseline."""
    self.check_restart()

  def test_rejected_step_rolls_back(self):
    """A step that fails and is retried ends bitwise equal to a direct step
    with the accepted dt: the rejected attempts leave no trace."""
    _, midpoint = self.baseline_midpoint()
    with h5py.File(midpoint, "r") as checkpoint:
      one_cycle = int(np.asarray(checkpoint["info/last_cycle"]).item()) + 1
    # One cycle from the midpoint, with a Newton budget that fails at large
    # dt: two inner iterations and an unreachable relative tolerance.
    common = [
      "-r",
      midpoint,
      "-o",
      ".",
      "--time.t_end=1e-9",
      f"--time.nlim={one_cycle}",
      "--radiation.newton.report_statistics=false",
      "--radiation.newton.inner.max_iter=2",
      "--radiation.newton.inner.step_tol=1e-12",
      "--radiation.newton.inner.rtol=1e-300",
      "--radiation.newton.inner.rtol_max=1e-300",
    ]

    retried = self.run_case(
      [
        *common,
        f"--time.max_step_retries={MAX_RETRIES}",
        f"--time.step_retry_factor={RETRY_FACTOR}",
        f"--output.dt_fixed={FIRST_DT:.17g}",
      ],
      "retried",
    )
    with open(os.path.join(retried, "retried.log")) as log:
      rejections = re.findall(
        r"Step rejected .* dt ([0-9.eE+-]+) -> ([0-9.eE+-]+)", log.read()
      )
    self.assertGreater(len(rejections), 0, "the first step did not fail")
    accepted_dt = FIRST_DT * RETRY_FACTOR ** len(rejections)
    self.assertAlmostEqual(
      float(rejections[-1][1]) / accepted_dt,
      1.0,
      places=5,
      msg="the logged retry dt is not dt0 * factor^k",
    )

    direct = self.run_case(
      [
        *common,
        "--time.max_step_retries=0",
        f"--output.dt_fixed={accepted_dt:.17g}",
      ],
      "direct",
    )
    # The runs differ in their parameters, and a rejection leaves a timestep
    # cap by design. Every other dataset must be untouched.
    self.assert_same_datasets(
      self.final(direct),
      self.final(retried),
      exclude=("params/", "info/dt_cap"),
      what="a rejected step",
    )


def create_test_suite(executable_path=None):
  return RestartImplicitRadiationTest.suite(executable_path)


if __name__ == "__main__":
  RestartImplicitRadiationTest.main(
    "Verify bitwise restart and rollback for implicit radiation"
  )
