import math
import os
import unittest

import numpy as np

from regression_test import C_LIGHT, AthelasRegressionTest
from athelas_tools.athelas import Athelas


class RadDiffusionWaveHybridTest(AthelasRegressionTest):
  """Optically thick radiation diffusion with the hybrid M1-SIPG operator.

  A cosine mode in a static, optically thick medium decays at the rate set
  by the diffusion coefficient c / (3 rho kappa). The test measures that
  coefficient with the SIPG thick-limit branch active. It detects diffusion
  that is counted twice: an operator that adds SIPG diffusion to the
  diffusion that the flux-moment elimination already gives decays at the
  wrong rate.
  """

  def __init__(
    self, methodName="test_rad_diffusion_wave_hybrid", executable_path=None
  ):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))

    infile = os.path.join(
      regression_dir, "test_inputs", "rad_diffusion_wave_hybrid.lua"
    )

    if executable_path:
      if not os.path.isabs(executable_path):
        executable_path = os.path.abspath(executable_path)
      executable = executable_path
      build_required = False
    else:
      executable = "athelas"
      build_required = True

    super().__init__(
      test_name=methodName,
      src_dir=src_dir,
      build_dir="build_rad_diffusion_wave_hybrid",
      executable=executable,
      infile=infile,
      run_dir="run_rad_diffusion_wave_hybrid",
      build_type="Release",
      num_procs=2,
      build_required=build_required,
    )

  def test_rad_diffusion_wave_hybrid(self):
    self.run_code()

    # Pull the problem setup straight from the output.
    initial = Athelas("rad_diffusion_000000.ath")
    ds = Athelas("rad_diffusion_final.ath")
    rho = ds.params["problem.params.rho"]
    kappa_r = ds.params["opacity.kR"]
    mode = ds.params["problem.params.mode"]
    length = ds.params["mesh.xr"] - ds.params["mesh.xl"]
    t_end = ds.params["time.t_end"]

    # Diffusion-mode amplitude decays as exp(-D k^2 t), D = c / (3 rho kappa_R).
    wave_number = mode * math.pi / length
    diffusion_coeff = C_LIGHT / (3.0 * rho * kappa_r)

    def relative_amplitude(output):
      x = output.r
      e_rad = output.get("specific_radiation_energy")
      basis = np.cos(wave_number * x)
      e_mean = np.mean(e_rad)
      amplitude = np.sum((e_rad - e_mean) * basis) / np.sum(basis * basis)
      return amplitude / e_mean

    amplitude_0 = relative_amplitude(initial)
    amplitude_1 = relative_amplitude(ds)
    decay_rate = -math.log(amplitude_1 / amplitude_0) / t_end
    measured_diffusion = decay_rate / (wave_number * wave_number)

    # Test the diffusion coefficient directly. Normalizing to the measured
    # initial amplitude removes the cell-average projection error.
    self.assertLess(
      abs(measured_diffusion / diffusion_coeff - 1.0),
      5.0e-3,
      "hybrid diffusion coefficient differs from c / (3 rho kappa_R)",
    )


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(RadDiffusionWaveHybridTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(
    description="Run hybrid M1-SIPG radiation diffusion test"
  )
  parser.add_argument(
    "--executable",
    "-e",
    help="Path to an existing executable to use instead of building",
  )
  args = parser.parse_args()

  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
