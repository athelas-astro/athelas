import cmath
import math
import os
import subprocess
import unittest

import numpy as np

from athelas_tools.athelas import Athelas
from regression_test import (
  C_LIGHT,
  AthelasRegressionTest,
  athelas_env,
  eddington_factor,
)

MODE = 2
WAVE_NUMBER = MODE * math.pi
TARGET_TAU = {"thin": 1.0e-2, "transition": 1.0, "thick": 1.0e2}
TIME_LIGHT_CROSSINGS = {"thin": 0.05, "transition": 0.2, "thick": 0.2}

# Cell count and number of fixed steps of every run.
CELLS = 64
FIXED_STEPS = 80


def linear_wave_solution(sigma: float, time: float) -> tuple[float, float]:
  """Return energy and comoving-flux amplitude factors for e(0)=1, g(0)=0.

  The mode solves the telegraph equations E_t + F_x = 0 and
  F_t + (c^2 / 3) E_x = -c sigma F.
  """
  discriminant = sigma * sigma - 4.0 * WAVE_NUMBER**2 / 3.0
  root = cmath.sqrt(discriminant)
  if discriminant >= 0.0:
    # Form the fast root directly and obtain the slow root from their product.
    # This avoids cancellation when sigma is large.
    root_fast = -0.5 * C_LIGHT * (sigma + root)
    root_slow = (C_LIGHT * C_LIGHT * WAVE_NUMBER**2 / 3.0) / root_fast
  else:
    root_slow = 0.5 * C_LIGHT * (-sigma + root)
    root_fast = 0.5 * C_LIGHT * (-sigma - root)

  denominator = root_slow - root_fast
  exp_slow = cmath.exp(root_slow * time)
  exp_fast = cmath.exp(root_fast * time)
  energy = (-root_fast * exp_slow + root_slow * exp_fast) / denominator
  flux = (
    root_slow * root_fast * (exp_slow - exp_fast) / (WAVE_NUMBER * denominator)
  )
  return float(energy.real), float(flux.real)


def modal_amplitudes(dataset: Athelas, boost: float) -> tuple[float, float]:
  """Measure the cosine energy mode and sine comoving-flux mode."""
  material_x = dataset.r - boost * dataset.time
  weights = dataset.dr
  energy = dataset.get("specific_radiation_energy") / dataset.get(
    "specific_volume"
  )
  flux = dataset.get("specific_radiation_flux") / dataset.get("specific_volume")
  velocity = dataset.get("velocity")

  reduced_flux = np.clip(np.abs(flux) / (C_LIGHT * energy), 0.0, 1.0)
  chi = eddington_factor(reduced_flux)
  comoving_flux = flux - velocity * energy * (1.0 + chi)

  cosine = np.cos(WAVE_NUMBER * material_x)
  sine = np.sin(WAVE_NUMBER * material_x)
  energy_mean = np.sum(weights * energy) / np.sum(weights)
  flux_mean = np.sum(weights * comoving_flux) / np.sum(weights)
  energy_amplitude = np.sum(weights * (energy - energy_mean) * cosine) / np.sum(
    weights * cosine * cosine
  )
  flux_amplitude = np.sum(
    weights * (comoving_flux - flux_mean) * sine
  ) / np.sum(weights * sine * sine)
  return float(energy_amplitude), float(flux_amplitude)


class RadLinearWaveTest(AthelasRegressionTest):
  """Linear radiation wave in the thin, transition, and thick regimes.

  About F = 0 the M1 closure is chi = 1/3, so the mode is the P1
  mode and does not test the closure. The test checks the M1-SIPG transport
  and flux damping across theta, at P0 to P2, in static and moving frames.
  """

  def __init__(self, executable_path=None):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))
    infile = os.path.join(regression_dir, "test_inputs", "rad_linear_wave.lua")
    if executable_path:
      executable = os.path.abspath(executable_path)
      build_required = False
    else:
      executable = "athelas"
      build_required = True
    super().__init__(
      test_name="test_rad_linear_wave",
      src_dir=src_dir,
      build_dir="build_rad_linear_wave",
      executable=executable,
      infile=infile,
      run_dir="run_rad_linear_wave",
      build_type="Release",
      num_procs=2,
      build_required=build_required,
    )

  def _run_case(
    self, degree: int, regime: str, nx: int, boost: float
  ) -> dict[str, float] | None:
    n_nodes = degree + 1

    # The opacity gives the target tau_h on the CELLS mesh.
    sigma = TARGET_TAU[regime] * n_nodes * CELLS
    time = TIME_LIGHT_CROSSINGS[regime] / C_LIGHT
    frame = "moving" if boost else "static"
    basename = f"linear_wave_p{degree}_{regime}_n{nx}_{frame}"
    fixed_steps = FIXED_STEPS
    command = [
      self.executable,
      "-i",
      os.path.abspath(self.infile),
      f"--basis.nnodes={n_nodes}",
      f"--mesh.nx={nx}",
      f"--opacity.kR={sigma:.17g}",
      f"--time.t_end={time:.17g}",
      f"--output.dt_hdf5={time:.17g}",
      f"--output.dt_init={time / fixed_steps:.17g}",
      f"--output.dt_fixed={time / fixed_steps:.17g}",
      f'--output.basename="{basename}"',
      f"--problem.params.v0={boost:.17g}"
      if boost
      else "--problem.params.v0=0.0",
      '--bc.fluid.bc_i="outflow"',
      '--bc.fluid.bc_o="outflow"',
    ]

    with open(f"{basename}.log", "w") as output:
      result = subprocess.run(
        command,
        stdout=output,
        stderr=subprocess.PIPE,
        env=athelas_env(),
        text=True,
      )
    if result.returncode != 0:
      print(
        f"linear-wave P{degree} {regime} nx={nx} {frame}: run failed: "
        f"{result.stderr.strip()}"
      )
      return None

    initial = Athelas(f"{basename}_rad_linear_wave_000000.ath")
    final = Athelas(f"{basename}_rad_linear_wave_final.ath")

    initial_energy, _ = modal_amplitudes(initial, boost)
    energy_factor, flux_factor = linear_wave_solution(sigma, final.time)

    exact_energy = initial_energy * energy_factor
    exact_flux = initial_energy * flux_factor

    energy, flux = modal_amplitudes(final, boost)
    energy_error = abs(energy / exact_energy - 1.0)
    flux_error = abs(flux / exact_flux - 1.0)
    tau_h = sigma / (nx * n_nodes)
    theta = tau_h * tau_h / (1.0 + tau_h * tau_h)

    print(
      f"linear-wave P{degree} {regime} nx={nx} {frame}: "
      f"tau_h={tau_h:.6e}, theta={theta:.6e}, "
      f"energy_error={energy_error:.6e}, flux_error={flux_error:.6e}"
    )

    return {
      "energy": energy,
      "flux": flux,
      "energy_error": energy_error,
      "flux_error": flux_error,
      "tau_h": tau_h,
      "theta": theta,
    }

  def test_rad_linear_wave(self):
    # A binary built by setUp is relative to the regression directory. Make
    # its path absolute before the run directory changes the cwd.
    if not os.path.isabs(self.executable):
      self.executable = os.path.abspath(
        os.path.join(self.build_dir, self.executable)
      )
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)
    nx = CELLS
    boost = 1.0e-3 * C_LIGHT

    for degree in range(3):
      for regime in TARGET_TAU:
        results: dict[float, dict[str, float]] = {}
        for velocity in (0.0, boost):
          result = self._run_case(degree, regime, nx, velocity)
          if result is None:
            with self.subTest(
              degree=degree,
              regime=regime,
              velocity=velocity,
              check="solver completion",
            ):
              self.fail("linear-wave simulation did not complete")
            continue
          results[velocity] = result

          energy_tolerance = 0.05 if regime == "transition" else 0.02
          with self.subTest(degree=degree, regime=regime, velocity=velocity):
            self.assertLess(
              result["energy_error"],
              energy_tolerance,
              f"P{degree} {regime} energy amplitude",
            )
            self.assertLess(
              result["flux_error"],
              0.05,
              f"P{degree} {regime} comoving-flux amplitude",
            )

        if len(results) < 2:
          continue
        aligned_error = abs(
          results[boost]["energy"] / results[0.0]["energy"] - 1.0
        )
        print(
          f"linear-wave P{degree} {regime} nx={nx}: "
          f"aligned_frame_error={aligned_error:.6e}"
        )
        with self.subTest(
          degree=degree, regime=regime, check="frame alignment"
        ):
          self.assertLess(aligned_error, 0.02)


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(RadLinearWaveTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser()
  parser.add_argument("--executable", "-e")
  arguments = parser.parse_args()
  unittest.TextTestRunner(verbosity=2).run(
    create_test_suite(arguments.executable)
  )
