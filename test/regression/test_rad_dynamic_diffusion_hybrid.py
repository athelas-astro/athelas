import os
import unittest

import numpy as np

from regression_test import (
  A_RAD,
  C_LIGHT,
  K_B,
  M_E,
  M_P,
  AthelasRegressionTest,
  eddington_factor,
  run_athelas,
)
from athelas_tools.athelas import Athelas

# Half width of the pulse window, in pulse widths.
PULSE_WINDOW = 4.0

# Uniform boost of the moving run, v0 / c = 1e-3.
BOOST = 2.99792458e7

# Distance from the pulse, in pulse widths, beyond which a run's background
# is measured (the domain half width is 10 widths).
FAR_FIELD = 7.0


class RadDynamicDiffusionHybridTest(AthelasRegressionTest):
  """Verify the static and uniformly boosted thick-diffusion limits."""

  def __init__(
    self,
    methodName="test_rad_dynamic_diffusion_hybrid",
    executable_path=None,
    degree=1,
  ):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))
    infile = os.path.join(
      regression_dir, "test_inputs", "rad_dynamic_diffusion_hybrid.lua"
    )

    if executable_path:
      executable = os.path.abspath(executable_path)
      build_required = False
    else:
      executable = "athelas"
      build_required = True

    super().__init__(
      test_name=methodName,
      src_dir=src_dir,
      build_dir=f"build_rad_dynamic_diffusion_hybrid_p{degree}",
      executable=executable,
      infile=infile,
      run_dir=f"run_rad_dynamic_diffusion_hybrid_p{degree}",
      build_type="Release",
      num_procs=2,
      build_required=build_required,
    )
    self.degree = degree

  @staticmethod
  def _background(dataset: Athelas, center: float, width: float) -> float:
    """Mean radiation energy density far from the pulse (FAR_FIELD)."""
    energy = dataset.get("specific_radiation_energy") / dataset.get(
      "specific_volume"
    )
    far = np.abs(dataset.r - center) > FAR_FIELD * width
    return float(np.mean(energy[far]))

  @staticmethod
  def _moments(
    initial: Athelas,
    final: Athelas,
    floors: tuple[float, float],
    centers: tuple[float, float] | None = None,
    half_width: float | None = None,
  ):
    def measure(ds, center, floor):
      energy = ds.get("specific_radiation_energy") / ds.get("specific_volume")
      mask = np.ones_like(energy, dtype=bool)
      if half_width is not None:
        mask = np.abs(ds.r - center) < half_width
      # No clipping: an undershoot below the background is part of the
      # solution, and clipping it biases the second moment.
      weight = (energy - floor) * ds.dr * mask
      total = np.sum(weight)
      mean = np.sum(weight * ds.r) / total
      variance = np.sum(weight * (ds.r - mean) ** 2) / total
      return total, mean, variance

    if centers is None:
      centers = (0.0, 0.0)
    return (
      measure(initial, centers[0], floors[0]),
      measure(final, centers[1], floors[1]),
    )

  @staticmethod
  def _volumetric_radiation_energy(dataset: Athelas):
    return dataset.get("specific_radiation_energy") / dataset.get(
      "specific_volume"
    )

  def test_rad_dynamic_diffusion_hybrid(self):
    runtime_executable = self.executable
    if not os.path.isabs(runtime_executable):
      runtime_executable = os.path.abspath(
        os.path.join(self.build_dir, runtime_executable)
      )
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)
    # P2 with IMEX_ARS222 needs a smaller step: at a CFL number near 0.35
    # (with the radiation-modified sound speed) its quadratic velocity mode
    # grows.
    step_args = ["--problem.cfl=0.2"] if self.degree == 2 else []
    static_args = [
      "-i",
      os.path.abspath(self.infile),
      f"--basis.nnodes={self.degree + 1}",
      *step_args,
      '--output.basename="rad_dynamic_static"',
    ]
    run_athelas(self, runtime_executable, static_args, ".", "out_static.dat")

    moving_args = [
      "-i",
      os.path.abspath(self.infile),
      f"--basis.nnodes={self.degree + 1}",
      *step_args,
      f"--problem.params.v0={BOOST}",
      '--output.basename="rad_dynamic_moving"',
    ]
    run_athelas(self, runtime_executable, moving_args, ".", "out_moving.dat")

    static_initial = Athelas("rad_dynamic_static_rad_diffusion_000000.ath")
    static_final = Athelas("rad_dynamic_static_rad_diffusion_final.ath")
    moving_initial = Athelas("rad_dynamic_moving_rad_diffusion_000000.ath")
    moving_final = Athelas("rad_dynamic_moving_rad_diffusion_final.ath")

    floor = float(static_final.params["problem.params.background"])
    # Full-domain moments, for the conservation checks.
    static_0, static_1 = self._moments(
      static_initial, static_final, (floor, floor)
    )
    moving_0, moving_1 = self._moments(
      moving_initial, moving_final, (floor, floor)
    )

    # Linear isobaric entropy-mode diffusivity, K / C_P. The setup is
    # gas-pressure dominated, so it does not launch the radiation-pressure
    # expansion that invalidates a diffusion-only comparison. For the mixture,
    # rho (c_P - c_V) = P chi_T^2 / (T chi_rho) = (p_gas + 4 p_rad)^2 /
    # (p_gas T), with chi_T = (p_gas + 4 p_rad) / P and chi_rho = p_gas / P.
    gamma = float(static_final.params["eos.gamma"])
    rho = float(static_final.params["problem.params.rho"])
    kappa = float(static_final.params["opacity.kR"])
    time = float(static_final.params["time.t_end"])
    mu = 1.0 + M_E / M_P
    temperature = (floor / A_RAD) ** 0.25
    c_v = K_B / ((gamma - 1.0) * mu * M_P)
    p_gas = rho * K_B * temperature / (mu * M_P)
    p_rad = floor / 3.0
    conductivity = 4.0 * A_RAD * C_LIGHT * temperature**3 / (3.0 * kappa * rho)
    heat_capacity = (
      rho * c_v
      + 4.0 * A_RAD * temperature**3
      + (p_gas + 4.0 * p_rad) ** 2 / (p_gas * temperature)
    )
    expected_variance_change = 2.0 * conductivity / heat_capacity * time

    velocity = float(moving_final.params["problem.params.v0"])
    expected_shift = velocity * time
    width = float(moving_final.params["problem.params.width"])

    # Measure the diffusion rate and the frame pair in the pulse window (see
    # PULSE_WINDOW), above each run's own background (see FAR_FIELD). The
    # moving window follows the material.
    half_width = PULSE_WINDOW * width
    static_pulse_0, static_pulse_1 = self._moments(
      static_initial,
      static_final,
      (
        self._background(static_initial, 0.0, width),
        self._background(static_final, 0.0, width),
      ),
      centers=(0.0, 0.0),
      half_width=half_width,
    )
    moving_pulse_0, moving_pulse_1 = self._moments(
      moving_initial,
      moving_final,
      (
        self._background(moving_initial, 0.0, width),
        self._background(moving_final, expected_shift, width),
      ),
      centers=(0.0, expected_shift),
      half_width=half_width,
    )
    static_pulse_change = static_pulse_1[2] - static_pulse_0[2]
    moving_pulse_change = moving_pulse_1[2] - moving_pulse_0[2]
    shift_error = (moving_pulse_1[1] - moving_pulse_0[1]) - expected_shift
    print(
      f"P{self.degree}: variance growth / analytic = "
      f"{static_pulse_change / expected_variance_change:.4f}, "
      f"boosted / static = {moving_pulse_change / static_pulse_change:.4f}, "
      f"shift error / width = {shift_error / width:.3e}"
    )

    with self.subTest(degree=self.degree, check="analytic variance"):
      self.assertLess(
        abs(static_pulse_change / expected_variance_change - 1.0),
        0.10,
        f"static P{self.degree} diffusion rate does not match the analytic rate",
      )
    with self.subTest(degree=self.degree, check="boosted variance"):
      self.assertLess(
        abs(moving_pulse_change / static_pulse_change - 1.0),
        0.05,
        "a uniform boost changed the thick-limit diffusion rate",
      )
    with self.subTest(degree=self.degree, check="translation"):
      self.assertLess(
        abs(shift_error),
        0.01 * width,
        "the pulse does not advect with the material",
      )

    # Compare the aligned pulse directly. The Lagrangian grid preserves cell
    # ordering, so the static and moving arrays refer to the same material.
    energy_static = self._volumetric_radiation_energy(static_final)
    energy_moving = self._volumetric_radiation_energy(moving_final)
    pulse_mask = (np.abs(static_final.r) < half_width) & (
      np.abs(moving_final.r - expected_shift) < half_width
    )
    amplitude = float(static_final.params["problem.params.amp"])
    aligned_error = (
      np.abs(energy_moving[pulse_mask] - energy_static[pulse_mask]) / amplitude
    )
    print(
      f"P{self.degree}: aligned frame error mean = {np.mean(aligned_error):.3e}"
    )
    with self.subTest(degree=self.degree, check="aligned mean"):
      self.assertLess(
        np.mean(aligned_error),
        0.02,
        f"P{self.degree} aligned frame error exceeds 2%",
      )

    # Verify the equilibrium-diffusion constitutive law in the moving run:
    # F - v(E + P) = -c grad(E) / (3 kappa_R rho).
    flux = moving_final.get("specific_radiation_flux") / moving_final.get(
      "specific_volume"
    )
    material_velocity = moving_final.get("velocity")
    reduced_flux = np.clip(np.abs(flux) / (C_LIGHT * energy_moving), 0.0, 1.0)
    chi = eddington_factor(reduced_flux)
    pressure = chi * energy_moving
    comoving_flux = flux - material_velocity * (energy_moving + pressure)
    target_flux = (
      -C_LIGHT
      * np.gradient(energy_moving, moving_final.r)
      / (3.0 * kappa * moving_final.get("density"))
    )
    flux_scale = np.max(np.abs(target_flux[pulse_mask]))
    flux_error = (
      np.max(np.abs(comoving_flux[pulse_mask] - target_flux[pulse_mask]))
      / flux_scale
    )
    static_drift = static_1[0] / static_0[0] - 1.0
    moving_drift = moving_1[0] / moving_0[0] - 1.0
    print(
      f"P{self.degree}: flux law error = {flux_error:.3e}, energy drift "
      f"static = {static_drift:.3e}, moving = {moving_drift:.3e}"
    )
    with self.subTest(degree=self.degree, check="flux law"):
      self.assertLess(
        flux_error,
        0.01,
        "the moving radiation flux does not satisfy the thick-limit law",
      )

    with self.subTest(degree=self.degree, check="static conservation"):
      self.assertLess(abs(static_drift), 5.0e-4)
    with self.subTest(degree=self.degree, check="moving conservation"):
      self.assertLess(abs(moving_drift), 5.0e-4)


# P0 is not tested. On a Lagrangian mesh the equilibrium branch dissipates at
# a_eq = |v| / 3 (equilibrium_wavespeed_with_derivatives). At P0 the jump is
# O(h), so this adds a diffusivity a_eq h / 2 that depends on the frame:
# D_num / D = (v / c) tau_K / 2, about 1.6 at this boost. A speed without the
# v chi part, a_eq = |v - w|, removes it but makes P1 first order on the
# radiation smooth-flow test (test_rad_smooth_flow), so the frame dependence
# of P0 is accepted.
DEGREES = (1, 2)


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  for degree in DEGREES:
    suite.addTest(
      RadDynamicDiffusionHybridTest(
        executable_path=executable_path, degree=degree
      )
    )
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser()
  parser.add_argument("--executable", "-e")
  args = parser.parse_args()
  unittest.TextTestRunner(verbosity=2).run(
    create_test_suite(executable_path=args.executable)
  )
