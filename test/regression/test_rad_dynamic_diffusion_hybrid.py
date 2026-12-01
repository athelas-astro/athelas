import os
import unittest

import h5py  # type: ignore[import]
import numpy as np
from athelas_tools.athelas import Athelas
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

# Half width of the pulse window, in pulse widths.
PULSE_WINDOW = 4.0

# Uniform boost of the moving run, v0 / c = 1e-3.
BOOST = 2.99792458e7

# Distance from the pulse, in pulse widths, beyond which a run's background
# is measured (the domain half width is 10 widths).
FAR_FIELD = 7.0

# The static and boosted runs have outflow boundaries. There the background
# pressure does work on the outside, so a third, closed static run (reflecting
# walls) checks the total energy.
REFLECTING = [
  '--bc.fluid.bc_i="reflecting"',
  '--bc.fluid.bc_o="reflecting"',
  '--bc.radiation.bc_i="reflecting"',
  '--bc.radiation.bc_o="reflecting"',
]


def lagrange_basis(nodes, x: float):
  """Values of the Lagrange basis on nodes at the reference point x."""
  values = np.ones(len(nodes))
  for j, node_j in enumerate(nodes):
    for m, node_m in enumerate(nodes):
      if m != j:
        values[j] *= (x - node_m) / (node_j - node_m)
  return values


def node_mass(dataset: Athelas):
  """Mass of each node, w_q dm/deta, (cell, node).

  The initial state is in pressure balance, so the density and dm/deta vary
  inside a cell.
  """
  with h5py.File(dataset.filename, "r") as f:
    dm_deta = np.asarray(f["mesh/dm_deta"])[dataset.sl]
  return dataset.quadrature.weights[np.newaxis, :] * dm_deta


def total_energy(dataset: Athelas) -> tuple[float, float]:
  """Total (gas + radiation) energy and radiation energy of the domain."""
  mass = node_mass(dataset)
  gas = dataset.get("specific_total_fluid_energy", average=False)
  radiation = dataset.get("specific_radiation_energy", average=False)
  return float(np.sum(mass * (gas + radiation))), float(
    np.sum(mass * radiation)
  )


def flux_law_error(dataset: Athelas, mask) -> float:
  """Error of the thick-limit law F_0 = -c dE/dr / (3 kappa_R rho).

  The volume average of the comoving flux over a cell equals
  -c (E_R - E_L) / (3 kappa_R rho dr), with E_L and E_R the energy density at
  its faces. The face values are the mean of the two DG traces. This
  comparison has no truncation error of its own, unlike a finite difference
  of cell averages.
  """
  kappa = float(dataset.params["opacity.kR"])
  tau = dataset.get("specific_volume", average=False)
  energy = dataset.get("specific_radiation_energy", average=False) / tau
  flux = dataset.get("specific_radiation_flux", average=False) / tau
  velocity = dataset.get("velocity", average=False)
  reduced_flux = np.clip(np.abs(flux) / (C_LIGHT * energy), 0.0, 1.0)
  pressure = eddington_factor(reduced_flux) * energy
  comoving_flux = flux - velocity * (energy + pressure)
  # The node volume is w_q tau_q dm/deta.
  volume = node_mass(dataset) * tau
  cell_flux = np.sum(volume * comoving_flux, axis=1) / np.sum(volume, axis=1)
  nodes = dataset.quadrature.nodes
  left = energy @ lagrange_basis(nodes, -0.5)
  right = energy @ lagrange_basis(nodes, 0.5)
  face = np.empty(len(energy) + 1)
  face[1:-1] = 0.5 * (right[:-1] + left[1:])
  face[0] = left[0]
  face[-1] = right[-1]
  density = dataset.dm / dataset.dr
  target = (
    -C_LIGHT * (face[1:] - face[:-1]) / (3.0 * kappa * density * dataset.dr)
  )
  scale = np.max(np.abs(target[mask]))
  return float(np.max(np.abs(cell_flux[mask] - target[mask])) / scale)


class RadDynamicDiffusionHybridTest(AthelasRegressionTest):
  """Verify the static and uniformly boosted thick-diffusion limits.

  A Gaussian radiation pulse diffuses in an optically thick, gas-pressure
  dominated medium, once at rest and once with a uniform boost. The pulse
  variance grows by about 0.4 width^2, so the checks measure the diffusion
  and not only the initial projection.
  """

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

    closed_args = [
      "-i",
      os.path.abspath(self.infile),
      f"--basis.nnodes={self.degree + 1}",
      *step_args,
      *REFLECTING,
      '--output.basename="rad_dynamic_closed"',
    ]
    run_athelas(self, runtime_executable, closed_args, ".", "out_closed.dat")

    static_initial = Athelas("rad_dynamic_static_rad_diffusion_000000.ath")
    static_final = Athelas("rad_dynamic_static_rad_diffusion_final.ath")
    moving_initial = Athelas("rad_dynamic_moving_rad_diffusion_000000.ath")
    moving_final = Athelas("rad_dynamic_moving_rad_diffusion_final.ath")

    floor = float(static_final.params["problem.params.background"])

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
        0.03,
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
    # F - v (E + P) = -c grad(E) / (3 kappa_R rho), with the cell-average
    # form (see flux_law_error).
    flux_error = flux_law_error(moving_final, pulse_mask)

    # In the closed run, the radiation energy that the pulse gives to the gas
    # must reappear as gas energy. Measure the change of the total energy
    # against the exchanged energy.
    total_0, radiation_0 = total_energy(
      Athelas("rad_dynamic_closed_rad_diffusion_000000.ath")
    )
    total_1, radiation_1 = total_energy(
      Athelas("rad_dynamic_closed_rad_diffusion_final.ath")
    )
    exchange = abs(radiation_1 - radiation_0)
    energy_error = abs(total_1 - total_0) / exchange
    print(
      f"P{self.degree}: flux law error = {flux_error:.3e}, total energy "
      f"change / exchange = {energy_error:.3e}"
    )
    with self.subTest(degree=self.degree, check="flux law"):
      self.assertLess(
        flux_error,
        2.0e-3,
        "the moving radiation flux does not satisfy the thick-limit law",
      )
    with self.subTest(degree=self.degree, check="total energy"):
      self.assertLess(
        energy_error,
        1.0e-8,
        "the closed run does not conserve total energy",
      )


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
