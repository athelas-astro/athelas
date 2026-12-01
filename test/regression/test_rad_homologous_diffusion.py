import os
import unittest

import numpy as np
from athelas_tools.athelas import Athelas
from regression_test import C_LIGHT, AthelasRegressionTest, run_athelas

# Thick weights of the cases: tau_h = kappa rho h / (k + 1) is about 0.3, 1,
# and 3 in the medium around the pulse (theta from about 0.08 to 0.9).
TAU_H = (0.3, 1.0, 3.0)
GEOMETRIES = ("planar", "spherical")

# Planck-to-Rosseland ratios. A large kappa_P / kappa_R, as in a supernova
# envelope (~1000), tests that the exchange terms of the momentum source vanish
# at the comoving equilibrium: kappa_P multiplies E_0 - a T^4, and the lab
# E - a T^4 is O(beta^2) E larger.
PLANCK_RATIOS = (1.0, 130.0)

# Medium density and cell width of the deck (both geometries).
RHO = 8.0
CELL_WIDTH = 4.0e10 / 256

# Half width of the measurement window, in pulse widths, about the pulse.
WINDOW = 3.0

MAX_ERROR = 0.10
RATIO_TOLERANCE = 0.06

SPHERICAL = [
  '--mesh.geometry="spherical"',
  "--mesh.xl=0.0",
  "--mesh.nx=128",
  '--bc.fluid.bc_i="reflecting"',
  '--bc.radiation.bc_i="reflecting"',
]


def comoving_flux(dataset: Athelas):
  """Cell averages of F0 = F - (E + P) u, with P = E / 3, from the nodes.

  The model is first order in u / c, and the relaxed flux is F0 = -D dE / dr.
  F0 is formed at the nodes because u and E both vary across a cell.
  Returns F0, E, and rho as cell averages.
  """
  weights = dataset.quadrature.weights

  def nodes(name):
    values = dataset.get(name, average=False)
    if values.shape[1] == weights.size + 2:
      values = values[:, 1:-1]
    return values

  rho = nodes("density")
  energy = nodes("specific_radiation_energy") * rho
  flux = nodes("specific_radiation_flux") * rho
  f0 = flux - nodes("velocity") * energy * 4.0 / 3.0

  def average(values):
    return (values * weights).sum(axis=1) / weights.sum()

  return average(f0), average(energy), average(rho)


class RadHomologousDiffusionTest(AthelasRegressionTest):
  """Relaxed radiation flux in a homologously expanding medium.

  Where the stiff momentum exchange holds, the comoving flux satisfies
  F - (E + P) u = -c / (3 kappa rho) dE / dr. The test checks this law around
  a diffusing pulse in a medium with a homologous velocity profile
  in planar and spherical geometry across the thick weight theta of the
  M1-SIPG model.
  """

  def __init__(
    self,
    methodName="test_rad_homologous_diffusion",
    executable_path=None,
    geometry="planar",
    tau_h=1.0,
    planck_ratio=1.0,
  ):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))
    infile = os.path.join(
      regression_dir, "test_inputs", "rad_homologous_diffusion.lua"
    )
    if executable_path:
      executable = os.path.abspath(executable_path)
      build_required = False
    else:
      executable = "athelas"
      build_required = True
    name = f"rad_homologous_{geometry}_tau{tau_h:g}_kp{planck_ratio:g}"
    super().__init__(
      test_name=methodName,
      src_dir=src_dir,
      build_dir=f"build_{name}",
      executable=executable,
      infile=infile,
      run_dir=f"run_{name}",
      build_type="Release",
      num_procs=2,
      build_required=build_required,
    )
    self.geometry = geometry
    self.tau_h = tau_h
    self.planck_ratio = planck_ratio

  def __str__(self):
    return (
      f"test_rad_homologous_diffusion[{self.label()}]"
      f" ({self.__class__.__module__}.{self.__class__.__name__})"
    )

  def label(self) -> str:
    return (
      f"{self.geometry}, tau_h={self.tau_h:g}, "
      f"kappa_P/kappa_R={self.planck_ratio:g}"
    )

  def test_rad_homologous_diffusion(self):
    runtime_executable = self.executable
    if not os.path.isabs(runtime_executable):
      runtime_executable = os.path.abspath(
        os.path.join(self.build_dir, runtime_executable)
      )
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    nnodes = 2
    kappa = self.tau_h * nnodes / (RHO * CELL_WIDTH)
    args = [
      "-i",
      os.path.abspath(self.infile),
      f"--opacity.kR={kappa:.17g}",
      f"--opacity.kP={self.planck_ratio * kappa:.17g}",
      *(SPHERICAL if self.geometry == "spherical" else []),
    ]
    run_athelas(self, runtime_executable, args, ".", "rad_homologous.log")

    final = Athelas("rad_homologous_rad_diffusion_final.ath")
    f0, energy, rho = comoving_flux(final)
    f_diffusion = -C_LIGHT / (3.0 * kappa * rho) * np.gradient(energy, final.r)

    # The window follows the material, which expands about x = 0.
    expansion = 1.0 + float(final.params["problem.params.v0"]) * (
      final.time / float(final.params["mesh.xr"])
    )
    width = float(final.params["problem.params.width"])
    window = np.abs(final.r) < WINDOW * width * expansion
    error = np.max(np.abs(f0[window] - f_diffusion[window])) / np.max(
      np.abs(f_diffusion[window])
    )
    ratio = np.sum(f0[window] * f_diffusion[window]) / np.sum(
      f_diffusion[window] ** 2
    )
    print(
      f"{self.label()}: max |F0 - F_diff| / "
      f"max |F_diff| = {error:.3e}, least-squares F0 / F_diff = {ratio:.4f}"
    )

    with self.subTest(check="flux law"):
      self.assertLess(
        error,
        MAX_ERROR,
        f"{self.label()}: the comoving flux does not relax to -D dE/dr",
      )
    with self.subTest(check="flux ratio"):
      self.assertLess(abs(ratio - 1.0), RATIO_TOLERANCE)


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  for geometry in GEOMETRIES:
    for tau_h in TAU_H:
      suite.addTest(
        RadHomologousDiffusionTest(
          executable_path=executable_path, geometry=geometry, tau_h=tau_h
        )
      )

    # A large Planck-to-Rosseland ratio at one thick weight.
    for planck_ratio in PLANCK_RATIOS[1:]:
      suite.addTest(
        RadHomologousDiffusionTest(
          executable_path=executable_path,
          geometry=geometry,
          tau_h=1.0,
          planck_ratio=planck_ratio,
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
