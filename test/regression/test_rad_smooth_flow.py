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
  run_athelas,
)
from athelas_tools.athelas import Athelas

# Cell counts of the convergence study, and the step.
RESOLUTIONS = {1: (64, 128, 256), 2: (16, 32, 64)}
DT_TIMES_NX = {1: 120.0, 2: 2.0}

# Smallest accepted order on the finest pair.
MIN_ORDER = {1: 1.6, 2: 2.75}


def time_step(degree: int, nx: int) -> float:
  return DT_TIMES_NX[degree] / nx


# Time order on a fixed mesh: step counts of the study, and the smallest
# accepted order of each integrator on the finest pair.
TIME_STEPS = (128, 256, 512)
T_END = 200.0  # time.t_end of the deck
TIME_ORDER = {"IMEX_ARS222": (2, 1.8), "IMEX_ARS443": (3, 2.7)}

# Time order with the flux limiter active (rad_limiter_time_order.lua): step
# counts, the smallest accepted order, and the smallest accepted relative
# change of E_r by the limiter.
LIMITER_TIME_STEPS = (256, 512, 1024)
LIMITER_T_END = 8.0 / (16.0 * C_LIGHT)  # time.t_end of the deck
LIMITER_MIN_ORDER = 2.6
LIMITER_MIN_EFFECT = 1.0e-5

# An opacity of 100 cm^2/g keeps tau_h above 1e3 at every nx here,
# so theta ~ 1, while radiative diffusion acts on the cell scale.
DIFFUSIVE_OPACITY = 100.0
DIFFUSIVE_RESOLUTIONS = (16, 32, 64)


# This should be in a shared place..
def lagrange_basis(nodes, x: float):
  """Values of the Lagrange basis on `nodes` at the reference point x."""
  values = np.ones(len(nodes))
  for j, node_j in enumerate(nodes):
    for m, node_m in enumerate(nodes):
      if m != j:
        values[j] *= (x - node_m) / (node_j - node_m)
  return values


def radiation_energy_density(dataset: Athelas):
  """Volumetric radiation energy E at the nodes, (cell, node)."""
  return dataset.get("specific_radiation_energy", average=False) / dataset.get(
    "specific_volume", average=False
  )


def cauchy_difference(coarse: Athelas, fine: Athelas) -> float:
  """RMS difference of E between two grids at the coarse nodes, relative to
  the RMS of E on the fine grid.

  The fine grid has twice the cells. The initial density is uniform, so coarse
  cell i holds fine cells 2i and 2i + 1, and eta is proportional to mass in
  each cell. The nodes keep their mass, so a coarse node at eta has the mass
  fraction eta + 1/2 of its cell. The fine polynomial is evaluated at that
  mass label.
  """
  nodes = coarse.quadrature.nodes
  e_coarse = radiation_energy_density(coarse)
  e_fine = radiation_energy_density(fine)
  differences = []
  for q, eta in enumerate(nodes):
    fraction = eta + 0.5
    half = 0 if fraction < 0.5 else 1
    eta_fine = 2.0 * fraction - half - 0.5
    fine_values = e_fine[half::2] @ lagrange_basis(nodes, eta_fine)
    differences.append(e_coarse[:, q] - fine_values)
  differences = np.array(differences)
  return float(np.sqrt(np.mean(differences**2) / np.mean(e_fine**2)))


def nodal_entropy(dataset: Athelas):
  """Total specific entropy at the nodes in units of k / (mu m_p), up to a
  constant.

  The gas part is ln(e) / (gamma - 1) - ln(rho), with e the specific internal
  energy. The radiation part is (4/3) a^(1/4) E^(3/4) / rho.
  """
  gamma = float(dataset.params["eos.gamma"])
  mu = 1.0 + M_E / M_P
  tau = dataset.get("specific_volume", average=False)
  velocity = dataset.get("velocity", average=False)
  total = dataset.get("specific_total_fluid_energy", average=False)
  radiation = dataset.get("specific_radiation_energy", average=False)
  rho = 1.0 / tau
  internal = total - 0.5 * velocity * velocity
  gas = np.log(internal) / (gamma - 1.0) - np.log(rho)
  rad = (4.0 / 3.0) * A_RAD**0.25 * (radiation * rho) ** 0.75 / rho
  return gas + rad * mu * M_P / K_B


class RadSmoothFlowTestBase(AthelasRegressionTest):
  """Setup and runs shared by the radiation smooth-flow tests. It has no test
  method, so test discovery does not run it.
  """

  def __init__(self, methodName, executable_path, degree, name):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))
    infile = os.path.join(regression_dir, "test_inputs", "rad_smooth_flow.lua")

    if executable_path:
      executable = os.path.abspath(executable_path)
      build_required = False
    else:
      executable = "athelas"
      build_required = True

    super().__init__(
      test_name=methodName,
      src_dir=src_dir,
      build_dir=f"build_{name}_p{degree}",
      executable=executable,
      infile=infile,
      run_dir=f"run_{name}_p{degree}",
      build_type="Release",
      num_procs=2,
      build_required=build_required,
    )
    self.degree = degree

  def run_case(self, executable: str, nx: int, extra_args=()):
    """Run one resolution. Return the initial and final outputs."""
    basename = f"smooth_flow_nx{nx}"
    args = [
      "-i",
      os.path.abspath(self.infile),
      f"--mesh.nx={nx}",
      f"--basis.nnodes={self.degree + 1}",
      f"--output.dt_fixed={time_step(self.degree, nx)}",
      f'--output.basename="{basename}"',
      *extra_args,
    ]
    run_athelas(self, executable, args, ".", f"out_nx{nx}.dat")
    return (
      Athelas(f"{basename}_rad_smooth_flow_000000.ath"),
      Athelas(f"{basename}_rad_smooth_flow_final.ath"),
    )

  def runtime_executable(self) -> str:
    if os.path.isabs(self.executable):
      return self.executable
    return os.path.abspath(os.path.join(self.build_dir, self.executable))


class RadSmoothFlowTest(RadSmoothFlowTestBase):
  """Convergence of trapped radiation in a smooth flow on a moving mesh.

  The total specific entropy is constant on each Lagrangian node. The error
  is the mass-weighted L2 norm of its change at t_end, in units of
  k / (mu m_p). It measures the coupled space and time error of the implicit
  transport on the moving mesh, including the face velocity of the implicit
  stages.
  """

  def __init__(
    self,
    methodName="test_rad_smooth_flow",
    executable_path=None,
    degree=1,
  ):
    super().__init__(
      methodName=methodName,
      executable_path=executable_path,
      degree=degree,
      name="rad_smooth_flow",
    )

  def entropy_error(self, executable: str, nx: int) -> float:
    initial, final = self.run_case(executable, nx)
    change = nodal_entropy(final) - nodal_entropy(initial)
    mass = final.dm[:, np.newaxis] * final.quadrature.weights[np.newaxis, :]
    return float(np.sqrt(np.sum(mass * change**2) / np.sum(mass)))

  def test_rad_smooth_flow(self):
    runtime_executable = self.runtime_executable()
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    resolutions = RESOLUTIONS[self.degree]
    errors = [self.entropy_error(runtime_executable, nx) for nx in resolutions]
    orders = [
      np.log2(coarse / fine) for coarse, fine in zip(errors[:-1], errors[1:])
    ]
    expected = self.degree + 1
    for nx, error in zip(resolutions, errors):
      print(f"P{self.degree} nx={nx}: entropy error {error:.4e}")
    print(f"P{self.degree} observed orders: {np.round(orders, 2)}")

    with self.subTest(degree=self.degree, check="order"):
      self.assertGreater(
        orders[-1],
        MIN_ORDER[self.degree],
        f"P{self.degree} converges at order {orders[-1]:.2f}, "
        f"expected {expected}",
      )


class RadSmoothFlowDiffusionTest(RadSmoothFlowTestBase):
  """Third-order convergence of P2 when radiative diffusion is active.

  The flow compresses unevenly, so the mass-based nodes leave their
  affine positions and the SIPG gradients need the true cell map. See
  DIFFUSIVE_OPACITY.
  """

  def __init__(
    self, methodName="test_rad_smooth_flow_diffusion", executable_path=None
  ):
    super().__init__(
      methodName=methodName,
      executable_path=executable_path,
      degree=2,
      name="rad_smooth_flow_diffusion",
    )

  def test_rad_smooth_flow_diffusion(self):
    runtime_executable = self.runtime_executable()
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    opacity = [
      f"--opacity.kP={DIFFUSIVE_OPACITY}",
      f"--opacity.kR={DIFFUSIVE_OPACITY}",
    ]
    finals = [
      self.run_case(runtime_executable, nx, opacity)[1]
      for nx in DIFFUSIVE_RESOLUTIONS
    ]
    differences = [
      cauchy_difference(coarse, fine)
      for coarse, fine in zip(finals[:-1], finals[1:])
    ]
    orders = [
      np.log2(coarse / fine)
      for coarse, fine in zip(differences[:-1], differences[1:])
    ]
    for nx, difference in zip(DIFFUSIVE_RESOLUTIONS, differences):
      print(f"P2 diffusive nx={nx}: |E_nx - E_2nx| {difference:.4e}")
    print(f"P2 diffusive observed orders: {np.round(orders, 2)}")

    with self.subTest(check="order"):
      self.assertGreater(
        orders[-1],
        2.75,
        f"P2 with diffusion converges at order {orders[-1]:.2f}, expected 3",
      )


class RadSmoothFlowTimeOrderTest(RadSmoothFlowTestBase):
  """Time order of the IMEX integrators on a fixed mesh (P1, the deck nx).

  Only the step changes, so the spatial error is the same in every run and
  the difference of two runs with steps dt and dt / 2 is the time error. The
  error is the RMS difference of the nodal E_r and v between the two runs,
  relative to the RMS of the finer run.
  """

  def __init__(
    self, methodName="test_rad_smooth_flow_time_order", executable_path=None
  ):
    super().__init__(
      methodName=methodName,
      executable_path=executable_path,
      degree=1,
      name="rad_smooth_flow_time_order",
    )

  def run_steps(self, executable: str, integrator: str, steps: int):
    """Run with the fixed step t_end / steps. Return the final output."""
    basename = f"smooth_flow_{integrator.lower()}_n{steps}"
    args = [
      "-i",
      os.path.abspath(self.infile),
      f'--time.integrator="{integrator}"',
      f"--output.dt_fixed={T_END / steps}",
      f'--output.basename="{basename}"',
    ]
    run_athelas(self, executable, args, ".", f"out_{basename}.dat")
    return Athelas(f"{basename}_rad_smooth_flow_final.ath")

  def test_rad_smooth_flow_time_order(self):
    runtime_executable = self.runtime_executable()
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    def fields(dataset: Athelas):
      return (
        radiation_energy_density(dataset),
        dataset.get("velocity", average=False),
      )

    for integrator, (expected, minimum) in TIME_ORDER.items():
      finals = [
        fields(self.run_steps(runtime_executable, integrator, steps))
        for steps in TIME_STEPS
      ]
      for k, name in enumerate(("E_r", "v")):
        differences = [
          float(
            np.sqrt(np.mean((coarse[k] - fine[k]) ** 2) / np.mean(fine[k] ** 2))
          )
          for coarse, fine in zip(finals[:-1], finals[1:])
        ]
        order = np.log2(differences[0] / differences[1])
        print(
          f"{integrator} {name}: |u_N - u_2N| "
          + "  ".join(f"{d:.4e}" for d in differences)
          + f"  order {order:.2f}"
        )
        with self.subTest(integrator=integrator, variable=name):
          self.assertGreater(
            order,
            minimum,
            f"{integrator} {name} converges in time at order {order:.2f}, "
            f"expected {expected}",
          )


class RadLimiterTimeOrderTest(RadSmoothFlowTestBase):
  """Third-order convergence in time with the flux limiter active.

  The limiter is a function of the iterate. A limiter that is held fixed in
  the implicit solve makes the scheme first order in time. The mesh is fixed,
  as in RadSmoothFlowTimeOrderTest. A run without the limiter makes sure that
  the limiter is active: it must change E_r by much more than the time error.
  """

  def __init__(
    self, methodName="test_rad_limiter_time_order", executable_path=None
  ):
    super().__init__(
      methodName=methodName,
      executable_path=executable_path,
      degree=1,
      name="rad_limiter_time_order",
    )
    self.infile = os.path.join(
      os.path.dirname(self.infile), "rad_limiter_time_order.lua"
    )

  def run_steps(self, executable: str, steps: int, limiter: bool = True):
    """Run with the fixed step t_end / steps. Return the final E_r and F_r."""
    basename = f"limiter_{'on' if limiter else 'off'}_n{steps}"
    args = [
      "-i",
      os.path.abspath(self.infile),
      f"--output.dt_fixed={LIMITER_T_END / steps:.17g}",
      f"--radiation.sipg.flux_limiter={str(limiter).lower()}",
      f'--output.basename="{basename}"',
    ]
    run_athelas(self, executable, args, ".", f"out_{basename}.dat")
    final = Athelas(f"{basename}_rad_diffusion_final.ath")
    flux = final.get("specific_radiation_flux", average=False) / final.get(
      "specific_volume", average=False
    )
    return radiation_energy_density(final), flux

  def test_rad_limiter_time_order(self):
    runtime_executable = self.runtime_executable()
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    def difference(values, reference) -> float:
      return float(
        np.sqrt(np.mean((values - reference) ** 2) / np.mean(reference**2))
      )

    finals = [
      self.run_steps(runtime_executable, steps) for steps in LIMITER_TIME_STEPS
    ]
    unlimited = self.run_steps(
      runtime_executable, LIMITER_TIME_STEPS[-1], limiter=False
    )

    effect = difference(finals[-1][0], unlimited[0])
    print(f"Limiter effect on E_r: {effect:.4e}")
    with self.subTest(check="limiter active"):
      self.assertGreater(effect, LIMITER_MIN_EFFECT)

    for k, name in enumerate(("E_r", "F_r")):
      differences = [
        difference(coarse[k], fine[k])
        for coarse, fine in zip(finals[:-1], finals[1:])
      ]
      order = np.log2(differences[0] / differences[1])
      print(
        f"Limiter {name}: |u_N - u_2N| "
        + "  ".join(f"{d:.4e}" for d in differences)
        + f"  order {order:.2f}"
      )
      with self.subTest(check="order", variable=name):
        self.assertGreater(
          order,
          LIMITER_MIN_ORDER,
          f"{name} converges in time at order {order:.2f}, expected 3",
        )


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  for degree in RESOLUTIONS:
    suite.addTest(
      RadSmoothFlowTest(executable_path=executable_path, degree=degree)
    )
  suite.addTest(RadSmoothFlowDiffusionTest(executable_path=executable_path))
  suite.addTest(RadSmoothFlowTimeOrderTest(executable_path=executable_path))
  suite.addTest(RadLimiterTimeOrderTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser()
  parser.add_argument("--executable", "-e")
  args = parser.parse_args()
  unittest.TextTestRunner(verbosity=2).run(
    create_test_suite(executable_path=args.executable)
  )
