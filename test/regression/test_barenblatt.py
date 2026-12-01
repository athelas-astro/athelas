"""Nonlinear radiation diffusion with a power law opacity.

The deck test_inputs/barenblatt.lua sets a static LTE medium with the
marshak EOS and kappa = k T^-3. In the diffusion limit, E obeys the porous
medium equation, and the point-source (Barenblatt) solution is exact. See
src/pgen/barenblatt.cpp.

The opacity grows without bound toward the cold front. A single run thus
covers cells from tau_K ~ 0.1 (thick weight theta ~ 0.01) at the hot center
to theta -> 1 at the front. It is the only regression test of the hybrid
operator with an opacity that varies in space and with temperature, and of
the opacity temperature derivative in the implicit Jacobian.
"""

import os
import re
import unittest

import numpy as np

from athelas_tools.athelas import Athelas
from regression_test import A_RAD, C_LIGHT, AthelasRegressionTest, run_athelas


# Front radius at the end of each run.
FRONT_END = {"planar": 0.65, "spherical": 0.6}


def similarity(params, dimension):
  """Return (n, K, alpha, t0) of the Barenblatt solution for one run."""
  rho = float(params["problem.params.rho"])
  k_rho = float(params["opacity.kR"]) * rho ** float(params["opacity.rho_exp"])
  n = -float(params["opacity.t_exp"]) / 4.0
  conductivity = C_LIGHT / (6.0 * rho * k_rho * A_RAD**n)
  alpha = 1.0 / (n * dimension + 2.0)
  energy_center = A_RAD * float(params["problem.params.T_center"]) ** 4
  r_front = float(params["problem.params.r_front"])
  t0 = alpha * n * r_front**2 / (2.0 * conductivity * energy_center**n)
  return n, conductivity, alpha, t0


def exact_energy(params, dimension, run_time, radius):
  """Return the exact radiation energy density and the front radius."""
  n, _, alpha, t0 = similarity(params, dimension)
  ratio = (t0 + run_time) / t0
  energy_center = (
    A_RAD
    * float(params["problem.params.T_center"]) ** 4
    * ratio ** (-dimension * alpha)
  )
  r_front = float(params["problem.params.r_front"]) * ratio**alpha
  profile = np.clip(1.0 - (radius / r_front) ** 2, 0.0, None) ** (1.0 / n)
  energy_floor = A_RAD * float(params["problem.params.T_floor"]) ** 4
  return np.maximum(energy_center * profile, energy_floor), r_front


def read_history(path):
  """Return the history columns as a name -> array dict."""
  with open(path) as stream:
    header = stream.readline()
  history = np.atleast_2d(np.loadtxt(path))
  # Header: "# 0 Time [s] 1 Total Mass [g] ...". Split at the column numbers.
  names = re.split(r"\s+\d+\s+", " " + header.lstrip("#").strip())[1:]
  return {name.strip(): history[:, k] for k, name in enumerate(names)}


class BarenblattTest(AthelasRegressionTest):
  """Compare the nonlinear diffusion pulse with the exact solution."""

  def __init__(self, executable_path=None):
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))
    infile = os.path.join(regression_dir, "test_inputs", "barenblatt.lua")
    if executable_path:
      executable = os.path.abspath(executable_path)
      build_required = False
    else:
      executable = "athelas"
      build_required = True
    super().__init__(
      test_name="test_barenblatt",
      src_dir=src_dir,
      build_dir="build_barenblatt",
      executable=executable,
      infile=infile,
      run_dir="run_barenblatt",
      build_type="Release",
      num_procs=2,
      build_required=build_required,
    )

  def _run_case(self, geometry, degree, nx):
    """Run one case and return its measured errors."""
    executable = self.executable
    if not os.path.isabs(executable):
      executable = os.path.abspath(os.path.join(self.build_dir, executable))
    name = f"{geometry}_p{degree}_n{nx}"
    case_dir = os.path.abspath(name)
    os.mkdir(case_dir)

    # The deck sets the planar end time.
    geometry_arg = f'--mesh.geometry="{geometry}"'
    init_dir = os.path.join(case_dir, "init")
    os.mkdir(init_dir)
    init_args = ["-i", os.path.abspath(self.infile), "-o", "."]
    init_args += [geometry_arg, "--time.nlim=0"]
    run_athelas(self, executable, init_args, init_dir, "run.log")
    init_params = Athelas(
      os.path.join(init_dir, "barenblatt_barenblatt_000000.ath")
    ).params
    dimension = 3 if geometry == "spherical" else 1
    _, _, alpha, t0 = similarity(init_params, dimension)
    r_front = float(init_params["problem.params.r_front"])
    t_end = t0 * ((FRONT_END[geometry] / r_front) ** (1.0 / alpha) - 1.0)
    args = [
      "-i",
      os.path.abspath(self.infile),
      "-o",
      ".",
      geometry_arg,
      f"--basis.nnodes={degree + 1}",
      f"--mesh.nx={nx}",
      f"--time.t_end={t_end:.17g}",
      f"--output.dt_hdf5={t_end:.17g}",
    ]
    run_athelas(self, executable, args, case_dir, "run.log")
    with open(os.path.join(case_dir, "run.log")) as stream:
      log = stream.read()

    initial = Athelas(
      os.path.join(case_dir, "barenblatt_barenblatt_000000.ath")
    )
    final = Athelas(os.path.join(case_dir, "barenblatt_barenblatt_final.ath"))
    params = final.params

    rho = 1.0 / final.get("specific_volume")
    velocity = final.get("velocity")
    radiation = final.get("specific_radiation_energy")
    gas = final.get("specific_total_fluid_energy") - 0.5 * velocity**2
    exact, r_front = exact_energy(params, dimension, final.time, final.r)
    exact_specific = exact / rho
    weights = final.dm
    inside = (
      exact > 1.0001 * A_RAD * float(params["problem.params.T_floor"]) ** 4
    )

    l1_error = np.sum(weights * np.abs(radiation - exact_specific)) / np.sum(
      weights * exact_specific
    )

    def second_moment(dataset):
      e = dataset.get("specific_radiation_energy")
      return np.sum(dataset.dm * e * dataset.r**2) / np.sum(dataset.dm * e)

    moment_ratio = second_moment(final) / second_moment(initial)
    exact_ratio = (r_front / float(params["problem.params.r_front"])) ** 2
    moment_error = abs(moment_ratio / exact_ratio - 1.0)

    temperature = (rho * gas / A_RAD) ** 0.25
    kappa = float(params["opacity.kR"]) * temperature ** float(
      params["opacity.t_exp"]
    )
    tau = rho * kappa * final.dr / (degree + 1)
    theta = tau**2 / (1.0 + tau**2)

    history = read_history(os.path.join(case_dir, "athelas.hst"))
    total_energy = history["Total Energy [erg]"]
    result = {
      "l1_error": float(l1_error),
      "moment_error": float(moment_error),
      "energy_drift": float(
        np.max(np.abs(total_energy / total_energy[0] - 1.0))
      ),
      "lte_error": float(np.max(np.abs(gas / radiation - 1.0)[inside])),
      "theta_min": float(np.min(theta[inside])),
      "theta_max": float(np.max(theta[inside])),
      "rejected": "rejected" in log,
    }
    print(
      f"barenblatt {name}: L1={result['l1_error']:.3e}, "
      f"moment={result['moment_error']:.3e}, "
      f"energy={result['energy_drift']:.3e}, lte={result['lte_error']:.3e}, "
      f"theta=[{result['theta_min']:.3f}, {result['theta_max']:.4f}]"
    )
    return result

  def _check_case(self, result, l1_tolerance, moment_tolerance):
    self.assertLess(result["energy_drift"], 1.0e-12, "total energy drift")
    self.assertLess(result["lte_error"], 1.0e-3, "gas and radiation not in LTE")
    self.assertFalse(result["rejected"], "a step was rejected")
    self.assertLess(result["l1_error"], l1_tolerance, "L1 energy error")
    self.assertLess(result["moment_error"], moment_tolerance, "<r^2> growth")

  def test_barenblatt(self):
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    # The element that holds the initial front starts at the cell averages
    # of the exact profile (src/pgen/barenblatt.cpp), so P2 starts without
    # an undershoot below the cold background.
    for degree, nx in ((1, 256), (2, 128)):
      planar = self._run_case("planar", degree, nx)
      with self.subTest(case=f"planar P{degree} n{nx}"):
        self._check_case(planar, 1.0e-3, 2.0e-3)
        self.assertLess(planar["theta_min"], 0.1, "no transparent cells")
        self.assertGreater(planar["theta_max"], 0.99, "no opaque cells")

    for degree in (1, 2):
      spherical = self._run_case("spherical", degree, 128)
      with self.subTest(case=f"spherical P{degree} n128"):
        self._check_case(spherical, 3.0e-3, 3.0e-3)
        self.assertGreater(spherical["theta_max"], 0.99, "no opaque cells")


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(BarenblattTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(
    description="Run the nonlinear radiation diffusion (Barenblatt) test"
  )
  parser.add_argument(
    "--executable",
    "-e",
    help="Path to an existing executable to use instead of building",
  )
  args = parser.parse_args()
  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
