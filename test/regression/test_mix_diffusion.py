import os
import shutil
import subprocess
import unittest

import h5py  # type: ignore[import]
import numpy as np

from test_gravity_conservation import _read_history


def _nodal(f, name):
  meta = f["metadata/variables/" + name]
  location = meta["location"][()][0].decode()
  index = int(meta["index"][()][0])
  data = f["fields/" + location][()][1:-1]
  if location == "derived":
    data = data[:, 1:-1, :]
  return data[:, :, index]


class MixDiffusionTest(unittest.TestCase):
  """The mixing operator against exact solutions (problem mix_diffusion).

  A uniform gas at rest with A = B = D = 0. With uniform kappa a Gaussian
  tracer diffuses with constant eta (planar and spherical). A Barenblatt
  profile in kappa tests the nonlinear self-diffusion of kappa and the speed
  of its front. The deck constants: c_s = 1, eta = C kappa0 c_s l = 1.25e-3.
  """

  ETA = 0.1 * 0.0125 * 1.0 * 1.0
  SIGMA0 = 0.05
  # Barenblatt: C = 1, l = 4.75, so D0 = 4.75 and T = 1 + D0 t / 2.
  BARENBLATT = [
    '--problem.params.profile="barenblatt"',
    "--problem.params.c0=1.875e-3",
    "--problem.params.tau0=1.0",
    "--mix.C=1.0",
    "--mix.length_scale=4.75",
    "--problem.params.tracers={}",
  ]
  C0 = 1.875e-3
  D0 = 4.75

  def __init__(self, methodName="test_mix_diffusion", executable_path=None):
    super().__init__(methodName)
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    self.infile = os.path.join(
      regression_dir, "test_inputs", "mix_gaussian.lua"
    )
    self.run_dir = os.path.join(regression_dir, "run_mix_diffusion")
    self.executable = (
      os.path.abspath(executable_path) if executable_path else None
    )

  def setUp(self):
    if self.executable is None:
      self.skipTest(
        "requires an existing executable (run with -e /path/to/athelas)"
      )

  def tearDown(self):
    if os.path.isdir(self.run_dir):
      shutil.rmtree(self.run_dir)

  def _run(self, tag, args):
    out_dir = os.path.join(self.run_dir, tag)
    os.makedirs(out_dir)
    env = dict(os.environ, OMP_NUM_THREADS="2")
    result = subprocess.run(
      [self.executable, "-i", self.infile, "-o", out_dir + "/", *args],
      cwd=out_dir,
      env=env,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
      self.fail(
        f"athelas ({tag}) failed:\n{result.stderr.decode(errors='replace')}"
      )
    return out_dir

  @staticmethod
  def _load(out_dir, name):
    with h5py.File(os.path.join(out_dir, "mix_diffusion_final.ath"), "r") as f:
      return dict(
        t=f["info/time"][()][0],
        r=f["mesh/r_q"][()][1:-1, 1:-1],
        weight=f["basis/weights"][()][None, :] * f["mesh/dm_deta"][()][1:-1],
        value=_nodal(f, name),
        velocity=_nodal(f, "velocity"),
      )

  @staticmethod
  def _kappa_integrals(out_dir):
    """The integral of kappa dm in the first and the final output. With no
    kappa source the mixing operator conserves it."""
    totals = []
    for name in ("mix_diffusion_000000.ath", "mix_diffusion_final.ath"):
      with h5py.File(os.path.join(out_dir, name), "r") as f:
        weight = f["basis/weights"][()][None, :] * f["mesh/dm_deta"][()][1:-1]
        totals.append(float(np.sum(weight * _nodal(f, "mix.kappa"))))
    return totals

  def _gaussian_error(self, out_dir, dim, x0):
    d = self._load(out_dir, "tracer.gaussian")
    s2 = self.SIGMA0**2 + 2.0 * self.ETA * d["t"]
    exact = (self.SIGMA0**2 / s2) ** (dim / 2) * np.exp(
      -((d["r"] - x0) ** 2) / (2.0 * s2)
    )
    error = np.sum(d["weight"] * np.abs(d["value"] - exact))
    return error / np.sum(d["weight"] * exact), d

  def test_mix_diffusion(self):
    os.makedirs(self.run_dir)

    cases = {
      "planar p1": (1, 0.5, ["--basis.nnodes=2"], 1.7),
      "spherical p1": (
        3,
        0.0,
        [
          "--basis.nnodes=2",
          '--mesh.geometry="spherical"',
          "--problem.params.x0=0.0",
        ],
        1.7,
      ),
      "planar p2": (1, 0.5, ["--basis.nnodes=3"], 2.7),
    }
    for name, (dim, x0, args, min_order) in cases.items():
      errors = []
      for nx in (32, 64):
        out_dir = self._run(
          f"{name.replace(' ', '_')}_{nx}", [*args, f"--mesh.nx={nx}"]
        )
        error, d = self._gaussian_error(out_dir, dim, x0)
        errors.append(error)
      with self.subTest(f"gaussian {name} accuracy"):
        self.assertLess(errors[-1], 1.0e-2)
      with self.subTest(f"gaussian {name} order"):
        self.assertGreater(np.log2(errors[0] / errors[1]), min_order)
      with self.subTest(f"gaussian {name} gas at rest"):
        self.assertLess(np.abs(d["velocity"]).max(), 1.0e-12)
      with self.subTest(f"gaussian {name} tracer conservation"):
        history = _read_history(os.path.join(out_dir, "mix_diffusion.hst"))
        mass = history["Total Tracer gaussian Mass [g]"]
        self.assertLess(abs(mass[-1] - mass[0]) / mass[0], 1.0e-12)

    # Barenblatt profile in kappa.
    out_dir = self._run(
      "barenblatt", [*self.BARENBLATT, "--basis.nnodes=2", "--mesh.nx=64"]
    )
    d = self._load(out_dir, "mix.kappa")
    T = 1.0 + 0.5 * self.D0 * d["t"]
    exact = np.maximum(
      0.0, self.C0 - (d["r"] - 0.5) ** 2 / (12.0 * T ** (2.0 / 3.0))
    ) / np.cbrt(T)
    error = np.sum(d["weight"] * np.abs(d["value"] - exact)) / np.sum(
      d["weight"] * exact
    )
    front_exact = np.sqrt(12.0 * self.C0) * np.cbrt(T)
    front = np.abs(d["r"][d["value"] > 1.0e-3 * exact.max()] - 0.5).max()
    with self.subTest("barenblatt accuracy"):
      self.assertLess(error, 5.0e-3)
    with self.subTest("barenblatt front"):
      self.assertLess(abs(front - front_exact) / front_exact, 0.05)
    with self.subTest("barenblatt kappa conservation"):
      first, last = self._kappa_integrals(out_dir)
      self.assertLess(abs(last - first) / first, 1.0e-12)

    self._homologous_case()

  def _homologous_case(self):
    """Free homologous expansion (v = v0 r / r_max, spherical) with strong
    mixing (C = 10). The deviatoric strain D = r d(v/r)/dr is zero, so the
    momentum and energy mixing add no force and no heat: the run must equal
    the run without mixing (C = 0) up to the hydro's own small departure from
    homologous flow at the boundaries. The scalar (Duffell) form of the
    velocity mixing would change v and heat the gas in this problem.
    """
    args = [
      '--problem.params.profile="homologous"',
      "--problem.params.v0=0.5",
      '--mesh.geometry="spherical"',
      '--bc.fluid.bc_o="outflow"',
      "--time.t_end=0.2",
      "--output.dt_hdf5=0.2",
      "--problem.params.tracers={}",
      "--basis.nnodes=2",
      "--mesh.nx=64",
    ]
    states = {}
    for tag, c in (("on", "10.0"), ("off", "0.0")):
      out_dir = self._run(f"homologous_{tag}", [*args, f"--mix.C={c}"])
      with h5py.File(
        os.path.join(out_dir, "mix_diffusion_final.ath"), "r"
      ) as f:
        weight = (
          4.0
          * np.pi
          * f["basis/weights"][()][None, :]
          * f["mesh/dm_deta"][()][1:-1]
        )
        states[tag] = (
          _nodal(f, "velocity"),
          _nodal(f, "specific_total_fluid_energy"),
          weight,
        )
    v_on, e_on, weight = states["on"]
    v_off, e_off, _ = states["off"]
    kinetic = np.sum(weight * 0.5 * v_off**2)
    heat = np.sum(weight * ((e_on - 0.5 * v_on**2) - (e_off - 0.5 * v_off**2)))
    with self.subTest("homologous no force"):
      self.assertLess(np.abs(v_on - v_off).max() / np.abs(v_off).max(), 5.0e-3)
    with self.subTest("homologous no heating"):
      self.assertLess(abs(heat) / kinetic, 1.0e-4)


def create_test_suite(executable_path=None):
  suite = unittest.TestSuite()
  suite.addTest(MixDiffusionTest(executable_path=executable_path))
  return suite


if __name__ == "__main__":
  import argparse

  parser = argparse.ArgumentParser(description="Run the mix diffusion test")
  parser.add_argument(
    "--executable", "-e", help="Path to an existing executable"
  )
  args = parser.parse_args()

  runner = unittest.TextTestRunner(verbosity=2)
  runner.run(create_test_suite(executable_path=args.executable))
