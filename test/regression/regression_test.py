import argparse
import os
import shlex
import shutil
import subprocess
import sys
import unittest
import warnings

import h5py  # type: ignore[import]
import numpy as np
from athelas_tools.athelas import Athelas

# Physical constants in CGS. The values are the same as src/utils/constants.hpp.
C_LIGHT = 2.99792458e10
A_RAD = 7.5657332502800007e-15
K_B = 1.380649e-16
M_E = 9.1093837015e-28
M_P = 1.67262192369e-24


def eddington_factor(reduced_flux):
  """Return the M1 (Levermore) Eddington factor chi(f).

  The formula is the same as eddington_factor in src/radiation/rad_utilities.hpp.
  """
  return (3.0 + 4.0 * np.power(reduced_flux, 2.0)) / (
    5.0 + 2.0 * np.sqrt(4.0 - 3.0 * np.power(reduced_flux, 2.0))
  )


def athelas_env(threads=None):
  """Return the process environment for one athelas run.

  With ``threads``, OMP_NUM_THREADS is that count. Otherwise it is kept when
  the caller sets it (the CI matrix does), and one thread is used if not:
  these one-dimensional problems are too small to amortize OpenMP launch
  overhead. All runs of one test use the same count, so tests that compare
  runs exactly see the same reduction order.
  """
  env = os.environ.copy()
  if threads is not None:
    env["OMP_NUM_THREADS"] = str(threads)
  else:
    env.setdefault("OMP_NUM_THREADS", "1")
  env["OMP_PROC_BIND"] = "false"
  return env


def build_athelas(test_case, src_dir, build_dir):
  """Configure and build athelas in build_dir. Return the executable path.

  The test fails if build_dir exists or if the build fails.
  """
  if os.path.isdir(build_dir):
    test_case.fail(
      f"Build dir '{build_dir}' already exists; clean before testing"
    )
  os.mkdir(build_dir)
  try:
    subprocess.run(
      [
        "cmake",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DATHELAS_ENABLE_UNIT_TESTS=OFF",
        src_dir,
      ],
      cwd=build_dir,
      check=True,
      capture_output=True,
    )
    subprocess.run(
      ["cmake", "--build", ".", "--parallel"],
      cwd=build_dir,
      check=True,
      capture_output=True,
    )
  except subprocess.CalledProcessError as e:
    test_case.fail(f"Build failed: {e.stderr.decode(errors='replace')}")
  return os.path.abspath(os.path.join(build_dir, "athelas"))


def run_athelas(test_case, executable, args, cwd, logname, threads=None):
  """Run athelas with args in cwd and write stdout to cwd/logname.

  ``threads`` sets OMP_NUM_THREADS (see athelas_env). The test fails if
  athelas returns a nonzero exit code.
  """
  with open(os.path.join(cwd, logname), "w") as out:
    try:
      subprocess.run(
        [executable, *args],
        cwd=cwd,
        check=True,
        stdout=out,
        stderr=subprocess.PIPE,
        env=athelas_env(threads),
      )
    except subprocess.CalledProcessError as e:
      test_case.fail(
        f"athelas failed ({' '.join(args)}): "
        f"{e.stderr.decode(errors='replace')}"
      )


def field_scale(array) -> np.ndarray:
  """Return the scale of each entry of a field: the largest magnitude of its
  variable.

  A field with three or more axes is (cell, node, variable): each index of the
  last axis is one variable. A field with fewer axes is one variable.
  """
  magnitude = np.abs(np.asarray(array, dtype=float))
  if magnitude.size == 0:
    return magnitude
  if magnitude.ndim >= 3:
    axes = tuple(range(magnitude.ndim - 1))
    scale = np.max(magnitude, axis=axes, keepdims=True)
  else:
    scale = np.max(magnitude)
  return np.broadcast_to(scale, magnitude.shape)


# Absolute floor of every comparison. It ignores round-off in quantities of
# order one that are near zero, for example a mass fraction of 1e-19.
ABSOLUTE_FLOOR = 100.0 * np.finfo(float).eps


def soft_equiv(
  val: float, ref: float, rtol: float = 1.0e-5, scale: float = 0.0
) -> bool:
  """Return True when |val - ref| <= rtol (|ref| + scale) + ABSOLUTE_FLOOR.

  scale is the magnitude of the variable (field_scale). It gives entries near
  zero a tolerance on the scale of their field. NaN compares false.
  """
  bound = rtol * (abs(ref) + scale) + ABSOLUTE_FLOOR
  if not abs(val - ref) <= bound:
    print(f"val {val}, ref {ref}, |val - ref| {abs(val - ref)}, bound {bound}")
    return False
  return True


class AthelasRegressionTest(unittest.TestCase):
  def __init__(
    self,
    test_name="test_sod",
    src_dir="",
    build_dir="./build",
    executable="./athelas",
    infile="test_inputs/sod.toml",
    varlist=None,
    run_dir="./run",
    build_type="Release",
    num_procs=4,
    goldfile=None,
    upgold=False,
    tolerance=1.0e-5,
    build_required=True,
    compression_factor=2,
    output_basename=None,
    extra_args=(),
  ):
    if varlist is None:
      varlist = ["grid/x"]
    super().__init__(test_name)
    self.src_dir = src_dir
    self.build_dir = build_dir
    self.build_type = build_type
    self.executable = executable
    self.infile = infile
    self.varlist = varlist
    self.run_dir = os.path.relpath(run_dir)
    self.num_procs = num_procs
    self.goldfile = goldfile
    self.upgold = upgold
    self.tolerance = tolerance
    self.build_required = build_required
    self.compression_factor = compression_factor
    self.output_basename = output_basename
    # Command-line overrides appended to every run_code run.
    self.extra_args = list(extra_args)

  # End __init__

  def build_code(self):
    if os.path.isdir(self.build_dir):
      self.fail(
        f"Build dir '{self.build_dir}' already exists. Remove it before "
        "regression testing."
      )
    os.mkdir(self.build_dir)
    # Run cmake in build_dir with cwd, not os.chdir: a failed configure or
    # compile then cannot leave the process in build_dir.

    # Base configure options
    configure_options = ""

    if self.build_type == "Release":
      configure_options += "-DCMAKE_BUILD_TYPE=Release "
    elif self.build_type == "Debug":
      configure_options += "-DCMAKE_BUILD_TYPE=Debug "
    else:  # TODO: more cmake build types
      self.fail(f"Build type '{self.build_type}' not known!")
    configure_options += "-DATHELAS_ENABLE_UNIT_TESTS=OFF "

    cmake_call = ""
    cmake_call += "cmake "
    for option in configure_options:
      cmake_call += option
    # cmake opts
    cmake_call += self.src_dir

    # Configure
    print("Configuring the source...")
    try:
      subprocess.run(
        cmake_call,
        shell=True,
        cwd=self.build_dir,
        check=True,
        capture_output=True,
      )
    except subprocess.CalledProcessError as e:
      self.fail(f"Configure failed with error: {e.stderr.decode()}")

    # Compile
    print("Compiling the source...")
    try:
      subprocess.run(
        "cmake --build . --parallel " + str(self.num_procs),
        shell=True,
        cwd=self.build_dir,
        check=True,
        capture_output=True,
      )
    except subprocess.CalledProcessError as e:
      self.fail(f"Compilation failed with error: {e.stderr.decode()}")

  # End build_code

  def setUp(self):
    """Set up the test environment by compiling the code if required."""
    if self.build_required:
      self.build_code()

  # end setUp

  def tearDown(self):
    """Clean up the generated executable after the test."""
    self.cleanup()

  def run_code(self):
    if self.build_required and not os.path.isdir(self.build_dir):
      self.build_code()

    # Check if executable exists
    if os.path.isabs(self.executable):
      # For absolute path, check directly
      if not os.path.isfile(self.executable):
        self.fail(f"Executable '{self.executable}' does not exist!")
    else:
      if self.build_required:
        executable_path = os.path.join(self.build_dir, self.executable)
        if not os.path.isfile(executable_path):
          self.fail(
            f"Executable '{executable_path}' does not exist after building!"
          )
        # Update executable path to be relative to run directory
        self.executable = os.path.join("../", self.build_dir, self.executable)

    if os.path.isdir(self.run_dir):
      self.fail(
        f"Run dir '{self.run_dir}' already exists. Remove it before "
        "regression testing."
      )
    os.mkdir(self.run_dir)
    os.chdir(self.run_dir)

    run_cmd = ""  # empty now, can accomodate mpi runs
    print("\nRunning athelas...")
    run_env = athelas_env()
    if os.path.isabs(self.executable):
      # For absolute executable path, use absolute path for input file too
      infile = os.path.abspath(self.infile)
      command = run_cmd + self.executable + " -i " + infile
    else:
      command = run_cmd + self.executable + f" -i {self.infile}"
    command += "".join(" " + shlex.quote(arg) for arg in self.extra_args)

    with open("out.dat", "w") as outfile:
      result = subprocess.run(
        command,
        check=False,
        shell=True,
        stdout=outfile,
        stderr=subprocess.PIPE,
        env=run_env,
      )
    if result.returncode != 0:
      self.fail(f"Execution failed with error: {result.stderr.decode()}")

  # End run_code

  def load_output(self, fn, varlist, with_scales=False):
    """Load the variables of varlist without ghost cells, flattened and
    concatenated. with_scales: also return field_scale of each entry."""
    with h5py.File(fn, "r") as f:
      outs = []
      scales = []
      for v in varlist:
        data = f[v][1:-1, ...]  # type: ignore
        outs.append(np.asarray(data).flatten())
        scales.append(field_scale(data).flatten())
    if with_scales:
      return np.concatenate(outs), np.concatenate(scales)
    return np.concatenate(outs)

  # End load_output

  def compare_gold(self):
    """
    compare to gold data
    """
    # check if sim data exist
    if not os.path.isfile("out.dat"):
      self.fail("Simulation data do not exist!")

    # load sim data
    basename = self.output_basename
    if basename is None:
      basename = os.path.splitext(os.path.basename(self.infile))[0]
    filename = basename + "_final.ath"
    variables_data, scales = self.load_output(
      filename, self.varlist, with_scales=True
    )

    # Compress results, if desired: keep every compression_factor-th entry.
    count = len(variables_data) // self.compression_factor
    stride = self.compression_factor
    variables_data = variables_data[: count * stride : stride]
    scales = scales[: count * stride : stride]

    success = True

    # Use the goldfile path if provided, otherwise construct it
    if self.goldfile:
      gold_name = self.goldfile
    else:
      gold_name = os.path.join("../goldfiles", basename) + ".gold"

    if self.upgold:
      np.savetxt(gold_name, variables_data, newline="\n")
    else:
      gold_variables = np.loadtxt(gold_name)
      if len(gold_variables) != len(variables_data):
        self.fail(
          f"Gold file has {len(gold_variables)} entries, the run has "
          f"{len(variables_data)}."
        )
      else:
        # |val - ref| <= rtol (|ref| + scale) + ABSOLUTE_FLOOR, with the
        # variable scale of the simulation (field_scale).
        bound = (
          self.tolerance * (np.abs(gold_variables) + scales) + ABSOLUTE_FLOOR
        )
        mismatch = ~(np.abs(variables_data - gold_variables) <= bound)
        if np.any(mismatch):
          success = False
          count = np.count_nonzero(mismatch)
          print(f"{count} of {len(mismatch)} entries differ")

    # Report upgolding, success, or failure
    if self.upgold:
      print(f"Gold file {gold_name} updated!")
      return True
    else:
      if success:
        return True
      else:
        mean_error = np.mean(variables_data - gold_variables)
        max_error = np.max(np.fabs(variables_data - gold_variables))
        max_frac_error = np.max(
          np.fabs(variables_data - gold_variables)
          / np.clip(np.fabs(gold_variables), 1.0e-100, None)
        )

        print(f"Mean error:           {mean_error}")
        print(f"Max error:            {max_error}")
        print(f"Max fractional error: {max_frac_error}")
        return False

  # End compare_gold

  def cleanup(self):
    """
    Clean up working directory after testing.
    Only cleans up build directory if we actually built the code (build_required=True).
    """
    if (
      os.getcwd().split(os.sep)[-1] == self.build_dir
      or os.getcwd().split(os.sep)[-1] == self.run_dir
    ):
      os.chdir("..")

    if os.path.isabs(self.build_dir):
      raise ValueError(
        "Absolute paths not allowed for build dir -- unsafe when cleaning up!"
      )

    if os.path.isabs(self.run_dir):
      raise ValueError(
        "Absolute paths not allowed for run dir -- unsafe when cleaning up!"
      )

    # Close outputs that are still open, for example in the traceback of a
    # failed check. On NFS an open file that is deleted stays as a .nfs file,
    # and the run directory cannot be removed.
    Athelas.close_all()

    # Only clean up build directory if we actually built the code
    if self.build_required and os.path.exists(self.build_dir):
      try:
        shutil.rmtree(self.build_dir)
      except Exception:
        warnings.warn(f"Error cleaning up build directory '{self.build_dir}'!")

    if os.path.exists(self.run_dir):
      try:
        shutil.rmtree(self.run_dir)
      except Exception:
        warnings.warn(f"Error cleaning up run directory '{self.run_dir}'!")

  # End cleanup


class RestartTestCase(unittest.TestCase):
  """Base of the restart tests: a run resumed from a checkpoint must end
  bitwise equal to the run it was taken from.

  Restarts are bitwise reproducible in serial, so every run of these tests
  uses one OpenMP thread, whatever the caller sets. A subclass sets:

  INPUT     the deck, a file name in test_inputs/
  BASENAME  the output basename of the deck
  DATASETS  the datasets that a restart must reproduce; None means every
            dataset except the build metadata

  and may override extra_args() for arguments that every run needs and
  check_midpoint() to check the checkpoint before the restart. The baseline
  writes its midpoint checkpoint as <BASENAME>_000001.ath. Without a prebuilt
  executable, the class builds athelas once for all of its tests.
  """

  INPUT = ""
  BASENAME = ""
  DATASETS = None
  THREADS = 1
  _built_executable = None

  def __init__(self, methodName, executable_path=None):
    super().__init__(methodName)
    regression_dir = os.path.dirname(os.path.abspath(__file__))
    self.src_dir = os.path.abspath(os.path.join(regression_dir, "../../"))
    self.infile = os.path.join(regression_dir, "test_inputs", self.INPUT)
    self.name = os.path.splitext(self.INPUT)[0]
    self.run_dir = f"run_{self.name}_{methodName}"
    self.executable = (
      os.path.abspath(executable_path) if executable_path else None
    )

  @classmethod
  def suite(cls, executable_path=None):
    """All test methods of the class, as a suite."""
    loader = unittest.TestLoader()
    return unittest.TestSuite(
      cls(method, executable_path=executable_path)
      for method in loader.getTestCaseNames(cls)
    )

  @classmethod
  def main(cls, description):
    """Command-line entry point: run the suite, exit with its status."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
      "--executable",
      "-e",
      help="Path to a prebuilt athelas executable (skips build)",
    )
    args = parser.parse_args()
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(cls.suite(executable_path=args.executable))
    sys.exit(0 if result.wasSuccessful() else 1)

  @classmethod
  def tearDownClass(cls):
    if cls._built_executable is not None:
      shutil.rmtree(os.path.dirname(cls._built_executable))
      cls._built_executable = None

  def setUp(self):
    if self.executable is None:
      cls = type(self)
      if cls._built_executable is None:
        cls._built_executable = build_athelas(
          self, self.src_dir, f"build_{self.name}"
        )
      self.executable = cls._built_executable
    if os.path.isdir(self.run_dir):
      shutil.rmtree(self.run_dir)
    os.makedirs(self.run_dir)

  def tearDown(self):
    if os.path.isdir(self.run_dir):
      shutil.rmtree(self.run_dir)

  def extra_args(self):
    """Arguments added to every run."""
    return []

  def check_midpoint(self, midpoint):
    """Checks on the midpoint checkpoint before the restart."""

  def run_case(self, args, name):
    """Run athelas in a new subdirectory `name`; return the directory."""
    cwd = os.path.join(self.run_dir, name)
    os.makedirs(cwd)
    run_athelas(
      self,
      self.executable,
      [*args, *self.extra_args()],
      cwd,
      f"{name}.log",
      threads=self.THREADS,
    )
    return cwd

  def final(self, run):
    """The final output file of a run directory."""
    path = os.path.join(run, f"{self.BASENAME}_final.ath")
    self.assertTrue(os.path.isfile(path), f"{path} missing")
    return path

  def baseline_midpoint(self):
    """Run the deck; return the run directory and its midpoint checkpoint."""
    baseline = self.run_case(["-i", self.infile, "-o", "."], "baseline")
    midpoint = os.path.abspath(
      os.path.join(baseline, f"{self.BASENAME}_000001.ath")
    )
    self.assertTrue(os.path.isfile(midpoint), f"{midpoint} missing")
    return baseline, midpoint

  def assert_same_datasets(
    self, file_a, file_b, names=None, exclude=(), what="restart"
  ):
    """Every dataset in `names` is bitwise equal in the two files. Without
    `names`, every dataset is compared except the build metadata and the
    datasets whose path starts with an entry of `exclude`."""
    with h5py.File(file_a, "r") as a, h5py.File(file_b, "r") as b:
      if names is None:
        skip = ("metadata/build", *exclude)
        names = []
        a.visititems(
          lambda name, item: (
            names.append(name)
            if isinstance(item, h5py.Dataset) and not name.startswith(skip)
            else None
          )
        )
      self.assertTrue(names, f"{file_a} has no datasets to compare")
      for name in names:
        self.assertIn(name, a, f"{file_a} is missing '{name}'")
        self.assertIn(name, b, f"{file_b} is missing '{name}'")
        np.testing.assert_array_equal(
          np.asarray(b[name]),
          np.asarray(a[name]),
          err_msg=f"{what} changed '{name}'",
        )

  def check_restart(self):
    """A restart from the midpoint ends bitwise equal to the baseline.

    Returns the midpoint checkpoint."""
    baseline, midpoint = self.baseline_midpoint()
    self.check_midpoint(midpoint)
    restart = self.run_case(["-r", midpoint, "-o", "."], "restart")
    self.assert_same_datasets(
      self.final(baseline), self.final(restart), self.DATASETS
    )
    return midpoint
