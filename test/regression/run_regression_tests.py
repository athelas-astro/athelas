#!/usr/bin/env python3
import argparse
import importlib.util
import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed

# Modules that take the longest. With --jobs they start first, so that a long
# module does not start last and extend the total time. This is only a
# scheduling hint: it does not change which tests run.
SLOW_MODULES = (
  "test_rad_dynamic_diffusion_hybrid",
  "test_rad_smooth_flow",
  "test_barenblatt",
  "test_radshock",
  "test_radshock_m1",
)


def discover_tests(test_dir):
  """
  Discover all test modules in the given directory.
  Returns a list of module names.
  """
  test_modules = []

  # Get all Python files in the test directory
  for filename in os.listdir(test_dir):
    if filename.startswith("test_") and filename.endswith(".py"):
      module_name = filename[:-3]  # Remove .py extension
      test_modules.append(module_name)

  return test_modules


def load_test_module(module_name, test_dir):
  """
  Load a test module by name.
  Returns the module object.
  """
  module_path = os.path.join(test_dir, module_name + ".py")
  spec = importlib.util.spec_from_file_location(module_name, module_path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def suite_from_module(module, executable_path=None):
  """Create the suite of one module."""
  if not hasattr(module, "create_test_suite"):
    return unittest.defaultTestLoader.loadTestsFromModule(module)
  return module.create_test_suite(executable_path=executable_path)


def iter_tests(suite):
  """Yield the test cases of a suite. Module suites are nested."""
  for test in suite:
    if isinstance(test, unittest.TestSuite):
      yield from iter_tests(test)
    else:
      yield test


def set_upgold(suite):
  """Set the upgold flag on every test that compares a gold file."""
  for test in iter_tests(suite):
    if hasattr(test, "upgold"):
      test.upgold = True


def run_parallel(test_modules, executable, jobs, upgold):
  """Run each module in its own process, at most jobs at a time.

  The harness changes the working directory into each test's run directory,
  so the modules cannot share one process. Every module uses its own run
  directory, so the processes do not collide. The processes run in the
  current working directory, as the serial run does. The output of a module
  is printed when it finishes. Return the exit status.
  """
  order = [m for m in SLOW_MODULES if m in test_modules]
  order += sorted(m for m in test_modules if m not in SLOW_MODULES)
  script = os.path.abspath(__file__)

  def run_module(name):
    command = [sys.executable, script, "-t", name, "-e", executable]
    if upgold:
      command.append("--upgold")
    start = time.time()
    # A failed module is reported, not raised: check=False.
    result = subprocess.run(
      command,
      check=False,
      cwd=os.getcwd(),
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
    )
    return name, result.returncode, result.stdout, time.time() - start

  failed = []
  with ThreadPoolExecutor(max_workers=jobs) as pool:
    futures = [pool.submit(run_module, name) for name in order]
    for future in as_completed(futures):
      name, code, output, seconds = future.result()
      status = "ok" if code == os.EX_OK else "FAILED"
      print(f"===== {name}: {status} ({seconds:.1f} s)", flush=True)
      print(output, flush=True)
      if code != os.EX_OK:
        failed.append(name)

  print(f"Ran {len(order)} test modules with {jobs} jobs.")
  if failed:
    print("FAILED modules: " + ", ".join(sorted(failed)))
    return os.EX_SOFTWARE
  print("OK")
  return os.EX_OK


def create_test_suite(test_modules, test_dir, executable_path=None):
  """
  Create a test suite from the given test modules.

  Args:
      test_modules: List of test module names
      test_dir: Directory containing test modules
      executable_path: Optional path to an existing executable to use instead of building
  """
  suite = unittest.TestSuite()

  for module_name in test_modules:
    module = load_test_module(module_name, test_dir)

    suite.addTest(suite_from_module(module, executable_path))

  return suite


def main():
  parser = argparse.ArgumentParser(description="Run Athelas regression tests")
  parser.add_argument(
    "--test", "-t", help="Run a specific test (e.g., test_sod)"
  )
  parser.add_argument(
    "--upgold", "-u", action="store_true", help="Update gold files"
  )
  parser.add_argument(
    "--list", "-l", action="store_true", help="List available tests"
  )
  parser.add_argument(
    "--executable",
    "-e",
    help="Path to an existing executable to use instead of building",
  )
  parser.add_argument(
    "--jobs",
    "-j",
    type=int,
    default=1,
    help="Run this many test modules at once, each in its own process. "
    "Requires --executable.",
  )
  args = parser.parse_args()

  # Get the directory of this script
  test_dir = os.path.dirname(os.path.abspath(__file__))

  # Discover all test modules
  test_modules = discover_tests(test_dir)

  if args.list:
    print("Available tests:")
    for module in test_modules:
      print(f"  - {module}")
    return os.EX_OK

  if args.test:
    # Run a specific test
    if args.test not in test_modules:
      print(f"Error: Test '{args.test}' not found.")
      print("Available tests:")
      for module in test_modules:
        print(f"  - {module}")
      return os.EX_SOFTWARE

    # Load and run the specified test
    module = load_test_module(args.test, test_dir)

    suite = suite_from_module(module, args.executable)

    if args.upgold:
      set_upgold(suite)

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return os.EX_OK if result.wasSuccessful() else os.EX_SOFTWARE

  if args.jobs > 1:
    if not args.executable:
      print("Error: --jobs requires --executable.")
      return os.EX_USAGE
    return run_parallel(
      test_modules,
      os.path.abspath(args.executable),
      args.jobs,
      args.upgold,
    )

  # Run all tests
  suite = create_test_suite(
    test_modules, test_dir, executable_path=args.executable
  )

  if args.upgold:
    set_upgold(suite)

  runner = unittest.TextTestRunner(verbosity=2)
  result = runner.run(suite)
  return os.EX_OK if result.wasSuccessful() else os.EX_SOFTWARE


if __name__ == "__main__":
  sys.exit(main())
