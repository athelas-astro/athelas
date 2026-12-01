#!/usr/bin/env python3
"""Plot an Athelas shock-tube checkpoint against the exact solution.

A small, self-contained example of the ``athelas_tools`` API: load a
checkpoint, derive primitive variables from the evolved state, and overlay the
analytic Riemann solution and any tracker positions recorded in the run
history. The initial states, the interface position, gamma, and the domain
come from the parameters stored in the checkpoint, so any deck of the
``shocktube`` problem works (sod, sod_strong, leblanc, einfeldt123).

Usage::

    python shocktube.py                   # plots shocktube_final.ath
    python shocktube.py 000010            # plots shocktube_000010.ath
    python shocktube.py run/sod_final.ath # plots that file
    python shocktube.py 000010 -o out.png --no-trackers
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from exactpack.solvers.riemann.ep_riemann import IGEOS_Solver

try:
  from .athelas import Athelas, as_string
except ImportError:  # allow running this file directly, not just as a module
  from athelas import Athelas, as_string

plt.style.use(Path(__file__).resolve().parents[3] / "style.mplstyle")

# Defaults of the shocktube problem generator (src/pgen/shocktube.cpp), used
# when a parameter is not in the checkpoint.
PROBLEM_DEFAULTS = {
  "rhoL": 1.0,
  "vL": 0.0,
  "pL": 1.0,
  "rhoR": 0.125,
  "vR": 0.0,
  "pR": 0.1,
  "x_d": 0.5,
}

# One color per primitive variable, shared between the numerical lines and the
# analytic markers. Keys match the exactpack solution field names.
COLORS = {
  "density": "#86e3a1",  # green
  "velocity": "#ff9a8b",  # orange
  "pressure": "#8cc8f3",  # blue
}


def shocktube_parameters(a: Athelas) -> dict[str, float]:
  """Initial states, interface, gamma, and domain from the checkpoint."""
  params = a.params
  if as_string(params.get("eos.type", "ideal")) != "ideal":
    raise ValueError("shocktube.py needs an ideal-gas run")
  values = {
    name: float(params.get(f"problem.params.{name}", default))
    for name, default in PROBLEM_DEFAULTS.items()
  }
  values["gamma"] = float(params["eos.gamma"])
  values["xl"] = float(params["mesh.xl"])
  values["xr"] = float(params["mesh.xr"])
  return values


def shocktube_exact(
  p: dict[str, float], t: float, npoints: int = 32
) -> tuple[np.ndarray, dict]:
  """Return ``(x, solution)`` of the exact Riemann problem at time ``t``."""
  solver = IGEOS_Solver(
    rl=p["rhoL"],
    ul=p["vL"],
    pl=p["pL"],
    gl=p["gamma"],
    rr=p["rhoR"],
    ur=p["vR"],
    pr=p["pR"],
    gr=p["gamma"],
    xmin=p["xl"],
    xd0=p["x_d"],
    xmax=p["xr"],
    t=t,
  )
  x = np.linspace(p["xl"], p["xr"], npoints)
  return x, solver._run(x, t)


def plot_shocktube(
  chk: str = "final",
  overlay_trackers: bool | str | list[str] = True,
  output: str | Path | None = None,
) -> Path:
  """Plot shock-tube checkpoint ``chk`` against the exact solution.

  ``chk`` is a checkpoint id of shocktube_<chk>.ath, or the path of an .ath
  file. Returns the path of the saved figure.
  """
  path = Path(chk)
  if path.suffix != ".ath":
    path = Path(f"shocktube_{chk}.ath")
  a = Athelas(path)
  p = shocktube_parameters(a)

  # Derive primitive variables from the evolved cell averages.
  vel = a.get("velocity")
  tau = a.get("specific_volume")  # specific volume = 1 / density
  sie = a.get("specific_total_fluid_energy") - 0.5 * vel * vel
  primitives = {
    "density": 1.0 / tau,
    "velocity": vel,
    "pressure": (p["gamma"] - 1.0) * sie / tau,
  }

  fig, ax = plt.subplots(figsize=(3.5, 3.5))
  ax.minorticks_on()

  # Analytic solution as markers (label only the first so the legend shows a
  # single "Analytic Solution" entry).
  x, sol = shocktube_exact(p, a.time)
  for i, (name, color) in enumerate(COLORS.items()):
    ax.scatter(
      x,
      sol[name],
      s=18,
      facecolor=mcolors.to_rgba(color, 0.25),
      edgecolor=mcolors.to_rgba(color, 1.0),
      linewidth=0.5,
      label="Analytic Solution" if i == 0 else None,
    )

  # Numerical solution as lines.
  for name, color in COLORS.items():
    ax.plot(a.r, primitives[name], label=name.capitalize(), color=color)

  if overlay_trackers:
    a.plot_trackers(ax=ax, trackers=overlay_trackers)

  ax.legend(frameon=False, fontsize=6)
  ax.set(xlabel="x", ylabel="Solution")

  out = Path(output) if output else Path(f"{path.stem}.png")
  fig.savefig(out)
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "chk",
    nargs="?",
    default="final",
    help="checkpoint id, e.g. '000010' or 'final', or the path of an .ath "
    "file (default: final)",
  )
  parser.add_argument("-o", "--output", help="output image path")
  parser.add_argument(
    "--no-trackers",
    action="store_true",
    help="do not overlay history tracker positions",
  )
  args = parser.parse_args()

  out = plot_shocktube(
    args.chk,
    overlay_trackers=not args.no_trackers,
    output=args.output,
  )
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
