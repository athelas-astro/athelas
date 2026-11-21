#!/usr/bin/env python3
"""
Generic plotting script for Athelas output files.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from athelas import Athelas, AthelasError


def parse_args():
  parser = argparse.ArgumentParser(
    description="Plot a quantity from one or more Athelas files."
  )

  parser.add_argument(
    "quantity",
    type=str,
    help="Quantity to plot (e.g. density, specific_volume, pressure)",
  )

  parser.add_argument(
    "files",
    nargs="+",
    help="List of Athelas HDF5 output files",
  )

  parser.add_argument(
    "-x",
    "--xaxis",
    choices=("r", "m", "cell"),
    default="r",
    help="Abscissa: 'r' radius [cm], 'm' enclosed mass [Msun], 'cell' zone "
    "index. Default r.",
  )

  parser.add_argument(
    "--xlim",
    nargs=2,
    type=float,
    metavar=("XMIN", "XMAX"),
    help="x-axis limits, in the units of the chosen abscissa",
  )

  parser.add_argument(
    "--ylim",
    nargs=2,
    type=float,
    metavar=("YMIN", "YMAX"),
    help="y-axis limits",
  )

  parser.add_argument(
    "--logx",
    action="store_true",
    help="Use logarithmic x-axis",
  )

  parser.add_argument(
    "--logy",
    action="store_true",
    help="Use logarithmic y-axis",
  )

  parser.add_argument(
    "--reference",
    metavar="FILE",
    help="Draw this file's profile on every frame as a gray dashed line. "
    "'first' uses the first of FILES (usually the initial state).",
  )

  parser.add_argument(
    "--fixed-limits",
    action="store_true",
    help="Use the same axis limits on every frame, from the range of all "
    "files (and the reference). --xlim and --ylim still take precedence.",
  )

  parser.add_argument(
    "--overlay",
    action="store_true",
    help="Draw all files on one figure, colored by time, and save "
    "<quantity>_overlay.png instead of one frame per file.",
  )

  return parser.parse_args()


def plotted_values(ds: Athelas, args) -> tuple[np.ndarray, np.ndarray]:
  """The x and y values that Athelas.plot draws, with its log transforms."""
  x, _ = ds.abscissa(args.xaxis)
  y = ds.get(args.quantity)
  if args.logx:
    x = np.log10(np.abs(x))
  if args.logy:
    y = np.log10(np.abs(y))
  return np.ravel(x), np.ravel(y)


def padded_range(values: list[np.ndarray]) -> tuple[float, float]:
  """Finite min and max of all values, with a 5% margin."""
  data = np.concatenate(values)
  data = data[np.isfinite(data)]
  low, high = float(data.min()), float(data.max())
  margin = 0.05 * (high - low) if high > low else 0.05 * max(abs(low), 1.0)
  return low - margin, high + margin


def global_limits(filenames: list[Path], args):
  """Axis limits that hold every file's profile. With --xlim, the y range
  uses only the points inside it."""
  xs, ys = [], []
  for filename in filenames:
    try:
      with Athelas(filename) as ds:
        x, y = plotted_values(ds, args)
    except AthelasError as e:
      print(f"[WARN] Skipping {filename} for the limits: {e}")
      continue
    if args.xlim is not None:
      inside = (x >= min(args.xlim)) & (x <= max(args.xlim))
      x, y = x[inside], y[inside]
    if x.size == 0:
      continue
    xs.append(x)
    ys.append(y)
  if not xs:
    return None, None
  return padded_range(xs), padded_range(ys)


def apply_limits(ax, args, limits) -> None:
  xlim, ylim = limits
  if args.xlim is not None:
    xlim = args.xlim
  if args.ylim is not None:
    ylim = args.ylim
  if xlim is not None:
    ax.set_xlim(xlim)
  if ylim is not None:
    ax.set_ylim(ylim)


def plot_reference(ax, reference: Athelas | None, args) -> None:
  if reference is None:
    return
  reference.plot(
    args.quantity,
    ax=ax,
    x=args.xaxis,
    logx=args.logx,
    logy=args.logy,
    label=f"t = {reference.time:.3e} (reference)",
    color="0.5",
    linestyle="--",
    linewidth=1.0,
  )


def plot_overlay(filenames: list[Path], reference, limits, args) -> None:
  fig, ax = plt.subplots(figsize=(8, 5))
  colors = plt.cm.viridis(np.linspace(0.0, 1.0, max(len(filenames), 1)))
  times = []
  for color, filename in zip(colors, filenames):
    try:
      with Athelas(filename) as ds:
        ds.plot(
          args.quantity,
          ax=ax,
          x=args.xaxis,
          logx=args.logx,
          logy=args.logy,
          label=f"t = {ds.time:.3e}",
          color=color,
        )
        times.append(ds.time)
    except AthelasError as e:
      print(f"[ERROR] Failed to plot {filename}: {e}")
  plot_reference(ax, reference, args)
  apply_limits(ax, args, limits)
  if len(times) <= 10:
    ax.legend(fontsize=8)
  else:
    norm = plt.Normalize(min(times), max(times))
    mappable = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
    fig.colorbar(mappable, ax=ax, label="t")
  ax.set_title(f"{args.quantity}, {len(times)} outputs")
  output = f"{args.quantity}_overlay.png"
  fig.savefig(output, dpi=150, bbox_inches="tight")
  plt.close(fig)
  print(f"[OK] Saved {output}")


def main():
  args = parse_args()
  filenames = [Path(f) for f in args.files]

  reference = None
  if args.reference is not None:
    reference_name = (
      filenames[0] if args.reference == "first" else Path(args.reference)
    )
    try:
      reference = Athelas(reference_name)
    except AthelasError as e:
      print(f"[ERROR] Failed to load reference {reference_name}: {e}")
      return

  limits = (None, None)
  if args.fixed_limits:
    limit_files = list(filenames)
    if reference is not None:
      limit_files.append(reference.filename)
    limits = global_limits(limit_files, args)

  if args.overlay:
    plot_overlay(filenames, reference, limits, args)
    return

  n_files = len(filenames)
  ndigits = len(str(n_files - 1))

  for i, filename in enumerate(filenames):
    try:
      ds = Athelas(filename)
    except AthelasError as e:
      print(f"[ERROR] Failed to load {filename}: {e}")
      continue

    fig, ax = plt.subplots(figsize=(8, 5))

    try:
      ds.plot(
        args.quantity,
        ax=ax,
        x=args.xaxis,
        logx=args.logx,
        logy=args.logy,
        label=f"t = {ds.time:.3e}",
      )
    except AthelasError as e:
      print(f"[ERROR] Failed to plot {filename}: {e}")
      plt.close(fig)
      ds.close()
      continue

    plot_reference(ax, reference, args)
    if reference is not None:
      ax.legend(fontsize=8)
    apply_limits(ax, args, limits)

    ax.set_title(f"{args.quantity}, t = {ds.time:.3e}\n{filename.name}")

    output = f"{args.quantity}_{i:0{ndigits}d}.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    ds.close()

    print(f"[OK] Saved {output}")


if __name__ == "__main__":
  main()
