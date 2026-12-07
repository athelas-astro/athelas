#!/usr/bin/env python3
"""
Athelas HDF5 loader with dynamic field/variable discovery.
"""

from __future__ import annotations

import re
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Self

import h5py
import matplotlib.pyplot as plt
import numpy as np
from astropy import constants as consts

# ============================================================================
# Errors
# ============================================================================


class AthelasError(RuntimeError):
  pass


# ============================================================================
# Data containers
# ============================================================================

ParamValue = int | float | bool | str | np.typing.NDArray[Any] | dict[str, Any]

TRACKER_LABELS = {
  "photosphere": "Photosphere",
  "shock": "Shock",
}

INNER_BOUNDARY_RADIUS = "Inner Boundary Radius [cm]"
OUTER_BOUNDARY_RADIUS = "Outer Boundary Radius [cm]"
PHOTOSPHERE_RADIUS = "Photosphere Radius [cm]"

C_LIGHT = consts.c.cgs.value


class Quadrature:
  def __init__(self, qs: np.typing.NDArray[Any], ws: np.typing.NDArray[Any]):
    self.nodes = qs
    self.weights = ws


class Field:
  def __init__(self, name: str, dataset: h5py.Dataset, meta: dict):
    self.name = name
    self.dataset = dataset
    self.nvars = int(meta["nvars"][0])
    self.rank = int(meta["rank"][0])
    self.policy = meta["policy"]
    self.description = meta["description"]

  def slice(self, sl):
    return self.dataset[sl, :, :]


class Variable:
  def __init__(self, name: str, field: Field, index: int):
    self.name = name
    self.field = field
    self.index = index

  def get(self, sl):
    return self.field.dataset[sl, :, self.index]


class History:
  def __init__(self, path: Path):
    self.path = path
    self.columns, self.data = load_history(path)

  @property
  def time(self) -> np.typing.NDArray[Any]:
    return self.data[:, 0]

  def has_column(self, name: str) -> bool:
    return name in self.columns

  def column(self, name: str) -> np.typing.NDArray[Any]:
    if name not in self.columns:
      raise AthelasError(f"History file {self.path} has no column '{name}'")
    return self.data[:, self.columns[name]]

  def nearest_row(self, time: float) -> np.typing.NDArray[Any]:
    return self.data[np.argmin(np.abs(self.data[:, 0] - time))]

  def value(self, name: str, time: float) -> float:
    if name not in self.columns:
      raise AthelasError(f"History file {self.path} has no column '{name}'")
    return float(self.nearest_row(time)[self.columns[name]])

  def shock_columns(self) -> tuple[str, str] | None:
    """Radius and cell-index columns of the shock used for breakout: the
    outermost shock, or the single shock column of older histories."""
    for prefix in ("Outer Shock", "Shock"):
      names = (f"{prefix} Radius [cm]", f"{prefix} Cell Index")
      if names[0] in self.columns:
        return names
    return None

  def breakout_time(self, *, interpolate: bool = True) -> float | None:
    """Time of shock breakout: the first time the shock reaches the photosphere.

    The shock is the outermost shock (``Outer Shock Radius [cm]``), or the
    single shock of older histories. Breakout is the first row where the shock
    radius reaches or exceeds the photosphere radius, or where the shock cell
    index reaches the photosphere cell index. The cell test matters when the
    photosphere is in the outermost cell: the shock then leaves the grid
    without its radius passing the photosphere radius, and the shock search
    reports a surface shock at most in the second-to-last cell, so there the
    test accepts the cell next to the photosphere. Only rows with a finite
    shock radius and a valid, finite photosphere radius are considered.
    Returns ``None`` if the required tracker columns are absent or breakout
    never occurs in the run.

    When ``interpolate`` is true (default) and the radii cross between two
    samples, the crossing time is linearly interpolated between them, since the
    trackers are only recorded at output cadence; otherwise the first
    breakout sample time is returned.
    """
    shock = self.shock_columns()
    if shock is None or "Photosphere Radius [cm]" not in self.columns:
      return None
    shock_radius, shock_cell_index = shock

    t = self.data[:, 0]
    r_shock = self.data[:, self.columns[shock_radius]]
    r_ph = self.data[:, self.columns["Photosphere Radius [cm]"]]

    valid = np.isfinite(r_shock) & np.isfinite(r_ph)
    if "Photosphere Valid" in self.columns:
      valid &= self.data[:, self.columns["Photosphere Valid"]] >= 0.5
    if not np.any(valid):
      return None

    tv = t[valid]
    # gap = shock - photosphere; >= 0 once the shock has reached the surface.
    gap = r_shock[valid] - r_ph[valid]
    above = gap >= 0.0
    cells = (shock_cell_index, "Photosphere Cell Index")
    if all(col in self.columns for col in cells):
      shock_cell = self.data[:, self.columns[shock_cell_index]][valid]
      photosphere_cell = self.data[:, self.columns["Photosphere Cell Index"]]
      # A surface shock is reported at most in the second-to-last cell, so
      # with the photosphere in the outermost cell (the largest photosphere
      # cell of the run) the shock reaches it in the cell next to it.
      ph = photosphere_cell[valid]
      outermost = ph == np.nanmax(ph)
      above |= shock_cell >= np.where(outermost, ph - 1, ph)
    if not np.any(above):
      return None

    first = int(np.argmax(above))
    # Interpolate only a true radius crossing between two samples.
    if (
      first == 0 or not interpolate or gap[first] < 0.0 or gap[first - 1] >= 0.0
    ):
      return float(tv[first])

    g0, g1 = gap[first - 1], gap[first]
    if g1 == g0:
      return float(tv[first])
    frac = (0.0 - g0) / (g1 - g0)
    return float(tv[first - 1] + frac * (tv[first] - tv[first - 1]))

  def observer_time(
    self, radius_column: str = OUTER_BOUNDARY_RADIUS
  ) -> np.typing.NDArray[Any] | None:
    """Observer time of each row, measured from the arrival of the breakout
    light.

    Light that leaves radius r(t) at code time t reaches a distant observer
    at t - r(t) / c, plus a constant. Relative to the breakout light,

      t_obs = (t - t_bo) - (r(t) - r(t_bo)) / c,

    with t_bo from breakout_time(). ``radius_column`` names the radius where
    the light starts to stream freely: the outer boundary for the outer
    luminosity (the default), or the photosphere for the photospheric
    luminosity. With the outer boundary, the correction also removes the time
    the light needs to cross the grid above the photosphere, so the result
    does not depend on where the grid ends.

    Returns None if the history has no breakout. Raises AthelasError if the
    radius column is absent (histories written before the boundary-radius
    columns existed).
    """
    if radius_column not in self.columns:
      raise AthelasError(
        f"History file {self.path} has no column '{radius_column}'; the "
        "observer time needs the radius where the light leaves"
      )
    breakout = self.breakout_time()
    if breakout is None:
      return None
    t = self.data[:, 0]
    radius = self.data[:, self.columns[radius_column]]
    finite = np.isfinite(radius)
    radius_at_breakout = float(np.interp(breakout, t[finite], radius[finite]))
    return (t - breakout) - (radius - radius_at_breakout) / C_LIGHT


# ============================================================================
# Main dataset
# ============================================================================


class Athelas:
  # Open instances. Fields read their datasets lazily, so each instance keeps
  # its HDF5 file open until close().
  _open: ClassVar[weakref.WeakSet[Athelas]] = weakref.WeakSet()

  def __init__(
    self,
    filename: str | Path,
    load_ghost_cells: bool = False,
    history: None | str | Path | History = None,
  ):
    """Load an Athelas checkpoint.

    ``history`` controls how the run's history (``.hst``) is resolved, which the
    tracker and breakout helpers read:

    * ``None`` (default) -- derive the location from the output parameters next
      to the checkpoint (see :meth:`history_path`).
    * ``str`` / ``Path`` -- load the history from this explicit location.
    * ``History`` -- reuse an already-parsed history object. History is a
      per-run artifact, so sharing one instance across many checkpoints avoids
      re-reading and re-parsing the same file.
    """
    self.filename = Path(filename)
    self.load_ghost_cells = load_ghost_cells

    self.fields: dict[str, Field] = {}
    self.variables: dict[str, Variable] = {}
    self._derived = {}
    self.params: dict[str, ParamValue] = {}

    self._history: History | None = None
    self._history_path: Path | None = None
    if isinstance(history, History):
      self._history = history
    elif history is not None:
      self._history_path = Path(history)

    self._load()
    Athelas._open.add(self)

  # end __init__

  def close(self) -> None:
    """Close the HDF5 file. Data that is not loaded yet can no longer be read."""
    if getattr(self, "_f", None) is not None:
      self._f.close()
    Athelas._open.discard(self)

  def __enter__(self) -> Self:
    return self

  def __exit__(self, *exc) -> None:
    self.close()

  @classmethod
  def close_all(cls) -> None:
    """Close the files of all open instances.

    Use it before a directory of outputs is removed. On NFS an open file that
    is deleted stays as a .nfs file, so the directory cannot be removed. An
    instance can stay alive after its test, for example in the traceback of a
    failure.
    """
    for dataset in list(cls._open):
      dataset.close()

  def __str__(self) -> str:
    return self.info()

  # end __str__

  def __repr__(self):
    return (
      f"Athelas('{self.filename.name}', cycle={self.cycle}, t={self.time:.6e})"
    )

  # end __repr__

  def _load(self):
    self._f = h5py.File(self.filename, "r")

    f = self._f

    # ----------------------
    # Simulation info
    # ----------------------
    self.time = float(f["info/time"][0])
    self.n_stages = int(f["info/n_stages"][0])
    self.cycle = int(f["info/last_cycle"][0])

    self.params = read_hdf5_group(f["params"])
    self.geometry = self.params["mesh.geometry"]

    # ----------------------
    # Grid
    # ----------------------
    if self.load_ghost_cells:
      self.sl = slice(None)
    else:
      self.sl = slice(1, -1)

    self.r = f["mesh/r"][self.sl]
    self.r_q = f["mesh/r_q"][self.sl, 1:-1].reshape(-1)
    self.r_q_u = f["mesh/r_q"][self.sl].reshape(-1)
    self.dr = f["mesh/dr"][self.sl]
    self.sqrt_gm = f["mesh/sqrt_gm"][self.sl]
    self.dm = f["mesh/dm"][self.sl]
    self.mass = f["mesh/enclosed_mass"][self.sl]
    if self.geometry == "spherical":
      self.dm *= 4.0 * np.pi

    # ----------------------
    # Load fields
    # ----------------------
    reg = f["metadata/field_registry"]

    for field_name in reg:
      if f"fields/{field_name}" not in f:
        continue

      meta = {
        "nvars": reg[field_name]["nvars"][()],
        "rank": reg[field_name]["rank"][()],
        "policy": reg[field_name]["policy"][()],
        "description": reg[field_name]["description"][()],
      }

      ds = f[f"fields/{field_name}"]
      self.fields[field_name] = Field(field_name, ds, meta)

    # ----------------------
    # Load variables
    # ----------------------
    for varname in f["metadata/variables"]:
      vgrp = f["metadata/variables"][varname]
      index = int(vgrp["index"][0])
      field_name = vgrp["location"][0]
      field_name = field_name.decode("utf-8")

      if field_name not in self.fields:
        continue

      self.variables[varname] = Variable(
        varname, self.fields[field_name], index
      )

    # ----------------------
    # Basis
    # ----------------------
    self.basis = f["basis/"]
    self.quadrature = Quadrature(
      self.basis["nodes"][:], self.basis["weights"][:]
    )

    # ----------------------
    # Derived
    # ----------------------
    self._derived_registry = {
      "internal_energy": self._derive_internal_energy,
      "flux_factor": self._derive_flux_factor,
      "radiation_energy": self._derive_radiation_energy,
      "radiation_temperature": self._derive_radiation_temperature,
      "radiation_pressure": self._derive_radiation_pressure,
      "total_pressure": self._derive_total_pressure,
      "gas_beta": self._derive_gas_beta,
      "compression": self._derive_compression,
      "compression_norm": self._derive_compression_norm,
      "pseudo_entropy": self._derive_pseudo_entropy,
      "temperature_ratio": self._derive_temperature_ratio,
    }

  # end _load

  # ------------------------------------------------------------------
  # Derived
  # ------------------------------------------------------------------

  def _derive_flux_factor(self) -> np.ndarray:
    """
    Radiation flux factor f = |F| / (c E)
    """
    # Ensure required physics exists
    self.require(
      "specific_radiation_energy",
      "specific_radiation_flux",
      basis="radiation",
    )

    E = self.get("specific_radiation_energy")
    F = self.get("specific_radiation_flux")

    return np.abs(F) / (consts.c.cgs.value * E)

  # end _derive_flux_factor

  def _derive_pseudo_entropy(self) -> np.ndarray:
    """
    P / rho^gamma, with gamma = eos.gamma (5/3 if the EOS has none)
    """
    gamma = float(self.params.get("eos.gamma", 5.0 / 3.0))
    return self.get("pressure") / np.power(self.get("density"), gamma)

  # end _derive_pseudo_entropy

  def _derive_radiation_temperature(self) -> np.ndarray:
    """
    Radiation temperature from E = aT^4
    """
    a_rad = 4.0 * consts.sigma_sb.cgs.value / consts.c.cgs.value
    return np.power(self._derive_radiation_energy() / a_rad, 0.25)

  # end _derive_radiation_temperature

  def _derive_compression(self) -> np.ndarray:
    """
    Velocity divergence [s^-1], by central differences on cell centers.
    Negative is compression.
    """
    v = self.get("velocity")
    r = self.r
    divv = np.gradient(v, r)
    if self.geometry == "spherical":
      with np.errstate(divide="ignore", invalid="ignore"):
        divv += 2.0 * v / np.where(r > 0.0, r, np.nan)
    return divv

  # end _derive_compression

  def _derive_compression_norm(self) -> np.ndarray:
    """
    Velocity divergence times t / 3: 1 for homologous spherical expansion
    (v = r / t). Returns the unnormalized divergence at t = 0.
    """
    divv = self._derive_compression()
    if self.time <= 0.0:
      return divv
    return divv * self.time / 3.0

  # end _derive_compression_norm

  def _derive_internal_energy(self) -> np.ndarray:
    """
    Volumetric internal energy
    """
    return self.get("density") * self.get("specific_internal_energy")

  # end _derive_internal_energy

  def _derive_radiation_energy(self) -> np.ndarray:
    """
    Volumetric radiation energy
    """
    return self.get("density") * self.get("specific_radiation_energy")

  # end _derive_radiation_energy

  def _derive_radiation_pressure(self) -> np.ndarray:
    """
    Radiation pressure in the Eddington limit, E / 3
    """
    # TODO(astrobarker): output rad pressure or implement closure here.
    return self._derive_radiation_energy() / 3.0

  # end _derive_radiation_pressure

  def _derive_total_pressure(self) -> np.ndarray:
    """
    P_g + P_r
    """
    return self.get("pressure") + self._derive_radiation_pressure()

  # end _derive_total_pressure

  def _derive_gas_beta(self) -> np.ndarray:
    """
    Beta = P_g / (P_g + P_r)
    """
    pgas = self.get("pressure")
    return pgas / (pgas + self._derive_radiation_pressure())

  # end _derive_gas_beta

  def _derive_temperature_ratio(self) -> np.ndarray:
    """
    LTE indicator T_gas / T_rad
    """
    tgas = self.get("gas_temperature")
    trad = self._derive_radiation_temperature()

    return tgas / trad

  # end _derive_temperature ratio

  # ------------------------------------------------------------------
  # Accessors
  # ------------------------------------------------------------------

  #  def get(self, name: str) -> np.ndarray:
  #    if name in self.variables:
  #      return self.variables[name].get(self.sl)
  #
  #    if name in self.fields:
  #      return self.fields[name].slice(self.sl)
  #
  #    if name in self._derived_registry:
  #      key = name
  #      if key not in self._derived:
  #        self._derived[key] = self._derived_registry[name]()
  #      return self._derived[key]
  #
  #    raise AthelasError(f"Unknown variable or field '{name}'")

  def get(self, name: str, average: bool = True) -> np.ndarray:
    """
    Get variable, field, or derived quantity.

    Parameters
    ----------
    name : str
        Variable, field, or derived quantity name
    average : bool, default=True
        If True, return cell averages for nodal data.
        If False, return full nodal data.

    Returns
    -------
    np.ndarray
        Shape (nx,) if average=True, (nx, nnodes) if average=False
    """
    # Get the raw data
    if name in self.variables:
      data = self.variables[name].get(self.sl)
    elif name in self.fields:
      data = self.fields[name].slice(self.sl)
    elif name in self._derived_registry:
      key = (name,)
      if key not in self._derived:
        self._derived[key] = self._derived_registry[name]()
      data = self._derived[key]
    else:
      raise AthelasError(f"Unknown variable or field '{name}'")

    # If not averaging or data is already 1D, return as-is
    if not average or data.ndim == 1:
      return data

    # Handle variables with interface points (nnodes + 2)
    nnodes = len(self.quadrature.weights)
    if data.shape[1] > nnodes:
      # Strip interface points (first and last in second dimension)
      data = data[:, 1:-1]

    # Check cache for cell-averaged version
    cache_key = (name, "average")
    if cache_key not in self._derived:
      # Compute cell averages: shape (nx, nnodes) -> (nx,)
      weights = self.quadrature.weights
      self._derived[cache_key] = np.sum(
        data * weights[np.newaxis, :], axis=1
      ) / np.sum(weights[np.newaxis, :])
      # self._derived[cache_key] = np.sum(data * weights[np.newaxis, :] * self.sqrt_gm[:, 1:-1], axis=1) / np.sum(weights[np.newaxis, :] * self.sqrt_gm[:, 1:-1])

    return self._derived[cache_key]

  def __getitem__(self, name: str) -> np.ndarray:
    return self.get(name)

  def info(self) -> str:
    lines = []

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    lines.append("Athelas dataset")
    lines.append("-" * 60)
    lines.append(f"File:        {self.filename}")
    lines.append(f"Cycle:       {self.cycle}")
    lines.append(f"Time:        {self.time:.6e}")
    lines.append(f"DG stages:   {self.n_stages}")
    lines.append(f"Zones:       {self.r.size}")
    lines.append("")

    lines.append("Fields:")
    for name, field in self.fields.items():
      lines.append(
        f"  {name:6s} | nvars={field.nvars:3d} "
        f"| rank={field.rank} | policy={field.policy}"
      )
    lines.append("")

    lines.append("Variables:")
    for name, var in self.variables.items():
      lines.append(f"  {name:20s} → {var.field.name}[{var.index}]")
    lines.append("")

    if self.basis:
      lines.append("Basis functions:")
      for phys, comps in self.basis.items():
        names = ", ".join(comps.keys())
        lines.append(f"  {phys}: {names}")
      lines.append("")

    return "\n".join(lines)

  # end info

  def require(
    self,
    *vars: str,
    field: str | None = None,
    basis: str | None = None,
    composition: bool = False,
    ionization: bool = False,
  ) -> None:
    """
    Assert required data are present in the dataset.

    Examples
    --------
    ds.require("density", "pressure")
    ds.require(field="evolved")
    ds.require(basis="radiation")
    ds.require(composition=True)
    """

    missing = []

    # ------------------------------------------------------------
    # Variables
    # ------------------------------------------------------------
    for v in vars:
      if v not in self.variables:
        missing.append(f"variable '{v}'")

    # ------------------------------------------------------------
    # Field
    # ------------------------------------------------------------
    if field is not None and field not in self.fields:
      missing.append(f"field '{field}'")

    # ------------------------------------------------------------
    # Basis
    # ------------------------------------------------------------
    if (
      basis is not None
      and not hasattr(self, "basis")
      or basis not in self.basis
    ):
      missing.append(f"basis '{basis}'")

    # ------------------------------------------------------------
    # Optional physics modules
    # ------------------------------------------------------------
    if composition and "composition" not in self._f:
      missing.append("composition data")

    if ionization and "ionization" not in self._f:
      missing.append("ionization data")

    # ------------------------------------------------------------
    if missing:
      raise AthelasError(
        "Dataset is missing required data:\n  - " + "\n  - ".join(missing)
      )

  # end require

  # ------------------------------------------------------------------
  # Plotting
  # ------------------------------------------------------------------

  def history_path(self) -> Path:
    hist_fn = as_string(self.params.get("output.hist_fn", "athelas.hst"))
    path = Path(hist_fn)
    if path.is_absolute() and path.exists():
      return path

    candidates = [
      self.filename.parent / path,
      Path(as_string(self.params.get("output.dir", self.filename.parent)))
      / path,
    ]
    for candidate in candidates:
      if candidate.exists():
        return candidate

    raise AthelasError(
      "Could not find history file for tracker overlay. "
      f"Tried: {', '.join(str(candidate) for candidate in candidates)}"
    )

  def history(self) -> History:
    if self._history is None:
      path = self._history_path or self.history_path()
      self._history = History(path)
    return self._history

  def breakout_time(self, *, interpolate: bool = True) -> float | None:
    """Shock breakout time from the run's history (see History.breakout_time).

    Useful as an analysis ``t = 0`` reference. Returns ``None`` if the shock and
    photosphere trackers are not both present or breakout never occurs.
    """
    return self.history().breakout_time(interpolate=interpolate)

  @property
  def time_since_breakout(self) -> float | None:
    """This checkpoint's time relative to shock breakout (``t - t_breakout``).

    Returns ``None`` if breakout cannot be determined from the history.
    """
    t_breakout = self.breakout_time()
    if t_breakout is None:
      return None
    return self.time - t_breakout

  def observer_time_since_breakout(
    self, radius_column: str = OUTER_BOUNDARY_RADIUS
  ) -> float | None:
    """This checkpoint's observer time relative to the breakout light.

    See History.observer_time(). The value is interpolated from the history
    at this checkpoint's time. Returns ``None`` if breakout cannot be
    determined from the history.
    """
    history = self.history()
    observer = history.observer_time(radius_column)
    if observer is None:
      return None
    return float(np.interp(self.time, history.time, observer))

  def tracker_position(self, tracker: str) -> float | None:
    tracker = tracker.lower()
    hist = self.history()

    if tracker == "photosphere":
      if "Photosphere Valid" in hist.columns:
        valid = hist.value("Photosphere Valid", self.time)
        if valid < 0.5:
          return None
      return hist.value("Photosphere Radius [cm]", self.time)

    if tracker == "shock":
      shock = hist.shock_columns()
      if shock is None:
        raise AthelasError(f"History {hist.path} has no shock tracker")
      radius = hist.value(shock[0], self.time)
      return radius if np.isfinite(radius) else None

    raise AthelasError(f"Unknown tracker '{tracker}'")

  def tracker_positions(
    self, trackers: bool | str | Sequence[str] = True
  ) -> dict[str, float]:
    if trackers is True:
      requested = ("photosphere", "shock")
    elif trackers is False:
      return {}
    elif isinstance(trackers, str):
      requested = (trackers,)
    else:
      requested = tuple(trackers)

    positions: dict[str, float] = {}
    for tracker in requested:
      try:
        position = self.tracker_position(tracker)
      except AthelasError:
        continue
      if position is None or not np.isfinite(position):
        continue
      positions[tracker] = position
    return positions

  def plot_trackers(
    self,
    ax: plt.Axes | None = None,
    trackers: bool | str | Sequence[str] = True,
    *,
    color: str = "k",
    linestyle: str = "--",
    linewidth: float = 1.0,
    alpha: float = 0.9,
    label: bool = True,
    position_transform: Callable[[float], float] | None = None,
    **kwargs,
  ) -> plt.Axes:
    if ax is None:
      ax = plt.gca()

    positions = self.tracker_positions(trackers)
    for tracker, position in positions.items():
      if position_transform is not None:
        position = position_transform(position)
      line_label = TRACKER_LABELS.get(tracker, tracker) if label else None
      ax.axvline(
        position,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=alpha,
        label=line_label,
        **kwargs,
      )

    if label and positions:
      ax.legend()

    return ax

  def abscissa(self, kind: str = "r") -> tuple[np.ndarray, str]:
    """Cell-centered x coordinate and its axis label.

    Parameters
    ----------
    kind : {'r', 'm', 'cell'}
        ``'r'`` radius in cm, ``'m'`` enclosed mass in solar masses, ``'cell'``
        zone index. Aliases ``'radius'``, ``'mass'``, ``'index'`` are accepted.

    Notes
    -----
    On a Lagrangian mesh the inner zones occupy a tiny fraction of the radial
    range, so a radius axis compresses them into a sliver and can make several
    distinct features read as one. Mass coordinate resolves them evenly and is
    usually the right axis for anything structural.

    The mass returned is the cell *center*, taken as the average of the two
    face values of ``mesh/enclosed_mass``. Those telescope exactly
    (``m[i, -1] == m[i + 1, 0]``), so this is the natural analogue of ``r``
    being a cell center.
    """
    kind = kind.lower()
    if kind in ("r", "radius"):
      return self.r, "r [cm]"
    if kind in ("m", "mass"):
      msun = consts.M_sun.cgs.value  # type: ignore
      centers = 0.5 * (self.mass[:, 0] + self.mass[:, -1])
      return centers / msun, r"enclosed mass [M$_\odot$]"
    if kind in ("cell", "index"):
      return np.arange(self.r.size, dtype=float), "cell index"
    raise AthelasError(f"Unknown abscissa '{kind}'. Use 'r', 'm', or 'cell'.")

  def abscissa_transform(self, kind: str = "r") -> Callable[[float], float]:
    """Map a radius onto the chosen abscissa.

    Trackers report radii, so overlaying them on a non-radial axis needs this.

    A radius outside the grid is clamped to the nearest end rather than
    extrapolated. That is what you want for a photosphere that has reached the
    surface -- the line lands on the outermost zone -- but it does mean an
    out-of-range tracker is drawn at the edge rather than off the plot.
    """
    if kind.lower() in ("r", "radius"):
      return lambda value: value
    x, _ = self.abscissa(kind)
    radius = self.r
    return lambda value: float(np.interp(value, radius, x))

  def plot(
    self,
    name: str,
    *,
    ax: plt.Axes | None = None,
    x: str = "r",
    logx: bool = False,
    logy: bool = False,
    label: str | None = None,
    overlay_trackers: bool | str | Sequence[str] = False,
    tracker_kwargs: dict[str, Any] | None = None,
    **kwargs,
  ) -> plt.Axes:
    if ax is None:
      _, ax = plt.subplots(figsize=(8, 5))

    xvals, xlabel = self.abscissa(x)
    to_abscissa = self.abscissa_transform(x)
    y = self.get(name)

    if logx:
      xvals = np.log10(np.abs(xvals))
      ax.set_xlabel(f"log10({xlabel})")
    else:
      ax.set_xlabel(xlabel)

    if logy:
      y = np.log10(np.abs(y))
      ax.set_ylabel(f"log10({name})")
    else:
      ax.set_ylabel(name)

    if label is None:
      label = f"{name} "

    ax.plot(xvals, y, label=label, **kwargs)
    if overlay_trackers:
      # Trackers are radii; move them onto this axis before drawing.
      tracker_kwargs = dict(tracker_kwargs or {})
      if logx:
        tracker_kwargs.setdefault(
          "position_transform",
          lambda value: np.log10(np.abs(to_abscissa(value))),
        )
      else:
        tracker_kwargs.setdefault("position_transform", to_abscissa)
      self.plot_trackers(ax=ax, trackers=overlay_trackers, **tracker_kwargs)
    ax.grid(alpha=0.3)
    ax.legend()

    return ax

  # ------------------------------------------------------------------


def read_hdf5_group(group: h5py.Group) -> dict[str, ParamValue]:
  """
  Recursively read an HDF5 group into a nested Python dict.
  """
  result: dict[str, ParamValue] = {}

  for key, item in group.items():
    if isinstance(item, h5py.Group):
      result[key] = read_hdf5_group(item)

    elif isinstance(item, h5py.Dataset):
      data = item[()]

      # Variable-length string
      if isinstance(data, bytes):
        data = str(data.decode())

      # NumPy array
      elif isinstance(data, np.ndarray):
        # Scalar array (shape == ())
        if data.shape == ():
          data = data.item()
        # Length-1 vector → scalar
        elif data.size == 1:
          data = data.reshape(()).item()

      if isinstance(data, bytes):
        data = str(data.decode())

      result[key] = data

  return result


def parse_history_header(line: str) -> dict[str, int]:
  # The header is guaranteed to start with '#', followed by "<index> <name>"
  # pairs, e.g. "# 0 Time [s] 1 Total Mass [g] ...". Names may contain spaces
  # and brackets; column indices are standalone integers. Match each name
  # lazily up to the next index token (or end of line).
  body = line.lstrip("#").strip()
  pairs = re.findall(r"(\d+)\s+(.+?)(?=\s+\d+\s+|$)", body)
  return {name.strip(): int(index) for index, name in pairs}


def load_history(path: Path) -> tuple[dict[str, int], np.typing.NDArray[Any]]:
  columns: dict[str, int] | None = None
  rows: list[list[float]] = []
  for line in path.read_text().splitlines():
    if not line.strip():
      continue
    if line.startswith("#"):
      columns = parse_history_header(line)
    else:
      rows.append([float(value) for value in line.split()])

  if columns is None:
    raise AthelasError(f"History file {path} has no header")
  if not rows:
    raise AthelasError(f"History file {path} has no rows")

  return columns, np.asarray(rows)


def as_string(value: Any) -> str:
  if isinstance(value, bytes):
    return value.decode("utf-8")
  if isinstance(value, np.ndarray) and value.shape == ():
    return as_string(value.item())
  return str(value)
