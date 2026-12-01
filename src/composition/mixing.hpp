#pragma once
/**
 * @file mixing.hpp
 * --------------
 * @brief Boxcar composition mixing in mass coordinate.
 *
 * A 1D code cannot produce the 3D hydrodynamic instabilities that
 * mix species in a real supernova, so a progenitor's composition
 * interfaces stay as sharp as the profile that made them.
 * The standard 1D substitute (Kasen & Woosley 2009)
 * slides a window of width delta_m through the star in mass coordinate and
 * replaces mass fractions with the mass-weighted average over the window.
 *
 * Two methods are available:
 *   - Centered: each cell takes the average over a window centered on it,
 *     computed from the previous pass. One pass is a symmetric top hat with
 *     a spread sigma = delta_m / sqrt(12). Less aggressive.
 *   - Sweep: the window starts at each cell's inner edge and moves outward
 *     in place, so each window sees the windows before it. One sweep is a
 *     one-sided exponential filter with memory delta_m: inward reach at most
 *     delta_m, an outward tail with e-folding mass delta_m, and a spread
 *     sigma of about delta_m. This is the usual scheme.
 *
 * This is intended primarily for comparison. It mixes mass fractions only.
 * The caller must rebuild the thermodynamic state after mixing (assuming
 * that the composition enters into the equation of state).
 */

#include <algorithm>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace athelas {
class Mesh;
class StageData;
} // namespace athelas

namespace athelas::composition::mixing {

enum class BoxcarMethod { Centered, Sweep };

/**
 * @brief The BoxcarMethod named by the boxcar.method input ("centered" or
 *        "sweep"). Throws for any other name.
 */
auto parse_boxcar_method(std::string_view name) -> BoxcarMethod;

/**
 * @brief Cumulative mass-coordinate cell edges, length n_cells + 1.
 *
 * edges[0] = 0 and edges[i + 1] - edges[i] = cell_mass[i].
 */
inline auto mass_edges(std::span<const double> cell_mass)
    -> std::vector<double> {
  std::vector<double> edges(cell_mass.size() + 1, 0.0);
  for (std::size_t i = 0; i < cell_mass.size(); ++i) {
    edges[i + 1] = edges[i] + cell_mass[i];
  }
  return edges;
}

/**
 * @brief One boxcar pass over cell-averaged mass fractions.
 *
 * Cell i takes the mass-weighted mean of every cell overlapping the window
 * [c_i - delta_m/2, c_i + delta_m/2], where c_i is cell i's mass midpoint.
 * Cells are weighted by how much of their mass lies inside the window, not by
 * whether their center falls within it. That partial-overlap weighting is what
 * makes the result smooth and largely insensitive to resolution: a window
 * that grows by half a cell changes the answer by half a cell's worth of
 * material rather than by a whole cell all at once.
 *
 * At the domain boundaries the window is reflected.
 * Clipping leaves the near-edge windows narrower than 2 * half,
 * so those cells over-weight their outward neighbors relative to what
 * conservation requires and species concentrated at an edge steadily drain
 * outward.
 *
 * @param edges     cumulative cell edges from mass_edges()
 * @param in        row-major (n_cells, ncomps) mass fractions
 * @param out       row-major (n_cells, ncomps), overwritten
 * @param ncomps    species per cell
 * @param delta_m   full window width, same units as the cell masses
 */
inline void boxcar_pass(std::span<const double> edges,
                        std::span<const double> in, std::span<double> out,
                        const int ncomps, const double delta_m) {
  const int n_cells = static_cast<int>(edges.size()) - 1;
  const double total = edges[n_cells];
  const double half = 0.5 * delta_m;

  // Overlap of [a, b] with cell j.
  const auto overlap = [&](const double a, const double b,
                           const int j) -> double {
    return std::max(0.0, std::min(edges[j + 1], b) - std::max(edges[j], a));
  };

  for (int i = 0; i < n_cells; ++i) {
    const double center = 0.5 * (edges[i] + edges[i + 1]);
    const double lo = center - half;
    const double hi = center + half;

    // The window, with any part outside the domain folded back in. The three
    // segments always carry a combined measure of exactly delta_m (capped at
    // the domain mass when the window is wider than the star).
    const double in_lo = std::max(lo, 0.0);
    const double in_hi = std::min(hi, total);
    const double fold_inner_hi = (lo < 0.0) ? std::min(-lo, total) : 0.0;
    const double fold_outer_lo =
        (hi > total) ? std::max(total - (hi - total), 0.0) : total;

    double weight_sum = 0.0;
    for (int e = 0; e < ncomps; ++e) {
      out[(i * ncomps) + e] = 0.0;
    }

    for (int j = 0; j < n_cells; ++j) {
      double w = overlap(in_lo, in_hi, j);
      if (fold_inner_hi > 0.0) {
        w += overlap(0.0, fold_inner_hi, j);
      }

      if (fold_outer_lo < total) {
        w += overlap(fold_outer_lo, total, j);
      }

      if (w <= 0.0) {
        continue;
      }

      weight_sum += w;
      for (int e = 0; e < ncomps; ++e) {
        out[(i * ncomps) + e] += w * in[(j * ncomps) + e];
      }
    }

    // Cell i always overlaps its own window, so weight_sum > 0. A window
    // narrower than the cell gives the cell its own average.
    for (int e = 0; e < ncomps; ++e) {
      out[(i * ncomps) + e] /= weight_sum;
    }
  }
}

/**
 * @brief One outward boxcar sweep over cell-averaged mass fractions, in
 *        place.
 *
 * Cells are visited from the inner edge outward. For cell i the window is
 * [M_i^L, M_i^L + delta_m], starting at the inner edge of the cell. With w_j
 * the mass of cell j inside the window (partial overlap,
 * the window mean is X_bar = sum_j w_j X_j / sum_j w_j, and
 * each cell in the window relaxes toward it:
 *
 *   X_j <- X_j + s (w_j / m_j) (X_bar - X_j).
 *
 * A cell inside the window takes X_bar. A cell that the window covers in
 * part moves by that fraction. Because the weights of the update are the
 * weights of the mean, every update conserves each species exactly, on any
 * grid. The values written are used by the windows that follow, which is
 * what carries material outward.
 *
 * A window that passes the outer boundary is reflected: the part beyond the
 * boundary folds back onto the outermost cells. Those cells can then carry
 * w_j > m_j. The factor s = min(1, 1 / max_j (w_j / m_j)) keeps each update a
 * convex combination, so the result stays bounded. Windows start at a cell
 * edge and look outward, so the inner boundary needs no reflection.
 *
 * @param edges     cumulative cell edges from mass_edges()
 * @param x         row-major (n_cells, ncomps) mass fractions, updated
 * @param ncomps    species per cell
 * @param delta_m   window width, same units as the cell masses
 */
inline void boxcar_sweep(std::span<const double> edges, std::span<double> x,
                         const int ncomps, const double delta_m) {
  const int n_cells = static_cast<int>(edges.size()) - 1;
  const double total = edges[n_cells];

  const auto overlap = [&](const double a, const double b,
                           const int j) -> double {
    return std::max(0.0, std::min(edges[j + 1], b) - std::max(edges[j], a));
  };

  std::vector<double> weight(static_cast<std::size_t>(n_cells), 0.0);
  std::vector<double> mean(static_cast<std::size_t>(ncomps), 0.0);
  for (int i = 0; i < n_cells; ++i) {
    const double lo = edges[i];
    const double hi = lo + delta_m;
    const double in_hi = std::min(hi, total);
    const double fold_lo =
        (hi > total) ? std::max((2.0 * total) - hi, 0.0) : total;

    double weight_sum = 0.0;
    double max_fraction = 0.0;
    std::ranges::fill(mean, 0.0);
    for (int j = 0; j < n_cells; ++j) {
      double w = overlap(lo, in_hi, j);
      if (fold_lo < total) {
        w += overlap(fold_lo, total, j);
      }
      weight[j] = w;
      if (w <= 0.0) {
        continue;
      }
      weight_sum += w;
      max_fraction = std::max(max_fraction, w / (edges[j + 1] - edges[j]));
      for (int e = 0; e < ncomps; ++e) {
        mean[e] += w * x[(j * ncomps) + e];
      }
    }

    // Cell i always overlaps its own window, so weight_sum > 0.
    for (int e = 0; e < ncomps; ++e) {
      mean[e] /= weight_sum;
    }

    const double scale = std::min(1.0, 1.0 / max_fraction);
    for (int j = 0; j < n_cells; ++j) {
      if (weight[j] <= 0.0) {
        continue;
      }
      const double f = scale * weight[j] / (edges[j + 1] - edges[j]);
      for (int e = 0; e < ncomps; ++e) {
        double &value = x[(j * ncomps) + e];
        value += f * (mean[e] - value);
      }
    }
  }
}

/**
 * @brief Apply `passes` successive boxcar passes of the chosen method.
 *
 * Repeated centered passes converge toward a Gaussian.
 */
inline void boxcar_smooth(std::span<const double> cell_mass,
                          std::span<double> x, const int ncomps,
                          const double delta_m, const int passes,
                          const BoxcarMethod method = BoxcarMethod::Centered) {
  if (passes <= 0 || !(delta_m > 0.0) || cell_mass.empty()) {
    return;
  }

  const auto edges = mass_edges(cell_mass);
  if (method == BoxcarMethod::Sweep) {
    for (int pass = 0; pass < passes; ++pass) {
      boxcar_sweep(edges, x, ncomps, delta_m);
    }
    return;
  }

  // --- Centered boxcar ---

  std::vector<double> scratch(x.size(), 0.0);

  std::span<double> src = x;
  std::span<double> dst{scratch};
  for (int pass = 0; pass < passes; ++pass) {
    boxcar_pass(edges, src, dst, ncomps, delta_m);
    std::swap(src, dst);
  }

  // An odd number of passes leaves the result in `scratch`.
  // Copy back.
  if (src.data() != x.data()) {
    std::copy(src.begin(), src.end(), x.begin());
  }
}

/**
 * @brief Total mass of one species, sum_i mass[i] * X[i][e].
 */
inline auto total_species_mass(std::span<const double> cell_mass,
                               std::span<const double> x, const int ncomps,
                               const int e) -> double {
  double total = 0.0;
  for (std::size_t i = 0; i < cell_mass.size(); ++i) {
    total += cell_mass[i] * x[(i * static_cast<std::size_t>(ncomps)) + e];
  }
  return total;
}

/**
 * @brief Rescale each cell so the mass fractions sum to unity.
 *
 * A convex combination of points on the simplex is already on the simplex, so
 * after boxcar_smooth() alone this only absorbs roundoff. It is load bearing
 * after a per-species rescale, which does not respect the constraint.
 */
inline void renormalize_simplex(std::span<double> x, const int n_cells,
                                const int ncomps) {
  for (int i = 0; i < n_cells; ++i) {
    double sum = 0.0;
    for (int e = 0; e < ncomps; ++e) {
      sum += x[(i * ncomps) + e];
    }
    if (sum > 0.0) {
      for (int e = 0; e < ncomps; ++e) {
        x[(i * ncomps) + e] /= sum;
      }
    }
  }
}

/**
 * @brief Boxcar-mix the evolved mass fractions.
 *
 * Modifies evolved(i, q, mass_fraction_0 + e), flattening each cell to
 * its mixed average across all volume nodes. The caller must rebuild
 * derived composition and thermodynamic quantities.
 *
 * @param delta_m            full window width in grams
 * @param passes             number of successive boxcar passes
 * @param renormalize_totals rescale each species to restore its original total
 *                           mass, then re-renormalize the simplex
 * @param method             centered passes or outward sweeps
 */
void boxcar_mix(StageData &stage_data, const Mesh &mesh, double delta_m,
                int passes, bool renormalize_totals,
                BoxcarMethod method = BoxcarMethod::Centered);

} // namespace athelas::composition::mixing
