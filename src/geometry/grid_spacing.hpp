#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "math/utils.hpp"
#include "utils/error.hpp"

namespace athelas::grid {

/**
 * @brief Function used for mesh spacing.
 */
enum class SpacingType { Uniform, Logarithmic, Tanh };

/**
 * @brief Two-sided tanh grading.
 *
 * `inner` refines toward the left, `outer` toward the right.
 * Zero on both is exactly uniform.
 *
 * The two ends are graded by composing the one-sided maps.
 */
struct TanhParams {
  double inner = 0.0;
  double outer = 0.0;
};

namespace detail {

// Local ASCII lowercase. utils/utilities.hpp cannot be included here as it
// creates a circular dependency.
// TODO(astrobarker): Split this (and utils::to_lower into unique str utils)
inline auto to_lower_ascii(std::string_view name) -> std::string {
  std::string out(name);
  for (char &c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

// Below this the one-sided maps are the identity to within roundoff, and the
// tanh(a) division would be the ratio of two tiny numbers.
inline constexpr double MIN_GRADING = 1.0e-8;

// Refines toward x = 1.
inline auto grade_outer(const double x, const double b) -> double {
  if (std::abs(b) < MIN_GRADING) {
    return x;
  }
  return std::tanh(b * x) / std::tanh(b);
}

// Refines toward x = 0.
inline auto grade_inner(const double x, const double a) -> double {
  if (std::abs(a) < MIN_GRADING) {
    return x;
  }
  return 1.0 - (std::tanh(a * (1.0 - x)) / std::tanh(a));
}

} // namespace detail

/**
 * @brief Normalized grading map on [0, 1], monotone with s(0)=0 and s(1)=1.
 */
inline auto graded_fraction(const double x, const TanhParams &params)
    -> double {
  return detail::grade_outer(detail::grade_inner(x, params.inner),
                             params.outer);
}

/**
 * @brief Fill face positions.
 *
 * `edges` is filled over indices 0 .. n+2
 * layout: index 0 is the left ghost face, 1 .. n+1 are the n+1 interior
 * faces, and n+2 is the right ghost face.
 *
 * @param type   spacing type
 * @param v_min  first interior face
 * @param v_max  last interior face
 * @param n      number of cells
 * @param params grading parameters, used only by Tanh
 * @param edges  output, resized to n + 3
 */
inline void fill_edges(const SpacingType type, const double v_min,
                       const double v_max, const int n,
                       const TanhParams &params, std::vector<double> &edges) {
  athelas_requires(n > 0, "Grid spacing :: need at least one cell.");
  athelas_requires(std::isfinite(v_min) && std::isfinite(v_max) &&
                       v_max > v_min,
                   "Grid spacing :: require a finite, increasing interval.");
  edges.assign(static_cast<size_t>(n) + 3, 0.0);

  if (type == SpacingType::Uniform) {
    const double dx = (v_max - v_min) / static_cast<double>(n);
    edges[0] = v_min - dx;
    for (int i = 0; i <= n; ++i) {
      edges[i + 1] = v_min + (static_cast<double>(i) * dx);
    }
    edges[n + 1] = v_max;
    edges[n + 2] = v_max + dx;
    return;
  }

  if (type == SpacingType::Logarithmic) {
    athelas_requires(v_min > 0.0,
                     "Grid spacing :: logarithmic spacing needs a positive "
                     "lower bound.");
    const double log_ratio = std::log(math::utils::ratio(v_max, v_min));
    const double dlog = log_ratio / static_cast<double>(n);
    const double spacing_ratio = std::exp(dlog);
    edges[0] = v_min / spacing_ratio;
    for (int i = 0; i <= n; ++i) {
      edges[i + 1] = v_min * std::exp(static_cast<double>(i) * dlog);
    }
    edges[n + 1] = v_max;
    edges[n + 2] = v_max * spacing_ratio;
    return;
  }

  // When additional mesh functions are added, clean up below.
  // Tanh.
  const double span = v_max - v_min;
  for (int i = 0; i <= n; ++i) {
    const double x = static_cast<double>(i) / static_cast<double>(n);
    edges[i + 1] = v_min + (span * graded_fraction(x, params));
  }
  edges[1] = v_min;
  edges[n + 1] = v_max;
  // Ghosts mirror the adjacent interior cell width; a graded grid has no
  // obvious continuation.
  edges[0] = edges[1] - (edges[2] - edges[1]);
  edges[n + 2] = edges[n + 1] + (edges[n + 1] - edges[n]);
}

[[nodiscard]] inline auto spacing_type_from_string(std::string_view name)
    -> SpacingType {
  static constexpr std::array<std::pair<std::string_view, SpacingType>, 3>
      registry = {{{"uniform", SpacingType::Uniform},
                   {"logarithmic", SpacingType::Logarithmic},
                   {"tanh", SpacingType::Tanh}}};
  const std::string lowered = detail::to_lower_ascii(name);
  const auto *it = std::ranges::find_if(
      registry, [&](const auto &e) { return e.first == lowered; });
  if (it == registry.end()) {
    throw_athelas_error("Unknown mesh.type '" + std::string(name) +
                        "'. Options: 'uniform', 'logarithmic', 'tanh'.");
  }
  return it->second;
}

} // namespace athelas::grid
