#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "geometry/grid_spacing.hpp"
#include "utils/error.hpp"

namespace athelas::grid {

/**
 * @brief Which monotone quantity the grid faces are placed in.
 *
 * Radius and Mass are input values (mesh.variable). Problem is set only by a
 * problem generator that defines its own grid: the faces are placed in the
 * value coordinate of the CoordinateProvider it supplies.
 */
enum class MeshVariable { Radius, Mass, Problem };

/**
 * @brief How to interpolate radius between two tabulated knots.
 *
 * For a spherical mass table `dm = 4 pi r^2 rho dr`, so at roughly constant
 * density m is cubic in r and interpolating linearly in r^3 is close to exact.
 */
enum class RadiusInterp { Linear, CubedRadius };

[[nodiscard]] inline auto mesh_variable_from_string(std::string_view name)
    -> MeshVariable {
  static constexpr std::array<std::pair<std::string_view, MeshVariable>, 2>
      registry = {
          {{"radius", MeshVariable::Radius}, {"mass", MeshVariable::Mass}}};
  const std::string lowered = detail::to_lower_ascii(name);
  const auto *it = std::ranges::find_if(
      registry, [&](const auto &e) { return e.first == lowered; });
  if (it == registry.end()) {
    throw_athelas_error("Unknown mesh.variable '" + std::string(name) +
                        "'. Options: 'radius', 'mass'.");
  }
  return it->second;
}

/**
 * @brief A strictly monotone tabulated map v(r), used to place grid faces in
 *        a variable other than radius.
 *
 * Supplied by a problem generator that knows the structure.
 */
class CoordinateProvider {
 public:
  CoordinateProvider() = default;

  CoordinateProvider(std::vector<double> radius, std::vector<double> value,
                     const RadiusInterp interp = RadiusInterp::CubedRadius)
      : radius_(std::move(radius)), value_(std::move(value)),
        segment_interp_(radius_.empty() ? 0 : radius_.size() - 1, interp) {
    validate();
  }

  /**
   * @brief A table with one interpolation per segment: segment k joins knots
   *        k and k + 1.
   */
  CoordinateProvider(std::vector<double> radius, std::vector<double> value,
                     std::vector<RadiusInterp> segment_interp)
      : radius_(std::move(radius)), value_(std::move(value)),
        segment_interp_(std::move(segment_interp)) {
    validate();
  }

  [[nodiscard]] auto empty() const noexcept -> bool { return radius_.empty(); }

  /**
   * @brief v at a given radius, by interpolation on the table.
   */
  [[nodiscard]] auto value_at_radius(const double r) const -> double {
    if (r <= radius_.front()) {
      return value_.front();
    }
    if (r >= radius_.back()) {
      return value_.back();
    }
    const auto upper = std::upper_bound(radius_.begin(), radius_.end(), r);
    const auto hi = static_cast<size_t>(upper - radius_.begin());
    const size_t lo = hi - 1;
    double frac = 0.0;
    if (segment_interp_[lo] == RadiusInterp::Linear) {
      frac = (r - radius_[lo]) / (radius_[hi] - radius_[lo]);
    } else {
      const double r_lo3 = radius_[lo] * radius_[lo] * radius_[lo];
      const double r_hi3 = radius_[hi] * radius_[hi] * radius_[hi];
      frac = ((r * r * r) - r_lo3) / (r_hi3 - r_lo3);
    }
    return value_[lo] + (frac * (value_[hi] - value_[lo]));
  }

  /**
   * @brief Radius at a given v.
   */
  [[nodiscard]] auto radius_at_value(const double target) const -> double {
    athelas_requires(!empty(),
                     "CoordinateProvider :: no table has been installed.");
    if (target <= value_.front()) {
      return radius_.front();
    }
    if (target >= value_.back()) {
      return radius_.back();
    }
    const auto upper = std::upper_bound(value_.begin(), value_.end(), target);
    const auto hi = static_cast<size_t>(upper - value_.begin());
    const size_t lo = hi - 1;
    const double frac = (target - value_[lo]) / (value_[hi] - value_[lo]);

    if (segment_interp_[lo] == RadiusInterp::Linear) {
      return radius_[lo] + (frac * (radius_[hi] - radius_[lo]));
    }

    const double r_lo3 = radius_[lo] * radius_[lo] * radius_[lo];
    const double r_hi3 = radius_[hi] * radius_[hi] * radius_[hi];
    return std::cbrt(r_lo3 + (frac * (r_hi3 - r_lo3)));
  }

 private:
  void validate() const {
    athelas_requires(
        radius_.size() == value_.size() && radius_.size() >= 2,
        "CoordinateProvider :: need matched tables of length >= 2.");
    athelas_requires(
        segment_interp_.size() == radius_.size() - 1,
        "CoordinateProvider :: need one interpolation per table segment.");
    for (size_t i = 1; i < radius_.size(); ++i) {
      athelas_requires(radius_[i] > radius_[i - 1],
                       "CoordinateProvider :: radius must strictly increase.");
      athelas_requires(value_[i] > value_[i - 1],
                       "CoordinateProvider :: value must strictly increase.");
    }
  }

  std::vector<double> radius_;
  std::vector<double> value_;
  std::vector<RadiusInterp> segment_interp_;
};

} // namespace athelas::grid
