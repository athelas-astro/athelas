#pragma once

#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <Kokkos_Core.hpp>

namespace athelas {

constexpr int MAX_ORDER = 8; // maximum supported polynomial degree

/// A face of an element: its left face or its right face.
enum class Interface { Left, Right };

/// A physical boundary of the domain: the inner or the outer one.
enum class Boundary { Interior, Exterior };

namespace vars {

namespace modes {
constexpr int CellAverage = 0;
constexpr int Slope = 1;
constexpr int Curvature = 2;
// Won't define more..
} // namespace modes

} // namespace vars

struct IndexRange {

  IndexRange() = default;
  explicit IndexRange(const int n) : e(n - 1) {}
  IndexRange(const int start, const int end) : s(start), e(end) {}
  explicit IndexRange(std::pair<int, int> domain)
      : s(domain.first), e(domain.second) {}

  int s = 0; // Starting Index (inclusive)
  int e = 0; // Ending Index (inclusive)
  [[nodiscard]] auto size() const -> int { return e - s + 1; }

  // An empty range has e = s - 1.
  [[nodiscard]] auto empty() const -> bool { return e < s; }
  explicit operator std::pair<int, int>() const { return {s, e}; }
};

/**
 * @struct TimeStepInfo
 * @brief holds information related to a timestep
 */
struct TimeStepInfo {
  double t;
  double dt;
  double dt_coef_implicit; // dt * tableau coefficient
  double dt_coef; // dt * tableau coefficient
  int stage;
  int cycle; // step count since run start; 0 on the very first dt-control call
};

// Result of a package update. Failure marks a rejected update (e.g., a
// non-converged implicit solve) for future step-retry machinery.
enum class UpdateStatus { Success, Failure };

enum class GravityModel { Constant, Spherical };

enum class IonizationPhysics { Active, Inactive };

enum class DiffScheme { Forward, Backward, Central };

enum class OpacityType { Planck, Rosseland };

template <typename T>
using Dictionary = std::unordered_map<std::string, T>;

template <typename T>
using Triple_t = std::tuple<T, T, T>;
} // namespace athelas
