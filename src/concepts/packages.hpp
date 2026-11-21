#pragma once

#include <concepts>
#include <string_view>

#include "basic_types.hpp"
#include "interface/state.hpp"
#include "solvers/implicit_system.hpp"

namespace athelas {

// Concepts for package validation

// The methods that every package has.
template <typename T>
concept PackageCore =
    requires(T &pkg, const StageData &stage_data, StageData &stage_data_derived,
             AthelasArray3D<double> lhs, const TimeStepInfo &dt_info) {
      { pkg.apply_delta(lhs, dt_info) } -> std::same_as<void>;
      { pkg.zero_delta() } -> std::same_as<void>;
      { pkg.min_timestep(stage_data, dt_info) } -> std::convertible_to<double>;
      { pkg.name() } -> std::convertible_to<std::string_view>;
      { pkg.is_active() } -> std::convertible_to<bool>;
      { pkg.fill_derived(stage_data_derived, dt_info) } -> std::same_as<void>;
    };

template <typename T>
concept ExplicitPackage =
    PackageCore<T> &&
    requires(T &pkg, const StageData &stage_data, const TimeStepInfo &dt_info) {
      {
        pkg.update_explicit(stage_data, dt_info)
      } -> std::same_as<UpdateStatus>;
    };

template <typename T>
concept ImplicitPackage =
    PackageCore<T> && requires(T &pkg, StageData &stage_data_derived,
                               AthelasArray3D<double> dU,
                               const TimeStepInfo &dt_info) {
      {
        pkg.update_implicit(stage_data_derived, dU, dt_info)
      } -> std::same_as<UpdateStatus>;
    };

template <typename T>
concept IMEXPackage = ExplicitPackage<T> && ImplicitPackage<T>;

// A package whose implicit physics is handled by the timestepper: it implements
// implicit::ImplicitSystem instead of update_implicit.
template <typename T>
concept SystemPackage =
    PackageCore<T> && std::derived_from<T, implicit::ImplicitSystem>;

template <typename T>
concept PhysicsPackage = ExplicitPackage<T> || ImplicitPackage<T> ||
                         IMEXPackage<T> || SystemPackage<T>;

// Type traits to detect package capabilities
template <typename T>
constexpr bool has_explicit_update_v =
    requires(T &pkg, const StageData &stage_data, const TimeStepInfo &dt_info) {
      pkg.update_explicit(stage_data, dt_info);
    };

template <typename T>
constexpr bool has_implicit_update_v =
    requires(T &pkg, StageData &stage_data, AthelasArray3D<double> lhs,
             const TimeStepInfo &dt_info) {
      pkg.update_implicit(stage_data, lhs, dt_info);
    };

template <typename T>
constexpr bool has_implicit_system_v =
    std::derived_from<T, implicit::ImplicitSystem>;

} // namespace athelas
