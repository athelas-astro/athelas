/**
 * @file packages_base.hpp
 * --------------
 *
 * @brief Implement package manager
 */

#pragma once

#include <algorithm>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "basic_types.hpp"
#include "concepts/packages.hpp"
#include "interface/state.hpp"

namespace athelas {

// Optional, package-owned scalar state that belongs in a restart checkpoint.
// The outer key is Package::name(); scalar keys are package-local.
using PackageRestartScalars = std::vector<std::pair<std::string, double>>;
using PackageRestartState =
    std::unordered_map<std::string, PackageRestartScalars>;

// Package wrapper that erases types while maintaining performance
// TODO(astrobarker) move to a CRTP pattern
class PackageWrapper {
 public:
  template <PhysicsPackage T>
  explicit PackageWrapper(T &&package)
      : package_(std::make_unique<PackageModel<std::decay_t<T>>>(
            std::forward<T>(package))) {}

  // virtual destructor...
  virtual ~PackageWrapper() = default;

  // get original type
  template <typename T>
  auto get_base_package() -> T * {
    auto *model = dynamic_cast<PackageModel<T> *>(package_.get());
    return model ? &model->get_package() : nullptr;
  }

  // Explicit update
  auto update_explicit(const StageData &stage_data, const TimeStepInfo &dt_info)
      -> UpdateStatus {
    if (package_->has_explicit()) {
      return package_->update_explicit(stage_data, dt_info);
    }
    return UpdateStatus::Success;
  }

  /**
   * @brief Iterative solve of implicit physics
   * Solves:
   * u^i = R^i + dt a_ii S(u^i)
   **/
  auto update_implicit(StageData &stage_data, AthelasArray3D<double> dU,
                       const TimeStepInfo &dt_info) -> UpdateStatus {
    if (package_->has_implicit()) {
      return package_->update_implicit(stage_data, dU, dt_info);
    }
    return UpdateStatus::Success;
  }

  // G(U^n) for an explicit first stage (a_00 = 0). Optional.
  void initialize_stage_zero_rhs(StageData &stage_data,
                                 AthelasArray3D<double> state) {
    if (package_->is_active()) {
      package_->initialize_stage_zero_rhs(stage_data, state);
    }
  }

  // apply_delta
  void apply_delta(AthelasArray3D<double> lhs,
                   const TimeStepInfo &dt_info) const {
    if (package_->is_active()) {
      package_->apply_delta(lhs, dt_info);
    }
  }

  void zero_delta() const noexcept {
    if (package_->is_active()) {
      package_->zero_delta();
    }
  }

  [[nodiscard]] auto min_timestep(const StageData &stage_data,
                                  const TimeStepInfo &dt_info) const -> double {
    if (package_->is_active()) {
      return package_->min_timestep(stage_data, dt_info);
    }
    return std::numeric_limits<double>::max();
  }

  void fill_derived(StageData &stage_data, const TimeStepInfo &dt_info) const {
    if (package_->is_active()) {
      package_->fill_derived(stage_data, dt_info);
    }
  }

  [[nodiscard]] auto name() const noexcept -> std::string_view {
    return package_->name();
  }
  [[nodiscard]] auto is_active() const noexcept -> bool {
    return package_->is_active();
  }
  [[nodiscard]] auto has_explicit() const noexcept -> bool {
    return package_->has_explicit();
  }
  [[nodiscard]] auto has_implicit() const noexcept -> bool {
    return package_->has_implicit();
  }
  // The package's implicit system, or nullptr.
  [[nodiscard]] auto implicit_system() noexcept -> implicit::ImplicitSystem * {
    return package_->implicit_system();
  }
  [[nodiscard]] auto restart_scalars() const -> PackageRestartScalars {
    return package_->restart_scalars();
  }
  void load_restart_scalars(const PackageRestartScalars &scalars) {
    package_->load_restart_scalars(scalars);
  }

 private:
  struct PackageConcept {
    virtual ~PackageConcept() = default;
    virtual auto update_explicit(const StageData &, const TimeStepInfo &)
        -> UpdateStatus = 0;
    virtual auto update_implicit(StageData &, AthelasArray3D<double>,
                                 const TimeStepInfo &) -> UpdateStatus = 0;
    virtual void initialize_stage_zero_rhs(StageData &,
                                           AthelasArray3D<double>) = 0;
    virtual void apply_delta(AthelasArray3D<double>,
                             const TimeStepInfo &) const = 0;
    virtual void zero_delta() const noexcept = 0;
    [[nodiscard]] virtual auto min_timestep(const StageData &stage_data,
                                            const TimeStepInfo &dt_info) const
        -> double = 0;

    virtual void fill_derived(StageData &stage_data,
                              const TimeStepInfo &dt_info) const = 0;

    [[nodiscard]] virtual auto name() const noexcept -> std::string_view = 0;
    [[nodiscard]] virtual auto is_active() const noexcept -> bool = 0;
    [[nodiscard]] virtual auto has_explicit() const noexcept -> bool = 0;
    [[nodiscard]] virtual auto has_implicit() const noexcept -> bool = 0;
    [[nodiscard]] virtual auto implicit_system() noexcept
        -> implicit::ImplicitSystem * = 0;
    [[nodiscard]] virtual auto restart_scalars() const
        -> PackageRestartScalars {
      return {};
    }
    virtual void
    load_restart_scalars(const PackageRestartScalars & /*scalars*/) {}
  };

  template <PhysicsPackage T>
  struct PackageModel final : PackageConcept {
    explicit PackageModel(T package) : package_(std::move(package)) {}

    // Get original package
    auto get_package() -> T & { return package_; }

    auto update_explicit(const StageData &stage_data,
                         const TimeStepInfo &dt_info) -> UpdateStatus override {
      if constexpr (has_explicit_update_v<T>) {
        return package_.update_explicit(stage_data, dt_info);
      }
      return UpdateStatus::Success;
    }

    auto update_implicit(StageData &stage_data, AthelasArray3D<double> dU,
                         const TimeStepInfo &dt_info) -> UpdateStatus override {
      if constexpr (has_implicit_update_v<T>) {
        return package_.update_implicit(stage_data, dU, dt_info);
      }
      return UpdateStatus::Success;
    }

    void initialize_stage_zero_rhs(StageData &stage_data,
                                   AthelasArray3D<double> state) override {
      if constexpr (requires(T &package) {
                      package.initialize_stage_zero_rhs(stage_data, state);
                    }) {
        package_.initialize_stage_zero_rhs(stage_data, state);
      }
    }

    void apply_delta(AthelasArray3D<double> lhs,
                     const TimeStepInfo &dt_info) const override {
      package_.apply_delta(lhs, dt_info);
    }

    void zero_delta() const noexcept override { package_.zero_delta(); }

    [[nodiscard]] auto min_timestep(const StageData &stage_data,
                                    const TimeStepInfo &dt_info) const
        -> double override {
      return package_.min_timestep(stage_data, dt_info);
    }

    void fill_derived(StageData &stage_data,
                      const TimeStepInfo &dt_info) const override {
      package_.fill_derived(stage_data, dt_info);
    }

    [[nodiscard]] auto name() const noexcept -> std::string_view override {
      return package_.name();
    }
    [[nodiscard]] auto is_active() const noexcept -> bool override {
      return package_.is_active();
    }
    [[nodiscard]] auto has_explicit() const noexcept -> bool override {
      return has_explicit_update_v<T>;
    }
    [[nodiscard]] auto has_implicit() const noexcept -> bool override {
      return has_implicit_update_v<T> || has_implicit_system_v<T>;
    }
    [[nodiscard]] auto implicit_system() noexcept
        -> implicit::ImplicitSystem * override {
      if constexpr (has_implicit_system_v<T>) {
        return &package_;
      }
      return nullptr;
    }
    [[nodiscard]] auto restart_scalars() const
        -> PackageRestartScalars override {
      if constexpr (requires(const T &package) { package.restart_scalars(); }) {
        return package_.restart_scalars();
      }
      return {};
    }
    void load_restart_scalars(const PackageRestartScalars &scalars) override {
      if constexpr (requires(T &package, const PackageRestartScalars &values) {
                      package.load_restart_scalars(values);
                    }) {
        package_.load_restart_scalars(scalars);
      }
    }

   private:
    T package_;
  };

  std::unique_ptr<PackageConcept> package_;
};

// High-performance package manager with separate explicit/implicit lists
class PackageManager {
 public:
  template <PhysicsPackage T>
  void add_package(T &&package) {
    auto wrapper = std::make_unique<PackageWrapper>(std::forward<T>(package));

    // TODO(astrobarker): emplace back
    if (wrapper->has_explicit()) {
      explicit_packages_.push_back(wrapper.get());
    }
    if (wrapper->has_implicit()) {
      implicit_packages_.push_back(wrapper.get());
    }
    if (wrapper->has_implicit() && wrapper->has_explicit()) {
      imex_packages_.push_back(wrapper.get());
    }

    all_packages_.push_back(std::move(wrapper));
  }

  // Update calls reduce to the worst status across packages.
  auto update_explicit(const StageData &stage_data, const TimeStepInfo &dt_info)
      -> UpdateStatus {
    auto status = UpdateStatus::Success;
    for (auto *pkg : explicit_packages_) {
      if (pkg->is_active()) {
        if (pkg->update_explicit(stage_data, dt_info) ==
            UpdateStatus::Failure) {
          status = UpdateStatus::Failure;
        }
      }
    }
    return status;
  }

  auto update_implicit(StageData &stage_data, AthelasArray3D<double> dU,
                       const TimeStepInfo &dt_info) -> UpdateStatus {
    auto status = UpdateStatus::Success;
    for (auto *pkg : implicit_packages_) {
      if (pkg->is_active()) {
        if (pkg->update_implicit(stage_data, dU, dt_info) ==
            UpdateStatus::Failure) {
          status = UpdateStatus::Failure;
        }
      }
    }
    return status;
  }

  // The implicit systems of the active packages, for the stage solver.
  [[nodiscard]] auto implicit_systems() const
      -> std::vector<implicit::ImplicitSystem *> {
    std::vector<implicit::ImplicitSystem *> systems;
    for (auto *pkg : implicit_packages_) {
      if (pkg->is_active() && pkg->implicit_system() != nullptr) {
        systems.push_back(pkg->implicit_system());
      }
    }
    return systems;
  }

  void initialize_stage_zero_rhs(StageData &stage_data,
                                 AthelasArray3D<double> state) {
    for (auto *pkg : implicit_packages_) {
      pkg->initialize_stage_zero_rhs(stage_data, state);
    }
  }

  void apply_delta(AthelasArray3D<double> lhs,
                   const TimeStepInfo &dt_info) const {
    for (const auto &pkg : all_packages_) {
      if (pkg->is_active()) {
        pkg->apply_delta(lhs, dt_info);
      }
    }
  }

  void zero_delta() const noexcept {
    for (const auto &pkg : all_packages_) {
      if (pkg->is_active()) {
        pkg->zero_delta();
      }
    }
  }

  // Smallest package timestep. Each package is evaluated once: a package can
  // update internal state (for example a change history) in min_timestep.
  [[nodiscard]] auto min_timestep(const StageData &stage_data,
                                  const TimeStepInfo &dt_info) const -> double {
    double min_dt = std::numeric_limits<double>::max();
    // TODO(astrobarker): loop over all_packages_
    for (auto *pkg : explicit_packages_) {
      if (pkg->is_active()) {
        min_dt = std::min(min_dt, pkg->min_timestep(stage_data, dt_info));
      }
    }
    for (auto *pkg : implicit_packages_) {
      if (pkg->is_active()) {
        min_dt = std::min(min_dt, pkg->min_timestep(stage_data, dt_info));
      }
    }
    return min_dt;
  }

  void fill_derived(StageData &stage_data, const TimeStepInfo &dt_info) const {
    for (const auto &pkg : all_packages_) {
      if (pkg->is_active()) {
        pkg->fill_derived(stage_data, dt_info);
      }
    }
  }

  void clear() {
    all_packages_.clear();
    explicit_packages_.clear();
    implicit_packages_.clear();
    imex_packages_.clear();
  }

  [[nodiscard]] auto get_package_names() const noexcept
      -> std::vector<std::string_view> {
    std::vector<std::string_view> names;
    names.reserve(all_packages_.size());
    for (const auto &pkg : all_packages_) {
      names.push_back(pkg->name());
    }
    return names;
  }

  [[nodiscard]] auto restart_scalars() const -> PackageRestartState {
    PackageRestartState state;
    for (const auto &pkg : all_packages_) {
      auto scalars = pkg->restart_scalars();
      if (!scalars.empty()) {
        state.emplace(std::string(pkg->name()), std::move(scalars));
      }
    }
    return state;
  }

  void load_restart_scalars(const PackageRestartState &state) {
    for (const auto &pkg : all_packages_) {
      const auto found = state.find(std::string(pkg->name()));
      if (found != state.end()) {
        pkg->load_restart_scalars(found->second);
      }
    }
  }

  /**
   * @brief used to get a particular package to access its unique features
   * Usage: auto pkg = pkgs->get_package<PackageType>("package_name");
   * The templating on PackageType is necessary for pull out the correct type.
   */
  template <typename T = PackageWrapper>
  [[nodiscard]] auto get_package(std::string_view name) const -> T * {
    for (const auto &pkg : all_packages_) {
      if (pkg->name() == name) {
        if constexpr (std::is_same_v<T, PackageWrapper>) {
          return pkg.get();
        } else {
          return pkg->get_base_package<T>();
        }
      }
    }
    return nullptr;
  }

 private:
  std::vector<std::unique_ptr<PackageWrapper>> all_packages_;
  std::vector<PackageWrapper *> explicit_packages_;
  std::vector<PackageWrapper *> implicit_packages_;
  std::vector<PackageWrapper *> imex_packages_;
};

} // namespace athelas
