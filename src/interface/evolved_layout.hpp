#pragma once
/**
 * @file evolved_layout.hpp
 * --------------
 * @brief The layout of the "evolved" field: the blocks of variables and the
 *        tracer names.
 *
 * The blocks, in storage order:
 *   fluid        specific_volume, velocity, specific_total_fluid_energy
 *   radiation    specific_radiation_energy, specific_radiation_flux
 *   composition  mass_fraction_0 .. mass_fraction_{ncomps-1}
 *   tracers      the tracers of problem.params.tracers, in deck order
 *   package      the package scalars: specific model variables that a
 *   scalars      package owns and evolves with its own sources, for example
 *                the mixing kappa
 * Each block is an IndexRange of evolved indices (inclusive). A block that is
 * off is empty: IndexRange(p, p - 1), at the position p where it would start.
 * The layout is built once from the parameters
 * and is the only description of the field: code finds a block or a tracer
 * here, not from the variable names. Driver::initialize and TimeStepper both
 * size the evolved field from it.
 */

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "basic_types.hpp"
#include "interface/params.hpp"
#include "utils/error.hpp"

namespace athelas {

/// The names of the package scalars, <package>.<name>.
namespace package_scalar {
inline constexpr std::string_view mix_kappa = "mix.kappa";
} // namespace package_scalar

class EvolvedLayout {
 public:
  explicit EvolvedLayout(const Params &params) {
    int next = 0;
    const auto block = [&next](const int size) -> IndexRange {
      const IndexRange range(next, next + size - 1);
      next += size;
      return range;
    };
    fluid_ = block(3);
    radiation_ = block(params.get<bool>("physics.radiation.enabled") ? 2 : 0);
    composition_ = block(params.get<bool>("physics.composition.enabled")
                             ? params.get<int>("composition.ncomps")
                             : 0);
    tracer_names_ = get_string_list(params, "problem.params.tracers");
    const int n_tracers = static_cast<int>(tracer_names_.size());
    tracers_ = block(n_tracers);
    for (int k = 0; k < n_tracers; ++k) {
      const auto &name = tracer_names_[k];
      if (name.empty()) {
        throw_athelas_error("problem.params.tracers: a tracer name is empty.");
      }
      if (!tracer_indices_.emplace(name, tracers_.s + k).second) {
        throw_athelas_error("problem.params.tracers: duplicate tracer '" +
                            name + "'.");
      }
    }
    if (params.get<bool>("physics.mix.enabled")) {
      package_scalar_names_.emplace_back(package_scalar::mix_kappa);
    }
    const int n_scalars = static_cast<int>(package_scalar_names_.size());
    package_scalars_ = block(n_scalars);
    for (int k = 0; k < n_scalars; ++k) {
      package_scalar_indices_.emplace(package_scalar_names_[k],
                                      package_scalars_.s + k);
    }
  }

  /// The number of evolved variables.
  [[nodiscard]] auto size() const -> int { return package_scalars_.e + 1; }

  [[nodiscard]] auto fluid() const -> IndexRange { return fluid_; }
  [[nodiscard]] auto radiation() const -> IndexRange { return radiation_; }

  /// The mass fractions.
  [[nodiscard]] auto composition() const -> IndexRange { return composition_; }
  [[nodiscard]] auto tracers() const -> IndexRange { return tracers_; }
  [[nodiscard]] auto package_scalars() const -> IndexRange {
    return package_scalars_;
  }

  /// The variables after the fluid and the radiation: the mass fractions, the
  /// tracers and the package scalars. They follow the fluid topology at the
  /// boundaries.
  [[nodiscard]] auto passive() const -> IndexRange {
    return {composition_.s, package_scalars_.e};
  }

  /// The tracer names of problem.params.tracers, in storage order.
  [[nodiscard]] auto tracer_names() const -> const std::vector<std::string> & {
    return tracer_names_;
  }
  [[nodiscard]] auto has_tracer(std::string_view name) const -> bool {
    return tracer_indices_.contains(std::string(name));
  }

  /// The evolved index of a tracer. The tracer must exist (has_tracer).
  [[nodiscard]] auto tracer_index(std::string_view name) const -> int {
    const auto it = tracer_indices_.find(std::string(name));
    if (it == tracer_indices_.end()) {
      throw_athelas_error("EvolvedLayout: no tracer '" + std::string(name) +
                          "'.");
    }
    return it->second;
  }

  /// The package scalar names, in storage order.
  [[nodiscard]] auto package_scalar_names() const
      -> const std::vector<std::string> & {
    return package_scalar_names_;
  }
  /// The evolved index of a package scalar. The package must own it.
  [[nodiscard]] auto package_scalar_index(std::string_view name) const -> int {
    const auto it = package_scalar_indices_.find(std::string(name));
    if (it == package_scalar_indices_.end()) {
      throw_athelas_error("EvolvedLayout: no package scalar '" +
                          std::string(name) + "'.");
    }
    return it->second;
  }

  /// The variable names in storage order.
  [[nodiscard]] auto variable_names() const -> std::vector<std::string> {
    std::vector<std::string> names = {"specific_volume", "velocity",
                                      "specific_total_fluid_energy"};
    if (!radiation_.empty()) {
      names.emplace_back("specific_radiation_energy");
      names.emplace_back("specific_radiation_flux");
    }
    for (int i = 0; i < composition_.size(); ++i) {
      names.emplace_back("mass_fraction_" + std::to_string(i));
    }
    for (const auto &name : tracer_names_) {
      names.push_back(tracer_variable_name(name));
    }
    for (const auto &name : package_scalar_names_) {
      names.push_back(name);
    }
    return names;
  }

  /// The output name of a tracer, tracer.<name>.
  [[nodiscard]] static auto tracer_variable_name(std::string_view name)
      -> std::string {
    return "tracer." + std::string(name);
  }

 private:
  IndexRange fluid_;
  IndexRange radiation_;
  IndexRange composition_;
  IndexRange tracers_;
  IndexRange package_scalars_;
  std::vector<std::string> tracer_names_;
  std::unordered_map<std::string, int> tracer_indices_;
  std::vector<std::string> package_scalar_names_;
  std::unordered_map<std::string, int> package_scalar_indices_;
};

} // namespace athelas
