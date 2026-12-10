#pragma once
/**
 * @file tracers.hpp
 * --------------
 * @brief The tracers of a problem generator.
 *
 * A tracer belongs to the problem generator that sets its initial values. The
 * deck declares the tracers of a run in problem.params.tracers. Each problem
 * generator lists the tracers it sets in its header, and its entry in the
 * problem generator table (pgen.hpp) carries that list. A generator without a
 * list sets no tracers. Before a generator runs, check_tracers rejects a
 * declared tracer that is not in its list.
 */

#include <format>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "utils/error.hpp"

namespace athelas::pgen {

struct TracerInfo {
  std::string_view name;
  std::string_view description;
};

/**
 * @brief Throw unless every declared tracer is one that the problem generator
 *        sets.
 *
 * @param problem  the problem name (problem.name)
 * @param sets     the tracers that the problem generator sets
 * @param declared the tracers of problem.params.tracers
 */
inline void check_tracers(std::string_view problem,
                          std::span<const TracerInfo> sets,
                          const std::vector<std::string> &declared) {
  for (const auto &name : declared) {
    bool found = false;
    for (const auto &info : sets) {
      found = found || info.name == name;
    }
    if (found) {
      continue;
    }
    if (sets.empty()) {
      throw_athelas_error(std::format(
          "problem '{}' sets no tracers, but problem.params.tracers "
          "declares '{}'.",
          problem, name));
    }
    std::string list;
    for (const auto &info : sets) {
      list += std::format(" '{}' ({})", info.name, info.description);
    }
    throw_athelas_error(std::format("problem '{}' does not set tracer '{}' "
                                    "(problem.params.tracers). It sets:{}.",
                                    problem, name, list));
  }
}

} // namespace athelas::pgen
