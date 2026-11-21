#pragma once

/**
 * @file newton_failure.hpp
 * @brief Failure reasons of the implicit radiation solve.
 */

#include <expected>
#include <string_view>

namespace athelas::radiation {

/**
 * @brief The reason an implicit radiation solve fails.
 *
 * A solver step returns SolveResult: a value on success, otherwise the reason
 * (std::unexpected).
 *
 * TODO(astrobarker): Possibly make NewtonFailure a struct that carries the
 * location and cause with the reason, for example the jam cell. The jam cell
 * now travels separately in SolveDiagnostics::jam_cell.
 */
enum class NewtonFailure {
  InadmissibleState, // a state outside the EOS domain or under the floor
  NonfiniteResidual,
  SingularLinearSystem,
  NonfiniteDirection,
  LineSearchExhausted,
  InnerMaxIterations,
  OuterMaxIterations,
  Jammed, // the same cell collapsed the feasible step on two Newton lines
};

/**
 * @brief Result of a step of the implicit solve: success, or the reason it
 *        failed.
 */
using SolveResult = std::expected<void, NewtonFailure>;

[[nodiscard]] constexpr auto failure_name(const NewtonFailure reason) noexcept
    -> std::string_view {
  switch (reason) {
  case NewtonFailure::InadmissibleState:
    return "inadmissible_state";
  case NewtonFailure::NonfiniteResidual:
    return "nonfinite_residual";
  case NewtonFailure::SingularLinearSystem:
    return "singular_linear_system";
  case NewtonFailure::NonfiniteDirection:
    return "nonfinite_direction";
  case NewtonFailure::LineSearchExhausted:
    return "line_search_exhausted";
  case NewtonFailure::InnerMaxIterations:
    return "inner_max_iterations";
  case NewtonFailure::OuterMaxIterations:
    return "outer_max_iterations";
  case NewtonFailure::Jammed:
    return "jammed";
  }
  return "unknown";
}

} // namespace athelas::radiation
