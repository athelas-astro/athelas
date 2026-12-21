#pragma once

#include "interface/state.hpp"
#include "limiters/bound_enforcing_limiter.hpp"
#include "limiters/slope_limiter.hpp"

namespace athelas {

class Mesh;
class ProblemIn;
namespace bc {
struct BoundaryConditions;
} // namespace bc

/**
 * @brief Owns limiter configurations for slope and bound enforcing limiters.
 */
class LimiterSuite {
 public:
  LimiterSuite() = default;
  LimiterSuite(const Mesh *mesh, const ProblemIn *pin,
               bc::BoundaryConditions *bcs);

  void limit_slopes(StageData &stage_data);
  void apply_fluid_bounds(StageData &stage_data) const;
  void apply_radiation_bounds(StageData &stage_data) const;

 private:
  void limit_fluid_slopes(StageData &stage_data);
  void limit_radiation_slopes(StageData &stage_data);
  void flag_troubled_cells(StageData &stage_data);
  [[nodiscard]] auto troubled_cells() const -> AthelasArray1D<double>;

  bool fluid_slopes_enabled_{};
  bool radiation_slopes_enabled_{};
  bool tci_enabled_{};
  bool fluid_bel_enabled_{true};
  bool radiation_bel_enabled_{true};

  bel::BoundLimiterConfig bel_config_{};

  bc::BoundaryConditions *bcs_{};

  SlopeLimiter fluid_slope_limiter_{Unlimited()};
  SlopeLimiter radiation_slope_limiter_{Unlimited()};

  AthelasArray1D<double> troubled_cells_;

  AthelasArray2D<double> fluid_velocity_;

  // Radiation energy and momentum of each cell before radiation limiting.
  AthelasArray2D<double> radiation_totals_;

  // Troubled-cell sensor input, with the volumetric radiation energy.
  AthelasArray3D<double> tci_state_;
};

} // namespace athelas
