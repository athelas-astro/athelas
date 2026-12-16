#pragma once
/**
 * @file mix_package.hpp
 * --------------
 * @brief Explicit Duffell (2016) mixing (mixing/mix_model.hpp).
 *
 * Every mixed quantity gets its SIPG diffusion rate (MixOperator), and kappa
 * its growth and decay source, in the explicit part of the update.
 */

#include <string_view>

#include "basic_types.hpp"
#include "interface/state.hpp"
#include "kokkos_types.hpp"
#include "mixing/mix_model.hpp"
#include "mixing/mix_operator.hpp"
#include "pgen/problem_in.hpp"

namespace athelas::mixing {

class MixPackage {
 public:
  static constexpr std::string_view NAME = "Mix";

  MixPackage(const ProblemIn *pin, int n_stages, bool active = true);

  [[nodiscard]] auto update_explicit(const StageData &stage_data,
                                     const TimeStepInfo &dt_info)
      -> UpdateStatus;

  void apply_delta(AthelasArray3D<double> lhs,
                   const TimeStepInfo &dt_info) const;

  void zero_delta() const noexcept;

  /**
   * The smaller of the diffusive limit dt = cfl c_rk / lambda,
   * with c_rk = 2 a lower bound on the real stability
   * interval of the integrators, and lambda the Gershgorin bound on the largest
   * eigenvalue of the operator (MixOperator::max_diffusion_rate), and the
   * kappa source limit dt = cfl / max(B Gamma + D c_s / l)
   * (kappa_source_rate).
   */
  [[nodiscard]] auto min_timestep(const StageData &stage_data,
                                  const TimeStepInfo &dt_info) const -> double;

  [[nodiscard]] auto name() const noexcept -> std::string_view;

  [[nodiscard]] auto is_active() const noexcept -> bool;

  void fill_derived(StageData &stage_data, const TimeStepInfo &dt_info) const;

  void set_active(bool active);

 private:
  bool active_;
  double cfl_; // mix.cfl, in (0, 1]
  MixOperator operator_;
  AthelasArray4D<double> delta_; // [nstages, nx + 2, nq, nmixed]
};

} // namespace athelas::mixing
