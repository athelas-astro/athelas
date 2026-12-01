#pragma once

#include <cmath>

#include "Kokkos_Macros.hpp"

#include "basic_types.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "pgen/problem_in.hpp"

namespace athelas::thermal_engine {

namespace pkg_vars {
constexpr int Energy = 0;
} // namespace pkg_vars

class ThermalEnginePackage {
 public:
  ThermalEnginePackage(const ProblemIn *pin, const StageData &stage_data,
                       const Mesh *mesh, int n_stages, bool active = true);

  [[nodiscard]] auto update_explicit(const StageData &stage_data,
                                     const TimeStepInfo &dt_info)
      -> UpdateStatus;

  void apply_delta(AthelasArray3D<double> lhs,
                   const TimeStepInfo &dt_info) const;

  void zero_delta() const noexcept;

  [[nodiscard]] auto min_timestep(const StageData & /*stage_data*/,
                                  const TimeStepInfo & /*dt_info*/) const
      -> double;

  [[nodiscard]] auto name() const noexcept -> std::string_view;

  [[nodiscard]] auto is_active() const noexcept -> bool;

  void fill_derived(StageData &stage_data, const TimeStepInfo &dt_info) const;

  void set_active(bool active);

 private:
  bool active_;

  AthelasArray4D<double> delta_; // [nstages, nx, order, nvars]

  double energy_target_;
  double energy_dep_; // actual energy to be deposited
  std::string mode_;
  double tend_;
  int mstart_;
  double mend_;
  int mend_idx_; // index of mass spread

  // Decay of the deposition rate over the injection window: the source falls
  // by this factor from t = 0 to tend.
  double ratio_time_ = 100.0;

  // Decay of the deposition profile across the mass region: the source falls
  // by this factor from m_start to mend
  double ratio_mass_ = 100.0;

 public:
  // Unnormalized deposition profile at enclosed mass m. Used by both the
  // normalization integral and the update.
  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto mass_profile(const double m) const
      -> double {
    return std::exp(-a_coeff_ * m);
  }

 private:
  double c_coeff_;
  double d_coeff_;
  double a_coeff_;
  double b_int_;
};

} // namespace athelas::thermal_engine
