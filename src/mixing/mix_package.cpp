#include "mixing/mix_package.hpp"

#include <algorithm>
#include <limits>

#include "basic_types.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "loop_layout.hpp"

namespace athelas::mixing {

MixPackage::MixPackage(const ProblemIn *pin, const int n_stages,
                       const bool active)
    : active_(active), cfl_(pin->param()->get<double>("mix.cfl")),
      operator_(pin) {
  const auto *params = pin->param();
  delta_ = AthelasArray4D<double>(
      "mix :: delta", n_stages, params->get<int>("mesh.nx") + 2,
      params->get<int>("basis.nnodes"), operator_.n_mixed());
}

auto MixPackage::update_explicit(const StageData &stage_data,
                                 const TimeStepInfo &dt_info) -> UpdateStatus {
  operator_.compute_coefficients(stage_data);
  operator_.diffusion_rates(stage_data, delta_, dt_info.stage);
  operator_.add_kappa_source(stage_data, delta_, dt_info.stage,
                             operator_.var_indices().kappa);
  return UpdateStatus::Success;
}

void MixPackage::apply_delta(AthelasArray3D<double> lhs,
                             const TimeStepInfo &dt_info) const {
  const int nx = static_cast<int>(lhs.extent(0));
  const int nq = static_cast<int>(lhs.extent(1));
  const IndexRange ib(std::make_pair(1, nx - 2));
  const IndexRange qb(nq);
  const int stage = dt_info.stage;
  const double dt_coef = dt_info.dt_coef;
  const int nmixed = operator_.n_mixed();
  auto mixed_vars = operator_.mixed_vars();
  auto delta = delta_;

  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "Mix :: apply delta", DevExecSpace(), ib.s, ib.e,
      qb.s, qb.e, KOKKOS_LAMBDA(const int i, const int q) {
        for (int k = 0; k < nmixed; ++k) {
          lhs(i, q, mixed_vars(k)) += dt_coef * delta(stage, i, q, k);
        }
      });
}

void MixPackage::zero_delta() const noexcept { Kokkos::deep_copy(delta_, 0.0); }

auto MixPackage::min_timestep(const StageData &stage_data,
                              const TimeStepInfo & /*dt_info*/) const
    -> double {
  const double rate = operator_.max_source_rate(stage_data);
  const double dt_source =
      rate > 0.0 ? cfl_ / rate : std::numeric_limits<double>::max();

  // The stability limit c_rk / lambda_max of the diffusion operator,
  // with lambda_max bounded by max_diffusion_rate.
  const double lambda = operator_.max_diffusion_rate(stage_data);
  if (!(lambda > 0.0)) {
    return dt_source;
  }

  // Length of the real stability interval [-c_rk, 0] of the explicit
  // integrator: the step is stable for dt lambda <= c_rk on the real
  // eigenvalues of the diffusion. 2 is the interval of forward Euler and of
  // every two-stage second-order method; the other explicit tableaux
  // have longer intervals, so 2 is a lower bound for every integrator.
  constexpr double c_rk = 2.0;

  return std::min(dt_source, cfl_ * c_rk / lambda);
}

auto MixPackage::name() const noexcept -> std::string_view { return NAME; }

auto MixPackage::is_active() const noexcept -> bool { return active_; }

void MixPackage::fill_derived(StageData & /*stage_data*/,
                              const TimeStepInfo & /*dt_info*/) const {}

void MixPackage::set_active(const bool active) { active_ = active; }

} // namespace athelas::mixing
