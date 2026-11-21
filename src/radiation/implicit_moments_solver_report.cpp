#include <array>
#include <cmath>

#include "radiation/implicit_moments_package.hpp"
#include "radiation/implicit_moments_solver.hpp"
#include "radiation/newton_coordinates.hpp"

// Report support of the radiation system: the physical step of a line-search
// trial. The stage solver prints the reports.

namespace athelas::radiation {
namespace newton_var = detail::newton_var;
namespace state_var = detail::state_var;

namespace {
// A host snapshot of a device view. It is a copy, also on a host build: the
// trial probe must keep the line-search base state.
auto host_copy(auto view) {
  auto host = Kokkos::create_mirror(view);
  Kokkos::deep_copy(host, view);
  return host;
}

// The state column of each Newton variable. The momentum row is measured in
// the velocity and the energy row in the specific total fluid energy.
constexpr std::array<int, newton_var::nvars> state_column = [] {
  std::array<int, newton_var::nvars> column{};
  column[newton_var::rad_energy] = state_var::rad_energy;
  column[newton_var::rad_flux] = state_var::rad_flux;
  column[newton_var::momentum] = state_var::velocity;
  column[newton_var::energy] = state_var::total_energy;
  return column;
}();

auto square(const double x) -> double { return x * x; }
} // namespace

void ImplicitRadiationMomentsPackage::probe_iterate() {
  probe_state_ = host_copy(scratch_.state);
}

// The scaled RMS physical step from the probe state to the trial state. The
// gas row is measured in the internal energy.
auto ImplicitRadiationMomentsPackage::trial_step(
    const AthelasArray2D<double>::HostMirror &variable_scale) const
    -> double {
  const auto &ctx = *stage_ctx_;
  const IndexRange ib = ctx.ib;
  const int blocks = ctx.blocks;
  const int size = ctx.size;
  const int nq = ctx.nq;
  const auto trial_state = host_copy(scratch_.trial);
  double step2 = 0.0;
  for (int b = 0; b < blocks; ++b) {
    const int i = ib.s + b;
    for (int q = 0; q < nq; ++q) {
      for (int var = 0; var < newton_var::nvars; ++var) {
        const int k = state_column[var];
        double change = trial_state(i, q, k) - probe_state_(i, q, k);
        if (var == newton_var::energy) {
          constexpr int v = state_var::velocity;
          change -= 0.5 * (square(trial_state(i, q, v)) -
                           square(probe_state_(i, q, v)));
        }
        step2 += square(change /
                        variable_scale(b, detail::newton_index(q, var)));
      }
    }
  }
  return std::sqrt(step2 / (blocks * size));
}

} // namespace athelas::radiation
