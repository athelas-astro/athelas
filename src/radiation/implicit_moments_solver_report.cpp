#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <print>

#include "radiation/implicit_moments_package.hpp"
#include "radiation/implicit_moments_solver.hpp"
#include "radiation/newton_coordinates.hpp"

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

// The driver also reports the rejected step. This line gives the reason.
void ImplicitRadiationMomentsPackage::report_failure(
    const SolveContext &ctx, const NewtonFailure reason) const {
  if (!controls_.report) {
    return;
  }
  std::println(std::cerr, "# Newton failed   cycle={} stage={} reason={}",
               ctx.info.cycle, ctx.info.stage, failure_name(reason));
}

void ImplicitRadiationMomentsPackage::report_inner(
    const SolveContext &ctx) const {
  if (!controls_.report) {
    return;
  }
  std::println(std::cerr,
               "# Newton inner    cycle={} stage={} outer={} iter={} "
               "residual={:.6e} correction={:.6e} alpha={:.6e} "
               "linear_solves={} dt={:.6e}",
               ctx.info.cycle, ctx.info.stage, ctx.outer + 1, ctx.iteration,
               ctx.residual_rms, ctx.correction_rms, ctx.alpha_accepted,
               ctx.linear_solves, ctx.dt_aii);
}

void ImplicitRadiationMomentsPackage::report_outer(
    const SolveContext &ctx, const OuterCheck &check) const {
  if (!controls_.report) {
    return;
  }
  std::println(std::cerr,
               "# Newton outer    cycle={} stage={} outer={} inner={} "
               "residual={:.6e} residual_max={:.6e} correction={:.6e}",
               ctx.info.cycle, ctx.info.stage, ctx.outer + 1, ctx.iteration,
               check.residual_rms, check.residual_max, check.correction_max);
}

auto ImplicitRadiationMomentsPackage::make_trial_probe(
    const SolveContext & /*ctx*/) const -> TrialProbe {

  return {.base_rhs = host_copy(scratch_.residual),
          .state = host_copy(scratch_.state),
          .residual_scale = host_copy(scratch_.residual_scale),
          .variable_scale = host_copy(scratch_.variable_scale)};
}

// One line-search trial: the scaled residual, the error of the linear model,
// and the physical step. line_search supplies the trial norm and the
// acceptance, so the report shows its decision.
void ImplicitRadiationMomentsPackage::report_trial(
    const SolveContext &ctx, const TrialProbe &probe, const int ls,
    const double alpha, const bool decoded, const double trial_norm,
    const bool accepted) const {
  const IndexRange ib = ctx.ib;
  const int blocks = ctx.blocks;
  const int size = ctx.size;
  const int nq = ctx.nq;
  const double norm = ctx.residual_rms;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  double model_error = nan;
  double merit_slope = nan;
  double trial_step = nan;

  if (decoded) {
    const auto trial_state = host_copy(scratch_.trial);
    double step2 = 0.0;
    for (int b = 0; b < blocks; ++b) {
      const int i = ib.s + b;
      for (int q = 0; q < nq; ++q) {
        for (int var = 0; var < newton_var::nvars; ++var) {
          const int k = state_column[var];
          double change = trial_state(i, q, k) - probe.state(i, q, k);
          if (var == newton_var::energy) {
            // The gas row is measured in the internal energy.
            constexpr int v = state_var::velocity;
            change -= 0.5 * (square(trial_state(i, q, v)) -
                             square(probe.state(i, q, v)));
          }
          step2 += square(change /
                          probe.variable_scale(b, detail::newton_index(q, var)));
        }
      }
    }
    trial_step = std::sqrt(step2 / (blocks * size));

    const auto trial_rhs = host_copy(scratch_.trial_residual);
    double error = 0.0;
    for (int b = 0; b < blocks; ++b) {
      for (int r = 0; r < size; ++r) {
        error += square(
            (trial_rhs(b, r) - (1.0 - alpha) * probe.base_rhs(b, r)) /
            probe.residual_scale(b, r));
      }
    }

    if (norm > 0.0 && alpha > 0.0) {
      model_error = std::sqrt(error / (blocks * size)) / (alpha * norm);
      merit_slope =
          (trial_norm - norm) * (trial_norm + norm) / (alpha * norm * norm);
    }
  }

  const char *result =
      !decoded ? "inadmissible" : (accepted ? "accepted" : "rejected");
  std::println(std::cerr,
               "# Newton trial    cycle={} stage={} outer={} iter={} ls={} "
               "alpha={:.6e} result={} residual={:.6e} residual_trial={:.6e} "
               "model_error={:.6e} merit_slope={:.6e} step={:.6e}",
               ctx.info.cycle, ctx.info.stage, ctx.outer + 1, ctx.iteration, ls,
               alpha, result, norm, trial_norm, model_error, merit_slope,
               trial_step);
}

// Check the assembled direction against the residual itself: the linear
// system error and a central difference of the residual along the
// direction.
void ImplicitRadiationMomentsPackage::check_direction(
    SolveContext &ctx, AthelasArray2D<double> direction) {
  auto &s = scratch_;
  const IndexRange ib = ctx.ib;
  const int nq = ctx.nq;
  const int blocks = ctx.blocks;
  const int size = ctx.size;
  const auto &info = ctx.info;
  const int outer = ctx.outer;
  const int iteration = ctx.iteration;

  math::linalg::newton_block_tridiag_matvec(
      blocks, size, solver_.mat_lower0, solver_.mat_diag0, solver_.mat_upper0,
      direction, s.trial_residual);

  const auto action = host_copy(s.trial_residual);
  const auto rhs = host_copy(s.residual);
  const auto weights = host_copy(s.residual_scale);
  double linear_error = 0.0;
  double rhs2 = 0.0;

  for (int b = 0; b < blocks; ++b) {
    for (int r = 0; r < size; ++r) {
      linear_error += square((action(b, r) - rhs(b, r)) / weights(b, r));
      rhs2 += square(rhs(b, r) / weights(b, r));
    }
  }

  if (rhs2 == 0.0) {
    return;
  }

  std::println(std::cerr,
               "# Newton linear   cycle={} stage={} outer={} iter={} "
               "error={:.6e}",
               info.cycle, info.stage, outer + 1, iteration,
               std::sqrt(linear_error / rhs2));

  auto z = s.coordinates;
  for (double h : {1e-4, 1e-5, 1e-6}) {
    std::array<AthelasArray2D<double>::HostMirror, 2> samples;
    bool valid = true;
    for (int side = 0; side < 2; ++side) {
      const double eps = side == 0 ? h : -h;
      auto trial_z = s.trial_coordinates;
      athelas::par_for(
          DEFAULT_LOOP_PATTERN, "ImplicitMoments :: Jacobian probe",
          DevExecSpace(), ib.s, ib.e, 0, nq - 1, KOKKOS_LAMBDA(int i, int q) {
            for (int var = 0; var < newton_var::nvars; ++var) {
              trial_z(i, q, var) =
                  z(i, q, var) +
                  eps * direction(i - ib.s, detail::newton_index(q, var));
            }
          });
      if (!decode_state(ctx, trial_z, s.trial, s.trial_temperature)) {
        valid = false;
        break;
      }

      solver_residual(ctx, s.trial_residual, s.trial, s.trial_temperature,
                      s.frozen);
      samples[side] = host_copy(s.trial_residual);
    }

    if (!valid) {
      std::println(std::cerr,
                   "# Newton jacobian cycle={} stage={} outer={} iter={} "
                   "h={:.1e} status=inadmissible_probe",
                   info.cycle, info.stage, outer + 1, iteration, h);
      continue;
    }

    double error = 0.0;
    double fd2 = 0.0;
    double slope = 0.0;
    double max_error = 0.0;
    int worst_cell = 0;
    int worst_row = 0;
    for (int b = 0; b < blocks; ++b) {
      for (int r = 0; r < size; ++r) {
        const double fd = -(samples[0](b, r) - samples[1](b, r)) / (2 * h);
        const double defect = (fd - action(b, r)) / weights(b, r);
        error += defect * defect;
        fd2 += square(fd / weights(b, r));
        slope += fd * rhs(b, r) / (weights(b, r) * weights(b, r));
        if (std::abs(defect) > max_error) {
          max_error = std::abs(defect);
          worst_cell = b;
          worst_row = r;
        }
      }
    }

    std::println(
        std::cerr,
        "# Newton jacobian cycle={} stage={} outer={} iter={} h={:.1e} "
        "error={:.6e} slope_ratio={:.6e} cell={} node={} row={}",
        info.cycle, info.stage, outer + 1, iteration, h,
        std::sqrt(error / std::max(rhs2, fd2)), slope / rhs2, ib.s + worst_cell,
        worst_row / newton_var::nvars, worst_row % newton_var::nvars);
  }

  // Restore every residual-dependent cache, including face traces, before
  // the ordinary line search.
  decode_state(ctx, s.coordinates, s.state, s.temperature);
  solver_residual(ctx, s.residual, s.state, s.temperature, s.frozen);
}

} // namespace athelas::radiation
