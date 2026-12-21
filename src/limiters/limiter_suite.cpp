#include "limiters/limiter_suite.hpp"

#include <cmath>

#include "bc/boundary_conditions.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "limiters/slope_limiter_utilities.hpp"
#include "loop_layout.hpp"
#include "pgen/problem_in.hpp"

namespace athelas {

LimiterSuite::LimiterSuite(const Mesh *const mesh, const ProblemIn *const pin,
                           bc::BoundaryConditions *bcs)
    : bcs_(bcs) {
  const auto *const params = pin->param();
  fluid_slopes_enabled_ = params->get<bool>("limiter.slope.fluid.enabled");
  radiation_slopes_enabled_ =
      params->get<bool>("physics.radiation.enabled") &&
      params->get<bool>("limiter.slope.radiation.enabled");

  tci_enabled_ = params->get<bool>("limiter.slope.troubled_cell.enabled");
  fluid_bel_enabled_ = params->get<bool>("limiter.bound.fluid.enabled");
  radiation_bel_enabled_ = params->get<bool>("physics.radiation.enabled") &&
                           params->get<bool>("limiter.bound.radiation.enabled");

  bel_config_ = bel::BoundLimiterConfig::from(pin);

  const IndexRange fluid_variables{0, 2};
  const IndexRange radiation_variables{3, 4};
  if (fluid_slopes_enabled_) {
    fluid_slope_limiter_ = initialize_slope_limiter(
        mesh, pin, fluid_variables, bc::ghost_neighbors(bcs->fluid_bc),
        bc::reflecting_sides(bcs->fluid_bc));
  }

  if (radiation_slopes_enabled_) {
    radiation_slope_limiter_ = initialize_slope_limiter(
        mesh, pin, radiation_variables, bc::ghost_neighbors(bcs->rad_bc),
        bc::reflecting_sides(bcs->rad_bc));
  }

  if (fluid_slopes_enabled_ || radiation_slopes_enabled_) {
    const int nx = mesh->n_elements() + 2;
    troubled_cells_ = AthelasArray1D<double>("LimiterSuite::TCI", nx);
  }
}

// One troubled-cell mask serves all limiters. Momenta are skipped.
void LimiterSuite::flag_troubled_cells(StageData &stage_data) {
  if (!tci_enabled_) {
    return;
  }

  const IndexRange sensors{fluid_slopes_enabled_ ? 0 : 3,
                           radiation_slopes_enabled_ ? 4 : 2};
  auto evolved = stage_data.get_field("evolved");
  if (!radiation_slopes_enabled_) {
    detect_troubled_cells(evolved, troubled_cells_, stage_data.mesh(), sensors);
    return;
  }

  // Sense the radiation energy in the volumetric variable E = e_r / tau, as
  // the radiation limiter acts on it. The sensors read a copy of the first
  // five evolved variables, so the evolved state is not changed.
  const int nx = static_cast<int>(evolved.extent(0));
  const int nq = static_cast<int>(evolved.extent(1));
  constexpr int nsensed = 5;
  if (tci_state_.extent(0) != evolved.extent(0) ||
      tci_state_.extent(1) != evolved.extent(1)) {
    tci_state_ =
        AthelasArray3D<double>("LimiterSuite::TCI state", nx, nq, nsensed);
  }
  static const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  static const int idx_er =
      stage_data.var_index("evolved", "specific_radiation_energy");
  auto state = tci_state_;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "LimiterSuite :: TCI state", DevExecSpace(), 0,
      nx - 1, 0, nq - 1, KOKKOS_LAMBDA(const int i, const int q) {
        for (int v = 0; v < nsensed; ++v) {
          state(i, q, v) = evolved(i, q, v);
        }
        state(i, q, idx_er) = evolved(i, q, idx_er) / evolved(i, q, idx_tau);
      });
  detect_troubled_cells(state, troubled_cells_, stage_data.mesh(), sensors);
}

auto LimiterSuite::troubled_cells() const -> AthelasArray1D<double> {
  return tci_enabled_ ? troubled_cells_ : AthelasArray1D<double>();
}

void LimiterSuite::limit_slopes(StageData &stage_data) {
  // A single element has no neighbor element to limit against.
  if ((!fluid_slopes_enabled_ && !radiation_slopes_enabled_) ||
      stage_data.mesh().n_elements() < 2) {
    return;
  }

  // At a periodic or reflecting side the ghost is a neighbor element.
  bc::ghost_fill(stage_data, bcs_);
  flag_troubled_cells(stage_data);
  if (fluid_slopes_enabled_) {
    limit_fluid_slopes(stage_data);
  }

  if (radiation_slopes_enabled_) {
    limit_radiation_slopes(stage_data);
  }
}

/**
 * Limit the fluid variables (tau, v, e), with e = E - v^2 / 2 the specific
 * internal energy. Limiting the total fluid energy and velocity in
 * a kinetic energy dominated flow can produce error in the difference for e.
 * Limiting velocity removes kinetic energy.
 * It is added to E at every node so that the cell keeps its total energy.
 */
void LimiterSuite::limit_fluid_slopes(StageData &stage_data) {
  auto evolved = stage_data.get_field("evolved");
  const int nx = static_cast<int>(evolved.extent(0));
  const int nq = static_cast<int>(evolved.extent(1));
  if (fluid_velocity_.extent(0) != evolved.extent(0) ||
      fluid_velocity_.extent(1) != evolved.extent(1)) {
    fluid_velocity_ =
        AthelasArray2D<double>("LimiterSuite::fluid velocity", nx, nq);
  }

  static const int idx_velocity = stage_data.var_index("evolved", "velocity");
  static const int idx_energy =
      stage_data.var_index("evolved", "specific_total_fluid_energy");

  auto velocity = fluid_velocity_;
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "LimiterSuite :: total to internal energy",
      DevExecSpace(), 0, nx - 1, 0, nq - 1,
      KOKKOS_LAMBDA(const int i, const int q) {
        const double v = evolved(i, q, idx_velocity);
        velocity(i, q) = v;
        evolved(i, q, idx_energy) -= 0.5 * v * v;
      });

  apply_slope_limiter(&fluid_slope_limiter_, evolved, stage_data,
                      stage_data.basis(), stage_data.eos(), troubled_cells());

  const auto &mesh = stage_data.mesh();
  const auto weights = mesh.weights();
  const auto dm_deta = mesh.dm_deta();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "LimiterSuite :: internal to total energy",
      DevExecSpace(), 0, nx - 1, KOKKOS_LAMBDA(const int i) {
        double kinetic_change = 0.0;
        if (i >= ib.s && i <= ib.e) {
          // The limiter keeps the mass-weighted mean velocity, so the kinetic
          // energy is that of the mean plus that of the fluctuations about
          // it. Component-wise limiting only reduces the fluctuations.
          // Characteristic limiting, WENO, or a nonuniform mass weight can
          // increase them; the heat would then be negative and take internal
          // energy from the cell. Scale the fluctuations back to their old
          // kinetic energy in that case, so the heat is never negative.
          double mass = 0.0;
          double mean_old = 0.0;
          double mean_new = 0.0;
          for (int q = 0; q < nq; ++q) {
            const double dm = weights(q) * dm_deta(i, q);
            mass += dm;
            mean_old += velocity(i, q) * dm;
            mean_new += evolved(i, q, idx_velocity) * dm;
          }
          mean_old /= mass;
          mean_new /= mass;
          double fluctuation_old = 0.0;
          double fluctuation_new = 0.0;
          for (int q = 0; q < nq; ++q) {
            const double dm = weights(q) * dm_deta(i, q);
            const double d_old = velocity(i, q) - mean_old;
            const double d_new = evolved(i, q, idx_velocity) - mean_new;
            fluctuation_old += d_old * d_old * dm;
            fluctuation_new += d_new * d_new * dm;
          }
          if (fluctuation_new > fluctuation_old) {
            const double scale = std::sqrt(fluctuation_old / fluctuation_new);
            for (int q = 0; q < nq; ++q) {
              const double v_new = evolved(i, q, idx_velocity);
              evolved(i, q, idx_velocity) =
                  mean_new + (scale * (v_new - mean_new));
            }
          }

          for (int q = 0; q < nq; ++q) {
            const double dm = weights(q) * dm_deta(i, q);
            const double v_old = velocity(i, q);
            const double v_new = evolved(i, q, idx_velocity);
            kinetic_change += 0.5 * ((v_old * v_old) - (v_new * v_new)) * dm;
          }
          kinetic_change /= mass;
        }

        for (int q = 0; q < nq; ++q) {
          const double v = evolved(i, q, idx_velocity);
          evolved(i, q, idx_energy) += (0.5 * v * v) + kinetic_change;
        }
      });
}

/**
 * Limit the radiation in the volumetric variables (E, F) = (e_r, f_r) / tau,
 * not in the evolved specific variables. Where the radiation is smooth in E
 * and the density is not, e_r = E tau has the extrema of the density. A
 * limiter on e_r then moves radiation energy and momentum within the cell
 * with the density at every call.
 *
 * The limiter keeps the mass-weighted cell average of E. The conserved
 * radiation energy is the mass integral of e_r, that is, the volume integral
 * of E. A constant shift of e_r and f_r in each cell restores the cell's
 * radiation energy and momentum. The radiation bound limiter runs after the
 * slope limiter.
 */
void LimiterSuite::limit_radiation_slopes(StageData &stage_data) {
  auto evolved = stage_data.get_field("evolved");
  const int nx = static_cast<int>(evolved.extent(0));
  const int nq = static_cast<int>(evolved.extent(1));
  if (radiation_totals_.extent(0) != evolved.extent(0)) {
    radiation_totals_ =
        AthelasArray2D<double>("LimiterSuite::radiation totals", nx, 2);
  }

  static const int idx_tau = stage_data.var_index("evolved", "specific_volume");
  static const Kokkos::Array<int, 2> idx_rad = {
      stage_data.var_index("evolved", "specific_radiation_energy"),
      stage_data.var_index("evolved", "specific_radiation_flux")};

  const auto &mesh = stage_data.mesh();
  const auto weights = mesh.weights();
  const auto dm_deta = mesh.dm_deta();
  const IndexRange ib(mesh.domain<Domain::Interior>());
  auto totals = radiation_totals_;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "LimiterSuite :: specific to volumetric",
      DevExecSpace(), 0, nx - 1, KOKKOS_LAMBDA(const int i) {
        for (int k = 0; k < 2; ++k) {
          double total = 0.0;
          for (int q = 0; q < nq; ++q) {
            const double dm = weights(q) * dm_deta(i, q);
            total += evolved(i, q, idx_rad[k]) * dm;
            evolved(i, q, idx_rad[k]) /= evolved(i, q, idx_tau);
          }
          totals(i, k) = total;
        }
      });

  apply_slope_limiter(&radiation_slope_limiter_, evolved, stage_data,
                      stage_data.basis(), stage_data.eos(), troubled_cells());

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "LimiterSuite :: volumetric to specific",
      DevExecSpace(), 0, nx - 1, KOKKOS_LAMBDA(const int i) {
        const bool interior = i >= ib.s && i <= ib.e;
        for (int k = 0; k < 2; ++k) {
          double mass = 0.0;
          double total = 0.0;
          for (int q = 0; q < nq; ++q) {
            const double dm = weights(q) * dm_deta(i, q);
            evolved(i, q, idx_rad[k]) *= evolved(i, q, idx_tau);
            mass += dm;
            total += evolved(i, q, idx_rad[k]) * dm;
          }
          if (interior) {
            const double shift = (totals(i, k) - total) / mass;
            for (int q = 0; q < nq; ++q) {
              evolved(i, q, idx_rad[k]) += shift;
            }
          }
        }
      });
}

void LimiterSuite::apply_fluid_bounds(StageData &stage_data) const {
  if (fluid_bel_enabled_) {
    bel::apply_bound_enforcing_limiter(stage_data, bel_config_);
  }
}

void LimiterSuite::apply_radiation_bounds(StageData &stage_data) const {
  if (radiation_bel_enabled_) {
    bel::apply_bound_enforcing_limiter_rad(stage_data, bel_config_);
  }
}

} // namespace athelas
