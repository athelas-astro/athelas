#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "limiters/characteristic_decomposition.hpp"
#include "limiters/slope_limiter.hpp"
#include "limiters/slope_limiter_utilities.hpp"
#include "loop_layout.hpp"
#include "utils/constants.hpp"
#include "utils/error.hpp"

namespace athelas {

using basis::NodalBasis;
using eos::EOS;
using namespace vars::modes;

/**
 * Apply the slope limiter: the compact WENO limiter of Zhu, Qiu & Zhu (2020),
 * "A simple, high-order and compact WENO limiter for RKDG method", with
 * different nonlinear weights (see weno_weights).
 *
 * Where the averages of a positive variable differ by a large factor, a line
 * from a neighbor average is not positive in all of the cell. It is not a valid
 * candidate, and the cell takes minmod slopes for all variables.
 *
 * A jump of a positive variable is relative to the largest average of the
 * stencil. A jump of the velocity is relative to sqrt(e), which is near the
 * sound speed, and a jump of the radiation flux to c E. The limiter then does
 * not depend on the bulk velocity.
 *
 * With component limiting, the velocity and the radiation flux also take the
 * minmod slope in a cell at a reflecting wall if the WENO slope has the wrong
 * sign (see violates_odd_symmetry). At the center of a spherical mesh the wall
 * has no area, and no flux corrects such a slope.
 **/
void WENO::apply_slope_limiter(AthelasArray3D<double> U, const Mesh &mesh,
                               const NodalBasis &basis, const EOS &eos,
                               AthelasArray2D<double> lambda_cell,
                               AthelasArray1D<double> troubled_cells) {

  // Do not apply for first order method or if we don't want to.
  if (order_ == 1 || !enabled_) {
    return;
  }

  const IndexRange ib(mesh.domain<Domain::Interior>());
  const auto nvars = nvars_;

  // --- Apply troubled cell indicator ---
  // LimiterSuite computes one troubled-cell mask for the active system.
  if (tci_opt_) {
    athelas_requires(troubled_cells.extent(0) > 0,
                     "Slope limiter: troubled-cell limiting requires the "
                     "LimiterSuite troubled-cell mask.");
    Kokkos::deep_copy(D_, troubled_cells);
  }

  // --- Map to modal basis ---
  basis.nodal_to_modal(u_k_, U, vb_);

  Kokkos::deep_copy(u_k_unlimited_, u_k_);
  const bool characteristic =
      characteristic_ && nvars <= static_cast<int>(max_characteristic_vars) &&
      order_ <= static_cast<int>(max_characteristic_modes);
  // The velocity and the radiation flux are the second variable of their
  // range. They change sign at a reflecting wall. All other variables are
  // positive.
  constexpr int signed_var = 1;

  const int order = order_;
  const WenoParams params{.gamma_l = gamma_l_,
                          .gamma_i = gamma_i_,
                          .gamma_r = gamma_r_,
                          .jump_scale = jump_scale_};
  const auto dr = mesh.widths();
  const auto nodes = mesh.nodes();
  const auto weights = mesh.weights();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "SlopeLimiter :: WENO", DevExecSpace(), ib.s,
      ib.e, KOKKOS_CLASS_LAMBDA(const int i) {
        limited_cell_(i) = 0;
        // Do nothing if the TCI says this cell is fine.
        if (tci_opt_ && D_(i) <= tci_val_) {
          return;
        }

        // An edge element has no neighbor element on its boundary side,
        // unless its ghost is a neighbor element. That side's candidate
        // polynomial takes the slope of the interior side.
        const bool no_minus = i == ib.s && !two_sided_[0];
        const bool no_plus = i == ib.e && !two_sided_[1];
        const bool mirror_minus = i == ib.s && mirror_[0];
        const bool mirror_plus = i == ib.e && mirror_[1];
        const auto slopes_of = [&](const double avg_m, const double avg_i,
                                   const double avg_p) {
          return neighbor_slopes(avg_m, avg_i, avg_p, dr(i - 1), dr(i),
                                 dr(i + 1), no_minus, no_plus);
        };

        bool use_minmod = false;
        for (int v = 0; v < nvars; ++v) {
          if (v == signed_var) {
            continue;
          }
          const double avg = u_k_unlimited_(i, CellAverage, v);
          const auto slopes =
              slopes_of(u_k_unlimited_(i - 1, CellAverage, v), avg,
                        u_k_unlimited_(i + 1, CellAverage, v));
          use_minmod =
              use_minmod || side_candidate_not_positive(avg, slopes, dr(i));
        }

        // The magnitude that a jump of variable v is relative to. The fluid
        // variables are (tau, v, e), with e the specific internal energy. The
        // radiation variables are (E, F). A ghost that is not a neighbor
        // element is not part of the stencil.
        const auto reference = [&](const int v) -> double {
          if (v == signed_var) {
            return nvars == 2
                       ? constants::c_cgs * u_k_unlimited_(i, CellAverage, 0)
                       : Kokkos::sqrt(Kokkos::max(
                             u_k_unlimited_(i, CellAverage, 2), 0.0));
          }
          double largest = u_k_unlimited_(i, CellAverage, v);
          if (!no_minus) {
            largest =
                Kokkos::max(largest, u_k_unlimited_(i - 1, CellAverage, v));
          }
          if (!no_plus) {
            largest =
                Kokkos::max(largest, u_k_unlimited_(i + 1, CellAverage, v));
          }
          return largest;
        };

        const auto limit = [&](WenoModes &modes, const double avg_m,
                               const double avg_p, const double jump_reference,
                               const bool odd) {
          const auto slopes = slopes_of(avg_m, modes[CellAverage], avg_p);
          if (use_minmod) {
            limit_modes_minmod(modes, order, slopes, dr(i));
            return;
          }
          limit_modes_weno(modes, order, jump_reference, slopes, dr(i), nodes,
                           weights, params);
          if (odd && violates_odd_symmetry(modes[Slope], slopes, mirror_minus,
                                           mirror_plus)) {
            limit_modes_minmod(modes, order, slopes, dr(i));
          }
        };

        limited_cell_(i) = 1;
        WenoModes modes{};
        if (!characteristic) {
          for (int v = 0; v < nvars; ++v) {
            for (int k = 0; k < order; ++k) {
              modes[k] = u_k_unlimited_(i, k, v);
            }
            limit(modes, u_k_unlimited_(i - 1, CellAverage, v),
                  u_k_unlimited_(i + 1, CellAverage, v), reference(v),
                  v == signed_var);
            for (int k = 1; k < order; ++k) {
              u_k_(i, k, v) = modes[k];
            }
          }
          return;
        }

        // Project the complete stencil with the target cell's basis. This
        // avoids differences between characteristic variables that were
        // defined by different eigenvector matrices.
        auto R_i = Kokkos::subview(R_, i, Kokkos::ALL, Kokkos::ALL);
        auto R_inv_i = Kokkos::subview(R_inv_, i, Kokkos::ALL, Kokkos::ALL);
        auto avg_i = Kokkos::subview(mult_, i, Kokkos::ALL);
        for (int v = 0; v < nvars; ++v) {
          avg_i(v) = u_k_unlimited_(i, CellAverage, v);
        }
        compute_characteristic_decomposition(avg_i, R_i, R_inv_i, eos,
                                             &lambda_cell(i, 0));
        CharBlock w_i;
        CharBlock w_m;
        CharBlock w_p;
        to_characteristic(
            R_inv_i,
            Kokkos::subview(u_k_unlimited_, i, Kokkos::ALL, Kokkos::ALL), w_i,
            order, nvars);
        to_characteristic(
            R_inv_i,
            Kokkos::subview(u_k_unlimited_, i - 1, Kokkos::ALL, Kokkos::ALL),
            w_m, 1, nvars);
        to_characteristic(
            R_inv_i,
            Kokkos::subview(u_k_unlimited_, i + 1, Kokkos::ALL, Kokkos::ALL),
            w_p, 1, nvars);

        for (int m = 0; m < nvars; ++m) {
          for (int k = 0; k < order; ++k) {
            modes[k] = w_i(k, m);
          }
          double jump_reference = 0.0;
          for (int v = 0; v < nvars; ++v) {
            jump_reference += Kokkos::abs(R_inv_i(m, v)) * reference(v);
          }
          limit(modes, w_m(CellAverage, m), w_p(CellAverage, m), jump_reference,
                false);
          for (int k = 1; k < order; ++k) {
            w_i(k, m) = modes[k];
          }
        }

        auto u_cell_i = Kokkos::subview(u_k_, i, Kokkos::ALL, Kokkos::ALL);
        from_characteristic(R_i, w_i, u_cell_i, order, nvars);
        for (int v = 0; v < nvars; ++v) {
          u_k_(i, CellAverage, v) = avg_i(v);
        }
      }); // par_for i

  conservative_correction(u_k_, U, mesh, vb_);

  // --- Project back onto nodal basis ---
  basis.modal_to_nodal(U, u_k_, vb_);
} // end apply slope limiter

// limited_cell_ accessor
auto WENO::limited() const -> AthelasArray1D<int> { return limited_cell_; }
} // namespace athelas
