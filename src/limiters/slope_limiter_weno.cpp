#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "limiters/characteristic_decomposition.hpp"
#include "limiters/slope_limiter.hpp"
#include "limiters/slope_limiter_utilities.hpp"
#include "loop_layout.hpp"
#include "math/utils.hpp"
#include "utils/error.hpp"

namespace athelas {

using basis::NodalBasis;
using eos::EOS;
using math::utils::ratio;
using namespace vars::modes;

/**
 * Apply the slope limiter. We use a compact stencil WENO-Z limiter
 * H. Zhu 2020, simple, high-order compact WENO RKDG slope limiter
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
  const auto dr = mesh.widths();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "SlopeLimiter :: WENO", DevExecSpace(), ib.s,
      ib.e, KOKKOS_CLASS_LAMBDA(const int i) {
        limited_cell_(i) = 0;
        // An edge element has no neighbor element on its boundary side,
        // unless its ghost is a neighbor element. That side's candidate
        // polynomial takes the slope of the interior side.
        const bool no_minus = i == ib.s && !two_sided_[0];
        const bool no_plus = i == ib.e && !two_sided_[1];

        // Do nothing we don't need to limit slopes
        if (!tci_opt_ || D_(i) > tci_val_) {
          if (!characteristic) {
            for (int v = 0; v < nvars_; ++v) {
              auto modified_polynomial_i = Kokkos::subview(
                  modified_polynomial_, i, Kokkos::ALL, Kokkos::ALL);
              modify_polynomial(u_k_unlimited_, modified_polynomial_i, dr(i),
                                dr(i - 1), dr(i + 1), gamma_i_, gamma_l_,
                                gamma_r_, i, v, no_minus, no_plus);

              const double beta_l =
                  smoothness_indicator(modified_polynomial_i, mesh, 0, v);
              const double beta_i =
                  smoothness_indicator(modified_polynomial_i, mesh, 1, v);
              const double beta_r =
                  smoothness_indicator(modified_polynomial_i, mesh, 2, v);
              const double tau = weno_tau(beta_l, beta_i, beta_r);

              const double eps = 1.0e-6;
              double w_l =
                  non_linear_weight(gamma_l_, beta_l, tau, weno_p_, eps);
              double w_i =
                  non_linear_weight(gamma_i_, beta_i, tau, weno_p_, eps);
              double w_r =
                  non_linear_weight(gamma_r_, beta_r, tau, weno_p_, eps);
              const double sum_w = w_l + w_i + w_r;

              w_l /= sum_w;
              w_i /= sum_w;
              w_r /= sum_w;
              for (int k = 1; k < order_; ++k) {
                u_k_(i, k, v) = w_l * modified_polynomial_i(0, k) +
                                w_i * modified_polynomial_i(1, k) +
                                w_r * modified_polynomial_i(2, k);
              }
            }
            limited_cell_(i) = 1;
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
              order_, nvars);
          to_characteristic(
              R_inv_i,
              Kokkos::subview(u_k_unlimited_, i - 1, Kokkos::ALL, Kokkos::ALL),
              w_m, 1, nvars);
          to_characteristic(
              R_inv_i,
              Kokkos::subview(u_k_unlimited_, i + 1, Kokkos::ALL, Kokkos::ALL),
              w_p, 1, nvars);

          for (int m = 0; m < nvars; ++m) {
            auto modified_polynomial_i = Kokkos::subview(
                modified_polynomial_, i, Kokkos::ALL, Kokkos::ALL);
            const double avg = w_i(CellAverage, m);

            modified_polynomial_i(0, CellAverage) = avg;
            modified_polynomial_i(2, CellAverage) = avg;

            const auto slopes =
                neighbor_slopes(w_m(CellAverage, m), avg, w_p(CellAverage, m),
                                dr(i - 1), dr(i), dr(i + 1), no_minus, no_plus);

            modified_polynomial_i(0, Slope) = 0.5 * dr(i) * slopes.minus;
            modified_polynomial_i(2, Slope) = 0.5 * dr(i) * slopes.plus;

            for (int k = 2; k < order_; ++k) {
              modified_polynomial_i(0, k) = 0.0;
              modified_polynomial_i(2, k) = 0.0;
            }

            for (int k = 0; k < order_; ++k) {
              modified_polynomial_i(1, k) =
                  w_i(k, m) / gamma_i_ -
                  (gamma_l_ / gamma_i_) * modified_polynomial_i(0, k) -
                  (gamma_r_ / gamma_i_) * modified_polynomial_i(2, k);
            }

            const double beta_l =
                smoothness_indicator(modified_polynomial_i, mesh, 0, m);
            const double beta_i =
                smoothness_indicator(modified_polynomial_i, mesh, 1, m);
            const double beta_r =
                smoothness_indicator(modified_polynomial_i, mesh, 2, m);
            const double tau = weno_tau(beta_l, beta_i, beta_r);

            const double eps = 1.0e-6;
            double weight_l =
                non_linear_weight(gamma_l_, beta_l, tau, weno_p_, eps);
            double weight_i =
                non_linear_weight(gamma_i_, beta_i, tau, weno_p_, eps);
            double weight_r =
                non_linear_weight(gamma_r_, beta_r, tau, weno_p_, eps);

            const double sum_w = weight_l + weight_i + weight_r;
            weight_l /= sum_w;
            weight_i /= sum_w;
            weight_r /= sum_w;

            for (int k = 1; k < order_; ++k) {
              w_i(k, m) = weight_l * modified_polynomial_i(0, k) +
                          weight_i * modified_polynomial_i(1, k) +
                          weight_r * modified_polynomial_i(2, k);
            }
          }
          auto u_cell_i = Kokkos::subview(u_k_, i, Kokkos::ALL, Kokkos::ALL);
          from_characteristic(R_i, w_i, u_cell_i, order_, nvars);
          for (int v = 0; v < nvars; ++v) {
            u_k_(i, CellAverage, v) = avg_i(v);
          }
          limited_cell_(i) = 1;
        } // end if "limit_this_cell"
      }); // par_for i
  conservative_correction(u_k_, U, mesh, vb_);

  // --- Project back onto nodal basis ---
  basis.modal_to_nodal(U, u_k_, vb_);
} // end apply slope limiter

// limited_cell_ accessor
auto WENO::limited() const -> AthelasArray1D<int> { return limited_cell_; }
} // namespace athelas
