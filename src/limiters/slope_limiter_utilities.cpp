#include <algorithm> // std::min, std::max
#include <cmath>
#include <string>

#include "basic_types.hpp"
#include "basis/polynomial_basis.hpp"
#include "composition/compdata.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "limiters/slope_limiter.hpp"
#include "limiters/slope_limiter_utilities.hpp"
#include "loop_layout.hpp"

namespace athelas {

/**
 * Build the configured slope limiter for the variables vb.
 */
auto initialize_slope_limiter(const Mesh *mesh, const ProblemIn *pin,
                              IndexRange vb,
                              const Kokkos::Array<bool, 2> &two_sided,
                              const Kokkos::Array<bool, 2> &mirror)
    -> SlopeLimiter {
  const auto *const params = pin->param();
  const int order = params->get<int>("basis.nnodes");
  const bool characteristic = params->get<bool>("limiter.slope.characteristic");
  const bool tci_enabled =
      params->get<bool>("limiter.slope.troubled_cell.enabled");
  const auto tci_threshold =
      params->get<double>("limiter.slope.troubled_cell.threshold");

  // ProblemIn has validated the method name.
  const auto method = params->get<std::string>("limiter.slope.method");
  if (method == "minmod") {
    return TVDMinmod(true, mesh, vb, order,
                     params->get<double>("limiter.slope.minmod.b_tvd"),
                     params->get<double>("limiter.slope.minmod.m_tvb"),
                     characteristic, tci_enabled, tci_threshold, two_sided);
  }

  if (method == "moment") {
    return MomentLimiter(true, mesh, vb, order,
                         params->get<double>("limiter.slope.moment.b_tvd"),
                         params->get<double>("limiter.slope.moment.m_tvb"),
                         characteristic, tci_enabled, tci_threshold, two_sided,
                         mirror);
  }

  return WENO(true, mesh, vb, order,
              params->get<double>("limiter.slope.weno.gamma_i"),
              params->get<double>("limiter.slope.weno.gamma_l"),
              params->get<double>("limiter.slope.weno.gamma_r"),
              params->get<double>("limiter.slope.weno.exponent"),
              characteristic, tci_enabled, tci_threshold, two_sided);
}

void conservative_correction(AthelasArray3D<double> u_k,
                             AthelasArray3D<double> evolved, const Mesh &mesh,
                             const IndexRange &vb) {
  auto nodes = mesh.nodes();
  auto weights = mesh.weights();
  auto dm_deta = mesh.dm_deta();

  const int nq = static_cast<int>(nodes.size());
  const int order = nq;
  const IndexRange ib(mesh.domain<Domain::Interior>());
  athelas::par_for(
      DEFAULT_LOOP_PATTERN, "SlopeLimiter :: Conservative Correction",
      DevExecSpace(), ib.s, ib.e, vb.s, vb.e,
      KOKKOS_LAMBDA(const int i, const int v) {
        // u_k is laid out 0-based over the limiter's variable subset, matching
        // nodal_to_modal/modal_to_nodal; evolved is the full state, so offset
        // the modal index by vb.s.
        const int uk = v - vb.s;
        double corr = 0.0;
        for (int k = 1; k < order; ++k) {
          for (int q = 0; q < nq; ++q) {
            const double dm = weights(q) * dm_deta(i, q);
            corr += basis::legendre(k, 2.0 * nodes(q)) * u_k(i, k, uk) * dm;
          }
        }

        double mass = 0.0;
        double avg = 0.0;
        for (int q = 0; q < nq; ++q) {
          const double dm = weights(q) * dm_deta(i, q);
          avg += evolved(i, q, v) * dm;
          mass += dm;
        }

        u_k(i, vars::modes::CellAverage, uk) = (avg - corr) / mass;
      });
}

/**
 * Apply the Troubled Cell Indicator of Fu & Shu (2017)
 * to flag cells for limiting
 * Detects smoothness by comparing local cell averages to extrapolated
 * neighbor projections.
 **/
void detect_troubled_cells(AthelasArray3D<double> U, AthelasArray1D<double> D,
                           const Mesh &mesh, const IndexRange &vb) {
  const IndexRange ib(mesh.domain<Domain::Interior>());
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "SlopeLimiter :: TCI :: Zero", DevExecSpace(),
      ib.s, ib.e, KOKKOS_LAMBDA(const int i) { D(i) = 0.0; });

  const auto nodes = mesh.nodes();
  auto widths = mesh.widths();
  auto weights = mesh.weights();
  auto left_faces = mesh.x_l();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "SlopeLimiter :: TCI", DevExecSpace(), ib.s,
      ib.e, KOKKOS_LAMBDA(const int i) {
        for (int v = vb.s; v <= vb.e; ++v) {
          if (v == 1 || v == 4) {
            continue; /* skip momenta */
          }
          D(i) = std::max(D(i), fu_shu_indicator(U, nodes, weights, widths,
                                                 left_faces, v, i, i == ib.s,
                                                 i == ib.e));
        } // loop v;
      }); // par_for i
}

/**
 * Modify polynomials a la
 * H. Zhu et al 2020, simple and high-order
 * compact WENO RKDG slope limiter
 **/
KOKKOS_FUNCTION
void modify_polynomial(AthelasArray3D<double> U,
                       AthelasArray2D<double> modified_polynomial,
                       const double dr, const double dr_m, const double dr_p,
                       const double gamma_i, const double gamma_l,
                       const double gamma_r, const int ix, const int v,
                       const bool no_minus, const bool no_plus) {
  const double Ubar_i = U(ix, vars::modes::CellAverage, v);
  const int order = static_cast<int>(U.extent(1)); // change when we p-refine

  modified_polynomial(0, vars::modes::CellAverage) = Ubar_i;
  modified_polynomial(2, vars::modes::CellAverage) = Ubar_i;

  const double c_i = U(ix, vars::modes::CellAverage, v); // target cell avg
  const double c_p = U(ix + 1, vars::modes::CellAverage, v); // cell i + 1 avg
  const double c_m = U(ix - 1, vars::modes::CellAverage, v); // cell i - 1 avg

  // Form the neighbor slopes. We have to be mindful of the element
  // widths as they are not uniform.
  const auto s =
      neighbor_slopes(c_m, c_i, c_p, dr_m, dr, dr_p, no_minus, no_plus);
  modified_polynomial(0, vars::modes::Slope) = (0.5 * dr) * s.minus;
  modified_polynomial(2, vars::modes::Slope) = (0.5 * dr) * s.plus;

  //  std::println("i s_modpolyL s_modpolyR s_target {} {:.5e} {:.5e} {:.5e}",
  //  ix, modified_polynomial(0, 1), modified_polynomial(2, 1), U(ix, 1, v));

  for (int k = 2; k < order; k++) {
    modified_polynomial(0, k) = 0.0;
    modified_polynomial(2, k) = 0.0;
  }

  //  modified_polynomial(1, 0) = Ubar_i;
  for (int k = 0; k < order; k++) {
    modified_polynomial(1, k) =
        U(ix, k, v) / gamma_i -
        (gamma_l / gamma_i) * modified_polynomial(0, k) -
        (gamma_r / gamma_i) * modified_polynomial(2, k);
  }
}

// WENO smoothness indicator beta
// TODO(astrobarker): pass in views remove accessors
KOKKOS_FUNCTION
auto smoothness_indicator(AthelasArray2D<double> modified_polynomial,
                          const Mesh &mesh, const int poly_idx, const int /*q*/)
    -> double {
  const int num_modes = static_cast<int>(modified_polynomial.extent(1));

  auto dr = mesh.widths();
  auto weights = mesh.weights();
  auto nodes = mesh.nodes();
  auto r = mesh.nodal_grid();

  double beta = 0.0;

  const int poly_order = num_modes - 1; // Assuming k_max-1

  // 1. Loop over derivative orders k = 1 to poly_order
  for (int k = 1; k <= poly_order; ++k) {
    double integral_k = 0.0;

    // 2. Perform quadrature over the reference element [-1, 1]
    // Using 'q' as the node/quadrature index as requested
    for (int q = 0; q < num_modes; ++q) {
      const double xi = nodes(q);
      const double w = weights(q);

      // 3. Sum the k-th derivatives of ALL modes at this quadrature point xi
      double total_dk_dxi = 0.0;
      for (int m = k; m <= poly_order; ++m) {
        total_dk_dxi +=
            modified_polynomial(poly_idx, m) * basis::d_legendre_n3(m, k, xi);
      }

      // Accumulate (d^k u / dxi^k)^2 * weight
      integral_k += w * (total_dk_dxi * total_dk_dxi);
    }

    // 4. Apply the scale-free transformation factor: 2^(2k-1)
    // This accounts for (d/dx = 2/dx * d/dxi) and the (dx)^(2k-1) kernel.
    const double scaling = std::pow(2.0, 2 * k - 1);
    beta += scaling * integral_k;
  }

  return beta;
}

auto non_linear_weight(const double gamma, const double beta, const double tau,
                       const double weno_p, const double eps) -> double {
  // return gamma * (1.0 + std::pow((tau / (eps + beta)), weno_p));
  return gamma / (std::pow(eps + beta, weno_p));
}

// weno-z tau variable
KOKKOS_FUNCTION
auto weno_tau(const double beta_l, const double beta_i, const double beta_r)
    -> double {
  return (std::abs(beta_i - beta_l) + std::abs(beta_i - beta_r)) / 2.0;
  // return (std::abs(beta_l - beta_r) + std::abs(beta_i - beta_l) +
  // std::abs(beta_i - beta_r)) / 3.0;
}

// Build a per-cell, cell-average EOS lambda for the characteristic
// decomposition. Slot 7 is always the cell-average temperature. For ionization
// runs, slots 0--6 are cell averages of the Paczynski composition/ionization
// quantities: {N, ye, ybar, sigma1, sigma2, sigma3, e_ion_corr}.
void fill_cell_average_lambda(AthelasArray2D<double> lambda_cell,
                              const StageData &stage_data, const Mesh &mesh) {
  const auto derived = stage_data.get_field("derived");
  const int idx_tgas = stage_data.var_index("derived", "gas_temperature");

  const auto sqrt_gm = mesh.sqrt_gm();
  const auto weights = mesh.weights();
  const auto widths = mesh.widths();

  const IndexRange ib(mesh.domain<Domain::Interior>());
  const bool ionization_enabled = stage_data.enabled("ionization");
  if (!ionization_enabled) {
    athelas::par_for(
        DEFAULT_FLAT_LOOP_PATTERN, "SlopeLimiter :: fill cell-average lambda",
        DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
          const double dr = widths(i);
          for (int l = 0; l < eos::EOS_LAMBDA_SIZE; ++l) {
            lambda_cell(i, l) = 0.0;
          }
          lambda_cell(i, eos::EOS_LAMBDA_TEMPERATURE) =
              cell_average(derived, sqrt_gm, weights, dr, idx_tgas, i);
        });
    return;
  }

  const auto *const comps = stage_data.comps();
  const auto *const ion = stage_data.ionization_state();

  const auto number_density = comps->number_density();
  const auto free_ye = ion->free_ye();
  const auto ybar = ion->ybar();
  const auto sigma1 = ion->sigma1();
  const auto sigma2 = ion->sigma2();
  const auto sigma3 = ion->sigma3();
  const auto e_ion_corr = ion->e_ion_corr();

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "SlopeLimiter :: fill cell-average lambda",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        const double dr = widths(i);
        lambda_cell(i, eos::paczynski_lambda::number_density) =
            cell_average(number_density, sqrt_gm, weights, dr, i);
        lambda_cell(i, eos::paczynski_lambda::free_ye) =
            cell_average(free_ye, sqrt_gm, weights, dr, i);
        lambda_cell(i, eos::paczynski_lambda::ybar) =
            cell_average(ybar, sqrt_gm, weights, dr, i);
        lambda_cell(i, eos::paczynski_lambda::sigma1) =
            cell_average(sigma1, sqrt_gm, weights, dr, i);
        lambda_cell(i, eos::paczynski_lambda::sigma2) =
            cell_average(sigma2, sqrt_gm, weights, dr, i);
        lambda_cell(i, eos::paczynski_lambda::sigma3) =
            cell_average(sigma3, sqrt_gm, weights, dr, i);
        lambda_cell(i, eos::paczynski_lambda::e_ion_corr) =
            cell_average(e_ion_corr, sqrt_gm, weights, dr, i);
        lambda_cell(i, eos::EOS_LAMBDA_TEMPERATURE) =
            cell_average(derived, sqrt_gm, weights, dr, idx_tgas, i);
      });
}

} // namespace athelas
