#include <algorithm> // std::min, std::max
#include <cmath>
#include <string>

#include "basic_types.hpp"
#include "basis/polynomial_basis.hpp"
#include "composition/compdata.hpp"
#include "geometry/cell_geometry.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "limiters/slope_limiter.hpp"
#include "limiters/slope_limiter_utilities.hpp"
#include "loop_layout.hpp"

namespace athelas {

using geometry::cell_average_mass;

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
              params->get<double>("limiter.slope.weno.jump_scale"),
              characteristic, tci_enabled, tci_threshold, two_sided, mirror);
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

// Build a per-cell, cell-average EOS lambda for the characteristic
// decomposition. Slot 7 is always the cell-average temperature. For ionization
// runs, slots 0--6 are cell averages of the Paczynski composition/ionization
// quantities: {N, ye, ybar, sigma1, sigma2, sigma3, e_ion_corr}.
void fill_cell_average_lambda(AthelasArray2D<double> lambda_cell,
                              const StageData &stage_data, const Mesh &mesh) {
  const auto derived = stage_data.get_field("derived");
  const int idx_tgas = stage_data.var_index("derived", "gas_temperature");

  const auto dm_deta = mesh.dm_deta();
  const auto weights = mesh.weights();

  const IndexRange ib(mesh.domain<Domain::Interior>());
  const bool ionization_enabled = stage_data.enabled("ionization");
  if (!ionization_enabled) {
    athelas::par_for(
        DEFAULT_FLAT_LOOP_PATTERN, "SlopeLimiter :: fill cell-average lambda",
        DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
          for (int l = 0; l < eos::EOS_LAMBDA_SIZE; ++l) {
            lambda_cell(i, l) = 0.0;
          }
          lambda_cell(i, eos::EOS_LAMBDA_TEMPERATURE) =
              cell_average_mass(derived, dm_deta, weights, idx_tgas, i);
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
        lambda_cell(i, eos::paczynski_lambda::number_density) =
            cell_average_mass(number_density, dm_deta, weights, i);
        lambda_cell(i, eos::paczynski_lambda::free_ye) =
            cell_average_mass(free_ye, dm_deta, weights, i);
        lambda_cell(i, eos::paczynski_lambda::ybar) =
            cell_average_mass(ybar, dm_deta, weights, i);
        lambda_cell(i, eos::paczynski_lambda::sigma1) =
            cell_average_mass(sigma1, dm_deta, weights, i);
        lambda_cell(i, eos::paczynski_lambda::sigma2) =
            cell_average_mass(sigma2, dm_deta, weights, i);
        lambda_cell(i, eos::paczynski_lambda::sigma3) =
            cell_average_mass(sigma3, dm_deta, weights, i);
        lambda_cell(i, eos::paczynski_lambda::e_ion_corr) =
            cell_average_mass(e_ion_corr, dm_deta, weights, i);
        lambda_cell(i, eos::EOS_LAMBDA_TEMPERATURE) =
            cell_average_mass(derived, dm_deta, weights, idx_tgas, i);
      });
}

} // namespace athelas
