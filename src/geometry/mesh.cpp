/**
 * @file mesh.cpp
 * --------------
 *
 * @brief Class for holding the spatial grid.
 *
 * @details This class Mesh holds key pieces of the grid:
 *          - nx
 *          - nnodes
 *          - weights
 *
 *          For a loop over real zones, loop from ilo to ihi (inclusive).
 *          ilo = 1 (one ghost cell)
 *          ihi = nElements_
 */

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <vector>

#include "basic_types.hpp"
#include "geometry/cell_geometry.hpp"
#include "geometry/grid_spacing.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_abstraction.hpp"
#include "kokkos_types.hpp"
#include "loop_layout.hpp"
#include "math/quadrature.hpp"
#include "math/utils.hpp"

namespace athelas {

Mesh::Mesh(const ProblemIn *pin, const grid::CoordinateProvider &provider,
           const std::optional<grid::MeshVariable> variable)
    : nElements_(pin->param()->get<int>("mesh.nx")),
      nNodes_(pin->param()->get<int>("basis.nnodes")), mSize_(nElements_ + 2),
      xL_(pin->param()->get<double>("mesh.xl")),
      xR_(pin->param()->get<double>("mesh.xr")),
      geometry_(pin->param()->get<std::string>("mesh.geometry")),
      nodes_("Nodes", nNodes_), weights_("weights_", nNodes_),
      centers_("Centers", mSize_), widths_("widths_", mSize_),
      x_l_("Left Interface", mSize_ + 1), mass_("Cell mass_", mSize_),
      dm_deta_("Reference mass density", mSize_, nNodes_),
      mass_r_("Enclosed mass", mSize_, nNodes_ + 2),
      center_of_mass_("Center of mass_", mSize_),
      sqrt_gm_("Sqrt Gamma", mSize_, nNodes_ + 2),
      integration_matrix_("Integration matrix", nNodes_, nNodes_),
      grid_("Mesh", mSize_, nNodes_ + 2),
      node_placement_high_order_("Node placement high order", mSize_),
      cell_map_("Cell map", mSize_) {
  spherical_ = geometry_ == "spherical";
  std::vector<double> tmp_nodes(nNodes_);
  std::vector<double> tmp_weights(nNodes_);

  for (int q = 0; q < nNodes_; q++) {
    tmp_nodes[q] = 0.0;
    tmp_weights[q] = 0.0;
  }

  math::quadrature::lg_quadrature(nNodes_, tmp_nodes, tmp_weights);

  // TODO(astrobarker): use host copies for this.
  for (int q = 0; q < nNodes_; q++) {
    nodes_(q) = tmp_nodes[q];
    weights_(q) = tmp_weights[q];
  }

  spacing_type_ = grid::spacing_type_from_string(
      pin->param()->get<std::string>("mesh.type"));
  grid_variable_ = variable.value_or(grid::mesh_variable_from_string(
      pin->param()->get<std::string>("mesh.variable")));

  // Maybe only pull when using a tanh mesh?
  tanh_params_ = {.inner = pin->param()->get<double>("mesh.tanh.inner"),
                  .outer = pin->param()->get<double>("mesh.tanh.outer")};

  build_integration_matrix();
  // The provider is needed only to place the faces, so it is not stored.
  create_grid(pin, provider);
}

// Return given quadrature node
auto Mesh::get_nodes(int nN) const -> double { return nodes_(nN); }

// Accessor for xL
auto Mesh::get_x_l() const noexcept -> double { return xL_; }

// Accessor for xR
auto Mesh::get_x_r() const noexcept -> double { return xR_; }

// Return nNodes_
KOKKOS_FUNCTION
auto Mesh::n_nodes() const noexcept -> int { return nNodes_; }

// Return nElements_
KOKKOS_FUNCTION
auto Mesh::n_elements() const noexcept -> int { return nElements_; }

// Return first physical zone
KOKKOS_FUNCTION
auto Mesh::get_ilo() noexcept -> int { return 1; }

// Return last physical zone
KOKKOS_FUNCTION
auto Mesh::get_ihi() const noexcept -> int { return nElements_; }

// Return true if in spherical symmetry
KOKKOS_FUNCTION
auto Mesh::do_geometry() const noexcept -> bool {
  return geometry_ == "spherical";
}

/**
 * @brief Create the mesh
 */
void Mesh::create_grid(const ProblemIn *pin,
                       const grid::CoordinateProvider &provider) {

  // For largely historic reasons, the Uniform and Logarithmic meshes have
  // bespoke builders.
  if (grid_variable_ == grid::MeshVariable::Radius) {
    if (spacing_type_ == grid::SpacingType::Uniform) {
      create_uniform_grid();
      return;
    }
    if (spacing_type_ == grid::SpacingType::Logarithmic) {
      // Need to be careful of coordinates with log grid!
      if (xL_ < 0.0 || xR_ < 0.0) {
        throw_athelas_error("Negative coordinates are not supported with "
                            "logarithmic gridding!");
      }
      if (xL_ == 0.0) {
        // We cannot have a boundary at 0 with a log grid. We replace the inner
        // boundary arbitrarily with 1.0e-4 * xR and warn the user to perhaps
        // consider setting a better inner boundary.
        const double new_xl = 1.0e-4 * xR_;
        std::stringstream ss;
        ss << std::scientific << std::setprecision(3) << new_xl;
        athelas_warning("Logarithmic grid requested with XL = 0.0. This does "
                        "not work. Setting xL = 10^-4 * xR = " +
                        ss.str() + ".");
        auto &xl_param = pin->param()->get_mutable_ref<double>("mesh.xl");
        xl_param = new_xl;
        xL_ = new_xl;
      }
      create_log_grid();
      return;
    }
  }

  // Generic mesh construction
  create_graded_grid(provider);
}

/**
 * @brief Place faces in the chosen mesh variable, then map them to radius.
 *
 * The mesh variable v is a monotone function of position r(v), so the game is
 * to subdivide [v_min, v_max] with the chosen spacing type and invert v(r).
 */
void Mesh::create_graded_grid(const grid::CoordinateProvider &provider) {
  auto widths_h = Kokkos::create_mirror_view(widths_);
  auto centers_h = Kokkos::create_mirror_view(centers_);
  auto x_l_h = Kokkos::create_mirror_view(x_l_);

  // We must play a game -- a mesh is built before any problem generator
  // has run (the basis needs it). We note the mesh as provisional.
  // A problem generator may install a coordinate provider to rebuild
  // the mesh in another monotone variable.
  bool in_radius = grid_variable_ == grid::MeshVariable::Radius;
  if (!in_radius && provider.empty()) {
    in_radius = true;
    provisional_ = true;
  } else {
    provisional_ = false;
  }

  const double v_min = in_radius ? xL_ : provider.value_at_radius(xL_);
  const double v_max = in_radius ? xR_ : provider.value_at_radius(xR_);

  std::vector<double> edges;
  grid::fill_edges(spacing_type_, v_min, v_max, nElements_, tanh_params_,
                   edges);

  for (size_t i = 0; i < edges.size(); ++i) {
    x_l_h(static_cast<int>(i)) =
        in_radius ? edges[i] : provider.radius_at_value(edges[i]);
  }

  if (!in_radius) {
    // Ghost faces must be extrapolated in radius, not mapped through the
    // provider.
    const int n = nElements_;
    x_l_h(0) = x_l_h(1) - (x_l_h(2) - x_l_h(1));
    if (!(x_l_h(0) > 0.0) && do_geometry() && x_l_h(1) > 0.0) {
      // An inner boundary away from the origin needs a positive ghost
      // radius; a wide first cell can mirror through the origin. A boundary
      // at the origin keeps the mirrored ghost, as on the uniform grid.
      x_l_h(0) = 0.5 * x_l_h(1);
    }
    x_l_h(n + 2) = x_l_h(n + 1) + (x_l_h(n + 1) - x_l_h(n));
  }

  finalize_from_edges(x_l_h, widths_h, centers_h, "graded");
}

void Mesh::copy_from(const Mesh &other) {
  spacing_type_ = other.spacing_type_;
  grid_variable_ = other.grid_variable_;
  tanh_params_ = other.tanh_params_;
  provisional_ = other.provisional_;
  nElements_ = other.nElements_;
  nNodes_ = other.nNodes_;
  mSize_ = other.mSize_;
  xL_ = other.xL_;
  xR_ = other.xR_;
  geometry_ = other.geometry_;
  spherical_ = other.spherical_;

  Kokkos::deep_copy(nodes_, other.nodes_);
  Kokkos::deep_copy(weights_, other.weights_);
  Kokkos::deep_copy(centers_, other.centers_);
  Kokkos::deep_copy(widths_, other.widths_);
  Kokkos::deep_copy(x_l_, other.x_l_);
  Kokkos::deep_copy(mass_, other.mass_);
  Kokkos::deep_copy(dm_deta_, other.dm_deta_);
  Kokkos::deep_copy(mass_r_, other.mass_r_);
  Kokkos::deep_copy(center_of_mass_, other.center_of_mass_);
  Kokkos::deep_copy(sqrt_gm_, other.sqrt_gm_);
  Kokkos::deep_copy(integration_matrix_, other.integration_matrix_);
  Kokkos::deep_copy(grid_, other.grid_);
  Kokkos::deep_copy(node_placement_high_order_,
                    other.node_placement_high_order_);
  Kokkos::deep_copy(cell_map_, other.cell_map_);
}

void Mesh::set_cell_map(const int start, const int end, const CellMap map) {
  const int ilo = get_ilo();
  const int ihi = get_ihi();
  athelas_requires(ilo <= start && start <= end && end <= ihi,
                   "Mesh::set_cell_map: the range must be interior cells.");
  const auto range = Kokkos::make_pair(start, end + 1);
  Kokkos::deep_copy(Kokkos::subview(cell_map_, range), static_cast<int>(map));

  // The volume-map nodes are not affine in r, so the operators must use the
  // mapped Jacobian from dm_deta, as they do after reconstruct_mesh.
  Kokkos::deep_copy(Kokkos::subview(node_placement_high_order_, range),
                    map == CellMap::Volume ? 1 : 0);
  place_nodes(start, end);
}

auto Mesh::cell_map() const -> AthelasArray1D<int> { return cell_map_; }

void Mesh::place_nodes(const int start, const int end) {
  const int nNodes = nNodes_;
  const bool spherical = spherical_;
  auto nodes = nodes_;
  auto x_l = x_l_;
  auto sqrt_gm = sqrt_gm_;
  auto grid = grid_;
  auto cell_map = cell_map_;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: Place nodes", DevExecSpace(), start,
      end, KOKKOS_LAMBDA(const int i) {
        const bool volume_map =
            spherical && cell_map(i) == static_cast<int>(CellMap::Volume);
        grid(i, 0) = x_l(i);
        sqrt_gm(i, 0) = geometry::sqrt_gm(x_l(i), spherical);
        for (int q = 1; q < nNodes + 1; q++) {
          grid(i, q) = geometry::node_coordinate(x_l(i), x_l(i + 1),
                                                 nodes(q - 1), volume_map);
          sqrt_gm(i, q) = geometry::sqrt_gm(grid(i, q), spherical);
        }
        grid(i, nNodes + 1) = x_l(i + 1);
        sqrt_gm(i, nNodes + 1) = geometry::sqrt_gm(x_l(i + 1), spherical);
      });
}

/**
 * @brief Build the reference integration matrix
 *   I(i, q) = \int_{-1/2}^{eta_i} L_q(eta) deta,
 * where L_q is the q-th Lagrange polynomial on the reference element
 * [-1/2, 1/2]. Writing L_q in monomial form, L_q = (sum_k c_k eta^k) / denom,
 * each entry is integrated analytically term by term:
 *   I(i, q) = sum_k (c_k / denom) (eta_i^{k+1} - (-1/2)^{k+1}) / (k + 1).
 * Contracting a field's nodal values against row i gives its partial integral
 * up to node i:
 *   \int_{-1/2}^{eta_i} f_h deta = sum_q I(i, q) f_q.
 * Used to place interior nodes from cumulative mass/volume integrals in
 * reconstruct_mesh and compute_mass_r.
 * NOTE: Conceptually this belongs to the basis but is only used for the Mesh.
 **/
void Mesh::build_integration_matrix() {
  auto nodes_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), nodes_);
  auto integration_matrix_h = Kokkos::create_mirror_view(integration_matrix_);

  for (int q = 0; q < nNodes_; ++q) {
    std::vector<double> coeffs(1, 1.0);
    double denom = 1.0;

    for (int m = 0; m < nNodes_; ++m) {
      if (m == q) {
        continue;
      }

      std::vector<double> next(coeffs.size() + 1, 0.0);
      for (std::size_t k = 0; k < coeffs.size(); ++k) {
        next[k] -= nodes_h(m) * coeffs[k];
        next[k + 1] += coeffs[k];
      }
      coeffs = next;
      denom *= nodes_h(q) - nodes_h(m);
    }

    for (int i = 0; i < nNodes_; ++i) {
      double integral = 0.0;
      const double eta = nodes_h(i);
      for (std::size_t k = 0; k < coeffs.size(); ++k) {
        const auto power = static_cast<double>(k + 1);
        integral += (coeffs[k] / denom) *
                    (std::pow(eta, power) - std::pow(-0.5, power)) / power;
      }
      integration_matrix_h(i, q) = integral;
    }
  }

  Kokkos::deep_copy(integration_matrix_, integration_matrix_h);
}

/**
 * @brief Shared tail of every grid generator.
 *
 * @param x_l_h    host face positions, indices ilo-1 .. ihi+2 already filled
 * @param widths_h host scratch, overwritten
 * @param centers_h host scratch, overwritten
 * @param what     name used in the error message if the faces are invalid
 */
void Mesh::finalize_from_edges(HostArray1D<double> x_l_h,
                               HostArray1D<double> widths_h,
                               HostArray1D<double> centers_h,
                               const std::string &what) {
  const int ilo = 1;
  const int ihi = nElements_;

  for (int i = ilo - 1; i <= ihi + 1; i++) {
    if (!std::isfinite(x_l_h(i)) || !std::isfinite(x_l_h(i + 1)) ||
        x_l_h(i + 1) <= x_l_h(i)) {
      throw_athelas_error("Invalid " + what + " grid construction!");
    }
    widths_h(i) = x_l_h(i + 1) - x_l_h(i);
    centers_h(i) = 0.5 * (x_l_h(i) + x_l_h(i + 1));
  }

  // copy back to device mirrors
  Kokkos::deep_copy(widths_, widths_h);
  Kokkos::deep_copy(centers_, centers_h);
  Kokkos::deep_copy(x_l_, x_l_h);

  place_nodes(ilo - 1, ihi + 1);
}

/**
 * @brief uniform mesh
 */
void Mesh::create_uniform_grid() {
  auto widths_h = Kokkos::create_mirror_view(widths_);
  auto centers_h = Kokkos::create_mirror_view(centers_);
  auto x_l_h = Kokkos::create_mirror_view(x_l_);

  std::vector<double> edges;
  grid::fill_edges(grid::SpacingType::Uniform, xL_, xR_, nElements_, {}, edges);
  for (size_t i = 0; i < edges.size(); ++i) {
    x_l_h(static_cast<int>(i)) = edges[i];
  }

  finalize_from_edges(x_l_h, widths_h, centers_h, "uniform");
}

/**
 * @brief logarithmic radial mesh generation
 *
 * Sets up logarithmically spaced cell edges and derives centers/widths from
 * those edges.
 */
void Mesh::create_log_grid() {
  auto widths_h = Kokkos::create_mirror_view(widths_);
  auto centers_h = Kokkos::create_mirror_view(centers_);
  auto x_l_h = Kokkos::create_mirror_view(x_l_);

  std::vector<double> edges;
  grid::fill_edges(grid::SpacingType::Logarithmic, xL_, xR_, nElements_, {},
                   edges);
  for (size_t i = 0; i < edges.size(); ++i) {
    x_l_h(static_cast<int>(i)) = edges[i];
  }

  finalize_from_edges(x_l_h, widths_h, centers_h, "logarithmic");
}

/**
 * Compute the fixed reference mass measure from the initial geometry and
 * density: dm/deta = rho dX/deta at each node, with X the volume coordinate.
 * The cell map sets dX/deta: r_q^2 (r_R - r_L) for CellMap::Radius, and the
 * constant X_R - X_L for CellMap::Volume.
 *
 * NOTE: dm_deta_ (and mass_r_ in compute_mass_r) are computed once at init and
 * are assumed time-invariant thereafter -- reconstruct_mesh never recomputes
 * them. The gravity energy source and the -G M / r potential-energy diagnostic
 * both rely on this: their exact semi-discrete cancellation holds only because
 * mu_q and M_q are frozen. Do not call these mid-evolution.
 **/
KOKKOS_FUNCTION
void Mesh::compute_mass_measure(AthelasArray3D<double> evolved) {
  const int nNodes = nNodes_;
  const bool spherical = spherical_;
  auto weights = weights_;
  auto widths = widths_;
  auto x_l = x_l_;
  auto mass = mass_;
  auto dm_deta = dm_deta_;
  auto sqrt_gm = sqrt_gm_;
  auto cell_map = cell_map_;
  const int ilo = get_ilo();
  const int ihi = get_ihi();
  constexpr int idx_tau = 0;

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: Compute mass", DevExecSpace(), ilo,
      ihi, KOKKOS_LAMBDA(const int i) {
        const bool volume_map =
            cell_map(i) == static_cast<int>(CellMap::Volume);
        const double dX_cell =
            geometry::coordinate_volume(x_l(i + 1), spherical) -
            geometry::coordinate_volume(x_l(i), spherical);
        double cell_mass = 0.0;
        for (int q = 0; q < nNodes; q++) {
          const double rho = 1.0 / evolved(i, q, idx_tau);
          dm_deta(i, q) =
              volume_map ? rho * dX_cell : sqrt_gm(i, q + 1) * rho * widths(i);
          cell_mass += weights(q) * dm_deta(i, q);
        }
        mass(i) = cell_mass;
        // if (do_geometry()) {
        //   mass(i) *= constants::FOURPI;
        // }
      });

  // Guard cells
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: Compute mass (ghosts)",
      DevExecSpace(), 0, ilo - 1, KOKKOS_LAMBDA(const int i) {
        mass(ilo - 1 - i) = mass(ilo + i);
        mass(ihi + 1 + i) = mass(ihi - i);
        for (int q = 0; q < nNodes; q++) {
          dm_deta(ilo - 1 - i, q) = dm_deta(ilo + i, q);
          dm_deta(ihi + 1 + i, q) = dm_deta(ihi - i, q);
        }
      });
}

/**
 * @brief Compute enclosed mass at the interfaces and nodes.
 *
 * Interface masses are a cross-cell prefix sum of the cell masses; interior
 * nodes use the cumulative reference-mass partial integral, with a whole-cell
 * linear fallback when the high-order partials are non-monotone.
 **/
KOKKOS_FUNCTION
void Mesh::compute_mass_r(AthelasArray3D<double> /*evolved*/) {
  const int nNodes = nNodes_;
  const bool spherical = spherical_;
  auto nodes = nodes_;
  auto weights = weights_;
  auto dm_deta = dm_deta_;
  auto mass_r = mass_r_;
  auto integration_matrix = integration_matrix_;
  auto grid = grid_;
  const int ilo = get_ilo();
  const int ihi = get_ihi();

  const double geom_fac = (do_geometry()) ? 4.0 * constants::PI : 1.0;

  athelas::par_scan(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: enclosed mass faces", DevExecSpace(),
      ilo, ihi,
      KOKKOS_LAMBDA(const int i, double &partial_sum, const bool is_final) {
        double dm_cell = 0.0;
        for (int q = 0; q < nNodes; ++q) {
          dm_cell += weights(q) * dm_deta(i, q);
        }

        if (is_final) {
          mass_r(i, 0) = geom_fac * partial_sum;
        }
        partial_sum += dm_cell;
        if (is_final) {
          mass_r(i, nNodes + 1) = geom_fac * partial_sum;
        }
      });

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: enclosed mass nodes", DevExecSpace(),
      ilo, ihi, KOKKOS_LAMBDA(const int i) {
        const double mass_left = mass_r(i, 0);
        const double mass_right = mass_r(i, nNodes + 1);

        Kokkos::Array<double, MAX_ORDER> dm;
        for (int p = 0; p < nNodes; ++p) {
          dm[p] = dm_deta(i, p);
        }

        // High-order enclosed mass at each node from the cumulative partial
        // integral. Accept the whole cell only if the partials are monotone
        // (increasing, within the face masses); otherwise fall back to the
        // linear volume-fraction interpolation for the whole cell.
        Kokkos::Array<double, MAX_ORDER> m_node;
        bool monotone = true;
        double m_prev = mass_left;
        for (int q = 0; q < nNodes; ++q) {
          double partial_mass = 0.0;
          for (int p = 0; p < nNodes; ++p) {
            partial_mass += integration_matrix(q, p) * dm[p];
          }
          m_node[q] = mass_left + geom_fac * partial_mass;
          if (m_node[q] <= m_prev || m_node[q] >= mass_right) {
            monotone = false;
          }
          m_prev = m_node[q];
        }

        if (monotone) {
          for (int q = 0; q < nNodes; ++q) {
            mass_r(i, q + 1) = m_node[q];
          }
        } else {
          const double x_left =
              geometry::coordinate_volume(grid(i, 0), spherical);
          const double dx =
              geometry::coordinate_volume(grid(i, nNodes + 1), spherical) -
              x_left;
          for (int q = 0; q < nNodes; ++q) {
            const double x_node =
                geometry::coordinate_volume(grid(i, q + 1), spherical);
            const double theta_raw =
                (dx > 0.0) ? (x_node - x_left) / dx : (nodes(q) + 0.5);
            mass_r(i, q + 1) = mass_left + std::clamp(theta_raw, 0.0, 1.0) *
                                               (mass_right - mass_left);
          }
        }
      });

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: enclosed mass ghosts", DevExecSpace(),
      0, ilo - 1, KOKKOS_LAMBDA(const int i) {
        for (int q = 0; q < nNodes + 2; ++q) {
          mass_r(ilo - 1 - i, q) = mass_r(ilo + i, q);
          mass_r(ihi + 1 + i, q) = mass_r(ihi - i, q);
        }
      });
}

KOKKOS_FUNCTION
auto Mesh::enclosed_mass(const int ix, const int q) const noexcept -> double {
  return mass_r_(ix, q);
}

void Mesh::offset_enclosed_mass(const double mass) {
  const int nNodes = nNodes_;
  auto mass_r = mass_r_;
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: Offset enclosed mass", DevExecSpace(),
      get_ilo(), get_ihi(), KOKKOS_LAMBDA(const int i) {
        for (int q = 0; q < nNodes + 2; ++q) {
          mass_r(i, q) += mass;
        }
      });
}

/**
 * Compute cell centers of masses reference coordinates
 **/
KOKKOS_FUNCTION
void Mesh::compute_center_of_mass(AthelasArray3D<double> /*evolved*/) {
  const int nNodes = nNodes_;
  auto nodes = nodes_;
  auto weights = weights_;
  auto mass = mass_;
  auto dm_deta = dm_deta_;
  auto center_of_mass = center_of_mass_;
  const int ilo = get_ilo();
  const int ihi = get_ihi();

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: center of mass", DevExecSpace(), ilo,
      ihi, KOKKOS_LAMBDA(const int i) {
        double com = 0.0;

        for (int q = 0; q < nNodes; q++) {
          com += nodes(q) * weights(q) * dm_deta(i, q);
        }

        center_of_mass(i) = com / mass(i);
      });

  // Guard cells
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: center of mass (ghosts))",
      DevExecSpace(), 0, ilo - 1, KOKKOS_LAMBDA(const int i) {
        center_of_mass(ilo - 1 - i) = center_of_mass(ilo + i);
        center_of_mass(ihi + 1 + i) = center_of_mass(ihi - i);
      });
}

// The interior grid is recovered entirely from the cumulative reference-mass
// integral of tau; reconstruction only needs a single fixed point for the
// absolute position. That point is the inner-face radius `x_inner`, which the
// caller advances by the inner interface velocity v*(ilo).
void Mesh::reconstruct_mesh(AthelasArray3D<double> evolved,
                            const double x_inner) {
  const int nNodes = nNodes_;
  const bool spherical = spherical_;
  auto nodes = nodes_;
  auto weights = weights_;
  auto centers = centers_;
  auto widths = widths_;
  auto x_l = x_l_;
  auto dm_deta = dm_deta_;
  auto mass_r = mass_r_;
  auto sqrt_gm = sqrt_gm_;
  auto integration_matrix = integration_matrix_;
  auto grid = grid_;
  auto node_placement_high_order = node_placement_high_order_;
  const int ilo = get_ilo();
  const int ihi = get_ihi();
  constexpr int idx_tau = 0;

  // In the below, "X" is a generalized volume coordinate.
  // X = r or (R^3)/3 for Cartesian and spherical, respectively.
  const double X_inner = geometry::coordinate_volume(x_inner, spherical);

  athelas::par_scan(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: Reconstruct from tau", DevExecSpace(),
      ilo, ihi,
      KOKKOS_LAMBDA(const int i, double &partial_sum, const bool is_final) {
        // Per-node reference-mass increment mu*tau, evaluated once and reused
        // for the cell total (dX) and the within-cell partial integrals below.
        Kokkos::Array<double, MAX_ORDER> mu_tau;
        for (int q = 0; q < nNodes; ++q) {
          mu_tau[q] = dm_deta(i, q) * evolved(i, q, idx_tau);
        }

        double dX = 0.0;
        for (int q = 0; q < nNodes; ++q) {
          dX += weights(q) * mu_tau[q];
        }

        const double X_left = X_inner + partial_sum;
        partial_sum += dX;
        const double X_right = X_inner + partial_sum;

        if (is_final) {
          const double r_left =
              geometry::coordinate_from_volume(X_left, spherical);
          const double r_right =
              geometry::coordinate_from_volume(X_right, spherical);

          x_l(i) = r_left;
          if (i == ihi) {
            x_l(i + 1) = r_right;
          }
          centers(i) = 0.5 * (r_left + r_right);
          widths(i) = r_right - r_left;

          grid(i, 0) = r_left;
          sqrt_gm(i, 0) = geometry::sqrt_gm(r_left, spherical);

          // High-order node placement from the cumulative reference-mass volume
          // integral X_q = X_left + \int_{-1/2}^{eta_q} mu*tau deta. Decide
          // monotonicity for the whole cell first, then commit to a single
          // placement: all high-order if every partial integral is strictly
          // increasing and between the faces, otherwise use the fixed enclosed
          // mass fraction so gravity and reconstruction share the same nodal
          // mass coordinate.
          Kokkos::Array<double, MAX_ORDER> X_node;
          bool monotone = true;
          double X_prev = X_left;
          for (int q = 0; q < nNodes; ++q) {
            double X_q = X_left;
            for (int p = 0; p < nNodes; ++p) {
              X_q += integration_matrix(q, p) * mu_tau[p];
            }
            X_node[q] = X_q;
            if (Kokkos::isnan(X_q) || X_q <= X_prev || X_q >= X_right) {
              monotone = false;
            }
            X_prev = X_q;
          }
          node_placement_high_order(i) = monotone ? 1 : 0;

          const double mass_left = mass_r(i, 0);
          const double mass_width = mass_r(i, nNodes + 1) - mass_left;
          for (int q = 0; q < nNodes; ++q) {
            const double theta_m =
                (mass_width > 0.0)
                    ? std::clamp((mass_r(i, q + 1) - mass_left) / mass_width,
                                 0.0, 1.0)
                    : nodes(q) + 0.5;
            const double X_fallback = X_left + theta_m * (X_right - X_left);
            const double r_q =
                monotone
                    ? geometry::coordinate_from_volume(X_node[q], spherical)
                    : geometry::coordinate_from_volume(X_fallback, spherical);
            grid(i, q + 1) = r_q;
            sqrt_gm(i, q + 1) = geometry::sqrt_gm(r_q, spherical);
          }
          grid(i, nNodes + 1) = r_right;
          sqrt_gm(i, nNodes + 1) = geometry::sqrt_gm(r_right, spherical);
        }
      });

  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Mesh :: Reconstruct ghosts", DevExecSpace(),
      0, 1, KOKKOS_LAMBDA(const int side) {
        const int i = (side == 0) ? ilo - 1 : ihi + 1;
        const int interior = (side == 0) ? ilo : ihi;
        const double dr = widths(interior);

        if (side == 0) {
          x_l(i) = x_l(ilo) - dr;
          x_l(i + 1) = x_l(ilo);
        } else {
          x_l(i) = x_l(ihi + 1);
          x_l(i + 1) = x_l(ihi + 1) + dr;
        }

        centers(i) = 0.5 * (x_l(i) + x_l(i + 1));
        widths(i) = x_l(i + 1) - x_l(i);
        grid(i, 0) = x_l(i);
        sqrt_gm(i, 0) = geometry::sqrt_gm(grid(i, 0), spherical);
        for (int q = 1; q <= nNodes; ++q) {
          grid(i, q) = geometry::node_coordinate(x_l(i), x_l(i + 1),
                                                 nodes(q - 1), false);
          sqrt_gm(i, q) = geometry::sqrt_gm(grid(i, q), spherical);
        }
        grid(i, nNodes + 1) = x_l(i + 1);
        sqrt_gm(i, nNodes + 1) =
            geometry::sqrt_gm(grid(i, nNodes + 1), spherical);
        // Ghost interior nodes are placed affinely (node_coordinate; ghosts
        // always use the radius map), i.e. the fallback style. Gravity never
        // sources ghosts, but keep the flag consistent.
        node_placement_high_order(i) = 0;
      });
}

// Access by (element, node)
KOKKOS_FUNCTION
auto Mesh::operator()(int i, int j) -> double & { return grid_(i, j); }

KOKKOS_FUNCTION
auto Mesh::operator()(int i, int j) const -> double { return grid_(i, j); }

[[nodiscard]] auto Mesh::widths() const -> AthelasArray1D<double> {
  return widths_;
}
[[nodiscard]] auto Mesh::weights() const -> AthelasArray1D<double> {
  return weights_;
}
[[nodiscard]] auto Mesh::nodes() const -> AthelasArray1D<double> {
  return nodes_;
}
[[nodiscard]] auto Mesh::x_l() const -> AthelasArray1D<double> { return x_l_; }
[[nodiscard]] auto Mesh::mass() const -> AthelasArray1D<double> {
  return mass_;
}
[[nodiscard]] auto Mesh::dm_deta() const -> AthelasArray2D<double> {
  return dm_deta_;
}
[[nodiscard]] auto Mesh::enclosed_mass() const -> AthelasArray2D<double> {
  return mass_r_;
}
[[nodiscard]] auto Mesh::centers() const -> AthelasArray1D<double> {
  return centers_;
}
[[nodiscard]] auto Mesh::centers() -> AthelasArray1D<double> {
  return centers_;
}
[[nodiscard]] auto Mesh::nodal_grid() -> AthelasArray2D<double> {
  return grid_;
}
[[nodiscard]] auto Mesh::nodal_grid() const -> AthelasArray2D<double> {
  return grid_;
}
[[nodiscard]] auto Mesh::sqrt_gm() const -> AthelasArray2D<double> {
  return sqrt_gm_;
}
[[nodiscard]] auto Mesh::integration_matrix() const -> AthelasArray2D<double> {
  return integration_matrix_;
}
[[nodiscard]] auto Mesh::node_placement_high_order() const
    -> AthelasArray1D<int> {
  return node_placement_high_order_;
}

} // namespace athelas
