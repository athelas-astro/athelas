#pragma once

#include <optional>
#include <string>
#include <utility>

#include "Kokkos_Macros.hpp"
#include "basic_types.hpp"
#include "geometry/coordinate_provider.hpp"
#include "geometry/grid_spacing.hpp"
#include "kokkos_types.hpp"
#include "pgen/problem_in.hpp"

namespace athelas {

enum class Geometry { Planar, Spherical };

enum class Domain { Interior, Entire };

/**
 * @brief The initial map from the reference coordinate eta to radius in a cell.
 *
 * Radius: r is affine in eta. A field linear in r is
 * exact in the basis, and the node masses grow as r_q^2 rho_q.
 * Volume: X = r^3 / 3 is affine in eta. At uniform density every node has the
 * same mass per quadrature weight, but a field linear in r is only
 * approximated. In planar geometry the two maps are the same.
 *
 * The map is used only to place the initial nodes and to set dm_deta.
 */
enum class CellMap : int { Radius = 0, Volume = 1 };

class Mesh {
 public:
  // `provider` supplies the monotone map v(r) when mesh.variable is not
  // "radius". It must be installed at construction because the constructor
  // builds the grid. A problem generator that can supply one rebuilds the mesh.
  // `variable` replaces mesh.variable: a problem generator that defines its
  // own grid passes grid::MeshVariable::Problem.
  explicit Mesh(const ProblemIn *pin,
                const grid::CoordinateProvider &provider = {},
                std::optional<grid::MeshVariable> variable = std::nullopt);
  Mesh() = default;

  [[nodiscard]] auto get_nodes(int nN) const -> double;
  [[nodiscard]] auto get_x_l() const noexcept -> double;
  [[nodiscard]] auto get_x_r() const noexcept -> double;

  [[nodiscard]] auto do_geometry() const noexcept -> bool;

  // True when mesh.variable asked for something other than radius but no
  // problem generator supplied the map, so the faces are still in radius.
  [[nodiscard]] auto grid_is_provisional() const noexcept -> bool {
    return provisional_;
  }
  void mark_grid_restored() noexcept { provisional_ = false; }

  [[nodiscard]] static auto get_ilo() noexcept -> int;
  [[nodiscard]] auto get_ihi() const noexcept -> int;
  [[nodiscard]] auto n_nodes() const noexcept -> int;
  [[nodiscard]] auto n_elements() const noexcept -> int;

  void create_grid(const ProblemIn *pin,
                   const grid::CoordinateProvider &provider);
  void create_uniform_grid();
  void create_log_grid();
  // General path: faces placed by `spacing_type_` in `grid_variable_`, then
  // mapped back to radius through `provider`.
  void create_graded_grid(const grid::CoordinateProvider &provider);

  // Shared by every mesh generator
  void finalize_from_edges(HostArray1D<double> x_l_h,
                           HostArray1D<double> widths_h,
                           HostArray1D<double> centers_h,
                           const std::string &what);

  // Set the initial map of the interior cells start .. end and place
  // their nodes again. Ghost cells always use the radius map. Call before the
  // state is set, at initialization only.
  void set_cell_map(int start, int end, CellMap map);
  [[nodiscard]] auto cell_map() const -> AthelasArray1D<int>;

  void copy_from(const Mesh &other);
  void reconstruct_mesh(AthelasArray3D<double> evolved, double x_inner);
  void compute_mass_measure(AthelasArray3D<double> evolved);
  void compute_mass_r(AthelasArray3D<double> evolved);
  [[nodiscard]] auto enclosed_mass(int ix, int iN) const noexcept -> double;
  // Add a mass interior to the domain (for example the mass removed by a mass
  // cut) to the enclosed mass of every interior face and node.
  void offset_enclosed_mass(double mass);
  void compute_center_of_mass(AthelasArray3D<double> evolved);

  [[nodiscard]] auto x_l() const -> AthelasArray1D<double>;
  [[nodiscard]] auto widths() const -> AthelasArray1D<double>;
  [[nodiscard]] auto weights() const -> AthelasArray1D<double>;
  [[nodiscard]] auto nodes() const -> AthelasArray1D<double>;
  [[nodiscard]] auto mass() const -> AthelasArray1D<double>;
  [[nodiscard]] auto dm_deta() const -> AthelasArray2D<double>;
  [[nodiscard]] auto enclosed_mass() const -> AthelasArray2D<double>;
  [[nodiscard]] auto centers() const -> AthelasArray1D<double>;
  [[nodiscard]] auto centers() -> AthelasArray1D<double>;
  [[nodiscard]] auto nodal_grid() -> AthelasArray2D<double>;
  [[nodiscard]] auto nodal_grid() const -> AthelasArray2D<double>;
  [[nodiscard]] auto sqrt_gm() const -> AthelasArray2D<double>;
  // Per-cell flag recorded by reconstruct_mesh: 1 if the interior nodes were
  // placed by the high-order (monotone) cumulative-volume integral, 0 if the
  // fixed clamped mass-fraction fallback was used.
  [[nodiscard]] auto node_placement_high_order() const -> AthelasArray1D<int>;
  // I(i, q): the integral of Lagrange polynomial q from the left face to
  // node i.
  [[nodiscard]] auto integration_matrix() const -> AthelasArray2D<double>;

  // domain
  template <Domain D>
  [[nodiscard]] auto domain() const noexcept -> std::pair<int, int> {
    if constexpr (D == Domain::Interior) {
      return {1, nElements_};
    } else if constexpr (D == Domain::Entire) {
      return {0, nElements_ + 1};
    }
  }

  template <Domain D>
  [[nodiscard]] auto nodal_domain() const noexcept -> std::pair<int, int> {
    if constexpr (D == Domain::Interior) {
      return {1, nNodes_};
    } else if constexpr (D == Domain::Entire) {
      return {0, nNodes_ + 1};
    }
  }

  KOKKOS_FUNCTION
  auto operator()(int i, int j) -> double &;
  KOKKOS_FUNCTION
  auto operator()(int i, int j) const -> double;

 private:
  int nElements_;
  int nNodes_;
  int mSize_;

  double xL_;
  double xR_;

  std::string geometry_;
  bool spherical_ = false;

  grid::SpacingType spacing_type_ = grid::SpacingType::Uniform;
  grid::MeshVariable grid_variable_ = grid::MeshVariable::Radius;
  grid::TanhParams tanh_params_{};
  // Set when a non-radius variable was requested but no coordinate
  // provider was available, so the grid was built in radius instead.
  bool provisional_ = false;

  AthelasArray1D<double> nodes_;
  AthelasArray1D<double> weights_;

  AthelasArray1D<double> centers_;
  AthelasArray1D<double> widths_;
  AthelasArray1D<double> x_l_; // left interface coordinate

  AthelasArray1D<double> mass_; // cell mass
  AthelasArray2D<double> dm_deta_; // reference mass density dm/deta
  AthelasArray2D<double> mass_r_; // enclosed mass at interfaces and nodes
  AthelasArray1D<double> center_of_mass_;

  AthelasArray2D<double> sqrt_gm_;
  AthelasArray2D<double> integration_matrix_;
  AthelasArray2D<double> grid_;
  AthelasArray1D<int> node_placement_high_order_;
  AthelasArray1D<int> cell_map_; // CellMap of each cell, used at init only

  void build_integration_matrix();

  // Place the interior nodes of cells start .. end from the faces and the
  // cell map, and set sqrt_gm.
  void place_nodes(int start, int end);
};

} // namespace athelas
