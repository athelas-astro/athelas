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

  [[nodiscard]] auto centers(int iC) const -> double;
  [[nodiscard]] auto get_nodes(int nN) const -> double;
  [[nodiscard]] auto get_x_l() const noexcept -> double;
  [[nodiscard]] auto get_x_r() const noexcept -> double;
  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto get_sqrt_gm(double X) const
      -> double;
  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto coordinate_volume(double X) const
      -> double;
  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto
  coordinate_from_volume(double X) const -> double;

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

  void copy_from(const Mesh &other);
  void reconstruct_mesh(AthelasArray3D<double> evolved, double x_inner);
  void compute_mass_measure(AthelasArray3D<double> evolved);
  void compute_mass_r(AthelasArray3D<double> evolved);
  [[nodiscard]] auto enclosed_mass(int ix, int iN) const noexcept -> double;
  // Add a mass interior to the domain (for example the mass removed by a mass
  // cut) to the enclosed mass of every interior face and node.
  void offset_enclosed_mass(double mass);
  void compute_center_of_mass(AthelasArray3D<double> evolved);
  void compute_center_of_mass_radius(AthelasArray3D<double> derived);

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
  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto integration_matrix(int i,
                                                               int q) const
      -> double {
    return integration_matrix_(i, q);
  }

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

  // Give physical grid coordinate from a node.
  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto node_coordinate(const int iC,
                                                            const int q) const
      -> double {
    return x_l_(iC) * shape_function(0, nodes_(q)) +
           x_l_(iC + 1) * shape_function(1, nodes_(q));
  }

  // Linear shape function on the reference element [-1/2, 1/2]. Public so that
  // callers can interpolate face-defined quantities (e.g. interface velocity)
  // onto interior nodes with the same map node_coordinate() uses, e.g.
  //   v_node(q) = vstar_l * shape_function(0, nodes(q))
  //             + vstar_r * shape_function(1, nodes(q));
  KOKKOS_INLINE_FUNCTION
  static auto shape_function(const int interface, const double eta) -> double {
    if (interface == 0) {
      return 1.0 * (0.5 - eta);
    }
    if (interface == 1) {
      return 1.0 * (0.5 + eta);
    }
    return 0.0; // unreachable, but silences warnings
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

  void build_integration_matrix();
};

} // namespace athelas
