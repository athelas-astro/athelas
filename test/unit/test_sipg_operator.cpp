#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include "kokkos_types.hpp"
#include "math/quadrature.hpp"
#include "math/sipg.hpp"
#include "math/utils.hpp"
#include "mixing/mix_model.hpp"
#include "radiation/sipg_diffusion.hpp"
#include "test_utils.hpp"

namespace {

using athelas::AthelasArray1D;
using athelas::AthelasArray2D;
using athelas::AthelasArray3D;
using athelas::Interface;

struct Quadrature {
  std::vector<double> nodes;
  std::vector<double> weights;
};

// Gauss-Legendre nodes and weights on the reference cell [-0.5, 0.5]. The
// weights sum to one.
auto gauss_legendre(const int n) -> Quadrature {
  Quadrature quadrature{.nodes = std::vector<double>(n),
                        .weights = std::vector<double>(n)};
  athelas::math::quadrature::lg_quadrature(n, quadrature.nodes,
                                           quadrature.weights);
  return quadrature;
}

auto lagrange_value(const std::vector<double> &nodes, const int j,
                    const double x) -> double {
  double value = 1.0;
  for (int m = 0; m < static_cast<int>(nodes.size()); ++m) {
    if (m != j) {
      value *= (x - nodes[m]) / (nodes[j] - nodes[m]);
    }
  }
  return value;
}

auto lagrange_derivative(const std::vector<double> &nodes, const int j,
                         const double x) -> double {
  double derivative = 0.0;
  for (int m = 0; m < static_cast<int>(nodes.size()); ++m) {
    if (m == j) {
      continue;
    }
    double term = 1.0 / (nodes[j] - nodes[m]);
    for (int k = 0; k < static_cast<int>(nodes.size()); ++k) {
      if (k != j && k != m) {
        term *= (x - nodes[k]) / (nodes[j] - nodes[k]);
      }
    }
    derivative += term;
  }
  return derivative;
}

enum class TestMesh { Uniform, Stretched, Spherical };

auto mesh_name(const TestMesh mesh) -> std::string {
  switch (mesh) {
  case TestMesh::Uniform:
    return "uniform";
  case TestMesh::Stretched:
    return "stretched";
  case TestMesh::Spherical:
    return "spherical";
  }
  return "unknown";
}

// The SIPG operator assembled with the face average Average (math/sipg.hpp).
template <typename Average>
struct BasicSipgOperator {
  int nx;
  int n_nodes;
  TestMesh mesh;
  Quadrature quadrature;
  std::vector<double> edges;
  std::vector<double> widths;
  std::vector<double> phi_left;
  std::vector<double> phi_right;
  std::vector<double> dphi_left;
  std::vector<double> dphi_right;
  std::vector<double> wk_left;
  std::vector<double> wk_right;
  std::vector<double> eta;
  std::vector<double> face_metric;
  AthelasArray1D<double> weights;
  AthelasArray2D<double> metric;
  // 1 / (dr/deta); the test mesh is affine, so it is 1 / width.
  AthelasArray2D<double> inv_jacobian;
  AthelasArray2D<double> k_node;
  AthelasArray3D<double> dphi;
  Eigen::MatrixXd matrix;
  // Conductivity K(cell, x). The cell index selects the side of a face, so K
  // may jump across a face, as the per-side face values do in production.
  std::function<double(int, double)> coefficient;
  // Penalty constant C_pen of the face coefficients.
  double penalty;

  BasicSipgOperator(const int nx_in, const int n_nodes_in,
                    const TestMesh mesh_in,
                    std::function<double(int, double)> coefficient_in = {},
                    const double penalty_in = 1.0)
      : nx(nx_in), n_nodes(n_nodes_in), mesh(mesh_in),
        quadrature(gauss_legendre(n_nodes)), edges(nx + 1), widths(nx),
        phi_left(n_nodes), phi_right(n_nodes), dphi_left(n_nodes),
        dphi_right(n_nodes), wk_left(nx + 1), wk_right(nx + 1), eta(nx + 1),
        face_metric(nx + 1), weights("sipg_test_weights", n_nodes),
        metric("sipg_test_metric", nx, n_nodes + 2),
        inv_jacobian("sipg_test_inv_jacobian", nx, n_nodes + 2),
        k_node("sipg_test_k_node", nx, n_nodes),
        dphi("sipg_test_dphi", nx, n_nodes + 2, n_nodes),
        matrix(Eigen::MatrixXd::Zero(nx * n_nodes, nx * n_nodes)),
        coefficient(std::move(coefficient_in)), penalty(penalty_in) {
    make_mesh();
    if (!coefficient) {
      coefficient = [this](int /*cell*/, double x) {
        return smooth_conductivity(x);
      };
    }
    fill_basis_and_coefficients();
    assemble();
  }

  // The default coefficient captures this.
  BasicSipgOperator(const BasicSipgOperator &) = delete;
  auto operator=(const BasicSipgOperator &) -> BasicSipgOperator & = delete;

  [[nodiscard]] auto index(const int cell, const int node) const -> int {
    return cell * n_nodes + node;
  }

  // The smooth default, K = 1 + 0.2 cos(2 pi s) with s = (x - x_0) / L.
  [[nodiscard]] auto smooth_conductivity(const double x) const -> double {
    return 1.0 + 0.2 * std::cos(2.0 * std::numbers::pi * normalized_x(x));
  }

  [[nodiscard]] auto normalized_x(const double x) const -> double {
    return (x - edges.front()) / (edges.back() - edges.front());
  }

  [[nodiscard]] auto coordinate(const int cell, const int node) const
      -> double {
    return 0.5 * (edges[cell] + edges[cell + 1]) +
           widths[cell] * quadrature.nodes[node];
  }

  [[nodiscard]] auto mass(const int cell, const int node) const -> double {
    const double x = coordinate(cell, node);
    const double geometry = mesh == TestMesh::Spherical ? x * x : 1.0;
    return widths[cell] * quadrature.weights[node] * geometry;
  }

  auto residual(const Eigen::VectorXd &state) const -> Eigen::VectorXd {
    std::vector<std::vector<double>> gradient(
        nx, std::vector<double>(n_nodes, 0.0));
    for (int cell = 0; cell < nx; ++cell) {
      for (int p = 0; p < n_nodes; ++p) {
        for (int j = 0; j < n_nodes; ++j) {
          gradient[cell][p] +=
              dphi(cell, p + 1, j) * state[index(cell, j)] / widths[cell];
        }
      }
    }

    std::vector<double> jump(nx + 1, 0.0);
    std::vector<double> average(nx + 1, 0.0);
    for (int face = 1; face < nx; ++face) {
      double value_left = 0.0;
      double value_right = 0.0;
      double gradient_left = 0.0;
      double gradient_right = 0.0;
      for (int j = 0; j < n_nodes; ++j) {
        value_left += phi_right[j] * state[index(face - 1, j)];
        value_right += phi_left[j] * state[index(face, j)];
        gradient_left +=
            dphi_right[j] * state[index(face - 1, j)] / widths[face - 1];
        gradient_right += dphi_left[j] * state[index(face, j)] / widths[face];
      }
      jump[face] = value_left - value_right;
      average[face] =
          wk_left[face] * gradient_left + wk_right[face] * gradient_right;
    }

    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nx * n_nodes);
    for (int cell = 0; cell < nx; ++cell) {
      const double invdr = 1.0 / widths[cell];
      for (int q = 0; q < n_nodes; ++q) {
        double value = athelas::sipg::sipg_residual_volume_term(
            cell, q, n_nodes, weights, metric, k_node, dphi, gradient[cell]);
        if (cell + 1 < nx) {
          value += athelas::sipg::sipg_residual_face_term<Interface::Right>(
              average[cell + 1], jump[cell + 1], wk_left[cell + 1],
              eta[cell + 1], phi_right[q], dphi_right[q], invdr,
              face_metric[cell + 1]);
        }
        if (cell > 0) {
          value += athelas::sipg::sipg_residual_face_term<Interface::Left>(
              average[cell], jump[cell], wk_right[cell], eta[cell], phi_left[q],
              dphi_left[q], invdr, face_metric[cell]);
        }
        rhs[index(cell, q)] = value;
      }
    }
    return rhs;
  }

 private:
  void make_mesh() {
    const double left = mesh == TestMesh::Spherical ? 1.0 : 0.0;
    const double right = mesh == TestMesh::Spherical ? 2.0 : 1.0;
    for (int face = 0; face <= nx; ++face) {
      const double fraction = static_cast<double>(face) / nx;
      const double mapped = mesh == TestMesh::Stretched
                                ? std::expm1(1.5 * fraction) / std::expm1(1.5)
                                : fraction;
      edges[face] = left + (right - left) * mapped;
      face_metric[face] =
          mesh == TestMesh::Spherical ? edges[face] * edges[face] : 1.0;
    }
    for (int cell = 0; cell < nx; ++cell) {
      widths[cell] = edges[cell + 1] - edges[cell];
    }
  }

  void fill_basis_and_coefficients() {
    auto weights_h = Kokkos::create_mirror_view(weights);
    auto metric_h = Kokkos::create_mirror_view(metric);
    auto inv_jacobian_h = Kokkos::create_mirror_view(inv_jacobian);
    auto k_node_h = Kokkos::create_mirror_view(k_node);
    auto dphi_h = Kokkos::create_mirror_view(dphi);

    for (int q = 0; q < n_nodes; ++q) {
      weights_h(q) = quadrature.weights[q];
      phi_left[q] = lagrange_value(quadrature.nodes, q, -0.5);
      phi_right[q] = lagrange_value(quadrature.nodes, q, 0.5);
      dphi_left[q] = lagrange_derivative(quadrature.nodes, q, -0.5);
      dphi_right[q] = lagrange_derivative(quadrature.nodes, q, 0.5);
    }

    for (int cell = 0; cell < nx; ++cell) {
      metric_h(cell, 0) = face_metric[cell];
      metric_h(cell, n_nodes + 1) = face_metric[cell + 1];
      for (int point = 0; point < n_nodes + 2; ++point) {
        inv_jacobian_h(cell, point) = 1.0 / widths[cell];
      }
      for (int p = 0; p < n_nodes; ++p) {
        const double x = coordinate(cell, p);
        metric_h(cell, p + 1) = mesh == TestMesh::Spherical ? x * x : 1.0;
        k_node_h(cell, p) = coefficient(cell, x);
        for (int j = 0; j < n_nodes; ++j) {
          dphi_h(cell, p + 1, j) =
              lagrange_derivative(quadrature.nodes, j, quadrature.nodes[p]);
        }
      }
      for (int j = 0; j < n_nodes; ++j) {
        dphi_h(cell, 0, j) = dphi_left[j];
        dphi_h(cell, n_nodes + 1, j) = dphi_right[j];
      }
    }
    Kokkos::deep_copy(weights, weights_h);
    Kokkos::deep_copy(metric, metric_h);
    Kokkos::deep_copy(inv_jacobian, inv_jacobian_h);
    Kokkos::deep_copy(k_node, k_node_h);
    Kokkos::deep_copy(dphi, dphi_h);

    for (int face = 1; face < nx; ++face) {
      // Each side's own value at the face.
      const double k_left = coefficient(face - 1, edges[face]);
      const double k_right = coefficient(face, edges[face]);
      const auto coefficients = athelas::sipg::face_coefficients<Average>(
          k_left, widths[face - 1], k_right, widths[face], penalty, n_nodes);
      wk_left[face] = coefficients.wk_left;
      wk_right[face] = coefficients.wk_right;
      eta[face] = coefficients.eta;
    }
  }

  void assemble() {
    for (int cell = 0; cell < nx; ++cell) {
      for (int q = 0; q < n_nodes; ++q) {
        for (int j = 0; j < n_nodes; ++j) {
          matrix(index(cell, q), index(cell, j)) +=
              athelas::sipg::sipg_volume_bilinear_entry(cell, q, j, n_nodes,
                                                        inv_jacobian, weights,
                                                        metric, k_node, dphi);
        }
      }
    }

    for (int face = 1; face < nx; ++face) {
      const int left = face - 1;
      const int right = face;
      for (int q = 0; q < n_nodes; ++q) {
        for (int j = 0; j < n_nodes; ++j) {
          matrix(index(left, q), index(left, j)) +=
              athelas::sipg::sipg_face_bilinear_entry<Interface::Right,
                                                      Interface::Right>(
                  phi_right[q], dphi_right[q], 1.0 / widths[left],
                  wk_left[face], phi_right[j], dphi_right[j],
                  1.0 / widths[left], wk_left[face], eta[face],
                  face_metric[face]);
          matrix(index(left, q), index(right, j)) +=
              athelas::sipg::sipg_face_bilinear_entry<Interface::Right,
                                                      Interface::Left>(
                  phi_right[q], dphi_right[q], 1.0 / widths[left],
                  wk_left[face], phi_left[j], dphi_left[j], 1.0 / widths[right],
                  wk_right[face], eta[face], face_metric[face]);
          matrix(index(right, q), index(left, j)) +=
              athelas::sipg::sipg_face_bilinear_entry<Interface::Left,
                                                      Interface::Right>(
                  phi_left[q], dphi_left[q], 1.0 / widths[right],
                  wk_right[face], phi_right[j], dphi_right[j],
                  1.0 / widths[left], wk_left[face], eta[face],
                  face_metric[face]);
          matrix(index(right, q), index(right, j)) +=
              athelas::sipg::sipg_face_bilinear_entry<Interface::Left,
                                                      Interface::Left>(
                  phi_left[q], dphi_left[q], 1.0 / widths[right],
                  wk_right[face], phi_left[j], dphi_left[j],
                  1.0 / widths[right], wk_right[face], eta[face],
                  face_metric[face]);
        }
      }
    }
  }
};

// The radiation operator uses the harmonic average.
using SipgOperator = BasicSipgOperator<athelas::sipg::HarmonicAverage>;

auto max_abs(const Eigen::MatrixXd &matrix) -> double {
  return matrix.cwiseAbs().maxCoeff();
}

// Relative L2 error of the steady solve of -(1/r^m) d/dr(r^m K du/dr) = f,
// with m = 2 on the spherical mesh and m = 0 otherwise. The exact solution is
// u = cos(2 pi s), s = (r - r_0) / L, with K the smooth default. du/dr = 0 at
// both ends, so the zero-flux boundaries of the interior assembly hold.
auto manufactured_error(const int nx, const int degree, const TestMesh mesh)
    -> double {
  const SipgOperator op(nx, degree + 1, mesh);
  const int ndof = nx * (degree + 1);
  const double length = op.edges.back() - op.edges.front();
  const double wave = 2.0 * std::numbers::pi / length; // d/dr of 2 pi s
  Eigen::VectorXd exact_state(ndof);
  Eigen::VectorXd load(ndof);
  for (int cell = 0; cell < nx; ++cell) {
    for (int q = 0; q < degree + 1; ++q) {
      const double r = op.coordinate(cell, q);
      const double phase = wave * (r - op.edges.front());
      const double u = std::cos(phase);
      const double du = -wave * std::sin(phase);
      const double ddu = -wave * wave * u;
      const double k = 1.0 + 0.2 * std::cos(phase);
      const double dk = -0.2 * wave * std::sin(phase);
      double source = -(dk * du + k * ddu);
      if (mesh == TestMesh::Spherical) {
        source -= 2.0 * k * du / r;
      }
      const int dof = op.index(cell, q);
      exact_state[dof] = u;
      load[dof] = op.mass(cell, q) * source;
    }
  }
  // Homogeneous Neumann diffusion has a constant null mode. Remove the small
  // quadrature compatibility defect, then invert only the positive spectrum.
  load.array() -= load.sum() / load.size();
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(op.matrix);
  REQUIRE(eigensolver.info() == Eigen::Success);
  const double cutoff =
      1.0e-12 * eigensolver.eigenvalues().cwiseAbs().maxCoeff();
  Eigen::VectorXd coefficients = eigensolver.eigenvectors().transpose() * load;
  for (int mode = 0; mode < coefficients.size(); ++mode) {
    coefficients[mode] =
        eigensolver.eigenvalues()[mode] > cutoff
            ? coefficients[mode] / eigensolver.eigenvalues()[mode]
            : 0.0;
  }
  Eigen::VectorXd numerical = eigensolver.eigenvectors() * coefficients;

  // The solution is defined up to a constant: match the mass-weighted means.
  double numerical_mean = 0.0;
  double exact_mean = 0.0;
  double total_mass = 0.0;
  for (int cell = 0; cell < nx; ++cell) {
    for (int q = 0; q < degree + 1; ++q) {
      const int dof = op.index(cell, q);
      const double mass = op.mass(cell, q);
      numerical_mean += mass * numerical[dof];
      exact_mean += mass * exact_state[dof];
      total_mass += mass;
    }
  }
  numerical.array() += (exact_mean - numerical_mean) / total_mass;

  double error_squared = 0.0;
  double exact_squared = 0.0;
  for (int cell = 0; cell < nx; ++cell) {
    for (int q = 0; q < degree + 1; ++q) {
      const int dof = op.index(cell, q);
      const double mass = op.mass(cell, q);
      const double error = numerical[dof] - exact_state[dof];
      error_squared += mass * error * error;
      exact_squared += mass * exact_state[dof] * exact_state[dof];
    }
  }
  return std::sqrt(error_squared / exact_squared);
}

// Smallest accepted convergence rate. Measured on all three meshes: P0 and
// P1 2.0, P2 3.0, P7 6.1-7.8 between 4 and 8 cells. P7 reaches the round-off
// floor (1e-11 to 1e-12) at 16 cells, so its rate uses the first pair of
// resolutions.
auto required_rate(const int degree) -> double {
  switch (degree) {
  case 0:
  case 1:
    return 1.8;
  case 2:
    return 2.8;
  default:
    return 5.5;
  }
}

} // namespace

TEST_CASE("Production SIPG block is conservative, symmetric, and semidefinite",
          "[radiation][sipg][operator]") {
  for (int degree = 0; degree <= 7; ++degree) {
    for (const TestMesh mesh :
         {TestMesh::Uniform, TestMesh::Stretched, TestMesh::Spherical}) {
      DYNAMIC_SECTION("P" << degree << ", " << mesh_name(mesh)) {
        const SipgOperator op(5, degree + 1, mesh);
        const double scale = std::max(max_abs(op.matrix), 1.0);
        const Eigen::VectorXd constant =
            Eigen::VectorXd::Ones(op.nx * op.n_nodes);

        REQUIRE((op.matrix * constant).cwiseAbs().maxCoeff() <=
                1.0e-12 * scale);
        REQUIRE((constant.transpose() * op.matrix).cwiseAbs().maxCoeff() <=
                1.0e-12 * scale);
        REQUIRE(max_abs(op.matrix - op.matrix.transpose()) <= 1.0e-12 * scale);

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(op.matrix);
        REQUIRE(eigensolver.info() == Eigen::Success);
        const double spectral_scale =
            std::max(eigensolver.eigenvalues().cwiseAbs().maxCoeff(), 1.0);
        const auto &eigenvalues = eigensolver.eigenvalues(); // ascending
        REQUIRE(eigenvalues[0] >= -1.0e-12 * spectral_scale);
        // Coercive on the complement of the constants: exactly one null mode.
        // A missing or zero penalty adds null modes and stays semidefinite.
        REQUIRE(std::abs(eigenvalues[0]) <= 1.0e-12 * spectral_scale);
        REQUIRE(eigenvalues[1] > 1.0e-8 * spectral_scale);
      }
    }
  }
}

TEMPLATE_TEST_CASE("SIPG block with each face average is conservative, "
                   "symmetric, and coercive",
                   "[sipg][average][operator]", athelas::sipg::HarmonicAverage,
                   athelas::sipg::ArithmeticAverage) {
  // A conductivity contrast of 10^4 between neighboring cells, and the smooth
  // default conductivity.
  const std::array<double, 5> contrast{0.01, 1.0, 100.0, 0.1, 10.0};
  const auto by_cell = [&contrast](const int cell, double /*x*/) {
    return contrast[cell];
  };
  for (int degree = 0; degree <= 7; ++degree) {
    for (const TestMesh mesh :
         {TestMesh::Uniform, TestMesh::Stretched, TestMesh::Spherical}) {
      for (const bool jump : {false, true}) {
        DYNAMIC_SECTION("P" << degree << ", " << mesh_name(mesh)
                            << (jump ? ", contrast" : ", smooth")) {
          const BasicSipgOperator<TestType> op(
              5, degree + 1, mesh,
              jump ? std::function<double(int, double)>(by_cell)
                   : std::function<double(int, double)>{});
          const double scale = std::max(max_abs(op.matrix), 1.0);
          const Eigen::VectorXd constant =
              Eigen::VectorXd::Ones(op.nx * op.n_nodes);
          REQUIRE((op.matrix * constant).cwiseAbs().maxCoeff() <=
                  1.0e-12 * scale);
          REQUIRE(max_abs(op.matrix - op.matrix.transpose()) <=
                  1.0e-12 * scale);

          Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(op.matrix);
          REQUIRE(eigensolver.info() == Eigen::Success);
          const auto &eigenvalues = eigensolver.eigenvalues(); // ascending
          // Semidefinite with exactly one null mode: the constants.
          REQUIRE(std::abs(eigenvalues[0]) <= 1.0e-12 * scale);
          REQUIRE(eigenvalues[1] > 1.0e-10 * scale);
        }
      }
    }
  }
}

TEST_CASE("Production SIPG residual is the assembled operator for P0 through "
          "P7",
          "[radiation][sipg][operator][jacobian]") {
  // The residual is linear in the state, so the assembled matrix is its
  // Jacobian. The residual path and the bilinear path must agree.
  for (int degree = 0; degree <= 7; ++degree) {
    DYNAMIC_SECTION("P" << degree) {
      const SipgOperator op(5, degree + 1, TestMesh::Stretched);
      Eigen::VectorXd state(op.nx * op.n_nodes);
      for (int i = 0; i < state.size(); ++i) {
        state[i] = 1.0 + 0.03 * std::sin(0.7 * (i + 1));
      }

      const Eigen::VectorXd residual = op.residual(state);
      const double residual_scale =
          std::max((op.matrix * state).cwiseAbs().maxCoeff(), 1.0);
      REQUIRE((residual + op.matrix * state).cwiseAbs().maxCoeff() <=
              1.0e-12 * residual_scale);
    }
  }
}

TEST_CASE("SIPG is exact across a coefficient jump at a face",
          "[radiation][sipg][operator]") {
  // Two materials, K = 1 in the inner half of the cells and K = 5 in the
  // outer half, with the jump at a face. With a constant flux F = -K du/dx,
  // the exact solution is continuous and piecewise linear, so the jump term
  // vanishes and every interior cell row of the operator is zero. The
  // interior assembly has zero-flux boundaries, so the rows of all cells up
  // to a face sum to the flux through that face, F.
  //
  // For P >= 1 this needs each side's own K in the weighted face average
  // (K_L du_L = K_R du_R = -F, so any weights that sum to one give F; the
  // resistance weights matter for coercivity, not here). For P0 the penalty
  // carries the whole flux, so this needs the series conductance.
  constexpr int nx = 8;
  constexpr int jump_cell = nx / 2;
  constexpr double k_inner = 1.0;
  constexpr double k_outer = 5.0;
  constexpr double flux = 2.0;
  const auto coefficient = [](const int cell, double /*x*/) {
    return cell < jump_cell ? k_inner : k_outer;
  };
  for (int degree = 0; degree <= 4; ++degree) {
    for (const TestMesh mesh : {TestMesh::Uniform, TestMesh::Stretched}) {
      DYNAMIC_SECTION("P" << degree << ", " << mesh_name(mesh)) {
        const SipgOperator op(nx, degree + 1, mesh, coefficient);
        const double x_jump = op.edges[jump_cell];
        Eigen::VectorXd state(op.nx * op.n_nodes);
        for (int cell = 0; cell < nx; ++cell) {
          const double k = coefficient(cell, 0.0);
          for (int q = 0; q < op.n_nodes; ++q) {
            state[op.index(cell, q)] =
                -flux / k * (op.coordinate(cell, q) - x_jump);
          }
        }
        const Eigen::VectorXd rows = op.matrix * state;
        const double scale = max_abs(op.matrix) * state.cwiseAbs().maxCoeff();

        for (int cell = 1; cell + 1 < nx; ++cell) {
          for (int q = 0; q < op.n_nodes; ++q) {
            INFO("cell " << cell << ", node " << q);
            REQUIRE(std::abs(rows[op.index(cell, q)]) <= 1.0e-11 * scale);
          }
        }
        double through_face = 0.0;
        for (int cell = 0; cell + 1 < nx; ++cell) {
          for (int q = 0; q < op.n_nodes; ++q) {
            through_face += rows[op.index(cell, q)];
          }
          INFO("face " << cell + 1);
          REQUIRE(through_face == Catch::Approx(flux).epsilon(1.0e-11));
        }
      }
    }
  }
}

TEST_CASE("SIPG manufactured variable-coefficient operator converges",
          "[radiation][sipg][operator][convergence]") {
  for (const TestMesh mesh :
       {TestMesh::Uniform, TestMesh::Stretched, TestMesh::Spherical}) {
    for (const int degree : {0, 1, 2, 7}) {
      DYNAMIC_SECTION("P" << degree << ", " << mesh_name(mesh)) {
        const std::vector<int> cells =
            degree == 7 ? std::vector{4, 8, 16} : std::vector{16, 32, 64};
        std::vector<double> errors;
        for (const int nx : cells) {
          errors.push_back(manufactured_error(nx, degree, mesh));
          UNSCOPED_INFO("nx = " << nx
                                << ", relative L2 error = " << errors.back());
        }
        // P7 reaches the round-off floor at the finest grid; measure its rate
        // on the first pair and bound its finest error instead.
        const int coarse = degree == 7 ? 0 : 1;
        const double rate =
            std::log(errors[coarse] / errors[coarse + 1]) / std::log(2.0);
        INFO("measured convergence rate = " << rate);
        REQUIRE(errors[1] < errors[0]);
        REQUIRE(errors[2] < errors[1]);
        REQUIRE(rate >= required_rate(degree));
        if (degree == 7) {
          REQUIRE(errors[2] <= 1.0e-10);
        }
      }
    }
  }
}

TEST_CASE("SIPG coefficient helpers have the required limits",
          "[radiation][sipg]") {
  SECTION("thick weight") {
    using athelas::radiation::diffusion_coefficient;
    using athelas::radiation::thick_weight;

    // Thin -> 0, thick -> 1, monotone in between.
    REQUIRE(soft_equal(thick_weight(0.0, 2), 0.0, 1.0e-15));
    REQUIRE(soft_equal(thick_weight(1.0, 2), 0.5, 1.0e-15));
    REQUIRE(thick_weight(1.0e3, 2) > 1.0 - 1.0e-6);
    REQUIRE(thick_weight(0.5, 2) < thick_weight(0.6, 2));

    // tau^m would overflow here; the tau > 1 form saturates at 1.
    const double enormous = thick_weight(1.0e200, 4);
    REQUIRE(std::isfinite(enormous));
    REQUIRE(soft_equal(enormous, 1.0, 1.0e-15));
    // A tiny tau underflows to 0, and the two forms meet at tau = 1.
    REQUIRE(thick_weight(1.0e-200, 4) == 0.0);
    REQUIRE(soft_equal(thick_weight(1.0 + 1.0e-12, 3),
                       thick_weight(1.0 - 1.0e-12, 3), 1.0e-11));

    // The reason m >= 2 is mandatory: K = theta D must vanish in the
    // transparent limit. With theta ~ tau^m and D ~ 1/sigma, K ~ sigma^(m-1),
    // so m = 1 would leave K ~ h and m >= 2 drives it to zero.
    constexpr double h_eff = 0.25;
    double previous = std::numeric_limits<double>::max();
    for (const double sigma : {1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4}) {
      const double k =
          thick_weight(sigma * h_eff, 2) * diffusion_coefficient(sigma);
      REQUIRE(k < previous);
      previous = k;
    }
    REQUIRE(previous < 1.0e-4 * diffusion_coefficient(1.0e-1));
  }

  SECTION("harmonic face optical depth") {
    using athelas::math::utils::harmonic_mean;

    // The face optical depth is bounded by twice the thinner side, so one
    // thin neighbor opens the M1 branch again.
    REQUIRE(harmonic_mean(1.0, 4.0) == Catch::Approx(1.6).epsilon(1.0e-15));
    REQUIRE(harmonic_mean(1.0e-3, 1.0e6) < 2.0e-3);

    // A transparent side, or two, gives zero.
    REQUIRE(harmonic_mean(0.0, 7.0) == 0.0);
    REQUIRE(harmonic_mean(0.0, 0.0) == 0.0);
  }

  SECTION("series face conductance") {
    using athelas::sipg::face_conductance_series;
    using athelas::sipg::resistance_weights;

    // Matched sides: the conductance is K / h and the weights are 1/2 each.
    constexpr double k = 7.0;
    constexpr double h = 0.5;
    REQUIRE(face_conductance_series(k, h, k, h) ==
            Catch::Approx(k / h).epsilon(1.0e-14));
    const auto matched = resistance_weights(k, h, k, h);
    REQUIRE(matched.left == Catch::Approx(0.5).epsilon(1.0e-14));
    REQUIRE(matched.right == Catch::Approx(0.5).epsilon(1.0e-14));

    // Unequal sides: 1 / [(h_L/2)/K_L + (h_R/2)/K_R], i.e. K_f / d_LR with
    // d_LR the centroid separation.
    constexpr double k_l = 2.0;
    constexpr double h_l = 0.25;
    constexpr double k_r = 11.0;
    constexpr double h_r = 1.5;
    const double series = 1.0 / (0.5 * h_l / k_l + 0.5 * h_r / k_r);
    REQUIRE(face_conductance_series(k_l, h_l, k_r, h_r) ==
            Catch::Approx(series).epsilon(1.0e-14));

    // Resistance weighting favors the more resistive side, and the weights
    // form a partition of unity.
    const auto weights = resistance_weights(k_l, h_l, k_r, h_r);
    REQUIRE(weights.left + weights.right ==
            Catch::Approx(1.0).epsilon(1.0e-14));
    REQUIRE(weights.left < weights.right); // delta_L > delta_R here

    // A nonconducting side shuts the diffusive branch off entirely. That is
    // correct rather than a spurious zero-flux wall: the harmonic face optical
    // depth, and thus theta_f, vanishes there too, restoring the full M1 face
    // flux.
    REQUIRE(
        soft_equal(face_conductance_series(0.0, h_l, k_r, h_r), 0.0, 1.0e-15));
    const auto degenerate = resistance_weights(0.0, h_l, 0.0, h_r);
    REQUIRE(degenerate.left + degenerate.right ==
            Catch::Approx(1.0).epsilon(1.0e-14));
  }

  SECTION("penalty reduces to the P0 stencil") {
    using athelas::sipg::face_conductance_series;
    using athelas::sipg::penalty_coefficient;

    constexpr double k_l = 3.0;
    constexpr double h_l = 0.4;
    constexpr double k_r = 5.0;
    constexpr double h_r = 0.6;
    const double conductance = face_conductance_series(k_l, h_l, k_r, h_r);

    // At p = 0 the order factor (p + 1)^2 is one, so C_pen = 1 makes the
    // penalty exactly the series conductance K_f / d_LR. The penalty is the
    // entire diffusion operator there, so any larger constant would change the
    // physical diffusion coefficient.
    REQUIRE(penalty_coefficient(conductance, 1.0, 1) ==
            Catch::Approx(conductance).epsilon(1.0e-14));
    REQUIRE(penalty_coefficient(conductance, 4.0, 1) ==
            Catch::Approx(4.0 * conductance).epsilon(1.0e-14));

    // At p >= 1 the penalty carries the standard (p + 1)^2 trace scaling.
    for (const int nnodes : {2, 3, 4}) {
      const double order_scale = static_cast<double>(nnodes) * nnodes;
      REQUIRE(penalty_coefficient(conductance, 2.0, nnodes) ==
              Catch::Approx(2.0 * order_scale * conductance).epsilon(1.0e-14));
    }
  }
}

namespace {

// The arrays of an assembled test operator in the layout of the production
// SIPG functions (math/sipg.hpp). Faces are indexed 0..nx, face f between
// cells f - 1 and f; dm_deta sets the lumped mass weights(q) dm_deta(c, q).
struct SipgViews {
  AthelasArray1D<double> weights;
  AthelasArray2D<double> metric;
  AthelasArray2D<double> inv_jacobian;
  AthelasArray2D<double> k_node;
  AthelasArray2D<double> dm_deta;
  AthelasArray3D<double> phi;
  AthelasArray3D<double> dphi;
  AthelasArray1D<double> wk_left;
  AthelasArray1D<double> wk_right;
  AthelasArray1D<double> penalty;
};

// Copy the face values of a test operator into face views.
auto face_view(const std::string &name, const std::vector<double> &values)
    -> AthelasArray1D<double> {
  AthelasArray1D<double> view(name, values.size());
  auto host = Kokkos::create_mirror_view(view);
  for (std::size_t f = 0; f < values.size(); ++f) {
    host(f) = values[f];
  }
  Kokkos::deep_copy(view, host);
  return view;
}

// The values of the basis at the face traces and the nodes: (cell, point, j).
auto basis_values(const int nx, const std::vector<double> &nodes)
    -> AthelasArray3D<double> {
  const int nq = static_cast<int>(nodes.size());
  AthelasArray3D<double> phi("test_phi", nx, nq + 2, nq);
  auto host = Kokkos::create_mirror_view(phi);
  for (int cell = 0; cell < nx; ++cell) {
    for (int point = 0; point < nq + 2; ++point) {
      const double eta = point == 0        ? -0.5
                         : point == nq + 1 ? 0.5
                                           : nodes[point - 1];
      for (int j = 0; j < nq; ++j) {
        host(cell, point, j) = lagrange_value(nodes, j, eta);
      }
    }
  }
  Kokkos::deep_copy(phi, host);
  return phi;
}

template <typename Average>
auto views_of(const BasicSipgOperator<Average> &op) -> SipgViews {
  AthelasArray2D<double> dm_deta("test_dm_deta", op.nx, op.n_nodes);
  auto host = Kokkos::create_mirror_view(dm_deta);
  for (int cell = 0; cell < op.nx; ++cell) {
    for (int q = 0; q < op.n_nodes; ++q) {
      host(cell, q) = op.mass(cell, q) / op.quadrature.weights[q];
    }
  }
  Kokkos::deep_copy(dm_deta, host);
  return {.weights = op.weights,
          .metric = op.metric,
          .inv_jacobian = op.inv_jacobian,
          .k_node = op.k_node,
          .dm_deta = dm_deta,
          .phi = basis_values(op.nx, op.quadrature.nodes),
          .dphi = op.dphi,
          .wk_left = face_view("test_wk_left", op.wk_left),
          .wk_right = face_view("test_wk_right", op.wk_right),
          .penalty = face_view("test_penalty", op.eta)};
}

// The SIPG matrix of K = 1 on a planar mesh of nx cells of width h whose
// cell maps are not affine: dr/deta = h (1 + 2 a s eta), with s = +1 in the
// even cells and -1 in the odd cells. At every other face both sides have the
// local width (1 - a) h, as where the density varies inside the cells next to
// a contact. The face coefficients use the arithmetic average of the mixing
// operator, with the side widths sipg::face_width (local_width) or the cell
// widths.
// With `views`, also return its arrays; the mass is that of unit density.
auto non_affine_matrix(const int nx, const int nq, const double a,
                       const bool local_width, SipgViews *views = nullptr)
    -> Eigen::MatrixXd {
  const double h = 1.0 / nx;
  const auto quad = gauss_legendre(nq);
  AthelasArray1D<double> weights("non_affine_weights", nq);
  AthelasArray2D<double> metric("non_affine_metric", nx, nq + 2);
  AthelasArray2D<double> inv_jacobian("non_affine_inv_jacobian", nx, nq + 2);
  AthelasArray2D<double> k_node("non_affine_k_node", nx, nq);
  AthelasArray3D<double> dphi("non_affine_dphi", nx, nq + 2, nq);
  auto weights_h = Kokkos::create_mirror_view(weights);
  auto metric_h = Kokkos::create_mirror_view(metric);
  auto inv_jacobian_h = Kokkos::create_mirror_view(inv_jacobian);
  auto k_node_h = Kokkos::create_mirror_view(k_node);
  auto dphi_h = Kokkos::create_mirror_view(dphi);

  std::vector<double> phi_left(nq);
  std::vector<double> phi_right(nq);
  std::vector<double> dphi_left(nq);
  std::vector<double> dphi_right(nq);
  for (int q = 0; q < nq; ++q) {
    weights_h(q) = quad.weights[q];
    phi_left[q] = lagrange_value(quad.nodes, q, -0.5);
    phi_right[q] = lagrange_value(quad.nodes, q, 0.5);
    dphi_left[q] = lagrange_derivative(quad.nodes, q, -0.5);
    dphi_right[q] = lagrange_derivative(quad.nodes, q, 0.5);
  }
  for (int cell = 0; cell < nx; ++cell) {
    const double sign = cell % 2 == 0 ? 1.0 : -1.0;
    for (int point = 0; point < nq + 2; ++point) {
      const double eta = point == 0        ? -0.5
                         : point == nq + 1 ? 0.5
                                           : quad.nodes[point - 1];
      inv_jacobian_h(cell, point) = 1.0 / (h * (1.0 + 2.0 * a * sign * eta));
      metric_h(cell, point) = 1.0;
    }
    for (int p = 0; p < nq; ++p) {
      k_node_h(cell, p) = 1.0;
      for (int j = 0; j < nq; ++j) {
        dphi_h(cell, p + 1, j) =
            lagrange_derivative(quad.nodes, j, quad.nodes[p]);
      }
    }
    for (int j = 0; j < nq; ++j) {
      dphi_h(cell, 0, j) = dphi_left[j];
      dphi_h(cell, nq + 1, j) = dphi_right[j];
    }
  }
  Kokkos::deep_copy(weights, weights_h);
  Kokkos::deep_copy(metric, metric_h);
  Kokkos::deep_copy(inv_jacobian, inv_jacobian_h);
  Kokkos::deep_copy(k_node, k_node_h);
  Kokkos::deep_copy(dphi, dphi_h);

  const auto index = [nq](const int cell, const int node) {
    return cell * nq + node;
  };
  std::vector<double> face_wk_left(nx + 1, 0.0);
  std::vector<double> face_wk_right(nx + 1, 0.0);
  std::vector<double> face_penalty(nx + 1, 0.0);
  Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(nx * nq, nx * nq);
  for (int cell = 0; cell < nx; ++cell) {
    for (int q = 0; q < nq; ++q) {
      for (int j = 0; j < nq; ++j) {
        matrix(index(cell, q), index(cell, j)) +=
            athelas::sipg::sipg_volume_bilinear_entry(
                cell, q, j, nq, inv_jacobian, weights, metric, k_node, dphi);
      }
    }
  }
  for (int face = 1; face < nx; ++face) {
    const int left = face - 1;
    const int right = face;
    const double ij_left = inv_jacobian_h(left, nq + 1);
    const double ij_right = inv_jacobian_h(right, 0);
    const double h_left =
        local_width ? athelas::sipg::face_width(ij_left, h, nq) : h;
    const double h_right =
        local_width ? athelas::sipg::face_width(ij_right, h, nq) : h;
    const auto coefficients =
        athelas::sipg::face_coefficients<athelas::sipg::ArithmeticAverage>(
            1.0, h_left, 1.0, h_right, 1.0, nq);
    const double wl = coefficients.wk_left;
    const double wr = coefficients.wk_right;
    const double pen = coefficients.eta;
    face_wk_left[face] = wl;
    face_wk_right[face] = wr;
    face_penalty[face] = pen;
    for (int q = 0; q < nq; ++q) {
      for (int j = 0; j < nq; ++j) {
        matrix(index(left, q), index(left, j)) +=
            athelas::sipg::sipg_face_bilinear_entry<Interface::Right,
                                                    Interface::Right>(
                phi_right[q], dphi_right[q], ij_left, wl, phi_right[j],
                dphi_right[j], ij_left, wl, pen, 1.0);
        matrix(index(left, q), index(right, j)) +=
            athelas::sipg::sipg_face_bilinear_entry<Interface::Right,
                                                    Interface::Left>(
                phi_right[q], dphi_right[q], ij_left, wl, phi_left[j],
                dphi_left[j], ij_right, wr, pen, 1.0);
        matrix(index(right, q), index(left, j)) +=
            athelas::sipg::sipg_face_bilinear_entry<Interface::Left,
                                                    Interface::Right>(
                phi_left[q], dphi_left[q], ij_right, wr, phi_right[j],
                dphi_right[j], ij_left, wl, pen, 1.0);
        matrix(index(right, q), index(right, j)) +=
            athelas::sipg::sipg_face_bilinear_entry<Interface::Left,
                                                    Interface::Left>(
                phi_left[q], dphi_left[q], ij_right, wr, phi_left[j],
                dphi_left[j], ij_right, wr, pen, 1.0);
      }
    }
  }
  if (views != nullptr) {
    AthelasArray2D<double> dm_deta("non_affine_dm_deta", nx, nq);
    auto dm_deta_h = Kokkos::create_mirror_view(dm_deta);
    for (int cell = 0; cell < nx; ++cell) {
      for (int q = 0; q < nq; ++q) {
        dm_deta_h(cell, q) = 1.0 / inv_jacobian_h(cell, q + 1);
      }
    }
    Kokkos::deep_copy(dm_deta, dm_deta_h);
    *views = {.weights = weights,
              .metric = metric,
              .inv_jacobian = inv_jacobian,
              .k_node = k_node,
              .dm_deta = dm_deta,
              .phi = basis_values(nx, quad.nodes),
              .dphi = dphi,
              .wk_left = face_view("non_affine_wk_left", face_wk_left),
              .wk_right = face_view("non_affine_wk_right", face_wk_right),
              .penalty = face_view("non_affine_penalty", face_penalty)};
  }
  return matrix;
}

// Smallest eigenvalue over the largest of the symmetric part of a matrix.
auto relative_min_eigenvalue(const Eigen::MatrixXd &matrix) -> double {
  const Eigen::MatrixXd symmetric = 0.5 * (matrix + matrix.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(symmetric);
  REQUIRE(eigensolver.info() == Eigen::Success);
  return eigensolver.eigenvalues().minCoeff() /
         eigensolver.eigenvalues().maxCoeff();
}

} // namespace

TEST_CASE("SIPG penalty with local face widths keeps non-affine maps coercive",
          "[mix][sipg][operator]") {
  // Where the density varies inside the cells, the cell maps are not affine
  // and the local width at a face can be much smaller than the cell width.
  // The trace term scales with the local width, so a penalty with the cell
  // width loses coercivity; with sipg::face_width the operator stays positive
  // semidefinite (the constant is its null mode).
  constexpr int nx = 16;
  for (int nq = 2; nq <= 5; ++nq) {
    for (const double a : {0.5, 0.75, 0.9}) {
      DYNAMIC_SECTION("nq = " << nq << ", a = " << a) {
        const auto local = non_affine_matrix(nx, nq, a, true);
        REQUIRE((local - local.transpose()).cwiseAbs().maxCoeff() <=
                1.0e-12 * local.cwiseAbs().maxCoeff());
        REQUIRE(relative_min_eigenvalue(local) >= -1.0e-12);
        if (a >= 0.75) {
          // Local width (1 - a) h at the narrow faces: the cell-width penalty
          // is too small.
          REQUIRE(relative_min_eigenvalue(non_affine_matrix(nx, nq, a, false)) <
                  -0.1);
        }
      }
    }
  }
}

namespace {

// Check sipg::gershgorin_row_sum against the matrix of the operator: each row
// sum equals sum_j |A_ij| / sqrt(M_i M_j), and the largest bounds the largest
// eigenvalue of M^-1 A. Returns the bound over the largest eigenvalue.
auto check_gershgorin(const Eigen::MatrixXd &matrix, const SipgViews &views,
                      const int nx, const int nq) -> double {
  Eigen::VectorXd mass(nx * nq);
  for (int cell = 0; cell < nx; ++cell) {
    for (int q = 0; q < nq; ++q) {
      mass[cell * nq + q] = views.weights(q) * views.dm_deta(cell, q);
    }
  }
  const Eigen::VectorXd inv_sqrt_mass = mass.cwiseSqrt().cwiseInverse();
  const Eigen::MatrixXd scaled =
      inv_sqrt_mass.asDiagonal() * matrix * inv_sqrt_mass.asDiagonal();
  const double scale = scaled.cwiseAbs().rowwise().sum().maxCoeff();
  double bound = 0.0;
  for (int cell = 0; cell < nx; ++cell) {
    for (int q = 0; q < nq; ++q) {
      const double row = athelas::sipg::gershgorin_row_sum(
          cell, q, nq, views.inv_jacobian, views.weights, views.metric,
          views.k_node, views.phi, views.dphi, views.wk_left, views.wk_right,
          views.penalty, views.dm_deta, cell > 0, cell < nx - 1);
      const double expected = scaled.row(cell * nq + q).cwiseAbs().sum();
      CAPTURE(cell, q, row, expected);
      REQUIRE(std::abs(row - expected) <= 1.0e-12 * scale);
      bound = std::max(bound, row);
    }
  }
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(
      0.5 * (scaled + scaled.transpose()));
  REQUIRE(eigensolver.info() == Eigen::Success);
  const double lambda = eigensolver.eigenvalues().maxCoeff();
  CAPTURE(bound, lambda);
  REQUIRE(bound >= lambda * (1.0 - 1.0e-12));
  return bound / lambda;
}

} // namespace

TEST_CASE("Gershgorin row sums bound the SIPG spectrum",
          "[mix][sipg][operator]") {
  // sipg::gershgorin_row_sum is the row sum of the assembled operator, and
  // its largest value bounds the largest eigenvalue of M^-1 A (the mixing
  // time step) on affine and non-affine meshes, for any penalty constant.
  SECTION("Affine meshes, arithmetic face average") {
    for (const auto mesh :
         {TestMesh::Uniform, TestMesh::Stretched, TestMesh::Spherical}) {
      for (const double penalty : {1.0, 2.0}) {
        for (int nq = 1; nq <= 5; ++nq) {
          CAPTURE(mesh_name(mesh), penalty, nq);
          // K = 1 on the uniform mesh (the exact two-point value below); the
          // smooth default K on the others.
          std::function<double(int, double)> unit_k;
          if (mesh == TestMesh::Uniform) {
            unit_k = [](int /*cell*/, double /*x*/) { return 1.0; };
          }
          const BasicSipgOperator<athelas::sipg::ArithmeticAverage> op(
              16, nq, mesh, unit_k, penalty);
          const double ratio =
              check_gershgorin(op.matrix, views_of(op), op.nx, nq);
          if (mesh == TestMesh::Uniform && nq == 1 && penalty == 1.0) {
            // The two-point operator: the bound is the exact value 4 K / h^2
            // up to the effect of the physical faces.
            REQUIRE(ratio <= 1.02);
          }
        }
      }
    }
  }
  SECTION("Non-affine cell maps") {
    for (int nq = 2; nq <= 5; ++nq) {
      for (const double a : {0.5, 0.75, 0.9}) {
        CAPTURE(nq, a);
        SipgViews views;
        const auto matrix = non_affine_matrix(16, nq, a, true, &views);
        check_gershgorin(matrix, views, 16, nq);
      }
    }
  }
}
