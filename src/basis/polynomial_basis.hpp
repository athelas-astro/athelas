#pragma once

#include "Kokkos_Macros.hpp"
#include "basic_types.hpp"
#include "geometry/mesh.hpp"
#include "kokkos_types.hpp"

namespace athelas::basis {

// legendre polynomials
KOKKOS_INLINE_FUNCTION auto legendre(const int n, const double x) -> double {
  return (n == 0)   ? 1.0
         : (n == 1) ? x
                    : (((2 * n) - 1) * x * legendre(n - 1, x) -
                       (n - 1) * legendre(n - 2, x)) /
                          n;
}

using BasisFuncType = double(int, double, double);

class ModalBasis {
 public:
  ModalBasis(AthelasArray3D<double> evolved, Mesh *mesh, int pOrder, int nN,
             int nElements, bool density_weight);
  static auto taylor(int order, double eta, double eta_c) -> double;
  static auto d_taylor(int order, double eta, double eta_c) -> double;
  auto ortho(int order, int ix, int i_eta, double eta, double eta_c,
             const AthelasArray3D<double> evolved, const Mesh *mesh,
             bool derivative_option) -> double;
  auto inner_product(int m, int n, int ix, double eta_c,
                     AthelasArray3D<double> derived, const Mesh *mesh) const
      -> double;
  auto inner_product(int n, int ix, double eta_c,
                     AthelasArray3D<double> derived, const Mesh *mesh) const
      -> double;
  void initialize_taylor_basis(AthelasArray3D<double> U, Mesh *mesh);
  void initialize_basis(const AthelasArray3D<double> derived, const Mesh *mesh);
  void check_orthogonality(const AthelasArray3D<double> derived,
                           const Mesh *mesh) const;
  [[nodiscard]] auto basis_eval(AthelasArray3D<double> U, int ix, int q,
                                int i_eta) const -> double;
  [[nodiscard]] auto basis_eval(AthelasArray2D<double> U, int ix, int q,
                                int i_eta) const -> double;
  [[nodiscard]] auto basis_eval(AthelasArray1D<double> U, int ix,
                                int i_eta) const -> double;
  void compute_mass_matrix(const AthelasArray3D<double> derived,
                           const Mesh *mesh);

  [[nodiscard]] auto phi() const noexcept -> AthelasArray3D<double>;
  [[nodiscard]] auto get_d_phi(int ix, int i_eta, int k) const -> double;
  [[nodiscard]] auto dphi() const noexcept -> AthelasArray3D<double>;
  [[nodiscard]] auto mass_matrix() const noexcept -> AthelasArray2D<double>;
  [[nodiscard]] auto inv_mass_matrix() const noexcept -> AthelasArray2D<double>;

  [[nodiscard]] auto order() const noexcept -> int;

  // L2 projection from nodal to modal representation
  void project_nodal_to_modal(
      AthelasArray3D<double> evolved, AthelasArray3D<double> derived,
      Mesh *mesh, int q, int ix,
      const std::function<double(double, int, int)> &nodal_func) const;

  // L2 projection from nodal to modal representation for all cells
  void project_nodal_to_modal_all_cells(
      AthelasArray3D<double> evolved, AthelasArray3D<double> derived,
      Mesh *mesh, int q,
      const std::function<double(double, int, int)> &nodal_func) const;

  static auto legendre(int n, double x) -> double;
  static auto d_legendre(int order, double x) -> double;
  static auto legendre(int n, double x, double x_c) -> double;
  static auto d_legendre(int n, double x, double x_c) -> double;
  static auto d_legendre_n(int poly_order, int deriv_order, double x) -> double;

 private:
  int nX_;
  int order_;
  int nNodes_;
  int mSize_;
  bool density_weight_;

  AthelasArray2D<double> mass_matrix_;
  AthelasArray2D<double> inv_mass_matrix_;

  AthelasArray3D<double> phi_;
  AthelasArray3D<double> dphi_;

  double (*func_)(const int n, const double x, const double x_c);
  double (*dfunc_)(const int n, const double x, double const x_c);
};

/**
 * Evaluate (modal) basis on element ix for quantity q.
 **/
KOKKOS_INLINE_FUNCTION
auto basis_eval(const AthelasArray3D<double> phi,
                const AthelasArray3D<double> U, const int ix, const int q,
                const int i_eta) -> double {
  const size_t order = U.extent(1);
  double result = 0.0;
  const auto *tmp = &phi(ix, i_eta, 0);
  for (size_t k = 0; k < order; k++) {
    result += tmp[k] * U(ix, k, q);
  }
  return result;
}

// Same as above, for a 2D vector U_k on a given cell and quantity
// e.g., U(:, ix, :)
KOKKOS_INLINE_FUNCTION
auto basis_eval(AthelasArray3D<double> phi, AthelasArray2D<double> U,
                const int ix, const int q, const int i_eta) -> double {
  const size_t order = U.extent(0);
  double result = 0.0;
  for (size_t k = 0; k < order; k++) {
    result += phi(ix, i_eta, k) * U(k, q);
  }
  return result;
}

// Takes U(i,k)
KOKKOS_INLINE_FUNCTION
auto basis_eval(AthelasArray3D<double> phi, AthelasArray2D<double> U,
                const int ix, const int i_eta) -> double {
  const size_t order = U.extent(1);
  double result = 0.0;
  for (size_t k = 0; k < order; k++) {
    result += phi(ix, i_eta, k) * U(ix, k);
  }
  return result;
}

// Same as above, for a 1D vector U_k on a given cell and quantity
// e.g., U(ix, :, q)
KOKKOS_INLINE_FUNCTION
auto basis_eval(AthelasArray3D<double> phi, AthelasArray1D<double> U,
                const int ix, const int i_eta) -> double {
  const size_t order = U.size();
  double result = 0.0;
  for (size_t k = 0; k < order; k++) {
    result += phi(ix, i_eta, k) * U(k);
  }
  return result;
}

/**
 * @brief Weak eta-derivative of a face/node field f projected onto basis
 * function q, via integration by parts:
 *   <phi_q, df/deta> = [phi_q f]_faces - sum_p w_p phi_q'(eta_p) f_p.
 *
 * f uses the (0 = left face, 1..nNodes = nodes, nNodes+1 = right face) column
 * layout. With f = sqrt(gamma) this is the spherical curvature operator shared
 * by the geometry and gravity momentum sources; it vanishes in planar geometry.
 */
KOKKOS_INLINE_FUNCTION
auto geometric_weak_eta_derivative(const AthelasArray3D<double> phi,
                                   const AthelasArray3D<double> dphi,
                                   const AthelasArray2D<double> f,
                                   const AthelasArray1D<double> weights,
                                   const int ix, const int q, const int nNodes)
    -> double {
  double s =
      phi(ix, nNodes + 1, q) * f(ix, nNodes + 1) - phi(ix, 0, q) * f(ix, 0);
  for (int p = 0; p < nNodes; ++p) {
    s -= weights(p) * dphi(ix, p + 1, q) * f(ix, p + 1);
  }
  return s;
}

/**
 * L2 projection from nodal function to modal representation
 * Projects nodal_func(x) onto the modal basis for cell ix, quantity q
 * TODO(astrobarker): [GPU] move inline
 *
 * Parameters:
 * -----------
 * evolved: conserved fields (modal representation)
 * derived: primitive fields (nodal representation)
 * mesh: mesh structure
 * q: conserved field index
 * ix: cell index
 * nodal_func: function that takes x coordinate and returns nodal value
 **/
KOKKOS_INLINE_FUNCTION
void ModalBasis::project_nodal_to_modal(
    AthelasArray3D<double> evolved, AthelasArray3D<double> derived, Mesh *mesh,
    int q, int ix,
    const std::function<double(double, int, int)> &nodal_func) const {
  // Clear existing modal coefficients
  for (int k = 0; k < order_; k++) {
    evolved(ix, k, q) = 0.0;
  }

  const auto r = mesh->nodal_grid();
  const auto dr = mesh->widths();
  const auto weights = mesh->weights();
  const auto sqrt_gm = mesh->sqrt_gm();

  // Compute L2 projection: <nodal_func, phi_k> / <phi_k, phi_k>
  for (int k = 0; k < order_; k++) {
    double numerator = 0.0;
    const double denominator = mass_matrix_(ix, k);

    // Compute <nodal_func, phi_k> using quadrature
    for (int iN = 0; iN < nNodes_; iN++) {
      const double X = r(ix, iN + 1);
      const double nodal_val = nodal_func(X, ix, iN);
      const double rho = density_weight_ ? derived(ix, iN + 1, 0) : 1.0;

      numerator += nodal_val * phi_(ix, iN + 1, k) * weights(iN) * dr(ix) *
                   sqrt_gm(ix, iN + 1) * rho;
    }

    evolved(ix, k, q) = numerator / denominator;
  }
}

} // namespace athelas::basis
