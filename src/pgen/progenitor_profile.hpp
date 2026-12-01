#pragma once

#include <functional>
#include <span>
#include <vector>

namespace athelas::pgen::progenitor {

/**
 * Host-side representation of the radial sampling used by the supernova
 * progenitor.
 */
class RadialProfile {
 public:
  explicit RadialProfile(std::vector<double> radius);

  [[nodiscard]] auto radius() const noexcept -> const std::vector<double> &;
  [[nodiscard]] auto evaluate(std::span<const double> values, double r) const
      -> double;

  /**
   * Integrate an arbitrary function over [r_left, r_right].  The interval is
   * split at every profile knot so callers may safely evaluate piecewise
   * definitions in the integrand.
   */
  [[nodiscard]] auto integrate(double r_left, double r_right,
                               const std::function<double(double)> &integrand,
                               int quadrature_order = 8) const -> double;

  [[nodiscard]] auto spherical_mass(std::span<const double> density,
                                    double r_left, double r_right) const
      -> double;

  /**
   * Compute nodal DG values whose discrete spherical moments match the source
   * function.
   *
   * `nodes` must be the Gauss-Legendre nodes on [-1/2, 1/2]. The solve uses
   * the discrete orthogonality of the Legendre polynomials on that rule, so
   * the quadrature weights do not appear.
   */
  [[nodiscard]] auto project_spherical(
      double r_left, double r_right, std::span<const double> nodes,
      const std::function<double(double)> &source) const -> std::vector<double>;

 private:
  std::vector<double> radius_;
};

/**
 * Scale a nodal polynomial toward its spherical weighted mean, so that it is
 * at least lower_bound at every collocation node and at both faces.
 */
void limit_positive_spherical(std::vector<double> &values, double r_left,
                              double r_right, std::span<const double> nodes,
                              std::span<const double> weights,
                              double lower_bound);

[[nodiscard]] auto evaluate_lagrange(std::span<const double> nodes,
                                     std::span<const double> values, double eta)
    -> double;

} // namespace athelas::pgen::progenitor
