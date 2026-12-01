#include "pgen/progenitor_profile.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "basis/polynomial_basis.hpp"
#include "constants.hpp"
#include "math/quadrature.hpp"

namespace athelas::pgen::progenitor {

RadialProfile::RadialProfile(std::vector<double> radius)
    : radius_(std::move(radius)) {
  if (radius_.size() < 2) {
    throw std::invalid_argument(
        "A progenitor radial profile requires at least two samples");
  }
  for (size_t i = 0; i < radius_.size(); ++i) {
    if (!std::isfinite(radius_[i]) || radius_[i] < 0.0) {
      throw std::invalid_argument(
          "Progenitor profile radii must be finite and nonnegative");
    }
    if (i > 0 && !(radius_[i] > radius_[i - 1])) {
      throw std::invalid_argument(
          "Progenitor profile radii must be strictly increasing");
    }
  }
}

auto RadialProfile::radius() const noexcept -> const std::vector<double> & {
  return radius_;
}

auto RadialProfile::evaluate(const std::span<const double> values,
                             const double r) const -> double {
  if (values.size() != radius_.size()) {
    throw std::invalid_argument(
        "Profile values must have the same size as profile radii");
  }
  if (r < radius_.front() || r > radius_.back()) {
    throw std::out_of_range("Requested radius is outside progenitor profile");
  }
  if (r == radius_.back()) {
    return values.back();
  }

  // r >= radius_.front() and r < radius_.back(), so 1 <= right < size.
  const auto upper = std::upper_bound(radius_.begin(), radius_.end(), r);
  const size_t right = static_cast<size_t>(upper - radius_.begin());
  const size_t left = right - 1;
  const double fraction =
      (r - radius_[left]) / (radius_[right] - radius_[left]);
  return std::fma(values[right] - values[left], fraction, values[left]);
}

auto RadialProfile::integrate(const double r_left, const double r_right,
                              const std::function<double(double)> &integrand,
                              const int quadrature_order) const -> double {
  if (!(r_right >= r_left) || r_left < radius_.front() ||
      r_right > radius_.back()) {
    throw std::out_of_range(
        "Integration interval is outside progenitor profile");
  }
  if (r_left == r_right) {
    return 0.0;
  }
  if (quadrature_order < 1) {
    throw std::invalid_argument("Quadrature order must be positive");
  }

  std::vector<double> nodes(quadrature_order);
  std::vector<double> weights(quadrature_order);
  math::quadrature::lg_quadrature(quadrature_order, nodes, weights);

  std::vector<double> boundaries{r_left};
  const auto first = std::upper_bound(radius_.begin(), radius_.end(), r_left);
  const auto last = std::lower_bound(radius_.begin(), radius_.end(), r_right);
  boundaries.insert(boundaries.end(), first, last);
  boundaries.push_back(r_right);

  double integral = 0.0;
  for (size_t interval = 0; interval + 1 < boundaries.size(); ++interval) {
    const double left = boundaries[interval];
    const double right = boundaries[interval + 1];
    const double width = right - left;
    const double center = 0.5 * (left + right);
    for (int q = 0; q < quadrature_order; ++q) {
      const double r = center + width * nodes[q];
      integral += width * weights[q] * integrand(r);
    }
  }
  return integral;
}

auto RadialProfile::spherical_mass(const std::span<const double> density,
                                   const double r_left,
                                   const double r_right) const -> double {
  return constants::FOURPI *
         integrate(
             r_left, r_right,
             [&](const double r) { return evaluate(density, r) * r * r; }, 4);
}

auto RadialProfile::project_spherical(
    const double r_left, const double r_right,
    const std::span<const double> nodes,
    const std::function<double(double)> &source) const -> std::vector<double> {
  if (nodes.empty()) {
    throw std::invalid_argument("Projection nodes must not be empty");
  }
  if (!(r_right > r_left)) {
    throw std::invalid_argument("Projection cell must have positive width");
  }

  const int order = static_cast<int>(nodes.size());
  const double width = r_right - r_left;
  const double center = 0.5 * (r_left + r_right);

  // The nodal values u_q must satisfy, for each mode m < order,
  //
  //   sum_q w_q P_m(2 eta_q) c_q = mu_m,  c_q = width r_q^2 u_q,
  //
  // with mu_m the exact moment of the source against r^2 P_m. On the Gauss
  // rule the discrete Legendre polynomials are orthogonal,
  // sum_q w_q P_m P_k = delta_mk / (2m + 1), so the inverse is explicit:
  //
  //   c_q = sum_m (2m + 1) P_m(2 eta_q) mu_m.
  std::vector<double> values(order, 0.0);
  for (int mode = 0; mode < order; ++mode) {
    const double moment = integrate(
        r_left, r_right,
        [&](const double r) {
          const double eta = (r - center) / width;
          return source(r) * r * r * basis::legendre(mode, 2.0 * eta);
        },
        std::max(8, order + 4));
    for (int q = 0; q < order; ++q) {
      values[q] +=
          (2.0 * mode + 1.0) * basis::legendre(mode, 2.0 * nodes[q]) * moment;
    }
  }
  for (int q = 0; q < order; ++q) {
    const double r = center + width * nodes[q];
    values[q] /= width * r * r;
  }
  return values;
}

auto evaluate_lagrange(const std::span<const double> nodes,
                       const std::span<const double> values, const double eta)
    -> double {
  if (nodes.size() != values.size() || nodes.empty()) {
    throw std::invalid_argument(
        "Lagrange nodes and values must have equal nonzero size");
  }
  double result = 0.0;
  for (size_t j = 0; j < nodes.size(); ++j) {
    double basis = 1.0;
    for (size_t k = 0; k < nodes.size(); ++k) {
      if (j != k) {
        basis *= (eta - nodes[k]) / (nodes[j] - nodes[k]);
      }
    }
    result += basis * values[j];
  }
  return result;
}

void limit_positive_spherical(std::vector<double> &values, const double r_left,
                              const double r_right,
                              const std::span<const double> nodes,
                              const std::span<const double> weights,
                              const double lower_bound) {
  if (values.size() != nodes.size() || nodes.size() != weights.size()) {
    throw std::invalid_argument(
        "Positivity limiter arrays must have equal size");
  }
  const double width = r_right - r_left;
  const double center = 0.5 * (r_left + r_right);
  double weighted_value = 0.0;
  double weight_sum = 0.0;
  for (size_t q = 0; q < nodes.size(); ++q) {
    const double r = center + width * nodes[q];
    const double weight = weights[q] * r * r;
    weighted_value += weight * values[q];
    weight_sum += weight;
  }
  const double average = weighted_value / weight_sum;
  if (!(average > lower_bound) || !std::isfinite(average)) {
    throw std::runtime_error(
        "Projected cell average is not positive and finite");
  }

  double minimum = std::min(evaluate_lagrange(nodes, values, -0.5),
                            evaluate_lagrange(nodes, values, 0.5));
  for (const double value : values) {
    minimum = std::min(minimum, value);
  }
  if (minimum >= lower_bound) {
    return;
  }

  const double theta =
      std::clamp((average - lower_bound) / (average - minimum), 0.0, 1.0);
  for (double &value : values) {
    value = average + theta * (value - average);
  }
}

} // namespace athelas::pgen::progenitor
