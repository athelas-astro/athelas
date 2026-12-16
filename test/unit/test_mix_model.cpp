#include <cmath>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "kokkos_types.hpp"
#include "math/quadrature.hpp"
#include "mixing/mix_model.hpp"
#include "radiation/rad_utilities.hpp"
#include "utils/constants.hpp"

using athelas::AthelasArray1D;
using athelas::AthelasArray2D;
using athelas::AthelasArray3D;
using athelas::mixing::growth_rate;
using athelas::mixing::kappa_source;
using athelas::mixing::MixConstants;

namespace {

// Integrate dkappa/dt = kappa_source(...) with classical RK4.
auto integrate_kappa(const MixConstants &constants, const double kappa0,
                     const double gamma, const double cs, const double length,
                     const double t_end, const int nsteps) -> double {
  const double dt = t_end / nsteps;
  const auto f = [&](const double kappa) {
    return kappa_source(constants, kappa, gamma, cs, length);
  };
  double kappa = kappa0;
  for (int n = 0; n < nsteps; ++n) {
    const double k1 = f(kappa);
    const double k2 = f(kappa + 0.5 * dt * k1);
    const double k3 = f(kappa + 0.5 * dt * k2);
    const double k4 = f(kappa + dt * k3);
    kappa += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
  }
  return kappa;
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

/**
 * Host arrays of an affine 1D DG mesh, in the layout growth_rate reads. The
 * density rho(cell, x) sets dm_deta = sqrt(g) rho h at the nodes.
 */
struct GrowthSetup {
  int nx;
  int nq;
  bool spherical;
  std::vector<double> edges;
  std::vector<double> nodes; // reference nodes on [-1/2, 1/2]
  AthelasArray3D<double> phi;
  AthelasArray3D<double> dphi;
  AthelasArray2D<double> inv_jacobian;
  AthelasArray2D<double> dm_deta;
  AthelasArray2D<double> sqrt_gm;
  AthelasArray1D<double> dr;
  AthelasArray1D<double> mass;
  AthelasArray2D<double> ln_rho;
  AthelasArray2D<double> pressure;
  std::vector<double> weights;

  GrowthSetup(const int nx_in, const int nq_in, const bool spherical_in,
              const double left, const double right)
      : nx(nx_in), nq(nq_in), spherical(spherical_in), edges(nx_in + 1),
        nodes(nq_in), phi("phi", nx_in, nq_in + 2, nq_in),
        dphi("dphi", nx_in, nq_in + 2, nq_in),
        inv_jacobian("inv_jacobian", nx_in, nq_in + 2),
        dm_deta("dm_deta", nx_in, nq_in), sqrt_gm("sqrt_gm", nx_in, nq_in + 2),
        dr("dr", nx_in), mass("mass", nx_in), ln_rho("ln_rho", nx_in, nq_in),
        pressure("pressure", nx_in, nq_in), weights(nq_in) {
    athelas::math::quadrature::lg_quadrature(nq, nodes, weights);
    for (int f = 0; f <= nx; ++f) {
      edges[f] = left + (right - left) * static_cast<double>(f) / nx;
    }
    std::vector<double> points(nq + 2);
    points[0] = -0.5;
    points[nq + 1] = 0.5;
    for (int q = 0; q < nq; ++q) {
      points[q + 1] = nodes[q];
    }
    for (int i = 0; i < nx; ++i) {
      const double h = edges[i + 1] - edges[i];
      dr(i) = h;
      for (int point = 0; point < nq + 2; ++point) {
        const double r = center(i) + h * points[point];
        inv_jacobian(i, point) = 1.0 / h;
        sqrt_gm(i, point) = spherical ? r * r : 1.0;
        for (int j = 0; j < nq; ++j) {
          phi(i, point, j) = lagrange_value(nodes, j, points[point]);
          dphi(i, point, j) = lagrange_derivative(nodes, j, points[point]);
        }
      }
    }
  }

  [[nodiscard]] auto center(const int i) const -> double {
    return 0.5 * (edges[i] + edges[i + 1]);
  }

  [[nodiscard]] auto coordinate(const int i, const int q) const -> double {
    return center(i) + dr(i) * nodes[q];
  }

  // Set the density and the mass measures from rho(cell, x).
  template <typename Density>
  void set_density(const Density &rho) {
    for (int i = 0; i < nx; ++i) {
      mass(i) = 0.0;
      for (int q = 0; q < nq; ++q) {
        const double x = coordinate(i, q);
        const double value = rho(i, x);
        ln_rho(i, q) = std::log(value);
        dm_deta(i, q) = sqrt_gm(i, q + 1) * value * dr(i);
        mass(i) += weights[q] * dm_deta(i, q);
      }
    }
  }

  [[nodiscard]] auto gamma(const int i, const int q) const -> double {
    return growth_rate(i, q, nq, ln_rho, pressure, phi, dphi, inv_jacobian,
                       dm_deta, sqrt_gm, dr, mass);
  }
};

// Largest nodal error of Gamma for a smooth Rayleigh-Taylor unstable profile,
// over the cells with two neighbors.
auto smooth_growth_error(const int nx, const int nq, const bool spherical)
    -> double {
  GrowthSetup setup(nx, nq, spherical, 1.0, 2.0);
  // rho decreases outward and P increases outward: -P' rho' > 0.
  const auto rho = [](const double x) { return 2.0 + std::cos(x); };
  const auto drho = [](const double x) { return -std::sin(x); };
  const auto p = [](const double x) { return 1.0 + x * x; };
  const auto dp = [](const double x) { return 2.0 * x; };
  setup.set_density([&](int /*cell*/, const double x) { return rho(x); });
  for (int i = 0; i < nx; ++i) {
    for (int q = 0; q < nq; ++q) {
      setup.pressure(i, q) = p(setup.coordinate(i, q));
    }
  }
  double error = 0.0;
  for (int i = 1; i < nx - 1; ++i) {
    for (int q = 0; q < nq; ++q) {
      const double x = setup.coordinate(i, q);
      const double exact = std::sqrt(-dp(x) * drho(x)) / rho(x);
      error = std::max(error, std::abs(setup.gamma(i, q) - exact));
    }
  }
  return error;
}

} // namespace

TEST_CASE("Kappa growth matches the analytic solution", "[mix]") {
  // With D = 0 and a fixed growth rate Gamma,
  // dkappa/dt = (A + B kappa) Gamma gives
  // kappa(t) = (A / B) (exp(B Gamma t) - 1) from kappa(0) = 0.
  const MixConstants constants{.A = 1.0e-3, .B = 2.5, .C = 0.2, .D = 0.0};
  const double gamma = 1.5;
  const double t_end = 2.0;
  const double kappa =
      integrate_kappa(constants, 0.0, gamma, 1.0, 1.0, t_end, 4000);
  const double exact =
      (constants.A / constants.B) * std::expm1(constants.B * gamma * t_end);
  REQUIRE(kappa == Catch::Approx(exact).epsilon(1.0e-10));
}

TEST_CASE("Kappa decays exponentially in a stable region", "[mix]") {
  // With no instability, dkappa/dt = -D kappa c_s / l.
  const MixConstants constants{.A = 1.0e-3, .B = 2.5, .C = 0.2, .D = 2.0};
  const double cs = 3.0;
  const double length = 1.5;
  const double t_end = 0.7;
  const double kappa0 = 0.05;
  const double kappa =
      integrate_kappa(constants, kappa0, 0.0, cs, length, t_end, 4000);
  const double exact = kappa0 * std::exp(-constants.D * cs / length * t_end);
  REQUIRE(kappa == Catch::Approx(exact).epsilon(1.0e-10));
}

TEST_CASE("Growth rate at an accelerated contact", "[mix]") {
  // A density jump rho_heavy -> rho_light at a face, with P linear in the
  // enclosed mass, P = P0 + c m. Then dP/dm = c on both sides (P has a kink
  // in radius, but not in mass), so g = -c is the same in every cell. The
  // log density jump counts in the two cells next to the face, over the span
  // h_{i-1}/2 + h_i + h_{i+1}/2 = 2 h, and the growth rate there is
  // sqrt(g ln(rho_light / rho_heavy) / (2 h)). Every other cell has a
  // uniform density and no growth.
  constexpr int nx = 8;
  constexpr int step = 4; // the jump is at the left face of cell 4
  constexpr double rho_heavy = 1000.0;
  constexpr double rho_light = 1.0;
  constexpr double c = 2.0; // dP/dm > 0: the interface decelerates
  for (int nq = 1; nq <= 4; ++nq) {
    GrowthSetup setup(nx, nq, false, 0.0, 1.0);
    setup.set_density([&](const int cell, double /*x*/) {
      return cell < step ? rho_heavy : rho_light;
    });
    // P = P0 + c m(x), with m the enclosed mass at the node.
    double enclosed = 0.0;
    for (int i = 0; i < nx; ++i) {
      const double rho = i < step ? rho_heavy : rho_light;
      for (int q = 0; q < nq; ++q) {
        const double inside = (setup.nodes[q] + 0.5) * setup.dr(i) * rho;
        setup.pressure(i, q) = 1.0 + c * (enclosed + inside);
      }
      enclosed += setup.mass(i);
    }
    const double h = setup.dr(0);
    const double expected =
        std::sqrt(-c * std::log(rho_light / rho_heavy) / (2.0 * h));
    for (int i = 1; i < nx - 1; ++i) {
      for (int q = 0; q < nq; ++q) {
        CAPTURE(nq, i, q);
        if (i == step - 1 || i == step) {
          REQUIRE(setup.gamma(i, q) == Catch::Approx(expected).epsilon(1e-10));
        } else {
          // The square root lifts the roundoff of a uniform density to
          // sqrt(eps) relative to the scale of the rate.
          REQUIRE(setup.gamma(i, q) ==
                  Catch::Approx(0.0).margin(1e-6 * expected));
        }
      }
    }
  }
}

TEST_CASE("Growth rate converges at the order of the DG gradient", "[mix]") {
  // In smooth flow the face jumps are O(h^(p+1)), so the growth rate keeps
  // the O(h^p) accuracy of the DG gradient (p >= 1). With nq = 1 it is a
  // central difference (second order).
  for (const bool spherical : {false, true}) {
    for (int nq = 1; nq <= 4; ++nq) {
      const int expected = nq == 1 ? 2 : nq - 1;
      const double coarse = smooth_growth_error(64, nq, spherical);
      const double fine = smooth_growth_error(128, nq, spherical);
      const double order = std::log2(coarse / fine);
      CAPTURE(spherical, nq, coarse, fine, order);
      REQUIRE(order > expected - 0.2);
    }
  }
}

TEST_CASE("Trapped radiation weight and effective sound speed", "[mix]") {
  using athelas::radiation::effective_sound_speed;
  using athelas::radiation::trapped_radiation;
  constexpr double c = athelas::constants::c_cgs;

  SECTION("Isotropic radiation is fully trapped with P = E / 3") {
    const auto rad = trapped_radiation(3.0, 0.0);
    REQUIRE(rad.weight == 1.0);
    REQUIRE(rad.pressure == Catch::Approx(1.0).epsilon(1e-14));
  }
  SECTION("Free-streaming radiation does not move with the gas") {
    const auto rad = trapped_radiation(2.0, c * 2.0);
    REQUIRE(rad.weight == 0.0);
  }
  SECTION("Partial trapping") {
    const auto rad = trapped_radiation(1.0, 0.25 * c);
    REQUIRE(rad.weight == Catch::Approx(0.75).epsilon(1e-14));
  }
  SECTION("Effective sound speed adds the trapped radiation") {
    const double cs = 2.0;
    const double rho = 3.0;
    REQUIRE(effective_sound_speed(cs, rho, {.pressure = 5.0, .weight = 0.0}) ==
            cs);
    const double expected = std::sqrt((cs * cs) + (4.0 / 3.0) * 5.0 / rho);
    REQUIRE(effective_sound_speed(cs, rho, {.pressure = 5.0, .weight = 1.0}) ==
            Catch::Approx(expected).epsilon(1e-14));
  }
}

TEST_CASE("Realizable stress factor", "[mix]") {
  using athelas::mixing::realizable_stress_factor;
  const double turbulent = 3.0; // rho kappa c_s^2
  SECTION("Inside the bounds the stress is unchanged") {
    REQUIRE(realizable_stress_factor(1.0, 0.5, turbulent) == 1.0);
    REQUIRE(realizable_stress_factor(1.0, -1.5, turbulent) == 1.0);
    REQUIRE(realizable_stress_factor(1.0, 0.0, turbulent) == 1.0);
  }
  SECTION("Positive strain: sigma <= rho kappa c_s^2 / 3") {
    const double f = realizable_stress_factor(1.0, 4.0, turbulent);
    REQUIRE(f * 1.0 * 4.0 == Catch::Approx(turbulent / 3.0).epsilon(1e-15));
  }
  SECTION("Negative strain: sigma >= -2 rho kappa c_s^2 / 3") {
    const double f = realizable_stress_factor(2.0, -5.0, turbulent);
    REQUIRE(f * 2.0 * -5.0 ==
            Catch::Approx(-2.0 * turbulent / 3.0).epsilon(1e-15));
  }
}
