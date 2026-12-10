#include <array>
#include <cmath>
#include <utility>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "math/sipg.hpp"

namespace {

using athelas::sipg::ArithmeticAverage;
using athelas::sipg::FaceAverage;
using athelas::sipg::HarmonicAverage;

// Faces (K_L, h_L, K_R, h_R): matched, a conductivity contrast, a width
// contrast, and both.
struct Face {
  double k_left;
  double h_left;
  double k_right;
  double h_right;
};
constexpr std::array faces{
    Face{.k_left = 2.0, .h_left = 0.5, .k_right = 2.0, .h_right = 0.5},
    Face{.k_left = 3.0, .h_left = 0.5, .k_right = 0.01, .h_right = 0.5},
    Face{.k_left = 1.0, .h_left = 0.1, .k_right = 1.0, .h_right = 0.8},
    Face{.k_left = 0.2, .h_left = 1.3, .k_right = 7.0, .h_right = 0.25},
};

template <typename Average>
auto coefficients(const Face &f, const int nq) -> FaceAverage {
  return Average::coefficients(f.k_left, f.h_left, f.k_right, f.h_right, nq);
}

auto swapped(const Face &f) -> Face {
  return {.k_left = f.k_right,
          .h_left = f.h_right,
          .k_right = f.k_left,
          .h_right = f.h_left};
}

// The coercivity bound 2 max_s(wk_s^2 / (K_s h_s)) of a face, over the sides
// with K_s > 0.
auto coercivity_bound(const Face &f, const FaceAverage &a) -> double {
  double bound = 0.0;
  if (f.k_left > 0.0) {
    bound = std::max(bound, a.wk_left * a.wk_left / (f.k_left * f.h_left));
  }
  if (f.k_right > 0.0) {
    bound = std::max(bound, a.wk_right * a.wk_right / (f.k_right * f.h_right));
  }
  return 2.0 * bound;
}

template <typename Average>
void check_common_properties() {
  for (const auto &f : faces) {
    for (int nq = 1; nq <= 4; ++nq) {
      INFO("K_L = " << f.k_left << ", h_L = " << f.h_left << ", K_R = "
                    << f.k_right << ", h_R = " << f.h_right << ", nq = " << nq);
      const auto a = coefficients<Average>(f, nq);
      const auto b = coefficients<Average>(swapped(f), nq);

      // wk = omega K with omega in [0, 1].
      REQUIRE(a.wk_left >= 0.0);
      REQUIRE(a.wk_left <= f.k_left * (1.0 + 1.0e-15));
      REQUIRE(a.wk_right >= 0.0);
      REQUIRE(a.wk_right <= f.k_right * (1.0 + 1.0e-15));

      // Exchanging the sides exchanges the side coefficients.
      REQUIRE(b.wk_left == Catch::Approx(a.wk_right).epsilon(1.0e-14));
      REQUIRE(b.wk_right == Catch::Approx(a.wk_left).epsilon(1.0e-14));
      REQUIRE(b.conductance == Catch::Approx(a.conductance).epsilon(1.0e-14));

      // Above P0 the penalty covers the trace terms of both sides.
      if (nq > 1) {
        REQUIRE(a.conductance >= coercivity_bound(f, a) * (1.0 - 1.0e-14));
      }
    }
  }
}

// Directional derivatives against a central difference of coefficients.
template <typename Average>
void check_derivative(const Face &f, const int nq) {
  constexpr std::array<std::pair<double, double>, 3> directions{
      {{1.0, 0.0}, {0.0, 1.0}, {0.7, -0.4}}};
  for (const auto &[d_left, d_right] : directions) {
    INFO("direction (" << d_left << ", " << d_right << "), nq = " << nq);
    const double h = 1.0e-6 * std::max(f.k_left, f.k_right);
    const auto plus =
        Average::coefficients(f.k_left + (h * d_left), f.h_left,
                              f.k_right + (h * d_right), f.h_right, nq);
    const auto minus =
        Average::coefficients(f.k_left - (h * d_left), f.h_left,
                              f.k_right - (h * d_right), f.h_right, nq);
    const auto d = Average::derivative(f.k_left, f.h_left, f.k_right, f.h_right,
                                       d_left, d_right, nq);
    REQUIRE(d.wk_left == Catch::Approx((plus.wk_left - minus.wk_left) / (2 * h))
                             .epsilon(1.0e-7)
                             .margin(1.0e-10));
    REQUIRE(d.wk_right ==
            Catch::Approx((plus.wk_right - minus.wk_right) / (2 * h))
                .epsilon(1.0e-7)
                .margin(1.0e-10));
    REQUIRE(d.conductance ==
            Catch::Approx((plus.conductance - minus.conductance) / (2 * h))
                .epsilon(1.0e-7)
                .margin(1.0e-10));
  }
}

// The derivative is linear in the direction, as a Jacobian needs:
// d(a u + b v) = a d(u) + b d(v).
template <typename Average>
void check_linearity(const Face &f, const int nq) {
  const auto d = [&](const double d_left, const double d_right) {
    return Average::derivative(f.k_left, f.h_left, f.k_right, f.h_right, d_left,
                               d_right, nq);
  };
  const auto u = d(1.0, 0.0);
  const auto v = d(0.0, 1.0);
  const auto w = d(0.7, -2.5);
  REQUIRE(w.wk_left ==
          Catch::Approx((0.7 * u.wk_left) - (2.5 * v.wk_left)).margin(1e-14));
  REQUIRE(w.wk_right ==
          Catch::Approx((0.7 * u.wk_right) - (2.5 * v.wk_right)).margin(1e-14));
  REQUIRE(w.conductance ==
          Catch::Approx((0.7 * u.conductance) - (2.5 * v.conductance))
              .margin(1e-14));
}

// The partial derivatives at a face with K = 0 on at least one side, from a
// one-sided difference (K >= 0).
template <typename Average>
void check_partials_at_zero(const Face &f, const int nq) {
  constexpr double h = 1.0e-7;
  const auto base =
      Average::coefficients(f.k_left, f.h_left, f.k_right, f.h_right, nq);
  for (const auto &[d_left, d_right] :
       std::array<std::pair<double, double>, 2>{{{1.0, 0.0}, {0.0, 1.0}}}) {
    INFO("direction (" << d_left << ", " << d_right << "), nq = " << nq);
    const auto plus =
        Average::coefficients(f.k_left + (h * d_left), f.h_left,
                              f.k_right + (h * d_right), f.h_right, nq);
    const auto d = Average::derivative(f.k_left, f.h_left, f.k_right, f.h_right,
                                       d_left, d_right, nq);
    REQUIRE(d.wk_left == Catch::Approx((plus.wk_left - base.wk_left) / h)
                             .epsilon(1.0e-5)
                             .margin(1.0e-9));
    REQUIRE(d.wk_right == Catch::Approx((plus.wk_right - base.wk_right) / h)
                              .epsilon(1.0e-5)
                              .margin(1.0e-9));
    REQUIRE(d.conductance ==
            Catch::Approx((plus.conductance - base.conductance) / h)
                .epsilon(1.0e-5)
                .margin(1.0e-9));
  }
}

} // namespace

TEST_CASE("SIPG harmonic face average", "[sipg][average]") {
  check_common_properties<HarmonicAverage>();

  SECTION("a side with K = 0 blocks the face") {
    const Face f{.k_left = 0.0, .h_left = 0.5, .k_right = 4.0, .h_right = 0.3};
    const auto a = coefficients<HarmonicAverage>(f, 2);
    REQUIRE(a.wk_left == 0.0);
    REQUIRE(a.wk_right == 0.0);
    REQUIRE(a.conductance == 0.0);
  }

  SECTION("derivatives") {
    for (const auto &f : faces) {
      for (int nq = 1; nq <= 3; ++nq) {
        check_derivative<HarmonicAverage>(f, nq);
        check_linearity<HarmonicAverage>(f, nq);
      }
    }
  }

  SECTION("partial derivatives at K = 0") {
    // Both sides at 0: the partials are 0, the face stays blocked. One side at
    // 0: the partials of the blocked face.
    for (const auto &f :
         {Face{.k_left = 0.0, .h_left = 0.5, .k_right = 0.0, .h_right = 0.3},
          Face{.k_left = 0.0, .h_left = 0.5, .k_right = 4.0, .h_right = 0.3}}) {
      for (int nq = 1; nq <= 3; ++nq) {
        check_partials_at_zero<HarmonicAverage>(f, nq);
        check_linearity<HarmonicAverage>(f, nq);
      }
    }
  }
}

TEST_CASE("SIPG arithmetic face average", "[sipg][average]") {
  check_common_properties<ArithmeticAverage>();

  SECTION("P0: the two-point flux of the arithmetic face value") {
    for (const auto &f : faces) {
      const auto a = coefficients<ArithmeticAverage>(f, 1);
      const double k_face = 0.5 * (f.k_left + f.k_right);
      const double distance = 0.5 * (f.h_left + f.h_right);
      REQUIRE(a.conductance == Catch::Approx(k_face / distance));
    }
  }

  SECTION("a side with K = 0 still receives the flux of the other side") {
    const Face f{.k_left = 0.0, .h_left = 0.5, .k_right = 4.0, .h_right = 0.3};
    const auto a = coefficients<ArithmeticAverage>(f, 2);
    REQUIRE(a.wk_left == 0.0);
    REQUIRE(a.wk_right == 2.0);
    REQUIRE(a.conductance == Catch::Approx(4.0 / 0.3));
  }

  SECTION("derivatives") {
    // The faces have a clear max(K / h) branch above P0.
    for (const auto &f : {faces[1], faces[2], faces[3]}) {
      for (int nq = 1; nq <= 3; ++nq) {
        check_derivative<ArithmeticAverage>(f, nq);
      }
    }
    for (const auto &f : faces) {
      for (int nq = 1; nq <= 3; ++nq) {
        check_linearity<ArithmeticAverage>(f, nq);
      }
    }
  }

  SECTION("partial derivatives at K = 0") {
    // One side at 0 has a clear branch. At a tie (both 0) the derivative is
    // that of the right branch.
    const Face one_side{
        .k_left = 0.0, .h_left = 0.5, .k_right = 4.0, .h_right = 0.3};
    for (int nq = 1; nq <= 3; ++nq) {
      check_partials_at_zero<ArithmeticAverage>(one_side, nq);
    }
    const Face both{
        .k_left = 0.0, .h_left = 0.5, .k_right = 0.0, .h_right = 0.3};
    check_partials_at_zero<ArithmeticAverage>(both, 1);
    const auto tie = ArithmeticAverage::derivative(
        both.k_left, both.h_left, both.k_right, both.h_right, 1.0, 2.0, 2);
    REQUIRE(tie.conductance == Catch::Approx(2.0 / both.h_right));
  }
}

TEST_CASE("SIPG face averages agree for uniform K and h", "[sipg][average]") {
  const Face f = faces[0];
  for (int nq = 1; nq <= 4; ++nq) {
    const auto h = coefficients<HarmonicAverage>(f, nq);
    const auto a = coefficients<ArithmeticAverage>(f, nq);
    REQUIRE(h.wk_left == Catch::Approx(a.wk_left));
    REQUIRE(h.wk_right == Catch::Approx(a.wk_right));
    REQUIRE(h.conductance == Catch::Approx(a.conductance));
    REQUIRE(a.conductance == Catch::Approx(f.k_left / f.h_left));
  }
}

TEST_CASE("SIPG face coefficients apply the penalty", "[sipg][average]") {
  const Face f = faces[3];
  constexpr double c_pen = 2.5;
  for (int nq = 1; nq <= 4; ++nq) {
    const auto face = athelas::sipg::face_coefficients<HarmonicAverage>(
        f.k_left, f.h_left, f.k_right, f.h_right, c_pen, nq);
    const auto a = coefficients<HarmonicAverage>(f, nq);
    REQUIRE(face.wk_left == a.wk_left);
    REQUIRE(face.wk_right == a.wk_right);
    REQUIRE(face.eta ==
            athelas::sipg::penalty_coefficient(a.conductance, c_pen, nq));

    const auto derivative =
        athelas::sipg::face_coefficients_derivative<ArithmeticAverage>(
            f.k_left, f.h_left, f.k_right, f.h_right, 1.0, 0.5, c_pen, nq);
    const auto d = ArithmeticAverage::derivative(f.k_left, f.h_left, f.k_right,
                                                 f.h_right, 1.0, 0.5, nq);
    REQUIRE(derivative.eta ==
            athelas::sipg::penalty_coefficient(d.conductance, c_pen, nq));
  }
}
