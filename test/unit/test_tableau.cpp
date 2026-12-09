#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "timestepper/tableau.hpp"

namespace {

using athelas::MethodID;
using athelas::MethodType;
using athelas::RKTableau;

struct NamedMethod {
  MethodID id;
  const char *name;
  // The conditions hold to this tolerance. EX_SSPRK54 is given with the
  // digits of its published coefficients.
  double tolerance = 1.0e-14;
};

const std::array methods{
    NamedMethod{MethodID::EX_SSPRK11, "EX_SSPRK11"},
    NamedMethod{MethodID::EX_SSPRK22, "EX_SSPRK22"},
    NamedMethod{MethodID::EX_SSPRK33, "EX_SSPRK33"},
    NamedMethod{MethodID::EX_SSPRK54, "EX_SSPRK54", 1.0e-10},
    NamedMethod{MethodID::EX_SSPRK52, "EX_SSPRK52"},
    NamedMethod{MethodID::EX_SSPRK53, "EX_SSPRK53"},
    NamedMethod{MethodID::IMEX_SSPRK11, "IMEX_SSPRK11"},
    NamedMethod{MethodID::IMEX_SSPRK22_DIRK, "IMEX_SSPRK22_DIRK"},
    NamedMethod{MethodID::IMEX_ARK32_ESDIRK, "IMEX_ARK32_ESDIRK"},
    NamedMethod{MethodID::IMEX_PDARS_ESDIRK, "IMEX_PDARS_ESDIRK"},
    NamedMethod{MethodID::IMEX_ARS222, "IMEX_ARS222"},
    NamedMethod{MethodID::IMEX_ARS443, "IMEX_ARS443"},
};

// A dense copy of one tableau, with c the row sums of A.
struct Dense {
  int s;
  std::vector<std::vector<double>> a;
  std::vector<double> b;
  std::vector<double> c;
};

auto dense(const RKTableau &t, const int stages) -> Dense {
  Dense d{.s = stages,
          .a = std::vector<std::vector<double>>(
              stages, std::vector<double>(stages, 0.0)),
          .b = std::vector<double>(stages, 0.0),
          .c = std::vector<double>(stages, 0.0)};
  for (int i = 0; i < stages; ++i) {
    d.b[i] = t.b_i(i);
    for (int j = 0; j < stages; ++j) {
      d.a[i][j] = t.a_ij(i, j);
      d.c[i] += d.a[i][j];
    }
  }
  return d;
}

// sum_i b_i x_i
auto dot(const std::vector<double> &b, const std::vector<double> &x) -> double {
  double sum = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    sum += b[i] * x[i];
  }
  return sum;
}

auto times(const std::vector<double> &x, const std::vector<double> &y)
    -> std::vector<double> {
  std::vector<double> z(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    z[i] = x[i] * y[i];
  }
  return z;
}

auto apply(const Dense &t, const std::vector<double> &x)
    -> std::vector<double> {
  std::vector<double> y(t.s, 0.0);
  for (int i = 0; i < t.s; ++i) {
    for (int j = 0; j < t.s; ++j) {
      y[i] += t.a[i][j] * x[j];
    }
  }
  return y;
}

// The order conditions of one Runge-Kutta tableau, up to order 4.
void check_order_conditions(const Dense &t, const int order, const double tol) {
  const std::vector<double> one(t.s, 1.0);
  const auto &b = t.b;
  const auto &c = t.c;
  REQUIRE(std::abs(dot(b, one) - 1.0) < tol);
  if (order >= 2) {
    REQUIRE(std::abs(dot(b, c) - 1.0 / 2.0) < tol);
  }
  if (order >= 3) {
    REQUIRE(std::abs(dot(b, times(c, c)) - 1.0 / 3.0) < tol);
    REQUIRE(std::abs(dot(b, apply(t, c)) - 1.0 / 6.0) < tol);
  }
  if (order >= 4) {
    REQUIRE(std::abs(dot(b, times(c, times(c, c))) - 1.0 / 4.0) < tol);
    REQUIRE(std::abs(dot(times(b, c), apply(t, c)) - 1.0 / 8.0) < tol);
    REQUIRE(std::abs(dot(b, apply(t, times(c, c))) - 1.0 / 12.0) < tol);
    REQUIRE(std::abs(dot(b, apply(t, apply(t, c))) - 1.0 / 24.0) < tol);
  }
}

// The coupling conditions of an additive pair, up to order 3: every
// condition of order p with the b, A and c of either tableau.
void check_coupling_conditions(const Dense &ex, const Dense &im,
                               const int order, const double tol) {
  const std::array<const Dense *, 2> parts{&ex, &im};
  if (order >= 2) {
    for (const auto *x : parts) {
      for (const auto *y : parts) {
        REQUIRE(std::abs(dot(x->b, y->c) - 1.0 / 2.0) < tol);
      }
    }
  }
  if (order >= 3) {
    for (const auto *x : parts) {
      for (const auto *y : parts) {
        for (const auto *z : parts) {
          REQUIRE(std::abs(dot(x->b, times(y->c, z->c)) - 1.0 / 3.0) < tol);
          REQUIRE(std::abs(dot(x->b, apply(*y, z->c)) - 1.0 / 6.0) < tol);
        }
      }
    }
  }
}

// R(infinity) = 1 - b^T A^-1 e of an implicit tableau whose first stage is
// explicit (first row and column zero): the stages 1..s-1 form a
// lower-triangular DIRK with a nonsingular A.
auto stability_at_infinity(const Dense &t) -> double {
  const int n = t.s - 1;
  std::vector<double> x(n, 0.0); // A' x = e
  for (int i = 0; i < n; ++i) {
    double sum = 1.0;
    for (int j = 0; j < i; ++j) {
      sum -= t.a[i + 1][j + 1] * x[j];
    }
    x[i] = sum / t.a[i + 1][i + 1];
  }
  double r = 1.0;
  for (int i = 0; i < n; ++i) {
    r -= t.b[i + 1] * x[i];
  }
  return r;
}

} // namespace

TEST_CASE("Runge-Kutta tableaux satisfy their order conditions",
          "[timestepper][tableau]") {
  for (const auto &method : methods) {
    INFO(method.name);
    const double tol = method.tolerance;
    const auto integrator = athelas::create_tableau(method.id);
    const int s = integrator.num_stages;
    const bool imex = integrator.method == MethodType::IMEX;

    REQUIRE(integrator.explicit_tableau.num_stages == s);
    REQUIRE(integrator.explicit_tableau.order == integrator.explicit_order);
    REQUIRE(integrator.implicit_tableau.order == integrator.implicit_order);

    const auto ex = dense(integrator.explicit_tableau, s);
    for (int i = 0; i < s; ++i) {
      // The stored c is the row sum of A.
      REQUIRE(std::abs(integrator.explicit_tableau.c_i(i) - ex.c[i]) < tol);
      for (int j = i; j < s; ++j) {
        REQUIRE(ex.a[i][j] == 0.0); // strictly lower triangular
      }
    }
    check_order_conditions(ex, integrator.explicit_order, tol);

    // An explicit method carries a placeholder implicit tableau.
    if (imex) {
      REQUIRE(integrator.implicit_tableau.num_stages == s);
      const auto im = dense(integrator.implicit_tableau, s);
      for (int i = 0; i < s; ++i) {
        REQUIRE(std::abs(integrator.implicit_tableau.c_i(i) - im.c[i]) < tol);
        for (int j = i + 1; j < s; ++j) {
          REQUIRE(im.a[i][j] == 0.0); // lower triangular
        }
      }
      check_order_conditions(im, integrator.implicit_order, tol);
      check_coupling_conditions(
          ex, im,
          std::min(integrator.explicit_order, integrator.implicit_order), tol);
    }
  }
}

TEST_CASE("ARS pairs are globally stiffly accurate and L-stable",
          "[timestepper][tableau]") {
  constexpr double tol = 1.0e-14;
  for (const auto id : {MethodID::IMEX_ARS222, MethodID::IMEX_ARS443}) {
    const auto integrator = athelas::create_tableau(id);
    const int s = integrator.num_stages;
    const auto ex = dense(integrator.explicit_tableau, s);
    const auto im = dense(integrator.implicit_tableau, s);
    for (int j = 0; j < s; ++j) {
      // b is the last row of A in both parts.
      REQUIRE(ex.b[j] == ex.a[s - 1][j]);
      REQUIRE(im.b[j] == im.a[s - 1][j]);
      // The implicit first column is zero: no stiff rate at U^n.
      REQUIRE(im.a[j][0] == 0.0);
    }
    REQUIRE(std::abs(stability_at_infinity(im)) < tol);
  }
}
