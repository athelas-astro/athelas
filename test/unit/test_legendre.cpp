#include <catch2/catch_test_macros.hpp>

#include "nodal_basis.hpp"
#include "test_utils.hpp"

TEST_CASE("Legendre polynomial derivatives match closed forms", "[legendre]") {
  struct Case {
    int n; // degree
    int q; // derivative order
    double x;
    double expected;
  };
  // P_1 = x, P_2 = (3x^2 - 1) / 2, P_3 = (5x^3 - 3x) / 2. At x = 1 the q-th
  // derivative of P_n is (n + q)! / (2^q q! (n - q)!).
  constexpr Case cases[] = {
      {.n = 2, .q = 0, .x = 0.5, .expected = -0.125}, // P_2(1/2)
      {.n = 3, .q = 0, .x = 1.0, .expected = 1.0}, // P_n(1) = 1
      {.n = 1, .q = 1, .x = 0.5, .expected = 1.0}, // d P_1 = 1
      {.n = 2, .q = 1, .x = 0.5, .expected = 1.5}, // d P_2 = 3x
      {.n = 3, .q = 1, .x = 1.0, .expected = 6.0}, // d P_3 = (15x^2 - 3) / 2
      {.n = 2, .q = 2, .x = -0.5, .expected = 3.0}, // d^2 P_2 = 3
      {.n = 3, .q = 2, .x = 0.5, .expected = 7.5}, // d^2 P_3 = 15x
      {.n = 3, .q = 3, .x = 0.123, .expected = 15.0}, // d^3 P_3 = 15
      {.n = 2, .q = 3, .x = 0.5, .expected = 0.0}, // q > n
      {.n = 4, .q = 2, .x = 1.0, .expected = 45.0}, // 6! / (4 2! 2!)
      {.n = 5, .q = 1, .x = 1.0, .expected = 15.0}, // n (n + 1) / 2
  };
  for (const auto &c : cases) {
    INFO("n = " << c.n << ", q = " << c.q << ", x = " << c.x);
    REQUIRE(
        soft_equal(athelas::basis::d_legendre_n3(c.n, c.q, c.x), c.expected));
  }
}
