#include <algorithm>
#include <cmath>

#include <catch2/catch_test_macros.hpp>

#include "eos/eos_variant.hpp"
#include "limiters/characteristic_decomposition.hpp"
#include "test_utils.hpp"

namespace {

template <class M>
auto matrix_product_entry(M A, M B, const int i, const int j, const int n,
                          double &absolute_sum) -> double {
  double sum = 0.0;
  absolute_sum = 0.0;
  for (int k = 0; k < n; ++k) {
    const double product = A(i, k) * B(k, j);
    sum += product;
    absolute_sum += std::abs(product);
  }
  return sum;
}

template <class M>
void require_inverse_pair(M R, M R_inv, const int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double expected = (i == j) ? 1.0 : 0.0;
      double absolute_sum = 0.0;
      const double actual =
          matrix_product_entry(R_inv, R, i, j, n, absolute_sum);
      const double scale = std::max(1.0, absolute_sum);
      INFO("row=" << i << " column=" << j << " actual=" << actual
                  << " scale=" << scale);
      REQUIRE(std::abs(actual - expected) <= 1.0e-12 * scale);
    }
  }
}

} // namespace

TEST_CASE("Hydro characteristic decomposition is invertible", "[limiters]") {
  using athelas::compute_characteristic_decomposition;
  using athelas::eos::EOS;
  using athelas::eos::IdealGas;

  Kokkos::View<double *, Kokkos::HostSpace> U("U", 3);
  Kokkos::View<double **, Kokkos::HostSpace> R("R", 3, 3);
  Kokkos::View<double **, Kokkos::HostSpace> R_inv("R_inv", 3, 3);
  const EOS eos = IdealGas(5.0 / 3.0);

  U(0) = 0.25;
  U(1) = 1.0e7;
  U(2) = 3.0e15;

  athelas::eos::EOSLambda lambda;
  lambda.ptr()[athelas::eos::EOS_LAMBDA_TEMPERATURE] = 1.0e8;
  compute_characteristic_decomposition(U, R, R_inv, eos, lambda.ptr());
  REQUIRE(R(1, 1) > 0.0);
  REQUIRE(R(1, 2) < 0.0);
  require_inverse_pair(R, R_inv, 3);
}

TEST_CASE("Hydro eigenvectors diagonalize the internal-energy system",
          "[limiters]") {
  using namespace athelas;
  Kokkos::View<double *, Kokkos::HostSpace> U("U", 3);
  Kokkos::View<double **, Kokkos::HostSpace> R("R", 3, 3);
  Kokkos::View<double **, Kokkos::HostSpace> R_inv("R_inv", 3, 3);
  const eos::EOS model = eos::IdealGas(5.0 / 3.0);
  eos::EOSLambda lambda;
  constexpr double tau = 0.25;
  constexpr double temperature = 1.0e8;
  lambda.data[eos::EOS_LAMBDA_TEMPERATURE] = temperature;
  const double sie = eos::sie_from_density_temperature(
      model, 1.0 / tau, temperature, lambda.ptr());
  U(0) = tau;
  U(1) = 3.0e8;
  U(2) = sie;
  compute_characteristic_decomposition(U, R, R_inv, model, lambda.ptr());

  // Lagrangian system in (tau, v, e):
  //   tau_t - v_m = 0,  v_t + p_m = 0,  e_t + p v_m = 0.
  const auto pressure = [&](const double t, const double e) {
    return eos::pressure_from_density_temperature(
        model, 1.0 / t,
        eos::temperature_from_density_sie(model, 1.0 / t, e, lambda.ptr()),
        lambda.ptr());
  };

  const double p = pressure(tau, sie);
  const double dt = 1.0e-6 * tau;
  const double de = 1.0e-6 * sie;
  const double p_tau =
      (pressure(tau + dt, sie) - pressure(tau - dt, sie)) / (2.0 * dt);
  const double p_e =
      (pressure(tau, sie + de) - pressure(tau, sie - de)) / (2.0 * de);
  const double A[3][3] = {{0.0, -1.0, 0.0}, {p_tau, 0.0, p_e}, {0.0, p, 0.0}};
  for (int column = 0; column < 3; ++column) {
    // The eigenvalue is the velocity row over the specific-volume row.
    double eigenvalue = 0.0;
    if (R(0, column) != 0.0) {
      eigenvalue = -R(1, column) / R(0, column);
    }
    for (int row = 0; row < 3; ++row) {
      double image = 0.0;
      for (int k = 0; k < 3; ++k) {
        image += A[row][k] * R(k, column);
      }
      const double scale = std::abs(p_tau) + std::abs(p_e * p) +
                           std::abs(p * R(1, column)) + 1.0;
      INFO("row=" << row << " column=" << column);
      REQUIRE(std::abs(image - eigenvalue * R(row, column)) <= 1.0e-6 * scale);
    }
  }

  // The eigenvectors do not depend on the velocity.
  Kokkos::View<double **, Kokkos::HostSpace> R_still("R_still", 3, 3);
  Kokkos::View<double **, Kokkos::HostSpace> L_still("L_still", 3, 3);
  U(1) = 0.0;
  compute_characteristic_decomposition(U, R_still, L_still, model,
                                       lambda.ptr());
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      REQUIRE(R_still(row, column) == R(row, column));
    }
  }
}

TEST_CASE("Radiation characteristic decomposition is invertible",
          "[limiters]") {
  using athelas::compute_characteristic_decomposition;
  using athelas::constants::c_cgs;
  using athelas::eos::EOS;
  using athelas::eos::IdealGas;

  Kokkos::View<double *, Kokkos::HostSpace> U("U", 2);
  Kokkos::View<double **, Kokkos::HostSpace> R("R", 2, 2);
  Kokkos::View<double **, Kokkos::HostSpace> R_inv("R_inv", 2, 2);
  const EOS eos = IdealGas(5.0 / 3.0);

  U(0) = 1.0e12;
  U(1) = 0.2 * c_cgs * U(0);

  athelas::eos::EOSLambda lambda;
  compute_characteristic_decomposition(U, R, R_inv, eos, lambda.ptr());
  REQUIRE(R(1, 0) < 0.0);
  REQUIRE(R(1, 1) > 0.0);
  require_inverse_pair(R, R_inv, 2);
}

TEST_CASE("Hydro characteristic decomposition supports a barotropic EOS",
          "[limiters]") {
  using namespace athelas;
  Kokkos::View<double *, Kokkos::HostSpace> U("U", 3);
  Kokkos::View<double **, Kokkos::HostSpace> R("R", 3, 3);
  Kokkos::View<double **, Kokkos::HostSpace> R_inv("R_inv", 3, 3);
  const eos::EOS model = eos::Polytropic(2.0e13, 1.5);
  eos::EOSLambda lambda;

  U(0) = 0.25;
  U(1) = 1.0e7;
  U(2) = 3.0e15;
  lambda.data[eos::EOS_LAMBDA_TEMPERATURE] =
      eos::temperature_from_conserved(model, U(0), U(1), U(2), lambda.ptr());

  compute_characteristic_decomposition(U, R, R_inv, model, lambda.ptr());

  // The zero-speed field changes the energy only. Its scale is free.
  REQUIRE(R(0, 0) == 0.0);
  REQUIRE(R(1, 0) == 0.0);
  REQUIRE(R(2, 0) != 0.0);
  require_inverse_pair(R, R_inv, 3);
}
