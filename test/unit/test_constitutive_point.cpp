#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "eos/eos_variant.hpp"
#include "kokkos_types.hpp"
#include "radiation/constitutive_point.hpp"

namespace {

namespace state_var = athelas::radiation::detail::state_var;
using athelas::radiation::detail::constitutive_point;
using athelas::radiation::detail::point_from_energy;

// No ionization: the Saha slots are never read.
struct NoSaha {
  void fill(double * /*lambda*/, int /*i*/, int /*q*/) const {}
};

} // namespace

TEST_CASE("Constitutive points of a cell with a steep internal energy",
          "[radiation][constitutive]") {
  // One P1 cell (index 1, between two unused cells) on two-point
  // Gauss-Legendre nodes. Points 0 and 3 are the faces, 1 and 2 the nodes.
  // The specific internal energy falls by a factor 4 across the cell, so its
  // linear extrapolation to the right face is negative:
  //   e_right = e_2 + 0.366 (e_2 - e_1) = 1 - 1.098 < 0.
  constexpr int nq = 2;
  constexpr int cell = 1;
  constexpr double e_left_node = 4.0;
  constexpr double e_right_node = 1.0;

  athelas::AthelasArray3D<double> phi("constitutive phi", 3, nq + 2, nq);
  athelas::AthelasArray3D<double> u("constitutive state", 3, nq,
                                    state_var::nvars);
  auto phi_h = Kokkos::create_mirror_view(phi);
  auto u_h = Kokkos::create_mirror_view(u);
  const double sqrt_three = std::sqrt(3.0);
  for (int i = 0; i < 3; ++i) {
    phi_h(i, 0, 0) = 0.5 * (1.0 + sqrt_three);
    phi_h(i, 0, 1) = 0.5 * (1.0 - sqrt_three);
    phi_h(i, 1, 0) = 1.0;
    phi_h(i, 1, 1) = 0.0;
    phi_h(i, 2, 0) = 0.0;
    phi_h(i, 2, 1) = 1.0;
    phi_h(i, 3, 0) = 0.5 * (1.0 - sqrt_three);
    phi_h(i, 3, 1) = 0.5 * (1.0 + sqrt_three);
    for (int q = 0; q < nq; ++q) {
      u_h(i, q, state_var::specific_volume) = 1.0;
      u_h(i, q, state_var::velocity) = 0.0;
      u_h(i, q, state_var::total_energy) =
          (q == 0) ? e_left_node : e_right_node;
    }
  }

  const athelas::eos::EOS eos = athelas::eos::IdealGas(5.0 / 3.0);
  const NoSaha saha;
  // Without ionization, the temperature of a node comes from its own energy.
  const auto temperature = [&](const int p) {
    return point_from_energy(eos, phi_h, u_h, saha, false, 0.0, cell, p, nq)
        .temperature;
  };
  const auto point = [&](const int q, const bool boundary_face) {
    return constitutive_point(eos, phi_h, u_h, saha, false, temperature, cell,
                              q, nq, boundary_face);
  };
  const auto right_node =
      point_from_energy(eos, phi_h, u_h, saha, false, 0.0, cell, nq, nq);
  REQUIRE(right_node.admissible);

  // For an ideal gas T is proportional to e, so the ln T extrapolation to a
  // face gives e_face = e_near (e_near / e_far)^w with w = (sqrt(3) - 1) / 2,
  // the weight of the extrapolation.
  const double w = 0.5 * (sqrt_three - 1.0);

  SECTION("nodes keep their own state") {
    CHECK(point(1, false).sie == Catch::Approx(e_left_node));
    CHECK(point(2, false).sie == Catch::Approx(e_right_node));
  }

  SECTION("an interior face takes its temperature from ln T at the nodes") {
    // The linear extrapolation of e to the right face is negative.
    const auto extrapolated =
        point_from_energy(eos, phi_h, u_h, saha, false, 0.0, cell, nq + 1, nq);
    REQUIRE(extrapolated.sie < 0.0);

    const auto right = point(nq + 1, false);
    CHECK(right.admissible);
    CHECK(right.sie == Catch::Approx(e_right_node *
                                     std::pow(e_right_node / e_left_node, w)));
    CHECK(right.temperature < right_node.temperature);
    CHECK(right.temperature > 0.0);

    const auto left = point(0, false);
    CHECK(left.admissible);
    CHECK(left.sie ==
          Catch::Approx(e_left_node * std::pow(e_left_node / e_right_node, w)));
  }

  SECTION("an interior face with a non-positive density takes its node's "
          "state") {
    // The linear trace of tau to the right face is negative:
    // 0.2 + w (0.2 - 1) < 0.
    u_h(cell, 0, state_var::specific_volume) = 1.0;
    u_h(cell, 1, state_var::specific_volume) = 0.2;
    const auto node =
        point_from_energy(eos, phi_h, u_h, saha, false, 0.0, cell, nq, nq);
    const auto face = point(nq + 1, false);
    CHECK(face.admissible);
    CHECK(face.rho == node.rho);
    CHECK(face.temperature == node.temperature);
  }

  SECTION("a boundary face takes its node's state without extrapolation") {
    const auto face = point(nq + 1, true);
    CHECK(face.admissible);
    CHECK(face.temperature == right_node.temperature);
    CHECK(face.sie == right_node.sie);
    // The left face has an admissible extrapolation, but as a boundary face
    // it still takes the state of its node.
    CHECK(point(0, true).sie == Catch::Approx(e_left_node));
  }

  SECTION("a node with an inadmissible state stays inadmissible") {
    u_h(cell, 1, state_var::total_energy) = -1.0;
    CHECK_FALSE(point(2, false).admissible);
    // A face that takes that node's state is admissible: the node is checked
    // at its own point.
    CHECK(point(nq + 1, true).admissible);
  }
}
