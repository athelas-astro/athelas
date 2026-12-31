#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "geometry/cell_geometry.hpp"
#include "kokkos_types.hpp"

using athelas::AthelasArray1D;
using athelas::AthelasArray2D;
using athelas::AthelasArray3D;
using athelas::geometry::cell_average_mass;
using athelas::geometry::coordinate_from_volume;
using athelas::geometry::coordinate_volume;
using athelas::geometry::node_coordinate;
using athelas::geometry::shape_function;
using athelas::geometry::sqrt_gm;
using athelas::geometry::volume_centroid;

TEST_CASE("Coordinate maps", "[geometry]") {
  SECTION("metric factor and volume coordinate") {
    REQUIRE(sqrt_gm(3.0, false) == 1.0);
    REQUIRE(sqrt_gm(3.0, true) == Catch::Approx(9.0));
    REQUIRE(coordinate_volume(3.0, false) == 3.0);
    REQUIRE(coordinate_volume(3.0, true) == Catch::Approx(9.0));
  }

  SECTION("coordinate_from_volume is the inverse of coordinate_volume") {
    for (const bool spherical : {false, true}) {
      for (const double r : {0.0, 0.3, 1.0, 7.0e13}) {
        REQUIRE(coordinate_from_volume(coordinate_volume(r, spherical),
                                       spherical) == Catch::Approx(r));
      }
    }
    // A planar coordinate can be negative.
    REQUIRE(coordinate_from_volume(coordinate_volume(-2.0, false), false) ==
            -2.0);
  }

  SECTION("shape functions") {
    REQUIRE(shape_function(0, -0.5) == 1.0);
    REQUIRE(shape_function(0, 0.5) == 0.0);
    REQUIRE(shape_function(1, -0.5) == 0.0);
    REQUIRE(shape_function(1, 0.5) == 1.0);
  }

  SECTION("node coordinate") {
    const double r_l = 1.0;
    const double r_r = 2.0;
    for (const bool volume_map : {false, true}) {
      REQUIRE(node_coordinate(r_l, r_r, -0.5, volume_map) ==
              Catch::Approx(r_l));
      REQUIRE(node_coordinate(r_l, r_r, 0.5, volume_map) == Catch::Approx(r_r));
    }
    // The cell center is the mean of r, or the mean of r^3.
    REQUIRE(node_coordinate(r_l, r_r, 0.0, false) == Catch::Approx(1.5));
    REQUIRE(node_coordinate(r_l, r_r, 0.0, true) ==
            Catch::Approx(std::cbrt(4.5)));
  }
}

TEST_CASE("Volume centroid", "[geometry]") {
  SECTION("planar midpoint and full sphere") {
    REQUIRE(volume_centroid(1.0, 3.0, false) == Catch::Approx(2.0));
    REQUIRE(volume_centroid(0.0, 2.0, true) == Catch::Approx(1.5));
  }

  SECTION("linear profile") {
    // The volume average of a linear profile is its value at the centroid.
    const double r_l = 1.0;
    const double r_r = 1.5;
    const double a = 2.0;
    const double b = -0.7;
    constexpr int n = 4000;
    double integral = 0.0;
    double volume = 0.0;
    for (int k = 0; k < n; ++k) {
      const double r = r_l + (k + 0.5) * (r_r - r_l) / n;
      integral += (a + b * r) * r * r;
      volume += r * r;
    }
    const double centroid = volume_centroid(r_l, r_r, true);
    REQUIRE(integral / volume == Catch::Approx(a + b * centroid).epsilon(1e-6));
    // Outward of the midpoint in a sphere.
    REQUIRE(centroid > 0.5 * (r_l + r_r));
  }

  SECTION("thin shell far from the origin") {
    // r_V = r_m + dr^2 / (6 r_m) to leading order. The offset is far below
    // the spacing of doubles at r_m, so the test compares the distance
    // between the centroids of two neighbor shells, which is dr plus the
    // difference of the offsets.
    const double r_m = 7.0e13;
    const double dr = 1.0e8;
    const double c_0 = volume_centroid(r_m - 0.5 * dr, r_m + 0.5 * dr, true);
    const double c_1 = volume_centroid(r_m + 0.5 * dr, r_m + 1.5 * dr, true);
    REQUIRE(c_1 - c_0 == Catch::Approx(dr).epsilon(1e-9));
    REQUIRE(c_0 >= r_m);
  }

  SECTION("zero width") {
    REQUIRE(volume_centroid(3.0, 3.0, true) == Catch::Approx(3.0));
    REQUIRE(volume_centroid(3.0, 3.0, false) == Catch::Approx(3.0));
  }
}

TEST_CASE("Mass-weighted cell average", "[geometry]") {
  constexpr int nx = 2;
  constexpr int nq = 3;
  constexpr int var = 1;
  const double w[nq] = {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
  AthelasArray1D<double> weights("weights", nq);
  AthelasArray2D<double> dm_deta("dm_deta", nx, nq);
  auto h_weights = Kokkos::create_mirror_view(weights);
  auto h_dm = Kokkos::create_mirror_view(dm_deta);

  // offset = 0: nodes only. offset = 1: nodes and both face traces.
  for (const int offset : {0, 1}) {
    AthelasArray3D<double> field("field", nx, nq + 2 * offset, 2);
    auto h_field = Kokkos::create_mirror_view(field);
    Kokkos::deep_copy(h_field, 100.0); // not part of the average
    double sum[nx] = {0.0, 0.0};
    double mass[nx] = {0.0, 0.0};
    for (int q = 0; q < nq; ++q) {
      h_weights(q) = w[q];
      for (int i = 0; i < nx; ++i) {
        h_dm(i, q) = 1.0 + i + 0.5 * q;
        h_field(i, q + offset, var) = 2.0 - 0.3 * q + i;
        sum[i] += w[q] * h_dm(i, q) * h_field(i, q + offset, var);
        mass[i] += w[q] * h_dm(i, q);
      }
    }
    Kokkos::deep_copy(field, h_field);
    Kokkos::deep_copy(weights, h_weights);
    Kokkos::deep_copy(dm_deta, h_dm);

    for (int i = 0; i < nx; ++i) {
      double average = 0.0;
      Kokkos::parallel_reduce(
          "test :: cell_average_mass", Kokkos::RangePolicy<>(0, 1),
          KOKKOS_LAMBDA(int, double &a) {
            a += cell_average_mass(field, dm_deta, weights, var, i);
          },
          average);
      REQUIRE(average == Catch::Approx(sum[i] / mass[i]));
    }
  }
}
