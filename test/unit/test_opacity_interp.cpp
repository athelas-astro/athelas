#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "H5Cpp.h"
#include "test_utils.hpp"

#include "opacity/opac.hpp"
#include "opacity/opac_floor.hpp"
#include "opacity/opac_interp.hpp"

using athelas::opac_interp::bicubic;
using athelas::opac_interp::CornerData;
using athelas::opac_interp::pchip_slopes;
using athelas::opac_interp::smooth_max;

namespace {

TEST_CASE("PCHIP slopes are monotone and exact on linear data",
          "[opacity][interp]") {
  SECTION("monotone data") {
    // Monotone data: every slope must share the data's sign, or the cubic
    // overshoots and can hand back a negative opacity.
    const std::vector<double> rising = {0.0, 1.0, 3.0, 6.0, 10.0};
    std::vector<double> slope(rising.size(), 0.0);
    pchip_slopes(rising.data(), static_cast<int>(rising.size()), 1, 1.0,
                 slope.data(), 1);
    for (const double d : slope) {
      REQUIRE(d >= 0.0);
    }

    // A local maximum must get a zero slope, which is what stops the
    // interpolant from climbing past the data.
    const std::vector<double> peaked = {0.0, 1.0, 2.0, 1.0, 0.0};
    pchip_slopes(peaked.data(), static_cast<int>(peaked.size()), 1, 1.0,
                 slope.data(), 1);
    REQUIRE(slope[2] == 0.0);
  }

  SECTION("linear data") {
    std::vector<double> line(6);
    for (int i = 0; i < 6; ++i) {
      line[i] = 2.0 + (0.75 * i * 0.5);
    }
    std::vector<double> slope(6, 0.0);
    pchip_slopes(line.data(), 6, 1, 0.5, slope.data(), 1);
    for (const double d : slope) {
      REQUIRE(std::abs(d - 0.75) < 1.0e-12);
    }
  }
}

// Reference bilinear-in-(x,y) function with exactly representable Hermite
// data, so the patch must reproduce it and its derivatives.
auto reference(const double x, const double y) -> double {
  return 1.0 + (2.0 * x) - (0.5 * y) + (0.3 * x * y);
}

} // namespace

TEST_CASE("Bicubic patch reproduces its corner data", "[opacity][interp]") {
  const double hx = 0.4;
  const double hy = 0.25;
  CornerData f{};
  CornerData fx{};
  CornerData fy{};
  CornerData fxy{};
  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      const double x = a * hx;
      const double y = b * hy;
      f[a][b] = reference(x, y);
      fx[a][b] = 2.0 + (0.3 * y);
      fy[a][b] = -0.5 + (0.3 * x);
      fxy[a][b] = 0.3;
    }
  }

  for (const double u : {0.0, 1.0}) {
    for (const double v : {0.0, 1.0}) {
      const auto r = bicubic(f, fx, fy, fxy, hx, hy, u, v);
      const auto a = static_cast<int>(u);
      const auto b = static_cast<int>(v);
      REQUIRE(std::abs(r - f[a][b]) < 1.0e-12);
    }
  }

  // Interior: the Hermite patch reproduces this bilinear function exactly.
  const auto mid = bicubic(f, fx, fy, fxy, hx, hy, 0.37, 0.71);
  REQUIRE(std::abs(mid - reference(0.37 * hx, 0.71 * hy)) < 1.0e-12);
}

TEST_CASE("Adjacent Hermite cells are C1 across a table plane",
          "[opacity][interp]") {
  // This is the property multilinear interpolation lacks: at a table plane
  // the value and the slope must agree from both sides.
  const int n = 5;
  const double h = 0.5;
  std::vector<double> value(n);
  for (int i = 0; i < n; ++i) {
    const double x = i * h;
    value[i] = std::exp(0.7 * x); // strongly curved, so slopes differ per cell
  }
  std::vector<double> slope(n, 0.0);
  pchip_slopes(value.data(), n, 1, h, slope.data(), 1);

  // Build two adjacent cells sharing node 2, degenerate in the second
  // direction so the patch reduces to the 1D Hermite.
  const auto eval = [&](const int i0, const double u) {
    CornerData f{};
    CornerData fx{};
    CornerData fy{};
    CornerData fxy{};
    for (int a = 0; a < 2; ++a) {
      for (int b = 0; b < 2; ++b) {
        f[a][b] = value[i0 + a];
        fx[a][b] = slope[i0 + a];
      }
    }
    return bicubic(f, fx, fy, fxy, h, 1.0, u, 0.0);
  };

  const double left = eval(1, 1.0); // right edge of cell [1,2]
  const double right = eval(2, 0.0); // left edge of cell [2,3]
  REQUIRE(std::abs(left - right) < 1.0e-13);
  REQUIRE(std::abs(left - value[2]) < 1.0e-13);

  // One-sided slopes on each side of the plane agree to O(du).
  const double du = 1.0e-6;
  const double slope_left = (left - eval(1, 1.0 - du)) / (du * h);
  const double slope_right = (eval(2, du) - right) / (du * h);
  REQUIRE(std::abs(slope_left - slope_right) < 1.0e-5 * std::abs(slope_left));
}

TEST_CASE("Smooth max is a bounded max", "[opacity][interp]") {
  const double floor = 0.24;

  // Reduces to max() as the width goes to zero, and never falls below it.
  REQUIRE(smooth_max(floor, 5.0, 0.0) == 5.0);
  REQUIRE(smooth_max(floor, 0.01, 0.0) == floor);
  for (const double kappa : {0.01, 0.2, 0.24, 0.3, 5.0}) {
    const double eps = 1.0e-2 * floor;
    const double blended = smooth_max(floor, kappa, eps);
    REQUIRE(blended >= std::max(floor, kappa));
    REQUIRE(blended <= std::max(floor, kappa) + (0.5 * eps));
  }
}

namespace {

// log10(kappa) of the synthetic table: linear in X and Z, flat in log T and
// log R, so that the table interpolation reproduces it exactly.
auto synthetic_log_kappa(const double X, const double Z) -> double {
  return -1.0 + (4.0 * Z) + (0.5 * X);
}

// Write a Rosseland and a Planck table of synthetic_log_kappa on Z <= 0.2.
void write_synthetic_table(const std::string &path) {
  const std::vector<double> X{0.0, 0.5, 1.0};
  const std::vector<double> Z{0.0, 0.05, 0.1, 0.15, 0.2};
  const std::vector<double> logT{3.0, 4.0, 5.0, 6.0, 7.0};
  const std::vector<double> logR{-8.0, -6.0, -4.0, -2.0};
  std::vector<double> log_kappa;
  for (const double x : X) {
    for (const double z : Z) {
      for (std::size_t t = 0; t < logT.size(); ++t) {
        for (std::size_t r = 0; r < logR.size(); ++r) {
          log_kappa.push_back(synthetic_log_kappa(x, z));
        }
      }
    }
  }

  H5::H5File file(path, H5F_ACC_TRUNC);
  file.createGroup("opacity");
  const auto write_1d = [&](const std::string &name,
                            const std::vector<double> &values) {
    const hsize_t n = values.size();
    const H5::DataSpace space(1, &n);
    file.createDataSet(name, H5::PredType::NATIVE_DOUBLE, space)
        .write(values.data(), H5::PredType::NATIVE_DOUBLE);
  };
  for (const std::string mean : {"rosseland", "planck"}) {
    const std::string base = "opacity/" + mean + "/table";
    file.createGroup("opacity/" + mean);
    file.createGroup(base);
    write_1d(base + "/X", X);
    write_1d(base + "/Z", Z);
    write_1d(base + "/logT", logT);
    write_1d(base + "/logR", logR);
    const hsize_t dims[4] = {X.size(), Z.size(), logT.size(), logR.size()};
    const H5::DataSpace space(4, dims);
    file.createDataSet(base + "/logkappa", H5::PredType::NATIVE_DOUBLE, space)
        .write(log_kappa.data(), H5::PredType::NATIVE_DOUBLE);
  }
}

} // namespace

TEST_CASE("Base metallicity caps the table metallicity", "[opacity]") {
  const auto path = (std::filesystem::temp_directory_path() /
                     "athelas_test_opacity_base_metallicity.h5")
                        .string();
  write_synthetic_table(path);

  // T = 1e5 K and rho = 1e-8 g/cm^3 give log R = -5, inside the table.
  constexpr double T = 1.0e5;
  constexpr double rho = 1.0e-8;
  constexpr double base = 0.05;
  const auto expected = [](const double X, const double Z) {
    return std::pow(10.0, synthetic_log_kappa(X, Z));
  };
  const athelas::OpacityFloor no_floor(
      athelas::ConstantFloor(1.0e-30, 1.0e-30));

  SECTION("without a base metallicity, the lookup clamps Z to the table") {
    const athelas::TabularOpacity opacity(path, no_floor);
    REQUIRE(opacity.rosseland_mean(rho, T, 0.0, 0.1, nullptr) ==
            Catch::Approx(expected(0.0, 0.1)).epsilon(1.0e-10));
    REQUIRE(opacity.rosseland_mean(rho, T, 0.0, 0.9, nullptr) ==
            Catch::Approx(expected(0.0, 0.2)).epsilon(1.0e-10));
  }

  SECTION("metals above the base metallicity are counted as helium") {
    const athelas::TabularOpacity opacity(path, no_floor, 1.0e-2, base);
    // Above the base: the table at (X, Z_base).
    REQUIRE(opacity.rosseland_mean(rho, T, 0.0, 0.9, nullptr) ==
            Catch::Approx(expected(0.0, base)).epsilon(1.0e-10));
    REQUIRE(opacity.planck_mean(rho, T, 0.5, 0.15, nullptr) ==
            Catch::Approx(expected(0.5, base)).epsilon(1.0e-10));
    // At or below the base: unchanged.
    REQUIRE(opacity.rosseland_mean(rho, T, 0.5, 0.03, nullptr) ==
            Catch::Approx(expected(0.5, 0.03)).epsilon(1.0e-10));
    // The table is flat in T, so the temperature slopes vanish.
    REQUIRE(std::abs(opacity.rosseland_mean_dt(rho, T, 0.0, 0.9, nullptr)) <
            1.0e-12);
    REQUIRE(std::abs(opacity.planck_mean_dt(rho, T, 0.0, 0.9, nullptr)) <
            1.0e-12);
  }

  SECTION("the floor uses the true metallicity") {
    // Core floor 5 at Z = 1: at Z = 0.9 the floor (about 4.5) is above the
    // table value at Z_base (about 0.16). A floor at Z_base would be 0.16.
    const athelas::OpacityFloor floor(
        athelas::CoreEnvelopeFloor(5.0, 5.0, 0.01, 0.01));
    const athelas::TabularOpacity opacity(path, floor, 1.0e-2, base);
    const double floor_at_z = floor.rosseland(0.9);
    REQUIRE(floor_at_z > 4.0);
    REQUIRE(opacity.rosseland_mean(rho, T, 0.0, 0.9, nullptr) ==
            Catch::Approx(floor_at_z).epsilon(1.0e-3));
  }

  std::filesystem::remove(path);
}
