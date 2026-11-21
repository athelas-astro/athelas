/**
 * @file opac.hpp
 * --------------
 *
 * @brief Opacity models. The Opacity variant (opac_variant.hpp) dispatches
 *        to them.
 *
 * @details Each model gives the Planck and Rosseland means from density,
 *          temperature, and the hydrogen and metal mass fractions X and Z:
 *          - TabularOpacity: interpolated (X, Z, logT, logR) tables, with a
 *            smooth floor
 *          - Constant: constant means, no floor
 *          - Powerlaw: kappa = k rho^a T^b + offset, with a smooth floor
 */

#pragma once

#include <algorithm>
#include <limits>
#include <string>

#include "io/tables.hpp"
#include "opacity/opac_floor.hpp"
#include "opacity/opac_interp.hpp"

#include "spiner/databox.hpp"
#include "spiner/regular_grid_1d.hpp"

namespace athelas {

// An opacity and its temperature derivative at fixed density.
struct OpacityAndSlope {
  double kappa;
  double dkappa_dT;
};

// One (X, Z, logT, logR) table plus the bounds of its own axes. An argument
// outside an axis is clamped
//
// Interpolation is C1: a PCHIP-limited bicubic Hermite in (logT, logR), and
// bilinear in the composition axes.
// Used for the TabularOpacity model.
class OpacityGrid {
 public:
  OpacityGrid() = default;

  void load(const std::string &filename, const std::string &group);

  [[nodiscard]] auto lookup(double rho, double T, double X, double Z) const
      -> double;
  // The same value as lookup(), and its exact derivative in T at fixed rho.
  [[nodiscard]] auto lookup_dt(double rho, double T, double X, double Z) const
      -> OpacityAndSlope;

 private:
  struct Patch;
  [[nodiscard]] auto patch(double rho, double T, double X, double Z) const
      -> Patch;

  // PCHIP-limited corner slopes of log10(kappa), built once at load time.
  // Same shape and index order as table_
  void build_slopes();

  DataBox table_;
  DataBox d_logt_; // d log10(kappa) / d log10(T)
  DataBox d_logr_; // d log10(kappa) / d log10(R)
  DataBox d_cross_; // d^2 log10(kappa) / d log10(T) d log10(R)

  int nx_{0};
  int nz_{0};
  int nt_{0};
  int nr_{0};
  double h_logt_{1.0};
  double h_logr_{1.0};
  double h_z_{1.0};
  double h_x_{1.0};

  double logr_min_{0.0};
  double logr_max_{0.0};
  double logt_min_{0.0};
  double logt_max_{0.0};
  double z_min_{0.0};
  double z_max_{0.0};
  double x_min_{0.0};
  double x_max_{0.0};
};

class TabularOpacity {
 public:
  TabularOpacity() = default;
  TabularOpacity(const std::string &fn, OpacityFloor floor,
                 double floor_smoothing = 1.0e-2,
                 double base_metallicity =
                     std::numeric_limits<double>::infinity())
      : floor_model_(std::move(floor)), floor_smoothing_(floor_smoothing),
        base_metallicity_(base_metallicity) {
    rosseland_.load(fn, "rosseland");
    planck_.load(fn, "planck");
  }

  /**
   * @brief The metallicity coordinate of the table lookup, min(Z, Z_base).
   *
   * The table has a solar-scaled metal mixture, so a larger Z also means
   * more iron-group metals. Metals that a star makes (C and O in a core)
   * do not add iron-group metals. With a finite base metallicity, the
   * metals above Z_base are counted as helium in the lookup: the table is
   * evaluated at (X, Z_base), with Y = 1 - X - Z_base. The floor uses the
   * true Z.
   */
  [[nodiscard]] auto table_metallicity(const double Z) const -> double {
    return std::min(Z, base_metallicity_);
  }

  auto planck_mean(double rho, double T, double X, double Z,
                   double *lambda) const -> double;

  auto rosseland_mean(double rho, double T, double X, double Z,
                      double *lambda) const -> double;
  // d(mean)/dT at fixed density.
  auto planck_mean_dt(double rho, double T, double X, double Z,
                      double *lambda) const -> double;
  auto rosseland_mean_dt(double rho, double T, double X, double Z,
                         double *lambda) const -> double;

 private:
  // Shared body of the two means: interpolate and apply the smooth floor.
  [[nodiscard]] auto evaluate(const OpacityGrid &grid, double rho, double T,
                              double X, double Z, double floor) const -> double;
  [[nodiscard]] auto evaluate_dt(const OpacityGrid &grid, double rho, double T,
                                 double X, double Z, double floor) const
      -> double;

  OpacityFloor floor_model_;
  // Width of the smooth blend replacing max(floor, kappa), as a fraction of
  // the floor. A hard max has a slope discontinuity exactly where the floor
  // engages, and the solver sits there often.
  double floor_smoothing_ = 1.0e-2;
  // Largest metallicity of the table lookup (see table_metallicity()).
  double base_metallicity_ = std::numeric_limits<double>::infinity();
  OpacityGrid rosseland_;
  OpacityGrid planck_;
};

class Constant {
 public:
  Constant() = default;
  explicit Constant(double kP, double kR) : kP_(kP), kR_(kR) {}

  auto planck_mean(double rho, double T, double X, double Z,
                   double *lambda) const -> double;

  auto rosseland_mean(double rho, double T, double X, double Z,
                      double *lambda) const -> double;

  [[nodiscard]] static auto planck_mean_dt(double /*rho*/, double /*T*/,
                                           double /*X*/, double /*Z*/,
                                           double * /*lambda*/) -> double {
    return 0.0;
  }
  [[nodiscard]] static auto rosseland_mean_dt(double /*rho*/, double /*T*/,
                                              double /*X*/, double /*Z*/,
                                              double * /*lambda*/) -> double {
    return 0.0;
  }

 private:
  double kP_{};
  double kR_{};
};

class Powerlaw {
 public:
  Powerlaw() = default;
  Powerlaw(double kP, double kR, double rho_exp, double t_exp,
           OpacityFloor floor, double kP_offset, double kR_offset,
           double floor_smoothing = 1.0e-2)
      : kP_(kP), kR_(kR), rho_exp_(rho_exp), t_exp_(t_exp),
        floor_model_(std::move(floor)), kP_offset_(kP_offset),
        kR_offset_(kR_offset), floor_smoothing_(floor_smoothing) {}

  auto planck_mean(double rho, double T, double X, double Z,
                   double *lambda) const -> double;

  auto rosseland_mean(double rho, double T, double X, double Z,
                      double *lambda) const -> double;
  // d(mean)/dT at fixed density.
  auto planck_mean_dt(double rho, double T, double X, double Z,
                      double *lambda) const -> double;
  auto rosseland_mean_dt(double rho, double T, double X, double Z,
                         double *lambda) const -> double;

 private:
  double kP_{};
  double kR_{};
  double rho_exp_{};
  double t_exp_{};
  OpacityFloor floor_model_;
  double kP_offset_{};
  double kR_offset_{};
  double floor_smoothing_ = 1.0e-2;
};

} // namespace athelas
