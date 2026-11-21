/**
 * @file opac_powerlaw.cpp
 * --------------
 *
 * @brief Power law opacity model: kappa = k rho^a T^b + offset
 */

#include <cmath>

#include "opacity/opac.hpp"
#include "opacity/opac_interp.hpp"

namespace athelas {

namespace {

// kappa = k rho^a T^b + offset.
auto powerlaw_value(const double k, const double rho, const double T,
                    const double rho_exp, const double t_exp,
                    const double offset) -> double {
  return (k * std::pow(rho, rho_exp) * std::pow(T, t_exp)) + offset;
}

// d kappa / dT = b k rho^a T^(b - 1). The offset does not depend on T.
auto powerlaw_slope(const double k, const double rho, const double T,
                    const double rho_exp, const double t_exp) -> double {
  return t_exp * k * std::pow(rho, rho_exp) * std::pow(T, t_exp) / T;
}

} // namespace

auto Powerlaw::planck_mean(const double rho, const double T, const double /*X*/,
                           const double Z, double * /*lambda*/) const
    -> double {
  const auto raw = powerlaw_value(kP_, rho, T, rho_exp_, t_exp_, kP_offset_);
  const double floor = floor_model_.planck(Z);
  return opac_interp::smooth_max(floor, raw, floor_smoothing_ * floor);
}

auto Powerlaw::rosseland_mean(const double rho, const double T,
                              const double /*X*/, const double Z,
                              double * /*lambda*/) const -> double {
  const auto raw = powerlaw_value(kR_, rho, T, rho_exp_, t_exp_, kR_offset_);
  const double floor = floor_model_.rosseland(Z);
  return opac_interp::smooth_max(floor, raw, floor_smoothing_ * floor);
}

auto Powerlaw::planck_mean_dt(const double rho, const double T,
                              const double /*X*/, const double Z,
                              double * /*lambda*/) const -> double {
  const auto raw = powerlaw_value(kP_, rho, T, rho_exp_, t_exp_, kP_offset_);
  const double floor = floor_model_.planck(Z);
  return opac_interp::smooth_max_slope(floor, raw, floor_smoothing_ * floor) *
         powerlaw_slope(kP_, rho, T, rho_exp_, t_exp_);
}

auto Powerlaw::rosseland_mean_dt(const double rho, const double T,
                                 const double /*X*/, const double Z,
                                 double * /*lambda*/) const -> double {
  const auto raw = powerlaw_value(kR_, rho, T, rho_exp_, t_exp_, kR_offset_);
  const double floor = floor_model_.rosseland(Z);
  return opac_interp::smooth_max_slope(floor, raw, floor_smoothing_ * floor) *
         powerlaw_slope(kR_, rho, T, rho_exp_, t_exp_);
}

} // namespace athelas
