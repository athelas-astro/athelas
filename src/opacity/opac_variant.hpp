#pragma once

#include <limits>
#include <type_traits>
#include <utility>
#include <variant>

#include "io/tables.hpp"
#include "opacity/opac.hpp"
#include "opacity/opac_floor.hpp"
#include "pgen/problem_in.hpp"
#include "utils/error.hpp"

namespace athelas {

/**
 * @brief Wrapper class for opacity models that provides member method interface
 */
class Opacity {
 public:
  Opacity() = default;
  template <class Model>
    requires std::is_constructible_v<
        std::variant<TabularOpacity, Powerlaw, Constant>, Model &&>
  explicit Opacity(Model &&model) : variant_(std::forward<Model>(model)) {}

  // Member methods for opacity calculations
  KOKKOS_INLINE_FUNCTION auto planck_mean(const double rho, const double T,
                                          const double X, const double Z,
                                          double *lambda) const -> double {
    return std::visit(
        [&rho, &T, &X, &Z, &lambda](const auto &opac) {
          return opac.planck_mean(rho, T, X, Z, lambda);
        },
        variant_);
  }

  KOKKOS_INLINE_FUNCTION auto rosseland_mean(const double rho, const double T,
                                             const double X, const double Z,
                                             double *lambda) const -> double {
    return std::visit(
        [&rho, &T, &X, &Z, &lambda](const auto &opac) {
          return opac.rosseland_mean(rho, T, X, Z, lambda);
        },
        variant_);
  }

  // d(mean)/dT at fixed density.
  KOKKOS_INLINE_FUNCTION auto planck_mean_dt(const double rho, const double T,
                                             const double X, const double Z,
                                             double *lambda) const -> double {
    return std::visit(
        [&](const auto &opac) {
          return opac.planck_mean_dt(rho, T, X, Z, lambda);
        },
        variant_);
  }

  KOKKOS_INLINE_FUNCTION auto
  rosseland_mean_dt(const double rho, const double T, const double X,
                    const double Z, double *lambda) const -> double {
    return std::visit(
        [&](const auto &opac) {
          return opac.rosseland_mean_dt(rho, T, X, Z, lambda);
        },
        variant_);
  }

 private:
  using OpacVariant = std::variant<TabularOpacity, Powerlaw, Constant>;
  OpacVariant variant_;
};

inline auto initialize_opacity_floor(const ProblemIn *pin) -> OpacityFloor {
  const auto *const params = pin->param();
  const auto floor_type = params->get<std::string>("opacity.floors.type");
  if (floor_type == "core_envelope") {
    return OpacityFloor(
        CoreEnvelopeFloor(params->get<double>("opacity.floors.core_rosseland"),
                          params->get<double>("opacity.floors.core_planck"),
                          params->get<double>("opacity.floors.env_rosseland"),
                          params->get<double>("opacity.floors.env_planck")));
  }
  return OpacityFloor(
      ConstantFloor(params->get<double>("opacity.floors.rosseland"),
                    params->get<double>("opacity.floors.planck")));
}

inline auto initialize_opacity(const ProblemIn *pin) -> Opacity {
  const auto *const params = pin->param();
  if (!params->contains("opacity.type")) {
    return Opacity(Constant(1.0, 1.0));
  }

  const auto type = params->get<std::string>("opacity.type");
  auto floor = initialize_opacity_floor(pin);
  const auto floor_smoothing =
      params->get<double>("opacity.floors.smoothing");

  if (type == "tabular") {
    const double base_metallicity =
        params->contains("opacity.base_metallicity")
            ? params->get<double>("opacity.base_metallicity")
            : std::numeric_limits<double>::infinity();
    return Opacity(TabularOpacity(params->get<std::string>("opacity.filename"),
                                  floor, floor_smoothing, base_metallicity));
  }
  if (type == "constant") {
    return Opacity(Constant(params->get<double>("opacity.kP"),
                            params->get<double>("opacity.kR")));
  }
  if (type == "powerlaw") {
    return Opacity(Powerlaw(
        params->get<double>("opacity.kP"), params->get<double>("opacity.kR"),
        params->get<double>("opacity.rho_exp"),
        params->get<double>("opacity.t_exp"), floor,
        params->get<double>("opacity.kP_offset"),
        params->get<double>("opacity.kR_offset"), floor_smoothing));
  }
  throw_athelas_error("Unknown opacity.type '" + type + "'.");
}

} // namespace athelas
