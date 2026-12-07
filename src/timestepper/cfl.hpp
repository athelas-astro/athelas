#pragma once
/**
 * @file cfl.hpp
 * --------------
 * @brief Courant numbers of the explicit DG discretizations.
 *
 * The driver passes the deck value problem.cfl to the packages unchanged.
 * Each package scales it by the stability factor of its own discretization.
 */

#include <algorithm>

namespace athelas {

/**
 * @brief Courant number of an explicit RKDG discretization of a hyperbolic
 *        system with nq nodes per cell (degree p = nq - 1).
 *
 * The linear stability limit of RKDG scales as 1 / (2p + 1) (Cockburn & Shu
 * 2001). The result is capped at 0.95.
 */
inline auto dg_hyperbolic_cfl(const double cfl, const int nq) -> double {
  constexpr double max_cfl = 0.95;
  return std::min(cfl / (2.0 * nq - 1.0), max_cfl);
}

} // namespace athelas
