#include <algorithm>
#include <cmath>
#include <vector>

#include "opacity/opac.hpp"

namespace athelas {

using opac_interp::bicubic, opac_interp::bicubic_gradient,
    opac_interp::pchip_slopes, opac_interp::smooth_max,
    opac_interp::smooth_max_slope;

namespace {

// Axis spacing of a uniformly gridded Spiner range.
auto axis_spacing(const double lo, const double hi, const int n) -> double {
  return (n > 1) ? (hi - lo) / static_cast<double>(n - 1) : 1.0;
}

// Bracketing index and local coordinate for a clamped query on a uniform axis.
struct AxisLocation {
  int i0;
  double u;
  bool inside;
};

auto locate(const double x, const double lo, const double h, const int n)
    -> AxisLocation {
  if (n == 1) {
    return {.i0 = 0, .u = 0.0, .inside = false};
  }
  const double t = (x - lo) / h;
  if (t <= 0.0) {
    return {.i0 = 0, .u = 0.0, .inside = t == 0.0};
  }
  if (t >= static_cast<double>(n - 1)) {
    return {.i0 = n - 2, .u = 1.0, .inside = t == static_cast<double>(n - 1)};
  }
  const auto i0 = static_cast<int>(t);
  return {.i0 = std::min(i0, n - 2),
          .u = t - static_cast<double>(i0),
          .inside = true};
}

} // namespace

void OpacityGrid::load(const std::string &filename, const std::string &group) {
  table_ = load_opacity_table(filename, group);
  logr_min_ = table_.range(0).min();
  logr_max_ = table_.range(0).max();
  logt_min_ = table_.range(1).min();
  logt_max_ = table_.range(1).max();
  z_min_ = table_.range(2).min();
  z_max_ = table_.range(2).max();
  x_min_ = table_.range(3).min();
  x_max_ = table_.range(3).max();

  nr_ = table_.dim(1);
  nt_ = table_.dim(2);
  nz_ = table_.dim(3);
  nx_ = table_.dim(4);
  h_logr_ = axis_spacing(logr_min_, logr_max_, nr_);
  h_logt_ = axis_spacing(logt_min_, logt_max_, nt_);
  h_z_ = axis_spacing(z_min_, z_max_, nz_);
  h_x_ = axis_spacing(x_min_, x_max_, nx_);

  build_slopes();
}

/**
 * @brief PCHIP-limited corner slopes
 *
 * One pass along logT, one along logR, and a third along logR applied to the
 * logT slopes for the cross term.
 */
void OpacityGrid::build_slopes() {
  d_logt_ = DataBox(nx_, nz_, nt_, nr_);
  d_logr_ = DataBox(nx_, nz_, nt_, nr_);
  d_cross_ = DataBox(nx_, nz_, nt_, nr_);
  for (int axis = 0; axis < 4; ++axis) {
    d_logt_.setRange(axis, table_.range(axis).min(), table_.range(axis).max(),
                     table_.range(axis).nPoints());
    d_logr_.setRange(axis, table_.range(axis).min(), table_.range(axis).max(),
                     table_.range(axis).nPoints());
    d_cross_.setRange(axis, table_.range(axis).min(), table_.range(axis).max(),
                      table_.range(axis).nPoints());
  }

  std::vector<double> line(std::max(nt_, nr_));
  std::vector<double> slope(std::max(nt_, nr_));

  for (int ix = 0; ix < nx_; ++ix) {
    for (int iz = 0; iz < nz_; ++iz) {
      // Along logT, at fixed logR.
      for (int ir = 0; ir < nr_; ++ir) {
        for (int it = 0; it < nt_; ++it) {
          line[it] = table_(ix, iz, it, ir);
        }
        pchip_slopes(line.data(), nt_, 1, h_logt_, slope.data(), 1);
        for (int it = 0; it < nt_; ++it) {
          d_logt_(ix, iz, it, ir) = slope[it];
        }
      }
      // Along logR, at fixed logT, for both the value and the logT slope.
      for (int it = 0; it < nt_; ++it) {
        for (int ir = 0; ir < nr_; ++ir) {
          line[ir] = table_(ix, iz, it, ir);
        }
        pchip_slopes(line.data(), nr_, 1, h_logr_, slope.data(), 1);
        for (int ir = 0; ir < nr_; ++ir) {
          d_logr_(ix, iz, it, ir) = slope[ir];
        }

        for (int ir = 0; ir < nr_; ++ir) {
          line[ir] = d_logt_(ix, iz, it, ir);
        }
        pchip_slopes(line.data(), nr_, 1, h_logr_, slope.data(), 1);
        for (int ir = 0; ir < nr_; ++ir) {
          d_cross_(ix, iz, it, ir) = slope[ir];
        }
      }
    }
  }
}

// The (logT, logR) cell that holds a query, with the four (X, Z) corners
// blended into one patch.
struct OpacityGrid::Patch {
  opac_interp::CornerData f{};
  opac_interp::CornerData ft{};
  opac_interp::CornerData fr{};
  opac_interp::CornerData ftr{};
  double u_t = 0.0;
  double u_r = 0.0;
  bool inside_t = false;
  bool inside_r = false;
};

auto OpacityGrid::patch(const double rho, const double T, const double X,
                        const double Z) const -> Patch {
  const double logT = std::log10(T);
  const double logR = std::log10(rho) - (3.0 * logT) + 18.0;

  const auto loc_t = locate(logT, logt_min_, h_logt_, nt_);
  const auto loc_r = locate(logR, logr_min_, h_logr_, nr_);

  // Composition axes stay bilinear.
  const double x = std::clamp(X, x_min_, x_max_);
  const double z = std::clamp(Z, z_min_, z_max_);
  const auto loc_x = locate(x, x_min_, h_x_, nx_);
  const auto loc_z = locate(z, z_min_, h_z_, nz_);
  const Kokkos::Array<double, 2> wx = {1.0 - loc_x.u, loc_x.u};
  const Kokkos::Array<double, 2> wz = {1.0 - loc_z.u, loc_z.u};
  const int nx_corners = (nx_ > 1) ? 2 : 1;
  const int nz_corners = (nz_ > 1) ? 2 : 1;

  Patch p{.u_t = loc_t.u,
          .u_r = loc_r.u,
          .inside_t = loc_t.inside,
          .inside_r = loc_r.inside};
  for (int cx = 0; cx < nx_corners; ++cx) {
    for (int cz = 0; cz < nz_corners; ++cz) {
      const double w = wx[cx] * wz[cz];
      if (w == 0.0) {
        continue;
      }
      const int ix = loc_x.i0 + cx;
      const int iz = loc_z.i0 + cz;
      for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
          const int it = std::min(loc_t.i0 + a, nt_ - 1);
          const int ir = std::min(loc_r.i0 + b, nr_ - 1);
          p.f[a][b] += w * table_(ix, iz, it, ir);
          p.ft[a][b] += w * d_logt_(ix, iz, it, ir);
          p.fr[a][b] += w * d_logr_(ix, iz, it, ir);
          p.ftr[a][b] += w * d_cross_(ix, iz, it, ir);
        }
      }
    }
  }
  return p;
}

auto OpacityGrid::lookup(const double rho, const double T, const double X,
                         const double Z) const -> double {
  const auto p = patch(rho, T, X, Z);
  return std::pow(
      10.0, bicubic(p.f, p.ft, p.fr, p.ftr, h_logt_, h_logr_, p.u_t, p.u_r));
}

auto OpacityGrid::lookup_dt(const double rho, const double T, const double X,
                            const double Z) const -> OpacityAndSlope {
  const auto p = patch(rho, T, X, Z);
  const auto g =
      bicubic_gradient(p.f, p.ft, p.fr, p.ftr, h_logt_, h_logr_, p.u_t, p.u_r);
  const double kappa = std::pow(10.0, g.value);
  // logR = log10(rho) - 3 logT + 18, so
  // d log10(kappa) / d log10(T) = d/dlogT - 3 d/dlogR.
  const double d_logt = p.inside_t ? g.d_dx : 0.0;
  const double d_logr = p.inside_r ? g.d_dy : 0.0;
  const double dlogk_dlogt = d_logt - (3.0 * d_logr);
  // d kappa / dT = kappa ln(10) (d log10 kappa / d log10 T) / (T ln(10)).
  return {.kappa = kappa, .dkappa_dT = kappa * dlogk_dlogt / T};
}

/**
 * @brief One mean: interpolate and apply the smooth floor.
 */
auto TabularOpacity::evaluate(const OpacityGrid &grid, const double rho,
                              const double T, const double X, const double Z,
                              const double floor) const -> double {
  const double kappa_raw = grid.lookup(rho, T, X, Z);
  return smooth_max(floor, kappa_raw, floor_smoothing_ * floor);
}

// d(mean)/dT at fixed density: the table slope times the floor blend slope.
// The floor depends on Z only.
auto TabularOpacity::evaluate_dt(const OpacityGrid &grid, const double rho,
                                 const double T, const double X, const double Z,
                                 const double floor) const -> double {
  const auto raw = grid.lookup_dt(rho, T, X, Z);
  return smooth_max_slope(floor, raw.kappa, floor_smoothing_ * floor) *
         raw.dkappa_dT;
}

auto TabularOpacity::planck_mean(const double rho, const double T,
                                 const double X, const double Z,
                                 double * /*lambda*/) const -> double {
  // NOTE: above the table's logT ceiling the lookup clamps logT but keeps the
  // true logR. For a free-free dominated Planck mean (kappa ~ R T^-1/2 at fixed
  // R) a T^-1/2 extrapolation could be nice.
  return evaluate(planck_, rho, T, X, table_metallicity(Z),
                  floor_model_.planck(Z));
}

auto TabularOpacity::rosseland_mean(const double rho, const double T,
                                    const double X, const double Z,
                                    double * /*lambda*/) const -> double {
  return evaluate(rosseland_, rho, T, X, table_metallicity(Z),
                  floor_model_.rosseland(Z));
}

auto TabularOpacity::planck_mean_dt(const double rho, const double T,
                                    const double X, const double Z,
                                    double * /*lambda*/) const -> double {
  return evaluate_dt(planck_, rho, T, X, table_metallicity(Z),
                     floor_model_.planck(Z));
}

auto TabularOpacity::rosseland_mean_dt(const double rho, const double T,
                                       const double X, const double Z,
                                       double * /*lambda*/) const -> double {
  return evaluate_dt(rosseland_, rho, T, X, table_metallicity(Z),
                     floor_model_.rosseland(Z));
}

} // namespace athelas
