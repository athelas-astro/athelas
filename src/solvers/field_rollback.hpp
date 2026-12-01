#pragma once

/**
 * @file field_rollback.hpp
 * @brief Copy the shared arrays that an implicit solve writes, and copy them
 * back when the solve fails.
 */

#include <tuple>
#include <vector>

#include "kokkos_types.hpp"

namespace athelas::implicit {

/**
 * @brief Device copies for FieldRollback. They persist across implicit
 * solves, so an implicit solve does not allocate them.
 */
struct RollbackBuffers {
  std::vector<AthelasArray1D<double>> rank1;
  std::vector<AthelasArray2D<double>> rank2;
  std::vector<AthelasArray3D<double>> rank3;
};

/**
 * @brief Copy the shared arrays that an implicit solve writes, and copy them
 * back when the solve does not call keep() (a failure return or an
 * exception).
 *
 * Then a failed solve leaves the stage data as it was at entry, and a re-solve
 * or a step retry starts from the same data. The k-th saved array of a rank
 * uses the k-th buffer of that rank.
 */
class FieldRollback {
 public:
  explicit FieldRollback(RollbackBuffers &buffers) : buffers_(buffers) {}
  ~FieldRollback() {
    if (!kept_) {
      std::apply([this](auto &...fields) { (restore(fields), ...); }, fields_);
    }
  }
  FieldRollback(const FieldRollback &) = delete;
  auto operator=(const FieldRollback &) -> FieldRollback & = delete;

  /// Save a copy of v. An empty view is skipped.
  template <typename View>
  void save(View v) {
    if (v.size() == 0) {
      return;
    }
    auto &fields = std::get<std::vector<View>>(fields_);
    auto &pool = buffers<View>();
    if (pool.size() == fields.size()) {
      pool.emplace_back();
    }
    View &copy = pool[fields.size()];
    bool same_shape = copy.size() != 0;
    for (int r = 0; r < static_cast<int>(View::rank); ++r) {
      same_shape = same_shape && copy.extent(r) == v.extent(r);
    }
    if (!same_shape) {
      copy = Kokkos::create_mirror(DevMemSpace(), v);
    }
    Kokkos::deep_copy(copy, v);
    fields.push_back(v);
  }

  /// Keep the current values of the saved arrays (the solve succeeded).
  void keep() { kept_ = true; }

 private:
  template <typename View>
  auto buffers() -> std::vector<View> & {
    if constexpr (View::rank == 1) {
      return buffers_.rank1;
    } else if constexpr (View::rank == 2) {
      return buffers_.rank2;
    } else {
      return buffers_.rank3;
    }
  }

  template <typename View>
  void restore(const std::vector<View> &fields) {
    const auto &pool = buffers<View>();
    for (std::size_t k = 0; k < fields.size(); ++k) {
      Kokkos::deep_copy(fields[k], pool[k]);
    }
  }

  RollbackBuffers &buffers_;
  std::tuple<std::vector<AthelasArray1D<double>>,
             std::vector<AthelasArray2D<double>>,
             std::vector<AthelasArray3D<double>>>
      fields_;
  bool kept_ = false;
};

} // namespace athelas::implicit
