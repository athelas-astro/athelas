#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "geometry/mesh.hpp"
#include "history/history.hpp"
#include "interface/state.hpp"
#include "utils/error.hpp"

namespace athelas {

using basis::NodalBasis;

using QuantityFunction = std::function<double(const MeshState &, const Mesh &)>;
using QuantityGroupFunction =
    std::function<std::vector<double>(const MeshState &, const Mesh &)>;

HistoryOutput::HistoryOutput(const std::string &filename,
                             const std::string &output_dir, const bool enabled,
                             const bool restart)
    : enabled_(enabled), header_written_(false), filename_(filename),
      output_dir_(output_dir) {
  if (!enabled_) {
    return;
  }
  const std::string path = output_dir_ + "/" + filename;
  if (!restart) {
    file_.open(path, std::ios::out | std::ios::trunc);
    return;
  }
  std::error_code ec;
  if (std::filesystem::exists(path, ec) &&
      std::filesystem::file_size(path, ec) > 0) {
    std::ifstream existing(path);
    std::getline(existing, existing_header_);
    header_written_ = true;
  }
  file_.open(path, std::ios::out | std::ios::app);
}

auto HistoryOutput::header() const -> std::string {
  std::string line = "# 0 Time [s]";
  int i = 1;
  for (const auto &quantity : quantities_) {
    for (const auto &name : quantity.names) {
      line += " " + std::to_string(i) + " " + name;
      ++i;
    }
  }
  return line;
}

void HistoryOutput::add_quantity(const std::string &name,
                                 QuantityFunction func) {
  add_quantities({name}, [func = std::move(func)](const MeshState &mesh_state,
                                                  const Mesh &mesh) {
    return std::vector<double>{func(mesh_state, mesh)};
  });
}

void HistoryOutput::add_quantities(const std::vector<std::string> &names,
                                   QuantityGroupFunction func) {
  if (!enabled_) {
    return;
  }
  quantities_.push_back({.names = names, .values = std::move(func)});
}

void HistoryOutput::write(const MeshState &mesh_state, const Mesh &mesh,
                          double time) {
  if (!enabled_) {
    return;
  }

  // The quantities are all registered by the first write, so the header is
  // written (new file) or checked (restart) here.
  if (!header_written_) {
    file_ << header();
    header_written_ = true;
  } else if (!existing_header_.empty()) {
    if (existing_header_ != header()) {
      throw_athelas_error("History file " + output_dir_ + "/" + filename_ +
                          " has different columns than this run. "
                          "Restart with the same configuration, or "
                          "move the file away.\n  file: " +
                          existing_header_ + "\n  run:  " + header());
    }
    existing_header_.clear();
  }
  file_ << std::format("\n{:.17e}", time);

  Kokkos::Profiling::pushRegion("IO");
  Kokkos::Profiling::pushRegion("History");
  for (const auto &quantity : quantities_) {
    const auto values = quantity.values(mesh_state, mesh);
    if (values.size() != quantity.names.size()) {
      throw_athelas_error("History quantity group returned the wrong number "
                          "of values");
    }
    for (const double value : values) {
      file_ << std::format(" {:.17e}", value);
    }
  }
  Kokkos::Profiling::popRegion();
  Kokkos::Profiling::popRegion();

  file_.flush();
}

} // namespace athelas
