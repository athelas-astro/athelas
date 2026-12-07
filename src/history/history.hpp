#pragma once

#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "polynomial_basis.hpp"

namespace athelas {

class HistoryOutput {
 public:
  using QuantityFunction =
      std::function<double(const MeshState &, const Mesh &)>;
  using QuantityGroupFunction =
      std::function<std::vector<double>(const MeshState &, const Mesh &)>;

  /**
   * @brief Open the history file.
   *
   * A fresh run truncates the file and writes its own
   * header. A restart appends to an existing, non-empty file; the first write
   * checks that the file's header names the same columns as this run and
   * throws if it does not. A restart without a file starts a new one.
   */
  explicit HistoryOutput(const std::string &filename,
                         const std::string &output_dir, bool enabled,
                         bool restart);

  void add_quantity(const std::string &name, QuantityFunction func);
  void add_quantities(const std::vector<std::string> &names,
                      QuantityGroupFunction func);

  void write(const MeshState &mesh_state, const Mesh &mesh, double time);

 private:
  // "# 0 Time [s] 1 <name> ..." for the registered quantities.
  [[nodiscard]] auto header() const -> std::string;

  struct QuantityEntry {
    std::vector<std::string> names;
    QuantityGroupFunction values;
  };

  bool enabled_;
  bool header_written_;
  // Header line of the file this restart appends to; empty otherwise. The
  // first write compares it with header() and clears it.
  std::string existing_header_;
  std::string filename_;
  std::string output_dir_;
  std::ofstream file_;
  std::vector<QuantityEntry> quantities_;
};

} // namespace athelas
