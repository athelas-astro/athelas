#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

#include "basis/nodal_basis.hpp"
#include "composition/compdata.hpp"
#include "eos/eos_variant.hpp"
#include "geometry/mesh.hpp"
#include "interface/evolved_layout.hpp"
#include "interface/params.hpp"
#include "kokkos_types.hpp"
#include "opacity/opac_variant.hpp"
#include "pgen/problem_in.hpp"

namespace athelas {

enum class DataPolicy {
  Staged, // One copy per RK stage.
  TwoCopy, // Canonical storage plus a single work buffer
  OneCopy, // Shared across all stages
};

// Variable index mapping
class VariableMap {
 public:
  void add(std::string name, int index) {
    index_to_name_[index] = name;
    name_to_index_[std::move(name)] = index;
  }

  [[nodiscard]] auto index(const std::string &name) const -> int {
    auto it = name_to_index_.find(name);
    if (it == name_to_index_.end()) {
      throw_athelas_error("Variable not found: " + name);
    }
    return it->second;
  }

  [[nodiscard]] auto name(int index) const -> std::string {
    auto it = index_to_name_.find(index);
    if (it == index_to_name_.end()) {
      throw_athelas_error("Invalid variable index: " + std::to_string(index));
    }
    return it->second;
  }

  [[nodiscard]] auto has(const std::string &name) const -> bool {
    return name_to_index_.contains(name);
  }

  [[nodiscard]] auto size() const -> size_t { return name_to_index_.size(); }

  [[nodiscard]] auto list() const -> std::vector<std::string> {
    std::vector<std::string> names;
    names.resize(index_to_name_.size());
    for (const auto &[idx, name] : index_to_name_) {
      names[idx] = name;
    }
    return names;
  }

 private:
  std::unordered_map<std::string, int> name_to_index_;
  std::unordered_map<int, std::string> index_to_name_;
};

/**
 * @struct FieldMetadata
 * @brief holds metadata for a registered Field
 */
struct FieldMetadata {
  std::string name;
  DataPolicy policy;
  int rank;
  std::string description;
  bool allocated;

  // Optional variable mapping for fields with named variables
  std::shared_ptr<VariableMap> var_map;

  FieldMetadata() : policy(DataPolicy::OneCopy), rank(0), allocated(false) {}

  FieldMetadata(std::string n, DataPolicy p, int r, std::string desc)
      : name(std::move(n)), policy(p), rank(r), description(std::move(desc)),
        allocated(false) {}
};

inline auto policy_string(const FieldMetadata &metadata) -> std::string {
  static const std::unordered_map<DataPolicy, std::string> data_policy_map = {
      {DataPolicy::Staged, "Staged"},
      {DataPolicy::OneCopy, "OneCopy"},
      {DataPolicy::TwoCopy, "TwoCopy"},
  };
  const auto it = data_policy_map.find(metadata.policy);
  // Probably should guard for a failed find but it is literally impossible
  // to pass in an invalid DataPolicy.
  return it->second;
}

// Forward declaration
class MeshState;

/**
 * @brief Lightweight view of simulation data at a specific RK stage.
 *
 * Provides unified access to both Staged (per-RK-stage), TwoCopy, and
 * shared (OneCopy) data. Staged fields return the slice for this stage;
 * TwoCopy fields get the canonical storage for stage 0 and a work buffer
 * for other stages; shared fields are pass-through to the parent MeshState.
 */
class StageData {
 public:
  StageData(int stage, const MeshState *parent)
      : stage_(stage), parent_(parent) {}

  // Generic field access
  template <typename T = AthelasArray3D<double>>
  [[nodiscard]] auto get_field(const std::string &name) const -> T;

  // Access with variable name instead of index
  [[nodiscard]] auto get_var(const std::string &field,
                             const std::string &var_name, int i, int q) const
      -> double;
  [[nodiscard]] auto var_index(const std::string &field,
                               const std::string &var_name) const -> int;
  [[nodiscard]] auto has_field(const std::string &field) const -> bool;
  [[nodiscard]] auto has_variable(const std::string &field,
                                  const std::string &var_name) const -> bool;

  [[nodiscard]] auto comps() const -> atom::CompositionData *;
  [[nodiscard]] auto ionization_state() const -> atom::IonizationState *;
  [[nodiscard]] auto nvars(const std::string &field) const -> int;

  [[nodiscard]] auto enabled(const std::string &physics) const -> bool;
  [[nodiscard]] auto stage() const noexcept -> int { return stage_; }
  [[nodiscard]] auto mass_fractions(const std::string &field_name) const
      -> AthelasArray3D<double>;

  // The tracer columns of the evolved field.
  [[nodiscard]] auto tracers(const std::string &field_name) const
      -> AthelasArray3D<double>;

  // The blocks of the evolved field and the tracer names.
  [[nodiscard]] auto evolved_layout() const -> const EvolvedLayout &;
  [[nodiscard]] auto eos() const -> const eos::EOS &;
  [[nodiscard]] auto opac() const -> const Opacity &;
  [[nodiscard]] auto basis() const -> const basis::NodalBasis &;

  // Mesh for this RK stage. Stage 0 is the canonical mesh; later
  // stages get a work buffer. See MeshState::mesh()/mesh_stage().
  [[nodiscard]] auto mesh() const -> const Mesh &;

 private:
  int stage_;
  const MeshState *parent_;
};

/**
 * @brief Container for all simulation state data and metadata.
 *
 * Manages fields with support for multi-stage time integration.
 * Fields can be registered as either Staged (one copy per RK stage),
 * TwoCopy (single storage plus one work buffer),
 * or OneCopy (shared across stages). Provides a
 * runtime registry for dynamic field allocation and metadata queries.
 *
 * Access patterns:
 * - Stage-specific: `auto stage_data = mesh_state(stage)`
 *   - Then: `auto u = stage_data.get_field("evolved")`
 * - Direct access: `mesh_state.get_field("derived")`
 * - Metadata: `static int rho_idx = mesh_state.var_index("derived", "density")`
 */
class MeshState {
 public:
  MeshState(const ProblemIn *pin, int nstages);

  // MeshState is move only.
  MeshState(const MeshState &) = delete;
  auto operator=(const MeshState &) -> MeshState & = delete;
  MeshState(MeshState &&) noexcept = default;
  auto operator=(MeshState &&) noexcept -> MeshState & = default;
  ~MeshState() = default;

  [[nodiscard]] auto list_fields() const -> std::vector<std::string>;
  [[nodiscard]] auto get_field_category(const std::string &field) const
      -> std::string;
  [[nodiscard]] auto get_variable_names(const std::string &field) const
      -> std::vector<std::string>;

  [[nodiscard]] auto operator()(int stage) const -> StageData {
    return {stage, this};
  }

  [[nodiscard]] auto stage(int stage) const -> StageData {
    return {stage, this};
  }

  [[nodiscard]] auto n_stages() const noexcept -> int { return nstages_; }

  // --- Feature Flags ---
  [[nodiscard]] auto enabled(const std::string &physics) const -> bool {
    return params_->get<bool>(physics + ".enabled");
  }

  [[nodiscard]] auto composition_evolved() const noexcept -> bool {
    return has_field("mass_fractions");
  }

  // --- setup funcs ---
  void setup_composition(std::shared_ptr<atom::CompositionData> comps) {
    comps_ = std::move(comps);
  }

  void setup_ionization(std::shared_ptr<atom::IonizationState> ion) {
    ionization_state_ = std::move(ion);
  }

  void setup_basis(std::unique_ptr<basis::NodalBasis> basis) {
    basis_ = std::move(basis);
  }

  [[nodiscard]] auto basis() const -> const basis::NodalBasis &;

  [[nodiscard]] auto params() noexcept -> Params * { return params_.get(); }

  // Canonical (between-step / stage-0) mesh, holding x_l^n.
  [[nodiscard]] auto mesh() noexcept -> Mesh & { return mesh_; }
  [[nodiscard]] auto mesh() const noexcept -> const Mesh & { return mesh_; }

  // Single work buffer for the currently-active RK stage (stage >= 1). The
  // timestepper rebuilds it from the canonical mesh each stage; a stage mesh is
  // fully determined by the canonical mesh plus that stage's interface
  // positions, so one buffer suffices.
  [[nodiscard]] auto mesh_stage() noexcept -> Mesh & { return mesh_stage_; }
  [[nodiscard]] auto mesh_stage() const noexcept -> const Mesh & {
    return mesh_stage_;
  }

  template <typename T>
  [[nodiscard]] auto get_field(const std::string &name) const -> T {
    auto it = arrays_.find(name);
    if (it == arrays_.end()) {
      throw_athelas_error("Field does not exist: " + name);
    }

    return std::get<T>(it->second);
  }

  // Call f with the stored array of a field.
  template <typename F>
  decltype(auto) visit_field(const std::string &name, F &&f) const {
    auto it = arrays_.find(name);
    if (it == arrays_.end()) {
      throw_athelas_error("Field does not exist: " + name);
    }
    return std::visit(std::forward<F>(f), it->second);
  }

  // Get staged field at specific stage (subview)
  template <typename T = AthelasArray3D<double>>
  [[nodiscard]] auto get_field(const std::string &name, int stage) const -> T {
    if constexpr (std::is_same_v<T, AthelasArray1D<double>>) {
      return Kokkos::subview(get_field<AthelasArray2D<double>>(name), stage,
                             Kokkos::ALL);
    } else if constexpr (std::is_same_v<T, AthelasArray2D<double>>) {
      return Kokkos::subview(get_field<AthelasArray3D<double>>(name), stage,
                             Kokkos::ALL, Kokkos::ALL);
    } else if constexpr (std::is_same_v<T, AthelasArray3D<double>>) {
      return Kokkos::subview(get_field<AthelasArray4D<double>>(name), stage,
                             Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
    }
  }

  // Variable index access
  [[nodiscard]] auto var_index(const std::string &field,
                               const std::string &var_name) const -> int;

  [[nodiscard]] auto var_name(const std::string &field, int index) const
      -> std::string;

  [[nodiscard]] auto has_variable(const std::string &field,
                                  const std::string &var_name) const -> bool;

  [[nodiscard]] auto nvars(const std::string &field) const -> int;

  [[nodiscard]] auto comps() const -> atom::CompositionData *;
  [[nodiscard]] auto ionization_state() const -> atom::IonizationState *;
  [[nodiscard]] auto eos() -> eos::EOS &;
  [[nodiscard]] auto eos() const -> const eos::EOS &;
  [[nodiscard]] auto opac() -> Opacity &;
  [[nodiscard]] auto opac() const -> const Opacity &;

  [[nodiscard]] auto get_metadata(const std::string &field) const
      -> const FieldMetadata & {
    auto it = metadata_.find(field);
    if (it == metadata_.end()) {
      throw_athelas_error("Field not found: " + field);
    }
    return it->second;
  }

  [[nodiscard]] auto has_field(const std::string &field) const -> bool;
  [[nodiscard]] auto is_allocated(const std::string &field) const -> bool;
  [[nodiscard]] auto is_staged(const std::string &field) const -> bool;
  [[nodiscard]] auto is_onecopy(const std::string &field) const -> bool;
  [[nodiscard]] auto is_twocopy(const std::string &field) const -> bool;

  // The mass fraction entries of the evolved field. field_name must be
  // "evolved".
  [[nodiscard]] auto mass_fractions(const std::string &field_name,
                                    int stage = 0) const
      -> AthelasArray3D<double>;

  // The tracer entries of the evolved field field_name must be "evolved".
  [[nodiscard]] auto tracers(const std::string &field_name, int stage = 0) const
      -> AthelasArray3D<double>;

  // The blocks of the evolved field and the tracer names.
  [[nodiscard]] auto evolved_layout() const -> const EvolvedLayout & {
    return evolved_layout_;
  }
  [[nodiscard]] auto field_info() const -> std::string;

  friend class StageData;

  // Register and allocate a field
  template <typename... Dims>
  void register_field(std::string name, DataPolicy policy,
                      std::string description, Dims... dims) {
    assert(!metadata_.contains(name) && "Field already registered!");

    // Create metadata
    metadata_[name] =
        FieldMetadata{name, policy, sizeof...(dims), std::move(description)};
    metadata_[name].allocated = true;

    // Allocate the array. Kind of awful.
    constexpr auto rank = sizeof...(dims);
    if (policy == DataPolicy::Staged) {
      switch (rank) {
      case 1:
        arrays_[name] =
            allocate_nd<AthelasArray2D<double>>(name, nstages_, dims...);
        break;
      case 2:
        arrays_[name] =
            allocate_nd<AthelasArray3D<double>>(name, nstages_, dims...);
        break;
      case 3:
        arrays_[name] =
            allocate_nd<AthelasArray4D<double>>(name, nstages_, dims...);
        break;
      case 4:
        arrays_[name] =
            allocate_nd<AthelasArray5D<double>>(name, nstages_, dims...);
        break;
      default:
        throw_athelas_error("MeshState: Field registration of rank " +
                            std::to_string(rank) + " is not supported!");
        break;
      }
    } else if (policy == DataPolicy::TwoCopy) {
      switch (rank) {
      case 1:
        arrays_[name] = allocate_nd<AthelasArray2D<double>>(name, 2, dims...);
        break;
      case 2:
        arrays_[name] = allocate_nd<AthelasArray3D<double>>(name, 2, dims...);
        break;
      case 3:
        arrays_[name] = allocate_nd<AthelasArray4D<double>>(name, 2, dims...);
        break;
      case 4:
        arrays_[name] = allocate_nd<AthelasArray5D<double>>(name, 2, dims...);
        break;
      default:
        throw_athelas_error("MeshState: Field registration of rank " +
                            std::to_string(rank) + " is not supported!");
        break;
      }

    } else {
      switch (rank) {
      case 1:
        arrays_[name] = allocate_nd<AthelasArray1D<double>>(name, dims...);
        break;
      case 2:
        arrays_[name] = allocate_nd<AthelasArray2D<double>>(name, dims...);
        break;
      case 3:
        arrays_[name] = allocate_nd<AthelasArray3D<double>>(name, dims...);
        break;
      case 4:
        arrays_[name] = allocate_nd<AthelasArray4D<double>>(name, dims...);
        break;
      default:
        throw_athelas_error("MeshState: Field registration of rank " +
                            std::to_string(rank) + " is not supported!");
        break;
      }
    }
  }

  // Register field with variable names
  template <typename... Dims>
  void register_field(std::string name, DataPolicy policy,
                      std::string description,
                      std::vector<std::string> var_names, Dims... dims) {
    std::array<std::size_t, sizeof...(dims)> checker{
        static_cast<std::size_t>(dims)...};

    if (checker.back() != var_names.size()) {
      throw_athelas_error("MeshState::register_field: Last input dimension "
                          "must match var_names.size()!");
    }
    register_field(name, policy, description, dims...);

    auto var_map = std::make_shared<VariableMap>();
    for (std::size_t i = 0; i < var_names.size(); ++i) {
      var_map->add(std::move(var_names[i]), static_cast<int>(i));
    }
    metadata_[name].var_map = std::move(var_map);
  }

 private:
  template <typename T, typename... Dims>
  auto allocate_nd(const std::string &name, Dims... dims) -> T {
    return T(name, dims...);
  }

  // The columns `range` of the evolved field at a stage. `what` names the block
  // in the errors.
  [[nodiscard]] auto evolved_block(const std::string &field_name,
                                   IndexRange range, int stage,
                                   const char *what) const
      -> AthelasArray3D<double>;

  Mesh mesh_; // canonical mesh == stage 0
  Mesh mesh_stage_; // work buffer for the active stage (>= 1)
  std::unique_ptr<Params> params_;
  EvolvedLayout evolved_layout_;
  std::unordered_map<std::string, FieldMetadata> metadata_;

  using array_type =
      std::variant<AthelasArray1D<double>, AthelasArray2D<double>,
                   AthelasArray3D<double>, AthelasArray4D<double>,
                   AthelasArray5D<double>>;
  std::unordered_map<std::string, array_type> arrays_;

  int nstages_;

  // misc
  std::shared_ptr<atom::CompositionData> comps_;
  std::shared_ptr<atom::IonizationState> ionization_state_;
  std::unique_ptr<eos::EOS> eos_;
  std::unique_ptr<Opacity> opac_;
  std::unique_ptr<basis::NodalBasis> basis_;
};

template <typename T>
auto StageData::get_field(const std::string &name) const -> T {
  assert(parent_->is_allocated(name) && "Field not allocated!");
  const auto &metadata = parent_->get_metadata(name);

  if (metadata.policy == DataPolicy::Staged) {
    return parent_->get_field<T>(name, stage_);
  }
  if (metadata.policy == DataPolicy::TwoCopy) {
    const int stage_idx = (stage_ > 0) ? 1 : 0;
    return parent_->get_field<T>(name, stage_idx);
  }
  return parent_->get_field<T>(name);
}

} // namespace athelas
