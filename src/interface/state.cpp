#include "interface/state.hpp"
#include "composition/compdata.hpp"
#include "utils/error.hpp"

namespace athelas {

using atom::CompositionData;
using atom::IonizationState;

// --- StageData ---

[[nodiscard]] auto StageData::enabled(const std::string &physics) const
    -> bool {
  return parent_->enabled(physics);
}

auto StageData::get_var(const std::string &field, const std::string &var_name,
                        const int i, const int q) const -> double {
  const int var_idx = parent_->var_index(field, var_name);
  auto var = get_field(field);
  return var(i, q, var_idx);
}

[[nodiscard]] auto StageData::var_index(const std::string &field,
                                        const std::string &var_name) const
    -> int {
  return parent_->var_index(field, var_name);
}

[[nodiscard]] auto StageData::has_field(const std::string &field) const
    -> bool {
  return parent_->has_field(field);
}

[[nodiscard]] auto StageData::has_variable(const std::string &field,
                                           const std::string &var_name) const
    -> bool {
  return parent_->has_variable(field, var_name);
}

[[nodiscard]] auto StageData::nvars(const std::string &field) const -> int {
  return parent_->nvars(field);
}

auto StageData::comps() const -> atom::CompositionData * {
  return parent_->comps();
}

auto StageData::ionization_state() const -> atom::IonizationState * {
  return parent_->ionization_state();
}

auto StageData::mass_fractions(const std::string &name) const
    -> AthelasArray3D<double> {
  return parent_->mass_fractions(name, stage_);
}

auto StageData::tracers(const std::string &name) const
    -> AthelasArray3D<double> {
  return parent_->tracers(name, stage_);
}

auto StageData::evolved_layout() const -> const EvolvedLayout & {
  return parent_->evolved_layout();
}

[[nodiscard]] auto StageData::eos() const -> const eos::EOS & {
  return parent_->eos();
}

[[nodiscard]] auto StageData::opac() const -> const Opacity & {
  return parent_->opac();
}

[[nodiscard]] auto StageData::basis() const -> const basis::NodalBasis & {
  return parent_->basis();
}

[[nodiscard]] auto StageData::mesh() const -> const Mesh & {
  if (stage_ == 0) {
    return parent_->mesh();
  }
  return parent_->mesh_stage();
}

// --- MeshState ---

MeshState::MeshState(const ProblemIn *const pin, const int nstages)
    : mesh_(pin), mesh_stage_(pin), params_(std::make_unique<Params>()),
      evolved_layout_(*pin->param()), nstages_(nstages) {

  const bool composition_enabled =
      pin->param()->get<bool>("physics.composition.enabled");
  const bool ionization_enabled =
      pin->param()->get<bool>("physics.ionization.enabled");
  const bool gravity_enabled =
      pin->param()->get<bool>("physics.gravity.enabled");
  const bool thermal_engine_enabled =
      pin->param()->get<bool>("physics.engine.thermal.enabled");
  // Nickel decay and mixing change the mass fractions.
  const bool composition_evolved =
      pin->param()->get<bool>("physics.heating.nickel.enabled") ||
      (composition_enabled && pin->param()->get<bool>("physics.mix.enabled"));
  const bool nickel_evolved =
      pin->param()->get<bool>("physics.heating.nickel.enabled");
  const bool rad_enabled = pin->param()->get<bool>("physics.radiation.enabled");
  const int nnodes = pin->param()->get<int>("basis.nnodes");

  params_->add("nnodes", nnodes);
  params_->add("n_stages", nstages);
  params_->add("composition.enabled", composition_enabled);
  params_->add("gravity.enabled", gravity_enabled);
  params_->add("ionization.enabled", ionization_enabled);
  params_->add("composition_evolved", composition_evolved);
  params_->add("nickel_evolved", nickel_evolved);
  params_->add("radiation.enabled", rad_enabled);
  params_->add("engine.thermal.enabled", thermal_engine_enabled);
  params_->add("mix.enabled", pin->param()->get<bool>("physics.mix.enabled"));

  // microphysics
  eos_ = std::make_unique<eos::EOS>(eos::initialize_eos(pin));
  opac_ = std::make_unique<Opacity>(initialize_opacity(pin));
}

/**
 * @brief List all allocated fields
 */
[[nodiscard]] auto MeshState::list_fields() const -> std::vector<std::string> {
  std::vector<std::string> fields;
  fields.reserve(arrays_.size());
  for (const auto &[name, _] : arrays_) {
    fields.push_back(name);
  }
  return fields;
}

/**
 * @brief Get list of variable names for a field, or empty if none
 */
[[nodiscard]] auto MeshState::get_variable_names(const std::string &field) const
    -> std::vector<std::string> {
  const auto &meta = get_metadata(field);
  if (meta.var_map) {
    return meta.var_map->list();
  }
  return {};
}

[[nodiscard]] auto MeshState::comps() const -> atom::CompositionData * {
  return comps_.get();
}

[[nodiscard]] auto MeshState::eos() const -> const eos::EOS & {
  if (!eos_) {
    throw_athelas_error("EOS not initialized!");
  }
  return *eos_;
}

[[nodiscard]] auto MeshState::eos() -> eos::EOS & {
  if (!eos_) {
    throw_athelas_error("EOS not initialized!");
  }
  return *eos_;
}

[[nodiscard]] auto MeshState::opac() const -> const Opacity & {
  if (!opac_) {
    throw_athelas_error("Opacity not initialized!");
  }
  return *opac_;
}

[[nodiscard]] auto MeshState::ionization_state() const
    -> atom::IonizationState * {
  return ionization_state_.get();
}
// Variable index access
[[nodiscard]] auto MeshState::var_index(const std::string &field,
                                        const std::string &var_name) const
    -> int {
  const auto &meta = get_metadata(field);
  if (!meta.var_map) {
    throw std::runtime_error("Field " + field + " has no variable mapping");
  }
  return meta.var_map->index(var_name);
}

[[nodiscard]] auto MeshState::var_name(const std::string &field,
                                       int index) const -> std::string {
  const auto &meta = get_metadata(field);
  if (!meta.var_map) {
    throw std::runtime_error("Field " + field + " has no variable mapping");
  }
  return meta.var_map->name(index);
}

[[nodiscard]] auto MeshState::has_variable(const std::string &field,
                                           const std::string &var_name) const
    -> bool {
  auto it = metadata_.find(field);
  if (it == metadata_.end() || !it->second.var_map) {
    return false;
  }
  return it->second.var_map->has(var_name);
}

/**
 * @brief returns number of variables in a field
 */
[[nodiscard]] auto MeshState::nvars(const std::string &field) const -> int {
  auto it = arrays_.find(field);
  if (it == arrays_.end()) {
    throw_athelas_error("Field not allocated: " + field);
  }

  // Use visitor to get the last extent
  return std::visit(
      [](auto &&arr) -> int {
        using ArrayType = std::decay_t<decltype(arr)>;
        constexpr int rank = ArrayType::rank;
        return static_cast<int>(arr.extent(rank - 1)); // Last dimension
      },
      it->second);
}

[[nodiscard]] auto MeshState::has_field(const std::string &field) const
    -> bool {
  return metadata_.contains(field);
}

[[nodiscard]] auto MeshState::is_allocated(const std::string &field) const
    -> bool {
  auto it = metadata_.find(field);
  return it != metadata_.end() && it->second.allocated;
}

[[nodiscard]] auto MeshState::is_staged(const std::string &field) const
    -> bool {
  return get_metadata(field).policy == DataPolicy::Staged;
}

[[nodiscard]] auto MeshState::is_onecopy(const std::string &field) const
    -> bool {
  return get_metadata(field).policy == DataPolicy::OneCopy;
}

[[nodiscard]] auto MeshState::is_twocopy(const std::string &field) const
    -> bool {
  return get_metadata(field).policy == DataPolicy::TwoCopy;
}

[[nodiscard]] auto
MeshState::evolved_block(const std::string &field_name, const IndexRange range,
                         const int stage, const char *what) const
    -> AthelasArray3D<double> {
  if (field_name != "evolved") {
    throw_athelas_error("Field " + field_name + " has no " + what +
                        " (only the evolved field has).");
  }
  if (range.empty()) {
    throw_athelas_error("The evolved field has no " + std::string(what) + ".");
  }
  const auto &meta = get_metadata(field_name);
  const int stage_idx =
      meta.policy == DataPolicy::TwoCopy && stage > 0 ? 1 : stage;
  if (meta.policy == DataPolicy::Staged || meta.policy == DataPolicy::TwoCopy) {
    auto field = get_field<AthelasArray4D<double>>(field_name);
    return Kokkos::subview(field, stage_idx, Kokkos::ALL, Kokkos::ALL,
                           Kokkos::make_pair(range.s, range.e + 1));
  }
  auto field = get_field<AthelasArray3D<double>>(field_name);
  return Kokkos::subview(field, Kokkos::ALL, Kokkos::ALL,
                         Kokkos::make_pair(range.s, range.e + 1));
}

[[nodiscard]] auto MeshState::mass_fractions(const std::string &field_name,
                                             int stage) const
    -> AthelasArray3D<double> {
  return evolved_block(field_name, evolved_layout_.composition(), stage,
                       "composition data");
}

[[nodiscard]] auto MeshState::tracers(const std::string &field_name,
                                      int stage) const
    -> AthelasArray3D<double> {
  return evolved_block(field_name, evolved_layout_.tracers(), stage, "tracers");
}

[[nodiscard]] auto MeshState::field_info() const -> std::string {
  std::string info = "# --- Registered Fields ---\n";

  for (const auto &[name, arr_variant] : arrays_) {
    const auto &metadata = get_metadata(name);
    const auto policy = policy_string(metadata);

    // Field name and policy
    info += "\n" + metadata.name;
    info += " [" + policy + "]";

    info += ":\n";
    info += "#  Description: " + metadata.description + "\n";

    // Variable names if available
    if (metadata.var_map) {
      info += "#  Variables: ";
      const auto &vars = metadata.var_map->list();
      for (size_t i = 0; i < vars.size(); ++i) {
        if (i > 0) {
          info += ", ";
        }
        info += vars[i];
      }
      info += "\n";
    }
  }

  return info;
}

[[nodiscard]] auto MeshState::basis() const -> const basis::NodalBasis & {
  if (!basis_) {
    throw_athelas_error("Fluid basis not initialized!");
  }
  return *basis_;
}
} // namespace athelas
