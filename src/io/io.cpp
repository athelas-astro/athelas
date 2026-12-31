#include "io/io.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <iomanip>
#include <map>
#include <print>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "H5Cpp.h"

#include "build_info.hpp"
#include "geometry/mesh.hpp"
#include "interface/packages_base.hpp"
#include "limiters/slope_limiter.hpp"

namespace athelas {

using basis::NodalBasis;

namespace io {

/**
 * Write to standard output a curated, human-readable summary of the run
 * The complete parameter set is always captured in the HDF5 output; this is a
 * curated view, not an exhaustive dump.
 * Every line is prefixed with `# `.
 **/
void print_simulation_parameters(Mesh &mesh, ProblemIn *pin,
                                 const PackageManager *packages,
                                 const PackageManager *split_packages,
                                 const bool restart) {
  auto *const p = pin->param();

  // --- local formatting helpers ---
  const auto section = [](std::string_view name) -> void {
    std::println("# --- {} ---", name);
  };

  const auto row = [](std::string_view label, const auto &value) -> void {
    std::println("#   {:<18}{}", label, value);
  };
  // Wrap a value with sci() to flag it for scientific notation; the result is a
  // string, so it composes with row() and with larger std::format() rows.
  const auto sci = [](double value) -> std::string {
    return std::format("{:.3e}", value);
  };

  const int nnodes = p->get<int>("basis.nnodes");
  const bool rad_enabled = p->get<bool>("physics.radiation.enabled");
  const bool gravity_enabled = p->get<bool>("physics.gravity.enabled");
  const bool comps_enabled = p->get<bool>("physics.composition.enabled");
  const bool ionization_enabled = p->get<bool>("physics.ionization.enabled");
  const bool heating_enabled = p->get<bool>("physics.heating.active");
  const bool engine_enabled = p->get<bool>("physics.engine.enabled");

  const auto on_off = [](const bool value) -> std::string_view {
    return value ? "on" : "off";
  };

  std::println("# === Run parameters ===");
  std::println("");

  section("General");
  row("problem", p->get<std::string>("problem.name"));
  row("mode", restart ? "restart" : "new run");
  std::println("");

  section("Grid");
  row("geometry", p->get<std::string>("mesh.geometry"));
  const auto mesh_type = p->get<std::string>("mesh.type");
  std::string spacing = mesh_type;
  if (mesh_type == "tanh" && p->contains("mesh.tanh.inner")) {
    spacing = std::format("tanh (inner {}, outer {})",
                          p->get<double>("mesh.tanh.inner"),
                          p->get<double>("mesh.tanh.outer"));
  }
  if (p->contains("mesh.variable")) {
    const auto mesh_variable = p->get<std::string>("mesh.variable");
    if (mesh_variable != "radius") {
      spacing += std::format(" in {}", mesh_variable);
    }
  }
  row("spacing", spacing);
  row("cells", mesh.n_elements());
  row("nodes / cell", mesh.n_nodes());
  row("domain",
      std::format("[{}, {}]", sci(mesh.get_x_l()), sci(mesh.get_x_r())));
  std::println("");

  section("Time integration");
  row("integrator", p->get<std::string>("time.integrator_string"));
  row("spatial order", nnodes);
  row("cfl", p->get<double>("problem.cfl"));
  row("t_end", sci(p->get<double>("time.t_end")));
  const auto nlim = p->get<double>("time.nlim");
  row("cycle limit",
      nlim < 0 ? std::string("none") : std::format("{:.0f}", nlim));
  if (p->contains("output.dt_fixed")) {
    row("dt_fixed", sci(p->get<double>("output.dt_fixed")));
  } else {
    row("dt_init",
        std::format("{} (growth {})", sci(p->get<double>("output.dt_init")),
                    p->get<double>("output.dt_growth_frac")));
  }
  std::println("");

  section("Output");
  row("directory", p->get<std::string>("output.dir"));
  const auto &basename = p->get_ref<std::string>("output.basename");
  if (!basename.empty()) {
    row("basename", basename);
  }
  row("dt_hdf5", sci(p->get<double>("output.dt_hdf5")));
  if (p->get<bool>("output.history_enabled")) {
    row("history",
        std::format("{} (dt {})", p->get<std::string>("output.hist_fn"),
                    sci(p->get<double>("output.hist_dt"))));
  } else {
    row("history", "disabled");
  }
  row("ncycle_out", p->get<int>("output.ncycle_out"));
  std::println("");

  section("EOS");
  const auto eos_type = p->get<std::string>("eos.type");
  row("type", eos_type);
  if (eos_type == "polytropic" && p->contains("eos.k")) {
    row("k", p->get<double>("eos.k"));
    row("n", p->get<double>("eos.n"));
  } else if (eos_type == "ideal" || eos_type == "marshak") {
    // Only these consume eos.gamma; paczynski ignores it.
    row("gamma", std::format("{:.6g}", p->get<double>("eos.gamma")));
  }
  std::println("");

  section("Limiters");
  const bool slope_fluid = p->get<bool>("limiter.slope.fluid.enabled");
  const bool slope_radiation =
      rad_enabled && p->get<bool>("limiter.slope.radiation.enabled");
  if (nnodes == 1) {
    row("slope", "n/a (spatial order 1)");
  } else if (!slope_fluid && !slope_radiation) {
    row("slope", "off");
  } else {
    const auto method = p->get<std::string>("limiter.slope.method");
    const std::string_view variables =
        p->get<bool>("limiter.slope.characteristic") ? "characteristic"
                                                     : "component";
    const std::string_view systems =
        slope_fluid && slope_radiation ? "fluid, radiation"
                                       : (slope_fluid ? "fluid" : "radiation");
    row("slope", std::format("{} ({}) on {}", method, variables, systems));
    if (method == "weno") {
      row("weno", std::format("gamma {}/{}/{}, jump_scale {}",
                              p->get<double>("limiter.slope.weno.gamma_l"),
                              p->get<double>("limiter.slope.weno.gamma_i"),
                              p->get<double>("limiter.slope.weno.gamma_r"),
                              p->get<double>("limiter.slope.weno.jump_scale")));
    } else {
      const auto prefix = std::format("limiter.slope.{}", method);
      row(method,
          std::format("b_tvd {}, m_tvb {}", p->get<double>(prefix + ".b_tvd"),
                      p->get<double>(prefix + ".m_tvb")));
    }
    if (p->get<bool>("limiter.slope.troubled_cell.enabled")) {
      row("troubled cell",
          std::format("{}, threshold {}",
                      p->get<std::string>("limiter.slope.troubled_cell.method"),
                      p->get<double>("limiter.slope.troubled_cell.threshold")));
    }
  }
  if (p->contains("limiter.bound.fluid.enabled")) {
    std::string bound = std::format(
        "fluid {}", on_off(p->get<bool>("limiter.bound.fluid.enabled")));
    if (rad_enabled) {
      bound +=
          std::format(", radiation {}",
                      on_off(p->get<bool>("limiter.bound.radiation.enabled")));
    }
    row("bound", bound);
  }
  std::println("");

  section("Fluid");
  row("BC (inner)", p->get<std::string>("fluid.bc.i"));
  row("BC (outer)", p->get<std::string>("fluid.bc.o"));
  std::println("");

  if (rad_enabled) {
    section("Radiation");
    row("transport",
        p->get<bool>("radiation.implicit") ? "implicit" : "explicit");
    row("transport model", p->get<std::string>("radiation.model"));
    row("BC (inner)", p->get<std::string>("radiation.bc.i"));
    row("BC (outer)", p->get<std::string>("radiation.bc.o"));
    const auto opac_type = p->get<std::string>("opacity.type");
    if (opac_type == "tabular") {
      row("opacity",
          std::format("tabular ({})", p->get<std::string>("opacity.filename")));
    } else if (opac_type == "constant") {
      row("opacity",
          std::format("constant  kR={}  kP={}", p->get<double>("opacity.kR"),
                      p->get<double>("opacity.kP")));
    } else if (opac_type == "powerlaw") {
      row("opacity", std::format("powerlaw  kR={}  kP={}  rho^{}  T^{}",
                                 p->get<double>("opacity.kR"),
                                 p->get<double>("opacity.kP"),
                                 p->get<double>("opacity.rho_exp"),
                                 p->get<double>("opacity.t_exp")));
    } else {
      row("opacity", opac_type);
    }
    row("opacity floor", p->get<std::string>("opacity.floors.type"));
    if (p->get<bool>("radiation.implicit")) {
      row("step control",
          std::format(
              "dE/E <= {}, dE_mode <= {}, df <= {}",
              p->get<double>("radiation.timestep.max_fractional_change_e"),
              p->get<double>("radiation.timestep.max_fractional_change_e_mode"),
              p->get<double>("radiation.timestep.max_change_f")));
      // rtol, the rtol range when rtol_max differs, atol when nonzero.
      const auto newton = [&](const std::string &level) -> std::string {
        const auto key = "radiation.newton." + level;
        const double rtol = p->get<double>(key + ".rtol");
        std::string text = std::format("rtol {}", sci(rtol));
        const auto rtol_max_key = key + ".rtol_max";
        if (p->contains(rtol_max_key)) {
          const double rtol_max = p->get<double>(rtol_max_key);
          if (rtol_max != rtol) {
            text += std::format("..{}", sci(rtol_max));
          }
        }
        const double atol = p->get<double>(key + ".atol");
        if (atol > 0.0) {
          text += std::format(", atol {}", sci(atol));
        }
        return text +
               std::format(", max {} iters", p->get<int>(key + ".max_iter"));
      };
      row("newton inner", newton("inner"));
      row("newton outer", newton("outer"));
    }
    std::println("");
  }

  if (gravity_enabled) {
    section("Gravity");
    const auto gravity_model = p->get<std::string>("gravity.model");
    row("model", gravity_model);
    if (gravity_model == "constant") {
      row("g", p->get<double>("gravity.gval"));
    }
    std::println("");
  }

  if (heating_enabled) {
    section("Heating");
    const bool nickel = p->get<bool>("physics.heating.nickel.enabled");
    row("nickel", nickel ? "enabled" : "disabled");
    if (nickel && p->contains("heating.nickel.model")) {
      row("model", p->get<std::string>("heating.nickel.model"));
    }
    std::println("");
  }

  if (comps_enabled) {
    section("Composition");
    row("species", p->get<int>("composition.ncomps"));
    if (ionization_enabled) {
      row("ionization",
          std::format(
              "Saha ({} species) + More mean charge",
              p->get<std::vector<int>>("ionization.saha_charge").size()));
    }
    std::println("");
  }

  if (engine_enabled && p->get<bool>("physics.engine.thermal.enabled")) {
    section("Thermal engine");
    row("energy", sci(p->get<double>("physics.engine.thermal.energy")));
    row("mode", p->get<std::string>("physics.engine.thermal.mode"));
    row("t_end", p->get<double>("physics.engine.thermal.tend"));
    row("deposition",
        std::format("from cell {}, mass width {} Msun",
                    p->get<int>("physics.engine.thermal.mstart"),
                    p->get<double>("physics.engine.thermal.mend")));
    std::println("");
  }

  const bool diag_od = p->get<bool>("diagnostics.optical_depth.enabled");
  const bool diag_ph = p->get<bool>("diagnostics.photosphere.enabled");
  const bool diag_sh = p->get<bool>("diagnostics.shock.enabled");
  const bool diag_lum = p->get<bool>("diagnostics.outer_luminosity.enabled");
  if (diag_od || diag_ph || diag_sh || diag_lum) {
    section("Diagnostics");
    if (diag_od) {
      row("optical depth", "enabled");
    }
    if (diag_ph) {
      row("photosphere",
          std::format("tau = {}",
                      p->get<double>("diagnostics.photosphere.tau")));
    }
    if (diag_sh) {
      if (p->contains("diagnostics.shock.min_strength")) {
        row("shock",
            std::format("min strength {}",
                        p->get<double>("diagnostics.shock.min_strength")));
      } else {
        row("shock", "enabled");
      }
    }
    if (diag_lum) {
      row("outer luminosity", "enabled");
    }
    std::println("");
  }

  // authoritative package list, sourced from the managers
  section("Registered packages");
  std::print("#   ");
  bool first = true;
  if (packages != nullptr) {
    for (const auto name : packages->get_package_names()) {
      std::print("{}{}", first ? "" : ", ", name);
      first = false;
    }
  }
  if (split_packages != nullptr) {
    for (const auto name : split_packages->get_package_names()) {
      std::print("{}{} (operator split)", first ? "" : ", ", name);
      first = false;
    }
  }
  std::println("{}", first ? "(none)" : "");
  std::println("");
}

/**
 * Write simulation output to disk
 **/

// Helper class for HDF5 output management
class HDF5Writer {
 private:
  H5::H5File file_;
  std::map<std::string, H5::Group> groups_;

 public:
  explicit HDF5Writer(const std::string &filename)
      : file_(filename, H5F_ACC_TRUNC) {}

  // Create group hierarchy
  void create_group(const std::string &path) {
    if (groups_.contains(path)) {
      return;
    }
    // Create parent groups recursively
    size_t pos = path.find_last_of('/');
    if (pos != std::string::npos && pos > 0) {
      std::string parent = path.substr(0, pos);
      create_group(parent);
    }
    groups_[path] = file_.createGroup(path);
  }

  // Write scalar metadata
  template <typename T>
  void write_scalar(const std::string &path, const T &value,
                    const H5::DataType &h5type) {
    std::array<hsize_t, 1> dim = {1};
    H5::DataSpace space(1, dim.data());
    H5::DataSet dataset = file_.createDataSet(path, h5type, space);
    dataset.write(&value, h5type);
  }

  // Write string metadata
  void write_string(const std::string &path, const std::string &value) {
    std::array<hsize_t, 1> dim = {1};
    H5::DataSpace space(1, dim.data());
    H5::StrType stringtype(H5::PredType::C_S1, H5T_VARIABLE);
    H5::DataSet dataset = file_.createDataSet(path, stringtype, space);
    dataset.write(value, stringtype);
  }

  // Write 1D vector metadata
  template <typename T>
  void write_vector(const std::string &path, const std::vector<T> &values,
                    const H5::DataType &h5type) {
    if (values.empty()) {
      // Avoid creating zero-length dataset (optional)
      std::cerr << "Warning: skipping empty vector for path " << path << "\n";
      return;
    }

    // Dataspace: 1D array of size values.size()
    std::array<hsize_t, 1> dims = {values.size()};
    H5::DataSpace space(1, dims.data());

    // Create dataset and write
    H5::DataSet dataset = file_.createDataSet(path, h5type, space);
    dataset.write(values.data(), h5type);
  }

  // Write attribute to a dataset or group
  template <typename T>
  void write_attribute(const std::string &obj_path,
                       const std::string &attr_name, const T &value,
                       const H5::DataType &h5type) {
    H5::DataSet dataset = file_.openDataSet(obj_path);
    std::array<hsize_t, 1> dim = {1};
    H5::DataSpace attr_space(1, dim.data());
    H5::Attribute attr = dataset.createAttribute(attr_name, h5type, attr_space);
    attr.write(h5type, &value);
  }

  // Write string attribute
  void write_string_attribute(const std::string &obj_path,
                              const std::string &attr_name,
                              const std::string &value) {
    H5::DataSet dataset = file_.openDataSet(obj_path);
    H5::StrType stringtype(H5::PredType::C_S1, H5T_VARIABLE);
    std::array<hsize_t, 1> dim = {1};
    H5::DataSpace attr_space(1, dim.data());
    H5::Attribute attr =
        dataset.createAttribute(attr_name, stringtype, attr_space);
    attr.write(stringtype, value);
  }

  template <typename ViewType>
  void write_view(const ViewType &view, const std::string &dataset_name) {
    static_assert(Kokkos::is_view<ViewType>::value,
                  "write_view expects a Kokkos::View");
    using value_type = typename ViewType::value_type;
    std::vector<hsize_t> dims(view.rank());
    for (size_t r = 0; r < view.rank(); ++r) {
      dims[r] = static_cast<hsize_t>(view.extent(r));
    }
    H5::DataSpace file_space(view.rank(), dims.data());
    H5::DataSet dataset = file_.createDataSet(
        dataset_name, h5_predtype<value_type>(), file_space);
    using HostMirror = typename ViewType::HostMirror;
    HostMirror host_view = Kokkos::create_mirror_view(view);
    Kokkos::deep_copy(host_view, view);
    dataset.write(host_view.data(), h5_predtype<value_type>(),
                  file_space, // mem space
                  file_space); // file space
  }

  // Write MeshState field with metadata
  void write_field(const MeshState &mesh_state, const std::string &field_name,
                   const std::string &group_path, int stage = 0) {
    const auto &metadata = mesh_state.get_metadata(field_name);
    const auto policy = policy_string(metadata);
    std::string dataset_path = group_path + "/" + field_name;

    // Write the selected stage for staged fields and the shared view for
    // one-copy fields. Dispatch on the registered rank so restart-support
    // fields do not have to use the evolved field's rank.
    const auto stage_data = mesh_state(stage);
    if (field_name == "interface") {
      write_view(mesh_state.get_field<AthelasArray3D<double>>(field_name),
                 dataset_path);
    } else {
      switch (metadata.rank) {
      case 1:
        write_view(stage_data.get_field<AthelasArray1D<double>>(field_name),
                   dataset_path);
        break;
      case 2:
        write_view(stage_data.get_field<AthelasArray2D<double>>(field_name),
                   dataset_path);
        break;
      case 3:
        write_view(stage_data.get_field<AthelasArray3D<double>>(field_name),
                   dataset_path);
        break;
      case 4:
        if (metadata.policy != DataPolicy::OneCopy) {
          throw_athelas_error("HDF5: staged rank-4 field is not supported: " +
                              field_name);
        }
        write_view(mesh_state.get_field<AthelasArray4D<double>>(field_name),
                   dataset_path);
        break;
      default:
        throw_athelas_error("HDF5: unsupported field rank for " + field_name);
      }
    }

    // Write metadata as attributes
    write_string_attribute(dataset_path, "description", metadata.description);
    write_string_attribute(dataset_path, "policy", policy);
    write_attribute(dataset_path, "rank", metadata.rank,
                    H5::PredType::NATIVE_INT);

    int nvars = mesh_state.nvars(field_name);
    write_attribute(dataset_path, "nvars", nvars, H5::PredType::NATIVE_INT);

    // Write variable names if available
    auto var_names = mesh_state.get_variable_names(field_name);
    if (!var_names.empty()) {
      std::string var_str;
      for (size_t i = 0; i < var_names.size(); ++i) {
        if (i > 0) {
          var_str += ",";
        }
        var_str += var_names[i];
      }
      write_string_attribute(dataset_path, "variables", var_str);
    }
  }

  // Write all fields from MeshState
  void write_all_fields(const MeshState &mesh_state,
                        const std::string &base_group, int stage = 0) {
    create_group(base_group);

    for (const auto &field_name : mesh_state.list_fields()) {
      // skip list: stage work fields that fill_derived and the hydro update
      // regenerate
      if (field_name == "dtau_dt" || field_name == "face_pressure_offset") {
        continue;
      }
      write_field(mesh_state, field_name, base_group, stage);
    }
  }

  // Write variable metadata
  void write_variable_metadata(
      const MeshState &mesh_state,
      const std::string &base_group = "/metadata/variables") {
    create_group(base_group);

    for (const auto &field_name : mesh_state.list_fields()) {
      auto var_names = mesh_state.get_variable_names(field_name);

      if (var_names.empty()) {
        // No named variables - create generic entries
        int nvars = mesh_state.nvars(field_name);
        for (int i = 0; i < nvars; ++i) {
          std::string var_name = field_name + "_" + std::to_string(i);
          std::string var_path = base_group;
          var_path.append("/").append(var_name);
          create_group(var_path);
          write_string(var_path + "/location", field_name);
          write_scalar(var_path + "/index", i, H5::PredType::NATIVE_INT);
        }
      } else {
        // Named variables
        for (size_t i = 0; i < var_names.size(); ++i) {
          std::string var_path = base_group + "/" + var_names[i];
          create_group(var_path);
          write_string(var_path + "/location", field_name);
          write_scalar(var_path + "/index", static_cast<int>(i),
                       H5::PredType::NATIVE_INT);
        }
      }
    }
  }

  // Write field registry metadata
  void write_field_registry(
      const MeshState &mesh_state,
      const std::string &base_group = "/metadata/field_registry") {
    create_group(base_group);

    for (const auto &field_name : mesh_state.list_fields()) {
      const auto &metadata = mesh_state.get_metadata(field_name);
      const auto policy = policy_string(metadata);
      std::string field_path = base_group;
      field_path.append("/").append(field_name);
      create_group(field_path);

      write_string(field_path + "/description", metadata.description);
      write_string(field_path + "/policy", policy);
      write_scalar(field_path + "/rank", metadata.rank,
                   H5::PredType::NATIVE_INT);
      write_scalar(field_path + "/nvars", mesh_state.nvars(field_name),
                   H5::PredType::NATIVE_INT);
    }
  }
};

void write_output(const MeshState &mesh_state, Mesh &mesh,
                  const PackageManager *packages,
                  const PackageManager *split_packages, ProblemIn *pin,
                  const std::string &filename, const SimInfo &info) {
  HDF5Writer writer(filename);

  // Create structure
  writer.create_group("/params");
  writer.create_group("/mesh");
  writer.create_group("/fields");
  writer.create_group("/metadata");
  writer.create_group("/info");
  writer.create_group("/basis");
  writer.create_group("/package_state");
  if (mesh_state.enabled("radiation")) {
    writer.create_group("/basis/radiation");
  }

  // Write simulation info.
  writer.write_scalar("/info/last_cycle", info.last_cycle,
                      H5::PredType::NATIVE_INT);
  writer.write_scalar("/info/time", info.time, H5::PredType::NATIVE_DOUBLE);
  writer.write_scalar("/info/dt", info.dt, H5::PredType::NATIVE_DOUBLE);
  writer.write_scalar("/info/dt_cap", info.dt_cap, H5::PredType::NATIVE_DOUBLE);
  writer.write_scalar("/info/last_out_h5", info.last_out_h5,
                      H5::PredType::NATIVE_INT);
  writer.write_scalar("/info/last_out_hist", info.last_out_hist,
                      H5::PredType::NATIVE_INT);
  writer.write_scalar("/info/n_stages", mesh_state.n_stages(),
                      H5::PredType::NATIVE_INT);

  const auto write_package_state = [&writer](const PackageManager *manager) {
    if (manager == nullptr) {
      return;
    }
    for (const auto &[package_name, scalars] : manager->restart_scalars()) {
      const std::string package_path = "/package_state/" + package_name;
      writer.create_group(package_path);
      for (const auto &[scalar_name, value] : scalars) {
        writer.write_scalar(package_path + "/" + scalar_name, value,
                            H5::PredType::NATIVE_DOUBLE);
      }
    }
  };
  write_package_state(packages);
  write_package_state(split_packages);

  // Write the mesh.
  writer.write_view(mesh.widths(), "/mesh/dr");
  writer.write_view(mesh.centers(), "/mesh/r");
  writer.write_view(mesh.x_l(), "/mesh/x_l");
  writer.write_view(mesh.nodal_grid(), "/mesh/r_q");
  writer.write_view(mesh.enclosed_mass(), "/mesh/enclosed_mass");
  writer.write_view(mesh.mass(), "/mesh/dm");
  writer.write_view(mesh.dm_deta(), "/mesh/dm_deta");
  writer.write_view(mesh.sqrt_gm(), "/mesh/sqrt_gm");

  const auto &basis = mesh_state.basis();
  auto phi_fluid = basis.phi();
  auto dphi_fluid = basis.dphi();
  writer.write_view(phi_fluid, "/basis/hi");
  writer.write_view(dphi_fluid, "/basis/dphi");
  writer.write_view(mesh.nodes(), "/basis/nodes");
  writer.write_view(mesh.weights(), "/basis/weights");
  if (mesh_state.enabled("radiation")) {
    writer.write_view(phi_fluid, "/basis/radiation/phi");
    writer.write_view(dphi_fluid, "/basis/radiation/dphi");
  }

  if (mesh_state.enabled("composition")) {
    const auto *const comps = mesh_state(0).comps();
    auto number_density = comps->number_density();
    auto ye = comps->ye();
    auto species = comps->charge();
    auto neutron_number = comps->neutron_number();
    auto inv_atomic_mass = comps->inverse_atomic_mass();
    auto abar = comps->abar();
    auto ne = comps->electron_number_density();

    writer.create_group("/composition");
    writer.write_view(species, "composition/charge");
    writer.write_view(neutron_number, "composition/neutron_number");
    writer.write_view(inv_atomic_mass, "composition/inv_atomic_mass");
    writer.write_view(abar, "composition/abar");
    writer.write_view(number_density, "composition/number_density");
    writer.write_view(ye, "composition/ye");
    writer.write_view(ne, "composition/ne");

    // Serialize the species_indexer so restart preserves any custom aliases
    // a pgen added (and so we don't need to re-derive standard ones from
    // (Z, N) heuristics). Currently every value is an int (species index).
    auto *indexer = comps->species_indexer();
    writer.create_group("/composition/species_indexer");
    for (const auto &key : indexer->keys()) {
      const std::type_index t = indexer->get_type(key);
      if (t == typeid(int)) {
        writer.write_scalar("/composition/species_indexer/" + key,
                            indexer->get<int>(key), H5::PredType::NATIVE_INT);
      }
      // Other value types intentionally skipped — extend here when needed.
    }
  }

  if (mesh_state.enabled("ionization")) {
    auto *const ionization_state = mesh_state(0).ionization_state();
    auto free_ye = ionization_state->free_ye();
    auto ybar = ionization_state->ybar();
    auto e_ion_corr = ionization_state->e_ion_corr();
    auto zbars = ionization_state->zbar();
    auto sigma1 = ionization_state->sigma1();
    auto sigma2 = ionization_state->sigma2();
    auto sigma3 = ionization_state->sigma3();

    writer.create_group("/ionization");
    writer.write_view(free_ye, "ionization/free_ye");
    writer.write_view(ybar, "ionization/ybar");
    writer.write_view(e_ion_corr, "ionization/e_ion_corr");
    writer.write_view(zbars, "ionization/zbar");
    writer.write_view(sigma1, "ionization/sigma1");
    writer.write_view(sigma2, "ionization/sigma2");
    writer.write_view(sigma3, "ionization/sigma3");
  }

  // --- deal with params ---
  auto *params = pin->param();
  for (auto const &key : params->keys()) {
    const std::type_index t = params->get_type(key);

    // ---------------------------
    // Dispatch based on type_index
    // ---------------------------
    if (t == typeid(bool)) {
      auto v = params->get<bool>(key);
      writer.write_scalar("params/" + key, v, H5::PredType::NATIVE_HBOOL);
    } else if (t == typeid(int)) {
      auto v = params->get<int>(key);
      writer.write_scalar("params/" + key, v, H5::PredType::NATIVE_INT);
    } else if (t == typeid(double)) {
      auto v = params->get<double>(key);
      writer.write_scalar("params/" + key, v, H5::PredType::NATIVE_DOUBLE);
    } else if (t == typeid(std::string)) {
      auto v = params->get<std::string>(key);
      writer.write_string("params/" + key, v);
    } else if (t == typeid(std::vector<int>)) {
      auto v = params->get<std::vector<int>>(key);
      writer.write_vector("params/" + key, v, H5::PredType::NATIVE_INT);
    } else if (t == typeid(std::vector<double>)) {
      auto v = params->get<std::vector<double>>(key);
      writer.write_vector("params/" + key, v, H5::PredType::NATIVE_DOUBLE);
    } else if (t == typeid(std::array<double, 2>)) {
      auto v = params->get<std::array<double, 2>>(key);
      std::vector<double> as_vec(v.begin(), v.end());
      writer.write_vector("params/" + key, as_vec, H5::PredType::NATIVE_DOUBLE);
      writer.write_string_attribute("params/" + key, "param_kind", "array_2");
    } else if (t == typeid(std::array<double, 3>)) {
      auto v = params->get<std::array<double, 3>>(key);
      std::vector<double> as_vec(v.begin(), v.end());
      writer.write_vector("params/" + key, as_vec, H5::PredType::NATIVE_DOUBLE);
      writer.write_string_attribute("params/" + key, "param_kind", "array_3");
    }
  }

  // Write all fields
  constexpr int stage = 0;
  writer.write_all_fields(mesh_state, "/fields", stage);

  // Write metadata
  writer.write_field_registry(mesh_state);
  writer.write_variable_metadata(mesh_state);

  // build provenance
  writer.create_group("/metadata/build");
  writer.write_string("/metadata/build/git_hash",
                      athelas::build_info::GIT_HASH);
  writer.write_string("/metadata/build/compiler",
                      athelas::build_info::COMPILER);
  writer.write_string("/metadata/build/timestamp", build_info::BUILD_TIMESTAMP);
  writer.write_string("/metadata/build/arch", build_info::ARCH);
  writer.write_string("/metadata/build/os", build_info::OS);
  writer.write_string("/metadata/build/optimization", build_info::OPTIMIZATION);
}

// The output file name <output_dir>/<basename>_<problem_name>_<tag>.ath, with
// the basename part left out when it is empty.
auto generate_filename(const std::string &basename,
                       const std::string &problem_name,
                       const std::string &output_dir, const std::string &tag)
    -> std::string {
  std::ostringstream oss;
  oss << output_dir << "/";
  if (!basename.empty()) {
    oss << basename << "_";
  }
  oss << problem_name << "_" << tag << ".ath";
  return oss.str();
}

/**
 * @brief write to hdf5
 */
void write_output(const MeshState &mesh_state, Mesh &mesh,
                  const PackageManager *packages,
                  const PackageManager *split_packages, ProblemIn *pin,
                  const SimInfo &info, const std::string &tag) {
  Kokkos::Profiling::pushRegion("IO");
  Kokkos::Profiling::pushRegion("HDF5");
  Kokkos::Profiling::pushRegion("Out");

  const auto &output_dir = pin->param()->get_ref<std::string>("output.dir");
  const auto &basename = pin->param()->get_ref<std::string>("output.basename");
  const auto &problem_name = pin->param()->get_ref<std::string>("problem.name");
  const std::string filename =
      generate_filename(basename, problem_name, output_dir, tag);

  write_output(mesh_state, mesh, packages, split_packages, pin, filename, info);

  Kokkos::Profiling::popRegion();
  Kokkos::Profiling::popRegion();
  Kokkos::Profiling::popRegion();
}

void write_output(const MeshState &mesh_state, Mesh &mesh,
                  const PackageManager *packages,
                  const PackageManager *split_packages, ProblemIn *pin,
                  const SimInfo &info, const int i_write) {
  static constexpr int max_digits = 6;
  std::ostringstream tag;
  tag << std::setfill('0') << std::setw(max_digits) << i_write;
  write_output(mesh_state, mesh, packages, split_packages, pin, info,
               tag.str());
}
} // namespace io
} // namespace athelas
