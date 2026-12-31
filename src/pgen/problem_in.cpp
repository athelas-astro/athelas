#include "pgen/problem_in.hpp"
#include <cmath>
#include <string>

#include "bc/boundary_conditions_base.hpp"
#include "eos/eos.hpp"
#include "geometry/mesh.hpp"
#include "io/restart.hpp"
#include "lua_schema.hpp"
#include "pgen/lua_validator.hpp"
#include "timestepper/tableau.hpp"
#include "utils/error.hpp"
#include "utils/utilities.hpp"

namespace athelas {

// Provide access to the underlying params object
auto ProblemIn::param() -> Params * { return params_.get(); }

[[nodiscard]] auto ProblemIn::param() const -> Params * {
  return params_.get();
}

ProblemIn::ProblemIn(
    const std::string &fn, const std::string &output_dir,
    const std::vector<std::pair<std::string, std::string>> &overrides) {

  std::println("# Loading input deck ...");

  // ---------------------------------
  // ---------- Load config ----------
  // ---------------------------------
  lua_.open_libraries(sol::lib::base, sol::lib::math);
  try {
    config_ = lua_.script_file(fn);

    // Apply command-line overrides. The input deck returns `config`, so the
    // local table is not visible to subsequent snippets; re-expose it
    // mutate via Lua, and read back.
    if (!overrides.empty()) {
      lua_["config"] = config_;
      for (const auto &[key, expr] : overrides) {
        try {
          lua_.script(std::format("config.{} = {}", key, expr));
        } catch (const sol::error &e) {
          std::println(std::cerr, "Override failed for '{} = {}': {}", key,
                       expr, e.what());
          std::println(std::cerr,
                       "Hint: --key=value is parsed as Lua source; strings "
                       "must be Lua-quoted, e.g. --key='\"value\"'.");
          throw_athelas_error("Invalid command-line override");
        }
        std::println("# Override applied: {} = {}", key, expr);
      }
      config_ = lua_["config"];
    }

    sol::table schema = lua_.script(ATHELAS_SCHEMA_LUA);
    Validator validator(schema);
    validator.validate(config_);
  } catch (const sol::error &e) {
    std::cerr << e.what() << "\n";
    throw_athelas_error("Issue reading input deck!");
  }
  params_ = std::make_unique<Params>();

  // -----------------------------------
  // ---------- problem block ----------
  // -----------------------------------
  sol::optional<sol::table> problem_block = config_["problem"];
  sol::table problem = *problem_block;

  sol::optional<std::string> pname = problem["name"];
  params_->add("problem.name", *pname);

  // NOTE: It may be worthwhile to have cfl be registered per physics.
  sol::optional<double> cfl = problem["cfl"];
  if (*cfl <= 0.0) {
    throw_athelas_error("cfl must be > 0.0!");
  }
  params_->add("problem.cfl", *cfl);

  // ---------------------------------------------
  // ---------- handle [problem.params] ----------
  // ---------------------------------------------
  sol::optional<sol::table> pparams_block = problem["params"];
  sol::table pparams = *pparams_block;

  for (auto &[key_obj, val_obj] : pparams) {
    const std::string key = key_obj.as<std::string>();
    const std::string out_key = "problem.params." + key;

    // Check int before double: in Lua 5.3+ integers and floats are distinct
    // subtypes. sol2 exposes this — is<int>() is true only for integer-valued
    // numbers, while is<double>() would also match. Check int first.
    if (val_obj.is<bool>()) {
      params_->add(out_key, val_obj.as<bool>());
    } else if (val_obj.is<int>()) {
      params_->add(out_key, val_obj.as<int>());
    } else if (val_obj.is<double>()) {
      params_->add(out_key, val_obj.as<double>());
    } else if (val_obj.is<std::string>()) {
      params_->add(out_key, val_obj.as<std::string>());
    } else if (val_obj.is<sol::table>()) {
      // A list of strings, stored as <key>.n and <key>.<k>
      // (get_string_list).
      const sol::table list = val_obj.as<sol::table>();
      int n = 0;
      for (auto &entry : list) {
        (void)entry;
        ++n;
      }
      athelas_requires(n == static_cast<int>(list.size()),
                       "problem.params." + key + " must be a list.");
      for (int k = 0; k < n; ++k) {
        sol::optional<std::string> item = list[k + 1];
        athelas_requires(item.has_value(), "problem.params." + key +
                                               " must be a list of strings.");
        params_->add(out_key + "." + std::to_string(k), *item);
      }
      params_->add(out_key + ".n", n);
    } else {
      throw_athelas_error("Unsupported Lua type for key: " + key);
    }
  }

  // --------------------------------
  // ---------- mesh block ----------
  // --------------------------------
  sol::optional<sol::table> mesh_block = config_["mesh"];
  sol::table mesh = *mesh_block;

  sol::optional<std::string> geom = mesh["geometry"];
  params_->add("mesh.geometry", *geom);

  sol::optional<int> nx = mesh["nx"];
  if (*nx <= 0) {
    throw_athelas_error("nx must be > 0!");
  }
  params_->add("mesh.nx", *nx);

  sol::optional<double> xl = mesh["xl"];
  params_->add("mesh.xl", *xl);

  sol::optional<double> xr = mesh["xr"];
  if (*xr <= *xl) {
    throw_athelas_error("xr must be > xl!");
  }
  params_->add("mesh.xr", *xr);

  sol::optional<std::string> type = mesh["type"];
  params_->add("mesh.type", *type);

  // The grid is specified along two orthogonal axes: how an interval is
  // subdivided (type) and which monotone quantity it is subdivided in
  // (variable). Athelas is Lagrangian, so mass is the coordinate that
  // persists -- a zone boundary chosen in mass is a permanent label, while one
  // chosen in radius is arbitrary after the first expansion.
  params_->add("mesh.variable", mesh.get_or<std::string>("variable", "radius"));

  sol::optional<sol::table> tanh_block = mesh["tanh"];
  sol::table tanh_table = tanh_block.value_or(lua_.create_table());
  const double tanh_inner = tanh_table.get_or("inner", 0.0);
  const double tanh_outer = tanh_table.get_or("outer", 0.0);
  athelas_requires(std::isfinite(tanh_inner) && tanh_inner >= 0.0,
                   "[mesh.tanh] block: inner must be finite and >= 0.");
  athelas_requires(std::isfinite(tanh_outer) && tanh_outer >= 0.0,
                   "[mesh.tanh] block: outer must be finite and >= 0.");
  params_->add("mesh.tanh.inner", tanh_inner);
  params_->add("mesh.tanh.outer", tanh_outer);

  // --------------------------------
  // ---------- time block ----------
  // --------------------------------
  sol::optional<sol::table> time_block = config_["time"];
  sol::table time = *time_block;

  sol::optional<double> t_end = time["t_end"];
  if (*t_end <= 0.0) {
    throw_athelas_error("t_end must be > 0.0!");
  }
  params_->add("time.t_end", *t_end);

  const double nlim = time.get_or("nlim", -1.0);
  params_->add("time.nlim", nlim);

  sol::optional<std::string> integrator = time["integrator"];
  const MethodID method_id = string_to_id(utilities::to_lower(*integrator));
  params_->add("time.integrator", method_id);
  params_->add("time.integrator_string", *integrator); // for IO

  // Step rejection: a step whose implicit solve fails at any stage is
  // rolled back and retried at a smaller dt rather than silently contributing
  // nothing to the radiation update.
  const int max_step_retries = time.get_or("max_step_retries", 6);
  athelas_requires(max_step_retries >= 0,
                   "[time] block: max_step_retries must be >= 0.");
  params_->add("time.max_step_retries", max_step_retries);
  const double rejection_cap_factor = time.get_or("rejection_cap_factor", 0.8);
  athelas_requires(std::isfinite(rejection_cap_factor) &&
                       rejection_cap_factor > 0.0 &&
                       rejection_cap_factor <= 1.0,
                   "[time] block: rejection_cap_factor must be in (0, 1].");
  params_->add("time.rejection_cap_factor", rejection_cap_factor);
  const double rejection_cap_relax = time.get_or("rejection_cap_relax", 1.01);
  athelas_requires(std::isfinite(rejection_cap_relax) &&
                       rejection_cap_relax >= 1.0,
                   "[time] block: rejection_cap_relax must be >= 1.");
  params_->add("time.rejection_cap_relax", rejection_cap_relax);

  const double step_retry_factor = time.get_or("step_retry_factor", 0.5);
  athelas_requires(std::isfinite(step_retry_factor) &&
                       step_retry_factor > 0.0 && step_retry_factor < 1.0,
                   "[time] block: step_retry_factor must be in (0, 1).");
  params_->add("time.step_retry_factor", step_retry_factor);

  // -----------------------------------
  // ---------- physics block ----------
  // -----------------------------------
  sol::optional<sol::table> physics_block = config_["physics"];
  sol::table physics = *physics_block;

  sol::optional<bool> rad = physics["radiation"];
  params_->add("physics.radiation.enabled", *rad);

  sol::optional<bool> grav = physics["gravity"];
  params_->add("physics.gravity.enabled", *grav);

  sol::optional<bool> comps = physics["composition"];
  params_->add("physics.composition.enabled", *comps);

  sol::optional<bool> ion = physics["ionization"];
  params_->add("physics.ionization.enabled", *ion);

  sol::optional<bool> mix = physics["mix"];
  params_->add("physics.mix.enabled", *mix);
  sol::optional<bool> engine = physics["engine"];
  params_->add("physics.engine.enabled", *engine);

  if (*ion && !*comps) {
    throw_athelas_error("Ionization enabled but composition disabled!");
  }

  sol::optional<bool> heating = physics["heating"];
  params_->add("physics.heating.active", *heating);

  // ---------------------------------
  // ---------- basis block ----------
  // ---------------------------------
  sol::optional<sol::table> basis_block = config_["basis"];
  sol::table basis = *basis_block;

  sol::optional<int> nnodes = basis["nnodes"];
  params_->add("basis.nnodes", *nnodes);

  // -----------------------------------
  // ---------- limiter block ----------
  // -----------------------------------
  sol::table limiter = config_["limiter"];
  sol::table slope_limiter = limiter["slope"];
  sol::table slope_fluid = slope_limiter["fluid"];
  sol::table slope_radiation = slope_limiter["radiation"];
  sol::table troubled_cell = slope_limiter["troubled_cell"];
  sol::table minmod = slope_limiter["minmod"];
  sol::table moment = slope_limiter["moment"];
  sol::table weno = slope_limiter["weno"];

  const std::string limiter_method =
      slope_limiter.get_or<std::string>("method", "minmod");
  athelas_requires(limiter_method == "minmod" || limiter_method == "moment" ||
                       limiter_method == "weno",
                   "limiter.slope.method must be 'minmod', 'moment', or "
                   "'weno'.");
  params_->add("limiter.slope.method", limiter_method);
  params_->add("limiter.slope.characteristic",
               slope_limiter.get_or("characteristic", false));
  params_->add("limiter.slope.fluid.enabled",
               slope_fluid.get_or("enabled", true));
  params_->add("limiter.slope.radiation.enabled",
               slope_radiation.get_or("enabled", true));

  const bool tci_enabled = troubled_cell.get_or("enabled", false);
  const std::string tci_method =
      troubled_cell.get_or<std::string>("method", "fu_shu");
  const double tci_threshold = troubled_cell.get_or("threshold", 0.05);
  athelas_requires(tci_method == "fu_shu",
                   "limiter.slope.troubled_cell.method must be 'fu_shu'.");
  athelas_requires(std::isfinite(tci_threshold) && tci_threshold >= 0.0,
                   "limiter.slope.troubled_cell.threshold must be finite and "
                   ">= 0.");
  params_->add("limiter.slope.troubled_cell.enabled", tci_enabled);
  params_->add("limiter.slope.troubled_cell.method", tci_method);
  params_->add("limiter.slope.troubled_cell.threshold", tci_threshold);

  const auto add_tvd_options = [&](const sol::table &options,
                                   const std::string &prefix) {
    const double b_tvd = options.get_or("b_tvd", 1.0);
    const double m_tvb = options.get_or("m_tvb", 0.0);
    athelas_requires(std::isfinite(b_tvd) && b_tvd >= 1.0 && b_tvd <= 2.0,
                     prefix + ".b_tvd must be finite and in [1, 2].");
    athelas_requires(std::isfinite(m_tvb) && m_tvb >= 0.0,
                     prefix + ".m_tvb must be finite and >= 0.");
    params_->add(prefix + ".b_tvd", b_tvd);
    params_->add(prefix + ".m_tvb", m_tvb);
  };
  add_tvd_options(minmod, "limiter.slope.minmod");
  add_tvd_options(moment, "limiter.slope.moment");

  const double gamma_i = weno.get_or("gamma_i", 0.998);
  const double gamma_l = weno.get_or("gamma_l", 0.001);
  const double gamma_r = weno.get_or("gamma_r", 0.001);
  const double weno_jump_scale = weno.get_or("jump_scale", 0.1);
  athelas_requires(std::isfinite(gamma_i) && std::isfinite(gamma_l) &&
                       std::isfinite(gamma_r) && gamma_i > 0.0 &&
                       gamma_l > 0.0 && gamma_r > 0.0 &&
                       std::abs(gamma_i + gamma_l + gamma_r - 1.0) <= 1.0e-10,
                   "limiter.slope.weno weights must be positive, finite, and "
                   "sum to one.");
  athelas_requires(std::isfinite(weno_jump_scale) && weno_jump_scale > 0.0,
                   "limiter.slope.weno.jump_scale must be finite and > 0.");
  params_->add("limiter.slope.weno.gamma_i", gamma_i);
  params_->add("limiter.slope.weno.gamma_l", gamma_l);
  params_->add("limiter.slope.weno.gamma_r", gamma_r);
  params_->add("limiter.slope.weno.jump_scale", weno_jump_scale);

  sol::table bound_limiter = limiter["bound"];
  sol::table fluid_bound = bound_limiter["fluid"];
  sol::table radiation_bound = bound_limiter["radiation"];
  const double volume_floor =
      fluid_bound.get_or("specific_volume_floor", 1.0e-30);
  const double internal_energy_margin =
      fluid_bound.get_or("specific_internal_energy_margin", 0.0);
  const double radiation_energy_floor =
      radiation_bound.get_or("specific_energy_floor", 1.0e-13);
  const double flux_factor_max =
      radiation_bound.get_or("flux_factor_max", 1.0 - 1.0e-6);
  athelas_requires(std::isfinite(volume_floor) && volume_floor > 0.0,
                   "limiter.bound.fluid.specific_volume_floor must be finite "
                   "and > 0.");
  athelas_requires(std::isfinite(internal_energy_margin) &&
                       internal_energy_margin >= 0.0,
                   "limiter.bound.fluid.specific_internal_energy_margin must "
                   "be finite and >= 0.");
  athelas_requires(std::isfinite(radiation_energy_floor) &&
                       radiation_energy_floor > 0.0,
                   "limiter.bound.radiation.specific_energy_floor must be "
                   "finite and > 0.");
  athelas_requires(std::isfinite(flux_factor_max) && flux_factor_max > 0.0 &&
                       flux_factor_max < 1.0,
                   "limiter.bound.radiation.flux_factor_max must be finite and "
                   "in (0, 1).");
  params_->add("limiter.bound.fluid.enabled",
               fluid_bound.get_or("enabled", true));
  params_->add("limiter.bound.fluid.specific_volume_floor", volume_floor);
  params_->add("limiter.bound.fluid.specific_internal_energy_margin",
               internal_energy_margin);
  params_->add("limiter.bound.radiation.enabled",
               radiation_bound.get_or("enabled", true));
  params_->add("limiter.bound.radiation.specific_energy_floor",
               radiation_energy_floor);
  params_->add("limiter.bound.radiation.flux_factor_max", flux_factor_max);

  // --- fluid bc ---
  sol::optional<sol::table> bc_block = config_["bc"];
  sol::optional<sol::table> fluid_bc_block =
      bc_block ? sol::optional<sol::table>((*bc_block)["fluid"]) : sol::nullopt;

  sol::optional<std::string> fluid_bc_i =
      fluid_bc_block ? sol::optional<std::string>((*fluid_bc_block)["bc_i"])
                     : sol::nullopt;
  sol::optional<std::string> fluid_bc_o =
      fluid_bc_block ? sol::optional<std::string>((*fluid_bc_block)["bc_o"])
                     : sol::nullopt;

  const auto fluid_bc_i_lc = utilities::to_lower(*fluid_bc_i);
  const auto fluid_bc_o_lc = utilities::to_lower(*fluid_bc_o);
  params_->add("fluid.bc.i", fluid_bc_i_lc);
  params_->add("fluid.bc.o", fluid_bc_o_lc);

  const auto fluid_i_type = bc::parse_bc_type(fluid_bc_i_lc);
  const auto fluid_o_type = bc::parse_bc_type(fluid_bc_o_lc);
  bc::validate_fluid_bc(fluid_i_type);
  bc::validate_fluid_bc(fluid_o_type);
  if ((fluid_i_type == bc::BcType::Periodic) !=
      (fluid_o_type == bc::BcType::Periodic)) {
    throw_athelas_error("Periodic fluid boundaries must be set on both sides.");
  }

  double fluid_i_surface_pressure = 0.0;
  double fluid_o_surface_pressure = 0.0;

  if (fluid_i_type == bc::BcType::Surface) {
    fluid_i_surface_pressure =
        fluid_bc_block
            ? sol::optional<double>((*fluid_bc_block)["surface_pressure_i"])
                  .value_or(0.0)
            : 0.0;
  }
  if (fluid_o_type == bc::BcType::Surface) {
    fluid_o_surface_pressure =
        fluid_bc_block
            ? sol::optional<double>((*fluid_bc_block)["surface_pressure_o"])
                  .value_or(0.0)
            : 0.0;
  }
  params_->add("fluid.bc.i.surface_pressure", fluid_i_surface_pressure);
  params_->add("fluid.bc.o.surface_pressure", fluid_o_surface_pressure);
  params_->add("fluid.bc.surface_rarefaction",
               fluid_bc_block
                   ? (*fluid_bc_block).get_or("surface_rarefaction", false)
                   : false);

  // -------------------------------------
  // ---------- radiation block ----------
  // -------------------------------------
  // I suspect much of this should really go into the individual packages.
  if (*rad) {
    sol::optional<sol::table> rad_block = config_["radiation"];
    sol::table radiation = *rad_block;

    if (radiation["operator_split"] != sol::lua_nil) {
      throw_athelas_error(
          "Operator split not yet supported for radiation! Remove "
          "option from [radiation] block.");
    }

    const bool rad_implicit = rad_block->get<bool>("implicit");
    params_->add("radiation.implicit", rad_implicit);

    // Radiation transport model. "m1" (the default) uses the pure M1
    // operator; explicit transport can still damp the LLF jump term through
    // llf_damping_coefficient. "m1_sipg" fades the M1 nonequilibrium energy
    // flux by the thick weight theta and supplies the thick limit with a
    // complete SIPG diffusion operator; only implicit transport implements it.
    const std::string model = radiation.get<std::string>("model");
    athelas_requires(model == "m1" || model == "m1_sipg",
                     "[radiation] block: model must be 'm1' or 'm1_sipg'.");
    // The M1-SIPG model supplies its thick-limit diffusion through the SIPG
    // terms in the implicit radiation package. Explicit transport does not
    // assemble these terms. Reject this combination instead of silently
    // reverting to the pure M1 operator.
    athelas_requires(model != "m1_sipg" || rad_implicit,
                     "[radiation] block: radiation.model = 'm1_sipg' requires "
                     "radiation.implicit = true; explicit radiation transport "
                     "does not assemble the SIPG operator.");
    params_->add("radiation.model", model);

    // llf_damping_coefficient sets beta = 1 / (1 + C tau); C = 0 recovers
    // standard LLF.
    const double llf_damping_coefficient =
        radiation.get<double>("llf_damping_coefficient");
    athelas_requires(std::isfinite(llf_damping_coefficient) &&
                         llf_damping_coefficient >= 0.0,
                     "[radiation] block: llf_damping_coefficient must be "
                     "finite and >= 0.");
    // Implicit transport has no LLF damping. With SIPG, a damped energy row
    // would also double count the thick-limit diffusion. Reject a nonzero
    // coefficient rather than silently ignoring it.
    athelas_requires(
        !rad_implicit || llf_damping_coefficient == 0.0,
        "[radiation] block: radiation.implicit = true requires "
        "llf_damping_coefficient = 0; LLF damping is only implemented for "
        "explicit transport. Use radiation.model = 'm1_sipg' for the "
        "implicit diffusion limit.");
    params_->add("radiation.llf_damping_coefficient", llf_damping_coefficient);

    // The m1_sipg model requires the radiation.sipg table (see the schema).
    if (model == "m1_sipg") {
      sol::table sipg = radiation["sipg"];

      // Exponent m in the SIPG thick weight theta = tau^m / (1 + tau^m).
      // m >= 2 is required so K = theta D vanishes in the transparent limit:
      // theta ~ tau would leave tau D ~ sigma h / sigma ~ h.
      const int thick_exponent = sipg.get<int>("thick_exponent");
      athelas_requires(thick_exponent >= 2,
                       "[radiation] block: sipg.thick_exponent must be >= 2 "
                       "so that theta D vanishes as the opacity goes to zero.");
      params_->add("radiation.sipg.thick_exponent", thick_exponent);

      // Penalty constant C_pen in eta_f = C_pen (p + 1)^2 K_f / d_LR. A value
      // of 1 reproduces the exact two-point diffusion stencil at nnodes = 1,
      // where the penalty is the entire diffusion operator; a larger constant
      // changes the physical diffusion coefficient there.
      const double penalty = sipg.get<double>("penalty");
      athelas_requires(std::isfinite(penalty) && penalty > 0.0,
                       "[radiation] block: sipg.penalty must be finite and "
                       "> 0.");
      params_->add("radiation.sipg.penalty", penalty);

      params_->add("radiation.sipg.flux_limiter",
                   sipg.get<bool>("flux_limiter"));
    }

    // implicit radiation timestep controls
    if (rad_implicit) {
      sol::table timestep = radiation["timestep"];
      const double max_frac_change_e =
          timestep.get<double>("max_fractional_change_e");
      const double max_frac_change_e_mode =
          timestep.get<double>("max_fractional_change_e_mode");
      const double energy_change_scale =
          timestep.get<double>("energy_change_scale");
      const double max_change_f = timestep.get<double>("max_change_f");
      athelas_requires(
          std::isfinite(max_frac_change_e) && max_frac_change_e > 0.0,
          "[radiation.timestep] block: max_fractional_change_e must be finite "
          "and > 0.");
      athelas_requires(
          std::isfinite(max_frac_change_e_mode) && max_frac_change_e_mode > 0.0,
          "[radiation.timestep] block: max_fractional_change_e_mode must be "
          "finite and > 0.");
      athelas_requires(
          std::isfinite(energy_change_scale) && energy_change_scale >= 0.0,
          "[radiation.timestep] block: energy_change_scale must be finite and "
          ">= 0.");
      athelas_requires(std::isfinite(max_change_f) && max_change_f > 0.0,
                       "[radiation.timestep] block: max_change_f must be "
                       "finite and > 0.");
      params_->add("radiation.timestep.max_fractional_change_e",
                   max_frac_change_e);
      params_->add("radiation.timestep.max_fractional_change_e_mode",
                   max_frac_change_e_mode);
      params_->add("radiation.timestep.energy_change_scale",
                   energy_change_scale);
      params_->add("radiation.timestep.max_change_f", max_change_f);

      sol::optional<sol::table> newton_block = radiation["newton"];
      sol::table newton = newton_block.value_or(lua_.create_table());
      sol::optional<sol::table> outer_block = newton["outer"];
      sol::table outer = outer_block.value_or(lua_.create_table());
      sol::optional<sol::table> inner_block = newton["inner"];
      sol::table inner = inner_block.value_or(lua_.create_table());

      const int outer_max_iter = outer.get<int>("max_iter");
      const double outer_rtol = outer.get<double>("rtol");
      const double outer_atol = outer.get<double>("atol");
      const int inner_max_iter = inner.get<int>("max_iter");
      const double inner_rtol = inner.get<double>("rtol");
      const double inner_rtol_max = inner.get_or("rtol_max", inner_rtol);
      const double inner_forcing_factor = inner.get<double>("forcing_factor");
      const double inner_atol = inner.get<double>("atol");
      const double inner_step_tol = inner.get<double>("step_tol");
      const bool report_statistics = newton.get<bool>("report_statistics");
      const bool check_jacobian = newton.get<bool>("check_jacobian");
      const int p0_max_resolves = newton.get<int>("p0_max_resolves");
      const int p0_lifetime = newton.get<int>("p0_lifetime");
      athelas_requires(p0_max_resolves >= 0,
                       "[radiation.newton] block: p0_max_resolves must be "
                       ">= 0.");
      athelas_requires(p0_lifetime >= 1,
                       "[radiation.newton] block: p0_lifetime must be >= 1.");
      // Globalization controls of the inner solve.
      const int max_line_search = inner.get<int>("max_line_search");
      const double armijo = inner.get<double>("armijo");
      const double fraction_to_boundary =
          inner.get<double>("fraction_to_boundary");
      athelas_requires(max_line_search >= 1 && max_line_search <= 32,
                       "[radiation.newton.inner] block: max_line_search must "
                       "be in [1, 32].");
      athelas_requires(
          std::isfinite(armijo) && armijo > 0.0 && armijo < 0.5,
          "[radiation.newton.inner] block: armijo must be in (0, 0.5).");
      athelas_requires(std::isfinite(fraction_to_boundary) &&
                           fraction_to_boundary > 0.0 &&
                           fraction_to_boundary < 1.0,
                       "[radiation.newton.inner] block: fraction_to_boundary "
                       "must be in (0, 1).");

      athelas_requires(outer_max_iter > 0,
                       "[radiation.newton.outer] block: max_iter must be > 0.");
      athelas_requires(
          std::isfinite(outer_rtol) && outer_rtol > 0.0,
          "[radiation.newton.outer] block: rtol must be finite and > 0.");
      athelas_requires(
          std::isfinite(outer_atol) && outer_atol >= 0.0,
          "[radiation.newton.outer] block: atol must be finite and >= 0.");
      athelas_requires(inner_max_iter > 0,
                       "[radiation.newton.inner] block: max_iter must be > 0.");
      athelas_requires(
          std::isfinite(inner_rtol) && inner_rtol > 0.0,
          "[radiation.newton.inner] block: rtol must be finite and > 0.");
      athelas_requires(
          std::isfinite(inner_rtol_max) && inner_rtol_max >= inner_rtol &&
              inner_rtol_max < 1.0,
          "[radiation.newton.inner] block: rtol_max must be finite, >= rtol, "
          "and < 1.");
      athelas_requires(std::isfinite(inner_forcing_factor) &&
                           inner_forcing_factor > 0.0 &&
                           inner_forcing_factor < 1.0,
                       "[radiation.newton.inner] block: forcing_factor must "
                       "be finite and in (0, 1).");
      athelas_requires(
          std::isfinite(inner_atol) && inner_atol >= 0.0,
          "[radiation.newton.inner] block: atol must be finite and >= 0.");
      athelas_requires(
          std::isfinite(inner_step_tol) && inner_step_tol > 0.0,
          "[radiation.newton.inner] block: step_tol must be finite and > 0.");

      params_->add("radiation.newton.outer.max_iter", outer_max_iter);
      params_->add("radiation.newton.outer.rtol", outer_rtol);
      params_->add("radiation.newton.outer.atol", outer_atol);
      params_->add("radiation.newton.inner.max_iter", inner_max_iter);
      params_->add("radiation.newton.inner.rtol", inner_rtol);
      params_->add("radiation.newton.inner.rtol_max", inner_rtol_max);
      params_->add("radiation.newton.inner.forcing_factor",
                   inner_forcing_factor);
      params_->add("radiation.newton.inner.atol", inner_atol);
      params_->add("radiation.newton.inner.step_tol", inner_step_tol);
      params_->add("radiation.newton.inner.max_line_search", max_line_search);
      params_->add("radiation.newton.inner.armijo", armijo);
      params_->add("radiation.newton.inner.fraction_to_boundary",
                   fraction_to_boundary);
      params_->add("radiation.newton.report_statistics", report_statistics);
      params_->add("radiation.newton.check_jacobian", check_jacobian);
      params_->add("radiation.newton.p0_max_resolves", p0_max_resolves);
      params_->add("radiation.newton.p0_lifetime", p0_lifetime);
    }

    // --- radiation bc ---
    sol::optional<sol::table> rad_bc_block =
        bc_block ? sol::optional<sol::table>((*bc_block)["radiation"])
                 : sol::nullopt;

    sol::optional<std::string> rad_bc_i =
        rad_bc_block ? sol::optional<std::string>((*rad_bc_block)["bc_i"])
                     : sol::nullopt;
    sol::optional<std::string> rad_bc_o =
        rad_bc_block ? sol::optional<std::string>((*rad_bc_block)["bc_o"])
                     : sol::nullopt;

    const auto rad_bc_i_lc = utilities::to_lower(*rad_bc_i);
    const auto rad_bc_o_lc = utilities::to_lower(*rad_bc_o);
    params_->add("radiation.bc.i", rad_bc_i_lc);
    params_->add("radiation.bc.o", rad_bc_o_lc);

    const auto rad_i_type = bc::parse_bc_type(rad_bc_i_lc);
    const auto rad_o_type = bc::parse_bc_type(rad_bc_o_lc);
    bc::validate_radiation_bc(Boundary::Interior, rad_i_type);
    bc::validate_radiation_bc(Boundary::Exterior, rad_o_type);
    if ((rad_i_type == bc::BcType::Periodic) !=
        (rad_o_type == bc::BcType::Periodic)) {
      throw_athelas_error(
          "Periodic radiation boundaries must be set on both sides.");
    }
    if (rad_implicit && rad_i_type == bc::BcType::Periodic) {
      throw_athelas_error(
          "Implicit radiation does not support periodic boundaries.");
    }

    // handle Marshak data
    double rad_i_marshak_incoming_energy = 0.0;
    double rad_o_marshak_incoming_energy = 0.0;

    const auto marshak_incoming = [&](const std::string &key) -> double {
      sol::optional<double> incoming =
          rad_bc_block ? sol::optional<double>((*rad_bc_block)[key])
                       : sol::nullopt;
      if (!incoming) {
        throw_athelas_error(
            " ! Initialization Error: Marshak radiation boundaries require " +
            key + ".");
      }
      return *incoming;
    };
    if (rad_i_type == bc::BcType::Marshak) {
      rad_i_marshak_incoming_energy =
          marshak_incoming("marshak_incoming_energy_i");
    }
    if (rad_o_type == bc::BcType::Marshak) {
      rad_o_marshak_incoming_energy =
          marshak_incoming("marshak_incoming_energy_o");
    }

    params_->add("radiation.bc.i.marshak_incoming_energy",
                 rad_i_marshak_incoming_energy);
    params_->add("radiation.bc.o.marshak_incoming_energy",
                 rad_o_marshak_incoming_energy);
  } // --- radiation block ---

  // -----------------------------------
  // ---------- gravity block ----------
  // -----------------------------------
  if (*grav) {
    sol::optional<sol::table> grav_block = config_["gravity"];
    sol::table gravity = *grav_block;

    const bool split_grav = gravity.get_or("operator_split", false);
    params_->add("physics.gravity.split", split_grav);
    const double gval = gravity.get_or("gval", 1.0);
    params_->add("gravity.gval", gval);
    const std::string gmodel = gravity.get_or<std::string>("model", "constant");
    params_->add("gravity.model", gmodel);
    const bool limiter_energy_correction =
        gravity.get_or("limiter_energy_correction", false);
    params_->add("gravity.limiter_energy_correction",
                 limiter_energy_correction);
    params_->add("gravity.discrete_equilibrium",
                 gravity.get_or("discrete_equilibrium", false));
    if (gmodel == "constant" && gval <= 0.0) {
      throw_athelas_error(
          "Constant gravitational potential requested but g <= 0.0!");
    }
  } // gravity block

  // -------------------------------
  // ---------- mix block ----------
  // -------------------------------
  // Active Rayleigh-Taylor mixing (mixing/mix_model.hpp).
  sol::table mix_block = config_["mix"];
  for (const char *key : {"A", "B", "C", "D"}) {
    const auto value = mix_block.get<double>(key);
    athelas_requires(std::isfinite(value) && value >= 0.0,
                     std::string("[mix] block: ") + key +
                         " must be finite and >= 0.");
    params_->add(std::string("mix.") + key, value);
  }
  const std::string model = mix_block.get_or<std::string>("model", "duffell");
  athelas_requires(model == "duffell", "[mix] block: model must be 'duffell'.");
  // The CFL number of the mixing package (MixPackage::min_timestep), used
  // in place of problem.cfl. The diffusive limit is stable for cfl <= 1.
  const double mix_cfl = mix_block.get<double>("cfl");
  athelas_requires(std::isfinite(mix_cfl) && mix_cfl > 0.0 && mix_cfl <= 1.0,
                   "[mix] block: cfl must be in (0, 1].");
  params_->add("mix.cfl", mix_cfl);
  const double penalty = mix_block.get_or("penalty", 1.0);
  athelas_requires(std::isfinite(penalty) && penalty > 0.0,
                   "[mix] block: penalty must be finite and > 0.");
  params_->add("mix.model", model);
  params_->add("mix.penalty", penalty);
  const double length_scale = mix_block.get_or("length_scale", 0.0);
  athelas_requires(std::isfinite(length_scale) && length_scale >= 0.0,
                   "[mix] block: length_scale must be finite and >= 0.");
  params_->add("mix.length_scale", length_scale);
  if (*mix && params_->get<std::string>("mesh.geometry") != "spherical") {
    athelas_requires(length_scale > 0.0,
                     "[mix] block: planar geometry requires length_scale "
                     "> 0 (the diffusivity eta = C kappa c_s l has no "
                     "radius to use).");
  }

  // ----------------------------------
  // ---------- boxcar block ----------
  // ----------------------------------
  // One-shot smoothing of the initial composition, applied by the progenitor
  // problem generator. Deliberately its own block rather than a method of
  // [mixing]: that name is reserved for active prescriptions, which would run
  // every step in a package. The schema validator always supplies the table and
  // its defaults; delta_m has no default because it is required when enabled.
  sol::table boxcar = config_["boxcar"];
  const bool boxcar_enabled = boxcar["enabled"];
  if (boxcar_enabled && *mix) {
    std::println(std::cerr,
                 "# Warning: [boxcar] smoothing and physics.mix are both on. "
                 "The initial composition is smoothed and then mixed again "
                 "during the run.");
  }
  const int boxcar_passes = boxcar["passes"];
  const bool boxcar_renormalize = boxcar["renormalize_totals"];
  const std::string boxcar_method =
      boxcar.get_or<std::string>("method", "centered");
  // delta_m is in grams. Decks write it as a multiple of a locally defined
  // msun so no constant has to agree with constants::M_sun.
  const double boxcar_delta_m = boxcar.get_or("delta_m", 0.0);
  if (boxcar_enabled) {
    athelas_requires(*comps, "[boxcar] block: boxcar smoothing requires "
                             "physics.composition = true.");
    athelas_requires(params_->get<std::string>("problem.name") == "supernova",
                     "[boxcar] block: boxcar smoothing is applied only by the "
                     "progenitor problem generator (problem.name = "
                     "'supernova').");
    athelas_requires(
        std::isfinite(boxcar_delta_m) && boxcar_delta_m > 0.0,
        "[boxcar] block: delta_m must be finite and > 0. It is a window "
        "width in grams, e.g. 0.4 * msun.");
    athelas_requires(boxcar_passes >= 1,
                     "[boxcar] block: passes must be >= 1.");
    athelas_requires(boxcar_method == "centered" || boxcar_method == "sweep",
                     "[boxcar] block: method must be 'centered' or 'sweep'.");
  }
  params_->add("boxcar.enabled", boxcar_enabled);
  params_->add("boxcar.delta_m", boxcar_delta_m);
  params_->add("boxcar.passes", boxcar_passes);
  params_->add("boxcar.renormalize_totals", boxcar_renormalize);
  params_->add("boxcar.method", boxcar_method);

  // ---------------------------------
  // ---------- composition ----------
  // ---------------------------------
  sol::optional<sol::table> comp_block = config_["composition"];
  sol::optional<int> ncomps = (*comp_block)["ncomps"];
  if (!ncomps && *comps) {
    throw_athelas_error(
        "Composition enabled but no ncomps in composition block!");
  }
  params_->add("composition.ncomps", ncomps.value_or(0));

  // --------------------------------
  // ---------- ionization ----------
  // --------------------------------
  sol::optional<sol::table> ion_block = config_["ionization"];
  if (*ion) {
    sol::table ionization = *ion_block;
    sol::optional<std::string> fn_ion = ionization["fn_ionization"];
    sol::optional<std::string> fn_deg = ionization["fn_degeneracy"];
    sol::optional<sol::table> saha_species = ionization["saha_species"];

    if (!fn_ion || !fn_deg || !saha_species) {
      throw_athelas_error("With ionization enabled you must provide paths to "
                          "atomic data (fn_ionization and fn_degeneracy). "
                          "You must also provide saha_species as a list of "
                          "{Z, A} selectors.");
    }
    std::vector<int> saha_charge;
    std::vector<int> saha_atomic_mass;
    const std::size_t selector_count = saha_species->size();
    athelas_requires(selector_count > 0,
                     "ionization.saha_species must not be empty.");
    for (std::size_t selector = 1; selector <= selector_count; ++selector) {
      sol::optional<sol::table> pair = (*saha_species)[selector];
      athelas_requires(
          pair && pair->size() == 2,
          "Each ionization.saha_species entry must be a {Z, A} pair.");
      sol::optional<int> z = (*pair)[1];
      sol::optional<int> atomic_mass = (*pair)[2];
      athelas_requires(z && atomic_mass && *z > 0 && *atomic_mass >= *z,
                       "Each ionization.saha_species entry must contain "
                       "integers with Z > 0 and A >= Z.");
      saha_charge.push_back(*z);
      saha_atomic_mass.push_back(*atomic_mass);
    }
    params_->add("ionization.fn_ionization", *fn_ion);
    params_->add("ionization.fn_degeneracy", *fn_deg);
    params_->add("ionization.saha_charge", std::move(saha_charge));
    params_->add("ionization.saha_atomic_mass", std::move(saha_atomic_mass));
  }

  // -----------------------------------
  // ---------- heating block ----------
  // -----------------------------------
  if (*heating) {
    sol::optional<sol::table> heat_block = config_["heating"];
    sol::optional<sol::table> nickel_block = (*heat_block)["nickel"];
    if (nickel_block) {
      sol::table nickel = *nickel_block;

      sol::optional<bool> nickel_enabled = nickel["enabled"];
      params_->add("physics.heating.nickel.enabled", *nickel_enabled);

      const bool split_nickel = nickel.get_or("operator_split", false);
      params_->add("physics.heating.nickel.split", split_nickel);

      sol::optional<std::string> nickel_model = nickel["model"];
      params_->add("heating.nickel.model", *nickel_model);

      const double nickel_cfl = nickel.get_or("cfl", 0.5);
      athelas_requires(std::isfinite(nickel_cfl) && nickel_cfl > 0.0,
                       "heating.nickel.cfl must be finite and > 0.");
      params_->add("heating.nickel.cfl", nickel_cfl);

      // Required by the gray_escape model (see the schema).
      const sol::optional<int> n_angles = nickel["n_angles"];
      if (n_angles) {
        params_->add("heating.nickel.n_angles", *n_angles);
      }
      // Optional for gray_escape. The default, every element, is set by the
      // package, which knows mesh.nx.
      const sol::optional<int> n_shells = nickel["n_shells"];
      if (n_shells) {
        params_->add("heating.nickel.n_shells", *n_shells);
      }
    } else {
      params_->add("physics.heating.nickel.enabled", false);
    }
  } else {
    params_->add("physics.heating.nickel.enabled", false);
  } // heating block

  // ----------------------------------
  // ---------- engine block ----------
  // ----------------------------------
  if (*engine) {
    sol::optional<sol::table> eng_block = config_["engine"];
    sol::optional<sol::table> thermal_block = (*eng_block)["thermal"];
    if (thermal_block) {
      sol::table thermal = *thermal_block;

      sol::optional<bool> thermal_engine_enabled = thermal["enabled"];
      params_->add("physics.engine.thermal.enabled", *thermal_engine_enabled);

      sol::optional<double> energy = thermal["energy"];
      params_->add("physics.engine.thermal.energy", *energy);

      // Energy injection mode: direct or asymptotic
      sol::optional<std::string> mode = thermal["mode"];
      const std::string mode_lc = utilities::to_lower(*mode);
      if (mode_lc != "direct" && mode_lc != "asymptotic") {
        throw_athelas_error(
            "[engine.thermal.mode] must be 'direct' or 'asymptotic'!");
      }
      params_->add("physics.engine.thermal.mode", mode_lc);

      // time
      sol::optional<double> tend = thermal["tend"];
      if (*tend <= 0.0) {
        throw_athelas_error("[engine.thermal.tend] must be > 0!");
      }
      params_->add("physics.engine.thermal.tend", *tend);

      // NOTE: currently forcing the start position of the thermal engine to be
      // the left domain.
      params_->add("physics.engine.thermal.mstart", 1); // first real cell

      sol::optional<double> mend = thermal["mend"];
      if (*mend <= 0.0) {
        throw_athelas_error("[engine.thermal.mend] must be > 0!");
      }
      params_->add("physics.engine.thermal.mend", *mend);

      // Steepness of the deposition profile: the source decays by this factor
      // across [m_start, mend]. Controls the energy gradient imprinted on the
      // inner ejecta, which is frozen in mass by the Lagrangian flow.
      const double ratio_mass = thermal.get_or("ratio_mass", 100.0);
      if (ratio_mass <= 1.0) {
        throw_athelas_error(
            "[engine.thermal.ratio_mass] must be > 1: the deposition profile "
            "must decay across the injection region.");
      }
      params_->add("physics.engine.thermal.ratio_mass", ratio_mass);

      // Temporal analogue: the deposition rate decays by this factor over
      // [0, tend].
      const double ratio_time = thermal.get_or("ratio_time", 100.0);
      if (ratio_time <= 1.0) {
        throw_athelas_error(
            "[engine.thermal.ratio_time] must be > 1: the deposition rate "
            "must decay over the injection window.");
      }
      params_->add("physics.engine.thermal.ratio_time", ratio_time);

      // optional
      const bool split_te = thermal.get_or("operator_split", false);
      params_->add("physics.engine.thermal.split", split_te);
    } else {
      params_->add("physics.engine.thermal.enabled", false);
    }
  } else {
    params_->add("physics.engine.thermal.enabled", false);
  } // engine block

  // ----------------------------
  // ---------- output ----------
  // ----------------------------
  params_->add("output.dir", output_dir);
  sol::optional<sol::table> out_block = config_["output"];
  sol::table output = *out_block;

  const std::string output_basename =
      output.get_or<std::string>("basename", "");
  const int ncycle_out = output.get_or("ncycle_out", 1);
  const double dt_hdf5 = output.get_or("dt_hdf5", t_end.value_or(1.0) / 100.0);
  const double dt_growth_frac = output.get_or("dt_growth_frac", 1.05);
  const double dt_init = output.get_or("dt_init", 1.0e-16);

  sol::optional<sol::table> hist_block = output["history"];
  const bool history_enabled = hist_block.has_value();
  const std::string hist_fn =
      hist_block ? hist_block->get_or<std::string>("fn", "athelas.hst")
                 : "athelas.hst";
  const double hist_dt =
      hist_block ? hist_block->get_or("dt", dt_hdf5 / 10.0) : dt_hdf5 / 10.0;

  sol::optional<double> fixed_dt = output["dt_fixed"];

  if (dt_init <= 0.0) {
    throw_athelas_error("dt_init must be strictly > 0.0\n");
  }
  if (dt_growth_frac <= 1.0) {
    throw_athelas_error("dt_growth_frac must be strictly > 1.0\n");
  }
  if (dt_hdf5 <= 0.0) {
    throw_athelas_error("dt_hdf5 must be strictly > 0.0\n");
  }
  if (hist_dt <= 0.0) {
    throw_athelas_error("hist_dt must be strictly > 0.0\n");
  }
  params_->add("output.ncycle_out", ncycle_out);
  params_->add("output.basename", output_basename);
  params_->add("output.dt_hdf5", dt_hdf5);
  params_->add("output.dt_growth_frac", dt_growth_frac);
  params_->add("output.dt_init", dt_init);
  params_->add("output.history_enabled", history_enabled);
  params_->add("output.hist_fn", hist_fn);
  params_->add("output.hist_dt", hist_dt);
  if (fixed_dt) {
    params_->add("output.dt_fixed", *fixed_dt);
  }

  // -------------------------------
  // ---------- diagnostics --------
  // -------------------------------
  sol::optional<sol::table> diag_block = config_["diagnostics"];
  sol::table diagnostics = diag_block.value_or(lua_.create_table());

  sol::optional<sol::table> optical_depth_block = diagnostics["optical_depth"];
  sol::table optical_depth = optical_depth_block.value_or(lua_.create_table());
  const bool diag_optical_depth_enabled =
      optical_depth.get_or("enabled", false);

  sol::optional<sol::table> photosphere_block = diagnostics["photosphere"];
  sol::table photosphere = photosphere_block.value_or(lua_.create_table());
  const bool diag_photosphere_enabled = photosphere.get_or("enabled", false);
  const double diag_photosphere_tau = photosphere.get_or("tau", 2.0 / 3.0);

  sol::optional<sol::table> shock_block = diagnostics["shock"];
  sol::table shock = shock_block.value_or(lua_.create_table());
  const bool diag_shock_enabled = shock.get_or("enabled", false);
  const double diag_shock_min_strength = shock.get_or("min_strength", 0.1);
  athelas_requires(std::isfinite(diag_shock_min_strength) &&
                       diag_shock_min_strength > 0.0,
                   "diagnostics.shock.min_strength must be finite and > 0.");

  sol::optional<sol::table> outer_luminosity_block =
      diagnostics["outer_luminosity"];
  sol::table outer_luminosity =
      outer_luminosity_block.value_or(lua_.create_table());
  const bool diag_outer_luminosity_enabled =
      outer_luminosity.get_or("enabled", false);

  if (diag_photosphere_tau <= 0.0) {
    throw_athelas_error("diagnostics.photosphere.tau must be > 0.0\n");
  }
  if (diag_photosphere_enabled && !diag_optical_depth_enabled) {
    throw_athelas_error(
        "diagnostics.photosphere requires diagnostics.optical_depth.");
  }
  if ((diag_optical_depth_enabled || diag_photosphere_enabled) && !*rad) {
    throw_athelas_error("diagnostics.optical_depth and diagnostics.photosphere "
                        "require physics.radiation = true.");
  }
  params_->add("diagnostics.optical_depth.enabled", diag_optical_depth_enabled);
  params_->add("diagnostics.photosphere.enabled", diag_photosphere_enabled);
  params_->add("diagnostics.photosphere.tau", diag_photosphere_tau);
  if (diag_outer_luminosity_enabled && !*rad) {
    throw_athelas_error(
        "diagnostics.outer_luminosity requires physics.radiation = true.");
  }
  // In planar geometry the value is a flux, not a luminosity.
  if (diag_outer_luminosity_enabled &&
      params_->get<std::string>("mesh.geometry") != "spherical") {
    throw_athelas_error("diagnostics.outer_luminosity requires mesh.geometry "
                        "= 'spherical'.");
  }
  params_->add("diagnostics.shock.enabled", diag_shock_enabled);
  params_->add("diagnostics.shock.min_strength", diag_shock_min_strength);
  params_->add("diagnostics.outer_luminosity.enabled",
               diag_outer_luminosity_enabled);

  // -------------------------
  // ---------- eos ----------
  // -------------------------
  sol::optional<sol::table> eos_block = config_["eos"];
  sol::table eos = *eos_block;

  sol::optional<std::string> eos_type = eos["type"];
  params_->add("eos.type", *eos_type);
  params_->add("eos.gamma", eos.get_or("gamma", 1.4));
  const double eos_temperature_floor = eos.get_or(
      "temperature_floor", eos::Paczynski::default_temperature_floor);
  if (!(eos_temperature_floor > 0.0)) {
    throw_athelas_error("eos.temperature_floor must be strictly > 0.0\n");
  }
  params_->add("eos.temperature_floor", eos_temperature_floor);
  // The Paczynski EOS reads the electron and ion content (free_ye, ybar, ...)
  // from the Saha solve. Without ionization those slots are zero.
  athelas_requires(*eos_type != "paczynski" ||
                       params_->get<bool>("physics.ionization.enabled"),
                   "eos.type = 'paczynski' requires physics.ionization = "
                   "true.");
  if (*eos_type == "polytropic") {
    sol::optional<double> eos_k = eos["k"];
    sol::optional<double> eos_n = eos["n"];
    if (!eos_k || !eos_n) {
      throw_athelas_error(
          "Polytropic EOS requires 'k' and 'n' in [eos] block!");
    }
    params_->add("eos.k", *eos_k);
    params_->add("eos.n", *eos_n);
  }

  // --------------------------
  // ---------- opac ----------
  // --------------------------
  if (*rad) {
    sol::optional<sol::table> opac_block = config_["opacity"];
    sol::table opacity = *opac_block;

    sol::optional<std::string> opac_type = opacity["type"];
    athelas_requires(*opac_type == "tabular" || *opac_type == "constant" ||
                         *opac_type == "powerlaw",
                     "opacity.type must be 'tabular', 'constant', or "
                     "'powerlaw'.");
    params_->add("opacity.type", *opac_type);
    athelas_requires(*opac_type == "tabular" ||
                         !opacity["base_metallicity"].valid(),
                     "[opacity] block: base_metallicity applies only to "
                     "opacity.type = 'tabular'.");

    if (*opac_type == "tabular") {
      sol::optional<std::string> fn = opacity["filename"];
      if (!fn) {
        throw_athelas_error(
            "Tabular opacity requires 'filename' in [opacity] block!");
      }
      params_->add("opacity.filename", *fn);
      // Largest metallicity of the table lookup. Metals above it are
      // counted as helium in the lookup (see TabularOpacity).
      sol::optional<double> base_metallicity = opacity["base_metallicity"];
      if (base_metallicity) {
        athelas_requires(std::isfinite(*base_metallicity) &&
                             *base_metallicity >= 0.0 &&
                             *base_metallicity <= 1.0,
                         "[opacity] block: base_metallicity must be in "
                         "[0, 1].");
        params_->add("opacity.base_metallicity", *base_metallicity);
      }
    } else if (*opac_type == "constant") {
      sol::optional<double> kr = opacity["kR"];
      sol::optional<double> kp = opacity["kP"];
      if (!kr || !kp) {
        throw_athelas_error(
            "Constant opacity must specify mean opacities kR and kP!");
      }
      params_->add("opacity.kR", *kr);
      params_->add("opacity.kP", *kp);
    } else if (*opac_type == "powerlaw") {
      sol::optional<double> kr = opacity["kR"];
      sol::optional<double> kp = opacity["kP"];
      sol::optional<double> rho_exp = opacity["rho_exp"];
      sol::optional<double> t_exp = opacity["t_exp"];
      sol::optional<double> kp_offset = opacity["kP_offset"];
      sol::optional<double> kr_offset = opacity["kR_offset"];
      if (!kr || !kp || !rho_exp || !t_exp) {
        throw_athelas_error("Powerlaw opacity must specify kR, kP, rho_exp, "
                            "and t_exp!");
      }
      params_->add("opacity.kR", *kr);
      params_->add("opacity.kP", *kp);
      params_->add("opacity.rho_exp", *rho_exp);
      params_->add("opacity.t_exp", *t_exp);
      params_->add("opacity.kR_offset", kr_offset.value_or(0.0));
      params_->add("opacity.kP_offset", kp_offset.value_or(0.0));
    }

    // floors
    sol::optional<sol::table> floors_block = opacity["floors"];
    sol::table floors = floors_block.value_or(lua_.create_table());

    const std::string floor_type =
        floors.get_or<std::string>("type", "core_envelope");
    params_->add("opacity.floors.type", floor_type);

    // Width of the smooth blend that replaces max(floor, kappa), as a
    // fraction of the floor. A hard max has a slope discontinuity exactly
    // where the floor engages; the implicit solve differentiates the opacity
    // and sits on that kink often. Zero recovers the hard max.
    const double floor_smoothing = floors.get_or("smoothing", 1.0e-2);
    athelas_requires(std::isfinite(floor_smoothing) && floor_smoothing >= 0.0,
                     "[opacity.floors] block: smoothing must be finite and "
                     ">= 0.");
    params_->add("opacity.floors.smoothing", floor_smoothing);
    if (floor_type != "core_envelope" && floor_type != "constant") {
      throw_athelas_error(
          "[opacity.floors.type] must be 'core_envelope' or 'constant'!");
    }
    if (floor_type == "core_envelope") {
      const double core_planck = floors.get_or("core_planck", 0.24);
      const double core_rosseland = floors.get_or("core_rosseland", 0.24);
      const double env_planck = floors.get_or("env_planck", 0.01);
      const double env_rosseland = floors.get_or("env_rosseland", 0.01);
      if ((core_planck < env_planck) || (core_rosseland < env_rosseland)) {
        throw_athelas_error("In the `core_envelope` floor model the core floor "
                            "must be higher than the envelope floor!");
      }
      params_->add("opacity.floors.core_planck", core_planck);
      params_->add("opacity.floors.core_rosseland", core_rosseland);
      params_->add("opacity.floors.env_planck", env_planck);
      params_->add("opacity.floors.env_rosseland", env_rosseland);
    }
    if (floor_type == "constant") {
      const double planck = floors.get_or("planck", 1.0e-3);
      const double rosseland = floors.get_or("rosseland", 1.0e-3);
      params_->add("opacity.floors.planck", planck);
      params_->add("opacity.floors.rosseland", rosseland);
    }
  } // opacity block

  std::println("# Input deck loaded.\n");
}

// ---------------------------------------------------------------------------
// Restart construction
// ---------------------------------------------------------------------------

ProblemIn::ProblemIn(
    RestartTag /*tag*/, const std::string &h5_filename,
    const std::string &output_dir,
    const std::vector<std::pair<std::string, std::string>> &overrides) {
  // sol::state is still needed to parse --key=expr overrides; no input deck
  // is loaded in restart mode.
  lua_.open_libraries(sol::lib::base, sol::lib::math);
  params_ = std::make_unique<Params>();

  std::println("# Loading restart file {} ...", h5_filename);

  io::RestartReader reader(h5_filename);
  io::load_params_from_h5(*params_, reader);

  // Always honor the CLI output dir (allows redirecting restart output).
  if (params_->contains("output.dir")) {
    params_->get_mutable_ref<std::string>("output.dir") = output_dir;
  } else {
    params_->add("output.dir", output_dir);
  }

  // MethodID isn't serialized directly — recover it from the string form.
  const auto integrator_name =
      params_->get<std::string>("time.integrator_string");
  const MethodID method_id = string_to_id(utilities::to_lower(integrator_name));
  if (params_->contains("time.integrator")) {
    params_->get_mutable_ref<MethodID>("time.integrator") = method_id;
  } else {
    params_->add("time.integrator", method_id);
  }

  for (const auto &[key, expr] : overrides) {
    apply_restart_override(key, expr);
    std::println("# Override applied: {} = {}", key, expr);
  }

  std::println("# Restart file loaded.\n");
}

void ProblemIn::apply_restart_override(const std::string &key,
                                       const std::string &expr) {
  sol::object value;
  try {
    value = lua_.script("return " + expr);
  } catch (const sol::error &e) {
    std::println(std::cerr, "Override failed for '{} = {}': {}", key, expr,
                 e.what());
    std::println(std::cerr,
                 "Hint: --key=value is parsed as Lua source; strings must be "
                 "Lua-quoted, e.g. --key='\"value\"'.");
    throw_athelas_error("Invalid command-line override");
  }

  // If the key already exists, preserve its type so consumers see what they
  // expect. Otherwise, infer from the Lua value.
  const bool exists = params_->contains(key);
  const std::type_index existing =
      exists ? params_->get_type(key) : std::type_index(typeid(void));

  auto store = [&](auto v) {
    using T = decltype(v);
    if (exists) {
      params_->get_mutable_ref<T>(key) = std::move(v);
    } else {
      params_->add(key, std::move(v));
    }
  };

  if (exists && existing == typeid(bool)) {
    store(value.as<bool>());
  } else if (exists && existing == typeid(int)) {
    store(value.as<int>());
  } else if (exists && existing == typeid(double)) {
    store(value.as<double>());
  } else if (exists && existing == typeid(std::string)) {
    store(value.as<std::string>());
  } else if (!exists) {
    // No existing type — fall back to Lua's notion. Order matters: bool first
    // (Lua bools also satisfy is<int>() in some sol setups), then int before
    // double (sol distinguishes them).
    if (value.is<bool>()) {
      params_->add(key, value.as<bool>());
    } else if (value.is<int>()) {
      params_->add(key, value.as<int>());
    } else if (value.is<double>()) {
      params_->add(key, value.as<double>());
    } else if (value.is<std::string>()) {
      params_->add(key, value.as<std::string>());
    } else {
      throw_athelas_error("Restart override '" + key +
                          "' has unsupported value type");
    }
  } else {
    throw_athelas_error("Restart override for '" + key +
                        "' targets a param type that is not overridable from "
                        "the CLI");
  }
}

} // namespace athelas
