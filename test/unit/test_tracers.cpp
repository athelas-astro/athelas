#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "interface/evolved_layout.hpp"
#include "interface/params.hpp"
#include "interface/state.hpp"
#include "pgen/ejecta_csm.hpp"
#include "pgen/problem_in.hpp"
#include "pgen/tracers.hpp"

using athelas::EvolvedLayout;
using athelas::IndexRange;
using athelas::MeshState;
using athelas::Params;
using athelas::ProblemIn;
using Catch::Matchers::ContainsSubstring;

namespace {

auto layout_params(const bool radiation, const int ncomps,
                   const std::vector<std::string> &tracers,
                   const bool mix = false) -> Params {
  Params params;
  params.add("physics.radiation.enabled", radiation);
  params.add("physics.mix.enabled", mix);
  params.add("physics.composition.enabled", ncomps > 0);
  params.add("composition.ncomps", ncomps);
  params.add("problem.params.tracers.n", static_cast<int>(tracers.size()));
  for (std::size_t k = 0; k < tracers.size(); ++k) {
    params.add("problem.params.tracers." + std::to_string(k), tracers[k]);
  }
  return params;
}

auto same(const IndexRange a, const IndexRange b) -> bool {
  return a.s == b.s && a.e == b.e;
}

// A small deck of `problem` (shocktube or ejecta_csm) with two species and the
// problem parameter tracers = `names` (a Lua expression).
auto write_deck(const std::filesystem::path &dir, const std::string &problem,
                const std::string &names) -> std::filesystem::path {
  const auto fn = dir / "tracers.lua";
  std::ofstream out(fn);
  if (problem == "ejecta_csm") {
    out << R"(
local config = {}
config.problem = { name = "ejecta_csm", cfl = 0.5,
                   params = { rstar = 0.01, vmax = 1.8, mesh_override = true,
                              n_ejecta = 4, tracers = )"
        << names << R"( } }
config.mesh = { geometry = "spherical", nx = 8, xl = 0.0, xr = 1.25,
                type = "uniform" }
config.bc = { fluid = { bc_i = "reflecting", bc_o = "outflow" } }
)";
  } else {
    out << R"(
local config = {}
config.problem = { name = "shocktube", cfl = 0.5,
                   params = { tracers = )"
        << names << R"( } }
config.mesh = { geometry = "planar", nx = 8, xl = 0.0, xr = 1.0,
                type = "uniform" }
config.bc = { fluid = { bc_i = "outflow", bc_o = "outflow" } }
)";
  }
  out << R"(
config.physics = { radiation = false, gravity = false, composition = true,
                   ionization = false, heating = false, engine = false,
                   mix = false }
config.composition = { ncomps = 2 }
config.time = { t_end = 0.1, nlim = -1, integrator = "EX_SSPRK33" }
config.basis = { nnodes = 2 }
config.eos = { type = "ideal", gamma = 1.4 }
return config
)";
  return fn;
}

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const std::string &name)
      : path(std::filesystem::temp_directory_path() /
             (name + "_" + std::to_string(::getpid()))) {
    std::filesystem::create_directories(path);
  }
  ~TempDir() { std::filesystem::remove_all(path); }
  TempDir(const TempDir &) = delete;
  auto operator=(const TempDir &) -> TempDir & = delete;
};

} // namespace

TEST_CASE("EvolvedLayout places the blocks in storage order", "[tracers]") {
  SECTION("Hydro only: the other blocks are empty, at the end") {
    const EvolvedLayout layout(layout_params(false, 0, {}));
    REQUIRE(layout.size() == 3);
    REQUIRE(same(layout.fluid(), {0, 2}));
    REQUIRE(layout.radiation().empty());
    REQUIRE(layout.composition().empty());
    REQUIRE(layout.tracers().empty());
    REQUIRE(layout.passive().empty());
    // An empty block sits where it would start.
    REQUIRE(same(layout.radiation(), {3, 2}));
    REQUIRE(layout.radiation().size() == 0);
    REQUIRE(layout.variable_names() ==
            std::vector<std::string>{"specific_volume", "velocity",
                                     "specific_total_fluid_energy"});
  }

  SECTION("Radiation, composition and tracers") {
    const EvolvedLayout layout(layout_params(true, 2, {"ejecta", "x"}));
    REQUIRE(layout.size() == 9);
    REQUIRE(same(layout.radiation(), {3, 4}));
    REQUIRE(same(layout.composition(), {5, 6}));
    REQUIRE(same(layout.tracers(), {7, 8}));
    REQUIRE(same(layout.passive(), {5, 8}));
    REQUIRE(layout.tracer_names() == std::vector<std::string>{"ejecta", "x"});
    REQUIRE(layout.has_tracer("x"));
    REQUIRE_FALSE(layout.has_tracer("y"));
    REQUIRE(layout.tracer_index("ejecta") == 7);
    REQUIRE(layout.tracer_index("x") == 8);
    REQUIRE_THROWS(layout.tracer_index("y"));
    // The output names: a tracer cannot collide with a built-in variable.
    REQUIRE(layout.variable_names() ==
            std::vector<std::string>{
                "specific_volume", "velocity", "specific_total_fluid_energy",
                "specific_radiation_energy", "specific_radiation_flux",
                "mass_fraction_0", "mass_fraction_1", "tracer.ejecta",
                "tracer.x"});
    REQUIRE(layout.package_scalars().empty());
  }

  SECTION("Mixing adds its package scalar after the tracers") {
    const EvolvedLayout layout(layout_params(false, 2, {"ejecta"}, true));
    REQUIRE(layout.size() == 7);
    REQUIRE(same(layout.tracers(), {5, 5}));
    REQUIRE(same(layout.package_scalars(), {6, 6}));
    REQUIRE(same(layout.passive(), {3, 6}));
    REQUIRE(layout.package_scalar_names() ==
            std::vector<std::string>{"mix.kappa"});
    REQUIRE(layout.package_scalar_index(athelas::package_scalar::mix_kappa) ==
            6);
    REQUIRE_THROWS(layout.package_scalar_index("none"));
    REQUIRE(layout.variable_names().back() == "mix.kappa");
  }
}

TEST_CASE("EvolvedLayout rejects duplicate and empty tracer names",
          "[tracers]") {
  REQUIRE_THROWS_WITH(EvolvedLayout(layout_params(false, 0, {"a", "a"})),
                      ContainsSubstring("duplicate tracer 'a'"));
  REQUIRE_THROWS_WITH(EvolvedLayout(layout_params(false, 0, {""})),
                      ContainsSubstring("empty"));
}

TEST_CASE("MeshState mass fraction and tracer views do not overlap",
          "[tracers]") {
  const TempDir dir("athelas_test_tracer_views");
  const auto deck = write_deck(dir.path, "ejecta_csm", R"({ "ejecta" })");
  const ProblemIn pin(deck.string(), dir.path.string() + "/");

  MeshState mesh_state(&pin, 1);
  const auto &layout = mesh_state.evolved_layout();
  const int nx = pin.param()->get<int>("mesh.nx");
  const int nnodes = pin.param()->get<int>("basis.nnodes");
  const int nvars = layout.size();
  REQUIRE(nvars == 6);
  mesh_state.register_field("evolved", athelas::DataPolicy::TwoCopy,
                            "Evolved variables", layout.variable_names(),
                            nx + 2, nnodes, nvars);

  // Fill each column with its own index so each view is identifiable.
  auto evolved = mesh_state(0).get_field("evolved");
  auto host = Kokkos::create_mirror_view(evolved);
  for (int i = 0; i < nx + 2; ++i) {
    for (int q = 0; q < nnodes; ++q) {
      for (int v = 0; v < nvars; ++v) {
        host(i, q, v) = static_cast<double>(v);
      }
    }
  }
  Kokkos::deep_copy(evolved, host);

  const auto mass_fractions = mesh_state.mass_fractions("evolved");
  const auto tracers = mesh_state.tracers("evolved");
  REQUIRE(mass_fractions.extent(2) == 2);
  REQUIRE(tracers.extent(2) == 1);
  REQUIRE(layout.tracer_index("ejecta") == 5);
  REQUIRE(mesh_state.var_index("evolved", "tracer.ejecta") == 5);
  REQUIRE_THROWS(mesh_state.tracers("derived"));

  auto mf_host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mass_fractions);
  auto tr_host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tracers);
  REQUIRE(mf_host(1, 0, 0) == 3.0);
  REQUIRE(mf_host(1, 0, 1) == 4.0);
  REQUIRE(tr_host(1, 0, 0) == 5.0);
}

TEST_CASE("A problem generator sets only the tracers it lists", "[tracers]") {
  using athelas::pgen::check_tracers;
  const auto &ejecta = athelas::pgen::ejecta_csm::tracers;
  REQUIRE(ejecta.size() == 1);
  REQUIRE(ejecta[0].name == "ejecta");

  REQUIRE_NOTHROW(check_tracers("ejecta_csm", ejecta, {"ejecta"}));
  REQUIRE_NOTHROW(check_tracers("ejecta_csm", ejecta, {}));
  REQUIRE_NOTHROW(check_tracers("shocktube", {}, {}));

  // A misspelled name lists the tracers that the problem sets.
  REQUIRE_THROWS_WITH(check_tracers("ejecta_csm", ejecta, {"ejcta"}),
                      ContainsSubstring("does not set tracer 'ejcta'") &&
                          ContainsSubstring("'ejecta'"));
  // A problem without a list sets no tracers.
  REQUIRE_THROWS_WITH(check_tracers("shocktube", {}, {"ejecta"}),
                      ContainsSubstring("sets no tracers"));
}
