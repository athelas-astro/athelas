/**
 * @file progenitor.cpp
 * --------------
 *
 * @brief Supernova progenitor initialization
 *
 * This one is the most involved of all pgens.
 *
 * Hydrodynamic fields are projected from a piecewise-linear radial profile.
 * Density and partial densities rho X_k are projected conservatively against
 * the discrete spherical mass measure used by the evolution.
 *
 * NOTE: Currently injected ni56 is distributed uniformly out to a
 * prescribed mass.
 *
 * The radiation energy density is set by assuming that the (new) gas and
 * radiation temperatures are equal. The radiation flux comes from the
 * luminosity in the stellar profile.
 */

#include "pgen/progenitor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <print>
#include <vector>

#include "Kokkos_Core.hpp"
#include "basic_types.hpp"
#include "composition/composition.hpp"
#include "composition/mixing.hpp"
#include "composition/saha.hpp"
#include "constants.hpp"
#include "eos/eos_variant.hpp"
#include "error.hpp"
#include "geometry/coordinate_provider.hpp"
#include "geometry/mesh.hpp"
#include "interface/state.hpp"
#include "io/parser.hpp"
#include "kokkos_abstraction.hpp"
#include "limiters/bound_enforcing_limiter.hpp"
#include "math/interp.hpp"
#include "pgen/progenitor_profile.hpp"
#include "radiation/rad_utilities.hpp"

namespace athelas::pgen::progenitor {

/**
 * @brief Initialize supernova progenitor
 **/
void init(MeshState &mesh_state, Mesh *mesh, ProblemIn *pin) {
  using math::interp::find_closest_cell;
  using math::interp::linterp;
  // If we ever add columns to the hydro profile, change this.
  // Hydro profile columns, in order:
  //   mass, radius, density, velocity, pressure, temperature, luminosity.
  constexpr int NUM_COLS_HYDRO = 7;
  constexpr int IDX_COL_MASS = 0;
  constexpr int IDX_COL_RADIUS = 1;

  // Perform a number of sanity checks
  athelas_requires(pin->param()->get<std::string>("eos.type") == "paczynski",
                   "Problem 'supernova' requires Paczynski eos!");
  athelas_requires(pin->param()->get<bool>("physics.composition.enabled"),
                   "Problem 'supernova' requires composition enabled!");
  athelas_requires(pin->param()->get<bool>("physics.ionization.enabled"),
                   "Problem 'supernova' requires ionization enabled!");
  athelas_requires(pin->param()->get<bool>("physics.gravity.enabled"),
                   "Problem 'supernova' requires gravity enabled!");
  athelas_requires(pin->param()->get<std::string>("mesh.geometry") ==
                       "spherical",
                   "Problem 'supernova' requires spherical geometry!");

  const auto ncomps = pin->param()->get<int>("composition.ncomps");
  const auto fn_ionization =
      pin->param()->get<std::string>("ionization.fn_ionization");
  const auto fn_deg =
      pin->param()->get<std::string>("ionization.fn_degeneracy");
  const auto saha_charge =
      pin->param()->get<std::vector<int>>("ionization.saha_charge");
  const auto saha_atomic_mass =
      pin->param()->get<std::vector<int>>("ionization.saha_atomic_mass");
  const auto ni_injection_mass =
      pin->param()->get<double>("problem.params.ni_mass", 0.0);
  const auto ni_injection_bndry =
      pin->param()->get<double>("problem.params.ni_boundary", 0.0);
  const auto rad_enabled = pin->param()->get<bool>("physics.radiation.enabled");
  const auto ni_heating_enabled =
      pin->param()->get<bool>("physics.heating.nickel.enabled", false);

  // more sanity checks
  athelas_requires(ni_injection_mass >= 0.0 && ni_injection_bndry >= 0.0,
                   "The nickel injection mass and boundary must be >= 0.0!");
  athelas_requires(
      ni_injection_mass == 0.0 || ni_injection_bndry > 0.0,
      "A positive nickel injection mass requires a positive boundary!");

  bool inject_ni = false;
  if (ni_injection_mass > 0.0 && ni_injection_bndry > 0.0) {
    inject_ni = true;
  }

  // check if we want to do a mass cut
  double mass_cut = 0.0;
  if (pin->param()->contains("problem.params.mass_cut")) {
    mass_cut = pin->param()->get<double>("problem.params.mass_cut");
    athelas_requires(mass_cut >= 0.0, "The mass cut cannot be negative!");
    if (mass_cut >= ni_injection_bndry && inject_ni) {
      throw_athelas_error(
          "The mass cut must be smaller than the nickel injection boundary!");
    }
  } else {
    athelas_warning(
        "You are running a supernova problem but have not specified a mass "
        "cut! It is assumed then that the mass cut is already present in the "
        "input profile. If not, bad things may happen.");
  }

  const int nNodes = mesh->n_nodes();
  const int nx = mesh->n_elements();
  const IndexRange ib(mesh->domain<Domain::Interior>());

  auto evolved = mesh_state(0).get_field("evolved");
  auto derived = mesh_state(0).get_field("derived");

  const int idx_tau = mesh_state(0).var_index("evolved", "specific_volume");
  const int idx_vel = mesh_state(0).var_index("evolved", "velocity");
  const int idx_ener =
      mesh_state(0).var_index("evolved", "specific_total_fluid_energy");
  const int idx_density = mesh_state(0).var_index("derived", "density");
  const int idx_pressure = mesh_state(0).var_index("derived", "pressure");
  const int idx_tgas = mesh_state(0).var_index("derived", "gas_temperature");

  std::shared_ptr<atom::CompositionData> comps =
      std::make_shared<atom::CompositionData>(nx + 2, nNodes, ncomps);

  auto mass_fractions = mesh_state.mass_fractions("evolved");
  auto charges = comps->charge();
  auto neutrons = comps->neutron_number();
  auto ye = comps->ye();
  auto *species_indexer = comps->species_indexer();

  const auto fn_hydro =
      pin->param()->get<std::string>("problem.params.fn_hydro");

  // --- read in hydro data ---
  auto hydro_data = io::Parser::parse_file(fn_hydro);

  if (!hydro_data) {
    throw_athelas_error("Error reading hydro profile!");
  }

  if (hydro_data->rows.size() < 2) {
    throw_athelas_error(
        "The hydro profile must contain at least two data rows!");
  }

  for (const auto &row : hydro_data->rows) {
    if (row.size() != NUM_COLS_HYDRO) {
      throw_athelas_error("Every hydro profile row must contain exactly seven "
                          "columns: mass, radius, density, velocity, "
                          "pressure, temperature, luminosity!");
    }
  }

  auto [mass_star, radius_star, density_star, velocity_star, pressure_star,
        temperature_star, luminosity_star] =
      io::get_columns_by_indices<double, double, double, double, double, double,
                                 double>(*hydro_data, IDX_COL_MASS,
                                         IDX_COL_RADIUS, 2, 3, 4, 5, 6);

  for (size_t i = 0; i < mass_star.size(); ++i) {
    if (!std::isfinite(mass_star[i]) || mass_star[i] < 0.0) {
      throw_athelas_error(
          "Hydro profile enclosed mass must be finite and nonnegative!");
    }
    if (i > 0 && !(mass_star[i] > mass_star[i - 1])) {
      throw_athelas_error(
          "Hydro profile enclosed mass must be strictly increasing!");
    }
  }

  // Radius at a tabulated enclosed mass. Interpolates r^3 linearly in m
  const grid::CoordinateProvider mass_coordinate(
      std::vector<double>(radius_star.begin(), radius_star.end()),
      std::vector<double>(mass_star.begin(), mass_star.end()),
      grid::RadiusInterp::CubedRadius);

  // safe wrapper around CoordinateProvider::radius_at_value
  const auto radius_at_tabulated_mass = [&](const double target_mass,
                                            const char *what) {
    if (!(target_mass < mass_star.back())) {
      throw_athelas_error(std::string(what) +
                          " exceeds the progenitor's total mass!");
    }
    return mass_coordinate.radius_at_value(target_mass);
  };

  const double rstar = radius_star.back();
  const int n_zones_prog = static_cast<int>(radius_star.size());

  // Sanity checking hydro profile.
  for (int i = 0; i < n_zones_prog; ++i) {
    const bool finite =
        std::isfinite(density_star[i]) && std::isfinite(velocity_star[i]) &&
        std::isfinite(pressure_star[i]) && std::isfinite(temperature_star[i]) &&
        std::isfinite(luminosity_star[i]);
    if (!finite || density_star[i] <= 0.0 || pressure_star[i] <= 0.0 ||
        temperature_star[i] <= 0.0) {
      throw_athelas_error(
          "Hydro profile values must be finite, with positive density, "
          "pressure, and temperature!");
    }
  }

  // Create Kokkos views
  AthelasArray1D<double> radius_view("progenitor radius", n_zones_prog);
  AthelasArray1D<double> luminosity_view("progenitor luminosity", n_zones_prog);

  // Create host mirrors for data transfer
  auto radius_host = Kokkos::create_mirror_view(radius_view);
  auto luminosity_host = Kokkos::create_mirror_view(luminosity_view);

  // Copy data from vectors to host mirrors
  for (int i = 0; i < n_zones_prog; ++i) {
    radius_host(i) = radius_star[i];
    luminosity_host(i) = luminosity_star[i];
  }

  // Deep copy from host to device
  Kokkos::deep_copy(radius_view, radius_host);
  Kokkos::deep_copy(luminosity_view, luminosity_host);

  // Reconstruct the mass coordinate from the piecewise-linear density profile.
  double r_cut = radius_star.front();
  if (mass_cut != 0.0) {
    const double requested_mass_cut = mass_cut;
    r_cut = radius_at_tabulated_mass(requested_mass_cut * constants::M_sun,
                                     "The requested mass cut");
  }

  // Report where the cut actually landed.
  RadialProfile radial_profile(radius_star);
  if (mass_cut != 0.0) {
    const double rho_cut = radial_profile.evaluate(density_star, r_cut);
    const double t_cut = radial_profile.evaluate(temperature_star, r_cut);
    if (!(r_cut < rstar)) {
      throw_athelas_error("The mass cut removes the entire star!");
    }
    std::println("# Progenitor mass cut: {:.4f} Msun at r = {:.6e} cm "
                 "(rho = {:.4e} g/cm^3, T = {:.4e} K); {:.4f} Msun remains.",
                 mass_cut, r_cut, rho_cut, t_cut,
                 (mass_star.back() - (mass_cut * constants::M_sun)) /
                     constants::M_sun);
  }

  // --- Rebuild the mesh! ---
  auto &xl = pin->param()->get_mutable_ref<double>("mesh.xl");
  auto &xr = pin->param()->get_mutable_ref<double>("mesh.xr");
  xl = r_cut;
  xr = rstar;

  // Install the mass coordinate CoordinateProvider to the mesh
  auto newgrid = Mesh(pin, mass_coordinate);
  *mesh = newgrid;

  auto r = mesh->nodal_grid();
  const auto r_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh->nodal_grid());
  const auto nodes_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh->nodes());
  const auto weights_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh->weights());
  std::vector<double> nodes(nNodes);
  std::vector<double> weights(nNodes);
  for (int q = 0; q < nNodes; ++q) {
    nodes[q] = nodes_h(q);
    weights[q] = weights_h(q);
  }

  auto derived_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), derived);
  for (int i = ib.s; i <= ib.e; ++i) {
    const double r_left = r_h(i, 0);
    const double r_right = r_h(i, nNodes + 1);
    // Match the source's spherical moments to the our DG quadrature.
    auto density_projected = radial_profile.project_spherical(
        r_left, r_right, nodes, [&](const double rq) {
          return radial_profile.evaluate(density_star, rq);
        });
    auto pressure_projected = radial_profile.project_spherical(
        r_left, r_right, nodes, [&](const double rq) {
          return radial_profile.evaluate(pressure_star, rq);
        });
    auto temperature_projected = radial_profile.project_spherical(
        r_left, r_right, nodes, [&](const double rq) {
          return radial_profile.evaluate(temperature_star, rq);
        });

    constexpr double POSITIVE_FLOOR = 16.0 * std::numeric_limits<double>::min();
    limit_positive_spherical(density_projected, r_left, r_right, nodes, weights,
                             POSITIVE_FLOOR);
    limit_positive_spherical(pressure_projected, r_left, r_right, nodes,
                             weights, POSITIVE_FLOOR);
    limit_positive_spherical(temperature_projected, r_left, r_right, nodes,
                             weights, POSITIVE_FLOOR);

    for (int q = 0; q < nNodes; ++q) {
      derived_h(i, q + 1, idx_density) = density_projected[q];
      derived_h(i, q + 1, idx_pressure) = pressure_projected[q];
      derived_h(i, q + 1, idx_tgas) = temperature_projected[q];
    }
  }
  Kokkos::deep_copy(derived, derived_h);

  // Phase 2: Everything else
  const auto &eos = mesh_state.eos();
  auto species = comps->charge();
  auto neutron_number = comps->neutron_number();
  auto inv_atomic_mass = comps->inverse_atomic_mass();
  auto species_h = Kokkos::create_mirror_view(species);
  auto neutron_number_h = Kokkos::create_mirror_view(neutron_number);
  auto inv_atomic_mass_h = Kokkos::create_mirror_view(inv_atomic_mass);

  // --- read in composition data ---
  const auto fn_comps =
      pin->param()->get<std::string>("problem.params.fn_comps");
  auto comps_data = io::Parser::parse_file(fn_comps);
  if (!comps_data) {
    throw_athelas_error("Error reading composition profile!");
  }

  // Sanity checking compositional profile
  if (comps_data->rows.size() != static_cast<size_t>(n_zones_prog + 2)) {
    throw_athelas_error(
        "The composition profile must contain two isotope metadata rows "
        "followed by one row per hydro zone!");
  }
  for (const auto &row : comps_data->rows) {
    if (row.size() != static_cast<size_t>(ncomps)) {
      throw_athelas_error(
          "Every composition profile row must match [composition.ncomps]!");
    }
  }

  const int num_columns_comps = static_cast<int>(comps_data->rows[0].size());
  if (num_columns_comps != ncomps) {
    throw_athelas_error(
        "The number of species in the compositional profile '" + fn_comps +
        "' does not match the number of species list in in the input deck "
        "([composition.ncomps])! There are " +
        std::to_string(num_columns_comps) + " in the profile and " +
        std::to_string(ncomps) + " in the input deck!");
  }

  // First, load the leading two rows containing isotope info, and note which
  // of neutrons and Ni/Co/Fe 56 are present. The species indexer is filled
  // once, after the neutron swap below.
  int ind_neut = -1;
  bool neut_present = false;
  bool ni56_present = false;
  bool co56_present = false;
  bool fe56_present = false;
  for (int e = 0; e < ncomps; ++e) {
    // Rows 0 and 1 hold Z and N.
    const auto z = io::convert_field<int>(comps_data->rows[0][e], 0, e);
    const auto n = io::convert_field<int>(comps_data->rows[1][e], 1, e);
    species_h(e) = z;
    neutron_number_h(e) = n;
    if (z < 0 || n < 0 || z + n <= 0) {
      throw_athelas_error(
          "Composition isotope metadata require Z >= 0, N >= 0, and A > 0!");
    }
    inv_atomic_mass_h(e) = 1.0 / static_cast<double>(z + n);

    // We need to store the element index of Ni56, Co56, Fe56
    // in the species indexer. If you need to track other specific
    // species, this might be a good place to do it.
    if (species_h(e) == 0 && neutron_number_h(e) == 1) {
      ind_neut = e;
      neut_present = true;
    }
    if (species_h(e) == 28 && neutron_number_h(e) == 28) {
      ni56_present = true;
    }
    if (species_h(e) == 27 && neutron_number_h(e) == 29) {
      co56_present = true;
    }
    if (species_h(e) == 26 && neutron_number_h(e) == 30) {
      fe56_present = true;
    }
  }
  if (inject_ni && !ni56_present) {
    throw_athelas_error(
        "Ni56 must be present when progenitor nickel injection is requested!");
  }
  if (ni_heating_enabled && (!ni56_present || !co56_present || !fe56_present)) {
    throw_athelas_error("All of Ni/Co/Fe 56 are required to be present in "
                        "the composition profile when nickel heating is "
                        "enabled!");
  }
  std::vector<std::vector<double>> composition_star(
      ncomps, std::vector<double>(n_zones_prog, 0.0));

  // backwards loop ordering, but reduces loads
  for (int e = 0; e < ncomps; ++e) {
    auto data = io::get_column_by_index<double>(*comps_data, e);
    // loop over zones offset by 2 -- first two rows are isotope info.
    for (int i = 2; i < n_zones_prog + 2; ++i) {
      const size_t i_cell = i - 2;
      const double value = data[i];
      if (!std::isfinite(value) || value < 0.0) {
        throw_athelas_error(
            "Composition mass fractions must be finite and nonnegative!");
      }
      composition_star[e][i_cell] = value;
    }
  }

  for (int i = 0; i < n_zones_prog; ++i) {
    double sum = 0.0;
    for (int e = 0; e < ncomps; ++e) {
      sum += composition_star[e][i];
    }
    if (!std::isfinite(sum) || !(sum > 0.0)) {
      throw_athelas_error(
          "Every composition row must have a finite positive mass-fraction "
          "sum!");
    }
    for (int e = 0; e < ncomps; ++e) {
      composition_star[e][i] /= sum;
    }
  }

  // Now we make sure that if neutrons are in our composition data
  // then they are the first species.
  if (neut_present) {
    if (ind_neut != 0) {
      species_h(ind_neut) = species_h(0);
      species_h(0) = 0; // Z
      neutron_number_h(ind_neut) = neutron_number_h(0);
      neutron_number_h(0) = 1;
      inv_atomic_mass_h(ind_neut) = inv_atomic_mass_h(0);
      inv_atomic_mass_h(0) = 1.0;

      for (int i = 2; i < n_zones_prog + 2; ++i) {
        const size_t i_cell = i - 2;
        std::swap(composition_star[0][i_cell],
                  composition_star[ind_neut][i_cell]);
      }
    }
  }
  // Record the tracked indices, after the optional neutron swap.
  for (int e = 0; e < ncomps; ++e) {
    if (species_h(e) == 0 && neutron_number_h(e) == 1) {
      species_indexer->add("neut", e);
    } else if (species_h(e) == 28 && neutron_number_h(e) == 28) {
      species_indexer->add("ni56", e);
    } else if (species_h(e) == 27 && neutron_number_h(e) == 29) {
      species_indexer->add("co56", e);
    } else if (species_h(e) == 26 && neutron_number_h(e) == 30) {
      species_indexer->add("fe56", e);
    }
  }

  int ind_ni = -1;
  int ind_co = -1;
  double r_ni_boundary = r_cut;
  double injected_ni_fraction = 0.0;
  if (inject_ni) {
    ind_ni = species_indexer->get<int>("ni56");
    if (species_indexer->contains("co56")) {
      ind_co = species_indexer->get<int>("co56");
    }
    // The inner edge of the material, in solar masses. Without a mass cut the
    // profile is already cut, and it starts at its first mass.
    const double inner_mass =
        (mass_cut != 0.0) ? mass_cut : mass_star.front() / constants::M_sun;
    athelas_requires(ni_injection_bndry > inner_mass,
                     "The nickel injection boundary must lie outside the "
                     "inner edge of the profile!");
    const double injection_region_mass = ni_injection_bndry - inner_mass;
    athelas_requires(
        ni_injection_mass <= injection_region_mass,
        "The prescribed nickel mass cannot exceed the injection-region mass!");
    injected_ni_fraction = ni_injection_mass / injection_region_mass;
    r_ni_boundary = radius_at_tabulated_mass(
        ni_injection_bndry * constants::M_sun, "The nickel injection boundary");
  }

  std::vector<double> composition_knots = radius_star;
  if (inject_ni && r_ni_boundary > radius_star.front() &&
      r_ni_boundary < radius_star.back()) {
    composition_knots.push_back(r_ni_boundary);
    std::ranges::sort(composition_knots);
    composition_knots.erase(
        std::unique(composition_knots.begin(), composition_knots.end()),
        composition_knots.end());
  }
  const RadialProfile composition_profile(std::move(composition_knots));

  // With nickel injection, the injected 56Ni is the only radioactive
  // material. The progenitor's 56Ni and 56Co are removed everywhere: in a
  // pre-collapse model they are NSE/QSE abundances of the silicon shell,
  // which the shock burns again, so the ejecta contain no 56Co at t = 0.
  // The other species are rescaled to fill the remainder.
  const auto source_fraction = [&](const int species_index, const double rq) {
    const double original =
        radial_profile.evaluate(composition_star[species_index], rq);
    if (!inject_ni) {
      return original;
    }

    const double original_ni =
        radial_profile.evaluate(composition_star[ind_ni], rq);
    const double original_co =
        (ind_co >= 0) ? radial_profile.evaluate(composition_star[ind_co], rq)
                      : 0.0;
    const bool inside_injection = rq <= r_ni_boundary;
    const double target_ni = inside_injection ? injected_ni_fraction : 0.0;
    if (species_index == ind_ni) {
      return target_ni;
    }
    if (species_index == ind_co) {
      return 0.0;
    }
    const double non_radioactive = 1.0 - original_ni - original_co;
    if (!(non_radioactive > 0.0)) {
      if (target_ni == 1.0) {
        return 0.0;
      }
      throw_athelas_error("Cannot replace nickel and cobalt in a pure "
                          "Ni/Co progenitor composition!");
    }
    return original * (1.0 - target_ni) / non_radioactive;
  };

  // Project rho X_k against the same spherical measure as the density, so
  // each species' mass is conserved by the remap.
  // The dominant species gets reconstuted and absorbs any error.
  auto mass_fractions_h =
      Kokkos::create_mirror_view(mesh_state.mass_fractions("evolved"));
  int n_closure_rescaled = 0;
  double worst_closure_overshoot = 0.0;
  for (int i = ib.s; i <= ib.e; ++i) {
    const double r_left = r_h(i, 0);
    const double r_right = r_h(i, nNodes + 1);
    std::vector<std::vector<double>> partial_density(
        ncomps, std::vector<double>(nNodes, 0.0));
    std::vector<double> species_mass(ncomps, 0.0);
    for (int e = 0; e < ncomps; ++e) {
      partial_density[e] = composition_profile.project_spherical(
          r_left, r_right, nodes, [&](const double rq) {
            return radial_profile.evaluate(density_star, rq) *
                   source_fraction(e, rq);
          });
      for (int q = 0; q < nNodes; ++q) {
        const double rq = r_h(i, q + 1);
        species_mass[e] +=
            weights[q] * (r_right - r_left) * rq * rq * partial_density[e][q];
      }
    }

    const int closure_species = static_cast<int>(
        std::max_element(species_mass.begin(), species_mass.end()) -
        species_mass.begin());
    for (int q = 0; q < nNodes; ++q) {
      const double rho_q = derived_h(i, q + 1, idx_density);
      // A high-order projection of a steep composition interface can
      // undershoot, so clamp before closing.
      double other_partial_density = 0.0;
      for (int e = 0; e < ncomps; ++e) {
        if (e != closure_species) {
          partial_density[e][q] = std::max(0.0, partial_density[e][q]);
          other_partial_density += partial_density[e][q];
        }
      }

      const double residual = rho_q - other_partial_density;
      if (residual >= 0.0) {
        partial_density[closure_species][q] = residual;
      } else {
        // Zero the species and rescale the rest to sum to rho, which
        // keeps the node on the simplex at the cost of the projected masses.
        partial_density[closure_species][q] = 0.0;
        ++n_closure_rescaled;
        worst_closure_overshoot =
            std::max(worst_closure_overshoot, -residual / rho_q);
        const double rescale = rho_q / other_partial_density;
        for (int e = 0; e < ncomps; ++e) {
          if (e != closure_species) {
            partial_density[e][q] *= rescale;
          }
        }
      }

      for (int e = 0; e < ncomps; ++e) {
        mass_fractions_h(i, q, e) = partial_density[e][q] / rho_q;
      }
    }
  }

  Kokkos::deep_copy(mesh_state.mass_fractions("evolved"), mass_fractions_h);
  Kokkos::deep_copy(species, species_h);
  Kokkos::deep_copy(neutron_number, neutron_number_h);
  Kokkos::deep_copy(inv_atomic_mass, inv_atomic_mass_h);

  std::shared_ptr<atom::IonizationState> ionization_state =
      std::make_shared<atom::IonizationState>(
          mesh->n_elements() + 2, nNodes, species, neutron_number, saha_charge,
          saha_atomic_mass, fn_ionization, fn_deg);

  if (n_closure_rescaled > 0) {
    std::println(
        "# Progenitor composition: rescale fired at {} of {} nodes; "
        "worst overshoot {:.3e} of rho. The projected species masses are not "
        "conserved at those nodes.",
        n_closure_rescaled, (ib.e - ib.s + 1) * nNodes,
        worst_closure_overshoot);
  }

  mesh_state.setup_composition(comps);
  mesh_state.setup_ionization(ionization_state);

  auto evolved_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), evolved);
  for (int i = ib.s; i <= ib.e; ++i) {
    const double r_left = r_h(i, 0);
    const double r_right = r_h(i, nNodes + 1);
    auto velocity_projected = radial_profile.project_spherical(
        r_left, r_right, nodes, [&](const double rq) {
          return radial_profile.evaluate(velocity_star, rq);
        });
    for (int q = 0; q < nNodes; ++q) {
      evolved_h(i, q, idx_tau) = 1.0 / derived_h(i, q + 1, idx_density);
      evolved_h(i, q, idx_vel) = velocity_projected[q];
    }
  }
  Kokkos::deep_copy(evolved, evolved_h);

  // Finally, initialize the remaining radhydro variables.
  // For the fluid energy we use the progenitor pressure and invert
  // the eos to get a specific internal energy. This helps maintain
  // any pressure based structure. We do the radiation energy at the end,
  // once we have recomputed the gas temperature
  // We go ahead and form the basis here now that the mesh is constructed.
  // I don't particularly like this pattern, but as it stands the basis is
  // needed in the Saha solves to come.
  mesh->compute_mass_measure(evolved);

  // If boxcar smoothing is enabled, do it here.
  auto sd0 = mesh_state(0);
  if (pin->param()->get<bool>("boxcar.enabled")) {
    composition::mixing::boxcar_mix(
        sd0, *mesh, pin->param()->get<double>("boxcar.delta_m"),
        pin->param()->get<int>("boxcar.passes"),
        pin->param()->get<bool>("boxcar.renormalize_totals"),
        composition::mixing::parse_boxcar_method(
            pin->param()->get<std::string>("boxcar.method")));
  }

  const auto cell_mass_h =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mesh->mass());
  // Ejecta mass three ways:
  //   grid               the cell masses of the remapped state
  //   integrated source  the piecewise-linear source density integrated in r
  //   tabulated          the profile's own enclosed-mass column
  double grid_ejecta_mass = 0.0;
  for (int i = ib.s; i <= ib.e; ++i) {
    grid_ejecta_mass += constants::FOURPI * cell_mass_h(i);
  }
  const double integrated_ejecta_mass =
      radial_profile.spherical_mass(density_star, r_cut, rstar);
  const double tabulated_mass_cut =
      (mass_cut != 0.0) ? mass_cut * constants::M_sun : mass_star.front();
  const double tabulated_ejecta_mass = mass_star.back() - tabulated_mass_cut;
  std::println("# Progenitor remap: r_cut={:.9e} cm, ejecta [Msun]: "
               "grid={:.12e}, integrated source={:.12e}, tabulated={:.12e}",
               r_cut, grid_ejecta_mass / constants::M_sun,
               integrated_ejecta_mass / constants::M_sun,
               tabulated_ejecta_mass / constants::M_sun);

  if (inject_ni) {
    std::println("# Progenitor remap: Ni56={:.12e} Msun through m={:.12e} Msun",
                 ni_injection_mass, ni_injection_bndry);
  }

  auto basis_tmp = std::make_unique<basis::NodalBasis>(
      derived, mesh, nNodes, pin->param()->get<int>("mesh.nx"));
  mesh_state.setup_basis(std::move(basis_tmp));

  // There is one subtlety that must be taken care of:
  // We have projected pressure, density, temperature etc onto element
  // interfaces. Those values are not guaranteed to be consistent with the
  // basis representation. Imagine a first order element: the interface values
  // on the element must equal the cell center value. This must be enforced
  // via the basis before the interface values are used. It needs to be done
  // before the first fill derived call.
  const auto &basis = mesh_state.basis();
  auto phi = basis.phi();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Pgen :: Supernova :: Consistent interfaces",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        derived(i, 0, idx_pressure) =
            basis::basis_eval<Interface::Left>(phi, derived, i, idx_pressure);
        derived(i, nNodes + 1, idx_pressure) =
            basis::basis_eval<Interface::Right>(phi, derived, i, idx_pressure);
        derived(i, 0, idx_tgas) =
            basis::basis_eval<Interface::Left>(phi, derived, i, idx_tgas);
        derived(i, nNodes + 1, idx_tgas) =
            basis::basis_eval<Interface::Right>(phi, derived, i, idx_tgas);
        derived(i, 0, idx_density) =
            basis::basis_eval<Interface::Left>(phi, derived, i, idx_density);
        derived(i, nNodes + 1, idx_density) =
            basis::basis_eval<Interface::Right>(phi, derived, i, idx_density);
      });

  // Compute necessary terms for using the Paczynski eos
  bel::limit_mass_fractions(sd0.mass_fractions("evolved"),
                            bel::LimiterContext::from(sd0));
  atom::fill_derived_comps(sd0, mesh);

  // Perform an eos inversion using the progenitor pressure for
  // the updated temperature. It is coupled to a Saha solver for the
  // ionization state.
  atom::compute_temperature_with_saha<eos::EOSInversion::Pressure>(sd0, *mesh);

  auto number_density = comps->number_density();
  auto free_ye = ionization_state->free_ye();
  auto ybar = ionization_state->ybar();
  auto e_ion_corr = ionization_state->e_ion_corr();
  auto sigma1 = ionization_state->sigma1();
  auto sigma2 = ionization_state->sigma2();
  auto sigma3 = ionization_state->sigma3();
  athelas::par_for(
      DEFAULT_FLAT_LOOP_PATTERN, "Pgen :: Supernova :: Project sie",
      DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
        for (int q = 0; q < nNodes; ++q) {
          const double temperature_q = derived(i, q + 1, idx_tgas);
          const double vel = evolved(i, q, idx_vel);
          eos::EOSLambda lambda;
          namespace lam = eos::paczynski_lambda;
          lambda.data[lam::number_density] = number_density(i, q + 1);
          lambda.data[lam::free_ye] = free_ye(i, q + 1);
          lambda.data[lam::ybar] = ybar(i, q + 1);
          lambda.data[lam::sigma1] = sigma1(i, q + 1);
          lambda.data[lam::sigma2] = sigma2(i, q + 1);
          lambda.data[lam::sigma3] = sigma3(i, q + 1);
          lambda.data[lam::e_ion_corr] = e_ion_corr(i, q + 1);
          lambda.data[eos::EOS_LAMBDA_TEMPERATURE] = temperature_q;
          evolved(i, q, idx_ener) = eos::sie_from_density_temperature(
                                        eos, 1.0 / evolved(i, q, idx_tau),
                                        temperature_q, lambda.ptr()) +
                                    0.5 * vel * vel;
        }
      });

  // Setup radiation variables as needed
  // Radiation energy is set in equilibrium aT_g^4
  // Radiaiton flux is currently set using the progenitor luminosity
  // TODO(astrobarker): Support initializing with 0 flux.
  if (rad_enabled) {
    const int idx_rad_energy =
        mesh_state(0).var_index("evolved", "specific_radiation_energy");
    const int idx_rad_flux =
        mesh_state(0).var_index("evolved", "specific_radiation_flux");
    athelas::par_for(
        DEFAULT_FLAT_LOOP_PATTERN, "Pgen :: Supernova :: Radiation",
        DevExecSpace(), ib.s, ib.e, KOKKOS_LAMBDA(const int i) {
          for (int q = 0; q < nNodes; ++q) {
            const double rq = r(i, q + 1);
            const int idx = find_closest_cell(radius_view, rq, n_zones_prog);
            evolved(i, q, idx_rad_energy) =
                radiation::rad_energy(derived(i, q + 1, idx_tgas)) *
                evolved(i, q, idx_tau);
            evolved(i, q, idx_rad_flux) =
                evolved(i, q, idx_tau) *
                linterp(radius_view(idx), radius_view(idx + 1),
                        luminosity_view(idx), luminosity_view(idx + 1), rq) /
                (constants::FOURPI * rq * rq);
          }
        });
  }
}

} // namespace athelas::pgen::progenitor
