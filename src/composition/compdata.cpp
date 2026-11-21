#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include "composition/compdata.hpp"
#include "utils/error.hpp"

namespace athelas::atom {

// NOTE: if nodes exceeds nnodes we have a problem here.
CompositionData::CompositionData(const int nX, const int nnodes,
                                 const int n_species)
    : species_indexer_(std::make_unique<Params>()) {

  ye_ = AthelasArray2D<double>("ye", nX, nnodes + 2);
  abar_ = AthelasArray2D<double>("abar", nX, nnodes + 2);
  number_density_ = AthelasArray2D<double>("number_density", nX, nnodes + 2);
  electron_number_density_ =
      AthelasArray2D<double>("electron_number_density", nX, nnodes + 2);
  charge_ = AthelasArray1D<int>("charge", n_species);
  neutron_number_ = AthelasArray1D<int>("neutron_number", n_species);
  inverse_atomic_mass_ =
      AthelasArray1D<double>("inverse atomic mass", n_species);

  if (n_species <= 0) {
    throw_athelas_error("CompositionData :: n_species must be > 0!");
  }
}

[[nodiscard]] auto CompositionData::charge() const noexcept
    -> AthelasArray1D<int> {
  return charge_;
}
[[nodiscard]] auto CompositionData::neutron_number() const noexcept
    -> AthelasArray1D<int> {
  return neutron_number_;
}
[[nodiscard]] auto CompositionData::inverse_atomic_mass() const noexcept
    -> AthelasArray1D<double> {
  return inverse_atomic_mass_;
}
[[nodiscard]] auto CompositionData::ye() const noexcept
    -> AthelasArray2D<double> {
  return ye_;
}
[[nodiscard]] auto CompositionData::abar() const noexcept
    -> AthelasArray2D<double> {
  return abar_;
}
[[nodiscard]] auto CompositionData::number_density() const noexcept
    -> AthelasArray2D<double> {
  return number_density_;
}
[[nodiscard]] auto CompositionData::electron_number_density() const noexcept
    -> AthelasArray2D<double> {
  return electron_number_density_;
}
[[nodiscard]] auto CompositionData::species_indexer() noexcept -> Params * {
  return species_indexer_.get();
}
[[nodiscard]] auto CompositionData::species_indexer() const noexcept
    -> Params * {
  return species_indexer_.get();
}

// --- end CompositionData ---

/**
 * @brief IonizationState constructor.
 */
IonizationState::IonizationState(const int nX, const int nNodes,
                                 const AthelasArray1D<int> charge,
                                 const AthelasArray1D<int> neutron_number,
                                 std::vector<int> saha_charge,
                                 std::vector<int> saha_atomic_mass,
                                 const std::string &fn_ionization,
                                 const std::string &fn_degeneracy)
    : saha_charge_(std::move(saha_charge)),
      saha_atomic_mass_(std::move(saha_atomic_mass)),
      detailed_species_("detailed_saha_species", charge.extent(0)),
      mean_z_four_thirds_("mean_z_four_thirds", charge.extent(0)),
      mean_log_density_scale_("mean_log_density_scale", charge.extent(0)),
      temperature_failure_("Saha temperature failure",
                           temperature_failure_size),
      temperature_failure_values_("Saha temperature failure values",
                                  temperature_failure_value_count),
      atomic_data_(std::make_unique<AtomicData>(fn_ionization, fn_degeneracy)),
      zbar_("zbar", nX, nNodes + 2, charge.extent(0)),
      free_ye_("free_ye", nX, nNodes + 2), ybar_("ybar", nX, nNodes + 2),
      e_ion_corr_("e_ion_corr", nX, nNodes + 2),
      sigma1_("sigma1", nX, nNodes + 2), sigma2_("sigma2", nX, nNodes + 2),
      sigma3_("sigma3", nX, nNodes + 2) {
  athelas_requires(charge.extent(0) > 0,
                   "IonizationState :: n_species must be > 0!");
  athelas_requires(saha_charge_.size() == saha_atomic_mass_.size(),
                   "IonizationState :: Saha selector arrays must have the "
                   "same size!");
  configure_species(charge, neutron_number);
}

void IonizationState::configure_species(
    const AthelasArray1D<int> charge,
    const AthelasArray1D<int> neutron_number) {
  athelas_requires(charge.extent(0) == detailed_species_.extent(0),
                   "IonizationState :: charge array has the wrong size!");
  athelas_requires(neutron_number.extent(0) == detailed_species_.extent(0),
                   "IonizationState :: neutron array has the wrong size!");

  const auto charge_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), charge);
  const auto neutron_h =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), neutron_number);
  auto detailed_h = Kokkos::create_mirror_view(detailed_species_);
  auto z_four_thirds_h = Kokkos::create_mirror_view(mean_z_four_thirds_);
  auto log_density_scale_h =
      Kokkos::create_mirror_view(mean_log_density_scale_);

  // The atomic-data layout: the ladder of charge z starts at offsets(z - 1)
  // and has z entries. The mean-ionization model reads the ladder of every
  // species with z > 0, so each such z must be in the file.
  const auto offsets_h = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), atomic_data_->offsets());
  const int max_charge = static_cast<int>(offsets_h.extent(0));

  for (std::size_t e = 0; e < detailed_h.extent(0); ++e) {
    detailed_h(e) = 0;
    const int z = charge_h(e);
    const int atomic_mass = z + neutron_h(e);
    athelas_requires(z >= 0 && atomic_mass > 0,
                     "Ionization species must have nonnegative Z and positive "
                     "A.");
    athelas_requires(z <= max_charge,
                     "Ionization species with Z=" + std::to_string(z) +
                         " is not in the atomic data file (it covers Z <= " +
                         std::to_string(max_charge) + ").");
    if (z == 0) {
      z_four_thirds_h(e) = 0.0;
      log_density_scale_h(e) = 0.0;
      continue;
    }

    z_four_thirds_h(e) = std::pow(static_cast<double>(z), 4.0 / 3.0);
    const double inv_atomic_mass = 1.0 / static_cast<double>(atomic_mass);
    log_density_scale_h(e) = std::log(inv_atomic_mass / static_cast<double>(z));
  }

  for (std::size_t selector = 0; selector < saha_charge_.size(); ++selector) {
    int matches = 0;
    for (std::size_t e = 0; e < detailed_h.extent(0); ++e) {
      const int atomic_mass = charge_h(e) + neutron_h(e);
      if (charge_h(e) == saha_charge_[selector] &&
          atomic_mass == saha_atomic_mass_[selector]) {
        detailed_h(e) = 1;
        ++matches;
      }
    }

    athelas_requires(
        matches == 1,
        "Each ionization.saha_species selector must match exactly one "
        "composition species. Selector (Z=" +
            std::to_string(saha_charge_[selector]) +
            ", A=" + std::to_string(saha_atomic_mass_[selector]) +
            ") matched " + std::to_string(matches) + ".");
  }

  // The Saha-factor scratch uses the same atomic-data layout.
  saha_factor_count_ = 0;
  for (const int z : saha_charge_) {
    athelas_requires(z >= 1 && z <= max_charge,
                     "ionization.saha_species: Z=" + std::to_string(z) +
                         " is not in the atomic data file.");
    saha_factor_count_ = std::max(saha_factor_count_, offsets_h(z - 1) + z);
  }

  Kokkos::deep_copy(detailed_species_, detailed_h);
  Kokkos::deep_copy(mean_z_four_thirds_, z_four_thirds_h);
  Kokkos::deep_copy(mean_log_density_scale_, log_density_scale_h);
}

[[nodiscard]] auto IonizationState::atomic_data() const noexcept
    -> AtomicData * {
  return atomic_data_.get();
}

[[nodiscard]] auto IonizationState::zbar() const noexcept
    -> AthelasArray3D<double> {
  return zbar_;
}

[[nodiscard]] auto IonizationState::free_ye() const noexcept
    -> AthelasArray2D<double> {
  return free_ye_;
}

[[nodiscard]] auto IonizationState::ybar() const noexcept
    -> AthelasArray2D<double> {
  return ybar_;
}

[[nodiscard]] auto IonizationState::e_ion_corr() const noexcept
    -> AthelasArray2D<double> {
  return e_ion_corr_;
}

[[nodiscard]] auto IonizationState::sigma1() const noexcept
    -> AthelasArray2D<double> {
  return sigma1_;
}

[[nodiscard]] auto IonizationState::sigma2() const noexcept
    -> AthelasArray2D<double> {
  return sigma2_;
}

[[nodiscard]] auto IonizationState::sigma3() const noexcept
    -> AthelasArray2D<double> {
  return sigma3_;
}

[[nodiscard]] auto IonizationState::detailed_species() const noexcept
    -> AthelasArray1D<int> {
  return detailed_species_;
}

[[nodiscard]] auto IonizationState::mean_z_four_thirds() const noexcept
    -> AthelasArray1D<double> {
  return mean_z_four_thirds_;
}

[[nodiscard]] auto IonizationState::mean_log_density_scale() const noexcept
    -> AthelasArray1D<double> {
  return mean_log_density_scale_;
}

[[nodiscard]] auto IonizationState::saha_factor_count() const noexcept -> int {
  return saha_factor_count_;
}

[[nodiscard]] auto IonizationState::temperature_failure() const noexcept
    -> AthelasArray1D<int> {
  return temperature_failure_;
}

[[nodiscard]] auto IonizationState::temperature_failure_values() const noexcept
    -> AthelasArray1D<double> {
  return temperature_failure_values_;
}

} // namespace athelas::atom
