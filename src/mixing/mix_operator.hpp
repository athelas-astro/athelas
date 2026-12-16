#pragma once
/**
 * @file mix_operator.hpp
 * --------------
 * @brief The discrete Duffell mixing operator of the mix package.
 *
 * Every mixed quantity f has the source S_f = (1 / mu) d/dr (A K df/dr) with
 * K = rho eta.
 * The operator discretizes it with SIPG (math/sipg.hpp):
 *
 *   M S_f = -A_K f,
 *
 * with M the mass matrix and A_K the symmetric SIPG stiffness matrix.
 * compute_coefficients evaluates K at the nodes and the face traces.
 *
 * The face coefficients are the arithmetic face average of math/sipg.hpp
 * (sipg::ArithmeticAverage): the average flux is the arithmetic mean of the
 * two sides, {K du/dr} = (K_L (du/dr)_L + K_R (du/dr)_R) / 2.
 *
 * For nq > 1 the penalty conductance is max(K_L / h_L, K_R / h_R). Each
 * side's trace term K_s (du/dr)_s / 2 needs a penalty of order K_s / h_s for
 * the operator to be coercive (A_K positive definite). At a contact the cell
 * widths and K both jump: a small cell with a large K borders a large cell
 * with a small K. There (K_L + K_R) / (h_L + h_R) is far below K_L / h_L, and
 * a penalty of that size gives A_K negative eigenvalues. With uniform K and h
 * the two conductances are equal. With nq = 1 the operator is the penalty
 * alone, and (K_L + K_R) / (h_L + h_R) is the exact two-point flux.
 *
 * The physical faces have no mixing flux (homogeneous Neumann closure).
 */

#include <vector>

#include "basic_types.hpp"
#include "interface/state.hpp"
#include "kokkos_types.hpp"
#include "mixing/mix_model.hpp"
#include "pgen/problem_in.hpp"

namespace athelas::mixing {

/// Field indices that the sound speed of the model reads: the derived sound
/// speed and density, and with radiation the evolved radiation
/// energy and flux.
struct SoundSpeedIndices {
  bool enabled = false;
  int cs = -1;
  int rho = -1;
  int er = -1;
  int fr = -1;
};

/// Mixed indices of the variables that have their own treatment, -1 when
/// absent. A mixed index is a position in the list of mixed variables
/// (MixOperator::mixed_vars), not an index of the evolved field.
struct MixVarIndices {
  int velocity = -1; // deviatoric stress (fluid_rates)
  int energy = -1; // internal energy diffusion and the work of the stress
  int radiation = -1; // coefficient set 1, K_rad = w K
  int kappa = -1; // growth and decay source (add_kappa_source)
};

class MixOperator {
 public:
  explicit MixOperator(const ProblemIn *pin);
  MixOperator() = default;

  /// Fill K at the nodes and the face traces, the SIPG face coefficients and
  /// the cell metric from the stage state.
  void compute_coefficients(const StageData &stage_data) const;

  /// delta(stage, i, q, k) = S_f of the mixed variable with mixed index k
  /// (M^-1 times the SIPG residual).
  void diffusion_rates(const StageData &stage_data,
                       AthelasArray4D<double> delta, int stage) const;

  /// delta(stage, i, q, index) += the kappa growth and decay source. Writes
  /// the "mix" diagnostics (eta, growth rate, specific turbulent kinetic
  /// energy) when that field exists.
  void add_kappa_source(const StageData &stage_data,
                        AthelasArray4D<double> delta, int stage,
                        int index) const;

  /// The largest nodal kappa source rate B Gamma + D c_s / l.
  [[nodiscard]] auto max_source_rate(const StageData &stage_data) const
      -> double;

  /// An upper bound on the largest eigenvalue of the mixing operator M^-1 A
  /// at the current state: the largest Gershgorin row sum
  /// (sipg::gershgorin_row_sum), times (r_face / r_node)^2 for the
  /// deviatoric operator in spherical geometry. Zero without mixing.
  [[nodiscard]] auto max_diffusion_rate(const StageData &stage_data) const
      -> double;

  /// @name Operators on nodal fields
  /// The mass-weighted rates m_q S_q at the interior nodes.
  /// @{
  /// Scalar mixing with coefficient set `kset`: -a_K(f, phi_q).
  void scalar_rates(const StageData &stage_data, AthelasArray2D<double> f,
                    int kset, AthelasArray2D<double> out) const;

  /// Momentum mixing by the deviatoric stress (mix_model.hpp):
  /// m_q (1 / rho r^3) d/dr (r^3 sigma), sigma = K D, D = r d(v/r)/dr.
  void velocity_rates(const StageData &stage_data, AthelasArray2D<double> v,
                      AthelasArray2D<double> out) const;

  /// The work term of the energy mixing for the flux a sigma(b):
  /// m_q (1 / rho r^2) d/dr (r^2 a sigma(b)). The face stress is the one of
  /// velocity_rates (the same numerical flux), so the energy and the momentum
  /// see one stress.
  void work_rates(const StageData &stage_data, AthelasArray2D<double> a,
                  AthelasArray2D<double> b, AthelasArray2D<double> out) const;
  /// @}

  [[nodiscard]] auto n_mixed() const noexcept -> int {
    return static_cast<int>(mixed_vars_host_.size());
  }

  /// Evolved-variable indices of the mixed variables, by mixed index.
  [[nodiscard]] auto mixed_vars() const noexcept -> AthelasArray1D<int> {
    return mixed_vars_;
  }

  [[nodiscard]] auto var_indices() const noexcept -> const MixVarIndices & {
    return var_indices_;
  }

 private:
  [[nodiscard]] auto sound_speed_indices(const StageData &stage_data) const
      -> SoundSpeedIndices;

  // The face jump [[u]] and the average flux {K du/dr} of u = f / r
  // (deviatoric, spherical) or u = f, with coefficient set `kset`, into
  // field_jump_ and field_avg_. Zero at the physical faces.
  void face_traces(const StageData &stage_data, AthelasArray2D<double> f,
                   int kset, bool deviatoric) const;

  // The SIPG rates of f with set `kset`: face_traces, then the volume and
  // face terms.
  void sipg_rates(const StageData &stage_data, AthelasArray2D<double> f,
                  int kset, bool deviatoric, AthelasArray2D<double> out) const;

  // sigma(b) at the nodes and the numerical face stress.
  void stress(const StageData &stage_data, AthelasArray2D<double> b) const;

  // The momentum and energy mixing rates of the stage state into delta.
  void fluid_rates(const StageData &stage_data, AthelasArray4D<double> delta,
                   int stage) const;

  MixConstants constants_{};
  double penalty_ = 1.0;
  double length_scale_ = 0.0; // > 0: fixed length; 0: use the radius

  // The mixed variables, in the order of the evolved layout: mixed index k is
  // the evolved variable mixed_vars_(k). delta(stage, i, q, k) and
  // coefficient_set_(k) use the mixed index.
  std::vector<int> mixed_vars_host_;
  AthelasArray1D<int> mixed_vars_;
  MixVarIndices var_indices_;
  int stress_set_ = 1; // coefficient set of the stress (f K)

  // SIPG scratch (see math/sipg.hpp for the notation). The leading index is
  // the coefficient set: 0 is K = rho eta; 1 (with radiation) is
  // K_rad = w rho eta for the specific radiation energy; the last is the
  // stress coefficient f K (realizable_stress_factor). compute_coefficients
  // fills these arrays from the stage state; the rate functions only read
  // them.
  //
  // Coefficient set of each mixed variable: 1 for the specific radiation
  // energy, else 0.
  AthelasArray1D<int> coefficient_set_;
  // K of each set at the nodes: (set, cell, node).
  AthelasArray3D<double> k_node_;
  // K of each set at the two face traces of a cell: (set, cell, 0 left /
  // 1 right). The face coefficients wk_l_, wk_r_ and pen_ come from these.
  AthelasArray3D<double> k_face_;
  // 1 / (dr/deta) of each cell at the face traces (0, nq + 1) and the nodes
  // (1..nq): (cell, point).
  AthelasArray2D<double> inv_jacobian_;
  // Face coefficients of each set, (set, face), with face i between cells
  // i - 1 and i: the weights of the left and right gradients in the average
  // flux {K du/dr} = wk_l du_l/dr + wk_r du_r/dr, and the penalty
  // coefficient. Zero at the physical faces.
  AthelasArray2D<double> wk_l_;
  AthelasArray2D<double> wk_r_;
  AthelasArray2D<double> pen_;

  // diffusion_rates: the face jump [[f]] and the average flux {K df/dr} of
  // every scalar mixed variable at once (all but the velocity and the
  // energy), (face, mixed index).
  AthelasArray2D<double> jump_;
  AthelasArray2D<double> avg_;

  // add_kappa_source: ln(rho) and the pressure P_gas + w P_rad at the nodes,
  // (cell, node), the inputs of growth_rate.
  AthelasArray2D<double> ln_rho_node_;
  AthelasArray2D<double> p_node_;
  // kappa_source_rate at the nodes, (cell, node), of the last
  // add_kappa_source; max_source_rate reads it for the time step.
  AthelasArray2D<double> source_rate_;
  // The realizability factor f at the nodes, (cell, node), from
  // compute_coefficients; written to the "mix" output field only.
  AthelasArray2D<double> stress_factor_;
  // source_rate_ holds the rates of a stage; before the first stage
  // max_source_rate fills it from the current state (into source_scratch_).
  mutable bool source_rate_ready_ = false;
  AthelasArray4D<double> source_scratch_;

  // Scratch of the operators on one nodal field (Operators on nodal fields).
  // face_traces: the face jump [[u]] and the average flux {K du/dr} of one
  // field, (face); sipg_rates and stress read them.
  AthelasArray1D<double> field_jump_;
  AthelasArray1D<double> field_avg_;
  // stress: sigma(b) at the nodes, (cell, node), and the numerical face
  // stress, (face); work_rates reads them.
  AthelasArray2D<double> sigma_node_;
  AthelasArray1D<double> sigma_face_;
  // fluid_rates, all (cell, node): the velocity, the specific internal
  // energy e = E - v^2 / 2, the SIPG rates (first of v, then of e), and the
  // work rates of the stress.
  AthelasArray2D<double> velocity_;
  AthelasArray2D<double> internal_energy_;
  AthelasArray2D<double> rates_;
  AthelasArray2D<double> work_;

  // Radiation (only with physics.radiation): the specific radiation energy is
  // mixed with coefficient set 1.
  bool radiation_ = false;
};

} // namespace athelas::mixing
