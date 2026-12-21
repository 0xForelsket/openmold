#pragma once

#include <openmold/common/types.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/mesh.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace openmold::specialty {

/// Engineering Voigt 6-component vector {xx, yy, zz, yz, xz, xy} matching openmold::fem::Vec6.
using VoigtVec6 = std::array<Real, 6>;
/// Symmetric 6x6 row-major stiffness matrix matching openmold::fem::Mat66.
using VoigtMat66 = std::array<Real, 36>;

/// Construct 6x6 isotropic linear elastic stiffness matrix C(E, nu) in Voigt ordering.
VoigtMat66 make_isotropic_stiffness_voigt(Real E, Real nu);

enum class DomainRole : uint8_t {
  Insert = 0,       ///< Pre-placed solid metal/ceramic/plastic insert (never injected, never remelts)
  PolymerShot = 1,  ///< Injected polymer shot (ordered by injection_order = 1, 2, ..., K)
};

enum class InterfaceBondModel : uint8_t {
  Tied = 0,             ///< Conformal tied interface in composite warpage FEM
  CohesivePenalty = 1,  ///< Scale interface-adjacent compliance by interfacial bonding index
};

/// Mechanical & shrinkage parameters for one multi-shot domain (insert or polymer shot).
struct DomainMechanicalProps {
  Real E{2.5e9};                 ///< Young's modulus [Pa]
  Real nu{0.38};                 ///< Poisson's ratio [-]
  Real cte{7.5e-5};              ///< Linear coefficient of thermal expansion [1/K]
  Real cure_shrinkage_vol{0.0};  ///< Additional volumetric cure shrinkage strain (<= 0) [-]
  Real cryst_shrinkage_vol{0.0}; ///< Additional volumetric crystallization shrinkage (<= 0) [-]
  Real residual_stress_constraint{0.65}; ///< Effective in-mold biaxial constraint factor in [0, 1]
};

/// Specification of a single domain in an ordered multi-shot / insert molding sequence.
struct ShotDomainSpec {
  int32_t domain_id{0};
  std::string name;
  DomainRole role{DomainRole::PolymerShot};
  int32_t injection_order{1};  ///< 0 for pre-placed inserts; 1, 2, ..., K for ordered shots

  materials::PolymerMaterial material;
  // Direct thermal properties used when role == DomainRole::Insert (or if override_thermal is true)
  bool override_thermal{false};
  Real rho_const{7800.0};   ///< Density [kg/m^3]
  Real cp_const{460.0};     ///< Specific heat [J/(kg*K)]
  Real k_const{28.0};       ///< Thermal conductivity [W/(m*K)]

  DomainMechanicalProps mechanics;

  Real T_init{513.15};           ///< Preheat temp (insert) or melt injection temp (shot) [K]
  Real T_melt_remelt{453.15};    ///< Substrate remelt threshold T_melt for subsequent overmolding [K]
  Real T_no_flow{413.15};        ///< Freeze-off / stress-locking temperature [K]
  Real T_mold_wall{333.15};      ///< Mold steel wall temperature during this shot's cycle [K]
  Real h_mold_wall{2500.0};      ///< Mold cavity wall heat transfer coefficient [W/(m^2*K)]

  Real t_fill_pack{4.0};         ///< Active fill + pack + in-mold cooling duration for this shot [s]
  Real t_transfer_after{5.0};    ///< Mold-rotation / transfer time after this shot before next shot [s]
  Real h_transfer_ambient{18.0}; ///< Air convection coeff on exposed faces during transfer [W/(m^2*K)]
  Real T_ambient{298.15};        ///< Ambient / ejection room temperature [K]

  Real interface_contact_resistance{0.0};  ///< Thermal contact resistance R_c [m^2*K/W]
  // Reptation thermal-healing parameters for interfacial bonding index B_int in [0, 1]
  Real tau_reptation_ref{0.5};   ///< Reptation welding time at T_melt_remelt [s]
  Real E_reptation{5.0e4};       ///< Reptation Arrhenius activation energy [J/mol]
};

/// Metadata describing an inter-domain interface face on HybridMesh.
struct InterDomainInterfaceFace {
  Index face_id{0};
  Index owner_cell{0};
  Index neighbor_cell{0};
  int32_t owner_domain{0};
  int32_t neighbor_domain{0};
  Real area{0.0};
  Vec3 centroid{};
  Vec3 normal{};  ///< Unit normal from owner -> neighbor
};

/// Remelt-depth and interfacial bonding diagnostics for one (substrate -> overmold) pair.
struct InterfacialRemeltMetrics {
  int32_t substrate_domain_id{0};
  int32_t overmold_domain_id{0};
  Index interface_face_count{0};
  Real interface_area_m2{0.0};

  Index remelted_cell_count{0};
  Real remelted_volume_m3{0.0};
  Real volume_avg_remelt_depth_m{0.0};    ///< V_remelted / A_interface [m]
  Real isotherm_remelt_depth_m{0.0};      ///< Sub-cell interpolated depth to T_max = T_melt [m]
  Real max_remelt_depth_m{0.0};           ///< Maximum distance of any remelted cell centroid [m]
  Real peak_interface_T_K{0.0};           ///< Maximum substrate temperature reached at interface [K]
  Real remelted_interface_fraction{0.0};  ///< Fraction of interface area exceeding T_melt in [0, 1]
  Real bonding_index{0.0};                ///< Wool-O'Connor reptation bonding index in [0, 1]
};

/// Snapshot of a completed stage (e.g., end of Shot 1 fill/pack, end of transfer, end of Shot 2).
struct MultiShotStageSummary {
  std::string stage_name;
  int32_t active_shot_order{0};
  Real duration_s{0.0};
  Real elapsed_time_s{0.0};
  Real min_active_T_K{0.0};
  Real max_active_T_K{0.0};
  Real mean_active_T_K{0.0};
  int total_linear_iters{0};
};

/// Combined multi-material residual stress & stiffness inheritance ready for openmold::fem::WarpageProblem.
struct MultiShotWarpageInput {
  /// Per-cell 6x6 stiffness matrix C_eff (matches fem::WarpageProblem::cell_C).
  std::vector<VoigtMat66> cell_C;
  /// Per-cell 6-component thermal + cure + crystallization strain (matches fem::WarpageProblem::cell_eps0).
  std::vector<VoigtVec6> cell_eps0;
  /// Per-cell inherited frozen-in residual stress sigma_0 [Pa] (matches fem::WarpageProblem::cell_sigma0).
  std::vector<VoigtVec6> cell_sigma0;

  /// Auxiliary per-cell diagnostic inheritance fields.
  std::vector<int32_t> cell_domain_id;
  std::vector<Real> cell_T_final;
  std::vector<Real> cell_T_max;
  std::vector<Real> cell_T_freeze;
  std::vector<uint8_t> cell_remelted;
  std::vector<Real> cell_remelt_time;
};

struct MultiShotSolverOptions {
  Real dt_fill_pack{0.1};        ///< Implicit CHT timestep during fill/pack/in-mold cooling [s]
  Real dt_transfer{0.25};        ///< Implicit CHT timestep during mold rotation / transfer [s]
  Real pcg_rel_tol{1e-10};       ///< PCG linear solver tolerance for implicit CHT
  int pcg_max_iters{800};        ///< Max PCG iterations per timestep
  bool use_amg_preconditioner{false};  ///< Use AnisotropicAMG (for huge meshes) vs L1-Jacobi
  InterfaceBondModel bond_model{InterfaceBondModel::Tied};
  Real cohesive_min_stiffness_ratio{0.2};  ///< Min stiffness factor for CohesivePenalty when B_int=0
  Real T_final_ambient{298.15};  ///< Post-ejection room temperature for warpage strain [K]
};

struct MultiShotResult {
  bool converged{false};
  Real total_cycle_time_s{0.0};
  std::vector<MultiShotStageSummary> stages;
  std::vector<InterfacialRemeltMetrics> interface_metrics;
  MultiShotWarpageInput warpage_input;
};

/**
 * Multi-Shot / Overmolding & Insert Molding Orchestrator on HybridMesh.
 *
 * Manages ordered multi-domain regions {insert, shot_1, shot_2, ..., shot_K}:
 *  - Implicit 3D FVM Conjugate Heat Transfer (CHT) across active domains with harmonic-weighted
 *    interface conductances and optional thermal contact resistance R_c.
 *  - Transfer/mold-rotation cooling of Shot k-1 between stations (ambient convection on
 *    newly exposed interface surfaces prior to Shot k injection).
 *  - Live CHT heating of solidified substrate by molten Shot k, automatic remelt-depth
 *    tracking (T_sub > T_melt_k-1), Wool-O'Connor reptation bonding index, and residual-stress
 *    relaxation in remelted cells with full multi-material inheritance to core/fem warpage.
 */
class MultiShotOrchestrator {
 public:
  MultiShotOrchestrator(
      const mesh::HybridMesh& mesh,
      std::vector<int32_t> cell_domain_ids,
      std::vector<ShotDomainSpec> domains);

  /// Run the complete ordered sequence: Inserts -> Shot 1 -> Transfer 1 -> Shot 2 -> ... -> Shot K.
  MultiShotResult run(const MultiShotSolverOptions& opts = {}) const;

  /// Access automatically detected inter-domain interface faces.
  const std::vector<InterDomainInterfaceFace>& interface_faces() const { return interface_faces_; }

  /// Access per-cell domain IDs.
  const std::vector<int32_t>& cell_domain_ids() const { return cell_domain_id_; }

 private:
  const mesh::HybridMesh& mesh_;
  std::vector<int32_t> cell_domain_id_;
  std::vector<ShotDomainSpec> domains_;
  std::vector<InterDomainInterfaceFace> interface_faces_;

  const ShotDomainSpec* find_domain(int32_t domain_id) const;
  int domain_index(int32_t domain_id) const;
};

}  // namespace openmold::specialty
