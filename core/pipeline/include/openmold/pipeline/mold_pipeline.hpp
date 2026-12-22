#pragma once

#include <openmold/common/types.hpp>
#include <openmold/cooling/bem_solver.hpp>
#include <openmold/cooling/cht_solver.hpp>
#include <openmold/cooling/multi_cycle.hpp>
#include <openmold/cooling/pipe_network.hpp>
#include <openmold/fem/elements.hpp>
#include <openmold/fem/viscoelastic.hpp>
#include <openmold/fem/warpage_solver.hpp>
#include <openmold/fibers/micromechanics.hpp>
#include <openmold/fibers/orientation_solver.hpp>
#include <openmold/fvm/fill_pack_solver.hpp>
#include <openmold/io/vtk_xdmf_writer.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/mesh.hpp>
#include <openmold/process/controller.hpp>
#include <openmold/runners/runner_solver.hpp>
#include <openmold/specialty/kinetics.hpp>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace openmold::pipeline {

/// Mold cooling engine selection for the multi-cycle thermal convergence loop.
enum class CoolingEngineMode : uint8_t {
  None = 0,  ///< Single-pass isothermal/fixed mold wall temperature (no multi-cycle loop)
  CHT = 1,   ///< 3D FVM Conjugate Heat Transfer + 1D PipeNetwork + AA(2) MultiCycleController
  BEM = 2,   ///< Accelerated H-Matrix 3D Laplace BEM + 1D PipeNetwork + AA(2) MultiCycleController
};

/// Optional post-fill / in-mold reaction or phase-change kinetics coupling.
enum class KineticsMode : uint8_t {
  None = 0,                     ///< Amorphous polymer (Tait pvT + thermal CTE only)
  SemiCrystallineNakamura = 1,  ///< Nakamura + Hoffman-Lauritzen + FIC crystallization kinetics
  ThermosetKamalSourour = 2,    ///< Kamal-Sourour autocatalytic thermoset cure kinetics
};

/// Dual-fidelity structural warpage formulation.
enum class WarpageFidelity : uint8_t {
  ModeA_LinearThermoElastic = 0,    ///< Fast locking-free linear anisotropic thermo-elastic FEM
  ModeB_ViscoelasticNonlinear = 1,  ///< O(1) Prony in-mold residual stress + Total Lagrangian nonlinear FEM
};

/**
 * Micromechanical homogenizer wrapper coupling 3D fiber orientation tensors A
 * to per-cell 6x6 anisotropic stiffness C_eff and 6-component Voigt CTE alpha_eff
 * via Benveniste Mori-Tanaka (Eshelby) + IBOF closure + Advani-Tucker / Camacho-Tucker averaging.
 */
class MoriTanakaHomogenizer {
 public:
  MoriTanakaHomogenizer(
      const fibers::MatrixProperties& matrix_props,
      const fibers::FiberProperties& fiber_props,
      fibers::ClosureModel closure = fibers::ClosureModel::IBOF);

  /// Homogenize a single 2nd-order orientation tensor A -> (C_eff, alpha_eff).
  fibers::EffectiveProperties homogenize_cell(const fibers::SymTensor2& A) const;

  /// Homogenize a complete 3D FVM FiberFieldState 1-to-1 onto mesh cells.
  std::vector<fibers::EffectiveProperties> homogenize_field(
      const fibers::FiberFieldState& field,
      bool use_local_length = false,
      Real fiber_diameter = 1.3e-5) const;

  /// Convert openmold::fibers::StiffnessMatrix6x6 to openmold::fem::Mat66 (row-major Voigt).
  static fem::Mat66 to_fem_stiffness(const fibers::StiffnessMatrix6x6& C);

  /// Convert openmold::fibers::CTEVector6 and temperature change dT to engineering strain Vec6.
  static fem::Vec6 to_fem_thermal_strain(const fibers::CTEVector6& alpha, Real dT);

  const fibers::UnidirectionalProperties& unidirectional() const noexcept { return ud_; }

 private:
  fibers::MatrixProperties mat_;
  fibers::FiberProperties fib_;
  fibers::ClosureModel closure_;
  fibers::UnidirectionalProperties ud_;
};

/// Configuration for optional 1D branching runner network coupled to 3D cavity gate BCs.
struct RunnerCouplingConfig {
  bool enabled{false};
  runners::RunnerNetwork network;
  runners::RunnerSolverConfig solver_config;
  /// Prescribed nozzle volumetric flow rate [m^3/s]; if <= 0, inferred from gate area * ram velocity.
  Real inlet_vol_flow_m3s{0.0};
  /// Packing holding pressure applied at sprue entry for transient gate freeze-off tracking [Pa].
  Real packing_pressure_Pa{4.0e7};
  /// Time step [s] for transient gate freeze-off integration during packing/cooling.
  Real gate_freeze_dt_s{0.25};
  /// Maximum packing/cooling horizon [s] for gate freeze-off detection.
  Real max_packing_freeze_time_s{12.0};
};

/// Configuration for multi-cycle mold cooling loop (PipeNetwork + CHT/BEM + AA(2)).
struct CoolingCouplingConfig {
  CoolingEngineMode mode{CoolingEngineMode::None};
  cooling::CoolantProperties coolant{cooling::CoolantProperties::water(313.15)};
  cooling::PipeNetwork pipe_network;  ///< If empty, auto-generates a 10 mm turbulent cooling line.
  cooling::PipeNetworkOptions pipe_opts;
  cooling::ThermalMaterial mold_material{cooling::ThermalMaterial::p20_steel()};
  cooling::CHTOptions cht_opts;
  cooling::BEMOptions bem_opts;
  cooling::MultiCycleOptions multi_cycle_opts;  ///< Defaults to AA(2), tol_linf = 0.5 K.

  Real mold_wall_thickness_m{0.025};     ///< Steel distance from cavity wall to cooling channel plane [m]
  Real mold_open_time_s{4.0};            ///< Mold-open ejection/reset phase duration [s]
  Real ambient_temp_K{298.15};           ///< Shop ambient air temperature [K]
  Real ambient_htc_W_m2K{18.0};          ///< Natural convection HTC on exterior mold faces [W/(m^2*K)]
  Real wall_contact_htc_W_m2K{3500.0};   ///< Cavity polymer-mold interfacial HTC [W/(m^2*K)]
  Real top_coolant_temp_offset_K{0.0};   ///< Optional cavity-side (+z) coolant temp offset [K]
  Real bottom_coolant_temp_offset_K{0.0};///< Optional core-side (-z) coolant temp offset [K]
  Real coolant_flow_rate_m3s{1.0e-4};    ///< Default cooling circuit flow rate (6 L/min) if auto-built
  Real cooling_channel_diameter_m{0.010};///< Default drilled cooling line diameter [m]
  std::vector<std::string> wall_patch_names{"z_min", "z_max", "y_min", "y_max"};
};

/// Configuration for 3D fiber orientation transport and Mori-Tanaka micromechanics.
struct FiberCouplingConfig {
  bool enabled{false};
  fibers::OrientationParams orientation_params;
  fibers::MatrixProperties matrix_props;
  fibers::FiberProperties fiber_props;
  fibers::SymTensor2 inlet_A{fibers::SymTensor2::isotropic()};
  /// Advection integration window [s]; if <= 0, uses max(fill_time_s, 0.25).
  Real advection_time_s{-1.0};
  int min_advection_steps{20};
  int max_advection_steps{120};
  Real cfl{0.45};
  bool use_local_fiber_length{false};
};

/// Configuration for semi-crystalline Nakamura+FIC or thermoset Kamal-Sourour kinetics.
struct KineticsCouplingConfig {
  KineticsMode mode{KineticsMode::None};
  specialty::NakamuraFICParams nakamura_params{specialty::make_benchmark_pa66_cryst()};
  specialty::CrystallizationStepOptions cryst_opts;
  specialty::KamalSourourParams kamal_params{specialty::make_benchmark_epoxy_cure()};
  specialty::CureStepOptions cure_opts;
  Real hold_cool_time_s{12.0};  ///< Post-fill cooling / curing duration [s]
  int num_steps{40};            ///< Number of kinetics integration substeps
};

/// Configuration for dual-fidelity 3D FEM structural warpage & eigenvalue buckling.
struct WarpageCouplingConfig {
  bool enabled{true};
  WarpageFidelity fidelity{WarpageFidelity::ModeA_LinearThermoElastic};
  fem::WarpageSolverOptions linear_opts;
  fem::NonlinearSolverOptions nonlinear_opts;
  fem::BucklingOptions buckling_opts;
  bool compute_buckling{false};

  /// Generalized Maxwell Prony viscoelastic model for Mode B.
  /// If branches is empty in Mode B, a physically calibrated 4-branch polymer Prony spectrum is generated.
  fem::PronyModel prony_model;
  fem::InMoldStressConfig in_mold_cfg;
  int in_mold_steps{16};

  Real T_ambient_K{298.15};        ///< Post-ejection room temperature [K]
  Real T_eject_K{-1.0};            ///< Ejection temperature [K]; <= 0 uses material.T_eject
  Real matrix_E_Pa{2.4e9};         ///< Isotropic Young's modulus when fibers & crystallinity are disabled
  Real matrix_nu{0.39};            ///< Isotropic Poisson's ratio
  Real matrix_cte_1_K{8.5e-5};     ///< Isotropic linear CTE [1/K]
  /// Blend weight [0, 1] for compressible Tait pvT volumetric shrinkage contribution alongside CTE strain.
  Real pvt_shrinkage_weight{0.35};

  std::vector<fem::DirichletBC> dirichlet_bcs;
  std::vector<fem::PatchDirichletBC> patch_bcs;
  std::vector<fem::NodalForce> nodal_forces;
  std::vector<fem::PatchTraction> patch_tractions;
};

/// Optional output artifact paths written automatically at the end of MoldSimulationPipeline::run().
struct OutputConfig {
  std::string json_summary_path;
  std::string vtu_path;
  std::string xdmf_prefix;
  std::string telemetry_csv_path;
};

/// Master configuration for a unified end-to-end F+P+C+W OpenMold simulation.
struct PipelineConfig {
  std::string case_name{"openmold_coupled_case"};
  materials::PolymerMaterial material{materials::make_generic_abs()};
  process::ProcessRecipe recipe;
  fvm::FillPackConfig fvm_config;

  /// Optional explicit FVM patch boundary conditions; if empty, auto-maps
  /// x_min -> Inlet, x_max -> Vent, all remaining patches -> Wall.
  std::vector<std::pair<std::string, fvm::PatchBC>> patch_bcs;

  /// Optional cavity pressure transducer cell index (< 0 selects cell closest to gate centroid).
  Index cavity_pressure_sensor_cell{-1};

  RunnerCouplingConfig runner;
  CoolingCouplingConfig cooling;
  FiberCouplingConfig fibers;
  KineticsCouplingConfig kinetics;
  WarpageCouplingConfig warpage;
  OutputConfig output;
};

/// Comprehensive structured report returned by MoldSimulationPipeline::run().
struct PipelineReport {
  std::string case_name;

  // --- Convergence status ---
  bool converged{false};
  bool runner_converged{true};
  bool cooling_converged{true};
  bool fill_pack_converged{false};
  bool warpage_converged{true};
  bool buckling_converged{false};

  // --- Stage 1: Runner & Gate Coupling ---
  bool runner_enabled{false};
  Real runner_pressure_drop_Pa{0.0};
  Real gate_bulk_temp_K{0.0};
  Real gate_freeze_time_s{-1.0};
  std::vector<runners::GateCouplingState> gate_states;

  // --- Stage 2: Multi-Cycle Mold Cooling ---
  CoolingEngineMode cooling_mode{CoolingEngineMode::None};
  int multi_cycle_iterations{1};
  Real final_mold_temp_residual_K{0.0};
  Real mean_mold_wall_temp_K{0.0};
  Real min_mold_wall_temp_K{0.0};
  Real max_mold_wall_temp_K{0.0};
  Real mold_temp_delta_K{0.0};
  Real coolant_total_heat_removed_W{0.0};
  Real coolant_pressure_drop_Pa{0.0};
  Real coolant_reynolds{0.0};
  std::vector<cooling::CycleDiagnostics> cycle_history;
  std::vector<std::string> cooled_wall_patches;
  std::vector<Real> converged_wall_temps_K;
  std::vector<Real> converged_wall_flux_W_m2;

  // --- Stage 2b: 3D FVM Fill + Pack ---
  Real fill_time_s{0.0};
  Real vp_switchover_time_s{-1.0};
  std::string vp_switchover_reason{"None"};
  Real total_cycle_time_s{0.0};
  Real fill_fraction{0.0};
  Real peak_injection_pressure_Pa{0.0};
  Real avg_cavity_pressure_Pa{0.0};
  Real max_clamp_force_N{0.0};
  Real frozen_fraction{0.0};
  Real volumetric_shrinkage_pct{0.0};
  Real mass_conservation_rel_error{0.0};
  Index num_weld_cells{0};
  Index num_air_trap_cells{0};
  fvm::FillPackResult fill_result;
  std::vector<process::TelemetrySnapshot> telemetry;
  std::vector<Real> cavity_pressure_t_s;
  std::vector<Real> cavity_pressure_Pa;

  // --- Stage 3: Fibers & Kinetics ---
  bool fibers_enabled{false};
  Real mean_fiber_Axx{1.0 / 3.0};
  Real mean_fiber_Ayy{1.0 / 3.0};
  Real mean_fiber_Azz{1.0 / 3.0};
  KineticsMode kinetics_mode{KineticsMode::None};
  Real mean_crystallinity{0.0};
  Real max_crystallinity{0.0};
  Real mean_cure_conversion{0.0};
  Real gelled_fraction{0.0};

  // --- Stage 4: Dual-Fidelity Warpage & Buckling ---
  bool warpage_enabled{true};
  WarpageFidelity warpage_fidelity{WarpageFidelity::ModeA_LinearThermoElastic};
  Real max_warpage_x_m{0.0};
  Real max_warpage_y_m{0.0};
  Real max_warpage_z_m{0.0};
  Real max_warpage_total_m{0.0};
  Real rms_warpage_x_m{0.0};
  Real rms_warpage_y_m{0.0};
  Real rms_warpage_z_m{0.0};
  Real rms_warpage_total_m{0.0};
  Real max_von_mises_Pa{0.0};
  Real buckling_safety_factor{-1.0};
  fem::WarpageResult warpage_result;
  fem::BucklingResult buckling_result;

  // --- Per-Cell Coupled Field Snapshots (size == mesh.num_cells()) ---
  std::vector<Real> cell_T_end;
  std::vector<Real> cell_p_end;
  std::vector<Real> cell_phi_end;
  std::vector<Real> cell_fill_time;
  std::vector<Real> cell_frozen;
  std::vector<Real> cell_weld_angle;
  std::vector<Real> cell_air_trap;
  std::vector<Real> cell_A11;
  std::vector<Real> cell_A22;
  std::vector<Real> cell_A33;
  std::vector<Real> cell_crystallinity;
  std::vector<Real> cell_cure_alpha;
  std::vector<Real> cell_warp_x;
  std::vector<Real> cell_warp_y;
  std::vector<Real> cell_warp_z;
  std::vector<Real> cell_warp_mag;

  /// Export structured JSON summary report (compatible with commercial_parity_harness.py).
  void export_json(const std::string& filepath) const;

  /// Export all coupled 3D cell fields to VTK XML UnstructuredGrid (.vtu).
  void export_vtu(const std::string& filepath, const mesh::HybridMesh& mesh) const;

  /// Export all coupled 3D cell fields to XDMF + raw binary (.xdmf + .bin).
  void export_xdmf(const std::string& prefix_path, const mesh::HybridMesh& mesh) const;

  /// Export time-series process telemetry & cavity pressure curve to CSV.
  void export_telemetry_csv(const std::string& filepath) const;

  /// Human-readable engineering summary table.
  std::string summary_string() const;
};

/**
 * Unified End-to-End Coupled Industrial Injection Molding Orchestrator (F+P+C+W).
 *
 * Executes every physics stage on a single shared openmold::mesh::HybridMesh with
 * zero geometric projection loss:
 *   1. Optional 1D RunnerNetwork coupled to 3D cavity gate boundary condition (GateCouplingState).
 *   2. Multi-cycle thermal convergence loop (MultiCycleController with Pollock-Rebholz AA(2)):
 *        PipeNetwork + CHTSolver (or H-Matrix BEMSolver) <-> 3D FVM FillPackSolver.
 *   3. Coupled post-fill physics:
 *        3D FiberOrientationSolver + MoriTanakaHomogenizer -> per-cell (C_eff, alpha_eff)
 *        and optional Nakamura+FIC semi-crystalline or Kamal-Sourour thermoset kinetics.
 *   4. Dual-fidelity structural warpage (WarpageSolver):
 *        Mode A (linear anisotropic thermo-elastic) or Mode B (O(1) Prony viscoelastic
 *        in-mold residual stress + Total Lagrangian nonlinear springback + eigenvalue buckling).
 *   5. Structured PipelineReport + VTU / XDMF / CSV / JSON export.
 */
class MoldSimulationPipeline {
 public:
  MoldSimulationPipeline(const mesh::HybridMesh& mesh, PipelineConfig config);

  /// Execute the complete coupled F+P+C+W simulation pipeline.
  PipelineReport run();

  const mesh::HybridMesh& mesh() const noexcept { return mesh_; }
  const PipelineConfig& config() const noexcept { return config_; }
  PipelineConfig& config() noexcept { return config_; }

 private:
  /// Resolve FVM boundary conditions for every patch on mesh_.
  std::vector<fvm::PatchBC> resolve_fvm_patch_bcs() const;

  /// Compute total inlet patch area and geometric bounding box of the cavity mesh.
  void compute_cavity_geometry(
      const std::vector<fvm::PatchBC>& bcs,
      Vec3& bbox_min,
      Vec3& bbox_max,
      Real& inlet_area,
      Vec3& inlet_centroid) const;

  /// Build default turbulent PipeNetwork when CoolingEngineMode != None and pipe_network is empty.
  cooling::PipeNetwork build_default_pipe_network(const Vec3& bbox_min, const Vec3& bbox_max) const;

  /// Build default 4-branch Prony viscoelastic spectrum calibrated around T_g when none provided.
  fem::PronyModel build_default_prony_model(const fem::Mat66& C_ref) const;

  const mesh::HybridMesh& mesh_;
  PipelineConfig config_;
};

}  // namespace openmold::pipeline
