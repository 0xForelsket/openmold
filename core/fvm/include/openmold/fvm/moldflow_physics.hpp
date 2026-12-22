#pragma once

#include <openmold/common/types.hpp>
#include <openmold/fvm/fields.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/mesh.hpp>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace openmold::fvm {

// ============================================================================
// 1. Bagley / Cogswell Viscoelastic Gate Entrance Pressure Loss
// ============================================================================

/// Formulation for viscoelastic contraction entrance pressure drop.
enum class BagleyModelType : uint8_t {
  /// Moldflow empirical Bagley junction-loss law: dp_ent = c1 * tau_w^c2
  BagleyPowerLaw = 0,
  /// Cogswell (1972) convergent-flow extensional viscosity contraction model
  Cogswell = 1,
  /// Envelope (maximum of Bagley power-law and Cogswell convergent-flow)
  EnvelopeMax = 2,
};

/// Configuration for abrupt runner->gate or gate->cavity contraction losses.
struct BagleyJunctionConfig {
  BagleyModelType model{BagleyModelType::Cogswell};

  // Moldflow Bagley junction-loss coefficients: dp_ent = c1 * tau_w^c2 (SI: Pa)
  Real c1{0.02};
  Real c2{1.35};

  // Contraction geometry (SI meters): upstream runner/reservoir -> downstream gate/orifice
  Real upstream_diameter{0.006};     // D0 [m]
  Real downstream_diameter{0.0012};  // D1 [m]
  bool is_slit{false};               // false = circular pin/sub gate, true = rectangular/edge gate
  Real slit_width{0.010};            // W [m] when is_slit == true

  // Extensional rheology for Cogswell convergent-flow model:
  // If extensional_viscosity > 0, uses explicit eta_e [Pa*s]; else uses trouton_ratio * eta_s.
  Real trouton_ratio{30.0};
  Real extensional_viscosity{0.0};

  // Include finite contraction-ratio factor sqrt((1 - (D1/D0)^(3n)) * (1 - (D1/D0)^3))
  bool apply_finite_contraction_factor{true};
};

/// Detailed viscoelastic entrance pressure loss diagnostics.
struct BagleyJunctionResult {
  Real dp_entrance{0.0};                // Selected entrance pressure drop [Pa]
  Real dp_bagley{0.0};                  // Bagley power-law contribution [Pa]
  Real dp_cogswell{0.0};                // Cogswell convergent-flow contribution [Pa]
  Real dp_shear_entry{0.0};             // Shear component of Cogswell contraction drop [Pa]
  Real dp_extensional_entry{0.0};       // Extensional component of Cogswell contraction drop [Pa]
  Real apparent_shear_rate{0.0};        // gamma_a [1/s]
  Real wall_shear_rate{0.0};            // Rabinowitsch-corrected gamma_w [1/s]
  Real wall_shear_stress{0.0};          // tau_w [Pa]
  Real shear_viscosity{0.0};            // eta_s = tau_w / gamma_a (apparent shear viscosity) [Pa*s]
  Real extensional_viscosity{0.0};      // eta_e [Pa*s]
  Real extensional_rate{0.0};           // epsilon_dot [1/s]
  Real extensional_stress{0.0};         // sigma_e [Pa]
  Real local_power_law_index{1.0};      // Local shear-thinning slope n = d(ln tau)/d(ln gd)
  Real contraction_ratio{1.0};          // beta_c = D0 / D1 >= 1
  Real convergence_half_angle_deg{45.0};
  Real bagley_end_correction{0.0};      // e_B = dp_ent / (2 * tau_w)
};

/**
 * Viscoelastic Gate Entrance Pressure Loss Model (Moldflow Bagley + Cogswell 1972).
 *
 * Computes extensional & shear vortex entrance pressure drop across abrupt runner->gate
 * and gate->cavity contractions, and exposes gate-pressure correction hooks directly
 * usable by FillPackSolver and RunnerNetworkSolver.
 */
class BagleyJunctionModel {
 public:
  explicit BagleyJunctionModel(BagleyJunctionConfig config = {});

  const BagleyJunctionConfig& config() const { return config_; }
  void set_config(const BagleyJunctionConfig& config) { config_ = config; }

  /// Evaluate circular abrupt contraction (D0 -> D1) at volumetric flow rate Q [m^3/s].
  BagleyJunctionResult evaluate_circular(
      const materials::PolymerMaterial& mat,
      Real Q,
      Real D0,
      Real D1,
      Real T,
      Real p) const;

  /// Evaluate planar slit abrupt contraction (H0 -> H1, width W) at volumetric flow rate Q [m^3/s].
  BagleyJunctionResult evaluate_slit(
      const materials::PolymerMaterial& mat,
      Real Q,
      Real W,
      Real H0,
      Real H1,
      Real T,
      Real p) const;

  /// Evaluate using the configured gate geometry in BagleyJunctionConfig.
  BagleyJunctionResult evaluate_gate(
      const materials::PolymerMaterial& mat,
      Real Q,
      Real T,
      Real p) const;

  /// Pure Moldflow Bagley junction-loss formula: dp_ent = c1 * tau_w^c2 (with optional finite factor).
  static Real eval_bagley_power_law(
      Real tau_w,
      Real c1,
      Real c2,
      Real contraction_ratio = 1e9,
      bool apply_finite_factor = false);

  /// Exact analytical Cogswell (1972) convergent-flow entrance loss formula:
  ///   dp_ent = (4*sqrt(2) / (3*(n + 1))) * gamma_a * sqrt(eta_s * eta_e)
  ///            * sqrt((1 - beta_c^(-3n)) * (1 - beta_c^(-3)))
  static Real eval_cogswell_analytical(
      Real gamma_a,
      Real eta_s,
      Real eta_e,
      Real n,
      Real contraction_ratio = 1e9);

  /// Gate-pressure hook for velocity-controlled FillPackSolver / RunnerNetwork coupling:
  /// returns upstream runner/nozzle pressure required to sustain cavity-side gate pressure.
  Real upstream_gate_pressure(
      const materials::PolymerMaterial& mat,
      Real Q,
      Real T,
      Real p_cavity_gate) const;

  /// Gate-pressure hook for pressure-controlled cavity inlet:
  /// subtracts viscoelastic contraction loss from upstream nozzle/runner pressure.
  Real cavity_effective_gate_pressure(
      const materials::PolymerMaterial& mat,
      Real Q,
      Real T,
      Real p_upstream,
      Real p_ambient = 101325.0) const;

  /// Gate entrance loss and finite-difference tangent d(dp_ent)/dQ [Pa*s/m^3] for 1D RunnerNetwork Newton.
  Real gate_pressure_drop_and_tangent(
      const materials::PolymerMaterial& mat,
      Real Q,
      Real T,
      Real p,
      Real& out_ddp_dQ) const;

 private:
  BagleyJunctionConfig config_;
};

// ============================================================================
// 2. Navier-Mooney Wall Slip Model
// ============================================================================

/// Parameters for Navier-Mooney power-law polymer wall slip:
///   u_s(tau_w) = beta_s * max(0, tau_w - tau_c)^m
struct WallSlipConfig {
  Real beta_s{0.0};            // Slip coefficient [m / (s * Pa^m)]
  Real tau_c{0.0};             // Critical wall shear stress threshold [Pa]
  Real m{1.0};                 // Slip stress exponent (> 0; m = 1, tau_c = 0 is linear Navier slip)
  Real max_slip_velocity{1e3}; // Physical upper cap [m/s]
};

/// Resolved wall-face momentum & shear state under Navier-Mooney slip.
struct WallSlipFaceState {
  Real tau_w{0.0};                  // Wall tangential shear stress [Pa]
  Real u_slip{0.0};                 // Tangential wall slip speed [m/s]
  Real gamma_dot_wall{0.0};         // Fluid shear rate at wall (|u_t| - u_s) / d_w [1/s]
  Real slip_length_eff{0.0};        // Secant slip length b_eff = eta_f * u_s / tau_w [m]
  Real tangential_conductance{0.0}; // FVM momentum boundary conductance D_t [Pa*s*m]
  bool is_slipping{false};
};

/// Analytical reference solution for steady power-law slit Poiseuille flow with Navier-Mooney slip.
struct SlipPoiseuilleReference {
  Real tau_w{0.0};
  Real u_slip{0.0};
  Real u_max{0.0};
  Real u_avg_noslip{0.0};
  Real u_avg_slip{0.0};
  Real flow_rate_boost_ratio{1.0};  // Q_slip / Q_noslip
  std::vector<Real> z;
  std::vector<Real> u;
};

/**
 * Navier-Mooney Power-Law Wall Slip Model for Polymer Melts.
 *
 * Computes wall slip velocity u_s = beta_s * max(0, tau_w - tau_c)^m, resolves implicit
 * wall-face slip conductance for FVM momentum boundary faces, and provides exact analytical
 * slip-Poiseuille slit-flow verification references.
 */
class WallSlipModel {
 public:
  explicit WallSlipModel(WallSlipConfig config = {});

  const WallSlipConfig& config() const { return config_; }
  void set_config(const WallSlipConfig& config) { config_ = config; }

  /// GPU-portable Navier-Mooney constitutive slip velocity [m/s].
  KOKKOS_INLINE_FUNCTION
  static Real eval_slip_velocity(
      Real tau_w, Real beta_s, Real tau_c, Real m, Real max_u = 1e3) {
    const Real excess = tau_w - tau_c;
    if (beta_s <= 0.0 || excess <= 0.0) return 0.0;
    const Real us = beta_s * Kokkos::pow(excess, m);
    return Kokkos::fmin(Kokkos::fmax(us, 0.0), max_u);
  }

  /// Evaluate slip velocity u_s [m/s] for a given wall shear stress tau_w [Pa].
  Real slip_velocity(Real tau_w) const;

  /// Solve implicit cell-to-wall momentum balance for fixed face viscosity eta_f:
  ///   tau_w * (d_wall / eta_f) + beta_s * max(0, tau_w - tau_c)^m = u_tan_mag
  /// returning exact wall stress, slip velocity, and FVM tangential boundary conductance.
  WallSlipFaceState solve_wall_face(
      Real u_tan_mag, Real eta_f, Real d_wall, Real delta_mag) const;

  /// Solve exact coupled non-Newtonian constitutive + Navier-Mooney wall balance:
  ///   d_wall * gamma_dot(tau_w, T_f, p_f) + beta_s * max(0, tau_w - tau_c)^m = u_tan_mag
  /// eliminating viscosity-slip lagging on strongly shear-thinning BLM walls.
  WallSlipFaceState solve_wall_face_coupled(
      const materials::PolymerMaterial& mat,
      Real u_tan_mag,
      Real T_f,
      Real p_f,
      Real d_wall,
      Real delta_mag) const;

  /// Exact analytical velocity u(z) in slit z in [0, H] for power-law (K, n) + Navier-Mooney slip.
  Real analytical_slit_velocity(Real z, Real H, Real G, Real K, Real n) const;

  /// Full analytical slip-Poiseuille profile and flow-rate boost reference.
  SlipPoiseuilleReference analytical_slit_poiseuille(
      Real H, Real G, Real K, Real n, int num_points = 101) const;

 private:
  WallSlipConfig config_;
};

// ============================================================================
// 3. Sink Mark Depth Predictor
// ============================================================================

/// Molded feature geometry causing a local thermal hot spot on the opposite show-surface.
enum class SinkFeatureType : uint8_t {
  Rib = 0,
  Boss = 1,
};

/// Local rib/boss junction state at end of packing.
struct SinkMarkFeature {
  SinkFeatureType type{SinkFeatureType::Rib};
  Real wall_thickness{0.0025};          // Nominal show-surface wall thickness H [m]
  Real rib_thickness{0.0015};           // Rib thickness t_r or boss wall thickness [m]
  Real root_fillet_radius{0.00025};     // Rib/boss root fillet radius r_f [m]
  Real gate_distance{0.0};              // Flow path distance from gate L_gate [m]
  Real local_pressure_Pa{5.0e7};        // Local packing pressure [Pa]
  Real core_temperature_K{473.15};      // Molten core temperature at packing end [K]
  Real frozen_layer_thickness{-1.0};    // Single-side frozen skin delta_f [m] (< 0 uses fraction)
  Real frozen_layer_fraction{0.32};     // Total frozen thickness fraction 2*delta_f / H in [0, 1)
  bool apply_gate_distance_loss{false}; // Attenuate pressure along L_gate / H when true
  Real pressure_decay_l_over_h{100.0};  // Characteristic L/H pressure attenuation length
};

/// Configuration for post-packing sink mark prediction.
struct SinkMarkConfig {
  Real T_ambient_K{298.15};
  Real p_ambient_Pa{101325.0};
  Real skin_stiffness_coeff{2.0};       // Flexural resistance of solidified show-surface skin
  Real default_rib_ratio{0.6};          // Default t_r / H when scanning cavity without feature list
  Real default_fillet_ratio{0.1};       // Default r_f / H
  Real nominal_wall_thickness{0.0};     // <= 0 infers wall thickness from mesh Z-extent
  std::vector<SinkMarkFeature> features;
};

/// Predicted show-surface sink mark metrics at a single rib/boss junction.
struct SinkMarkResult {
  Real sink_depth_m{0.0};
  Real sink_depth_um{0.0};
  Real sink_index_pct{0.0};             // 100 * sink_depth / H [%]
  Real hot_spot_diameter_m{0.0};        // Inscribed thermal hot-spot circle diameter D_hot [m]
  Real molten_core_diameter_m{0.0};     // Remaining molten core D_core = max(0, D_hot - 2*delta_f) [m]
  Real volumetric_shrinkage{0.0};       // Local 2-domain Tait shrinkage dv/v
  Real effective_packing_pressure_Pa{0.0};
  bool visible_on_glossy_surface{false};
  bool severe_defect{false};
};

/// Cavity-wide sink mark summary extracted from post-packing FVMState.
struct CavitySinkSummary {
  Real max_sink_depth_um{0.0};
  Real max_sink_index_pct{0.0};
  Real mean_sink_depth_um{0.0};
  std::vector<SinkMarkResult> feature_results;
};

/**
 * Post-Packing Show-Surface Sink Mark Depth Predictor.
 *
 * Uses exact inscribed hot-spot geometry at rib/boss T-junctions, post-packing frozen-layer
 * skin thickness, local 2-domain Modified Tait volumetric shrinkage dv/v(T, p), and
 * gate-distance packing pressure decay to predict micron-level sink depth and sink index (%).
 */
class SinkMarkPredictor {
 public:
  explicit SinkMarkPredictor(SinkMarkConfig config = {});

  const SinkMarkConfig& config() const { return config_; }
  void set_config(const SinkMarkConfig& config) { config_ = config; }

  /// Compute exact inscribed hot-spot circle diameter D_hot [m] at a rib/boss T-junction.
  static Real inscribed_hot_spot_diameter(
      Real wall_thickness, Real rib_thickness, Real fillet_radius, SinkFeatureType type);

  /// Predict sink mark depth and index at a single rib/boss junction.
  SinkMarkResult predict(
      const materials::PolymerMaterial& mat, const SinkMarkFeature& feature) const;

  /// Analyze a post-packing 3D FVMState over a HybridMesh to predict cavity sink marks.
  CavitySinkSummary analyze_cavity_state(
      const mesh::HybridMesh& mesh,
      const FVMState& state,
      const materials::PolymerMaterial& mat) const;

 private:
  SinkMarkConfig config_;
};

// ============================================================================
// 4. Inertial Jetting Risk & Momentum Inertia Analyzer
// ============================================================================

enum class GateGeometryType : uint8_t {
  PinGate = 0,
  EdgeGate = 1,
  FanGate = 2,
  TabGate = 3,
  SubmarineGate = 4,
};

enum class JettingRiskLevel : uint8_t {
  Low = 0,
  Moderate = 1,
  High = 2,
  Severe = 3,
};

/// Gate and downstream cavity conditions for inertial jetting evaluation.
struct JettingInput {
  GateGeometryType gate_type{GateGeometryType::PinGate};
  Real volume_flow_rate{1.5e-5};        // Q [m^3/s]
  Real gate_diameter{0.001};            // Pin diameter or slit gate thickness [m]
  Real gate_width{0.001};               // Slit/fan/tab gate width [m]
  Real gate_land_length{0.001};         // Gate land length L_land [m]
  Real cavity_thickness{0.003};         // Downstream cavity thickness H_cav [m]
  Real wall_impingement_distance{0.03}; // Free-flight distance to opposing wall/core [m]
  Real melt_temp_K{513.15};
  Real pressure_Pa{2.0e7};
  Real relaxation_time_s{-1.0};         // Melt relaxation time lambda [s]; <= 0 auto-estimated
};

/// Inertial jetting diagnostics and dimensionless criteria.
struct JettingResult {
  Real gate_velocity{0.0};              // Mean velocity exiting gate v_g [m/s]
  Real gate_hydraulic_diameter{0.0};    // D_h [m]
  Real gate_shear_rate{0.0};            // Wall shear rate at gate [1/s]
  Real gate_viscosity{0.0};             // Effective melt viscosity in gate [Pa*s]
  Real gate_reynolds_number{0.0};       // Re_g = rho * v_g * D_h / eta_g
  Real weissenberg_number{0.0};         // Wi_g = lambda * gamma_dot_w
  Real deborah_number{0.0};             // De_g = lambda * v_g / L_land
  Real die_swell_ratio{1.13};           // Tanner extrudate swell ratio B = D_swell / D_h
  Real swelled_stream_diameter{0.0};    // B * D_h [m]
  Real clearance_ratio{0.0};            // H_cav / (B * D_h); > 1 allows free jetting
  Real impingement_ratio{0.0};          // L_impinge / D_h
  Real momentum_inertia_index{0.0};     // Inertial jet momentum persistence metric
  Real jetting_risk_index{0.0};         // Normalized jetting risk score in [0, 1]
  JettingRiskLevel risk_level{JettingRiskLevel::Low};
  bool is_jetting_prone{false};
  std::string recommendation;
};

/**
 * Inertial Gate Jetting Risk & Momentum Inertia Analyzer.
 *
 * Evaluates gate Reynolds number, viscoelastic Weissenberg/Deborah numbers, Tanner die-swell
 * expansion vs downstream cavity thickness, and wall impingement distance to distinguish
 * jetting-prone pin gates from smooth fountain-flow fan/tab/impinging gates.
 */
class JettingAnalyzer {
 public:
  static JettingResult analyze(
      const materials::PolymerMaterial& mat, const JettingInput& input);
};

// ============================================================================
// 5. Mold Core Shift Fluid-Structure Interaction (FSI) Solver
// ============================================================================

/// Structural end-support boundary condition for a mold core pin or insert.
enum class CoreSupportType : uint8_t {
  Cantilever = 0,      // Fixed at s = 0, free at s = L
  ClampedPinned = 1,   // Fixed at s = 0, pinned (interlocked) at s = L
  ClampedClamped = 2,  // Fixed at both s = 0 and s = L
  PinnedPinned = 3,    // Simply supported at both ends
};

/// Gate feed location relative to core pin axis for coupled FSI pressure feedback.
enum class CoreGateLocation : uint8_t {
  TipGated = 0,   // Center gate at core tip s = L -> self-amplifying core shift
  BaseGated = 1,  // Feed at core base s = 0 -> self-centering / restoring feedback
};

/// Geometric and structural specification of a slender steel mold core pin/insert.
struct CorePinSpec {
  Real length{0.050};                   // Axial core length L [m] (e.g. 50 mm syringe core)
  Real outer_diameter_base{0.006};      // Outer diameter at s = 0 [m]
  Real outer_diameter_tip{0.006};       // Outer diameter at s = L [m]
  Real inner_diameter{0.0};             // Optional internal cooling bore D_i [m]
  Real youngs_modulus{210.0e9};         // Core steel Young's modulus E [Pa] (H13 = 210 GPa)
  Real poissons_ratio{0.30};            // Poisson's ratio nu
  Real nominal_wall_thickness{0.001};   // Nominal annular cavity wall gap H0 [m]
  CoreSupportType support{CoreSupportType::Cantilever};
  bool use_timoshenko_shear{true};      // true = Timoshenko beam, false = pure Euler-Bernoulli
  int num_elements{40};                 // Number of 2-node 3D beam finite elements along [0, L]
  Vec3 base_origin{0.0, 0.0, 0.0};      // 3D origin at core base s = 0
  Vec3 axis_dir{0.0, 0.0, 1.0};         // Unit axial direction of core pin
};

/// Controls for two-way Fluid-Structure Interaction (FSI) core-shift equilibrium.
struct CoreShiftFSIConfig {
  int max_fsi_iters{100};
  Real fsi_rel_tol{1e-7};
  Real initial_relaxation{0.5};
  bool use_aitken_relaxation{true};
  Real min_wall_gap_ratio{0.05};
  CoreGateLocation gate_location{CoreGateLocation::TipGated};
  Real inlet_pressure_Pa{1.2e7};        // Injection/packing pressure at gate [Pa]
  Real outlet_pressure_Pa{101325.0};    // Vent/flow-front pressure [Pa]
  Real power_law_index{0.35};           // Resin shear-thinning exponent n (R_h ~ H^-(2n+1))
  Real initial_eccentricity_x{0.0};     // Initial manufacturing/thermal offset e_x [m]
  Real initial_eccentricity_y{0.0};     // Initial manufacturing/thermal offset e_y [m]
};

/// Output of one-way or coupled two-way 3D Core-Shift FSI solve.
struct CoreShiftResult {
  bool converged{false};
  int fsi_iterations{0};
  Real fsi_residual{0.0};
  Real max_deflection_m{0.0};
  Real tip_deflection_x_m{0.0};
  Real tip_deflection_y_m{0.0};
  Real tip_deflection_mag_m{0.0};
  Real one_way_tip_deflection_m{0.0};
  Real fsi_amplification_factor{1.0};
  Real max_bending_stress_Pa{0.0};
  Real min_wall_thickness_m{0.0};
  Real max_wall_thickness_m{0.0};
  Real wall_thickness_variation_pct{0.0};

  std::vector<Real> s;             // Axial stations [0, L] (size N_e + 1) [m]
  std::vector<Real> delta_x;       // Transverse deflection along local X [m]
  std::vector<Real> delta_y;       // Transverse deflection along local Y [m]
  std::vector<Real> q_x;           // Distributed fluid load per unit length along X [N/m]
  std::vector<Real> q_y;           // Distributed fluid load per unit length along Y [N/m]
  std::vector<Real> wall_plus_x;   // Local wall gap H0 - delta_x(s) [m]
  std::vector<Real> wall_minus_x;  // Local wall gap H0 + delta_x(s) [m]
};

/**
 * 3D Mold Core Shift Fluid-Structure Interaction (FSI) Solver.
 *
 * Projects asymmetric 3D cavity pressure fields onto slender cantilevered or doubly-supported
 * steel mold core pins/inserts, solves exact 3D Euler-Bernoulli / Timoshenko beam deflection
 * under distributed fluid traction, updates local cavity wall gap H +/- delta_core, and
 * converges coupled Fluid-Structure equilibrium via Aitken-accelerated fixed-point iteration.
 */
class CoreShiftSolver {
 public:
  using LoadCallback = std::function<void(
      const std::vector<Real>& s,
      const std::vector<Real>& delta_x,
      const std::vector<Real>& delta_y,
      std::vector<Real>& q_x,
      std::vector<Real>& q_y)>;

  explicit CoreShiftSolver(CorePinSpec core);

  const CorePinSpec& core() const { return core_; }

  /// Axial node positions s in [0, L] (size num_elements + 1).
  std::vector<Real> axial_nodes() const;

  /// Local outer diameter D(s) [m] along tapered or uniform core pin.
  Real diameter_at(Real s) const;

  /// Local second moment of area I(s) [m^4] and cross-section area A(s) [m^2].
  void section_properties_at(Real s, Real& out_area, Real& out_inertia) const;

  /// Exact analytical maximum deflection [m] for a uniform core pin under uniform load q [N/m]
  /// (includes exact Timoshenko shear deflection when core.use_timoshenko_shear is true).
  Real analytical_uniform_load_max_deflection(Real q_uniform) const;

  /// Solve one-way 3D Euler-Bernoulli / Timoshenko beam deflection for nodal loads q_x, q_y [N/m].
  CoreShiftResult solve_beam(
      const std::vector<Real>& q_x, const std::vector<Real>& q_y) const;

  /// Project 3D cavity pressure field from HybridMesh/FVMState onto core axial load (q_x, q_y) [N/m].
  void project_fvm_pressure_load(
      const mesh::HybridMesh& mesh,
      const FVMState& state,
      std::vector<Real>& out_q_x,
      std::vector<Real>& out_q_y) const;

  /// Solve coupled two-way FSI equilibrium with built-in annular Hele-Shaw gap-resistance feedback
  /// and optional base asymmetric cavity pressure difference base_dp_x, base_dp_y [Pa].
  CoreShiftResult solve_fsi(
      const CoreShiftFSIConfig& fsi_cfg,
      const std::vector<Real>& base_dp_x = {},
      const std::vector<Real>& base_dp_y = {}) const;

  /// Solve coupled two-way FSI equilibrium with a custom pressure-load callback (e.g. 3D FVM hook).
  CoreShiftResult solve_fsi_coupled(
      const CoreShiftFSIConfig& fsi_cfg, const LoadCallback& eval_load) const;

 private:
  void solve_beam_plane(
      const std::vector<Real>& q_nodal,
      std::vector<Real>& out_w,
      std::vector<Real>& out_theta,
      Real& out_max_moment) const;

  CorePinSpec core_;
};

}  // namespace openmold::fvm
