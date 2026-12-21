#pragma once

#include <openmold/common/types.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/mesh.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace openmold::runners {

/// Cross-sectional geometry of a 1D runner or gate segment.
enum class CrossSectionType : uint8_t {
  Circular = 0,     ///< Circular (uniform or linearly tapered) cross-section
  Trapezoidal = 1,  ///< Machined trapezoidal runner mapped via hydraulic radius & area factor
  Annular = 2,      ///< Concentric annulus (e.g., hot-runner torpedo / valve-pin drop)
};

/// Thermal boundary mode along the outer wall of a runner segment.
enum class RunnerThermalMode : uint8_t {
  ColdRunner = 0,  ///< Cooled by mold steel wall T_wall; develops frozen polymer skin
  HotRunner = 1,   ///< Heated manifold/nozzle wall T_hot; prevents runner freeze-off
};

/// Functional role of a segment in the feed system (for diagnostics and reporting).
enum class SegmentRole : uint8_t {
  Generic = 0,
  Sprue = 1,
  PrimaryRunner = 2,
  SecondaryRunner = 3,
  SubmarineGate = 4,
  PinGate = 5,
  HotDrop = 6,
};

/// Topological role of a node in the 1D runner network.
enum class NodeType : uint8_t {
  Inlet = 0,     ///< Injection nozzle / sprue entry
  Junction = 1,  ///< Internal branching / elbow / diameter-transition node
  Gate = 2,      ///< Terminal gate node coupled to a 3D cavity patch
};

/// Boundary condition mode at the runner network inlet.
enum class InletControlMode : uint8_t {
  VolumetricFlowRate = 0,  ///< Prescribed inlet volumetric flow rate Q_in [m^3/s]
  MassFlowRate = 1,        ///< Prescribed inlet mass flow rate mdot_in [kg/s]
  Pressure = 2,            ///< Prescribed inlet pressure p_in [Pa]
};

/// Cross-section geometric specification (all dimensions in SI meters).
struct CrossSectionSpec {
  CrossSectionType type{CrossSectionType::Circular};

  /// Circular start radius R_0 (or Annular outer radius R_o) [m].
  Real radius{0.003};
  /// Optional end radius for linearly tapered Circular segments [m]; <= 0 means uniform radius.
  Real radius_end{-1.0};
  /// Inner core / valve-pin radius R_i for Annular cross-sections [m] (0 < R_i < R_o).
  Real inner_radius{0.0};

  /// Trapezoidal runner dimensions [m].
  Real trap_width_top{0.006};
  Real trap_width_bottom{0.004};
  Real trap_height{0.005};

  static CrossSectionSpec make_circular(Real r, Real r_end = -1.0);
  static CrossSectionSpec make_trapezoidal(Real width_top, Real width_bottom, Real height);
  static CrossSectionSpec make_annular(Real r_inner, Real r_outer);

  /// Local outer radius (for Circular/Annular) or hydraulic radius R_h = 2A/P (for Trapezoidal)
  /// at normalized axial position xi in [0, 1].
  Real effective_radius(Real xi = 0.5) const;

  /// Cross-sectional area A [m^2] at normalized axial position xi in [0, 1].
  Real area(Real xi = 0.5) const;

  /// Wetted perimeter P [m] at normalized axial position xi in [0, 1].
  Real wetted_perimeter(Real xi = 0.5) const;

  /// Hydraulic radius R_h = 2A/P [m] at normalized axial position xi in [0, 1].
  Real hydraulic_radius(Real xi = 0.5) const;

  /// Area scaling factor f_A = A / (pi * R_h^2) for Trapezoidal sections (1.0 for Circular/Annular).
  Real area_scale(Real xi = 0.5) const;
};

/// Node in the 1D runner network graph.
struct RunnerNode {
  Index id{0};
  Vec3 position{0.0, 0.0, 0.0};
  NodeType type{NodeType::Junction};
  std::string name;
  int32_t patch_id{-1};        ///< Matching HybridMesh BoundaryPatch ID (for Gate nodes)
  Real boundary_pressure{0.0}; ///< Cavity back-pressure [Pa] (Gate) or prescribed inlet pressure
  bool valve_open{true};       ///< Sequential valve-gate state (Gate nodes)
};

/// 1D runner/gate segment connecting node_start -> node_end.
struct RunnerSegmentSpec {
  Index id{0};
  Index node_start{0};
  Index node_end{0};
  /// Explicit segment length [m]; if <= 0, computed from Euclidean distance between end nodes.
  Real length{-1.0};
  CrossSectionSpec section;
  RunnerThermalMode thermal_mode{RunnerThermalMode::ColdRunner};
  SegmentRole role{SegmentRole::Generic};

  /// Outer wall temperature [K]: mold wall T_wall (ColdRunner) or heater setpoint T_hot (HotRunner).
  Real wall_temp_K{333.15};
  /// Outer wall heat transfer coefficient [W/(m^2*K)].
  /// Very large (e.g. >= 1e8) -> isothermal Dirichlet wall; finite -> Robin contact resistance;
  /// <= 0 -> adiabatic wall.
  Real wall_htc{1e9};

  /// Inner wall thermal BC for Annular cross-sections (ignored for Circular/Trapezoidal).
  Real inner_wall_temp_K{333.15};
  Real inner_wall_htc{0.0};  ///< 0 = adiabatic inner pin/core by default

  /// Discretization resolution: N_s axial CVs and N_r concentric radial finite-volume shells.
  int num_axial_cvs{8};
  int num_radial_shells{12};

  std::string name;
};

/// Branching 1D runner network topology (sprue -> primary/secondary runners -> gates).
class RunnerNetwork {
 public:
  RunnerNetwork() = default;

  Index add_node(const Vec3& position,
                 NodeType type,
                 const std::string& name = "",
                 int32_t patch_id = -1);

  Index add_segment(const RunnerSegmentSpec& spec);

  Index add_segment(Index node_start,
                    Index node_end,
                    const CrossSectionSpec& section,
                    RunnerThermalMode thermal_mode = RunnerThermalMode::ColdRunner,
                    Real wall_temp_K = 333.15,
                    SegmentRole role = SegmentRole::Generic,
                    int num_axial_cvs = 8,
                    int num_radial_shells = 12,
                    const std::string& name = "");

  /// Build a RunnerNetwork directly from 1D BeamSegments (region_id == 0) in a HybridMesh.
  /// Orients tree segments away from inlet_mesh_node via BFS and tags gate nodes.
  static RunnerNetwork from_hybrid_mesh(
      const openmold::mesh::HybridMesh& mesh,
      Index inlet_mesh_node,
      const std::vector<Index>& gate_mesh_nodes,
      const std::vector<int32_t>& gate_patch_ids = {},
      Real wall_temp_K = 333.15,
      int num_axial_cvs = 8,
      int num_radial_shells = 12);

  /// Validate graph connectivity, dimensions, and discretization parameters.
  /// Throws std::invalid_argument on invalid topology or geometry.
  void validate() const;

  Index num_nodes() const { return static_cast<Index>(nodes_.size()); }
  Index num_segments() const { return static_cast<Index>(segments_.size()); }
  Index num_gates() const { return static_cast<Index>(gate_node_ids_.size()); }

  const std::vector<RunnerNode>& nodes() const { return nodes_; }
  std::vector<RunnerNode>& nodes() { return nodes_; }

  const std::vector<RunnerSegmentSpec>& segments() const { return segments_; }
  std::vector<RunnerSegmentSpec>& segments() { return segments_; }

  Index inlet_node_id() const { return inlet_node_id_; }
  const std::vector<Index>& gate_node_ids() const { return gate_node_ids_; }

  Real segment_length(Index seg_id) const;

 private:
  std::vector<RunnerNode> nodes_;
  std::vector<RunnerSegmentSpec> segments_;
  Index inlet_node_id_{-1};
  std::vector<Index> gate_node_ids_;
};

/// 1D-3D Gate Coupling State exchanged directly between RunnerNetworkSolver and FillPackSolver.
struct GateCouplingState {
  Index gate_index{0};           ///< 0-based gate index in RunnerNetwork
  Index gate_node_id{-1};        ///< Node ID in RunnerNetwork
  Index terminal_segment_id{-1}; ///< Segment ID feeding this gate
  int32_t patch_id{-1};          ///< Matching HybridMesh boundary patch ID
  std::string patch_name;        ///< Gate node / patch name

  Real gate_pressure{0.0};       ///< Cavity-side gate boundary pressure [Pa]
  Real gate_mass_flux{0.0};      ///< Mass flow rate into 3D cavity [kg/s]
  Real gate_volume_flux{0.0};    ///< Volumetric flow rate into 3D cavity [m^3/s]
  Real gate_bulk_temp{500.0};    ///< Flow-weighted bulk melt temperature entering cavity [K]
  Real frozen_fraction{0.0};     ///< Area-based frozen-layer fraction [0, 1] at gate constriction
  Real frozen_thickness_fraction{0.0}; ///< Radial frozen-skin thickness ratio delta/R [0, 1]
  Real centerline_temp{500.0};   ///< Gate centerline temperature [K]
  Real gate_conductance{0.0};    ///< Tangent mass conductance d(mdot)/d(dp) [kg/(s*Pa)]
  bool valve_open{true};         ///< Sequential hot-runner valve gate state
  bool is_frozen{false};         ///< Automatic gate freeze-off flag
  Real freeze_time{-1.0};        ///< Time [s] when gate froze (< 0 if still open)
};

/// Numerical controls and physical toggles for RunnerNetworkSolver.
struct RunnerSolverConfig {
  int max_network_iters{80};
  int max_coupling_iters{250};
  Real flow_rel_tol{1e-9};
  Real temp_abs_tol{1e-3};
  /// Area frozen-fraction threshold above which a gate/segment is flagged frozen.
  Real gate_freeze_threshold{0.95};
  /// Optional press injection pressure ceiling [Pa] when enforce_pressure_limit is true.
  Real max_inlet_pressure{2.0e8};
  bool enforce_pressure_limit{false};
  bool include_viscous_heating{true};
  bool include_compressive_heating{true};
  bool isothermal{false};
  Real temp_under_relaxation{1.0};
};

/// Radial-shell state at a single axial control volume inside a runner segment.
struct SegmentAxialState {
  Real z_center{0.0};
  Real dz{0.0};
  Real radius{0.0};        ///< Effective outer / hydraulic radius [m]
  Real inner_radius{0.0};  ///< Inner radius [m] (nonzero only for Annular)
  Real area{0.0};          ///< Cross-sectional area [m^2]
  Real pressure{0.0};      ///< Local static pressure [Pa]
  Real dp_dz{0.0};         ///< Signed pressure drop gradient (-dp/dz along segment direction) [Pa/m]
  Real bulk_temp{0.0};     ///< Flow-weighted cup-mixing temperature [K]
  Real centerline_temp{0.0}; ///< Peak/centerline temperature [K]
  Real max_temp{0.0};      ///< Maximum radial temperature [K] (captures near-wall shear peak)
  Real centerline_velocity{0.0}; ///< Maximum / centerline axial velocity [m/s]
  Real mean_velocity{0.0};       ///< Cross-section average velocity Q/A [m/s]
  Real wall_shear_rate{0.0};     ///< Outer-wall shear rate [1/s]
  Real wall_shear_stress{0.0};   ///< Outer-wall shear stress [Pa]
  Real frozen_fraction{0.0};     ///< Frozen cross-sectional area fraction [0, 1]
  Real frozen_thickness_fraction{0.0}; ///< Frozen radial thickness fraction delta/R [0, 1]

  std::vector<Real> r_faces;         ///< Radial shell interfaces (size N_r + 1) [m]
  std::vector<Real> r_centers;       ///< Radial shell centers (size N_r) [m]
  std::vector<Real> T;               ///< Shell temperatures (size N_r) [K]
  std::vector<Real> u;               ///< Shell-averaged axial velocities (size N_r) [m/s]
  std::vector<Real> shear_rate;      ///< Shell-averaged shear rates (size N_r) [1/s]
  std::vector<Real> viscosity;       ///< Shell-averaged viscosities (size N_r) [Pa*s]
  std::vector<Real> viscous_heating; ///< Shell-averaged eta*gamma_dot^2 (size N_r) [W/m^3]
};

/// Aggregated hydrodynamic & thermal result for one runner segment.
struct SegmentResult {
  Index segment_id{0};
  Real volume_flow_rate{0.0};  ///< Volumetric flow rate Q [m^3/s] (positive start -> end)
  Real mass_flow_rate{0.0};    ///< Mass flow rate mdot [kg/s] (positive start -> end)
  Real pressure_drop{0.0};     ///< p(node_start) - p(node_end) [Pa]
  Real inlet_bulk_temp{0.0};
  Real outlet_bulk_temp{0.0};
  Real max_temp{0.0};
  Real max_frozen_fraction{0.0};
  Real mean_frozen_fraction{0.0};
  Real centerline_velocity_outlet{0.0};
  Real wall_shear_rate_outlet{0.0};
  Real total_viscous_power{0.0};   ///< Integrated viscous dissipation [W]
  Real total_wall_heat_loss{0.0};  ///< Integrated heat flux into mold wall [W]
  bool is_frozen{false};

  std::vector<SegmentAxialState> axial_states;
};

/// Full network snapshot returned by solve_isothermal_steady(), solve_steady(), or step(dt).
struct RunnerNetworkResult {
  Real time{0.0};
  Real inlet_pressure{0.0};
  Real total_volume_flow_rate{0.0};
  Real total_mass_flow_rate{0.0};
  Real mass_balance_error{0.0};    ///< Max relative Kirchhoff nodal mass conservation residual
  Real flow_imbalance_ratio{0.0};  ///< (Q_max - Q_min) / Q_max across open gates
  bool converged{false};
  bool pressure_limited{false};
  bool all_gates_frozen{false};
  int coupling_iters{0};
  int network_iters{0};

  std::vector<Real> nodal_pressures;
  std::vector<Real> nodal_temps;
  std::vector<SegmentResult> segments;
  std::vector<GateCouplingState> gates;
};

/**
 * 1D Axisymmetric Radial-Shell Runner Network Solver (openmold::runners).
 *
 * Solves nonlinear generalized-Newtonian (Power-Law / Cross-WLF / Castro-Macosko) flow and
 * transient/steady axisymmetric energy transport across arbitrary branching runner networks:
 *  - Each segment is discretized into N_s axial control volumes and N_r (default 12) wall-clustered
 *    concentric radial finite-volume shells.
 *  - Exact 2-point Gauss-Legendre radial integration per shell resolves parabolic/plug velocity
 *    profiles, viscous shear heating eta * gamma_dot^2, and frozen skin growth without staircasing.
 *  - Kirchhoff nodal mass conservation sum(mdot) = 0 is enforced across arbitrary multi-cavity
 *    trees/graphs via damped tangent Newton-Raphson.
 *  - Provides GateCouplingState for direct 1D-3D coupling with FillPackSolver.
 */
class RunnerNetworkSolver {
 public:
  RunnerNetworkSolver(RunnerNetwork network,
                      openmold::materials::PolymerMaterial material,
                      RunnerSolverConfig config = {});

  /// Reset thermal & pressure fields to uniform melt temperature and zero elapsed time.
  void reset(Real initial_melt_temp_K = -1.0, Real initial_pressure_Pa = 0.0);

  void set_material(const openmold::materials::PolymerMaterial& material);
  void set_config(const RunnerSolverConfig& config);

  /// Inlet boundary conditions (nozzle / sprue entry).
  void set_inlet_flow_rate(Real volumetric_flow_rate_m3s, Real melt_temp_K);
  void set_inlet_mass_flow_rate(Real mass_flow_rate_kgs, Real melt_temp_K);
  void set_inlet_pressure(Real inlet_pressure_Pa, Real melt_temp_K);

  /// Gate boundary conditions & sequential valve-gate control.
  void set_gate_pressure(Index gate_idx, Real pressure_Pa);
  void set_gate_pressures(const std::vector<Real>& gate_pressures_Pa);
  void set_gate_valve_state(Index gate_idx, bool open);
  void set_segment_wall_temp(Index segment_id, Real wall_temp_K);

  /// Apply cavity-side gate pressures and valve states from 3D FillPackSolver / ProcessController.
  void apply_cavity_feedback(const std::vector<GateCouplingState>& cavity_feedback);

  /// Solve isothermal steady-state network flow at current nodal/shell temperatures.
  RunnerNetworkResult solve_isothermal_steady();

  /// Solve coupled steady-state non-isothermal network flow + radial-shell energy equation.
  RunnerNetworkResult solve_steady();

  /// Advance coupled transient flow + radial-shell energy + frozen skin growth by dt [s].
  RunnerNetworkResult step(Real dt);

  const RunnerNetworkResult& last_result() const { return last_result_; }
  std::vector<GateCouplingState> gate_states() const { return last_result_.gates; }
  GateCouplingState gate_state(Index gate_idx) const;

  Real current_time() const { return current_time_; }
  const RunnerNetwork& network() const { return network_; }
  const openmold::materials::PolymerMaterial& material() const { return material_; }
  const RunnerSolverConfig& config() const { return config_; }

 private:
  struct SegmentInternal {
    Real length{0.0};
    int ns{8};
    int nr{12};
    std::vector<SegmentAxialState> cvs;
    std::vector<std::vector<Real>> T_old;
    std::vector<Real> p_old;
    Real total_viscous_power{0.0};
    Real total_wall_heat_loss{0.0};
  };

  struct CVFlowEval {
    Real Q{0.0};
    Real dQ_dG{0.0};
    Real r0{0.0};  ///< Zero-shear radius for annular sections
  };

  void initialize_discretization(Real init_T, Real init_p);

  /// Solve scalar constitutive equation eta(gamma_dot, T, p) * gamma_dot = tau for gamma_dot >= 0.
  void solve_local_shear_rate(Real tau,
                              Real T,
                              Real p,
                              Real& out_gamma_dot,
                              Real& out_eta,
                              Real& out_dtau_dgd) const;

  /// Forward evaluation: given pressure gradient G >= 0 at axial CV (seg_idx, cv_idx),
  /// compute volumetric flow rate Q and tangent derivative dQ/dG (and optionally populate
  /// shell velocity, shear rate, viscosity, and viscous heating profiles).
  CVFlowEval eval_cv_flow(Index seg_idx,
                          int cv_idx,
                          Real G,
                          bool populate_fields = false);

  /// Inverse evaluation: given volumetric flow rate magnitude Q_mag >= 0 at axial CV,
  /// solve for pressure gradient G >= 0 and dG/dQ via safeguarded log-Newton.
  void solve_cv_gradient_for_Q(Index seg_idx,
                               int cv_idx,
                               Real Q_mag,
                               Real& out_G,
                               Real& out_dG_dQ);

  /// Evaluate segment flow rate Q_e(dp_e) and tangent conductance dQ_e/d(dp_e)
  /// across all N_s axial control volumes of segment seg_idx.
  void eval_segment_flow(Index seg_idx,
                         Real dp,
                         Real& out_Q,
                         Real& out_dQ_ddp,
                         Real& out_rho_avg,
                         bool populate_fields = false);

  /// Solve nonlinear Kirchhoff nodal mass conservation network equations for fixed T field.
  bool solve_network_flow(int& out_iters, Real& out_mass_err);

  /// Solve implicit axial-marching + radial-tridiagonal energy equations across all segments.
  /// Returns maximum absolute temperature update [K] across all shells.
  Real solve_network_energy(Real dt, bool steady);

  /// Update frozen-layer fractions for a single axial CV.
  void update_cv_frozen_fraction(Index seg_idx, int cv_idx);

  /// Populate last_result_ (segments, gates, freeze-off tracking, balance diagnostics).
  void build_result(bool converged, int coupling_iters, int network_iters, Real mass_err);

  /// Solve coupled loop (shared by solve_steady and step).
  RunnerNetworkResult run_coupled_solve(Real dt, bool steady, bool force_isothermal);

  RunnerNetwork network_;
  openmold::materials::PolymerMaterial material_;
  RunnerSolverConfig config_;

  InletControlMode inlet_mode_{InletControlMode::VolumetricFlowRate};
  Real inlet_vol_flow_{1e-5};
  Real inlet_mass_flow_{1e-2};
  Real inlet_pressure_bc_{5e7};
  Real inlet_melt_temp_{513.15};

  Real current_time_{0.0};
  bool pressure_limited_{false};

  std::vector<Real> nodal_p_;
  std::vector<Real> nodal_T_;
  std::vector<Real> seg_Q_;
  std::vector<Real> seg_mdot_;
  std::vector<Real> seg_conductance_;  ///< d(mdot)/d(dp) per segment
  std::vector<SegmentInternal> seg_state_;
  std::vector<Index> gate_terminal_seg_;
  std::vector<Real> gate_freeze_times_;

  RunnerNetworkResult last_result_;
};

}  // namespace openmold::runners
