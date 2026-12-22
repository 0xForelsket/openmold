#pragma once

#include <openmold/common/types.hpp>
#include <openmold/fvm/fields.hpp>
#include <openmold/fvm/moldflow_physics.hpp>
#include <openmold/linalg/sparse_matrix.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/mesh.hpp>
#include <openmold/process/controller.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace openmold::fvm {

/// Boundary condition type for a mesh boundary patch.
enum class PatchBCType : uint8_t {
  Wall = 0,      // No-slip (u = 0), dp/dn = 0, isothermal or Robin thermal BC
  Inlet = 1,     // Gate: velocity-controlled or pressure-controlled polymer inlet
  Outlet = 2,    // Fixed-pressure outlet, zero-gradient velocity & temperature
  Symmetry = 3,  // Free-slip (u.n = 0, du_t/dn = 0), dp/dn = 0, adiabatic
  Vent = 4,      // Permeable mold air vent (open at p_ambient while air, seals on polymer arrival)
};

/// Boundary condition parameters on a single boundary patch.
struct PatchBC {
  PatchBCType type{PatchBCType::Wall};
  bool fixed_pressure{false};
  Real pressure{0.0};            // [Pa]
  Vec3 velocity{0.0, 0.0, 0.0};  // [m/s]
  bool fixed_temp{true};
  Real temperature{333.15};      // [K]
  Real h_conv{0.0};              // [W/(m^2*K)] > 0 with !fixed_temp enables Robin wall BC
  Real phi_inlet{1.0};           // Polymer volume fraction on inflow
};

/// Solver configuration for unified 3D compressible SIMPLE/PIMPLE Filling & Packing.
struct FillPackConfig {
  // Time stepping
  Real dt_init{1e-3};
  Real dt_min{1e-6};
  Real dt_max{0.1};
  Real cfl_max{0.45};
  int max_steps{5000};
  Real end_time{10.0};

  // SIMPLE / PIMPLE iteration & relaxation parameters
  int max_pimple_iters{8};
  int non_ortho_correctors{2};
  Real alpha_u{0.7};
  Real alpha_p{0.3};
  Real alpha_T{0.8};
  Real alpha_eta{0.6};
  Real pimple_tol{1e-5};

  // Linear solver settings
  Real mom_rel_tol{1e-8};
  Real press_rel_tol{1e-10};
  Real energy_rel_tol{1e-10};
  int max_lin_iters{300};
  bool use_mixed_precision_amg{false};

  // Nonlinear rheology & recycled AMG acceleration (Lean 4 Theorems F & G)
  bool use_anderson_acceleration{true};  // Pollock-Rebholz QR-filtered AA(m) on outer nonlinear loops
  int anderson_depth{4};                 // Anderson history window m (recommended 3-5)
  Real anderson_beta{0.85};              // Anderson mixing parameter beta in (0, 1]
  Real anderson_sin_tol{1e-6};           // Thin-QR MGS angle guard sin(theta) >= sin_tol
  Real anderson_gamma_cap{15.0};         // L1 norm cap on extrapolation weights ||gamma||_1
  bool use_cross_wlf_tangent{true};      // Exact SPD Cross-WLF/Power-Law directional tangent Newton
  bool use_recycled_amg{true};           // Two-tier AnisotropicAMG::update_values() reuse across iters

  // Multiphase VOF & air properties
  Real rho_air{1.2};          // [kg/m^3]
  Real eta_air{1.8e-5};       // [Pa*s]
  Real max_visc_ratio{1e4};   // Cap eta_poly / eta_air_eff for creeping-flow conditioning
  Real p_ambient{101325.0};   // [Pa]
  Real vof_c_alpha{1.0};      // Compressive interface sharpening coefficient
  int vof_subcycles{2};       // Minimum VOF sub-steps per flow timestep

  // Physics toggles
  bool solve_energy{true};
  bool include_viscous_heating{true};
  bool include_compression_heating{true};
  bool compressible_packing{true};
  bool track_frozen_layer{true};
  bool detect_weld_lines{true};
  bool detect_air_traps{true};
  Vec3 gravity{0.0, 0.0, 0.0};
  Vec3 clamp_direction{0.0, 0.0, 1.0};

  // Initial field values
  Real T_init{333.15};
  Real p_init{101325.0};
  Real phi_init{0.0};

  // Optional Moldflow parity physics models (disabled by default for Phase 1 compatibility)
  bool enable_bagley_loss{false};
  BagleyJunctionConfig bagley_config{};

  bool enable_wall_slip{false};
  WallSlipConfig wall_slip_config{};

  bool enable_sink_mark_prediction{false};
  SinkMarkConfig sink_mark_config{};
};

/// Options for Tier-1 steady slit Poiseuille & Brinkman viscous-heating verification.
struct SteadySlitOptions {
  int max_outer_iters{250};
  Real tol{1e-7};
  Real T_init{513.15};
  Real p_init{0.0};
  bool solve_energy{false};
  bool include_viscous_heating{true};
  bool include_thermal_convection{false};  // false = fully-developed Brinkman (-k d^2T/dz^2 = eta*gdot^2)
  bool include_momentum_convection{false}; // false = creeping Stokes/Generalized Newtonian Poiseuille
};

/// Options for Tier-1 compressible 2-domain Tait pvT cavity packing & shrinkage verification.
struct TaitPackingOptions {
  Real T_init{513.15};       // Initial melt temperature [K]
  Real p_init{101325.0};     // Initial cavity pressure [Pa]
  Real T_ambient{298.15};    // Ambient reference temperature for volumetric shrinkage [K]
  Real p_ambient{101325.0};  // Ambient reference pressure [Pa]
  Real total_time{1.0};      // Total packing/cooling duration [s]
  Real dt{0.02};             // Time step [s]
  bool solve_energy{true};
  bool include_compression_heating{false};
  bool clamp_min_pressure{true};  // Prevent unphysical negative absolute pressure on shrinkage
  // Optional time-varying gate pressure profile; if empty, uses PatchBC::pressure on Inlet patches
  process::PiecewiseProfile gate_pressure_profile;
};

/// Summary metrics & V&V diagnostics returned by FillPackSolver runs.
struct FillPackResult {
  bool converged{false};
  int steps_taken{0};
  Real final_time{0.0};
  Real fill_fraction{0.0};
  Real max_pressure{0.0};
  Real avg_pressure{0.0};
  Real max_temperature{0.0};
  Real min_temperature{0.0};
  Real max_velocity{0.0};
  Real max_shear_rate{0.0};
  Real clamp_force{0.0};
  Real mass_in_cavity{0.0};
  Real initial_mass_in_cavity{0.0};
  Real cumulative_mass_inflow{0.0};
  Real mass_conservation_rel_error{0.0};
  Real min_phi{0.0};
  Real max_phi{1.0};
  Real volumetric_shrinkage{0.0};
  Real frozen_fraction{0.0};
  Index num_weld_cells{0};
  Index num_air_trap_cells{0};

  // Moldflow parity physics diagnostics
  Real bagley_entrance_pressure_loss{0.0};  // Gate viscoelastic contraction loss [Pa]
  Real nozzle_pressure_with_bagley{0.0};    // Cavity max pressure + Bagley loss [Pa]
  Real max_wall_slip_velocity{0.0};         // Peak Navier-Mooney wall slip velocity [m/s]
  Real max_sink_mark_depth_um{0.0};         // Predicted peak show-surface sink mark depth [um]
  Real max_sink_mark_index_pct{0.0};        // Predicted peak show-surface sink mark index [%]
};

/**
 * Unified 3D Cell-Centered FVM Filling & Packing Solver on arbitrary HybridMesh
 * (Hex, Prism, Tet, Pyramid).
 *
 * Implements:
 * - WLSQ velocity/pressure/temperature gradient reconstruction with symmetry & wall handling
 * - Kokkos device-resident cell/face rheology, 2-domain Tait pvT, shear-rate, & MULES clipping kernels
 * - Generalized Newtonian viscosity (Cross-WLF, Power-Law, Castro-Macosko) & 2-domain Tait pvT
 * - Implicit viscous momentum equations with Rhie-Chow pressure-velocity interpolation
 * - Optional Bagley/Cogswell gate entrance loss, Navier-Mooney wall slip, & Sink Mark depth predictor
 * - Unified compressible/incompressible pressure-correction equation (AnisotropicAMG + PCG / FGMRES)
 * - Bounded compressive MULES/HRIC algebraic VOF advection with exact mass conservation
 * - Implicit Energy equation with viscous shear heating, compression heating, & frozen-layer tracking
 * - Weld-line / meld-line impingement angle detection & topological isolated air-trap flagging
 * - Real-machine ProcessController coupling (multi-stage profiles, V/P switchover, valve gates)
 */
class FillPackSolver {
 public:
  FillPackSolver(
      const mesh::HybridMesh& mesh,
      const materials::PolymerMaterial& material,
      const FillPackConfig& config = {});

  /// Configure boundary condition on a named mesh patch (throws if patch does not exist).
  void set_patch_bc(const std::string& patch_name, const PatchBC& bc);

  /// Configure boundary condition by numeric patch ID.
  void set_patch_bc(int32_t patch_id, const PatchBC& bc);

  const PatchBC& patch_bc(int32_t patch_id) const;

  /// Access live solver state, mesh, material, and config.
  FVMState& state() { return state_; }
  const FVMState& state() const { return state_; }
  const mesh::HybridMesh& mesh() const { return mesh_; }
  const materials::PolymerMaterial& material() const { return material_; }
  FillPackConfig& config() { return config_; }
  const FillPackConfig& config() const { return config_; }

  // --- Tier-1 Verification & Production Solver Entry Points ---

  /// Steady-state non-Newtonian slit/channel Poiseuille flow + optional Brinkman viscous heating.
  FillPackResult solve_steady_slit_flow(const SteadySlitOptions& opts = {});

  /// Transient 3D/1D thermal conduction & solidification (Graetz / slab cooling / frozen skin).
  FillPackResult solve_transient_conduction_solidification(
      Real T_init, Real T_wall, Real total_time, Real dt, Real h_conv = 0.0);

  /// Transient compressible 2-domain Tait pvT cavity pressurization, cooling & volumetric shrinkage.
  FillPackResult solve_tait_cavity_packing(const TaitPackingOptions& opts = {});

  /// Full transient 3D Filling -> V/P Switchover -> Packing simulation driven by ProcessController.
  FillPackResult run_fill_pack(process::ProcessController& controller);

  // --- Diagnostic Helpers (Kokkos device parallel_reduce on FVMState Views) ---
  Real compute_fill_fraction() const;
  Real compute_polymer_mass() const;
  Real compute_clamp_force() const;
  Real compute_frozen_fraction() const;
  Index detect_air_traps();

 private:
  struct PrecomputedSparsity {
    Index n_cells{0};
    Offset nnz{0};
    std::vector<Offset> row_ptr;
    std::vector<Index> col_idx;
    std::vector<Offset> diag_pos;          // CSR index of diagonal entry (c, c)
    std::vector<Offset> face_own_nei_pos;  // CSR index of (owner, neighbor) for interior faces
    std::vector<Offset> face_nei_own_pos;  // CSR index of (neighbor, owner) for interior faces
  };

  struct HostMeshCache {
    Index n_cells{0};
    Index n_faces{0};
    Index n_int_faces{0};
    std::vector<Real> cell_vol, cell_cx, cell_cy, cell_cz;
    std::vector<Offset> cf_off;
    std::vector<Index> cf_ids;
    std::vector<int8_t> cf_sgn;
    std::vector<Index> f_own, f_nei;
    std::vector<int32_t> f_pat;
    std::vector<Real> f_cx, f_cy, f_cz;
    std::vector<Real> f_sx, f_sy, f_sz, f_area;
    std::vector<Real> f_dx, f_dy, f_dz, f_dmag;
    std::vector<Real> f_kx, f_ky, f_kz;
    std::vector<Real> f_dist, f_w;
  };

  /// Persistent Kokkos Device scratch Views for zero-allocation GPU/OpenMP hot loops.
  struct DeviceWorkBuffers {
    // Cell thermo-physical & rheology properties
    View1D<Real> rho_poly;
    View1D<Real> psi_poly;
    View1D<Real> beta_poly;
    View1D<Real> cp_cell;
    View1D<Real> k_cell;
    View1D<Real> eta_poly;

    // Velocity gradient & face shear-rate / viscosity buffers
    View1D<Vec3> grad_ux;
    View1D<Vec3> grad_uy;
    View1D<Vec3> grad_uz;
    View1D<Real> gd_face;
    View1D<Real> eta_face;
    View1D<Real> eta_tan_x;
    View1D<Real> eta_tan_y;
    View1D<Real> eta_tan_z;

    // MULES/VOF bounded clipping & limiter Views
    View1D<Real> phi_low;
    View1D<Real> P_plus;
    View1D<Real> P_minus;
    View1D<Real> R_plus;
    View1D<Real> R_minus;
    View1D<Real> anti_div;
    View1D<Real> rho_poly_old;
    View1D<Real> rho_poly_new;

    void allocate(Index n_cells, Index n_faces);
  };

  // Internal solver building blocks
  void build_mesh_cache_and_sparsity();
  linalg::CSRMatrix<Real> make_csr(const std::vector<Real>& vals) const;

  // Kokkos device-resident hot-loop kernels over FVMState Views
  void evaluate_cell_thermo_rheology_device(
      const std::vector<Real>& T,
      const std::vector<Real>& p,
      const std::vector<Real>& phi,
      const std::vector<Real>& gd_cell,
      bool cold_seed,
      Real omega_eta,
      bool multiphase_blend,
      bool update_rho_poly,
      Real T_melt_ref,
      Real eta_air_eff,
      std::vector<Real>& rho_poly,
      std::vector<Real>& rho_mix,
      std::vector<Real>& psi_poly,
      std::vector<Real>& beta_poly,
      std::vector<Real>& cp_cell,
      std::vector<Real>& k_cell,
      std::vector<Real>& eta_poly,
      std::vector<Real>& eta_mix);

  void evaluate_interior_face_viscosity_device(
      const std::vector<Real>& T,
      const std::vector<Real>& p,
      const std::vector<Real>& phi,
      const std::vector<Real>& gd_face,
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      bool cold_seed,
      Real omega_eta,
      bool do_tangent,
      bool multiphase_blend,
      Real T_melt_ref,
      Real eta_air_eff,
      std::vector<Real>& eta_face,
      std::vector<Real>* eta_tan_x = nullptr,
      std::vector<Real>* eta_tan_y = nullptr,
      std::vector<Real>* eta_tan_z = nullptr);

  void compute_cell_and_interior_shear_rate_device(
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      const std::vector<Vec3>& grad_ux,
      const std::vector<Vec3>& grad_uy,
      const std::vector<Vec3>& grad_uz,
      std::vector<Real>& gamma_dot_cell,
      std::vector<Real>& gamma_dot_face);

  void mules_limiter_and_clip_device(
      Real sub_dt,
      Real f1,
      const std::vector<Real>& rho_poly_old,
      const std::vector<Real>& rho_poly_new,
      const std::vector<Real>& phi_low,
      const std::vector<Real>& P_plus,
      const std::vector<Real>& P_minus,
      std::vector<Real>& R_plus,
      std::vector<Real>& R_minus,
      const std::vector<Real>* anti_div,
      std::vector<Real>* phi_out);

  // WLSQ gradient computation for scalar fields with configurable boundary treatment
  enum class GradBCType : uint8_t { ZeroGradSkip = 0, MirrorZeroGrad = 1, Dirichlet = 2 };
  void compute_scalar_grad_wlsq(
      const std::vector<Real>& field,
      const std::vector<GradBCType>& face_bc_type,
      const std::vector<Real>& face_bc_val,
      std::vector<Vec3>& grad) const;

  void compute_velocity_gradients_and_shear_rate(
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      const std::vector<PatchBC>& active_bcs,
      const std::vector<uint8_t>& vent_open,
      std::vector<Vec3>& grad_ux,
      std::vector<Vec3>& grad_uy,
      std::vector<Vec3>& grad_uz,
      std::vector<Real>& gamma_dot_cell,
      std::vector<Real>& gamma_dot_face,
      const std::vector<Real>* T_for_slip = nullptr,
      const std::vector<Real>* p_for_slip = nullptr);

  void compute_pressure_gradient(
      const std::vector<Real>& p,
      const std::vector<PatchBC>& active_bcs,
      const std::vector<uint8_t>& vent_open,
      std::vector<Vec3>& grad_p) const;

  void compute_temperature_gradient(
      const std::vector<Real>& T,
      const std::vector<PatchBC>& active_bcs,
      std::vector<Vec3>& grad_T) const;

  void solve_linear_system(
      const linalg::CSRMatrix<Real>& A,
      const std::vector<Real>& h_rhs,
      std::vector<Real>& h_x,
      bool is_symmetric_spd,
      Real rel_tol,
      bool allow_mixed_precision = false) const;

  // Single implicit energy solve step (transient if dt > 0, steady if dt <= 0)
  void solve_energy_equation(
      Real dt,
      bool include_convection,
      bool include_viscous_heating,
      bool include_compression_heating,
      const std::vector<PatchBC>& active_bcs,
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      const std::vector<Real>& p,
      const std::vector<Real>& p_old,
      const std::vector<Vec3>& grad_p,
      const std::vector<Real>& mdot_f,
      const std::vector<Real>& phi,
      const std::vector<Real>& rho,
      const std::vector<Real>& eta_poly,
      const std::vector<Real>& gamma_dot,
      const std::vector<Real>& T_old,
      std::vector<Real>& T,
      std::vector<uint8_t>& frozen);

  // Bounded compressive MULES/HRIC VOF advection with exact polymer mass conservation
  Real advect_vof_mules(
      Real dt,
      Real current_time,
      const std::vector<PatchBC>& active_bcs,
      const std::vector<uint8_t>& vent_open,
      const std::vector<Real>& G_f,
      const std::vector<Real>& rho_poly_old,
      const std::vector<Real>& rho_poly_new,
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      std::vector<Real>& phi,
      std::vector<Real>& fill_time,
      std::vector<Vec3>& arrival_dir,
      std::vector<Real>& weld_angle);

  void sync_state_to_device(
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      const std::vector<Real>& p,
      const std::vector<Real>& T,
      const std::vector<Real>& rho,
      const std::vector<Real>& eta,
      const std::vector<Real>& phi,
      const std::vector<Real>& phi_old,
      const std::vector<Real>& gamma_dot,
      const std::vector<Real>& fill_time,
      const std::vector<uint8_t>& frozen,
      const std::vector<Real>& weld_angle,
      const std::vector<uint8_t>& air_trap,
      const std::vector<Real>& mdot_f);

  const mesh::HybridMesh& mesh_;
  materials::PolymerMaterial material_;
  FillPackConfig config_;
  FVMState state_;
  std::vector<PatchBC> patch_bcs_;

  HostMeshCache m_;
  PrecomputedSparsity sparsity_;
  DeviceWorkBuffers dev_;
  Real total_volume_{0.0};
};

}  // namespace openmold::fvm
