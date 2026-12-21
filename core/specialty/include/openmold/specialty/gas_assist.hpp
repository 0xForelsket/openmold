#pragma once

#include <openmold/common/types.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/mesh.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace openmold::specialty {

enum class AssistFluidType : uint8_t {
  NitrogenGas = 0,  ///< Gas-Assist Injection Molding (GAIM)
  Water = 1,        ///< Water-Assist Injection Molding (WAIM)
};

/// 3-phase Kokkos SoA state for Gas-Assist / Water-Assist CLSVOF on HybridMesh.
/// Strictly maintains partition of unity: phi_p + phi_g + phi_a = 1, phi_k in [0, 1].
struct ThreePhaseCLSVOFState {
  Index num_cells{0};
  Index num_faces{0};

  // --- Conserved 3-phase volume fractions ---
  View1D<Real> phi_p;  ///< Polymer melt volume fraction in [0, 1]
  View1D<Real> phi_g;  ///< Assist fluid (gas/water) volume fraction in [0, 1]
  View1D<Real> phi_a;  ///< Cavity air volume fraction in [0, 1]

  // --- Coupled narrow-band Level-Set & CSF surface tension fields ---
  View1D<Real> psi_ls;   ///< Signed distance to assist-fluid bubble interface (phi_g = 0.5) [m]
  View1D<Real> nx;       ///< Interface unit normal x (from grad(psi_ls))
  View1D<Real> ny;       ///< Interface unit normal y
  View1D<Real> nz;       ///< Interface unit normal z
  View1D<Real> kappa;    ///< Mean curvature kappa = -div(n) [1/m]
  View1D<Real> f_sig_x;  ///< CSF surface tension volume force x = sigma * kappa * d(phi_g)/dx [N/m^3]
  View1D<Real> f_sig_y;  ///< CSF surface tension volume force y [N/m^3]
  View1D<Real> f_sig_z;  ///< CSF surface tension volume force z [N/m^3]

  // --- Hydrodynamic & thermal fields ---
  View1D<Real> ux;
  View1D<Real> uy;
  View1D<Real> uz;
  View1D<Real> p;        ///< Gauge pressure [Pa]
  View1D<Real> T;        ///< Temperature [K]
  View1D<Real> eta;      ///< Effective mixture viscosity [Pa*s]
  View1D<Real> rho;      ///< Effective mixture density [kg/m^3]
  View1D<Real> vol_flux; ///< Face volumetric flux G_f = u_f . S_f [m^3/s] (divergence-free)

  ThreePhaseCLSVOFState() = default;
  explicit ThreePhaseCLSVOFState(const mesh::HybridMesh& mesh) {
    allocate(mesh.num_cells(), mesh.num_faces());
  }

  void allocate(Index n_cells, Index n_faces);
  void initialize(Real phi_p0, Real phi_g0, Real phi_a0, Real T0, Real p0 = 0.0);

  std::vector<Real> host_phi_p() const;
  std::vector<Real> host_phi_g() const;
  std::vector<Real> host_phi_a() const;
  std::vector<Real> host_psi_ls() const;
  std::vector<Real> host_kappa() const;
  std::vector<Real> host_T() const;
  std::vector<Real> host_p() const;
  std::vector<Real> host_ux() const;
  std::vector<Real> host_uy() const;
  std::vector<Real> host_uz() const;
};

/// Configuration for 3-phase Gas-Assist / Water-Assist core-out simulation.
struct GasAssistConfig {
  AssistFluidType assist_type{AssistFluidType::NitrogenGas};

  // --- Phase physical properties ---
  Real rho_polymer{1050.0};    ///< Polymer density [kg/m^3]
  Real rho_assist{15.0};       ///< Assist fluid density [kg/m^3] (pressurized N2 ~15-100, water ~1000)
  Real rho_air{1.2};           ///< Cavity air density [kg/m^3]
  Real eta_polymer_hot{250.0}; ///< Reference hot-core polymer viscosity [Pa*s] (if simple Arrhenius)
  Real eta_polymer_cold{5e4};  ///< Cold frozen-skin viscosity cap [Pa*s]
  Real eta_assist{1.5};        ///< Effective assist-fluid viscosity [Pa*s] (stabilized contrast)
  Real eta_air{1.5};           ///< Effective cavity-air viscosity [Pa*s]
  bool use_opms_viscosity{false};  ///< Use PolymerMaterial Cross-WLF vs thermal Arrhenius law
  Real E_visc_arrhenius{3.5e4};    ///< Arrhenius activation energy for simple thermal viscosity [J/mol]

  Real cp_polymer{2000.0};
  Real k_polymer{0.22};
  Real cp_assist{1040.0};
  Real k_assist{0.03};
  Real cp_air{1005.0};
  Real k_air{0.026};

  Real surface_tension_sigma{0.032};  ///< Polymer-assist interfacial tension sigma [N/m]

  // --- Process recipe & boundary patches ---
  std::string polymer_gate_patch{"x_min"};
  std::string assist_pin_patch{"x_min"};
  std::string vent_patch{"x_max"};
  /// Optional radial pin aperture fraction on assist_pin_patch (r <= pin_radius_fraction * R_half).
  /// Cells outside this radius on the inlet patch act as solid wall during gas injection.
  Real pin_radius_fraction{0.55};

  Real T_melt{513.15};           ///< Polymer melt temperature [K]
  Real T_assist{323.15};         ///< Injected gas/water temperature [K]
  Real T_mold_wall{323.15};      ///< Cold mold wall temperature [K]
  Real T_no_flow{413.15};        ///< Polymer solidification / frozen-skin temperature [K]
  Real h_mold_wall{2000.0};      ///< Wall convective heat transfer coeff [W/(m^2*K)]

  Real short_shot_fill_fraction{0.72};  ///< Polymer short-shot volume fraction before gas delay
  Real P_polymer_inj{2.0e6};            ///< Polymer short-shot injection pressure [Pa]
  Real t_short_shot_delay{1.2};         ///< Dwell delay time before gas/water pin opens [s]
  Real P_assist_pin{1.2e6};             ///< Controlled gas/water injection pin pressure [Pa]
  Real P_vent{0.0};                     ///< Downstream cavity vent gauge pressure [Pa]
  Real t_assist_duration{1.5};          ///< Gas/water core-out injection duration [s]
  Real target_assist_fill_fraction{0.35}; ///< Stop early if assist-fluid volume fraction reaches target

  // --- Numerics & CLSVOF controls ---
  Real dt{0.01};                   ///< Base flow/thermal timestep [s]
  Real cfl_max{0.45};              ///< Max outflow CFL for 3-phase MULES sub-cycling
  Real compression_c_alpha{1.0};   ///< VOF compressive sharpening factor c_alpha in [0, 1.5]
  int simple_correctors{2};        ///< Momentum-pressure SIMPLE iterations per timestep
  int narrow_band_layers{5};       ///< Topological narrow-band width for CLSVOF re-distancing
  int redistance_every{2};         ///< Re-distance level set every N timesteps
  Real pcg_rel_tol{1e-11};         ///< Tight PCG tolerance for divergence-free flux conservation
  int pcg_max_iters{800};

  // --- Axial RWT post-processing ---
  int channel_axis{0};             ///< Primary flow axis: 0=X, 1=Y, 2=Z
  int rwt_num_stations{10};        ///< Number of axial stations for RWT profile
};

/// Residual Wall Thickness (RWT) measurement at one axial station along the channel.
struct RWTStation {
  Real axial_pos_m{0.0};
  Real polymer_fraction{0.0};  ///< Cross-sectional polymer fraction f_p = V_p / V_bin
  Real assist_fraction{0.0};   ///< Cross-sectional assist-fluid fraction f_g = V_g / V_bin
  Real air_fraction{0.0};      ///< Cross-sectional air fraction f_a = V_a / V_bin
  Real rwt_radial{0.0};        ///< Tube/rib Residual Wall Thickness Ratio: t_wall / R = 1 - sqrt(f_g)
  Real rwt_slit{0.0};          ///< Planar-slit RWT ratio: 2 * t_wall / H = f_p
};

/// Conservation, boundedness, and RWT summary returned by GasAssistSolver.
struct GasAssistResult {
  bool converged{false};
  int total_steps{0};
  Real final_time_s{0.0};

  // Strict Tier-2 conservation & boundedness diagnostics
  Real max_partition_unity_error{0.0};  ///< max_c |phi_p + phi_g + phi_a - 1|
  Real min_phi_observed{0.0};           ///< min_{c,k} phi_k (must be >= 0)
  Real max_phi_observed{1.0};           ///< max_{c,k} phi_k (must be <= 1)
  Real polymer_mass_error{0.0};         ///< Relative polymer volume/mass conservation error
  Real assist_mass_error{0.0};          ///< Relative assist-fluid volume/mass conservation error
  Real air_mass_error{0.0};             ///< Relative air volume/mass conservation error
  Real max_mass_error{0.0};             ///< Max conservation error across all 3 phases

  // Physical core-out metrics
  Real final_polymer_fill_fraction{0.0};
  Real final_assist_volume_fraction{0.0};
  Real final_air_volume_fraction{0.0};
  Real gas_penetration_length_m{0.0};
  Real gas_penetration_fraction{0.0};
  Real mean_rwt_radial{0.0};            ///< Mean RWT = t_wall / R across developed gas-cored stations
  Real min_rwt_radial{0.0};
  Real max_rwt_radial{0.0};
  std::vector<RWTStation> rwt_profile;
};

/// Boundary inflow composition callback/tag for 3-phase MULES transport.
struct BoundaryPhaseInflow {
  int32_t patch_id{-1};
  Real phi_p{0.0};
  Real phi_g{0.0};
  Real phi_a{1.0};
};

/**
 * 3-Phase Gas-Assist / Water-Assist CLSVOF Solver on HybridMesh.
 *
 * Implements:
 *  - Conservative 3-phase bounded MULES volume fraction transport with synchronized
 *    face flux limiters guaranteeing exact partition of unity (phi_p + phi_g + phi_a = 1),
 *    strict [0, 1] boundedness, and machine-precision phase conservation.
 *  - Narrow-band signed-distance level-set re-distancing from the phi_g = 0.5 isosurface,
 *    smooth WLSQ unit normals n, mean curvature kappa = -div(n), and CSF surface tension
 *    f_sigma = sigma * kappa * grad(phi_g).
 *  - Variable-viscosity creeping-flow momentum + Rhie-Chow pressure-projection + implicit
 *    thermal conduction/advection with pressure-controlled assist pin BC after short-shot delay,
 *    simulating hollow core-out and computing Residual Wall Thickness Ratio (RWT).
 */
class GasAssistSolver {
 public:
  explicit GasAssistSolver(const mesh::HybridMesh& mesh);

  /// Conservative 3-phase bounded MULES transport step given a divergence-free face flux G_f.
  /// Accumulates net boundary outflow (outflow positive, inflow negative) for each phase in
  /// boundary_outflow_vol[3] = {V_p, V_g, V_a} for exact mass conservation verification.
  void transport_three_phase_mules(
      const View1D<Real>& face_vol_flux,
      Real dt,
      Real cfl_max,
      Real compression_c_alpha,
      const std::vector<BoundaryPhaseInflow>& inflow_bcs,
      ThreePhaseCLSVOFState& state,
      Real boundary_outflow_vol[3]) const;

  /// Narrow-band signed-distance level-set re-distancing of the assist-fluid bubble (phi_g = 0.5).
  void redistance_level_set(
      ThreePhaseCLSVOFState& state, int narrow_band_layers = 5) const;

  /// Compute smooth unit normals n = grad(psi_ls)/|grad(psi_ls)|, curvature kappa = -div(n),
  /// and CSF surface tension volume force f_sigma = sigma * kappa * grad(phi_g).
  void compute_curvature_and_csf(
      ThreePhaseCLSVOFState& state, Real sigma) const;

  /// Compute Residual Wall Thickness Ratio (RWT) profile along the specified channel axis.
  std::vector<RWTStation> compute_rwt_profile(
      const ThreePhaseCLSVOFState& state, int channel_axis, int num_stations) const;

  /// Run full 3-phase GAIM / WAIM short-shot + delay cooling + pressure-controlled core-out.
  GasAssistResult run_core_out(
      const materials::PolymerMaterial& polymer_mat,
      const GasAssistConfig& cfg,
      ThreePhaseCLSVOFState& state) const;

 private:
  const mesh::HybridMesh& mesh_;
};

}  // namespace openmold::specialty
