#pragma once

#include <openmold/common/types.hpp>
#include <openmold/cooling/pipe_network.hpp>
#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/linalg/sparse_matrix.hpp>
#include <openmold/mesh/mesh.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace openmold::cooling {

/// Isotropic solid/polymer thermal properties for a CHT material region (SI units).
struct ThermalMaterial {
  std::string name{"P20_Steel"};
  Real k{29.0};        ///< Thermal conductivity [W/(m*K)].
  Real rho{7850.0};    ///< Mass density [kg/m^3].
  Real cp{460.0};      ///< Specific heat capacity [J/(kg*K)].

  Real alpha() const noexcept { return k / std::max(rho * cp, 1e-30); }

  static ThermalMaterial p20_steel() { return {"P20_Steel", 29.0, 7850.0, 460.0}; }
  static ThermalMaterial h13_steel() { return {"H13_Steel", 24.3, 7800.0, 460.0}; }
  static ThermalMaterial becu_insert() { return {"BeCu_Insert", 115.0, 8250.0, 420.0}; }
  static ThermalMaterial polymer_abs() { return {"ABS_Polymer", 0.19, 1040.0, 1800.0}; }
  static ThermalMaterial polymer_pp() { return {"PP_Polymer", 0.22, 905.0, 2100.0}; }
};

enum class ThermalBCType : uint8_t {
  Adiabatic = 0,    ///< Zero normal heat flux (homogeneous Neumann).
  Dirichlet = 1,    ///< Fixed wall temperature T_w [K].
  Neumann = 2,      ///< Prescribed inward heat flux q''_in [W/m^2] (+ into domain).
  Robin = 3,        ///< Convective (+ optional linearized radiative) BC: q''_out = h*(T_w - T_inf).
  PipeCoupled = 4,  ///< Robin BC automatically coupled to a PipeNetwork segment (h_c, T_coolant(s)).
};

struct ThermalPatchBC {
  ThermalBCType type{ThermalBCType::Adiabatic};
  Real temperature_K{313.15};   ///< Fixed T_w (Dirichlet) or T_inf (Robin).
  Real heat_flux_in{0.0};       ///< Prescribed inward heat flux [W/m^2] (Neumann).
  Real htc{0.0};                ///< Convective heat transfer coefficient h [W/(m^2*K)] (Robin).
  Real emissivity{0.0};         ///< Optional surface emissivity for linearized radiation (0 = off).
  Index pipe_segment_id{-1};    ///< Segment index in PipeNetwork (PipeCoupled).

  /// Optional spatially varying overrides (used when non-empty).
  std::function<Real(const Vec3&)> temp_fn;
  std::function<Real(const Vec3&)> flux_fn;
  /// Returns {htc, T_inf} at face centroid.
  std::function<std::pair<Real, Real>(const Vec3&)> robin_fn;

  static ThermalPatchBC make_adiabatic() { return {}; }
  static ThermalPatchBC make_dirichlet(Real T_K) {
    ThermalPatchBC bc;
    bc.type = ThermalBCType::Dirichlet;
    bc.temperature_K = T_K;
    return bc;
  }
  static ThermalPatchBC make_neumann(Real q_in_W_m2) {
    ThermalPatchBC bc;
    bc.type = ThermalBCType::Neumann;
    bc.heat_flux_in = q_in_W_m2;
    return bc;
  }
  static ThermalPatchBC make_robin(Real h_W_m2K, Real T_inf_K, Real eps = 0.0) {
    ThermalPatchBC bc;
    bc.type = ThermalBCType::Robin;
    bc.htc = h_W_m2K;
    bc.temperature_K = T_inf_K;
    bc.emissivity = eps;
    return bc;
  }
  static ThermalPatchBC make_pipe_coupled(Index seg_id) {
    ThermalPatchBC bc;
    bc.type = ThermalBCType::PipeCoupled;
    bc.pipe_segment_id = seg_id;
    return bc;
  }
};

struct CHTOptions {
  linalg::AMGOptions amg_opts{};
  linalg::SolverOptions pcg_opts{500, 1e-11, 1e-14, 30};
  int nonortho_correctors{2};          ///< Deferred non-orthogonal flux correctors (0 on pure hex).
  int max_pipe_coupling_iters{15};     ///< Outer CHT <-> PipeNetwork coupling iterations.
  Real pipe_coupling_tol_K{1e-4};      ///< Convergence tol on coolant temperature [K].
  Real pipe_coupling_rel_flux_tol{1e-5};
};

struct CHTSolveResult {
  bool converged{false};
  int linear_iterations{0};
  int coupling_iterations{0};
  Real relative_residual{0.0};
  Real min_temp_K{0.0};
  Real max_temp_K{0.0};
  View1D<Real> temperature;            ///< Cell-centered temperature field on device [K].
  std::vector<Real> host_temperature;  ///< Host copy of cell-centered temperature [K].
};

struct PatchThermalSummary {
  Real area_m2{0.0};
  Real mean_surface_temp_K{0.0};
  Real min_surface_temp_K{0.0};
  Real max_surface_temp_K{0.0};
  Real total_heat_in_W{0.0};           ///< Positive = net heat entering domain through patch.
  Real mean_flux_in_W_m2{0.0};
  std::vector<Index> face_ids;
  std::vector<Real> face_surface_temp_K;
  std::vector<Real> face_flux_in_W_m2;
};

struct InterfaceThermalSummary {
  int num_faces{0};
  Real area_m2{0.0};
  Real mean_temp_region_a_K{0.0};      ///< Extrapolated interface temperature on side A.
  Real mean_temp_region_b_K{0.0};      ///< Extrapolated interface temperature on side B.
  Real mean_temp_jump_K{0.0};          ///< T_side_A - T_side_B [K] (= q'' * R_c).
  Real mean_flux_a_to_b_W_m2{0.0};     ///< Heat flux from region A to region B [W/m^2].
  Real total_heat_a_to_b_W{0.0};
};

/// Configuration for a single transient injection-molding thermal cycle (closed + open mold).
struct MoldingCycleSpec {
  int32_t polymer_region_id{1};        ///< Region ID representing the injected polymer cavity.
  Real melt_temp_K{513.15};            ///< Fresh polymer melt temperature at t = 0 [K].
  Real t_closed_s{16.0};               ///< Closed-mold fill + pack + cooling duration [s].
  Real t_open_s{4.0};                  ///< Open-mold ejection & reset duration [s].
  int n_steps_closed{16};              ///< Implicit BDF1 substeps during closed phase.
  int n_steps_open{4};                 ///< Implicit BDF1 substeps during open phase.
  Real open_conv_htc{18.0};            ///< Natural convection h on opened cavity wall [W/(m^2*K)].
  Real open_emissivity{0.35};          ///< Mold steel emissivity during open-mold radiation.
  Real ambient_temp_K{298.15};         ///< Shop ambient air temperature [K].
  /// Optional shrinkage air-gap contact resistance R_c [m^2*K/W] applied after t_airgap_onset_s.
  Real airgap_Rc{0.0};
  Real t_airgap_onset_s{1e30};
};

/**
 * 3D Multi-Region Cell-Centered FVM Conjugate Heat Transfer (CHT) Solver.
 *
 * Features:
 * - Multi-region material properties (mold steel P20/H13, BeCu inserts, polymer part)
 *   on any openmold::mesh::HybridMesh (Hex, Tet, Prism, Pyramid).
 * - Exact harmonic-weighted face conductivity across heterogeneous material interfaces
 *   with configurable interfacial thermal contact resistance R_c (air gap / insert seam).
 * - Dirichlet, Neumann, Robin (convection + linearized radiation), and direct 1D
 *   PipeNetwork-coupled cooling channel boundary conditions.
 * - Cycle-averaged steady CHT and transient cyclic closed/open-mold stepping solved via
 *   openmold::linalg::AnisotropicAMG + PCG.
 */
class CHTSolver {
 public:
  explicit CHTSolver(const mesh::HybridMesh& mesh);

  /// Register a material for region_id (e.g., 0 = P20 steel, 1 = BeCu insert / polymer).
  void set_region_material(int32_t region_id, const ThermalMaterial& mat);

  /// Assign per-cell region IDs (length must equal mesh.num_cells()).
  void set_cell_regions(std::vector<int32_t> cell_region_ids);

  /// Convenience helper: assign region_id to all cells whose centroid satisfies predicate.
  void assign_region_by_predicate(int32_t region_id,
                                  const std::function<bool(const Vec3&)>& pred);

  /// Configure interfacial thermal contact resistance R_c [m^2*K/W] between two regions
  /// (symmetric in region_a, region_b). Models polymer air-gap shrinkage or insert contact seams.
  void set_interface_contact_resistance(int32_t region_a, int32_t region_b, Real R_c_m2K_W);

  /// Set boundary condition for a mesh patch by patch ID or patch name.
  void set_patch_bc(int32_t patch_id, ThermalPatchBC bc);
  void set_patch_bc(const std::string& patch_name, ThermalPatchBC bc);

  /// Optional volumetric heat source [W/m^3] per cell.
  void set_volumetric_source(std::vector<Real> q_vol_W_m3);

  /// Solve steady cycle-averaged 3D CHT problem via AnisotropicAMG + PCG.
  CHTSolveResult solve_steady(const CHTOptions& opts = {},
                              const PipeNetwork* pipe_net = nullptr,
                              const PipeNetworkResult* pipe_state = nullptr) const;

  /// Solve fully coupled steady 3D CHT <-> 1D PipeNetwork system, iterating channel wall
  /// heat loads into PipeNetwork::solve_thermal and updating axial T_coolant(s) until converged.
  CHTSolveResult solve_coupled_steady(const PipeNetwork& pipe_net,
                                      const CoolantProperties& fluid,
                                      PipeNetworkResult& pipe_result,
                                      const CHTOptions& opts = {},
                                      const PipeNetworkOptions& pipe_opts = {}) const;

  /// Advance one implicit BDF1 transient CHT step of size dt [s] in-place on T_host
  /// (using AnisotropicAMG + PCG).
  linalg::SolveResult step_transient(std::vector<Real>& T_host,
                                     Real dt_s,
                                     const CHTOptions& opts = {},
                                     const PipeNetwork* pipe_net = nullptr,
                                     const PipeNetworkResult* pipe_state = nullptr,
                                     Real extra_polymer_mold_Rc = 0.0,
                                     int32_t polymer_region_id = -1) const;

  /// Run one complete transient injection-molding cycle (closed mold + open mold)
  /// mapping start-of-cycle mold-cell temperatures -> end-of-cycle mold-cell temperatures.
  /// Returns the updated mold-only temperature vector (ordered by mold_cell_indices()).
  std::vector<Real> run_molding_cycle(const std::vector<Real>& T_mold_start,
                                      const MoldingCycleSpec& cycle_spec,
                                      const CHTOptions& opts = {},
                                      const PipeNetwork* pipe_net = nullptr,
                                      const PipeNetworkResult* pipe_state = nullptr) const;

  /// Indices of all cells not belonging to polymer_region_id (mold steel / inserts).
  std::vector<Index> mold_cell_indices(int32_t polymer_region_id) const;

  /// Extract exact reconstructed boundary surface temperatures and heat fluxes on a patch.
  PatchThermalSummary compute_patch_summary(const std::vector<Real>& T_host,
                                            int32_t patch_id,
                                            const PipeNetwork* pipe_net = nullptr,
                                            const PipeNetworkResult* pipe_state = nullptr) const;
  PatchThermalSummary compute_patch_summary(const std::vector<Real>& T_host,
                                            const std::string& patch_name,
                                            const PipeNetwork* pipe_net = nullptr,
                                            const PipeNetworkResult* pipe_state = nullptr) const;

  /// Extract exact extrapolated interface temperatures, jump, and flux across two regions.
  InterfaceThermalSummary compute_interface_summary(const std::vector<Real>& T_host,
                                                    int32_t region_a,
                                                    int32_t region_b) const;

  const std::vector<int32_t>& cell_regions() const noexcept { return cell_regions_; }

 private:
  struct HostMeshCache {
    Index n_cells{0};
    Index n_faces{0};
    std::vector<Offset> cf_off;
    std::vector<Index> cf_ids;
    std::vector<int8_t> cf_sgn;
    std::vector<Index> f_own;
    std::vector<Index> f_nei;
    std::vector<int32_t> f_pat;
    std::vector<Real> f_cx, f_cy, f_cz;
    std::vector<Real> f_area, f_dmag, f_dist, f_w;
    std::vector<Real> f_kx, f_ky, f_kz;
    bool has_nonortho{false};
  };

  Real lookup_contact_resistance(int32_t ra, int32_t rb) const noexcept;
  const ThermalMaterial& region_material(int32_t rid) const;

  /// Evaluate effective (h_eff, T_inf) for a Robin or PipeCoupled boundary face.
  std::pair<Real, Real> evaluate_robin_face(const ThermalPatchBC& bc,
                                            const Vec3& face_centroid,
                                            Real T_cell_est,
                                            const PipeNetwork* pipe_net,
                                            const PipeNetworkResult* pipe_state) const;

  /// Assemble SPD FVM matrix and RHS for either steady (dt <= 0) or implicit BDF1 (dt > 0).
  void assemble_system(linalg::CSRMatrix<Real>& A,
                       std::vector<Real>& rhs,
                       const std::vector<Real>* T_old,
                       Real dt_s,
                       const PipeNetwork* pipe_net,
                       const PipeNetworkResult* pipe_state,
                       Real extra_polymer_mold_Rc = 0.0,
                       int32_t polymer_region_id = -1) const;

  const mesh::HybridMesh& mesh_;
  HostMeshCache cache_;
  std::vector<int32_t> cell_regions_;
  std::map<int32_t, ThermalMaterial> materials_;
  std::map<std::pair<int32_t, int32_t>, Real> contact_resistances_;
  std::map<int32_t, ThermalPatchBC> patch_bcs_;
  std::vector<Real> vol_source_;
};

}  // namespace openmold::cooling
