#pragma once

#include <openmold/common/types.hpp>
#include <openmold/cooling/pipe_network.hpp>
#include <openmold/mesh/mesh.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace openmold::cooling {

/// Single flat constant-element boundary triangle panel for 3D Laplace BEM.
struct BEMPanel {
  Vec3 v0{};
  Vec3 v1{};
  Vec3 v2{};
  Vec3 centroid{};
  Vec3 normal{};      ///< Outward unit normal pointing out of the conducting solid domain.
  Real area{0.0};
  Real diameter{0.0}; ///< Maximum edge length of the triangle.
  int32_t patch_id{0};
};

/// Watertight boundary triangle mesh with named patches for 3D BEM mold cooling.
class BEMSurfaceMesh {
 public:
  BEMSurfaceMesh() = default;

  int32_t register_patch(const std::string& name);
  int32_t patch_id(const std::string& name) const;
  Index add_triangle(const Vec3& v0, const Vec3& v1, const Vec3& v2, int32_t patch_id = 0);

  Index num_panels() const noexcept { return static_cast<Index>(panels_.size()); }
  const std::vector<BEMPanel>& panels() const noexcept { return panels_; }
  const std::vector<std::string>& patch_names() const noexcept { return patch_names_; }

  Real total_area() const noexcept;
  Real signed_volume() const noexcept;

  /// Extract a watertight triangulated boundary surface mesh (with identical patch IDs and
  /// outward normals) from any finalized openmold::mesh::HybridMesh.
  static BEMSurfaceMesh from_hybrid_mesh_boundary(const mesh::HybridMesh& mesh);

  /// Build a watertight triangulated box [0, lx] x [0, ly] x [0, lz] with 6 named patches:
  /// x_min, x_max, y_min, y_max, z_min, z_max.
  static BEMSurfaceMesh make_box(Real lx, Real ly, Real lz, int nx, int ny, int nz);

 private:
  std::vector<BEMPanel> panels_;
  std::vector<std::string> patch_names_;
};

enum class BEMBCType : uint8_t {
  Dirichlet = 0,  ///< Fixed surface temperature T [K].
  Neumann = 1,    ///< Prescribed inward heat flux q''_in = k * dT/dn [W/m^2].
  Robin = 2,      ///< Convective cooling/exterior BC: -k * dT/dn = h * (T - T_inf).
};

struct BEMPatchBC {
  BEMBCType type{BEMBCType::Neumann};
  Real temperature_K{313.15};  ///< Fixed T (Dirichlet) or ambient/coolant T_inf (Robin).
  Real heat_flux_in{0.0};      ///< Prescribed inward heat flux q''_in [W/m^2] (Neumann).
  Real htc{0.0};               ///< Convective HTC h [W/(m^2*K)] (Robin).

  /// Optional spatially varying callbacks evaluated at panel centroid.
  std::function<Real(const Vec3&)> temp_fn;
  std::function<Real(const Vec3&)> flux_fn;
  std::function<std::pair<Real, Real>(const Vec3&)> robin_fn;

  static BEMPatchBC make_dirichlet(Real T_K) {
    BEMPatchBC bc;
    bc.type = BEMBCType::Dirichlet;
    bc.temperature_K = T_K;
    return bc;
  }
  static BEMPatchBC make_neumann(Real q_in_W_m2) {
    BEMPatchBC bc;
    bc.type = BEMBCType::Neumann;
    bc.heat_flux_in = q_in_W_m2;
    return bc;
  }
  static BEMPatchBC make_robin(Real h_W_m2K, Real T_inf_K) {
    BEMPatchBC bc;
    bc.type = BEMBCType::Robin;
    bc.htc = h_W_m2K;
    bc.temperature_K = T_inf_K;
    return bc;
  }
};

struct BEMOptions {
  bool enable_hmatrix{true};    ///< Use hierarchical tree + ACA low-rank compression (O(N log N)).
  int leaf_size{16};            ///< Maximum panels per cluster-tree leaf.
  Real eta_admissibility{2.0};  ///< Hackbusch admissibility: min(diam_t, diam_s) <= eta * dist(t, s).
  Real aca_tol{1e-5};           ///< Relative Frobenius tolerance for ACA far-field compression.
  int max_aca_rank{24};         ///< Cap on low-rank approximation rank (falls back to dense if exceeded).
  int fgmres_restart{50};
  int fgmres_max_iters{300};
  Real fgmres_rel_tol{1e-9};
  Real fgmres_abs_tol{1e-13};
};

struct BEMCompressionStats {
  Index num_panels{0};
  int num_tree_nodes{0};
  int num_dense_blocks{0};
  int num_lowrank_blocks{0};
  int max_rank{0};
  Real avg_rank{0.0};
  size_t dense_entries_uncompressed{0};
  size_t compressed_entries_G{0};
  size_t compressed_entries_H{0};
  Real compression_ratio_G{1.0};
  Real compression_ratio_H{1.0};
};

struct BEMPatchSummary {
  Real area_m2{0.0};
  Real mean_temp_K{0.0};
  Real min_temp_K{0.0};
  Real max_temp_K{0.0};
  Real total_heat_in_W{0.0};
  Real mean_flux_in_W_m2{0.0};
};

struct BEMSolveResult {
  bool converged{false};
  int fgmres_iterations{0};
  Real relative_residual{0.0};
  Real net_heat_balance_W{0.0};         ///< Integral of q''_in over closed surface (0 at equilibrium).
  std::vector<Real> panel_temp_K;       ///< Solved surface temperature T_i [K] on each panel.
  std::vector<Real> panel_dTdn;         ///< Solved outward normal derivative dT/dn_i [K/m].
  std::vector<Real> panel_flux_in_W_m2; ///< Solved inward heat flux q''_in = k * dT/dn_i [W/m^2].
  BEMCompressionStats stats;
};

/**
 * Accelerated 3D Laplace Boundary Element Method (BEM) Solver for mold-mesh-free cooling.
 *
 * Solves steady heat conduction div(k * grad(T)) = 0 inside a homogeneous mold domain
 * using constant-element collocation on watertight boundary triangle meshes:
 *   - Exact analytical singular self-integrals & Wilton / van Oosterom-Strackee analytical
 *     near-field integrals + 7-point / 3-point Dunavant Gauss quadrature for far panels.
 *   - Geometry-only hierarchical cluster tree (KD-tree) + partial-pivoting Adaptive Cross
 *     Approximation (ACA) H-matrix compression of single-layer G and double-layer H
 *     operators (O(N log N) storage and MatVec, amortized across BCs / cooling iterations!).
 *   - Leaf-block-Jacobi preconditioned Flexible GMRES (FGMRES) solver.
 */
class BEMSolver {
 public:
  BEMSolver(BEMSurfaceMesh surface, Real conductivity_k, BEMOptions opts = {});

  /// Set boundary condition for a surface patch by patch ID or patch name.
  void set_patch_bc(int32_t patch_id, BEMPatchBC bc);
  void set_patch_bc(const std::string& patch_name, BEMPatchBC bc);

  /// Set thermal conductivity k [W/(m*K)] (does NOT require rebuilding H-matrix geometry!).
  void set_conductivity(Real k);

  /// Build or rebuild the geometry-only hierarchical G and H operators (called automatically
  /// on first solve; exposed so callers can benchmark setup vs amortized solve time).
  void build_operators();

  /// Solve the boundary integral system using block-Jacobi preconditioned FGMRES.
  BEMSolveResult solve();

  /// Evaluate exact analytical single-layer G_j(x) and double-layer H_j(x) panel integrals
  /// at an arbitrary point x (exposed for unit verification and interior point evaluation).
  static std::pair<Real, Real> integrate_panel_exact(const Vec3& x, const BEMPanel& panel);

  /// Evaluate temperature T(x) at an arbitrary interior point x inside the mold domain
  /// via Green's third identity using solved boundary (T, dT/dn).
  Real evaluate_interior_temperature(const Vec3& x, const BEMSolveResult& sol) const;

  /// Compute area-weighted surface temperature and total heat transfer on a patch.
  BEMPatchSummary compute_patch_summary(const BEMSolveResult& sol, int32_t patch_id) const;
  BEMPatchSummary compute_patch_summary(const BEMSolveResult& sol,
                                        const std::string& patch_name) const;

  const BEMSurfaceMesh& surface() const noexcept { return surface_; }
  const BEMCompressionStats& stats() const noexcept { return stats_; }

 private:
  struct AABB {
    Vec3 min_pt{1e30, 1e30, 1e30};
    Vec3 max_pt{-1e30, -1e30, -1e30};
    void expand(const Vec3& p) noexcept;
    Real diameter() const noexcept;
    Real dist_to(const AABB& o) const noexcept;
  };

  struct ClusterNode {
    AABB bbox;
    Index begin{0};
    Index end{0};
    int left{-1};
    int right{-1};
    bool is_leaf() const noexcept { return left < 0 && right < 0; }
  };

  struct DenseBlock {
    int target_node{0};
    int source_node{0};
    Index row_begin{0}, row_end{0};
    Index col_begin{0}, col_end{0};
    std::vector<Real> G_data;
    std::vector<Real> H_data;
  };

  struct LowRankBlock {
    Index row_begin{0}, row_end{0};
    Index col_begin{0}, col_end{0};
    int rank_G{0};
    std::vector<Real> U_G;  // rows x rank_G
    std::vector<Real> V_G;  // cols x rank_G
    int rank_H{0};
    std::vector<Real> U_H;  // rows x rank_H
    std::vector<Real> V_H;  // cols x rank_H
  };

  int build_cluster_tree(Index begin, Index end);
  void build_block_tree(int t_node, int s_node);
  std::pair<Real, Real> eval_entry(Index perm_i, Index perm_j) const;

  void apply_G(const std::vector<Real>& x_perm, std::vector<Real>& y_perm) const;
  void apply_H(const std::vector<Real>& x_perm, std::vector<Real>& y_perm) const;

  BEMSurfaceMesh surface_;
  Real k_{29.0};
  BEMOptions opts_;
  std::map<int32_t, BEMPatchBC> patch_bcs_;

  bool operators_built_{false};
  std::vector<Index> perm_;       ///< Cluster-tree permutation: perm_[p] = original panel index.
  std::vector<Index> inv_perm_;   ///< Inverse permutation: inv_perm_[orig] = permuted index.
  std::vector<ClusterNode> tree_;
  std::vector<int> leaf_nodes_;
  std::vector<DenseBlock> dense_blocks_;
  std::vector<int> self_leaf_block_idx_;  ///< Maps leaf index -> index in dense_blocks_.
  std::vector<LowRankBlock> lowrank_blocks_;
  BEMCompressionStats stats_;
};

}  // namespace openmold::cooling
