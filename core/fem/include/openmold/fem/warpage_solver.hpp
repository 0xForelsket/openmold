#pragma once

#include <openmold/common/types.hpp>
#include <openmold/fem/elements.hpp>
#include <openmold/fem/viscoelastic.hpp>
#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/block_amg.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/linalg/sparse_matrix.hpp>
#include <openmold/mesh/mesh.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace openmold::fem {

// ============================================================================
// Boundary Conditions, Loads & Solver Configuration
// ============================================================================

/// Essential (Dirichlet) boundary condition on a single nodal displacement component.
struct DirichletBC {
  Index node{0};
  int component{0};  ///< 0 = ux, 1 = uy, 2 = uz
  Real value{0.0};
};

/// Patch-based Dirichlet constraint: constrains selected components on all nodes
/// belonging to a named HybridMesh boundary patch (e.g., "x_min", "z_min").
struct PatchDirichletBC {
  std::string patch_name;
  bool fix_x{true};
  bool fix_y{true};
  bool fix_z{true};
  Vec3 value{0.0, 0.0, 0.0};
};

/// External point load applied at a mesh node.
struct NodalForce {
  Index node{0};
  Vec3 force{0.0, 0.0, 0.0};
};

/// Uniform traction vector [Pa = N/m^2] applied over a named boundary patch.
struct PatchTraction {
  std::string patch_name;
  Vec3 traction{0.0, 0.0, 0.0};
};

enum class LinearSolverType {
  Auto,                   ///< Primary: 3x3 rigid-body BlockElasticityAMG + PCG; SkylineLDLT fallback if non-SPD
  BlockAMG,               ///< Strictly 3x3 rigid-body openmold::linalg::BlockElasticityAMG + solve_pcg
  AMG_PCG,                ///< Strictly scalar openmold::linalg::AnisotropicAMG + solve_pcg
  DirectLDLT,             ///< Reverse Cuthill-McKee sparse/profile symmetric LDL^T direct solver
  SkylineLDLT = DirectLDLT///< Alias for RCM Skyline LDL^T exact reference / small-mesh solver
};

struct WarpageSolverOptions {
  ElementOptions elem_opts;
  LinearSolverType linear_solver{LinearSolverType::Auto};
  linalg::BlockAMGOptions block_amg_opts{};
  linalg::AMGOptions amg_opts{};
  linalg::SolverOptions krylov_opts{1500, 1e-10, 1e-14, 40};

  /// Use Kokkos-parallel atomic-free element evaluation + parallel CSR row gather.
  bool parallel_assembly{true};

  /// Automatically apply 3-2-1 kinematic stabilization when no Dirichlet BCs are provided
  /// (eliminates all 6 rigid-body modes with zero constraint stress under free expansion).
  bool auto_321_stabilization{true};
};

struct NonlinearSolverOptions {
  WarpageSolverOptions base;
  int num_load_steps{10};          ///< Initial number of load increments from lambda=0 to 1
  int max_newton_iters{25};        ///< Max Newton-Raphson iterations per load step
  int max_step_bisections{8};      ///< Max adaptive load-step halvings on non-convergence
  Real rel_force_tol{1e-7};        ///< Relative residual norm tolerance ||r|| / ||f||
  Real rel_disp_tol{1e-7};         ///< Relative increment tolerance ||du|| / ||u||
  bool use_line_search{true};      ///< Backtracking line search for robust convergence
  /// Optional geometric imperfection amplitude (applied as tiny perturbation load along Z
  /// during the first steps to trigger bifurcation on perfectly flat buckling plates).
  Real imperfection_force{0.0};
};

struct BucklingOptions {
  WarpageSolverOptions base;
  int num_modes{2};          ///< Number of lowest positive buckling modes to compute
  int subspace_size{0};      ///< Subspace dimension p (0 => auto max(2*num_modes, num_modes+6))
  int max_subspace_iters{60};///< Maximum Bathe subspace iterations
  Real eig_tol{1e-7};        ///< Relative eigenvalue convergence tolerance
};

// ============================================================================
// Problem Specification & Results
// ============================================================================

/// Complete structural warpage / buckling problem inputs mapped 1-to-1 to mesh cells.
struct WarpageProblem {
  /// Per-cell 6x6 symmetric positive-definite anisotropic stiffness C_eff (size = num_cells).
  std::vector<Mat66> cell_C;
  /// Per-cell 6-component thermal / shrinkage / cure incompatible strain eps_0 (size = num_cells).
  std::vector<Vec6> cell_eps0;
  /// Optional per-cell frozen-in residual stress sigma_0 [Pa] (empty or size = num_cells).
  std::vector<Vec6> cell_sigma0;

  /// Boundary conditions and external loads.
  std::vector<DirichletBC> dirichlet_bcs;
  std::vector<PatchDirichletBC> patch_bcs;
  std::vector<NodalForce> nodal_forces;
  std::vector<PatchTraction> patch_tractions;

  /// Helper to fill uniform isotropic stiffness and thermal strain on a mesh of n_cells.
  static WarpageProblem make_uniform_isotropic(
      Index n_cells, Real E, Real nu, const Vec6& eps0 = zero_vec6());
};

/// Output of Mode A (linear) or Mode B (nonlinear) warpage analysis.
struct WarpageResult {
  bool converged{false};
  int linear_iterations{0};
  int nonlinear_iterations{0};
  int load_steps_completed{0};
  Real final_relative_residual{0.0};
  std::string solver_used;

  /// Nodal displacements [m] (size = num_nodes).
  std::vector<Real> ux;
  std::vector<Real> uy;
  std::vector<Real> uz;

  /// Per-cell volume-averaged Voigt strain and stress (size = num_cells).
  std::vector<Vec6> cell_strain;
  std::vector<Vec6> cell_stress;
  std::vector<Real> cell_von_mises;

  /// Summary metrics.
  Real max_displacement{0.0};
  Real max_von_mises{0.0};

  /// Nodes selected by automatic 3-2-1 kinematic stabilization (-1 if not used).
  std::array<Index, 3> stab_nodes{-1, -1, -1};
};

/// Output of linearized eigenvalue buckling analysis (K_M * phi = -lambda * K_G * phi).
struct BucklingResult {
  bool converged{false};
  int subspace_iterations{0};
  /// Reference linear static displacement used to compute pre-buckling stress.
  WarpageResult prebuckling;
  /// Critical buckling load factors sorted ascending (smallest positive lambda first).
  std::vector<Real> load_factors;
  /// Corresponding K_M-normalized buckling mode shapes (each of size 3 * num_nodes).
  std::vector<std::vector<Real>> mode_shapes;
  /// Eigenvalue residual norms ||K_M phi + lambda K_G phi|| / ||K_M phi||.
  std::vector<Real> residual_norms;
};

/// Raw assembled global linear system K * u = f in sorted CSR format (prior to BCs).
struct AssembledSystem {
  Index n_dofs{0};
  std::vector<Offset> row_ptr;
  std::vector<Index> col_idx;
  std::vector<Real> values;
  std::vector<Real> rhs;
};

// ============================================================================
// Dual-Fidelity Structural Warpage & Buckling Solver
// ============================================================================

class WarpageSolver {
 public:
  WarpageSolver() = default;

  /// Mode A: Fast Linear Anisotropic Thermo-Elastic Warpage Solve on HybridMesh.
  /// Exact 1-to-1 cell correspondence (Hex, Prism, Tet with F-bar, Pyramid).
  WarpageResult solve_linear(
      const mesh::HybridMesh& mesh,
      const WarpageProblem& problem,
      const WarpageSolverOptions& opts = {}) const;

  /// Mode A on automatically upgraded P2 (10-node quadratic) tetrahedral mesh.
  WarpageResult solve_linear_p2(
      const QuadraticTetMesh& p2_mesh,
      const WarpageProblem& problem,
      const WarpageSolverOptions& opts = {}) const;

  /// Mode B (Static): High-Fidelity Total Lagrangian Geometric Nonlinear Solve
  /// with Newton-Raphson load-stepping and adaptive bisection.
  WarpageResult solve_nonlinear(
      const mesh::HybridMesh& mesh,
      const WarpageProblem& problem,
      const NonlinearSolverOptions& opts = {}) const;

  /// Mode B (Buckling): Linearized Eigenvalue Buckling Analysis:
  ///   1. Solves Mode A linear static pre-buckling problem for reference stress S_ref.
  ///   2. Assembles global material stiffness K_M and geometric stiffness K_G(S_ref).
  ///   3. Solves K_M * phi = -lambda * K_G * phi via Bathe shift-invert subspace iteration.
  BucklingResult solve_buckling(
      const mesh::HybridMesh& mesh,
      const WarpageProblem& problem,
      const BucklingOptions& opts = {}) const;

  /// Assemble global linear stiffness matrix K (sorted CSR) and thermal/residual load
  /// vector f (without Dirichlet BCs) using either Kokkos-parallel atomic-free element
  /// evaluation + parallel CSR row gather (`parallel = true`) or reference serial assembly.
  static AssembledSystem assemble_linear_system(
      const mesh::HybridMesh& mesh,
      const WarpageProblem& problem,
      const ElementOptions& elem_opts = {},
      bool parallel = true);

  /// Utility: extract unique node indices belonging to a named HybridMesh boundary patch.
  static std::vector<Index> collect_patch_nodes(
      const mesh::HybridMesh& mesh, const std::string& patch_name);

  /// Utility: select 3 non-collinear nodes for automatic 3-2-1 kinematic stabilization.
  static std::array<Index, 3> select_321_nodes(
      const std::vector<Real>& x, const std::vector<Real>& y, const std::vector<Real>& z);
};

}  // namespace openmold::fem
