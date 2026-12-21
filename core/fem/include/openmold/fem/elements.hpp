#pragma once

#include <openmold/common/types.hpp>
#include <openmold/mesh/mesh.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace openmold::fem {

// ============================================================================
// Voigt Notation & Constitutive Tensor Conventions
// ============================================================================
//
// Engineering Voigt 6-component ordering used throughout openmold::fem:
//   Index 0: xx
//   Index 1: yy
//   Index 2: zz
//   Index 3: yz  (engineering shear strain gamma_yz = 2 * eps_yz)
//   Index 4: xz  (engineering shear strain gamma_xz = 2 * eps_xz)
//   Index 5: xy  (engineering shear strain gamma_xy = 2 * eps_xy)
//
// Stiffness C is stored as a symmetric 6x6 matrix in row-major order:
//   sigma_i = sum_{j=0..5} C[i*6 + j] * (eps_j - eps0_j) + sigma0_i.

using Vec6 = std::array<Real, 6>;
using Mat66 = std::array<Real, 36>;
using Mat33 = std::array<Real, 9>;

inline constexpr Vec6 zero_vec6() noexcept { return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; }
inline constexpr Mat66 zero_mat66() noexcept {
  Mat66 m{};
  m.fill(0.0);
  return m;
}

/// Matrix-vector product y = C * x for 6x6 Voigt matrix.
inline Vec6 mat66_vec6(const Mat66& C, const Vec6& x) noexcept {
  Vec6 y{};
  for (int i = 0; i < 6; ++i) {
    Real s = 0.0;
    const int row = i * 6;
    for (int j = 0; j < 6; ++j) s += C[row + j] * x[j];
    y[i] = s;
  }
  return y;
}

inline Real dot6(const Vec6& a, const Vec6& b) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5];
}

inline Vec6 add6(const Vec6& a, const Vec6& b) noexcept {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4], a[5] + b[5]};
}

inline Vec6 sub6(const Vec6& a, const Vec6& b) noexcept {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[4] - b[4], a[5] - b[5]};
}

inline Vec6 scale6(Real s, const Vec6& a) noexcept {
  return {s * a[0], s * a[1], s * a[2], s * a[3], s * a[4], s * a[5]};
}

/// von Mises equivalent stress from 6-component Cauchy / 2nd PK stress Voigt vector.
inline Real von_mises_stress(const Vec6& s) noexcept {
  const Real d01 = s[0] - s[1];
  const Real d12 = s[1] - s[2];
  const Real d20 = s[2] - s[0];
  const Real shears = s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
  return std::sqrt(std::max(0.0, 0.5 * (d01 * d01 + d12 * d12 + d20 * d20) + 3.0 * shears));
}

/// Construct 6x6 isotropic linear elastic stiffness matrix from (E, nu).
Mat66 make_isotropic_stiffness(Real E, Real nu);

/// Construct 6x6 isotropic stiffness matrix from bulk modulus K and shear modulus G.
Mat66 make_isotropic_stiffness_KG(Real K, Real G);

/// Construct 6x6 orthotropic stiffness matrix in principal material axes (1, 2, 3).
Mat66 make_orthotropic_stiffness(
    Real E1,
    Real E2,
    Real E3,
    Real nu12,
    Real nu23,
    Real nu13,
    Real G12,
    Real G23,
    Real G13);

/// Construct 6x6 transversely isotropic stiffness matrix (fiber axis along local x1).
Mat66 make_transversely_isotropic_stiffness(
    Real E_L, Real E_T, Real nu_LT, Real nu_TT, Real G_LT);

/// Rotate a 6x6 Voigt stiffness matrix from material axes to global axes using
/// orthogonal rotation matrix Q (3x3 row-major, columns are material basis vectors
/// expressed in global coordinates: x_global = Q * x_local).
Mat66 rotate_stiffness(const Mat66& C_local, const Mat33& Q);

/// Rotate an engineering strain (or CTE) Voigt vector from local material axes to global axes.
Vec6 rotate_strain(const Vec6& eps_local, const Mat33& Q);

/// Rotate a Cauchy stress Voigt vector from local material axes to global axes.
Vec6 rotate_stress(const Vec6& sig_local, const Mat33& Q);

/// Rotation matrix around the Z axis by angle theta [rad].
Mat33 rotation_z(Real theta);

/// Rotation matrix around the Y axis by angle theta [rad].
Mat33 rotation_y(Real theta);

/// Isotropic thermal/shrinkage strain vector {alpha*dT, alpha*dT, alpha*dT, 0, 0, 0}.
inline Vec6 make_isotropic_strain(Real eps_iso) noexcept {
  return {eps_iso, eps_iso, eps_iso, 0.0, 0.0, 0.0};
}

// ============================================================================
// Element Formulation Options & Kinematics
// ============================================================================

struct ElementOptions {
  /// 6-node Prism: Assumed Natural Strain (MITC3) transverse shear tying.
  bool prism_ans_shear{true};
  /// 6-node Prism: In-plane B-bar volumetric averaging + 1-mode EAS thickness stretch.
  bool prism_bbar_eas{true};
  /// 8-node Hex: Linear-projected B-bar selective reduced volumetric integration.
  bool hex_bbar{true};
  /// 8-node Hex: 9-mode Taylor-Beresford-Wilson incompatible / EAS bending modes.
  bool hex_incompatible_modes{true};
  /// 4-node Tet: Nodal-averaged volumetric strain (F-bar / ANP) to eliminate volumetric locking.
  bool tet_fbar{true};
  /// Small deviatoric stabilization factor for nodal-averaged F-bar P1 tets (0.02 - 0.10).
  Real tet_fbar_stab{0.05};
};

/// Result of linear element matrix/vector evaluation.
struct LinearElementResult {
  int num_nodes{0};
  int num_dofs{0};
  Real volume{0.0};
  /// Dense symmetric element stiffness K_e (num_dofs x num_dofs, row-major).
  std::vector<Real> K;
  /// Consistent element thermal + residual load vector f_e (num_dofs).
  std::vector<Real> f_load;
};

/// Result of Total Lagrangian nonlinear element evaluation (internal force + K_M + K_G).
struct NonlinearElementResult {
  int num_nodes{0};
  int num_dofs{0};
  Real volume{0.0};
  /// Element internal force vector f_int (num_dofs).
  std::vector<Real> f_int;
  /// Consistent material tangent stiffness K_M (num_dofs x num_dofs).
  std::vector<Real> K_M;
  /// Consistent geometric (initial-stress) tangent stiffness K_G (num_dofs x num_dofs).
  std::vector<Real> K_G;
  /// Volume-averaged 2nd Piola-Kirchhoff stress in Voigt notation.
  Vec6 avg_stress{zero_vec6()};
  /// Volume-averaged Green-Lagrange strain in Voigt notation.
  Vec6 avg_strain{zero_vec6()};
};

// ============================================================================
// Locking-Free 3D Continuum Structural Element Evaluators
// ============================================================================

/// Compute linear locking-free 6-node Prism (VTK_WEDGE) stiffness & load vector.
/// Uses MITC3 Assumed Natural Strain (ANS) transverse shear + in-plane B-bar +
/// statically condensed 1-mode EAS through-thickness stretch.
LinearElementResult compute_prism6_linear(
    const Vec3 coords[6],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts = {});

/// Compute linear locking-free 8-node Hex (VTK_HEXAHEDRON) stiffness & load vector.
/// Uses linear-projected B-bar volumetric integration + statically condensed
/// 9-mode Taylor-Beresford-Wilson incompatible / EAS bending modes.
LinearElementResult compute_hex8_linear(
    const Vec3 coords[8],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts = {});

/// Compute linear 4-node Tet (VTK_TETRA) stiffness & load vector (standard P1 or
/// deviatoric-only part when coupled with global F-bar nodal volumetric averaging).
LinearElementResult compute_tet4_linear(
    const Vec3 coords[4],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    bool deviatoric_only = false);

/// Compute 4-node Tet geometric data (volume and 12-entry volumetric gradient row m^T B)
/// for global F-bar / nodal-averaged volumetric strain assembly.
void compute_tet4_volumetric_gradient(
    const Vec3 coords[4], Real& volume, std::array<Real, 12>& bv_row);

/// Compute linear 5-node Pyramid (VTK_PYRAMID) stiffness & load vector with B-bar.
LinearElementResult compute_pyramid5_linear(
    const Vec3 coords[5],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts = {});

/// Compute linear 10-node Quadratic Tet (VTK_QUADRATIC_TETRA) stiffness & load vector.
/// Uses exact 4-point symmetric Hammer/Keast quadrature + optional B-bar volumetric projection.
LinearElementResult compute_tet10_linear(
    const Vec3 coords[10],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    bool use_bbar = true);

/// Post-process cell-averaged linear strain and Cauchy stress from nodal displacements u_e.
void evaluate_element_stress_linear(
    mesh::CellType type,
    const Vec3* coords,
    const Real* u_elem,
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts,
    Vec6& avg_strain,
    Vec6& avg_stress);

void evaluate_tet10_stress_linear(
    const Vec3 coords[10],
    const Real u_elem[30],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    bool use_bbar,
    Vec6& avg_strain,
    Vec6& avg_stress);

// ============================================================================
// Total Lagrangian Geometric Nonlinear Element Evaluators
// ============================================================================

/// Evaluate Total Lagrangian internal force f_int, material tangent K_M, and
/// geometric tangent K_G for a 6-node Prism (with frame-indifferent nonlinear ANS
/// transverse shear + EAS thickness mode).
NonlinearElementResult compute_prism6_nonlinear(
    const Vec3 coords[6],
    const Real u_elem[18],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts = {});

/// Evaluate Total Lagrangian internal force f_int, material tangent K_M, and
/// geometric tangent K_G for an 8-node Hex (with Simo-Armero enhanced deformation
/// gradient incompatible modes + B-bar).
NonlinearElementResult compute_hex8_nonlinear(
    const Vec3 coords[8],
    const Real u_elem[24],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts = {});

/// Evaluate Total Lagrangian internal force f_int, K_M, K_G for a 4-node Tet.
NonlinearElementResult compute_tet4_nonlinear(
    const Vec3 coords[4],
    const Real u_elem[12],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0);

/// Evaluate Total Lagrangian internal force f_int, K_M, K_G for a 5-node Pyramid.
NonlinearElementResult compute_pyramid5_nonlinear(
    const Vec3 coords[5],
    const Real u_elem[15],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0);

/// Evaluate Total Lagrangian internal force f_int, K_M, K_G for a 10-node P2 Tet.
NonlinearElementResult compute_tet10_nonlinear(
    const Vec3 coords[10],
    const Real u_elem[30],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0);

/// Compute linearized geometric stiffness K_G for any cell type from a reference
/// cell stress tensor sigma_ref (used in linearized eigenvalue buckling K_M phi = -lambda K_G phi).
void compute_element_geometric_stiffness(
    mesh::CellType type,
    const Vec3* coords,
    const Vec6& sigma_ref,
    std::vector<Real>& K_G);

void compute_tet10_geometric_stiffness(
    const Vec3 coords[10], const Vec6& sigma_ref, std::vector<Real>& K_G);

// ============================================================================
// Automatic P1 -> P2 (10-Node Quadratic Tet) Mesh Upgrade Helper
// ============================================================================

/**
 * Quadratic 10-node tetrahedral structural mesh upgraded automatically from a
 * P1 HybridMesh of tetrahedra (preserves 1-to-1 cell correspondence and original
 * corner node IDs [0, num_corner_nodes) for zero-projection mapping).
 *
 * VTK_QUADRATIC_TETRA node ordering per element:
 *   0..3: original P1 corner nodes
 *   4: edge (0,1),  5: edge (1,2),  6: edge (2,0),
 *   7: edge (0,3),  8: edge (1,3),  9: edge (2,3).
 */
struct QuadraticTetMesh {
  Index num_corner_nodes{0};
  Index num_nodes{0};
  Index num_cells{0};

  std::vector<Real> node_x;
  std::vector<Real> node_y;
  std::vector<Real> node_z;

  /// Flattened 10 node indices per cell (size = 10 * num_cells).
  std::vector<Index> cell_nodes;

  /// Boundary patch node sets (including both corner and edge mid-nodes on each patch).
  std::vector<std::string> patch_names;
  std::vector<std::vector<Index>> patch_nodes;

  int32_t patch_id(const std::string& name) const;
};

/// Automatically upgrade a pure-tetrahedral P1 HybridMesh to a conformal P2 10-node
/// quadratic tet mesh with unique shared edge mid-nodes and boundary patch propagation.
QuadraticTetMesh upgrade_tet_mesh_to_p2(const mesh::HybridMesh& p1_mesh);

}  // namespace openmold::fem
