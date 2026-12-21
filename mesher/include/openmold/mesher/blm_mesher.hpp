#pragma once

#include <openmold/cad/surface_mesh.hpp>
#include <openmold/mesh/mesh.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace openmold::mesher {

struct BLMParams {
  // Number of graded boundary-layer prism layers extruded inward from every wall.
  Index num_layers{3};
  // Geometric growth ratio r >= 1.0 between consecutive prism layers.
  Real growth_ratio{1.25};
  // Desired first-layer thickness near the mold wall (<= 0 means auto-computed from total height).
  Real first_layer_height{0.0};
  // Desired total prism stack thickness (<= 0 means auto-computed as max_thickness_ratio * H(x)).
  Real target_total_height{0.0};
  // Strict cap on total prism stack height relative to local wall thickness H(x) (default 0.35).
  Real max_thickness_ratio{0.35};
  // Maximum miter factor |m_v| at sharp edges/corners (>= sqrt(3) ~ 1.732 for 90-degree corners).
  Real max_miter_ratio{2.0};
  // Number of tangential smoothing passes for smooth-region inward vertex normals.
  Index normal_smoothing_iters{2};
  // Sharp feature dihedral angle threshold (degrees) for preserving exact miter corners.
  Real feature_angle_deg{35.0};
  // Number of scalar height smoothing passes (respecting <= max_thickness_ratio * H(x)).
  Index height_smoothing_iters{3};
  // Maximum pullback iterations if any prism fails positive-Jacobian or front-collision checks.
  Index max_pullback_iters{16};
  // Seed interior medial-axis Steiner points inside the core cavity before tetrahedralization.
  bool seed_medial_core_points{true};
  // For shell-pair mode, split the core prism layer conformally into 3 tetrahedra per prism.
  bool split_core_prisms_to_tets{true};
};

struct BLMReport {
  Index num_prism_cells{0};
  Index num_tet_cells{0};
  Index num_pyramid_cells{0};
  Index num_hex_cells{0};
  Index num_capped_vertices{0};
  Index num_pullback_vertices{0};
  Index num_inverted_elements{0};
  Real min_wall_thickness{0.0};
  Real max_wall_thickness{0.0};
  Real max_blm_to_thickness_ratio{0.0};
  Real min_cell_volume{0.0};
  Real total_volume{0.0};
  Real divergence_closure_error{0.0};
  std::vector<Real> vertex_thickness;
  std::vector<Real> vertex_blm_height;
};

/**
 * Custom 100% Apache-2.0 Boundary-Layer Mesh (BLM) Surface-to-Volume Generator.
 *
 * Pipeline:
 *   1. Validate watertight surface mesh and estimate local wall thickness H(x) via BVH ray-casting.
 *   2. Compute feature-preserving smoothed inward miter normals for every surface vertex.
 *   3. Extrude N_L geometrically graded triangular prism (wedge) layers inward with strict
 *      thickness capping <= 0.35 * H(x), positive-Jacobian verification at all 6 prism corners,
 *      and adaptive local height pullback against self-intersection/inversion.
 *   4. Conformally fill the interior core bounded by the inner prism front using 3D Constrained
 *      Delaunay Tetrahedralization with exact boundary edge/face recovery (or direct opposing-front
 *      bridging for matched shell pairs), preserving all surface face tags into HybridMesh patches.
 */
class BLMMesher {
 public:
  BLMMesher() = default;

  // Generate a finalized conformal HybridMesh (prisms + tetrahedral core) from a watertight surface.
  mesh::HybridMesh generate(
      const cad::SurfaceMesh& surface,
      const BLMParams& params = {},
      BLMReport* report = nullptr) const;

  // Generate a finalized conformal HybridMesh from a matched opposing thin-wall shell pair
  // (identical vertex/triangle connectivity on bottom and top walls; extrudes N_L prism layers
  // inward from each shell and connects opposing inner fronts conformally with prisms or tets).
  mesh::HybridMesh generate_from_shell_pair(
      const cad::SurfaceMesh& bottom_shell,
      const cad::SurfaceMesh& top_shell,
      const BLMParams& params = {},
      BLMReport* report = nullptr) const;

  // Validate positive Jacobian at all 6 corners of a VTK_WEDGE prism (bottom 0-1-2, top 3-4-5).
  static bool has_positive_prism_jacobian(const std::array<Vec3, 6>& pts);

  // Compute exact signed volume of a VTK_WEDGE prism (positive when (0,1,2)->(3,4,5) is right-handed).
  static Real prism_signed_volume(const std::array<Vec3, 6>& pts);
};

}  // namespace openmold::mesher
