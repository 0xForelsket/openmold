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

  // --- Adversarial Ugly-CAD Hardening Controls ---
  // Automatically heal dirty/non-manifold/flipped/duplicate-face STL inputs before extrusion.
  bool enable_dirty_surface_healing{true};
  // Upper relative tolerance (fraction of bbox diagonal) for adaptive dirty-STL vertex welding.
  Real dirty_weld_rel_tol{1e-4};
  // Automatically collapse micro-sliver edges and swap flat obtuse sliver diagonals before extrusion.
  bool enable_sliver_healing{true};
  // Relative edge length threshold (fraction of median edge length) for micro-sliver detection.
  Real sliver_edge_rel_tol{0.05};
  // Aspect-ratio threshold (max_edge / min_altitude) triggering sliver-triangle healing.
  Real max_sliver_aspect_ratio{25.0};
  // Enable conformal local prism layer pinch-off (Prism -> Pyramid -> Tet) at acute corners / front collisions.
  bool enable_layer_pinch_off{true};
  // Interior dihedral angle (degrees) below which local prism layers taper off conformally.
  Real pinch_off_angle_deg{55.0};
  // Enable post-extrusion core tet quality optimization (bistellar flips + interior Steiner smoothing).
  bool enable_post_quality_opt{true};
};

struct BLMReport {
  Index num_prism_cells{0};
  Index num_tet_cells{0};
  Index num_pyramid_cells{0};
  Index num_hex_cells{0};
  Index num_capped_vertices{0};
  Index num_pullback_vertices{0};
  Index num_pinched_vertices{0};
  Index num_collapsed_sliver_edges{0};
  Index num_repaired_dirty_faces{0};
  Index num_front_collisions_resolved{0};
  Index num_inverted_elements{0};
  Real min_wall_thickness{0.0};
  Real max_wall_thickness{0.0};
  Real max_blm_to_thickness_ratio{0.0};
  Real min_cell_volume{0.0};
  Real total_volume{0.0};
  Real divergence_closure_error{0.0};
  Real min_dihedral_angle_deg{0.0};
  Real min_scaled_jacobian{0.0};
  std::vector<Real> vertex_thickness;
  std::vector<Real> vertex_blm_height;
};

/**
 * Custom 100% Apache-2.0 Boundary-Layer Mesh (BLM) Surface-to-Volume Generator.
 *
 * Pipeline:
 *   1. Heal dirty/non-manifold/flipped STL inputs and collapse micro-sliver triangles.
 *   2. Validate watertight surface mesh and estimate local wall thickness H(x) via BVH ray-casting.
 *   3. Compute feature-preserving smoothed inward miter normals for every surface vertex.
 *   4. Extrude N_L geometrically graded triangular prism (wedge) layers inward with strict
 *      thickness capping <= 0.35 * H(x), front-collision & self-intersection guards, conformal
 *      local layer pinch-off (Prism -> Pyramid -> Tet) at acute corners/tips, and positive-Jacobian
 *      verification at all element corners.
 *   5. Conformally fill the interior core bounded by the inner prism front using 3D Constrained
 *      Delaunay Tetrahedralization with exact boundary edge/face recovery and post-extrusion
 *      dihedral-angle / Jacobian quality optimization, preserving all surface face tags into patches.
 */
class BLMMesher {
 public:
  BLMMesher() = default;

  // Generate a finalized conformal HybridMesh (prisms + transition pyramids/tets + tet core)
  // from a watertight or dirty/unhealed surface mesh.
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

  // Heal dirty STL defects (duplicate vertices, flipped normals, non-manifold fins, micro-slivers)
  // into a clean watertight manifold SurfaceMesh ready for BLM extrusion.
  static cad::SurfaceMesh heal_and_clean_surface(
      const cad::SurfaceMesh& surface,
      const BLMParams& params = {},
      BLMReport* report = nullptr);

  // Validate positive Jacobian at all 6 corners of a VTK_WEDGE prism (bottom 0-1-2, top 3-4-5).
  static bool has_positive_prism_jacobian(const std::array<Vec3, 6>& pts);

  // Compute exact signed volume of a VTK_WEDGE prism (positive when (0,1,2)->(3,4,5) is right-handed).
  static Real prism_signed_volume(const std::array<Vec3, 6>& pts);

  // Validate positive Jacobian of a VTK_PYRAMID (base quad 0-1-2-3 CCW from apex 4).
  static bool has_positive_pyramid_jacobian(const std::array<Vec3, 5>& pts);

  // Compute exact signed volume of a VTK_PYRAMID (base quad 0-1-2-3 CCW from apex 4).
  static Real pyramid_signed_volume(const std::array<Vec3, 5>& pts);
};

}  // namespace openmold::mesher
