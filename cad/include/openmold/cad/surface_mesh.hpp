#pragma once

#include <openmold/common/types.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace openmold::cad {

struct BoundingBox {
  Vec3 min_pt{
      std::numeric_limits<Real>::max(),
      std::numeric_limits<Real>::max(),
      std::numeric_limits<Real>::max(),
  };
  Vec3 max_pt{
      std::numeric_limits<Real>::lowest(),
      std::numeric_limits<Real>::lowest(),
      std::numeric_limits<Real>::lowest(),
  };

  void expand(const Vec3& p) noexcept {
    if (p.x < min_pt.x) min_pt.x = p.x;
    if (p.y < min_pt.y) min_pt.y = p.y;
    if (p.z < min_pt.z) min_pt.z = p.z;
    if (p.x > max_pt.x) max_pt.x = p.x;
    if (p.y > max_pt.y) max_pt.y = p.y;
    if (p.z > max_pt.z) max_pt.z = p.z;
  }

  void expand(const BoundingBox& o) noexcept {
    if (o.is_valid()) {
      expand(o.min_pt);
      expand(o.max_pt);
    }
  }

  bool is_valid() const noexcept {
    return min_pt.x <= max_pt.x && min_pt.y <= max_pt.y && min_pt.z <= max_pt.z;
  }

  Vec3 center() const noexcept { return 0.5 * (min_pt + max_pt); }
  Vec3 extent() const noexcept { return max_pt - min_pt; }
  Real diagonal() const noexcept { return is_valid() ? norm(max_pt - min_pt) : 0.0; }

  bool contains(const Vec3& p, Real tol = 0.0) const noexcept {
    return p.x >= min_pt.x - tol && p.x <= max_pt.x + tol &&
           p.y >= min_pt.y - tol && p.y <= max_pt.y + tol &&
           p.z >= min_pt.z - tol && p.z <= max_pt.z + tol;
  }
};

struct SurfaceTriangle {
  Index v0{0};
  Index v1{0};
  Index v2{0};
  int32_t face_tag{0};
};

struct HealingReport {
  Index initial_vertices{0};
  Index final_vertices{0};
  Index welded_vertices{0};
  Index initial_triangles{0};
  Index final_triangles{0};
  Index removed_degenerate_triangles{0};
  Index flipped_triangles{0};
  Index open_boundary_edges{0};
  Index non_manifold_edges{0};
  bool is_manifold{false};
  bool is_watertight{false};
  Real signed_volume{0.0};
};

struct RayHit {
  Real t{std::numeric_limits<Real>::max()};
  Index triangle_index{-1};
  Vec3 point{};
  Vec3 normal{};
  Real u{0.0};
  Real v{0.0};
};

/**
 * Watertight-capable indexed triangle surface mesh with exact face-tag preservation,
 * native STL (ASCII + binary), OBJ, and OpenUSD (.usda UsdGeomMesh) I/O,
 * topology healing, and BVH-accelerated ray-casting for thin-wall thickness estimation.
 *
 * 100% Apache-2.0, zero external dependencies.
 */
class SurfaceMesh {
 public:
  SurfaceMesh();

  // --- Construction & Topology ---
  Index add_vertex(const Vec3& p);
  Index add_triangle(Index v0, Index v1, Index v2, int32_t face_tag = 0);

  // Face-tag registry (e.g. "wall", "gate", "parting", "cooling_wall").
  int32_t register_tag(const std::string& name);
  int32_t tag_id(const std::string& name) const;
  std::string tag_name(int32_t id) const;
  const std::vector<std::string>& tag_names() const { return tag_names_; }

  void set_triangle_tag(Index tri_idx, int32_t face_tag);
  void tag_triangles_by_box(const BoundingBox& box, int32_t face_tag);
  void tag_triangles_by_normal(const Vec3& dir, Real min_dot, int32_t face_tag);

  // --- Accessors ---
  Index num_vertices() const { return static_cast<Index>(vertices_.size()); }
  Index num_triangles() const { return static_cast<Index>(triangles_.size()); }
  const std::vector<Vec3>& vertices() const { return vertices_; }
  std::vector<Vec3>& vertices() {
    bvh_dirty_ = true;
    return vertices_;
  }
  const std::vector<SurfaceTriangle>& triangles() const { return triangles_; }
  std::vector<SurfaceTriangle>& triangles() {
    bvh_dirty_ = true;
    return triangles_;
  }

  // --- Geometric queries ---
  Vec3 triangle_normal(Index tri_idx) const;
  Real triangle_area(Index tri_idx) const;
  Vec3 triangle_centroid(Index tri_idx) const;
  BoundingBox bounding_box() const;
  Real surface_area() const;
  Real signed_volume() const;

  // --- Surface Healing & Manifold Validation ---
  // Welds duplicate/coincident vertices within tolerance, removes degenerate/duplicate triangles,
  // enforces consistent outward normal orientation per connected shell, and validates manifoldness.
  HealingReport heal(Real weld_tolerance = 1e-7);
  HealingReport inspect_topology() const;
  bool is_watertight() const;
  void flip_normals();

  // --- BVH Acceleration & Ray-Triangle Intersection ---
  void build_bvh() const;
  bool intersect_ray(
      const Vec3& origin,
      const Vec3& dir,
      Real t_min,
      Real t_max,
      RayHit& hit,
      Index ignore_tri = -1) const;
  bool point_inside(const Vec3& p) const;

  // --- BVH-Accelerated Local Wall-Thickness Estimation H(x) ---
  // Opposing-normal ray-triangle intersection along inward normal -n(x).
  Real estimate_local_thickness_at(
      const Vec3& point,
      const Vec3& outward_normal,
      Index ignore_tri = -1) const;
  std::vector<Real> estimate_wall_thickness_triangles() const;
  std::vector<Real> estimate_wall_thickness_vertices() const;

  // --- Native CAD/Surface File I/O (STL ASCII/Binary, OBJ, OpenUSD .usda) ---
  void write_stl_ascii(const std::string& filepath) const;
  void write_stl_binary(const std::string& filepath) const;
  static SurfaceMesh read_stl(const std::string& filepath, Real weld_tolerance = 1e-9);

  void write_obj(const std::string& filepath) const;
  static SurfaceMesh read_obj(const std::string& filepath);

  void write_usda(const std::string& filepath, const std::string& prim_name = "Part") const;
  static SurfaceMesh read_usda(const std::string& filepath);

 private:
  struct BVHNode {
    BoundingBox bbox{};
    Index left{-1};
    Index right{-1};
    Index first_tri{0};
    Index tri_count{0};
  };

  std::vector<Vec3> vertices_;
  std::vector<SurfaceTriangle> triangles_;
  std::vector<std::string> tag_names_;

  mutable bool bvh_dirty_{true};
  mutable std::vector<BVHNode> bvh_nodes_;
  mutable std::vector<Index> bvh_tri_indices_;

  Index build_bvh_recursive(Index start, Index count) const;
};

}  // namespace openmold::cad
