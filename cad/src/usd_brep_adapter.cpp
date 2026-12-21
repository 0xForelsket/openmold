#include <openmold/cad/usd_brep_adapter.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifdef OPENMOLD_HAS_USD_BREP
// NVIDIA Omniverse USD BRep (SMLib, Apache-2.0) headers.
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <omni/solid/BRepSolid.h>
#include <omni/solid/BooleanOps.h>
#include <omni/solid/Tessellator.h>
#endif

namespace openmold::cad {

namespace {

constexpr Real kCoordTol = 1e-11;
constexpr Real kPi = 3.14159265358979323846;

struct FaceTagRule {
  enum class Kind : uint8_t { Box, Normal };
  Kind kind{Kind::Box};
  BoundingBox region{};
  Vec3 normal_dir{};
  Real min_dot{0.9};
  std::string tag_name;
};

struct CSGNode {
  enum class Kind : uint8_t { Box, Cylinder, Boolean, Surface };
  Kind kind{Kind::Box};

  // Box
  BoundingBox box{};

  // Cylinder
  Vec3 cyl_base{0.0, 0.0, 0.0};
  Vec3 cyl_axis{0.0, 0.0, 1.0};
  Real cyl_radius{0.0};
  Real cyl_height{0.0};

  // Boolean
  BooleanOp op{BooleanOp::Union};
  std::shared_ptr<CSGNode> left;
  std::shared_ptr<CSGNode> right;
  bool is_mold_subtraction{false};

  // Imported SurfaceMesh
  SurfaceMesh surface;

  bool is_pure_rectilinear() const {
    switch (kind) {
      case Kind::Box:
        return true;
      case Kind::Boolean:
        return left && right && left->is_pure_rectilinear() && right->is_pure_rectilinear();
      case Kind::Cylinder:
      case Kind::Surface:
        return false;
    }
    return false;
  }

  bool contains(const Vec3& p) const {
    switch (kind) {
      case Kind::Box:
        return p.x >= box.min_pt.x && p.x <= box.max_pt.x &&
               p.y >= box.min_pt.y && p.y <= box.max_pt.y &&
               p.z >= box.min_pt.z && p.z <= box.max_pt.z;
      case Kind::Cylinder: {
        const Vec3 d = p - cyl_base;
        const Real h = dot(d, cyl_axis);
        if (h < 0.0 || h > cyl_height) return false;
        const Vec3 radial = d - h * cyl_axis;
        return norm2(radial) <= cyl_radius * cyl_radius;
      }
      case Kind::Boolean: {
        const bool in_l = left->contains(p);
        const bool in_r = right->contains(p);
        switch (op) {
          case BooleanOp::Union:
            return in_l || in_r;
          case BooleanOp::Subtract:
            return in_l && !in_r;
          case BooleanOp::Intersect:
            return in_l && in_r;
        }
        return false;
      }
      case Kind::Surface:
        return surface.point_inside(p);
    }
    return false;
  }

  BoundingBox compute_bbox() const {
    switch (kind) {
      case Kind::Box:
        return box;
      case Kind::Cylinder: {
        // Compute tight bounding box for arbitrary-axis cylinder.
        const Vec3 a = cyl_axis;
        const Vec3 top = cyl_base + cyl_height * a;
        const Real rx = cyl_radius * std::sqrt(std::max(0.0, 1.0 - a.x * a.x));
        const Real ry = cyl_radius * std::sqrt(std::max(0.0, 1.0 - a.y * a.y));
        const Real rz = cyl_radius * std::sqrt(std::max(0.0, 1.0 - a.z * a.z));
        BoundingBox bb;
        bb.expand(Vec3{std::min(cyl_base.x, top.x) - rx,
                       std::min(cyl_base.y, top.y) - ry,
                       std::min(cyl_base.z, top.z) - rz});
        bb.expand(Vec3{std::max(cyl_base.x, top.x) + rx,
                       std::max(cyl_base.y, top.y) + ry,
                       std::max(cyl_base.z, top.z) + rz});
        return bb;
      }
      case Kind::Boolean: {
        BoundingBox bl = left->compute_bbox();
        BoundingBox br = right->compute_bbox();
        if (op == BooleanOp::Union) {
          bl.expand(br);
          return bl;
        }
        if (op == BooleanOp::Subtract) {
          return bl;
        }
        // Intersect
        BoundingBox bi;
        bi.min_pt = Vec3{std::max(bl.min_pt.x, br.min_pt.x),
                         std::max(bl.min_pt.y, br.min_pt.y),
                         std::max(bl.min_pt.z, br.min_pt.z)};
        bi.max_pt = Vec3{std::min(bl.max_pt.x, br.max_pt.x),
                         std::min(bl.max_pt.y, br.max_pt.y),
                         std::min(bl.max_pt.z, br.max_pt.z)};
        return bi;
      }
      case Kind::Surface:
        return surface.bounding_box();
    }
    return BoundingBox{};
  }

  void collect_planes(std::vector<Real>& xs, std::vector<Real>& ys, std::vector<Real>& zs) const {
    if (kind == Kind::Box) {
      xs.push_back(box.min_pt.x);
      xs.push_back(box.max_pt.x);
      ys.push_back(box.min_pt.y);
      ys.push_back(box.max_pt.y);
      zs.push_back(box.min_pt.z);
      zs.push_back(box.max_pt.z);
    } else if (kind == Kind::Boolean) {
      if (left) left->collect_planes(xs, ys, zs);
      if (right) right->collect_planes(xs, ys, zs);
    }
  }
};

std::vector<Real> refine_axis_planes(std::vector<Real> raw, Real max_edge) {
  std::sort(raw.begin(), raw.end());
  std::vector<Real> unique_pts;
  for (Real v : raw) {
    if (unique_pts.empty() || std::abs(v - unique_pts.back()) > kCoordTol) {
      unique_pts.push_back(v);
    }
  }
  if (unique_pts.size() < 2) return unique_pts;

  const Real h = std::max(max_edge, 1e-6);
  std::vector<Real> out;
  out.push_back(unique_pts[0]);
  for (size_t i = 0; i + 1 < unique_pts.size(); ++i) {
    const Real a = unique_pts[i];
    const Real b = unique_pts[i + 1];
    const Real span = b - a;
    const Index n_sub = std::max<Index>(1, static_cast<Index>(std::ceil(span / h - 1e-9)));
    for (Index k = 1; k <= n_sub; ++k) {
      out.push_back(a + (span * static_cast<Real>(k)) / static_cast<Real>(n_sub));
    }
  }
  return out;
}

SurfaceMesh tessellate_rectilinear_csg(const CSGNode& root, const TessellationParams& params) {
  std::vector<Real> raw_x, raw_y, raw_z;
  root.collect_planes(raw_x, raw_y, raw_z);

  const auto xs = refine_axis_planes(std::move(raw_x), params.max_edge_length);
  const auto ys = refine_axis_planes(std::move(raw_y), params.max_edge_length);
  const auto zs = refine_axis_planes(std::move(raw_z), params.max_edge_length);

  const Index nx = static_cast<Index>(xs.size()) - 1;
  const Index ny = static_cast<Index>(ys.size()) - 1;
  const Index nz = static_cast<Index>(zs.size()) - 1;
  if (nx <= 0 || ny <= 0 || nz <= 0) {
    return SurfaceMesh{};
  }

  auto cell_idx = [&](Index i, Index j, Index k) -> size_t {
    return (static_cast<size_t>(k) * ny + j) * nx + i;
  };
  std::vector<uint8_t> solid(static_cast<size_t>(nx) * ny * nz, 0);
  std::vector<uint8_t> in_cavity(static_cast<size_t>(nx) * ny * nz, 0);

  const bool track_cavity =
      (root.kind == CSGNode::Kind::Boolean && root.is_mold_subtraction && root.right != nullptr);

  for (Index k = 0; k < nz; ++k) {
    const Real zc = 0.5 * (zs[k] + zs[k + 1]);
    for (Index j = 0; j < ny; ++j) {
      const Real yc = 0.5 * (ys[j] + ys[j + 1]);
      for (Index i = 0; i < nx; ++i) {
        const Real xc = 0.5 * (xs[i] + xs[i + 1]);
        const Vec3 p{xc, yc, zc};
        const size_t idx = cell_idx(i, j, k);
        if (root.contains(p)) {
          solid[idx] = 1;
        } else if (track_cavity && root.right->contains(p)) {
          in_cavity[idx] = 1;
        }
      }
    }
  }

  SurfaceMesh mesh;
  int32_t tag_default = 0;
  int32_t tag_cavity = 0;
  if (track_cavity) {
    tag_default = mesh.register_tag("mold_exterior");
    tag_cavity = mesh.register_tag("cavity_wall");
  }

  const Index px = nx + 1;
  const Index py = ny + 1;
  const Index pz = nz + 1;
  std::vector<Index> grid_vid(static_cast<size_t>(px) * py * pz, -1);

  auto get_vid = [&](Index i, Index j, Index k) -> Index {
    const size_t idx = (static_cast<size_t>(k) * py + j) * px + i;
    if (grid_vid[idx] < 0) {
      grid_vid[idx] = mesh.add_vertex(Vec3{xs[i], ys[j], zs[k]});
    }
    return grid_vid[idx];
  };

  auto emit_quad = [&](Index a, Index b, Index c, Index d, int32_t tag) {
    mesh.add_triangle(a, b, c, tag);
    mesh.add_triangle(a, c, d, tag);
  };

  auto is_solid = [&](Index i, Index j, Index k) -> bool {
    if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return false;
    return solid[cell_idx(i, j, k)] != 0;
  };
  auto is_cav = [&](Index i, Index j, Index k) -> bool {
    if (!track_cavity || i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return false;
    return in_cavity[cell_idx(i, j, k)] != 0;
  };

  for (Index k = 0; k < nz; ++k) {
    for (Index j = 0; j < ny; ++j) {
      for (Index i = 0; i < nx; ++i) {
        if (!is_solid(i, j, k)) continue;

        // -X face (outward normal -x)
        if (!is_solid(i - 1, j, k)) {
          const int32_t tag = is_cav(i - 1, j, k) ? tag_cavity : tag_default;
          emit_quad(get_vid(i, j, k), get_vid(i, j, k + 1),
                    get_vid(i, j + 1, k + 1), get_vid(i, j + 1, k), tag);
        }
        // +X face (outward normal +x)
        if (!is_solid(i + 1, j, k)) {
          const int32_t tag = is_cav(i + 1, j, k) ? tag_cavity : tag_default;
          emit_quad(get_vid(i + 1, j, k), get_vid(i + 1, j + 1, k),
                    get_vid(i + 1, j + 1, k + 1), get_vid(i + 1, j, k + 1), tag);
        }
        // -Y face (outward normal -y)
        if (!is_solid(i, j - 1, k)) {
          const int32_t tag = is_cav(i, j - 1, k) ? tag_cavity : tag_default;
          emit_quad(get_vid(i, j, k), get_vid(i + 1, j, k),
                    get_vid(i + 1, j, k + 1), get_vid(i, j, k + 1), tag);
        }
        // +Y face (outward normal +y)
        if (!is_solid(i, j + 1, k)) {
          const int32_t tag = is_cav(i, j + 1, k) ? tag_cavity : tag_default;
          emit_quad(get_vid(i, j + 1, k), get_vid(i, j + 1, k + 1),
                    get_vid(i + 1, j + 1, k + 1), get_vid(i + 1, j + 1, k), tag);
        }
        // -Z face (outward normal -z)
        if (!is_solid(i, j, k - 1)) {
          const int32_t tag = is_cav(i, j, k - 1) ? tag_cavity : tag_default;
          emit_quad(get_vid(i, j, k), get_vid(i, j + 1, k),
                    get_vid(i + 1, j + 1, k), get_vid(i + 1, j, k), tag);
        }
        // +Z face (outward normal +z)
        if (!is_solid(i, j, k + 1)) {
          const int32_t tag = is_cav(i, j, k + 1) ? tag_cavity : tag_default;
          emit_quad(get_vid(i, j, k + 1), get_vid(i + 1, j, k + 1),
                    get_vid(i + 1, j + 1, k + 1), get_vid(i, j + 1, k + 1), tag);
        }
      }
    }
  }
  return mesh;
}

SurfaceMesh tessellate_cylinder(const CSGNode& node, const TessellationParams& params) {
  SurfaceMesh mesh;
  const int32_t tag_side = mesh.register_tag("cylinder_wall");
  const int32_t tag_bot = mesh.register_tag("cylinder_bottom");
  const int32_t tag_top = mesh.register_tag("cylinder_top");

  const Vec3 w = node.cyl_axis / norm(node.cyl_axis);
  const Vec3 ref = (std::abs(w.z) < 0.9) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
  Vec3 u = cross(ref, w);
  u = u / norm(u);
  const Vec3 v = cross(w, u);

  const Index n_seg = std::max<Index>(12, params.cylinder_segments);
  const Index n_axial =
      std::max<Index>(1, static_cast<Index>(std::ceil(node.cyl_height / std::max(params.max_edge_length, 1e-6))));

  // Ring vertices
  std::vector<Index> ring_ids(static_cast<size_t>(n_axial + 1) * n_seg);
  for (Index k = 0; k <= n_axial; ++k) {
    const Real hk = (node.cyl_height * static_cast<Real>(k)) / static_cast<Real>(n_axial);
    for (Index s = 0; s < n_seg; ++s) {
      const Real ang = (2.0 * kPi * static_cast<Real>(s)) / static_cast<Real>(n_seg);
      const Vec3 p = node.cyl_base + hk * w +
                     node.cyl_radius * (std::cos(ang) * u + std::sin(ang) * v);
      ring_ids[static_cast<size_t>(k) * n_seg + s] = mesh.add_vertex(p);
    }
  }

  // Side quads
  for (Index k = 0; k < n_axial; ++k) {
    for (Index s = 0; s < n_seg; ++s) {
      const Index s_next = (s + 1) % n_seg;
      const Index a = ring_ids[static_cast<size_t>(k) * n_seg + s];
      const Index b = ring_ids[static_cast<size_t>(k) * n_seg + s_next];
      const Index c = ring_ids[static_cast<size_t>(k + 1) * n_seg + s_next];
      const Index d = ring_ids[static_cast<size_t>(k + 1) * n_seg + s];
      mesh.add_triangle(a, b, c, tag_side);
      mesh.add_triangle(a, c, d, tag_side);
    }
  }

  // Bottom and top cap centers
  const Index bot_center = mesh.add_vertex(node.cyl_base);
  const Index top_center = mesh.add_vertex(node.cyl_base + node.cyl_height * w);
  for (Index s = 0; s < n_seg; ++s) {
    const Index s_next = (s + 1) % n_seg;
    // Bottom cap outward normal = -w
    mesh.add_triangle(bot_center, ring_ids[s_next], ring_ids[s], tag_bot);
    // Top cap outward normal = +w
    const size_t top_off = static_cast<size_t>(n_axial) * n_seg;
    mesh.add_triangle(top_center, ring_ids[top_off + s], ring_ids[top_off + s_next], tag_top);
  }
  return mesh;
}

SurfaceMesh tessellate_csg_node(const CSGNode& node, const TessellationParams& params) {
  if (node.is_pure_rectilinear()) {
    return tessellate_rectilinear_csg(node, params);
  }
  if (node.kind == CSGNode::Kind::Cylinder) {
    return tessellate_cylinder(node, params);
  }
  if (node.kind == CSGNode::Kind::Surface) {
    return node.surface;
  }
  if (node.kind == CSGNode::Kind::Boolean && node.op == BooleanOp::Subtract &&
      node.left && node.right) {
    // Handle subtracting an interior non-rectilinear cavity (e.g. cylinder) from a mold block.
    const BoundingBox bl = node.left->compute_bbox();
    const BoundingBox br = node.right->compute_bbox();
    const bool strictly_inside =
        br.min_pt.x > bl.min_pt.x + kCoordTol && br.max_pt.x < bl.max_pt.x - kCoordTol &&
        br.min_pt.y > bl.min_pt.y + kCoordTol && br.max_pt.y < bl.max_pt.y - kCoordTol &&
        br.min_pt.z > bl.min_pt.z + kCoordTol && br.max_pt.z < bl.max_pt.z - kCoordTol;
    if (strictly_inside) {
      SurfaceMesh outer = tessellate_csg_node(*node.left, params);
      SurfaceMesh inner = tessellate_csg_node(*node.right, params);
      inner.flip_normals();

      SurfaceMesh combined;
      const int32_t tag_ext = combined.register_tag("mold_exterior");
      const int32_t tag_cav = combined.register_tag("cavity_wall");

      for (const auto& p : outer.vertices()) combined.add_vertex(p);
      for (const auto& t : outer.triangles()) {
        combined.add_triangle(t.v0, t.v1, t.v2, tag_ext);
      }
      const Index v_off = combined.num_vertices();
      for (const auto& p : inner.vertices()) combined.add_vertex(p);
      for (const auto& t : inner.triangles()) {
        combined.add_triangle(t.v0 + v_off, t.v1 + v_off, t.v2 + v_off, tag_cav);
      }
      return combined;
    }
  }
  throw std::runtime_error(
      "NativeBRepKernel: general curved Boolean requires OPENMOLD_HAS_USD_BREP (NVIDIA usd-brep SMLib)");
}

}  // namespace

struct BRepBodyData {
  std::shared_ptr<CSGNode> root;
  std::vector<FaceTagRule> tag_rules;
#ifdef OPENMOLD_HAS_USD_BREP
  std::shared_ptr<omni::solid::BRepSolid> smlib_solid;
#endif
};

// --- NativeBRepKernel Implementation ---

BRepBody NativeBRepKernel::load_usd(const std::string& filepath) {
  auto node = std::make_shared<CSGNode>();
  node->kind = CSGNode::Kind::Surface;
  node->surface = SurfaceMesh::read_usda(filepath);

  auto data = std::make_shared<BRepBodyData>();
  data->root = std::move(node);

  BRepBody body;
  body.name = filepath;
  body.source_format = "usda";
  body.is_exact_nurbs = false;
  body.bbox = data->root->compute_bbox();
  body.impl = std::move(data);
  return body;
}

void NativeBRepKernel::save_usd(
    const BRepBody& body,
    const std::string& filepath,
    const TessellationParams& params) const {
  SurfaceMesh mesh = tessellate(body, params);
  mesh.write_usda(filepath, body.name.empty() ? "Part" : body.name);
}

BRepBody NativeBRepKernel::make_box(
    Real lx, Real ly, Real lz, Vec3 origin, const std::string& name) {
  if (lx <= 0.0 || ly <= 0.0 || lz <= 0.0) {
    throw std::invalid_argument("NativeBRepKernel::make_box requires positive dimensions");
  }
  auto node = std::make_shared<CSGNode>();
  node->kind = CSGNode::Kind::Box;
  node->box.min_pt = origin;
  node->box.max_pt = origin + Vec3{lx, ly, lz};

  auto data = std::make_shared<BRepBodyData>();
  data->root = node;

  BRepBody body;
  body.name = name;
  body.source_format = "native_brep";
  body.is_exact_nurbs = false;
  body.bbox = node->box;
  body.impl = std::move(data);
  return body;
}

BRepBody NativeBRepKernel::make_plate(
    Real lx, Real ly, Real thickness, const std::string& name) {
  BRepBody body = make_box(lx, ly, thickness, {0.0, 0.0, 0.0}, name);
  tag_faces_by_normal(body, Vec3{0.0, 0.0, -1.0}, 0.99, "bottom_wall");
  tag_faces_by_normal(body, Vec3{0.0, 0.0, 1.0}, 0.99, "top_wall");
  return body;
}

BRepBody NativeBRepKernel::make_ribbed_plate(
    Real lx,
    Real ly,
    Real base_thickness,
    Real rib_thickness,
    Real rib_height,
    Index num_ribs,
    const std::string& name) {
  if (lx <= 0.0 || ly <= 0.0 || base_thickness <= 0.0 ||
      rib_thickness <= 0.0 || rib_height <= 0.0 || num_ribs < 1) {
    throw std::invalid_argument("NativeBRepKernel::make_ribbed_plate invalid dimensions");
  }
  if (rib_thickness * static_cast<Real>(num_ribs) >= lx) {
    throw std::invalid_argument("NativeBRepKernel::make_ribbed_plate ribs exceed plate length");
  }

  BRepBody combined = make_box(lx, ly, base_thickness, {0.0, 0.0, 0.0}, name);
  for (Index r = 0; r < num_ribs; ++r) {
    const Real xc = lx * (static_cast<Real>(r + 1) / static_cast<Real>(num_ribs + 1));
    const Real x0 = xc - 0.5 * rib_thickness;
    BRepBody rib = make_box(
        rib_thickness, ly, rib_height, {x0, 0.0, base_thickness},
        name + "_rib_" + std::to_string(r));
    combined = boolean_op(combined, rib, BooleanOp::Union, name);
  }

  // Tag bottom surface and rib walls cleanly.
  tag_faces_by_normal(combined, Vec3{0.0, 0.0, -1.0}, 0.99, "base_bottom");
  BoundingBox rib_zone;
  rib_zone.min_pt = Vec3{-1e-6, -1e-6, base_thickness + 1e-7};
  rib_zone.max_pt = Vec3{lx + 1e-6, ly + 1e-6, base_thickness + rib_height + 1e-6};
  tag_faces_by_box(combined, rib_zone, "rib_wall");
  return combined;
}

BRepBody NativeBRepKernel::make_l_bracket(
    Real leg1_length,
    Real leg2_length,
    Real width,
    Real thickness,
    Real rib_thickness,
    Real rib_height,
    const std::string& name) {
  if (leg1_length <= thickness || leg2_length <= thickness || width <= 0.0 || thickness <= 0.0) {
    throw std::invalid_argument("NativeBRepKernel::make_l_bracket invalid dimensions");
  }
  BRepBody leg1 = make_box(leg1_length, width, thickness, {0.0, 0.0, 0.0}, name + "_leg1");
  BRepBody leg2 = make_box(thickness, width, leg2_length, {0.0, 0.0, 0.0}, name + "_leg2");
  BRepBody bracket = boolean_op(leg1, leg2, BooleanOp::Union, name);

  if (rib_thickness > 0.0 && rib_height > 0.0) {
    if (rib_thickness >= width) {
      throw std::invalid_argument("NativeBRepKernel::make_l_bracket rib_thickness >= width");
    }
    const Real rx = std::min(rib_height, leg1_length - thickness);
    const Real rz = std::min(rib_height, leg2_length - thickness);
    const Real y0 = 0.5 * (width - rib_thickness);
    BRepBody rib = make_box(rx, rib_thickness, rz, {thickness, y0, thickness}, name + "_rib");
    bracket = boolean_op(bracket, rib, BooleanOp::Union, name);

    BoundingBox rib_zone;
    rib_zone.min_pt = Vec3{thickness + 1e-7, y0 - 1e-7, thickness + 1e-7};
    rib_zone.max_pt = Vec3{thickness + rx + 1e-6, y0 + rib_thickness + 1e-7, thickness + rz + 1e-6};
    tag_faces_by_box(bracket, rib_zone, "rib_wall");
  }

  return bracket;
}

BRepBody NativeBRepKernel::make_cylinder(
    Real radius,
    Real height,
    Vec3 base_center,
    Vec3 axis,
    const std::string& name) {
  const Real alen = norm(axis);
  if (radius <= 0.0 || height <= 0.0 || alen <= 1e-15) {
    throw std::invalid_argument("NativeBRepKernel::make_cylinder invalid dimensions");
  }
  auto node = std::make_shared<CSGNode>();
  node->kind = CSGNode::Kind::Cylinder;
  node->cyl_base = base_center;
  node->cyl_axis = axis / alen;
  node->cyl_radius = radius;
  node->cyl_height = height;

  auto data = std::make_shared<BRepBodyData>();
  data->root = node;

  BRepBody body;
  body.name = name;
  body.source_format = "native_brep";
  body.is_exact_nurbs = false;
  body.bbox = node->compute_bbox();
  body.impl = std::move(data);
  return body;
}

BRepBody NativeBRepKernel::boolean_op(
    const BRepBody& a,
    const BRepBody& b,
    BooleanOp op,
    const std::string& name) {
  if (!a.valid() || !b.valid()) {
    throw std::invalid_argument("NativeBRepKernel::boolean_op received invalid BRepBody");
  }
  auto node = std::make_shared<CSGNode>();
  node->kind = CSGNode::Kind::Boolean;
  node->op = op;
  node->left = a.impl->root;
  node->right = b.impl->root;

  auto data = std::make_shared<BRepBodyData>();
  data->root = node;

  BRepBody out;
  out.name = name.empty() ? (a.name + "_bool_" + b.name) : name;
  out.source_format = "native_brep";
  out.is_exact_nurbs = false;
  out.bbox = node->compute_bbox();
  out.impl = std::move(data);
  return out;
}

BRepBody NativeBRepKernel::subtract_mold_cavity(
    const BRepBody& mold_block,
    const BRepBody& part_cavity,
    const std::string& name) {
  BRepBody out = boolean_op(mold_block, part_cavity, BooleanOp::Subtract, name);
  out.impl->root->is_mold_subtraction = true;
  return out;
}

void NativeBRepKernel::tag_faces_by_box(
    BRepBody& body, const BoundingBox& region, const std::string& tag_name) {
  if (!body.valid()) throw std::invalid_argument("tag_faces_by_box on invalid BRepBody");
  FaceTagRule rule;
  rule.kind = FaceTagRule::Kind::Box;
  rule.region = region;
  rule.tag_name = tag_name;
  body.impl->tag_rules.push_back(std::move(rule));
}

void NativeBRepKernel::tag_faces_by_normal(
    BRepBody& body, const Vec3& normal_dir, Real min_dot, const std::string& tag_name) {
  if (!body.valid()) throw std::invalid_argument("tag_faces_by_normal on invalid BRepBody");
  FaceTagRule rule;
  rule.kind = FaceTagRule::Kind::Normal;
  rule.normal_dir = normal_dir;
  rule.min_dot = min_dot;
  rule.tag_name = tag_name;
  body.impl->tag_rules.push_back(std::move(rule));
}

SurfaceMesh NativeBRepKernel::tessellate(
    const BRepBody& body, const TessellationParams& params) const {
  if (!body.valid() || !body.impl->root) {
    throw std::invalid_argument("NativeBRepKernel::tessellate called on invalid BRepBody");
  }
  SurfaceMesh mesh = tessellate_csg_node(*body.impl->root, params);
  for (const auto& rule : body.impl->tag_rules) {
    const int32_t tid = mesh.register_tag(rule.tag_name);
    if (rule.kind == FaceTagRule::Kind::Box) {
      mesh.tag_triangles_by_box(rule.region, tid);
    } else {
      mesh.tag_triangles_by_normal(rule.normal_dir, rule.min_dot, tid);
    }
  }
  if (params.heal_surface && mesh.num_triangles() > 0) {
    mesh.heal(1e-10);
  }
  return mesh;
}

// --- UsdBRepAdapter Implementation (NVIDIA usd-brep SMLib + Native Fallback) ---

UsdBRepAdapter::UsdBRepAdapter() = default;

std::string UsdBRepAdapter::kernel_name() const {
#ifdef OPENMOLD_HAS_USD_BREP
  return "NvidiaUsdBRep(SMLib)";
#else
  return "UsdBRepAdapter[Fallback:NativeBRepKernel]";
#endif
}

bool UsdBRepAdapter::has_exact_nurbs() const {
#ifdef OPENMOLD_HAS_USD_BREP
  return true;
#else
  return false;
#endif
}

BRepBody UsdBRepAdapter::load_usd(const std::string& filepath) {
#ifdef OPENMOLD_HAS_USD_BREP
  auto stage = pxr::UsdStage::Open(filepath);
  if (!stage) {
    throw std::runtime_error("UsdBRepAdapter: failed to open USD stage: " + filepath);
  }
  auto solid = omni::solid::BRepSolid::LoadFromStage(stage);
  if (solid) {
    auto data = std::make_shared<BRepBodyData>();
    data->smlib_solid = solid;
    BRepBody body;
    body.name = filepath;
    body.source_format = "usd_brep";
    body.is_exact_nurbs = true;
    auto bb = solid->GetBoundingBox();
    body.bbox.min_pt = Vec3{bb.min[0], bb.min[1], bb.min[2]};
    body.bbox.max_pt = Vec3{bb.max[0], bb.max[1], bb.max[2]};
    body.impl = std::move(data);
    return body;
  }
#endif
  return fallback_.load_usd(filepath);
}

void UsdBRepAdapter::save_usd(
    const BRepBody& body,
    const std::string& filepath,
    const TessellationParams& params) const {
#ifdef OPENMOLD_HAS_USD_BREP
  if (body.valid() && body.impl->smlib_solid) {
    auto stage = pxr::UsdStage::CreateNew(filepath);
    body.impl->smlib_solid->WriteToStage(stage, "/" + (body.name.empty() ? "Part" : body.name));
    stage->GetRootLayer()->Save();
    return;
  }
#endif
  fallback_.save_usd(body, filepath, params);
}

BRepBody UsdBRepAdapter::make_box(
    Real lx, Real ly, Real lz, Vec3 origin, const std::string& name) {
  return fallback_.make_box(lx, ly, lz, origin, name);
}

BRepBody UsdBRepAdapter::make_plate(
    Real lx, Real ly, Real thickness, const std::string& name) {
  return fallback_.make_plate(lx, ly, thickness, name);
}

BRepBody UsdBRepAdapter::make_ribbed_plate(
    Real lx,
    Real ly,
    Real base_thickness,
    Real rib_thickness,
    Real rib_height,
    Index num_ribs,
    const std::string& name) {
  return fallback_.make_ribbed_plate(
      lx, ly, base_thickness, rib_thickness, rib_height, num_ribs, name);
}

BRepBody UsdBRepAdapter::make_l_bracket(
    Real leg1_length,
    Real leg2_length,
    Real width,
    Real thickness,
    Real rib_thickness,
    Real rib_height,
    const std::string& name) {
  return fallback_.make_l_bracket(
      leg1_length, leg2_length, width, thickness, rib_thickness, rib_height, name);
}

BRepBody UsdBRepAdapter::make_cylinder(
    Real radius,
    Real height,
    Vec3 base_center,
    Vec3 axis,
    const std::string& name) {
  return fallback_.make_cylinder(radius, height, base_center, axis, name);
}

BRepBody UsdBRepAdapter::boolean_op(
    const BRepBody& a,
    const BRepBody& b,
    BooleanOp op,
    const std::string& name) {
#ifdef OPENMOLD_HAS_USD_BREP
  if (a.valid() && b.valid() && a.impl->smlib_solid && b.impl->smlib_solid) {
    auto res_solid = omni::solid::BooleanOps::Execute(
        *a.impl->smlib_solid, *b.impl->smlib_solid, static_cast<int>(op));
    auto data = std::make_shared<BRepBodyData>();
    data->smlib_solid = res_solid;
    BRepBody out;
    out.name = name.empty() ? (a.name + "_bool_" + b.name) : name;
    out.source_format = "usd_brep";
    out.is_exact_nurbs = true;
    auto bb = res_solid->GetBoundingBox();
    out.bbox.min_pt = Vec3{bb.min[0], bb.min[1], bb.min[2]};
    out.bbox.max_pt = Vec3{bb.max[0], bb.max[1], bb.max[2]};
    out.impl = std::move(data);
    return out;
  }
#endif
  return fallback_.boolean_op(a, b, op, name);
}

BRepBody UsdBRepAdapter::subtract_mold_cavity(
    const BRepBody& mold_block,
    const BRepBody& part_cavity,
    const std::string& name) {
#ifdef OPENMOLD_HAS_USD_BREP
  if (mold_block.valid() && part_cavity.valid() &&
      mold_block.impl->smlib_solid && part_cavity.impl->smlib_solid) {
    return boolean_op(mold_block, part_cavity, BooleanOp::Subtract, name);
  }
#endif
  return fallback_.subtract_mold_cavity(mold_block, part_cavity, name);
}

void UsdBRepAdapter::tag_faces_by_box(
    BRepBody& body, const BoundingBox& region, const std::string& tag_name) {
  fallback_.tag_faces_by_box(body, region, tag_name);
}

void UsdBRepAdapter::tag_faces_by_normal(
    BRepBody& body, const Vec3& normal_dir, Real min_dot, const std::string& tag_name) {
  fallback_.tag_faces_by_normal(body, normal_dir, min_dot, tag_name);
}

SurfaceMesh UsdBRepAdapter::tessellate(
    const BRepBody& body, const TessellationParams& params) const {
#ifdef OPENMOLD_HAS_USD_BREP
  if (body.valid() && body.impl->smlib_solid) {
    omni::solid::TessellationOptions opts;
    opts.chordTolerance = params.chord_tolerance;
    opts.maxEdgeLength = params.max_edge_length;
    opts.minEdgeLength = params.min_edge_length;
    auto raw = omni::solid::Tessellator::Tessellate(*body.impl->smlib_solid, opts);
    SurfaceMesh mesh;
    for (const auto& pt : raw.points) mesh.add_vertex(Vec3{pt[0], pt[1], pt[2]});
    for (size_t i = 0; i < raw.triangles.size(); ++i) {
      mesh.add_triangle(raw.triangles[i][0], raw.triangles[i][1], raw.triangles[i][2],
                        raw.faceTags[i]);
    }
    if (params.heal_surface) mesh.heal(1e-10);
    return mesh;
  }
#endif
  return fallback_.tessellate(body, params);
}

std::unique_ptr<IBRepKernel> create_default_brep_kernel() {
  return std::make_unique<UsdBRepAdapter>();
}

}  // namespace openmold::cad
