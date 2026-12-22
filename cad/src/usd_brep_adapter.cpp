#include <openmold/cad/usd_brep_adapter.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef OPENMOLD_HAS_USD_BREP
// Real upstream NVIDIA-Omniverse/usd-brep (Apache-2.0) SMLib + SM_API headers.
#include <SmApiBrep.h>
#include <SmApiGeneral.h>
#include <SmApiHeal.h>
#include <SmApiPrimitives.h>
#include <SmApiQueries.h>
#include <SmApiTessellationParams.h>
#include <SmBSplineCurve.h>
#include <SmBSplineSurface.h>
#include <SmBrep.h>
#include <SmEdge.h>
#include <SmFace.h>
#include <SmPoly.h>
#include <SmSurface.h>
#include <SmVector3d.h>
#include <SmVertex.h>
#ifdef OPENMOLD_HAS_USD_BREP_USD_IO
#include <SmApiUsd.h>
#endif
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

// --- Smooth C^2 RBF / IDW Displacement Field for CAD Reverse-Warpage Morphing ---
// Uses multiquadric RBF phi(r) = sqrt(r^2 + eps^2) augmented with a linear polynomial
// P(x) = c0 + c1*x + c2*y + c3*z so rigid motions and uniform shrinkage are reproduced
// exactly (C^infinity smooth). Falls back to compact Wendland C^2 Shepard weighting when
// sample count exceeds max_control_samples.
class SmoothWarpageMorphField {
 public:
  void fit(
      const std::vector<Vec3>& sample_points,
      const std::vector<Vec3>& target_disps,
      const WarpageMorphOptions& opts) {
    if (sample_points.size() != target_disps.size()) {
      throw std::invalid_argument(
          "morph_brep_for_warpage_compensation: sample_points and warpage_displacements size mismatch");
    }
    if (sample_points.empty()) {
      mode_ = Mode::Zero;
      return;
    }

    samples_ = sample_points;
    targets_ = target_disps;
    const size_t n = samples_.size();

    BoundingBox bb;
    for (const Vec3& p : samples_) bb.expand(p);
    const Real diag = std::max(bb.diagonal(), 1e-6);

    if (opts.rbf_support_radius > 0.0) {
      eps_ = opts.rbf_support_radius;
    } else {
      // Estimate characteristic spacing from bounding diagonal / N^(1/3).
      eps_ = std::max(0.25 * diag / std::cbrt(static_cast<Real>(std::max<size_t>(n, 1))), 1e-5 * diag);
    }

    if (n <= static_cast<size_t>(std::max<Index>(opts.max_control_samples, 1)) && n >= 1) {
      if (fit_rbf_exact(opts.rbf_regularization)) {
        mode_ = Mode::ExactRBF;
        return;
      }
    }

    // Large-cloud or rank-deficient fallback: smooth Wendland C^2 / inverse-distance weighting.
    support_r_ = (opts.rbf_support_radius > 0.0) ? opts.rbf_support_radius : (0.5 * diag);
    mode_ = Mode::SmoothIDW;
  }

  Vec3 evaluate(const Vec3& x) const noexcept {
    if (mode_ == Mode::Zero) return Vec3{0.0, 0.0, 0.0};
    const size_t n = samples_.size();

    if (mode_ == Mode::ExactRBF) {
      Vec3 d = poly_[0] + x.x * poly_[1] + x.y * poly_[2] + x.z * poly_[3];
      const Real eps2 = eps_ * eps_;
      for (size_t j = 0; j < n; ++j) {
        const Real r2 = norm2(x - samples_[j]);
        const Real phi = std::sqrt(r2 + eps2);
        d += phi * weights_[j];
      }
      return d;
    }

    // Smooth Wendland C^2 + inverse-distance fallback (never singular at sample points).
    const Real r_sup = std::max(support_r_, 1e-9);
    const Real eps2 = (0.05 * eps_) * (0.05 * eps_) + 1e-24;
    Vec3 num{0.0, 0.0, 0.0};
    Real den = 0.0;
    for (size_t j = 0; j < n; ++j) {
      const Real r2 = norm2(x - samples_[j]);
      const Real r = std::sqrt(r2);
      const Real q = r / r_sup;
      Real w = 0.0;
      if (q < 1.0) {
        const Real t = 1.0 - q;
        const Real t2 = t * t;
        w = (t2 * t2) * (4.0 * q + 1.0) / (r2 + eps2);
      } else {
        w = 1e-6 / (r2 + eps2);
      }
      num += w * targets_[j];
      den += w;
    }
    return (den > 1e-30) ? (num / den) : Vec3{0.0, 0.0, 0.0};
  }

  Real compute_rms_fit_error() const noexcept {
    if (samples_.empty()) return 0.0;
    Real sum_sq = 0.0;
    for (size_t i = 0; i < samples_.size(); ++i) {
      const Vec3 err = evaluate(samples_[i]) - targets_[i];
      sum_sq += norm2(err);
    }
    return std::sqrt(sum_sq / static_cast<Real>(samples_.size()));
  }

 private:
  enum class Mode : uint8_t { Zero, ExactRBF, SmoothIDW };
  Mode mode_{Mode::Zero};
  std::vector<Vec3> samples_;
  std::vector<Vec3> targets_;
  std::vector<Vec3> weights_;
  std::array<Vec3, 4> poly_{};
  Real eps_{1e-3};
  Real support_r_{1.0};

  bool fit_rbf_exact(Real reg) {
    const size_t n = samples_.size();
    const size_t m = n + 4;
    std::vector<double> A(m * m, 0.0);
    std::vector<std::array<double, 3>> B(m, {0.0, 0.0, 0.0});

    const double eps2 = static_cast<double>(eps_) * static_cast<double>(eps_);
    const double ridge = std::max(static_cast<double>(reg), 1e-12);
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) {
        const double r2 = static_cast<double>(norm2(samples_[i] - samples_[j]));
        A[i * m + j] = std::sqrt(r2 + eps2);
      }
      A[i * m + i] += ridge;
      A[i * m + (n + 0)] = 1.0;
      A[i * m + (n + 1)] = samples_[i].x;
      A[i * m + (n + 2)] = samples_[i].y;
      A[i * m + (n + 3)] = samples_[i].z;

      A[(n + 0) * m + i] = 1.0;
      A[(n + 1) * m + i] = samples_[i].x;
      A[(n + 2) * m + i] = samples_[i].y;
      A[(n + 3) * m + i] = samples_[i].z;

      B[i] = {targets_[i].x, targets_[i].y, targets_[i].z};
    }
    // Small stabilization on polynomial diagonal for coplanar/collinear point clouds
    // (e.g., planar plate samples with constant z!).
    for (size_t k = 0; k < 4; ++k) {
      A[(n + k) * m + (n + k)] = -ridge;
    }

    // Partial-pivoted Gaussian elimination solving A * X = B for all 3 components simultaneously.
    for (size_t col = 0; col < m; ++col) {
      size_t piv = col;
      double max_v = std::abs(A[col * m + col]);
      for (size_t row = col + 1; row < m; ++row) {
        const double v = std::abs(A[row * m + col]);
        if (v > max_v) {
          max_v = v;
          piv = row;
        }
      }
      if (max_v < 1e-15) return false;
      if (piv != col) {
        for (size_t k = col; k < m; ++k) std::swap(A[col * m + k], A[piv * m + k]);
        std::swap(B[col], B[piv]);
      }
      const double inv_piv = 1.0 / A[col * m + col];
      for (size_t row = col + 1; row < m; ++row) {
        const double factor = A[row * m + col] * inv_piv;
        if (std::abs(factor) < 1e-18) continue;
        for (size_t k = col + 1; k < m; ++k) {
          A[row * m + k] -= factor * A[col * m + k];
        }
        B[row][0] -= factor * B[col][0];
        B[row][1] -= factor * B[col][1];
        B[row][2] -= factor * B[col][2];
      }
    }

    std::vector<std::array<double, 3>> X(m, {0.0, 0.0, 0.0});
    for (size_t i = m; i-- > 0;) {
      double s0 = B[i][0], s1 = B[i][1], s2 = B[i][2];
      for (size_t k = i + 1; k < m; ++k) {
        const double aik = A[i * m + k];
        s0 -= aik * X[k][0];
        s1 -= aik * X[k][1];
        s2 -= aik * X[k][2];
      }
      const double diag = A[i * m + i];
      if (std::abs(diag) < 1e-15) return false;
      X[i] = {s0 / diag, s1 / diag, s2 / diag};
    }

    weights_.resize(n);
    for (size_t i = 0; i < n; ++i) {
      weights_[i] = Vec3{X[i][0], X[i][1], X[i][2]};
    }
    for (size_t k = 0; k < 4; ++k) {
      poly_[k] = Vec3{X[n + k][0], X[n + k][1], X[n + k][2]};
    }
    return true;
  }
};

void evaluate_g1_continuity_diagnostics(
    const SurfaceMesh& pre_mesh,
    const SurfaceMesh& post_mesh,
    const WarpageMorphOptions& opts,
    WarpageMorphReport& rep) {
  if (pre_mesh.num_triangles() != post_mesh.num_triangles() || pre_mesh.num_triangles() == 0) {
    rep.max_g1_normal_deviation_deg = 0.0;
    rep.mean_g1_normal_deviation_deg = 0.0;
    rep.g1_continuous = true;
    return;
  }

  struct EdgePair {
    Index a, b;
    bool operator==(const EdgePair& o) const noexcept { return a == o.a && b == o.b; }
  };
  struct EdgePairHash {
    size_t operator()(const EdgePair& e) const noexcept {
      return (static_cast<size_t>(e.a) * 73856093ULL) ^ (static_cast<size_t>(e.b) * 19349663ULL);
    }
  };

  const Index n_tris = pre_mesh.num_triangles();
  std::unordered_map<EdgePair, std::vector<Index>, EdgePairHash> edge_tris;
  edge_tris.reserve(static_cast<size_t>(n_tris) * 2);
  for (Index ti = 0; ti < n_tris; ++ti) {
    const auto& t = pre_mesh.triangles()[ti];
    const std::array<std::pair<Index, Index>, 3> es = {{{t.v0, t.v1}, {t.v1, t.v2}, {t.v2, t.v0}}};
    for (const auto& [u, v] : es) {
      edge_tris[EdgePair{std::min(u, v), std::max(u, v)}].push_back(ti);
    }
  }

  Real max_dev = 0.0;
  Real sum_dev = 0.0;
  Index smooth_edges = 0;

  for (const auto& [ek, tris] : edge_tris) {
    if (tris.size() != 2) continue;
    const Vec3 n0_pre = pre_mesh.triangle_normal(tris[0]);
    const Vec3 n1_pre = pre_mesh.triangle_normal(tris[1]);
    if (norm2(n0_pre) < 1e-24 || norm2(n1_pre) < 1e-24) continue;
    const Real ang_pre =
        std::acos(std::clamp(dot(n0_pre, n1_pre), -1.0, 1.0)) * (180.0 / kPi);
    if (ang_pre >= opts.g1_feature_angle_deg) continue;  // sharp CAD crease, not a smooth seam

    const Vec3 n0_post = post_mesh.triangle_normal(tris[0]);
    const Vec3 n1_post = post_mesh.triangle_normal(tris[1]);
    if (norm2(n0_post) < 1e-24 || norm2(n1_post) < 1e-24) continue;
    const Real ang_post =
        std::acos(std::clamp(dot(n0_post, n1_post), -1.0, 1.0)) * (180.0 / kPi);
    const Real dev = std::abs(ang_post - ang_pre);
    max_dev = std::max(max_dev, dev);
    sum_dev += dev;
    ++smooth_edges;
  }

  rep.max_g1_normal_deviation_deg = max_dev;
  rep.mean_g1_normal_deviation_deg =
      (smooth_edges > 0) ? (sum_dev / static_cast<Real>(smooth_edges)) : 0.0;
  rep.g1_continuous = (max_dev <= opts.max_g1_deviation_tol_deg);
}

#ifdef OPENMOLD_HAS_USD_BREP
void ensure_smlib_context() {
  static std::once_flag init_flag;
  std::call_once(init_flag, []() { SmApiCreateContext(); });
}

BoundingBox smlib_brep_bbox(const SmBrep* brep) {
  BoundingBox bb;
  if (!brep) return bb;
  SmPoint3d mn, mx;
  if (SmApiBrepBoundingBox(brep, FALSE, mn, mx) == SM_SUCCESS) {
    bb.min_pt = Vec3{mn.x, mn.y, mn.z};
    bb.max_pt = Vec3{mx.x, mx.y, mx.z};
  }
  return bb;
}

std::shared_ptr<SmBrep> wrap_smlib_brep(SmBrep* raw) {
  return std::shared_ptr<SmBrep>(raw, [](SmBrep* p) { delete p; });
}
#endif

}  // namespace

struct BRepBodyData {
  std::shared_ptr<CSGNode> root;
  std::vector<FaceTagRule> tag_rules;
#ifdef OPENMOLD_HAS_USD_BREP
  std::shared_ptr<SmBrep> smlib_brep;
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

BRepBody NativeBRepKernel::morph_brep_for_warpage_compensation(
    const BRepBody& body,
    const std::vector<Vec3>& sample_points,
    const std::vector<Vec3>& warpage_displacements,
    const WarpageMorphOptions& options,
    WarpageMorphReport* report,
    const TessellationParams& tess_params) const {
  if (!body.valid()) {
    throw std::invalid_argument(
        "NativeBRepKernel::morph_brep_for_warpage_compensation called on invalid BRepBody");
  }
  if (sample_points.size() != warpage_displacements.size()) {
    throw std::invalid_argument(
        "morph_brep_for_warpage_compensation: sample_points and warpage_displacements size mismatch");
  }

  // Target compensation displacement is -alpha * u_warp(x).
  std::vector<Vec3> target_disps(warpage_displacements.size());
  for (size_t i = 0; i < warpage_displacements.size(); ++i) {
    target_disps[i] = (-options.compensation_factor) * warpage_displacements[i];
  }

  SmoothWarpageMorphField field;
  field.fit(sample_points, target_disps, options);

  const SurfaceMesh pre_mesh = tessellate(body, tess_params);
  SurfaceMesh post_mesh = pre_mesh;

  WarpageMorphReport local_rep;
  local_rep.used_exact_nurbs_control_points = false;
  local_rep.pre_morph_volume = pre_mesh.signed_volume();
  local_rep.rms_sample_fit_error = field.compute_rms_fit_error();

  auto& verts = post_mesh.vertices();
  for (Vec3& v : verts) {
    const Vec3 d = field.evaluate(v);
    const Real mag = norm(d);
    if (mag > local_rep.max_applied_displacement) {
      local_rep.max_applied_displacement = mag;
    }
    v += d;
    ++local_rep.num_morphed_points;
  }

  local_rep.post_morph_volume = post_mesh.signed_volume();
  evaluate_g1_continuity_diagnostics(pre_mesh, post_mesh, options, local_rep);

  auto node = std::make_shared<CSGNode>();
  node->kind = CSGNode::Kind::Surface;
  node->surface = std::move(post_mesh);

  auto data = std::make_shared<BRepBodyData>();
  data->root = node;

  BRepBody out;
  out.name = body.name.empty() ? "morphed_brep" : (body.name + "_compensated");
  out.source_format = "morphed_brep";
  out.is_exact_nurbs = false;
  out.bbox = node->compute_bbox();
  out.impl = std::move(data);

  if (report) *report = local_rep;
  return out;
}

// --- UsdBRepAdapter Implementation (NVIDIA usd-brep SMLib/SM_API + Native Fallback) ---

UsdBRepAdapter::UsdBRepAdapter() {
#ifdef OPENMOLD_HAS_USD_BREP
  ensure_smlib_context();
#endif
}

std::string UsdBRepAdapter::kernel_name() const {
#ifdef OPENMOLD_HAS_USD_BREP
#ifdef OPENMOLD_HAS_USD_BREP_USD_IO
  return "NvidiaUsdBRep(SMLib+SM_API_USD)";
#else
  return "NvidiaUsdBRep(SMLib+SM_API)";
#endif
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
#if defined(OPENMOLD_HAS_USD_BREP) && defined(OPENMOLD_HAS_USD_BREP_USD_IO)
  ensure_smlib_context();
  std::vector<SmBrep*> imported;
  const SmStatus st = SmApiUsdImportBreps(filepath.c_str(), imported, TRUE);
  if (st == SM_SUCCESS && !imported.empty() && imported[0] != nullptr) {
    // Keep primary B-Rep; clean up any extra imported bodies.
    for (size_t i = 1; i < imported.size(); ++i) {
      delete imported[i];
    }
    auto data = std::make_shared<BRepBodyData>();
    data->smlib_brep = wrap_smlib_brep(imported[0]);

    BRepBody body;
    body.name = filepath;
    body.source_format = "usd_brep";
    body.is_exact_nurbs = true;
    body.bbox = smlib_brep_bbox(data->smlib_brep.get());
    body.impl = std::move(data);
    return body;
  }
  for (SmBrep* p : imported) delete p;
#endif
  return fallback_.load_usd(filepath);
}

void UsdBRepAdapter::save_usd(
    const BRepBody& body,
    const std::string& filepath,
    const TessellationParams& params) const {
#if defined(OPENMOLD_HAS_USD_BREP) && defined(OPENMOLD_HAS_USD_BREP_USD_IO)
  if (body.valid() && body.impl->smlib_brep) {
    ensure_smlib_context();
    // Copy first so export side effects (attribute/trim caching) do not mutate caller's body.
    SmBrep* copy_raw = nullptr;
    if (SmApiBrepCopy(body.impl->smlib_brep.get(), copy_raw) == SM_SUCCESS && copy_raw != nullptr) {
      auto guard = wrap_smlib_brep(copy_raw);
      if (SmApiUsdExportBrep(filepath.c_str(), guard.get(), TRUE, FALSE) == SM_SUCCESS) {
        return;
      }
    }
  }
#endif
  fallback_.save_usd(body, filepath, params);
}

BRepBody UsdBRepAdapter::make_box(
    Real lx, Real ly, Real lz, Vec3 origin, const std::string& name) {
#ifdef OPENMOLD_HAS_USD_BREP
  if (lx <= 0.0 || ly <= 0.0 || lz <= 0.0) {
    throw std::invalid_argument("UsdBRepAdapter::make_box requires positive dimensions");
  }
  ensure_smlib_context();
  SmBrep* raw = nullptr;
  const SmApiStatus st = SmApiCreateBox(SmVector3d(origin.x, origin.y, origin.z), lx, ly, lz, raw);
  if (st == SM_SUCCESS && raw != nullptr) {
    auto data = std::make_shared<BRepBodyData>();
    data->smlib_brep = wrap_smlib_brep(raw);

    BRepBody body;
    body.name = name;
    body.source_format = "usd_brep";
    body.is_exact_nurbs = true;
    body.bbox = smlib_brep_bbox(data->smlib_brep.get());
    body.impl = std::move(data);
    return body;
  }
  delete raw;
#endif
  return fallback_.make_box(lx, ly, lz, origin, name);
}

BRepBody UsdBRepAdapter::make_plate(
    Real lx, Real ly, Real thickness, const std::string& name) {
#ifdef OPENMOLD_HAS_USD_BREP
  BRepBody body = make_box(lx, ly, thickness, {0.0, 0.0, 0.0}, name);
  tag_faces_by_normal(body, Vec3{0.0, 0.0, -1.0}, 0.99, "bottom_wall");
  tag_faces_by_normal(body, Vec3{0.0, 0.0, 1.0}, 0.99, "top_wall");
  return body;
#else
  return fallback_.make_plate(lx, ly, thickness, name);
#endif
}

BRepBody UsdBRepAdapter::make_ribbed_plate(
    Real lx,
    Real ly,
    Real base_thickness,
    Real rib_thickness,
    Real rib_height,
    Index num_ribs,
    const std::string& name) {
#ifdef OPENMOLD_HAS_USD_BREP
  if (lx <= 0.0 || ly <= 0.0 || base_thickness <= 0.0 ||
      rib_thickness <= 0.0 || rib_height <= 0.0 || num_ribs < 1) {
    throw std::invalid_argument("UsdBRepAdapter::make_ribbed_plate invalid dimensions");
  }
  if (rib_thickness * static_cast<Real>(num_ribs) >= lx) {
    throw std::invalid_argument("UsdBRepAdapter::make_ribbed_plate ribs exceed plate length");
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
  tag_faces_by_normal(combined, Vec3{0.0, 0.0, -1.0}, 0.99, "base_bottom");
  BoundingBox rib_zone;
  rib_zone.min_pt = Vec3{-1e-6, -1e-6, base_thickness + 1e-7};
  rib_zone.max_pt = Vec3{lx + 1e-6, ly + 1e-6, base_thickness + rib_height + 1e-6};
  tag_faces_by_box(combined, rib_zone, "rib_wall");
  return combined;
#else
  return fallback_.make_ribbed_plate(
      lx, ly, base_thickness, rib_thickness, rib_height, num_ribs, name);
#endif
}

BRepBody UsdBRepAdapter::make_l_bracket(
    Real leg1_length,
    Real leg2_length,
    Real width,
    Real thickness,
    Real rib_thickness,
    Real rib_height,
    const std::string& name) {
#ifdef OPENMOLD_HAS_USD_BREP
  if (leg1_length <= thickness || leg2_length <= thickness || width <= 0.0 || thickness <= 0.0) {
    throw std::invalid_argument("UsdBRepAdapter::make_l_bracket invalid dimensions");
  }
  BRepBody leg1 = make_box(leg1_length, width, thickness, {0.0, 0.0, 0.0}, name + "_leg1");
  BRepBody leg2 = make_box(thickness, width, leg2_length, {0.0, 0.0, 0.0}, name + "_leg2");
  BRepBody bracket = boolean_op(leg1, leg2, BooleanOp::Union, name);
  if (rib_thickness > 0.0 && rib_height > 0.0) {
    if (rib_thickness >= width) {
      throw std::invalid_argument("UsdBRepAdapter::make_l_bracket rib_thickness >= width");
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
#else
  return fallback_.make_l_bracket(
      leg1_length, leg2_length, width, thickness, rib_thickness, rib_height, name);
#endif
}

BRepBody UsdBRepAdapter::make_cylinder(
    Real radius,
    Real height,
    Vec3 base_center,
    Vec3 axis,
    const std::string& name) {
#ifdef OPENMOLD_HAS_USD_BREP
  const Real alen = norm(axis);
  if (radius <= 0.0 || height <= 0.0 || alen <= 1e-15) {
    throw std::invalid_argument("UsdBRepAdapter::make_cylinder invalid dimensions");
  }
  ensure_smlib_context();
  SmBrep* raw = nullptr;
  const SmVector3d origin(base_center.x, base_center.y, base_center.z);
  const SmApiStatus st = SmApiCreateCylinder(origin, radius, height, raw);
  if (st == SM_SUCCESS && raw != nullptr) {
    auto brep = wrap_smlib_brep(raw);
    const Vec3 unit_axis = axis / alen;
    const Real cos_a = std::clamp(unit_axis.z, -1.0, 1.0);
    if (cos_a < 1.0 - 1e-12) {
      Vec3 rot_axis = cross(Vec3{0.0, 0.0, 1.0}, unit_axis);
      Real rlen = norm(rot_axis);
      if (rlen < 1e-12) {
        rot_axis = Vec3{1.0, 0.0, 0.0};
      } else {
        rot_axis = rot_axis / rlen;
      }
      const Real angle_deg = std::acos(cos_a) * (180.0 / kPi);
      SmApiRotate(
          brep.get(),
          origin,
          SmVector3d(rot_axis.x, rot_axis.y, rot_axis.z),
          angle_deg);
    }

    auto data = std::make_shared<BRepBodyData>();
    data->smlib_brep = std::move(brep);

    BRepBody body;
    body.name = name;
    body.source_format = "usd_brep";
    body.is_exact_nurbs = true;
    body.bbox = smlib_brep_bbox(data->smlib_brep.get());
    body.impl = std::move(data);
    return body;
  }
  delete raw;
#endif
  return fallback_.make_cylinder(radius, height, base_center, axis, name);
}

BRepBody UsdBRepAdapter::boolean_op(
    const BRepBody& a,
    const BRepBody& b,
    BooleanOp op,
    const std::string& name) {
#ifdef OPENMOLD_HAS_USD_BREP
  if (a.valid() && b.valid() && a.impl->smlib_brep && b.impl->smlib_brep) {
    ensure_smlib_context();
    // Deep-copy both operands because SmApiBoolean* mutates pBrep1 in-place and deletes pBrep2.
    SmBrep* copy_a = nullptr;
    SmBrep* copy_b = nullptr;
    if (SmApiBrepCopy(a.impl->smlib_brep.get(), copy_a) != SM_SUCCESS || copy_a == nullptr) {
      delete copy_a;
      throw std::runtime_error("UsdBRepAdapter::boolean_op SmApiBrepCopy(a) failed");
    }
    auto guard_a = wrap_smlib_brep(copy_a);
    if (SmApiBrepCopy(b.impl->smlib_brep.get(), copy_b) != SM_SUCCESS || copy_b == nullptr) {
      delete copy_b;
      throw std::runtime_error("UsdBRepAdapter::boolean_op SmApiBrepCopy(b) failed");
    }
    std::unique_ptr<SmBrep> guard_b(copy_b);

    SmBrep* res_raw = nullptr;
    SmApiStatus st = SM_ERR;
    switch (op) {
      case BooleanOp::Union:
        st = SmApiBooleanUnion(guard_a.get(), guard_b.get(), res_raw);
        break;
      case BooleanOp::Subtract:
        st = SmApiBooleanDifference(guard_a.get(), guard_b.get(), res_raw);
        break;
      case BooleanOp::Intersect:
        st = SmApiBooleanIntersection(guard_a.get(), guard_b.get(), res_raw);
        break;
    }
    if (st == SM_SUCCESS) {
      // On success SM_API deletes pBrep2 and aliases res_raw == guard_a.get().
      guard_b.release();
      auto data = std::make_shared<BRepBodyData>();
      data->smlib_brep = std::move(guard_a);

      BRepBody out;
      out.name = name.empty() ? (a.name + "_bool_" + b.name) : name;
      out.source_format = "usd_brep";
      out.is_exact_nurbs = true;
      out.bbox = smlib_brep_bbox(data->smlib_brep.get());
      out.impl = std::move(data);
      return out;
    }
    throw std::runtime_error("UsdBRepAdapter::boolean_op SMLib Boolean failed with status " +
                             std::to_string(static_cast<int>(st)));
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
      mold_block.impl->smlib_brep && part_cavity.impl->smlib_brep) {
    BRepBody out = boolean_op(mold_block, part_cavity, BooleanOp::Subtract, name);
    tag_faces_by_box(out, part_cavity.bbox, "cavity_wall");
    return out;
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
  if (body.valid() && body.impl->smlib_brep) {
    ensure_smlib_context();
    SmTessellationParams sm_params;
    sm_params.dChordHeightTol = params.chord_tolerance;
    sm_params.dMaxEdgeLength = params.max_edge_length;

    SmPolyBrep* poly_raw = nullptr;
    const SmApiStatus st = SmApiTessellate(body.impl->smlib_brep.get(), poly_raw, sm_params);
    if (st != SM_SUCCESS || poly_raw == nullptr) {
      delete poly_raw;
      throw std::runtime_error("UsdBRepAdapter::tessellate SmApiTessellate failed");
    }
    std::unique_ptr<SmPolyBrep> poly(poly_raw);

    SmTArray<SmPolyVertex*> poly_verts;
    SmTArray<SmPolyFace*> poly_faces;
    poly->GetPolyVertices(poly_verts);
    poly->GetPolyFaces(poly_faces);

    SurfaceMesh mesh;
    std::unordered_map<const SmPolyVertex*, Index> vmap;
    vmap.reserve(static_cast<size_t>(poly_verts.GetSize()) * 2);

    for (ULONG i = 0; i < poly_verts.GetSize(); ++i) {
      const SmPolyVertex* pv = poly_verts[i];
      const SmPoint3d pt = pv->GetPoint();
      const Index idx = mesh.add_vertex(Vec3{pt.x, pt.y, pt.z});
      vmap.emplace(pv, idx);
    }

    std::unordered_map<const SmFace*, int32_t> face_tag_map;
    for (ULONG i = 0; i < poly_faces.GetSize(); ++i) {
      SmPolyFace* pf = poly_faces[i];
      SmPolyLoop* loop = pf->GetOuterPolyLoop();
      if (!loop) continue;

      SmTArray<SmPolyEdge*> poly_edges;
      loop->GetPolyEdges(poly_edges);
      const ULONG nedges = poly_edges.GetSize();
      if (nedges < 3) continue;

      int32_t tag_id = 0;
      const SmFace* orig_face = pf->GetOriginalFace();
      if (orig_face != nullptr) {
        auto it = face_tag_map.find(orig_face);
        if (it == face_tag_map.end()) {
          tag_id = mesh.register_tag("brep_face_" + std::to_string(face_tag_map.size()));
          face_tag_map.emplace(orig_face, tag_id);
        } else {
          tag_id = it->second;
        }
      }

      std::vector<Index> loop_v;
      loop_v.reserve(static_cast<size_t>(nedges));
      for (ULONG e = 0; e < nedges; ++e) {
        const SmPolyVertex* sv = poly_edges[e]->GetStartPolyVertex();
        auto vit = vmap.find(sv);
        if (vit != vmap.end()) loop_v.push_back(vit->second);
      }
      for (size_t k = 1; k + 1 < loop_v.size(); ++k) {
        mesh.add_triangle(loop_v[0], loop_v[k], loop_v[k + 1], tag_id);
      }
    }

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
#endif
  return fallback_.tessellate(body, params);
}

BRepBody UsdBRepAdapter::morph_brep_for_warpage_compensation(
    const BRepBody& body,
    const std::vector<Vec3>& sample_points,
    const std::vector<Vec3>& warpage_displacements,
    const WarpageMorphOptions& options,
    WarpageMorphReport* report,
    const TessellationParams& tess_params) const {
#ifdef OPENMOLD_HAS_USD_BREP
  if (body.valid() && body.impl->smlib_brep) {
    ensure_smlib_context();
    if (sample_points.size() != warpage_displacements.size()) {
      throw std::invalid_argument(
          "UsdBRepAdapter::morph_brep_for_warpage_compensation size mismatch");
    }

    std::vector<Vec3> target_disps(warpage_displacements.size());
    for (size_t i = 0; i < warpage_displacements.size(); ++i) {
      target_disps[i] = (-options.compensation_factor) * warpage_displacements[i];
    }
    SmoothWarpageMorphField field;
    field.fit(sample_points, target_disps, options);

    const SurfaceMesh pre_mesh = tessellate(body, tess_params);

    SmBrep* copy_raw = nullptr;
    if (SmApiBrepCopy(body.impl->smlib_brep.get(), copy_raw) != SM_SUCCESS || copy_raw == nullptr) {
      delete copy_raw;
      throw std::runtime_error(
          "UsdBRepAdapter::morph_brep_for_warpage_compensation SmApiBrepCopy failed");
    }
    auto morphed = wrap_smlib_brep(copy_raw);

    // Promote analytic faces/edges (planes, cylinders, cones, spheres, tori) to exact NURBS.
    if (options.preserve_exact_nurbs) {
      SmApiTurnToNurbs(morphed.get());
    }

    WarpageMorphReport local_rep;
    local_rep.used_exact_nurbs_control_points = true;
    local_rep.pre_morph_volume = pre_mesh.signed_volume();
    local_rep.rms_sample_fit_error = field.compute_rms_fit_error();

    // 1. Morph NURBS surface control nets directly (deduplicating shared SmSurface pointers).
    SmTArray<SmFace*> faces;
    SmApiGetFaces(morphed.get(), faces);
    std::unordered_set<const SmSurface*> visited_surfs;
    for (ULONG fi = 0; fi < faces.GetSize(); ++fi) {
      SmSurface* surf = faces[fi]->GetSurface();
      if (!surf || !visited_surfs.insert(surf).second) continue;
      SmBSplineSurface* nurbs = SM_CAST_PTR(SmBSplineSurface, surf);
      if (!nurbs) continue;
      const ULONG nu = nurbs->GetNumberControlPoints(SM_SP_U);
      const ULONG nv = nurbs->GetNumberControlPoints(SM_SP_V);
      const SmControlPointFormType form =
          nurbs->IsRational() ? SM_CP_EUCLIDIAN_RATIONAL : SM_CP_NON_RATIONAL;
      for (ULONG u = 0; u < nu; ++u) {
        for (ULONG v = 0; v < nv; ++v) {
          SmPoint3d cp;
          double w = 1.0;
          if (nurbs->GetControlPoint(form, u, v, cp, w) == SM_SUCCESS) {
            const Vec3 p{cp.x, cp.y, cp.z};
            const Vec3 d = field.evaluate(p);
            local_rep.max_applied_displacement =
                std::max(local_rep.max_applied_displacement, norm(d));
            const SmPoint3d moved(p.x + d.x, p.y + d.y, p.z + d.z);
            nurbs->SetControlPoint(form, u, v, moved, w);
            ++local_rep.num_morphed_points;
          }
        }
      }
      ++local_rep.num_morphed_nurbs_surfaces;
    }

    // 2. Morph 3D NURBS edge curve control polygons (deduplicating shared SmCurve pointers).
    SmTArray<SmEdge*> edges;
    SmApiGetEdges(morphed.get(), edges);
    std::unordered_set<const SmCurve*> visited_curves;
    for (ULONG ei = 0; ei < edges.GetSize(); ++ei) {
      SmCurve* crv = edges[ei]->GetCurve();
      if (!crv || !visited_curves.insert(crv).second) continue;
      SmBSplineCurve* ncrv = SM_CAST_PTR(SmBSplineCurve, crv);
      if (!ncrv) continue;
      const ULONG nc = ncrv->GetNumberControlPoints();
      const SmControlPointFormType form =
          ncrv->IsRational() ? SM_CP_EUCLIDIAN_RATIONAL : SM_CP_NON_RATIONAL;
      for (ULONG c = 0; c < nc; ++c) {
        SmPoint3d cp;
        double w = 1.0;
        if (ncrv->GetControlPoint(form, c, cp, w) == SM_SUCCESS) {
          const Vec3 p{cp.x, cp.y, cp.z};
          const Vec3 d = field.evaluate(p);
          local_rep.max_applied_displacement =
              std::max(local_rep.max_applied_displacement, norm(d));
          ncrv->SetControlPoint(form, c, SmPoint3d(p.x + d.x, p.y + d.y, p.z + d.z), w);
          ++local_rep.num_morphed_points;
        }
      }
      ++local_rep.num_morphed_nurbs_curves;
    }

    // 3. Morph B-Rep topology vertices and refresh caches + heal trim curves.
    SmTArray<SmVertex*> verts;
    SmApiGetVertices(morphed.get(), verts);
    for (ULONG vi = 0; vi < verts.GetSize(); ++vi) {
      const SmPoint3d pt = verts[vi]->GetPoint();
      const Vec3 p{pt.x, pt.y, pt.z};
      const Vec3 d = field.evaluate(p);
      verts[vi]->SetPoint(SmPoint3d(p.x + d.x, p.y + d.y, p.z + d.z));
    }

    morphed->DeleteStaleCaches();
    SmApiHealBrep(morphed.get());

    auto data = std::make_shared<BRepBodyData>();
    data->smlib_brep = std::move(morphed);
    data->tag_rules = body.impl->tag_rules;

    BRepBody out;
    out.name = body.name.empty() ? "morphed_usd_brep" : (body.name + "_compensated");
    out.source_format = "usd_brep";
    out.is_exact_nurbs = true;
    out.bbox = smlib_brep_bbox(data->smlib_brep.get());
    out.impl = std::move(data);

    const SurfaceMesh post_mesh = tessellate(out, tess_params);
    local_rep.post_morph_volume = post_mesh.signed_volume();
    evaluate_g1_continuity_diagnostics(pre_mesh, post_mesh, options, local_rep);

    if (report) *report = local_rep;
    return out;
  }
#endif
  return fallback_.morph_brep_for_warpage_compensation(
      body, sample_points, warpage_displacements, options, report, tess_params);
}

BRepBody morph_brep_for_warpage_compensation(
    const BRepBody& body,
    const std::vector<Vec3>& sample_points,
    const std::vector<Vec3>& warpage_displacements,
    const WarpageMorphOptions& options,
    WarpageMorphReport* report,
    const TessellationParams& tess_params) {
  UsdBRepAdapter adapter;
  return adapter.morph_brep_for_warpage_compensation(
      body, sample_points, warpage_displacements, options, report, tess_params);
}

std::unique_ptr<IBRepKernel> create_default_brep_kernel() {
  return std::make_unique<UsdBRepAdapter>();
}

}  // namespace openmold::cad
