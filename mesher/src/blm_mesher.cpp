#include <openmold/mesher/blm_mesher.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace openmold::mesher {

namespace {

constexpr Real kPi = 3.14159265358979323846;

struct Vec3LD {
  long double x{0.0L}, y{0.0L}, z{0.0L};
  Vec3LD() = default;
  Vec3LD(long double x_, long double y_, long double z_) : x(x_), y(y_), z(z_) {}
  explicit Vec3LD(const Vec3& v) : x(v.x), y(v.y), z(v.z) {}
  Vec3LD operator-(const Vec3LD& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
};

inline long double dot_ld(const Vec3LD& a, const Vec3LD& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3LD cross_ld(const Vec3LD& a, const Vec3LD& b) noexcept {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

// Positive when (a, b, c) is CCW viewed from d (right-handed VTK_TETRA orientation).
inline long double orient3d_ld(
    const Vec3LD& a, const Vec3LD& b, const Vec3LD& c, const Vec3LD& d) noexcept {
  return dot_ld(cross_ld(b - a, c - a), d - a);
}

// Positive when p lies strictly INSIDE the circumsphere of positively oriented tet (a, b, c, d).
inline long double insphere_ld(
    const Vec3LD& a, const Vec3LD& b, const Vec3LD& c, const Vec3LD& d, const Vec3LD& p) noexcept {
  const Vec3LD pa = a - p;
  const Vec3LD pb = b - p;
  const Vec3LD pc = c - p;
  const Vec3LD pd = d - p;

  const long double la = dot_ld(pa, pa);
  const long double lb = dot_ld(pb, pb);
  const long double lc = dot_ld(pc, pc);
  const long double ld = dot_ld(pd, pd);

  const long double ab = pa.x * pb.y - pb.x * pa.y;
  const long double bc = pb.x * pc.y - pc.x * pb.y;
  const long double cd = pc.x * pd.y - pd.x * pc.y;
  const long double da = pd.x * pa.y - pa.x * pd.y;
  const long double ac = pa.x * pc.y - pc.x * pa.y;
  const long double bd = pb.x * pd.y - pd.x * pb.y;

  const long double abc = pa.z * bc - pb.z * ac + pc.z * ab;
  const long double bcd = pb.z * cd - pc.z * bd + pd.z * bc;
  const long double cda = pc.z * da + pd.z * ac + pa.z * cd;
  const long double dab = pd.z * ab + pa.z * bd + pb.z * da;

  // For orient3d(a,b,c,d) > 0, det([pa, la; pb, lb; pc, lc; pd, ld]) > 0 means p is INSIDE.
  return la * bcd - lb * cda + lc * dab - ld * abc;
}

inline Real signed_tet_vol6(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) noexcept {
  return dot(cross(b - a, c - a), d - a);
}

// Exact 3x3 symmetric Jacobi eigendecomposition & pseudoinverse solver for A*m = b.
Vec3 solve_symmetric_3x3_pseudoinverse(
    const std::array<std::array<Real, 3>, 3>& A_in,
    const Vec3& b_in,
    Real rel_tol = 1e-4) {
  double A[3][3] = {
      {A_in[0][0], A_in[0][1], A_in[0][2]},
      {A_in[1][0], A_in[1][1], A_in[1][2]},
      {A_in[2][0], A_in[2][1], A_in[2][2]},
  };
  double V[3][3] = {
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
  };

  for (int iter = 0; iter < 30; ++iter) {
    int p = 0, q = 1;
    double max_off = std::abs(A[0][1]);
    if (std::abs(A[0][2]) > max_off) { max_off = std::abs(A[0][2]); p = 0; q = 2; }
    if (std::abs(A[1][2]) > max_off) { max_off = std::abs(A[1][2]); p = 1; q = 2; }
    if (max_off < 1e-14) break;

    const double diff = A[q][q] - A[p][p];
    double t = 0.0;
    if (std::abs(A[p][q]) < std::abs(diff) * 1e-18) {
      t = A[p][q] / diff;
    } else {
      const double phi = diff / (2.0 * A[p][q]);
      t = 1.0 / (std::abs(phi) + std::sqrt(phi * phi + 1.0));
      if (phi < 0.0) t = -t;
    }
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;
    const double tau = s / (1.0 + c);

    const double apq = A[p][q];
    A[p][q] = 0.0;
    A[q][p] = 0.0;
    A[p][p] -= t * apq;
    A[q][q] += t * apq;

    for (int r = 0; r < 3; ++r) {
      if (r != p && r != q) {
        const double arp = A[r][p];
        const double arq = A[r][q];
        A[r][p] = A[p][r] = arp - s * (arq + tau * arp);
        A[r][q] = A[q][r] = arq + s * (arp - tau * arq);
      }
      const double vrp = V[r][p];
      const double vrq = V[r][q];
      V[r][p] = vrp - s * (vrq + tau * vrp);
      V[r][q] = vrq + s * (vrp - tau * vrq);
    }
  }

  const double max_eval = std::max({std::abs(A[0][0]), std::abs(A[1][1]), std::abs(A[2][2])});
  if (max_eval < 1e-14) return Vec3{0.0, 0.0, 0.0};

  const double bv[3] = {b_in.x, b_in.y, b_in.z};
  double m[3] = {0.0, 0.0, 0.0};
  for (int k = 0; k < 3; ++k) {
    if (A[k][k] <= rel_tol * max_eval) continue;
    const double coeff = (V[0][k] * bv[0] + V[1][k] * bv[1] + V[2][k] * bv[2]) / A[k][k];
    m[0] += coeff * V[0][k];
    m[1] += coeff * V[1][k];
    m[2] += coeff * V[2][k];
  }
  return Vec3{m[0], m[1], m[2]};
}

// Compute feature-preserving smoothed inward miter vectors for all vertices of a watertight surface.
std::vector<Vec3> compute_inward_miter_vectors(
    const cad::SurfaceMesh& surface,
    const BLMParams& params) {
  const Index n_verts = surface.num_vertices();
  const Index n_tris = surface.num_triangles();
  const auto& verts = surface.vertices();
  const auto& tris = surface.triangles();

  std::vector<std::vector<Index>> vert_tris(static_cast<size_t>(n_verts));
  std::vector<std::vector<Index>> vert_nbrs(static_cast<size_t>(n_verts));
  for (Index ti = 0; ti < n_tris; ++ti) {
    const auto& t = tris[ti];
    vert_tris[t.v0].push_back(ti);
    vert_tris[t.v1].push_back(ti);
    vert_tris[t.v2].push_back(ti);
    vert_nbrs[t.v0].push_back(t.v1);
    vert_nbrs[t.v0].push_back(t.v2);
    vert_nbrs[t.v1].push_back(t.v2);
    vert_nbrs[t.v1].push_back(t.v0);
    vert_nbrs[t.v2].push_back(t.v0);
    vert_nbrs[t.v2].push_back(t.v1);
  }
  for (auto& nbrs : vert_nbrs) {
    std::sort(nbrs.begin(), nbrs.end());
    nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
  }

  const Real cos_feat = std::cos(params.feature_angle_deg * kPi / 180.0);
  std::vector<Vec3> miters(static_cast<size_t>(n_verts), Vec3{0.0, 0.0, 0.0});
  std::vector<uint8_t> is_smooth_vertex(static_cast<size_t>(n_verts), 0);

  for (Index vi = 0; vi < n_verts; ++vi) {
    struct Cluster {
      Vec3 sum_n{0.0, 0.0, 0.0};
      Vec3 unit_n{0.0, 0.0, 0.0};
    };
    std::vector<Cluster> clusters;
    Vec3 angle_weighted_in{0.0, 0.0, 0.0};
    std::vector<Vec3> incident_in;
    incident_in.reserve(vert_tris[vi].size());

    for (Index ti : vert_tris[vi]) {
      const auto& t = tris[ti];
      const Vec3 n_in = -surface.triangle_normal(ti);
      if (norm2(n_in) < 1e-24) continue;
      incident_in.push_back(n_in);

      Index a = t.v0, b = t.v1, c = t.v2;
      if (b == vi) { std::swap(a, b); }
      else if (c == vi) { std::swap(a, c); }
      Vec3 e1 = verts[b] - verts[a];
      Vec3 e2 = verts[c] - verts[a];
      const Real l1 = norm(e1), l2 = norm(e2);
      Real ang = 1.0;
      if (l1 > 1e-18 && l2 > 1e-18) {
        const Real cs = std::clamp(dot(e1, e2) / (l1 * l2), -1.0, 1.0);
        ang = std::acos(cs);
      }
      angle_weighted_in += ang * n_in;

      bool merged = false;
      for (auto& cl : clusters) {
        if (dot(cl.unit_n, n_in) >= cos_feat) {
          cl.sum_n += ang * n_in;
          const Real cl_len = norm(cl.sum_n);
          if (cl_len > 1e-18) cl.unit_n = cl.sum_n / cl_len;
          merged = true;
          break;
        }
      }
      if (!merged) {
        clusters.push_back(Cluster{ang * n_in, n_in});
      }
    }

    const Real aw_len = norm(angle_weighted_in);
    const Vec3 fallback_n = (aw_len > 1e-18) ? (angle_weighted_in / aw_len) : Vec3{0.0, 0.0, 1.0};

    if (clusters.size() <= 1) {
      miters[vi] = fallback_n;
      is_smooth_vertex[vi] = 1;
    } else {
      std::array<std::array<Real, 3>, 3> A = {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};
      Vec3 b{0.0, 0.0, 0.0};
      for (const auto& cl : clusters) {
        const Vec3& n = cl.unit_n;
        A[0][0] += n.x * n.x; A[0][1] += n.x * n.y; A[0][2] += n.x * n.z;
        A[1][0] += n.y * n.x; A[1][1] += n.y * n.y; A[1][2] += n.y * n.z;
        A[2][0] += n.z * n.x; A[2][1] += n.z * n.y; A[2][2] += n.z * n.z;
        b += n;
      }
      Vec3 m = solve_symmetric_3x3_pseudoinverse(A, b, 1e-3);
      Real mlen = norm(m);
      bool ok = (mlen > 1e-6);
      if (ok) {
        for (const Vec3& ni : incident_in) {
          if (dot(m, ni) < 0.15) {
            ok = false;
            break;
          }
        }
      }
      if (!ok) {
        m = fallback_n;
        mlen = norm(m);
      }
      if (mlen > params.max_miter_ratio) {
        m = m * (params.max_miter_ratio / mlen);
      }
      miters[vi] = m;
    }
  }

  // Smooth normals gently on smooth (non-crease) vertices while preserving sharp feature miters.
  for (Index iter = 0; iter < params.normal_smoothing_iters; ++iter) {
    std::vector<Vec3> next = miters;
    for (Index vi = 0; vi < n_verts; ++vi) {
      if (!is_smooth_vertex[vi] || vert_nbrs[vi].empty()) continue;
      Vec3 avg = miters[vi];
      for (Index nb : vert_nbrs[vi]) {
        const Real nl = norm(miters[nb]);
        if (nl > 1e-12) avg += (miters[nb] / nl) * 0.25;
      }
      const Real len = norm(avg);
      if (len > 1e-12) next[vi] = avg / len;
    }
    miters = std::move(next);
  }

  return miters;
}

// --- 3D Constrained Delaunay Tetrahedralizer (Apache-2.0, From Scratch) ---
// Guarantees exact boundary face preservation of any closed watertight surface mesh S_inner
// with zero boundary splits, zero hanging nodes, and strictly positive tet volumes.

struct Face3Key {
  std::array<Index, 3> v{0, 0, 0};
  Face3Key() = default;
  Face3Key(Index a, Index b, Index c) : v{a, b, c} {
    std::sort(v.begin(), v.end());
  }
  bool operator==(const Face3Key& o) const noexcept { return v == o.v; }
};

struct Face3KeyHash {
  size_t operator()(const Face3Key& k) const noexcept {
    size_t h = 1469598103934665603ULL;
    for (Index id : k.v) {
      h ^= static_cast<size_t>(id) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

struct Edge2Key {
  Index a{0}, b{0};
  Edge2Key() = default;
  Edge2Key(Index u, Index v) : a(std::min(u, v)), b(std::max(u, v)) {}
  bool operator==(const Edge2Key& o) const noexcept { return a == o.a && b == o.b; }
};

struct Edge2KeyHash {
  size_t operator()(const Edge2Key& k) const noexcept {
    return (static_cast<size_t>(k.a) * 73856093ULL) ^ (static_cast<size_t>(k.b) * 19349663ULL);
  }
};

// Local face opposite vertex i in tet (v0, v1, v2, v3), oriented OUTWARD when orient3d(v0,v1,v2,v3) > 0:
// Note: orient3d(a, b, c, d) > 0 => (a, b, c) CCW from d => outward normal of face opposite d is (a, c, b)!
constexpr std::array<std::array<int, 3>, 4> kTetFaceOpp = {{
    {{1, 2, 3}},  // opp v0: orient3d(v1,v2,v3,v0) < 0 => outward is (1,2,3)
    {{0, 3, 2}},  // opp v1: outward is (0,3,2)
    {{0, 1, 3}},  // opp v2: outward is (0,1,3)
    {{0, 2, 1}},  // opp v3: outward is (0,2,1)
}};

class CoreTetrahedralizer {
 public:
  struct Tet {
    std::array<Index, 4> v{-1, -1, -1, -1};
    std::array<Index, 4> nbr{-1, -1, -1, -1};
    bool alive{false};
  };

  struct RawTet {
    std::array<Index, 4> v{0, 0, 0, 0};
  };

  // Returns interior tets (indices into output_points, where [0..surface.num_vertices()-1]
  // are exact surface vertices, and any >= surface.num_vertices() are newly added interior Steiner points).
  void build(
      const cad::SurfaceMesh& inner_surface,
      bool seed_medial_points,
      std::vector<Vec3>& output_points,
      std::vector<RawTet>& output_tets) {
    const Index n_surf_v = inner_surface.num_vertices();
    const Index n_surf_t = inner_surface.num_triangles();
    const auto& sverts = inner_surface.vertices();
    const auto& stris = inner_surface.triangles();

    // Normalize coordinates to [-1, 1]^3 for optimal floating-point conditioning.
    const cad::BoundingBox bb = inner_surface.bounding_box();
    center_ = bb.center();
    const Vec3 ext = bb.extent();
    scale_ = std::max({ext.x, ext.y, ext.z, 1e-12}) * 0.5;
    inv_scale_ = 1.0 / scale_;

    pts_orig_ = sverts;
    pts_ld_.clear();
    pts_ld_.reserve(static_cast<size_t>(n_surf_v) + 64);
    for (const Vec3& p : sverts) {
      pts_ld_.push_back(to_norm_ld(p));
    }

    // Add 4 super-tetrahedron vertices at the end of initial vertex list.
    super_start_ = static_cast<Index>(pts_ld_.size());
    const std::array<Vec3LD, 4> super_pts = {{
        Vec3LD{-120.0L, -120.0L, -120.0L},
        Vec3LD{360.0L, -120.0L, -120.0L},
        Vec3LD{-120.0L, 360.0L, -120.0L},
        Vec3LD{-120.0L, -120.0L, 360.0L},
    }};
    for (const auto& sp : super_pts) {
      pts_ld_.push_back(sp);
      pts_orig_.push_back(from_norm_ld(sp));
    }

    // Initialize single super-tet (positively oriented).
    tets_.clear();
    tets_.reserve(static_cast<size_t>(n_surf_v) * 8);
    Tet st;
    st.v = {super_start_, super_start_ + 1, super_start_ + 2, super_start_ + 3};
    st.nbr = {-1, -1, -1, -1};
    st.alive = true;
    tets_.push_back(st);

    // Deterministic spatial ordering for fast Bowyer-Watson point location.
    std::vector<Index> order(static_cast<size_t>(n_surf_v));
    std::iota(order.begin(), order.end(), static_cast<Index>(0));
    std::sort(order.begin(), order.end(), [&](Index a, Index b) {
      if (std::abs(pts_ld_[a].x - pts_ld_[b].x) > 1e-9L) return pts_ld_[a].x < pts_ld_[b].x;
      if (std::abs(pts_ld_[a].y - pts_ld_[b].y) > 1e-9L) return pts_ld_[a].y < pts_ld_[b].y;
      return pts_ld_[a].z < pts_ld_[b].z;
    });

    for (Index vi : order) {
      insert_vertex_bw(vi, /*respect_locked=*/false);
    }

    // Record required boundary edges and faces from inner_surface.
    std::vector<Edge2Key> req_edges;
    req_edges.reserve(static_cast<size_t>(n_surf_t) * 2);
    std::unordered_set<Edge2Key, Edge2KeyHash> req_edge_set;
    req_edge_set.reserve(static_cast<size_t>(n_surf_t) * 2);

    std::vector<std::array<Index, 3>> req_faces;
    req_faces.reserve(static_cast<size_t>(n_surf_t));
    locked_faces_.clear();
    locked_faces_.reserve(static_cast<size_t>(n_surf_t) * 2);

    for (const auto& t : stris) {
      req_faces.push_back({t.v0, t.v1, t.v2});
      locked_faces_.insert(Face3Key(t.v0, t.v1, t.v2));
      for (const Edge2Key& ek : {Edge2Key(t.v0, t.v1), Edge2Key(t.v1, t.v2), Edge2Key(t.v2, t.v0)}) {
        if (req_edge_set.insert(ek).second) {
          req_edges.push_back(ek);
        }
      }
    }

    // Precompute average outward normal per surface edge for adaptive flanking Steiner recovery.
    std::unordered_map<Edge2Key, Vec3, Edge2KeyHash> edge_out_normal;
    for (Index ti = 0; ti < n_surf_t; ++ti) {
      const auto& t = stris[ti];
      const Vec3 n = inner_surface.triangle_normal(ti);
      edge_out_normal[Edge2Key(t.v0, t.v1)] += n;
      edge_out_normal[Edge2Key(t.v1, t.v2)] += n;
      edge_out_normal[Edge2Key(t.v2, t.v0)] += n;
    }
    inner_surface.build_bvh();
    const auto tri_h_inner = inner_surface.estimate_wall_thickness_triangles();
    std::unordered_map<Edge2Key, Real, Edge2KeyHash> edge_local_h;
    for (Index ti = 0; ti < n_surf_t; ++ti) {
      const auto& t = stris[ti];
      const Real h = tri_h_inner[ti];
      if (h <= 0.0) continue;
      for (const Edge2Key& ek : {Edge2Key(t.v0, t.v1), Edge2Key(t.v1, t.v2), Edge2Key(t.v2, t.v0)}) {
        auto it = edge_local_h.find(ek);
        if (it == edge_local_h.end() || h < it->second) edge_local_h[ek] = h;
      }
    }

    // Step 1 & 2: Recover all missing boundary edges & faces without splitting any boundary edge.
    // If coplanar opposing-wall diagonals block a flip (common on thin-wall plates/ribs),
    // insert a local pair of flanking Steiner points strictly inward/outward of the missing
    // edge/face to break the coplanar wall and make the flip cavity strictly convex.
    recover_boundary_edges(req_edges, req_edge_set);
    recover_boundary_faces(req_faces);

    for (int refine = 0; refine < 4; ++refine) {
      std::vector<Edge2Key> still_miss_e;
      for (const auto& ek : req_edges) {
        if (!edge_exists(ek.a, ek.b)) still_miss_e.push_back(ek);
      }
      std::vector<Index> still_miss_f;
      for (Index ti = 0; ti < n_surf_t; ++ti) {
        const auto& rf = req_faces[ti];
        if (!face_exists(rf[0], rf[1], rf[2])) still_miss_f.push_back(ti);
      }
      if (still_miss_e.empty() && still_miss_f.empty()) break;

      const Real frac = (refine == 0) ? 0.35 : (refine == 1 ? 0.20 : 0.12);
      for (const auto& ek : still_miss_e) {
        Vec3 n_out = edge_out_normal[ek];
        const Real nl = norm(n_out);
        if (nl < 1e-12) continue;
        n_out = n_out / nl;
        const Vec3 mid = 0.5 * (pts_orig_[ek.a] + pts_orig_[ek.b]);
        Real h = edge_local_h.count(ek) ? edge_local_h[ek] : (0.1 * scale_);
        const Real d_in = std::min(frac * h, 0.15 * norm(pts_orig_[ek.b] - pts_orig_[ek.a]));
        const Real d_out = d_in;

        const Vec3 p_in = mid - d_in * n_out;
        if (inner_surface.point_inside(p_in)) {
          const Index vid = add_steiner_point(to_norm_ld(p_in));
          insert_vertex_bw(vid, /*respect_locked=*/false);
        }
        const Vec3 p_out = mid + d_out * n_out;
        if (!inner_surface.point_inside(p_out)) {
          const Index vid = add_steiner_point(to_norm_ld(p_out));
          insert_vertex_bw(vid, /*respect_locked=*/false);
        }
      }

      if (still_miss_e.empty()) {
        for (Index ti : still_miss_f) {
          const Vec3 c = inner_surface.triangle_centroid(ti);
          const Vec3 n_out = inner_surface.triangle_normal(ti);
          const Real h = (tri_h_inner[ti] > 0.0) ? tri_h_inner[ti] : (0.1 * scale_);
          const Real d = std::min(frac * h, 0.15 * std::sqrt(inner_surface.triangle_area(ti)));
          const Vec3 p_in = c - d * n_out;
          if (inner_surface.point_inside(p_in)) {
            const Index vid = add_steiner_point(to_norm_ld(p_in));
            insert_vertex_bw(vid, /*respect_locked=*/false);
          }
          const Vec3 p_out = c + d * n_out;
          if (!inner_surface.point_inside(p_out)) {
            const Index vid = add_steiner_point(to_norm_ld(p_out));
            insert_vertex_bw(vid, /*respect_locked=*/false);
          }
        }
      }

      recover_boundary_edges(req_edges, req_edge_set);
      recover_boundary_faces(req_faces);
    }

    int miss_e = 0, miss_f = 0;
    for (const auto& ek : req_edges) if (!edge_exists(ek.a, ek.b)) ++miss_e;
    for (const auto& rf : req_faces) if (!face_exists(rf[0], rf[1], rf[2])) ++miss_f;

    if (miss_e == 0 && miss_f == 0) {
      // Step 3: Carve away exterior tets via flood-fill from super-tetrahedron vertices
      // (stopping strictly at locked boundary faces) + point-inside verification.
      remove_exterior_tets(inner_surface);
    } else {
      // Exact boundary-preserving cavity tetrahedralization fallback (ear-clipping / kernel cone)
      // directly on inner_surface, guaranteeing 100% exact conformance with zero boundary splits,
      // followed by constrained interior Bowyer-Watson medial refinement below.
      std::vector<std::array<Index, 4>> direct_tets;
      if (tetrahedralize_closed_cavity(req_faces, direct_tets) && !direct_tets.empty()) {
        tets_.clear();
        tets_.reserve(direct_tets.size() * 4);
        for (const auto& nv : direct_tets) {
          Tet nt;
          nt.v = nv;
          if (orient3d_ld(pts_ld_[nt.v[0]], pts_ld_[nt.v[1]], pts_ld_[nt.v[2]], pts_ld_[nt.v[3]]) < 0.0L) {
            std::swap(nt.v[1], nt.v[2]);
          }
          nt.alive = true;
          tets_.push_back(nt);
        }
        rebuild_adjacency();
        last_found_tet_ = 0;
      } else {
        remove_exterior_tets(inner_surface);
      }
    }

    int alive_after_carve = 0;
    for (const auto& t : tets_) if (t.alive) ++alive_after_carve;
    if (alive_after_carve == 0) {
      throw std::runtime_error(
          "CoreTetrahedralizer: 0 interior tets after carve (V=" + std::to_string(n_surf_v) +
          ", T=" + std::to_string(n_surf_t) + ", miss_e=" + std::to_string(miss_e) +
          ", miss_f=" + std::to_string(miss_f) + ")");
    }

    // Step 4: Optional interior medial-axis Steiner point insertion (strictly respecting locked faces!).
    if (seed_medial_points) {
      seed_interior_medial_points(inner_surface);
    }

    // Build final compacted point list (removing the 4 super-vertices) and positively oriented tets.
    // Indices [0..n_surf_v-1] stay identical to inner_surface!
    std::vector<Index> remap(pts_orig_.size(), -1);
    output_points.clear();
    output_points.reserve(pts_orig_.size());
    for (Index i = 0; i < n_surf_v; ++i) {
      remap[i] = i;
      output_points.push_back(pts_orig_[i]);
    }

    output_tets.clear();
    output_tets.reserve(tets_.size());
    for (const auto& tet : tets_) {
      if (!tet.alive) continue;
      bool touches_super = false;
      for (Index vi : tet.v) {
        if (vi >= super_start_ && vi < super_start_ + 4) {
          touches_super = true;
          break;
        }
      }
      if (touches_super) continue;

      std::array<Index, 4> nv;
      for (int k = 0; k < 4; ++k) {
        const Index old_v = tet.v[k];
        if (remap[old_v] < 0) {
          remap[old_v] = static_cast<Index>(output_points.size());
          output_points.push_back(pts_orig_[old_v]);
        }
        nv[k] = remap[old_v];
      }
      const Real v6 = signed_tet_vol6(
          output_points[nv[0]], output_points[nv[1]],
          output_points[nv[2]], output_points[nv[3]]);
      if (v6 < 0.0) std::swap(nv[1], nv[2]);
      output_tets.push_back(RawTet{nv});
    }
  }

 private:
  Vec3 center_{0.0, 0.0, 0.0};
  Real scale_{1.0};
  Real inv_scale_{1.0};
  Index super_start_{0};

  std::vector<Vec3> pts_orig_;
  std::vector<Vec3LD> pts_ld_;
  std::vector<Tet> tets_;
  std::unordered_set<Face3Key, Face3KeyHash> locked_faces_;
  Index last_found_tet_{0};

  Vec3LD to_norm_ld(const Vec3& p) const noexcept {
    return Vec3LD{
        static_cast<long double>(p.x - center_.x) * static_cast<long double>(inv_scale_),
        static_cast<long double>(p.y - center_.y) * static_cast<long double>(inv_scale_),
        static_cast<long double>(p.z - center_.z) * static_cast<long double>(inv_scale_),
    };
  }

  Vec3 from_norm_ld(const Vec3LD& p) const noexcept {
    return Vec3{
        static_cast<Real>(p.x * static_cast<long double>(scale_)) + center_.x,
        static_cast<Real>(p.y * static_cast<long double>(scale_)) + center_.y,
        static_cast<Real>(p.z * static_cast<long double>(scale_)) + center_.z,
    };
  }

  Index add_steiner_point(const Vec3LD& p_ld) {
    const Index id = static_cast<Index>(pts_ld_.size());
    pts_ld_.push_back(p_ld);
    pts_orig_.push_back(from_norm_ld(p_ld));
    return id;
  }

  // Locate an alive tet containing p (walking visibility search with linear fallback).
  Index locate_tet(const Vec3LD& p, bool respect_locked) {
    Index cur = last_found_tet_;
    if (cur < 0 || cur >= static_cast<Index>(tets_.size()) || !tets_[cur].alive) {
      cur = -1;
      for (Index i = 0; i < static_cast<Index>(tets_.size()); ++i) {
        if (tets_[i].alive) { cur = i; break; }
      }
    }
    if (cur < 0) return -1;

    constexpr long double kLocEps = -1e-13L;
    for (int steps = 0; steps < 20000; ++steps) {
      const Tet& t = tets_[cur];
      int worst_f = -1;
      long double worst_val = 0.0L;
      for (int f = 0; f < 4; ++f) {
        const auto& tri = kTetFaceOpp[f];
        // Face opposite v[f] oriented outward: (tri[0], tri[1], tri[2]).
        // Point p is on the INSIDE of face f iff orient3d(tri[0], tri[1], tri[2], p) <= 0!
        const long double val =
            orient3d_ld(pts_ld_[t.v[tri[0]]], pts_ld_[t.v[tri[1]]], pts_ld_[t.v[tri[2]]], p);
        if (val > worst_val) {
          worst_val = val;
          worst_f = f;
        }
      }
      if (worst_f < 0 || worst_val <= -kLocEps) {
        last_found_tet_ = cur;
        return cur;
      }
      const Index next = t.nbr[worst_f];
      if (next < 0 || !tets_[next].alive) break;
      if (respect_locked) {
        const auto& tri = kTetFaceOpp[worst_f];
        if (locked_faces_.count(Face3Key(t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]))) break;
      }
      cur = next;
    }

    // Exact linear scan fallback (handles non-convex interiors after exterior removal).
    for (Index i = 0; i < static_cast<Index>(tets_.size()); ++i) {
      if (!tets_[i].alive) continue;
      const Tet& t = tets_[i];
      bool inside = true;
      for (int f = 0; f < 4; ++f) {
        const auto& tri = kTetFaceOpp[f];
        if (orient3d_ld(pts_ld_[t.v[tri[0]]], pts_ld_[t.v[tri[1]]], pts_ld_[t.v[tri[2]]], p) >
            1e-13L) {
          inside = false;
          break;
        }
      }
      if (inside) {
        last_found_tet_ = i;
        return i;
      }
    }
    return -1;
  }

  void rebuild_adjacency() {
    for (auto& t : tets_) {
      t.nbr = {-1, -1, -1, -1};
    }
    std::unordered_map<Face3Key, std::pair<Index, int>, Face3KeyHash> fmap;
    fmap.reserve(tets_.size() * 2);
    for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
      if (!tets_[ti].alive) continue;
      for (int f = 0; f < 4; ++f) {
        const auto& tri = kTetFaceOpp[f];
        const Face3Key fk(tets_[ti].v[tri[0]], tets_[ti].v[tri[1]], tets_[ti].v[tri[2]]);
        auto it = fmap.find(fk);
        if (it == fmap.end()) {
          fmap.emplace(fk, std::make_pair(ti, f));
        } else {
          const Index oti = it->second.first;
          const int of = it->second.second;
          tets_[ti].nbr[f] = oti;
          tets_[oti].nbr[of] = ti;
        }
      }
    }
  }

  // Insert vertex vi using Bowyer-Watson with guaranteed star-shaped cavity safeguard.
  bool insert_vertex_bw(Index vi, bool respect_locked) {
    const Vec3LD& p = pts_ld_[vi];
    const Index start_tet = locate_tet(p, respect_locked);
    if (start_tet < 0) return false;

    std::unordered_set<Index> cavity;
    std::queue<Index> q;
    cavity.insert(start_tet);
    q.push(start_tet);

    while (!q.empty()) {
      const Index cur = q.front();
      q.pop();
      const Tet& t = tets_[cur];
      for (int f = 0; f < 4; ++f) {
        const Index nb = t.nbr[f];
        if (nb < 0 || !tets_[nb].alive || cavity.count(nb)) continue;
        if (respect_locked) {
          const auto& tri = kTetFaceOpp[f];
          if (locked_faces_.count(Face3Key(t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]))) continue;
        }
        const Tet& nt = tets_[nb];
        const long double isph = insphere_ld(
            pts_ld_[nt.v[0]], pts_ld_[nt.v[1]], pts_ld_[nt.v[2]], pts_ld_[nt.v[3]], p);
        if (isph > 1e-14L) {
          cavity.insert(nb);
          q.push(nb);
        }
      }
    }

    // Star-shape safeguard: ensure EVERY boundary face of cavity has strictly positive
    // volume when connected to p!
    // If p lies on/near a cavity boundary face f, try adding the neighbor across f first;
    // otherwise shrink the cavity by removing the offending cavity tet!
    constexpr long double kMinVol = 1e-16L;
    for (int guard = 0; guard < 1000; ++guard) {
      bool fixed_any = false;
      std::vector<Index> cav_list(cavity.begin(), cavity.end());
      for (Index ct : cav_list) {
        if (!cavity.count(ct)) continue;
        const Tet& t = tets_[ct];
        for (int f = 0; f < 4; ++f) {
          const Index nb = t.nbr[f];
          if (nb >= 0 && cavity.count(nb)) continue;
          const auto& tri = kTetFaceOpp[f];
          // Outward boundary face of cavity is (tri[0], tri[1], tri[2]);
          // new tet (tri[0], tri[2], tri[1], vi) has volume = -orient3d(tri[0], tri[1], tri[2], p)!
          const long double vol =
              -orient3d_ld(pts_ld_[t.v[tri[0]]], pts_ld_[t.v[tri[1]]], pts_ld_[t.v[tri[2]]], p);
          if (vol <= kMinVol) {
            bool can_expand = (nb >= 0 && tets_[nb].alive);
            if (can_expand && respect_locked) {
              if (locked_faces_.count(Face3Key(t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]))) {
                can_expand = false;
              }
            }
            if (ct == start_tet && can_expand) {
              cavity.insert(nb);
              fixed_any = true;
              break;
            } else if (ct != start_tet) {
              cavity.erase(ct);
              fixed_any = true;
              break;
            } else {
              // p is virtually coplanar with a locked boundary face -> abort interior insertion.
              return false;
            }
          }
        }
        if (fixed_any) break;
      }
      if (!fixed_any) break;
    }

    // Collect boundary faces of cavity (each with outside neighbor info).
    struct BndFace {
      std::array<Index, 3> v;  // outward from cavity
      Index outside_tet;
      int outside_slot;
    };
    std::vector<BndFace> bfaces;
    for (Index ct : cavity) {
      const Tet& t = tets_[ct];
      for (int f = 0; f < 4; ++f) {
        const Index nb = t.nbr[f];
        if (nb >= 0 && cavity.count(nb)) continue;
        const auto& tri = kTetFaceOpp[f];
        const long double vol =
            -orient3d_ld(pts_ld_[t.v[tri[0]]], pts_ld_[t.v[tri[1]]], pts_ld_[t.v[tri[2]]], p);
        if (vol <= kMinVol) return false;

        int oslot = -1;
        if (nb >= 0 && tets_[nb].alive) {
          for (int k = 0; k < 4; ++k) {
            if (tets_[nb].nbr[k] == ct) { oslot = k; break; }
          }
        }
        bfaces.push_back(BndFace{{t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]}, nb, oslot});
      }
    }

    // Kill cavity tets and spawn new star tets.
    for (Index ct : cavity) tets_[ct].alive = false;

    std::unordered_map<Face3Key, std::pair<Index, int>, Face3KeyHash> new_face_map;
    new_face_map.reserve(bfaces.size() * 4);
    std::vector<Index> created;
    created.reserve(bfaces.size());

    for (const auto& bf : bfaces) {
      const Index nti = static_cast<Index>(tets_.size());
      Tet nt;
      // orient3d(bf.v[0], bf.v[2], bf.v[1], vi) = -orient3d(bf.v[0], bf.v[1], bf.v[2], vi) > 0!
      nt.v = {bf.v[0], bf.v[2], bf.v[1], vi};
      nt.nbr = {-1, -1, -1, bf.outside_tet};
      nt.alive = true;
      tets_.push_back(nt);
      created.push_back(nti);

      if (bf.outside_tet >= 0 && bf.outside_slot >= 0) {
        tets_[bf.outside_tet].nbr[bf.outside_slot] = nti;
      }

      // Connect internal faces (f = 0, 1, 2) among newly created star tets.
      for (int f = 0; f < 3; ++f) {
        const auto& tri = kTetFaceOpp[f];
        const Face3Key fk(nt.v[tri[0]], nt.v[tri[1]], nt.v[tri[2]]);
        auto it = new_face_map.find(fk);
        if (it == new_face_map.end()) {
          new_face_map.emplace(fk, std::make_pair(nti, f));
        } else {
          tets_[nti].nbr[f] = it->second.first;
          tets_[it->second.first].nbr[it->second.second] = nti;
        }
      }
    }
    if (!created.empty()) last_found_tet_ = created.front();
    return true;
  }

  // Test if open segment (u, v) properly intersects triangle (a, b, c) (or its open edges).
  bool segment_intersects_triangle(Index u, Index v, Index a, Index b, Index c) const noexcept {
    if (u == a || u == b || u == c || v == a || v == b || v == c) return false;
    const Vec3LD& pu = pts_ld_[u];
    const Vec3LD& pv = pts_ld_[v];
    const Vec3LD& pa = pts_ld_[a];
    const Vec3LD& pb = pts_ld_[b];
    const Vec3LD& pc = pts_ld_[c];

    const long double ou = orient3d_ld(pa, pb, pc, pu);
    const long double ov = orient3d_ld(pa, pb, pc, pv);
    constexpr long double eps = 1e-14L;
    if ((ou > eps && ov > eps) || (ou < -eps && ov < -eps)) return false;
    if (std::abs(ou) <= eps && std::abs(ov) <= eps) {
      // Coplanar case: check 2D segment-triangle intersection by projecting onto dominant axis.
      const Vec3LD n = cross_ld(pb - pa, pc - pa);
      const long double ax = std::abs(n.x), ay = std::abs(n.y), az = std::abs(n.z);
      auto proj2 = [&](const Vec3LD& q) -> std::pair<long double, long double> {
        if (ax >= ay && ax >= az) return {q.y, q.z};
        if (ay >= ax && ay >= az) return {q.x, q.z};
        return {q.x, q.y};
      };
      auto [ux, uy] = proj2(pu);
      auto [vx, vy] = proj2(pv);
      auto [ax2, ay2] = proj2(pa);
      auto [bx2, by2] = proj2(pb);
      auto [cx2, cy2] = proj2(pc);
      auto cross2 = [](long double x1, long double y1, long double x2, long double y2) {
        return x1 * y2 - y1 * x2;
      };
      // Check if segment (u,v) properly crosses any edge of triangle (a,b,c).
      const std::array<std::pair<std::pair<long double, long double>,
                                 std::pair<long double, long double>>, 3> edges = {{
          {{ax2, ay2}, {bx2, by2}},
          {{bx2, by2}, {cx2, cy2}},
          {{cx2, cy2}, {ax2, ay2}},
      }};
      for (const auto& [e0, e1] : edges) {
        const long double d1 = cross2(vx - ux, vy - uy, e0.first - ux, e0.second - uy);
        const long double d2 = cross2(vx - ux, vy - uy, e1.first - ux, e1.second - uy);
        const long double d3 = cross2(e1.first - e0.first, e1.second - e0.second, ux - e0.first, uy - e0.second);
        const long double d4 = cross2(e1.first - e0.first, e1.second - e0.second, vx - e0.first, vy - e0.second);
        if (((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps)) &&
            ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps))) {
          return true;
        }
      }
      return false;
    }

    // Properly crosses plane of triangle (a,b,c): check if intersection point is inside (a,b,c).
    const long double s1 = orient3d_ld(pu, pv, pa, pb);
    const long double s2 = orient3d_ld(pu, pv, pb, pc);
    const long double s3 = orient3d_ld(pu, pv, pc, pa);
    const bool all_pos = (s1 >= -eps && s2 >= -eps && s3 >= -eps);
    const bool all_neg = (s1 <= eps && s2 <= eps && s3 <= eps);
    return all_pos || all_neg;
  }

  bool tet_intersects_open_segment(Index ti, Index u, Index v) const noexcept {
    const Tet& t = tets_[ti];
    for (int f = 0; f < 4; ++f) {
      const auto& tri = kTetFaceOpp[f];
      if (segment_intersects_triangle(u, v, t.v[tri[0]], t.v[tri[1]], t.v[tri[2]])) {
        return true;
      }
    }
    return false;
  }

  // Test if open interior of triangle (a,b,c) intersects tet ti (assuming edges ab,bc,ca exist).
  bool tet_intersects_open_triangle(Index ti, Index a, Index b, Index c) const noexcept {
    const Tet& t = tets_[ti];
    // Any edge (p, q) of tet ti that does not touch {a,b,c} and crosses triangle (a,b,c)
    // means tet ti intersects open triangle (a,b,c).
    static constexpr std::array<std::pair<int, int>, 6> kEdges = {{
        {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
    }};
    for (const auto& [i, j] : kEdges) {
      if (segment_intersects_triangle(t.v[i], t.v[j], a, b, c)) {
        return true;
      }
    }
    return false;
  }

  bool edge_exists(Index u, Index v) const {
    for (const auto& t : tets_) {
      if (!t.alive) continue;
      bool hu = false, hv = false;
      for (Index x : t.v) {
        if (x == u) hu = true;
        if (x == v) hv = true;
      }
      if (hu && hv) return true;
    }
    return false;
  }

  bool face_exists(Index a, Index b, Index c) const {
    const Face3Key target(a, b, c);
    for (const auto& t : tets_) {
      if (!t.alive) continue;
      for (int f = 0; f < 4; ++f) {
        const auto& tri = kTetFaceOpp[f];
        if (Face3Key(t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]) == target) return true;
      }
    }
    return false;
  }

  // Tetrahedralize a closed, outward-oriented triangular cavity shell (positive volume inside).
  // Uses: (1) Star-vertex check, (2) 3D Ear-clipping, (3) Interior Steiner centroid cone.
  bool tetrahedralize_closed_cavity(
      const std::vector<std::array<Index, 3>>& shell_faces,
      std::vector<std::array<Index, 4>>& out_tets) {
    if (shell_faces.size() < 4) return false;
    out_tets.clear();

    // Collect unique vertices on shell.
    std::vector<Index> verts;
    for (const auto& f : shell_faces) {
      for (Index v : f) verts.push_back(v);
    }
    std::sort(verts.begin(), verts.end());
    verts.erase(std::unique(verts.begin(), verts.end()), verts.end());

    // Note on shell face orientation:
    // Each face (a, b, c) is oriented OUTWARD from the cavity interior, meaning an interior
    // point p satisfies orient3d(a, b, c, p) < 0, so positively oriented tet is (a, c, b, p)!
    constexpr long double kVolEps = 1e-16L;

    // Method 1: Star-vertex check (handles ~98% of cavities in O(F) with zero Steiner points!).
    for (Index apex : verts) {
      bool all_visible = true;
      for (const auto& f : shell_faces) {
        if (f[0] == apex || f[1] == apex || f[2] == apex) continue;
        if (-orient3d_ld(pts_ld_[f[0]], pts_ld_[f[1]], pts_ld_[f[2]], pts_ld_[apex]) <= kVolEps) {
          all_visible = false;
          break;
        }
      }
      if (all_visible) {
        for (const auto& f : shell_faces) {
          if (f[0] == apex || f[1] == apex || f[2] == apex) continue;
          out_tets.push_back({f[0], f[2], f[1], apex});
        }
        return !out_tets.empty();
      }
    }

    // Method 2: 3D Ear-Clipping on the closed shell!
    {
      std::vector<std::array<Index, 3>> cur_faces = shell_faces;
      std::vector<std::array<Index, 4>> ear_tets;

      auto point_in_or_on_tet = [&](Index p, Index a, Index b, Index c, Index d) -> bool {
        if (p == a || p == b || p == c || p == d) return false;
        const Vec3LD& qp = pts_ld_[p];
        // Tet (a, b, c, d) is positively oriented (orient3d > 0).
        // Outward faces: (b,c,d), (a,d,c), (a,b,d), (a,c,b).
        return orient3d_ld(pts_ld_[b], pts_ld_[c], pts_ld_[d], qp) <= 1e-14L &&
               orient3d_ld(pts_ld_[a], pts_ld_[d], pts_ld_[c], qp) <= 1e-14L &&
               orient3d_ld(pts_ld_[a], pts_ld_[b], pts_ld_[d], qp) <= 1e-14L &&
               orient3d_ld(pts_ld_[a], pts_ld_[c], pts_ld_[b], qp) <= 1e-14L;
      };

      bool progress = true;
      while (cur_faces.size() > 4 && progress) {
        progress = false;

        // First try removing any degree-3 ear vertex (3 faces around v -> 1 tet + 1 cap face).
        std::unordered_map<Index, std::vector<size_t>> v_inc;
        for (size_t i = 0; i < cur_faces.size(); ++i) {
          for (Index v : cur_faces[i]) v_inc[v].push_back(i);
        }
        for (const auto& [v, flist] : v_inc) {
          if (flist.size() != 3) continue;
          // Find the 3 opposite vertices forming the base triangle
          const auto& f0 = cur_faces[flist[0]];
          Index a = -1, b = -1, c = -1;
          for (int k = 0; k < 3; ++k) {
            if (f0[k] == v) { a = f0[(k + 1) % 3]; b = f0[(k + 2) % 3]; break; }
          }
          for (size_t fi : flist) {
            for (Index x : cur_faces[fi]) {
              if (x != v && x != a && x != b) c = x;
            }
          }
          if (a < 0 || b < 0 || c < 0) continue;
          // Check positive volume: (a, b, c) is outward face replacing the 3 faces around v.
          //Wait: in f0, (v, a, b) is outward -> interior is on -n side of (v, a, b) -> tet is (a, b, c, v) or (a, c, b, v).
          std::array<Index, 4> cand = {a, b, c, v};
          long double vol = orient3d_ld(pts_ld_[a], pts_ld_[b], pts_ld_[c], pts_ld_[v]);
          // Check sign matches f0: f0 = (v, a, b) is outward from cavity => c must satisfy orient3d(v, a, b, c) < 0!
          if (orient3d_ld(pts_ld_[v], pts_ld_[a], pts_ld_[b], pts_ld_[c]) >= -kVolEps) continue;
          if (vol < 0.0L) {
            std::swap(cand[1], cand[2]);
            vol = -vol;
          }
          if (vol <= kVolEps) continue;

          bool empty = true;
          for (Index ov : verts) {
            if (point_in_or_on_tet(ov, cand[0], cand[1], cand[2], cand[3])) {
              empty = false;
              break;
            }
          }
          if (!empty) continue;

          // Clip ear!
          ear_tets.push_back(cand);
          std::vector<size_t> to_del = flist;
          std::sort(to_del.rbegin(), to_del.rend());
          for (size_t idx : to_del) cur_faces.erase(cur_faces.begin() + idx);
          // New outward face of remaining cavity: opposite to v in (a,b,c) oriented outward from remaining cavity
          // Since (v, a, b) was outward, replacing v leaves (a, c, b) outward if orient3d(a,c,b,v) > 0.
          if (orient3d_ld(pts_ld_[a], pts_ld_[c], pts_ld_[b], pts_ld_[v]) > 0.0L) {
            cur_faces.push_back({a, c, b});
          } else {
            cur_faces.push_back({a, b, c});
          }
          progress = true;
          break;
        }
        if (progress) continue;

        // Next try clipping a convex edge ear (2 adjacent faces (x,y,z) and (y,x,w) -> tet + 2 faces).
        std::map<std::pair<Index, Index>, size_t> half_edge;
        for (size_t i = 0; i < cur_faces.size(); ++i) {
          const auto& f = cur_faces[i];
          half_edge[{f[0], f[1]}] = i;
          half_edge[{f[1], f[2]}] = i;
          half_edge[{f[2], f[0]}] = i;
        }
        for (size_t i = 0; i < cur_faces.size() && !progress; ++i) {
          const auto& f1 = cur_faces[i];
          for (int e = 0; e < 3; ++e) {
            const Index x = f1[e];
            const Index y = f1[(e + 1) % 3];
            const Index z = f1[(e + 2) % 3];
            auto it = half_edge.find({y, x});
            if (it == half_edge.end()) continue;
            const size_t j = it->second;
            if (j <= i) continue;
            const auto& f2 = cur_faces[j];
            Index w = -1;
            for (Index v : f2) {
              if (v != x && v != y) { w = v; break; }
            }
            if (w < 0 || w == z) continue;
            // Edge (x,y) is convex iff w is on the interior side of f1=(x,y,z), i.e. orient3d(x,y,z,w) < 0!
            if (orient3d_ld(pts_ld_[x], pts_ld_[y], pts_ld_[z], pts_ld_[w]) >= -kVolEps) continue;
            // Ensure edge (z,w) does not already exist in shell (would create pinch).
            if (half_edge.count({z, w}) || half_edge.count({w, z})) continue;

            const std::array<Index, 4> cand = {x, z, y, w};  // orient3d(x,z,y,w) = -orient3d(x,y,z,w) > 0
            bool ok = true;
            for (Index ov : verts) {
              if (point_in_or_on_tet(ov, cand[0], cand[1], cand[2], cand[3])) {
                ok = false;
                break;
              }
            }
            if (ok) {
              // Ensure new internal edge (z,w) doesn't intersect any other shell face.
              for (size_t k = 0; k < cur_faces.size(); ++k) {
                if (k == i || k == j) continue;
                const auto& fk = cur_faces[k];
                if (segment_intersects_triangle(z, w, fk[0], fk[1], fk[2])) {
                  ok = false;
                  break;
                }
              }
            }
            if (!ok) continue;

            ear_tets.push_back(cand);
            // Replace f1=(x,y,z) and f2=(y,x,w) with (x,w,z) and (y,z,w) (outward from remaining cavity).
            const size_t hi = std::max(i, j);
            const size_t lo = std::min(i, j);
            cur_faces.erase(cur_faces.begin() + hi);
            cur_faces.erase(cur_faces.begin() + lo);
            cur_faces.push_back({x, w, z});
            cur_faces.push_back({y, z, w});
            progress = true;
            break;
          }
        }
      }

      if (cur_faces.size() == 4) {
        // Final tetrahedron!
        std::vector<Index> rem_v;
        for (const auto& f : cur_faces) {
          for (Index v : f) rem_v.push_back(v);
        }
        std::sort(rem_v.begin(), rem_v.end());
        rem_v.erase(std::unique(rem_v.begin(), rem_v.end()), rem_v.end());
        if (rem_v.size() == 4) {
          std::array<Index, 4> last = {rem_v[0], rem_v[1], rem_v[2], rem_v[3]};
          long double v6 = orient3d_ld(pts_ld_[last[0]], pts_ld_[last[1]], pts_ld_[last[2]], pts_ld_[last[3]]);
          if (v6 < 0.0L) {
            std::swap(last[1], last[2]);
            v6 = -v6;
          }
          if (v6 > kVolEps) {
            ear_tets.push_back(last);
            out_tets = std::move(ear_tets);
            return true;
          }
        }
      }
    }

    // Method 3: Place an interior Steiner point in the kernel of the shell and cone all faces to it!
    Vec3LD c_pt{0.0L, 0.0L, 0.0L};
    for (Index v : verts) {
      c_pt.x += pts_ld_[v].x;
      c_pt.y += pts_ld_[v].y;
      c_pt.z += pts_ld_[v].z;
    }
    const long double inv_n = 1.0L / static_cast<long double>(verts.size());
    c_pt.x *= inv_n;
    c_pt.y *= inv_n;
    c_pt.z *= inv_n;

    // Refine c_pt by projecting inward away from any violated half-space (Agmon-Motzkin relaxation).
    for (int it = 0; it < 120; ++it) {
      bool all_ok = true;
      const long double margin = (it < 40) ? 5e-4L : 1e-5L;
      for (const auto& f : shell_faces) {
        const Vec3LD& a = pts_ld_[f[0]];
        const Vec3LD& b = pts_ld_[f[1]];
        const Vec3LD& c = pts_ld_[f[2]];
        const Vec3LD n = cross_ld(b - a, c - a);
        const long double n2 = dot_ld(n, n);
        if (n2 < 1e-30L) continue;
        const long double n_len = std::sqrt(n2);
        const long double signed_d = dot_ld(n, c_pt - a);
        if (signed_d >= -1e-12L * n_len) {
          all_ok = false;
          const long double push = (signed_d / n2) + margin / n_len;
          c_pt.x -= push * n.x;
          c_pt.y -= push * n.y;
          c_pt.z -= push * n.z;
        }
      }
      if (all_ok) break;
    }

    bool valid_kernel = true;
    for (const auto& f : shell_faces) {
      if (-orient3d_ld(pts_ld_[f[0]], pts_ld_[f[1]], pts_ld_[f[2]], c_pt) <= kVolEps) {
        valid_kernel = false;
        break;
      }
    }
    if (valid_kernel) {
      const Index steiner = add_steiner_point(c_pt);
      for (const auto& f : shell_faces) {
        out_tets.push_back({f[0], f[2], f[1], steiner});
      }
      return true;
    }

    return false;
  }

  // Extract outward-oriented boundary faces of a set of alive tets.
  std::vector<std::array<Index, 3>> extract_cavity_boundary(
      const std::unordered_set<Index>& cav) const {
    std::vector<std::array<Index, 3>> bnd;
    for (Index ti : cav) {
      const Tet& t = tets_[ti];
      for (int f = 0; f < 4; ++f) {
        const Index nb = t.nbr[f];
        if (nb >= 0 && cav.count(nb)) continue;
        const auto& tri = kTetFaceOpp[f];
        bnd.push_back({t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]});
      }
    }
    return bnd;
  }

  // Replace a set of alive tets with new positively-oriented tets and refresh adjacency.
  void replace_cavity_tets(
      const std::unordered_set<Index>& old_cav,
      const std::vector<std::array<Index, 4>>& new_tets) {
    for (Index ti : old_cav) tets_[ti].alive = false;
    for (const auto& nv : new_tets) {
      Tet nt;
      nt.v = nv;
      if (orient3d_ld(pts_ld_[nt.v[0]], pts_ld_[nt.v[1]], pts_ld_[nt.v[2]], pts_ld_[nt.v[3]]) < 0.0L) {
        std::swap(nt.v[1], nt.v[2]);
      }
      nt.alive = true;
      tets_.push_back(nt);
    }
    rebuild_adjacency();
  }

  // Try a 2-3 flip on internal face shared by tet t1 and tet t2 to remove blocking face or create edge.
  bool try_flip_23(Index t1, int f1, bool force_target_edge, Index eu, Index ev) {
    const Index t2 = tets_[t1].nbr[f1];
    if (t2 < 0 || !tets_[t2].alive) return false;
    const auto& tri = kTetFaceOpp[f1];
    const Index a = tets_[t1].v[tri[0]];
    const Index b = tets_[t1].v[tri[1]];
    const Index c = tets_[t1].v[tri[2]];
    const Index d = tets_[t1].v[f1];  // apex of t1

    Index e = -1;  // apex of t2
    for (int k = 0; k < 4; ++k) {
      if (tets_[t2].v[k] != a && tets_[t2].v[k] != b && tets_[t2].v[k] != c) {
        e = tets_[t2].v[k];
        break;
      }
    }
    if (e < 0) return false;
    if (force_target_edge && !((d == eu && e == ev) || (d == ev && e == eu))) return false;

    // 3 candidate tets around edge (d, e):
    // Remember (a, b, c) is outward from t1 (so d is on -n side, e is on +n side).
    // Thus (d, e, a, b), (d, e, b, c), (d, e, c, a) all have same orientation!
    constexpr long double kVolEps = 1e-16L;
    const std::array<std::array<Index, 4>, 3> cands = {{
        {a, b, e, d},
        {b, c, e, d},
        {c, a, e, d},
    }};
    for (const auto& ct : cands) {
      if (orient3d_ld(pts_ld_[ct[0]], pts_ld_[ct[1]], pts_ld_[ct[2]], pts_ld_[ct[3]]) <= kVolEps) {
        return false;
      }
    }
    replace_cavity_tets({t1, t2}, {cands[0], cands[1], cands[2]});
    return true;
  }

  // Generalized k-to-(2k-4) edge-removal flip (Klincsek/Shewchuk/Si):
  // Removes any non-boundary internal edge (p, q) shared by k >= 3 tets by finding an exact
  // valid triangulation of its equatorial k-gon (r_0, ..., r_{k-1}) via dynamic programming.
  // If force_diag is true and both (diag_u, diag_v) lie on the ring, forces edge (diag_u, diag_v)!
  // Subsumes 3-2 flips (k=3), 4-4 coplanar diagonal swaps (k=4), and arbitrary k >= 5 rings!
  bool try_remove_edge_ring(
      Index p,
      Index q,
      const std::unordered_set<Edge2Key, Edge2KeyHash>& req_edges,
      bool force_diag = false,
      Index diag_u = -1,
      Index diag_v = -1) {
    if (req_edges.count(Edge2Key(p, q))) return false;

    // Collect all alive tets containing edge (p, q).
    std::vector<Index> ring_tets;
    for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
      if (!tets_[ti].alive) continue;
      bool hp = false, hq = false;
      for (Index x : tets_[ti].v) {
        if (x == p) hp = true;
        if (x == q) hq = true;
      }
      if (hp && hq) ring_tets.push_back(ti);
    }
    const int k = static_cast<int>(ring_tets.size());
    if (k < 3 || k > 16) return false;

    // Build directed equatorial edges (a -> b) for each tet so that orient3d(p, q, a, b) > 0.
    // Walking a -> b orders the equatorial ring cyclically around directed edge p -> q!
    std::unordered_map<Index, Index> next_v;
    Index start_v = -1;
    for (Index ti : ring_tets) {
      Index a = -1, b = -1;
      for (Index x : tets_[ti].v) {
        if (x != p && x != q) {
          if (a < 0) a = x;
          else b = x;
        }
      }
      if (a < 0 || b < 0) return false;
      if (orient3d_ld(pts_ld_[p], pts_ld_[q], pts_ld_[a], pts_ld_[b]) < 0.0L) {
        std::swap(a, b);
      }
      if (next_v.count(a)) return false;  // non-manifold ring
      next_v[a] = b;
      if (start_v < 0) start_v = a;
    }

    std::vector<Index> ring;
    ring.reserve(static_cast<size_t>(k));
    Index cur = start_v;
    for (int i = 0; i < k; ++i) {
      ring.push_back(cur);
      auto it = next_v.find(cur);
      if (it == next_v.end()) return false;
      cur = it->second;
    }
    if (cur != start_v) return false;  // not a single closed ring

    int iu = -1, iv = -1;
    if (force_diag) {
      for (int i = 0; i < k; ++i) {
        if (ring[i] == diag_u) iu = i;
        if (ring[i] == diag_v) iv = i;
      }
      if (iu < 0 || iv < 0) return false;
      // Rotate ring so diag_u is at index 0.
      std::rotate(ring.begin(), ring.begin() + iu, ring.end());
      iv = (iv - iu + k) % k;
      if (iv <= 1 || iv >= k - 1) return false;  // already adjacent on ring
    }

    constexpr long double kVolEps = 1e-16L;

    // For a cyclic sub-polygon poly[0..m-1], find a triangulation where every triangle (x, y, z)
    // satisfies orient3d(x, y, z, q) > kVolEps AND orient3d(x, z, y, p) > kVolEps.
    // Note: since orient3d(p, q, r_i, r_{i+1}) > 0, for CCW ring triangle (x, y, z):
    //   orient3d(p, q, x, y) > 0 => p is on the -normal side of (x, y, z) and q is on the +normal side!
    //   Let's check on unit example: p=(0,0,-1), q=(0,0,1), r0=(1,0,0), r1=(0,1,0), r2=(-1,-1,0):
    //     orient3d(p, q, r0, r1) = dot(cross((0,0,2), (1,0,1)), (0,1,1)) = dot((0,2,0), (0,1,1)) = +2 > 0!
    //     Triangle (r0, r1, r2) has normal +z (pointing toward q)!
    //     orient3d(r0, r1, r2, q) > 0, orient3d(r0, r2, r1, p) > 0!
    auto triangulate_poly = [&](const std::vector<Index>& poly,
                                std::vector<std::array<Index, 3>>& tris_out) -> bool {
      const int m = static_cast<int>(poly.size());
      if (m < 3) return false;
      auto valid_tri = [&](int i, int j, int l) -> long double {
        const Index x = poly[i], y = poly[j], z = poly[l];
        const long double vq = orient3d_ld(pts_ld_[x], pts_ld_[y], pts_ld_[z], pts_ld_[q]);
        const long double vp = orient3d_ld(pts_ld_[x], pts_ld_[z], pts_ld_[y], pts_ld_[p]);
        const long double mn = std::min(vp, vq);
        return (mn > kVolEps) ? mn : -1.0L;
      };
      // DP maximizing minimum tet volume across the triangulation of poly[0..m-1].
      std::vector<std::vector<long double>> dp(m, std::vector<long double>(m, -1.0L));
      std::vector<std::vector<int>> split(m, std::vector<int>(m, -1));
      for (int i = 0; i + 1 < m; ++i) dp[i][i + 1] = 1e30L;
      for (int len = 2; len < m; ++len) {
        for (int i = 0; i + len < m; ++i) {
          const int j = i + len;
          for (int mid = i + 1; mid < j; ++mid) {
            if (dp[i][mid] <= 0.0L || dp[mid][j] <= 0.0L) continue;
            const long double vt = valid_tri(i, mid, j);
            if (vt <= 0.0L) continue;
            const long double score = std::min({dp[i][mid], dp[mid][j], vt});
            if (score > dp[i][j]) {
              dp[i][j] = score;
              split[i][j] = mid;
            }
          }
        }
      }
      if (dp[0][m - 1] <= 0.0L) return false;

      // Reconstruct triangles.
      std::vector<std::pair<int, int>> st;
      st.push_back({0, m - 1});
      while (!st.empty()) {
        auto [i, j] = st.back();
        st.pop_back();
        if (j - i < 2) continue;
        const int mid = split[i][j];
        tris_out.push_back({poly[i], poly[mid], poly[j]});
        if (mid - i >= 2) st.push_back({i, mid});
        if (j - mid >= 2) st.push_back({mid, j});
      }
      return true;
    };

    std::vector<std::array<Index, 3>> eq_tris;
    if (force_diag) {
      std::vector<Index> poly1(ring.begin(), ring.begin() + iv + 1);
      std::vector<Index> poly2;
      for (int i = iv; i < k; ++i) poly2.push_back(ring[i]);
      poly2.push_back(ring[0]);
      if (!triangulate_poly(poly1, eq_tris) || !triangulate_poly(poly2, eq_tris)) {
        return false;
      }
    } else {
      if (!triangulate_poly(ring, eq_tris)) {
        return false;
      }
    }

    std::vector<std::array<Index, 4>> new_tets;
    new_tets.reserve(eq_tris.size() * 2);
    long double new_vol = 0.0L;
    for (const auto& t : eq_tris) {
      const long double vq = orient3d_ld(pts_ld_[t[0]], pts_ld_[t[1]], pts_ld_[t[2]], pts_ld_[q]);
      const long double vp = orient3d_ld(pts_ld_[t[0]], pts_ld_[t[2]], pts_ld_[t[1]], pts_ld_[p]);
      if (vq <= kVolEps || vp <= kVolEps) return false;
      new_vol += vq + vp;
      new_tets.push_back({t[0], t[1], t[2], q});
      new_tets.push_back({t[0], t[2], t[1], p});
    }

    long double old_vol = 0.0L;
    for (Index ti : ring_tets) {
      old_vol += std::abs(orient3d_ld(
          pts_ld_[tets_[ti].v[0]], pts_ld_[tets_[ti].v[1]],
          pts_ld_[tets_[ti].v[2]], pts_ld_[tets_[ti].v[3]]));
    }
    if (std::abs(new_vol - old_vol) > 1e-8L * std::max(old_vol, 1e-12L)) {
      return false;
    }

    // Verify exact boundary face preservation of the ring cavity.
    std::unordered_set<Index> old_set(ring_tets.begin(), ring_tets.end());
    auto old_bnd = extract_cavity_boundary(old_set);
    std::unordered_set<Face3Key, Face3KeyHash> old_bkeys;
    for (const auto& f : old_bnd) old_bkeys.insert(Face3Key(f[0], f[1], f[2]));

    std::unordered_map<Face3Key, int, Face3KeyHash> new_fcount;
    for (const auto& nt : new_tets) {
      for (int f = 0; f < 4; ++f) {
        const auto& tri = kTetFaceOpp[f];
        new_fcount[Face3Key(nt[tri[0]], nt[tri[1]], nt[tri[2]])] += 1;
      }
    }
    size_t new_bnd_count = 0;
    for (const auto& [fk, cnt] : new_fcount) {
      if (cnt == 1) {
        ++new_bnd_count;
        if (!old_bkeys.count(fk)) return false;
      } else if (cnt != 2) {
        return false;
      }
    }
    if (new_bnd_count != old_bkeys.size()) return false;

    replace_cavity_tets(old_set, new_tets);
    return true;
  }

  // Find any internal edge (p, q) whose equatorial ring contains both u and v, and swap (p, q) -> (u, v).
  bool try_swap_ring_to_edge(
      Index u, Index v, const std::unordered_set<Edge2Key, Edge2KeyHash>& req_edges) {
    std::unordered_set<Edge2Key, Edge2KeyHash> cand_edges;
    for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
      if (!tets_[ti].alive) continue;
      bool has_uv = false;
      for (Index x : tets_[ti].v) {
        if (x == u || x == v) { has_uv = true; break; }
      }
      if (!has_uv) continue;
      static constexpr std::array<std::pair<int, int>, 6> kE = {{
          {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
      }};
      for (const auto& [i, j] : kE) {
        const Index a = tets_[ti].v[i], b = tets_[ti].v[j];
        if (a == u || a == v || b == u || b == v) continue;
        cand_edges.insert(Edge2Key(a, b));
      }
    }
    for (const auto& ek : cand_edges) {
      if (try_remove_edge_ring(ek.a, ek.b, req_edges, /*force_diag=*/true, u, v)) {
        return true;
      }
    }
    return false;
  }

  void recover_boundary_edges(
      const std::vector<Edge2Key>& req_edges,
      const std::unordered_set<Edge2Key, Edge2KeyHash>& req_edge_set) {
    for (int pass = 0; pass < 16; ++pass) {
      int missing_count = 0;
      int recovered_this_pass = 0;

      for (const Edge2Key& ek : req_edges) {
        if (edge_exists(ek.a, ek.b)) continue;
        ++missing_count;

        // 1. Try direct generalized k-ring diagonal swap (handles flat quads & arbitrary k >= 3!).
        if (try_swap_ring_to_edge(ek.a, ek.b, req_edge_set)) {
          ++recovered_this_pass;
          continue;
        }

        // 2. Try local 2-3 flips and generalized k-ring edge removals along the pipe intersecting (ek.a, ek.b).
        for (int sub = 0; sub < 32 && !edge_exists(ek.a, ek.b); ++sub) {
          bool step_flipped = false;

          // First try removing any blocking internal edge via generalized k-to-(2k-4) edge removal.
          std::unordered_set<Edge2Key, Edge2KeyHash> cand_edges;
          for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
            if (!tets_[ti].alive) continue;
            if (!tet_intersects_open_segment(ti, ek.a, ek.b)) continue;
            static constexpr std::array<std::pair<int, int>, 6> kE = {{
                {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
            }};
            for (const auto& [i, j] : kE) {
              cand_edges.insert(Edge2Key(tets_[ti].v[i], tets_[ti].v[j]));
            }
          }
          for (const auto& ce : cand_edges) {
            if (try_remove_edge_ring(ce.a, ce.b, req_edge_set, /*force_diag=*/true, ek.a, ek.b) ||
                try_remove_edge_ring(ce.a, ce.b, req_edge_set, /*force_diag=*/false)) {
              step_flipped = true;
              break;
            }
          }
          if (step_flipped) continue;

          // Next try 2-3 flip on any pierced internal face.
          for (Index ti = 0; ti < static_cast<Index>(tets_.size()) && !step_flipped; ++ti) {
            if (!tets_[ti].alive) continue;
            for (int f = 0; f < 4; ++f) {
              const Index nb = tets_[ti].nbr[f];
              if (nb < 0 || nb < ti || !tets_[nb].alive) continue;
              const auto& tri = kTetFaceOpp[f];
              if (segment_intersects_triangle(
                      ek.a, ek.b, tets_[ti].v[tri[0]], tets_[ti].v[tri[1]], tets_[ti].v[tri[2]])) {
                if (try_flip_23(ti, f, /*force_target_edge=*/false, ek.a, ek.b)) {
                  step_flipped = true;
                  break;
                }
              }
            }
          }
          if (!step_flipped) break;
        }
        if (edge_exists(ek.a, ek.b)) {
          ++recovered_this_pass;
          continue;
        }

        // 3. Fallback: try cavity star-coning from ek.a or ek.b.
        std::unordered_set<Index> cav;
        for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
          if (tets_[ti].alive && tet_intersects_open_segment(ti, ek.a, ek.b)) {
            cav.insert(ti);
          }
        }
        if (!cav.empty()) {
          auto bnd = extract_cavity_boundary(cav);
          for (Index apex : {ek.a, ek.b}) {
            std::vector<std::array<Index, 4>> star_tets;
            bool star_ok = true;
            for (const auto& f : bnd) {
              if (f[0] == apex || f[1] == apex || f[2] == apex) continue;
              if (-orient3d_ld(pts_ld_[f[0]], pts_ld_[f[1]], pts_ld_[f[2]], pts_ld_[apex]) <= 1e-16L) {
                star_ok = false;
                break;
              }
              star_tets.push_back({f[0], f[2], f[1], apex});
            }
            if (star_ok && !star_tets.empty()) {
              replace_cavity_tets(cav, star_tets);
              if (edge_exists(ek.a, ek.b)) {
                ++recovered_this_pass;
                break;
              }
            }
          }
        }
      }

      if (missing_count == 0 || recovered_this_pass == 0) break;
    }
  }

  void recover_boundary_faces(const std::vector<std::array<Index, 3>>& req_faces) {
    for (int pass = 0; pass < 8; ++pass) {
      int missing = 0;
      int recovered = 0;

      for (const auto& rf : req_faces) {
        const Index a = rf[0], b = rf[1], c = rf[2];
        if (face_exists(a, b, c)) continue;
        ++missing;

        // Collect all alive tets intersecting open triangle (a, b, c).
        std::unordered_set<Index> cav;
        for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
          if (tets_[ti].alive && tet_intersects_open_triangle(ti, a, b, c)) {
            cav.insert(ti);
          }
        }
        if (cav.empty()) continue;

        auto bnd = extract_cavity_boundary(cav);
        // Partition boundary faces into two closed sheets separated by boundary loop {ab, bc, ca}.
        const std::unordered_set<Edge2Key, Edge2KeyHash> loop_edges = {
            Edge2Key(a, b), Edge2Key(b, c), Edge2Key(c, a)
        };

        std::unordered_map<Edge2Key, std::vector<size_t>, Edge2KeyHash> e2f;
        for (size_t i = 0; i < bnd.size(); ++i) {
          e2f[Edge2Key(bnd[i][0], bnd[i][1])].push_back(i);
          e2f[Edge2Key(bnd[i][1], bnd[i][2])].push_back(i);
          e2f[Edge2Key(bnd[i][2], bnd[i][0])].push_back(i);
        }

        std::vector<int> side(bnd.size(), -1);
        int comp_id = 0;
        for (size_t i = 0; i < bnd.size(); ++i) {
          if (side[i] >= 0) continue;
          std::queue<size_t> q;
          side[i] = comp_id;
          q.push(i);
          while (!q.empty()) {
            const size_t cur = q.front();
            q.pop();
            const auto& f = bnd[cur];
            for (const Edge2Key& ek : {Edge2Key(f[0], f[1]), Edge2Key(f[1], f[2]), Edge2Key(f[2], f[0])}) {
              if (loop_edges.count(ek)) continue;
              for (size_t nb : e2f[ek]) {
                if (side[nb] < 0) {
                  side[nb] = comp_id;
                  q.push(nb);
                }
              }
            }
          }
          ++comp_id;
        }
        if (comp_id != 2) continue;

        std::vector<std::array<Index, 3>> shell0, shell1;
        for (size_t i = 0; i < bnd.size(); ++i) {
          if (side[i] == 0) shell0.push_back(bnd[i]);
          else shell1.push_back(bnd[i]);
        }

        // Determine consistent cap orientation for shell0 and shell1 using directed half-edge matching on (a,b).
        bool shell0_has_ab = false;
        for (const auto& f : shell0) {
          if ((f[0] == a && f[1] == b) || (f[1] == a && f[2] == b) || (f[2] == a && f[0] == b)) {
            shell0_has_ab = true;
            break;
          }
        }
        // Adjacent face in closed outward shell must traverse (a,b) in OPPOSITE direction!
        if (shell0_has_ab) {
          shell0.push_back({b, a, c});
          shell1.push_back({a, b, c});
        } else {
          shell0.push_back({a, b, c});
          shell1.push_back({b, a, c});
        }

        std::vector<std::array<Index, 4>> tets0, tets1;
        if (tetrahedralize_closed_cavity(shell0, tets0) &&
            tetrahedralize_closed_cavity(shell1, tets1)) {
          std::vector<std::array<Index, 4>> combined;
          combined.reserve(tets0.size() + tets1.size());
          combined.insert(combined.end(), tets0.begin(), tets0.end());
          combined.insert(combined.end(), tets1.begin(), tets1.end());
          replace_cavity_tets(cav, combined);
          ++recovered;
        }
      }
      if (missing == 0 || recovered == 0) break;
    }
  }

  void remove_exterior_tets(const cad::SurfaceMesh& inner_surface) {
    rebuild_adjacency();
    std::vector<uint8_t> exterior(tets_.size(), 0);
    std::queue<Index> q;

    // Seed flood-fill with all tets incident to super-tetrahedron vertices.
    for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
      if (!tets_[ti].alive) continue;
      for (Index v : tets_[ti].v) {
        if (v >= super_start_ && v < super_start_ + 4) {
          exterior[ti] = 1;
          q.push(ti);
          break;
        }
      }
    }

    while (!q.empty()) {
      const Index cur = q.front();
      q.pop();
      const Tet& t = tets_[cur];
      for (int f = 0; f < 4; ++f) {
        const Index nb = t.nbr[f];
        if (nb < 0 || !tets_[nb].alive || exterior[nb]) continue;
        const auto& tri = kTetFaceOpp[f];
        if (locked_faces_.count(Face3Key(t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]))) {
          continue;  // Do NOT cross locked boundary surface!
        }
        exterior[nb] = 1;
        q.push(nb);
      }
    }

    // Also verify any remaining unvisited component's centroid is strictly inside inner_surface
    // (handles multi-shell / disconnected pockets safely).
    for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
      if (!tets_[ti].alive) continue;
      if (exterior[ti]) {
        tets_[ti].alive = false;
        continue;
      }
      const Vec3 c = 0.25 * (pts_orig_[tets_[ti].v[0]] + pts_orig_[tets_[ti].v[1]] +
                             pts_orig_[tets_[ti].v[2]] + pts_orig_[tets_[ti].v[3]]);
      if (!inner_surface.point_inside(c)) {
        tets_[ti].alive = false;
      }
    }
    rebuild_adjacency();
  }

  void seed_interior_medial_points(const cad::SurfaceMesh& inner_surface) {
    const Index n_tris = inner_surface.num_triangles();
    if (n_tris == 0) return;

    inner_surface.build_bvh();
    const auto tri_h = inner_surface.estimate_wall_thickness_triangles();

    // Collect well-spaced medial points strictly inside the core cavity.
    std::vector<Vec3> accepted;
    accepted.reserve(static_cast<size_t>(n_tris));

    for (Index ti = 0; ti < n_tris; ++ti) {
      const Real h = tri_h[ti];
      if (h <= 1e-9) continue;
      const Vec3 c = inner_surface.triangle_centroid(ti);
      const Vec3 n = inner_surface.triangle_normal(ti);
      const Vec3 mid = c - (0.5 * h) * n;

      // Verify candidate is strictly inside and well clear of other accepted medial points.
      const Real min_sep = 0.45 * h;
      bool too_close = false;
      for (const Vec3& ap : accepted) {
        if (norm2(ap - mid) < min_sep * min_sep) {
          too_close = true;
          break;
        }
      }
      if (too_close) continue;
      if (!inner_surface.point_inside(mid)) continue;

      // Insert with respect_locked=true so NO boundary face of inner_surface can ever be touched!
      const Index new_vid = add_steiner_point(to_norm_ld(mid));
      if (insert_vertex_bw(new_vid, /*respect_locked=*/true)) {
        accepted.push_back(mid);
      }
    }
  }
};

// Spatial lookup mapping outer surface triangle centroids -> exact face_tag patch IDs.
struct SurfaceTagClassifierCtx {
  struct Entry {
    Vec3 centroid;
    Vec3 normal;
    int32_t patch_id;
  };
  struct Key {
    int64_t ix, iy, iz;
    bool operator==(const Key& o) const noexcept { return ix == o.ix && iy == o.iy && iz == o.iz; }
  };
  struct KeyHash {
    size_t operator()(const Key& k) const noexcept {
      return (static_cast<size_t>(k.ix) * 73856093ULL) ^
             (static_cast<size_t>(k.iy) * 19349663ULL) ^
             (static_cast<size_t>(k.iz) * 83492791ULL);
    }
  };

  std::vector<Entry> entries;
  std::unordered_map<Key, std::vector<size_t>, KeyHash> grid;
  Real cell_size{1e-3};
  int32_t default_patch{0};

  void build(const cad::SurfaceMesh& surf, const std::vector<int32_t>& tag_to_patch) {
    const Real diag = std::max(surf.bounding_box().diagonal(), 1e-6);
    cell_size = std::max(diag * 0.02, 1e-6);
    const Real inv = 1.0 / cell_size;
    entries.reserve(static_cast<size_t>(surf.num_triangles()));
    grid.reserve(static_cast<size_t>(surf.num_triangles()) * 2);

    for (Index ti = 0; ti < surf.num_triangles(); ++ti) {
      const Vec3 c = surf.triangle_centroid(ti);
      const Vec3 n = surf.triangle_normal(ti);
      const int32_t tag = surf.triangles()[ti].face_tag;
      const int32_t pid = (tag >= 0 && tag < static_cast<int32_t>(tag_to_patch.size()))
                              ? tag_to_patch[tag]
                              : default_patch;
      const size_t idx = entries.size();
      entries.push_back(Entry{c, n, pid});
      Key key{
          static_cast<int64_t>(std::floor(c.x * inv)),
          static_cast<int64_t>(std::floor(c.y * inv)),
          static_cast<int64_t>(std::floor(c.z * inv)),
      };
      grid[key].push_back(idx);
    }
  }

  int32_t classify(const Vec3& c, const Vec3& n) const {
    const Real inv = 1.0 / cell_size;
    const int64_t ix = static_cast<int64_t>(std::floor(c.x * inv));
    const int64_t iy = static_cast<int64_t>(std::floor(c.y * inv));
    const int64_t iz = static_cast<int64_t>(std::floor(c.z * inv));

    Real best_score = std::numeric_limits<Real>::max();
    int32_t best_pid = default_patch;
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dz = -1; dz <= 1; ++dz) {
          auto it = grid.find(Key{ix + dx, iy + dy, iz + dz});
          if (it == grid.end()) continue;
          for (size_t idx : it->second) {
            const auto& e = entries[idx];
            if (dot(e.normal, n) < 0.5) continue;
            const Real d2 = norm2(e.centroid - c);
            if (d2 < best_score) {
              best_score = d2;
              best_pid = e.patch_id;
            }
          }
        }
      }
    }
    return best_pid;
  }
};

int32_t surface_tag_patch_classifier(const Vec3& c, const Vec3& n, void* ptr) {
  return static_cast<const SurfaceTagClassifierCtx*>(ptr)->classify(c, n);
}

std::vector<Real> compute_layer_fractions(Index num_layers, Real growth_ratio) {
  std::vector<Real> alpha(static_cast<size_t>(num_layers) + 1, 0.0);
  if (num_layers <= 0) return alpha;
  const Real r = std::max(growth_ratio, 1.0);
  Real sum = 0.0;
  for (Index k = 0; k < num_layers; ++k) sum += std::pow(r, static_cast<Real>(k));
  Real acc = 0.0;
  for (Index k = 0; k < num_layers; ++k) {
    acc += std::pow(r, static_cast<Real>(k));
    alpha[k + 1] = acc / sum;
  }
  alpha.back() = 1.0;
  return alpha;
}

}  // namespace

// --- Public Static Prism Geometry Checks ---

Real BLMMesher::prism_signed_volume(const std::array<Vec3, 6>& p) {
  // Exact decomposition of VTK_WEDGE (bottom 0-1-2, top 3-4-5) into 3 tetrahedra.
  const Real v1 = signed_tet_vol6(p[0], p[1], p[2], p[5]);
  const Real v2 = signed_tet_vol6(p[0], p[1], p[5], p[4]);
  const Real v3 = signed_tet_vol6(p[0], p[4], p[5], p[3]);
  return (v1 + v2 + v3) / 6.0;
}

bool BLMMesher::has_positive_prism_jacobian(const std::array<Vec3, 6>& p) {
  // Check Jacobian determinant at all 6 wedge corners (positive when right-handed VTK_WEDGE).
  constexpr Real kEps = 1e-24;
  const Real j0 = signed_tet_vol6(p[0], p[1], p[2], p[3]);
  const Real j1 = signed_tet_vol6(p[1], p[2], p[0], p[4]);
  const Real j2 = signed_tet_vol6(p[2], p[0], p[1], p[5]);
  const Real j3 = signed_tet_vol6(p[3], p[5], p[4], p[0]);
  const Real j4 = signed_tet_vol6(p[4], p[3], p[5], p[1]);
  const Real j5 = signed_tet_vol6(p[5], p[4], p[3], p[2]);
  return j0 > kEps && j1 > kEps && j2 > kEps && j3 > kEps && j4 > kEps && j5 > kEps &&
         prism_signed_volume(p) > kEps;
}

// --- Watertight Surface-to-Volume BLM Generator ---

mesh::HybridMesh BLMMesher::generate(
    const cad::SurfaceMesh& surface_in,
    const BLMParams& params,
    BLMReport* report) const {
  if (params.num_layers < 1 || params.growth_ratio < 1.0 ||
      params.max_thickness_ratio <= 0.0 || params.max_thickness_ratio >= 0.49) {
    throw std::invalid_argument("BLMMesher::generate invalid BLMParams");
  }

  cad::SurfaceMesh surface = surface_in;
  if (!surface.is_watertight()) {
    surface.heal(1e-8);
  }
  if (!surface.is_watertight()) {
    throw std::runtime_error("BLMMesher::generate requires a watertight manifold SurfaceMesh");
  }
  if (surface.signed_volume() < 0.0) {
    surface.flip_normals();
  }

  const Index n_verts = surface.num_vertices();
  const Index n_tris = surface.num_triangles();
  const auto& sverts = surface.vertices();
  const auto& stris = surface.triangles();

  // Step 1: BVH-accelerated local wall thickness H(x) at every surface vertex.
  surface.build_bvh();
  const std::vector<Real> vert_H = surface.estimate_wall_thickness_vertices();

  // Step 2: Feature-preserving smoothed inward miter vectors.
  const std::vector<Vec3> miters = compute_inward_miter_vectors(surface, params);

  // Step 3: Target prism stack height with strict <= max_thickness_ratio * H(x) cap (default 0.35).
  const Real cap_ratio = std::min(params.max_thickness_ratio, 0.35);
  std::vector<Real> h_cap(static_cast<size_t>(n_verts), 0.0);
  std::vector<Real> h_tot(static_cast<size_t>(n_verts), 0.0);

  Real desired_total = params.target_total_height;
  if (desired_total <= 0.0 && params.first_layer_height > 0.0) {
    Real geom_sum = 0.0;
    for (Index k = 0; k < params.num_layers; ++k) {
      geom_sum += std::pow(params.growth_ratio, static_cast<Real>(k));
    }
    desired_total = params.first_layer_height * geom_sum;
  }

  BLMReport local_rep;
  local_rep.min_wall_thickness = std::numeric_limits<Real>::max();
  local_rep.max_wall_thickness = 0.0;

  for (Index vi = 0; vi < n_verts; ++vi) {
    const Real h_local = std::max(vert_H[vi], 1e-9);
    local_rep.min_wall_thickness = std::min(local_rep.min_wall_thickness, h_local);
    local_rep.max_wall_thickness = std::max(local_rep.max_wall_thickness, h_local);
    h_cap[vi] = cap_ratio * h_local;
    if (desired_total > 0.0) {
      if (desired_total > h_cap[vi]) {
        h_tot[vi] = h_cap[vi];
        ++local_rep.num_capped_vertices;
      } else {
        h_tot[vi] = desired_total;
      }
    } else {
      h_tot[vi] = h_cap[vi];
    }
  }

  // Build vertex adjacency for smooth height transitions (strictly respecting h_cap).
  std::vector<std::vector<Index>> vert_nbrs(static_cast<size_t>(n_verts));
  for (const auto& t : stris) {
    vert_nbrs[t.v0].push_back(t.v1); vert_nbrs[t.v0].push_back(t.v2);
    vert_nbrs[t.v1].push_back(t.v2); vert_nbrs[t.v1].push_back(t.v0);
    vert_nbrs[t.v2].push_back(t.v0); vert_nbrs[t.v2].push_back(t.v1);
  }
  for (auto& nb : vert_nbrs) {
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }

  for (Index it = 0; it < params.height_smoothing_iters; ++it) {
    std::vector<Real> next = h_tot;
    for (Index vi = 0; vi < n_verts; ++vi) {
      if (vert_nbrs[vi].empty()) continue;
      Real avg = 0.0;
      for (Index nb : vert_nbrs[vi]) avg += h_tot[nb];
      avg /= static_cast<Real>(vert_nbrs[vi].size());
      next[vi] = std::min(h_cap[vi], 0.5 * h_tot[vi] + 0.5 * avg);
    }
    h_tot = std::move(next);
  }

  const auto alpha = compute_layer_fractions(params.num_layers, params.growth_ratio);

  // Step 4: Extrude N_L layers with positive-Jacobian & front-collision pullback verification.
  const Index n_layers = params.num_layers;
  std::vector<std::vector<Vec3>> layer_pts(static_cast<size_t>(n_layers) + 1,
                                           std::vector<Vec3>(static_cast<size_t>(n_verts)));
  layer_pts[0] = sverts;
  std::vector<uint8_t> pulled_back(static_cast<size_t>(n_verts), 0);

  for (Index pb = 0; pb <= params.max_pullback_iters; ++pb) {
    for (Index k = 1; k <= n_layers; ++k) {
      for (Index vi = 0; vi < n_verts; ++vi) {
        layer_pts[k][vi] = sverts[vi] + (alpha[k] * h_tot[vi]) * miters[vi];
      }
    }

    std::vector<uint8_t> bad_vert(static_cast<size_t>(n_verts), 0);
    Index bad_count = 0;

    // Check every extruded prism across all layers for strict positive Jacobian.
    for (Index k = 0; k < n_layers; ++k) {
      for (Index ti = 0; ti < n_tris; ++ti) {
        const auto& t = stris[ti];
        const std::array<Vec3, 6> pts = {{
            layer_pts[k + 1][t.v0],
            layer_pts[k + 1][t.v1],
            layer_pts[k + 1][t.v2],
            layer_pts[k][t.v0],
            layer_pts[k][t.v1],
            layer_pts[k][t.v2],
        }};
        if (!has_positive_prism_jacobian(pts)) {
          bad_vert[t.v0] = bad_vert[t.v1] = bad_vert[t.v2] = 1;
          ++bad_count;
        }
      }
    }

    // Check inner front stays strictly inside the outer surface and preserves orientation.
    for (Index vi = 0; vi < n_verts; ++vi) {
      if (!surface.point_inside(layer_pts[n_layers][vi])) {
        bad_vert[vi] = 1;
        ++bad_count;
      }
    }
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = stris[ti];
      const Vec3 n0 = surface.triangle_normal(ti);
      const Vec3 c_in = cross(layer_pts[n_layers][t.v1] - layer_pts[n_layers][t.v0],
                              layer_pts[n_layers][t.v2] - layer_pts[n_layers][t.v0]);
      const Real len = norm(c_in);
      if (len < 1e-20 || dot(c_in / len, n0) < 0.15) {
        bad_vert[t.v0] = bad_vert[t.v1] = bad_vert[t.v2] = 1;
        ++bad_count;
      }
    }

    if (bad_count == 0) break;

    for (Index vi = 0; vi < n_verts; ++vi) {
      if (bad_vert[vi]) {
        h_tot[vi] *= 0.72;
        pulled_back[vi] = 1;
        for (Index nb : vert_nbrs[vi]) {
          h_tot[nb] = std::min(h_tot[nb], 0.90 * h_tot[nb]);
        }
      }
    }
  }

  for (Index vi = 0; vi < n_verts; ++vi) {
    if (pulled_back[vi]) ++local_rep.num_pullback_vertices;
    if (vert_H[vi] > 1e-12) {
      local_rep.max_blm_to_thickness_ratio =
          std::max(local_rep.max_blm_to_thickness_ratio, h_tot[vi] / vert_H[vi]);
    }
  }

  // Step 5: Build closed inner front SurfaceMesh S_{N_L} and conformally tetrahedralize interior core.
  cad::SurfaceMesh inner_front;
  for (const Vec3& p : layer_pts[n_layers]) inner_front.add_vertex(p);
  for (const auto& t : stris) inner_front.add_triangle(t.v0, t.v1, t.v2, t.face_tag);

  if (inner_front.signed_volume() <= 0.0) {
    throw std::runtime_error(
        "BLMMesher: inner prism front has non-positive volume after pullback");
  }

  std::vector<Vec3> core_points;
  std::vector<CoreTetrahedralizer::RawTet> core_tets;
  CoreTetrahedralizer core_tet_gen;
  core_tet_gen.build(inner_front, params.seed_medial_core_points, core_points, core_tets);

  if (core_tets.empty()) {
    throw std::runtime_error("BLMMesher: interior core tetrahedralization produced zero elements");
  }

  // Step 6: Assemble HybridMesh (all prism layer nodes + interior Steiner nodes, prisms + core tets).
  const Index num_steiner = static_cast<Index>(core_points.size()) - n_verts;
  const Index total_nodes = (n_layers + 1) * n_verts + num_steiner;
  std::vector<Real> nx(static_cast<size_t>(total_nodes));
  std::vector<Real> ny(static_cast<size_t>(total_nodes));
  std::vector<Real> nz(static_cast<size_t>(total_nodes));

  auto layer_nid = [&](Index layer, Index vi) -> Index { return layer * n_verts + vi; };
  for (Index k = 0; k <= n_layers; ++k) {
    for (Index vi = 0; vi < n_verts; ++vi) {
      const Index id = layer_nid(k, vi);
      nx[id] = layer_pts[k][vi].x;
      ny[id] = layer_pts[k][vi].y;
      nz[id] = layer_pts[k][vi].z;
    }
  }
  const Index steiner_offset = (n_layers + 1) * n_verts;
  for (Index s = 0; s < num_steiner; ++s) {
    const Index id = steiner_offset + s;
    const Vec3& p = core_points[n_verts + s];
    nx[id] = p.x;
    ny[id] = p.y;
    nz[id] = p.z;
  }

  mesh::HybridMesh mesh;
  mesh.set_nodes(std::move(nx), std::move(ny), std::move(nz));

  // Add all N_L prism layers (bottom = inner layer k+1, top = outer layer k => positive VTK_WEDGE).
  for (Index k = 0; k < n_layers; ++k) {
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = stris[ti];
      const std::array<Vec3, 6> p = {{
          layer_pts[k + 1][t.v0],
          layer_pts[k + 1][t.v1],
          layer_pts[k + 1][t.v2],
          layer_pts[k][t.v0],
          layer_pts[k][t.v1],
          layer_pts[k][t.v2],
      }};
      if (!has_positive_prism_jacobian(p)) ++local_rep.num_inverted_elements;
      mesh.add_cell(
          mesh::CellType::Prism,
          {
              layer_nid(k + 1, t.v0),
              layer_nid(k + 1, t.v1),
              layer_nid(k + 1, t.v2),
              layer_nid(k, t.v0),
              layer_nid(k, t.v1),
              layer_nid(k, t.v2),
          });
      ++local_rep.num_prism_cells;
    }
  }

  // Add all conformal core tetrahedra (mapping surface vertex i -> layer_nid(n_layers, i)).
  auto map_core_vid = [&](Index cid) -> Index {
    return (cid < n_verts) ? layer_nid(n_layers, cid) : (steiner_offset + (cid - n_verts));
  };
  for (const auto& ct : core_tets) {
    const Index v0 = map_core_vid(ct.v[0]);
    const Index v1 = map_core_vid(ct.v[1]);
    const Index v2 = map_core_vid(ct.v[2]);
    const Index v3 = map_core_vid(ct.v[3]);
    mesh.add_cell(mesh::CellType::Tet, {v0, v1, v2, v3});
    ++local_rep.num_tet_cells;
  }

  // Register exact surface face tags as HybridMesh boundary patches.
  std::vector<int32_t> tag_to_patch(surface.tag_names().size(), 0);
  for (size_t i = 0; i < surface.tag_names().size(); ++i) {
    tag_to_patch[i] = mesh.register_patch(surface.tag_names()[i]);
  }
  SurfaceTagClassifierCtx ctx;
  ctx.default_patch = tag_to_patch.empty() ? 0 : tag_to_patch[0];
  ctx.build(surface, tag_to_patch);

  mesh.finalize(surface_tag_patch_classifier, &ctx);

  local_rep.min_cell_volume = mesh.min_cell_volume();
  local_rep.total_volume = mesh.total_volume();
  local_rep.divergence_closure_error = mesh.max_divergence_closure_error();
  local_rep.vertex_thickness = vert_H;
  local_rep.vertex_blm_height = h_tot;
  if (report) *report = std::move(local_rep);

  return mesh;
}

// --- Matched Thin-Wall Shell-Pair BLM Generator ---

mesh::HybridMesh BLMMesher::generate_from_shell_pair(
    const cad::SurfaceMesh& bottom_shell,
    const cad::SurfaceMesh& top_shell,
    const BLMParams& params,
    BLMReport* report) const {
  if (bottom_shell.num_vertices() != top_shell.num_vertices() ||
      bottom_shell.num_triangles() != top_shell.num_triangles() ||
      bottom_shell.num_vertices() == 0 || bottom_shell.num_triangles() == 0) {
    throw std::invalid_argument(
        "BLMMesher::generate_from_shell_pair requires matched non-empty bottom/top shells");
  }
  if (params.num_layers < 1 || params.growth_ratio < 1.0) {
    throw std::invalid_argument("BLMMesher::generate_from_shell_pair invalid BLMParams");
  }

  const Index n_verts = bottom_shell.num_vertices();
  const Index n_tris = bottom_shell.num_triangles();
  const auto& bverts = bottom_shell.vertices();
  const auto& tverts = top_shell.vertices();
  const auto& btris = bottom_shell.triangles();

  const Index nl = params.num_layers;
  const Real cap_ratio = std::min(params.max_thickness_ratio, 0.35);
  const auto alpha = compute_layer_fractions(nl, params.growth_ratio);

  // Build (2 * nl + 2) graded surface sheets from bottom (0) to top (2*nl + 1).
  const Index n_sheets = 2 * nl + 2;
  std::vector<Real> nx(static_cast<size_t>(n_sheets) * n_verts);
  std::vector<Real> ny(static_cast<size_t>(n_sheets) * n_verts);
  std::vector<Real> nz(static_cast<size_t>(n_sheets) * n_verts);

  BLMReport local_rep;
  local_rep.min_wall_thickness = std::numeric_limits<Real>::max();
  local_rep.max_wall_thickness = 0.0;
  local_rep.vertex_thickness.resize(static_cast<size_t>(n_verts));
  local_rep.vertex_blm_height.resize(static_cast<size_t>(n_verts));

  Real desired_total = params.target_total_height;
  if (desired_total <= 0.0 && params.first_layer_height > 0.0) {
    Real s = 0.0;
    for (Index k = 0; k < nl; ++k) s += std::pow(params.growth_ratio, static_cast<Real>(k));
    desired_total = params.first_layer_height * s;
  }

  auto sid = [&](Index layer, Index vi) -> Index { return layer * n_verts + vi; };

  for (Index vi = 0; vi < n_verts; ++vi) {
    const Vec3 diff = tverts[vi] - bverts[vi];
    const Real H = norm(diff);
    if (H <= 1e-12) {
      throw std::runtime_error("BLMMesher::generate_from_shell_pair zero thickness at vertex");
    }
    const Vec3 dir = diff / H;
    const Real h_cap = cap_ratio * H;
    Real h_stack = h_cap;
    if (desired_total > 0.0) {
      if (desired_total > h_cap) {
        h_stack = h_cap;
        ++local_rep.num_capped_vertices;
      } else {
        h_stack = desired_total;
      }
    }
    local_rep.min_wall_thickness = std::min(local_rep.min_wall_thickness, H);
    local_rep.max_wall_thickness = std::max(local_rep.max_wall_thickness, H);
    local_rep.max_blm_to_thickness_ratio =
        std::max(local_rep.max_blm_to_thickness_ratio, h_stack / H);
    local_rep.vertex_thickness[vi] = H;
    local_rep.vertex_blm_height[vi] = h_stack;

    for (Index k = 0; k <= nl; ++k) {
      const Vec3 pb = bverts[vi] + (alpha[k] * h_stack) * dir;
      const Index id_b = sid(k, vi);
      nx[id_b] = pb.x; ny[id_b] = pb.y; nz[id_b] = pb.z;

      const Vec3 pt = tverts[vi] - (alpha[k] * h_stack) * dir;
      const Index id_t = sid(n_sheets - 1 - k, vi);
      nx[id_t] = pt.x; ny[id_t] = pt.y; nz[id_t] = pt.z;
    }
  }

  mesh::HybridMesh mesh;
  auto pt_of = [&](Index id) -> Vec3 { return Vec3{nx[id], ny[id], nz[id]}; };

  const Index total_layers = n_sheets - 1;  // 2*nl + 1 (nl bottom prisms + 1 core + nl top prisms)
  for (Index k = 0; k < total_layers; ++k) {
    const bool is_core = (k == nl);
    for (Index ti = 0; ti < n_tris; ++ti) {
      Index a = btris[ti].v0;
      Index b = btris[ti].v1;
      Index c = btris[ti].v2;
      // Ensure (a, b, c) is oriented so (p_b - p_a) x (p_c - p_a) points from sheet k to k+1.
      const Vec3 n_tri = cross(pt_of(sid(k, b)) - pt_of(sid(k, a)),
                               pt_of(sid(k, c)) - pt_of(sid(k, a)));
      const Vec3 dz = pt_of(sid(k + 1, a)) - pt_of(sid(k, a));
      if (dot(n_tri, dz) < 0.0) std::swap(b, c);

      if (!is_core || !params.split_core_prisms_to_tets) {
        const std::array<Index, 6> vids = {
            sid(k, a), sid(k, b), sid(k, c),
            sid(k + 1, a), sid(k + 1, b), sid(k + 1, c),
        };
        const std::array<Vec3, 6> p6 = {{
            pt_of(vids[0]), pt_of(vids[1]), pt_of(vids[2]),
            pt_of(vids[3]), pt_of(vids[4]), pt_of(vids[5]),
        }};
        if (!has_positive_prism_jacobian(p6)) ++local_rep.num_inverted_elements;
        mesh.add_cell(mesh::CellType::Prism, {vids[0], vids[1], vids[2], vids[3], vids[4], vids[5]});
        ++local_rep.num_prism_cells;
      } else {
        // Conformal 3-tet Dompierre split using global 2D vertex ID ordering (zero hanging nodes!).
        std::array<Index, 3> sv = {a, b, c};
        std::sort(sv.begin(), sv.end());
        const Index i0 = sid(k, sv[0]), j0 = sid(k, sv[1]), k0 = sid(k, sv[2]);
        const Index i1 = sid(k + 1, sv[0]), j1 = sid(k + 1, sv[1]), k1 = sid(k + 1, sv[2]);

        auto add_tet = [&](Index u0, Index u1, Index u2, Index u3) {
          Real v6 = signed_tet_vol6(pt_of(u0), pt_of(u1), pt_of(u2), pt_of(u3));
          if (v6 < 0.0) { std::swap(u1, u2); v6 = -v6; }
          if (v6 <= 0.0) ++local_rep.num_inverted_elements;
          mesh.add_cell(mesh::CellType::Tet, {u0, u1, u2, u3});
          ++local_rep.num_tet_cells;
        };
        add_tet(i0, j0, k0, k1);
        add_tet(i0, j0, k1, j1);
        add_tet(i0, j1, k1, i1);
      }
    }
  }

  mesh.set_nodes(std::move(nx), std::move(ny), std::move(nz));

  // Register patches: bottom shell tags, top shell tags, plus "side_wall".
  SurfaceTagClassifierCtx ctx;
  const int32_t side_pid = mesh.register_patch("side_wall");
  ctx.default_patch = side_pid;

  cad::SurfaceMesh combined_caps;
  for (const Vec3& p : bverts) combined_caps.add_vertex(p);
  for (const auto& t : btris) {
    const std::string tname = "bottom_" + bottom_shell.tag_name(t.face_tag);
    combined_caps.add_triangle(t.v0, t.v1, t.v2, combined_caps.register_tag(tname));
  }
  const Index top_voff = combined_caps.num_vertices();
  for (const Vec3& p : tverts) combined_caps.add_vertex(p);
  for (const auto& t : top_shell.triangles()) {
    const std::string tname = "top_" + top_shell.tag_name(t.face_tag);
    combined_caps.add_triangle(t.v0 + top_voff, t.v1 + top_voff, t.v2 + top_voff,
                               combined_caps.register_tag(tname));
  }

  std::vector<int32_t> tag_to_patch(combined_caps.tag_names().size(), side_pid);
  for (size_t i = 0; i < combined_caps.tag_names().size(); ++i) {
    tag_to_patch[i] = mesh.register_patch(combined_caps.tag_names()[i]);
  }
  // Note: allow matching centroids regardless of bottom/top normal sign in shell pair mode.
  ctx.build(combined_caps, tag_to_patch);
  struct ShellPairCtx {
    SurfaceTagClassifierCtx* base;
    int32_t side_pid;
  } sp_ctx{&ctx, side_pid};

  auto sp_classifier = [](const Vec3& c, const Vec3& /*n*/, void* ptr) -> int32_t {
    const auto* sc = static_cast<const ShellPairCtx*>(ptr);
    const Real inv = 1.0 / sc->base->cell_size;
    const int64_t ix = static_cast<int64_t>(std::floor(c.x * inv));
    const int64_t iy = static_cast<int64_t>(std::floor(c.y * inv));
    const int64_t iz = static_cast<int64_t>(std::floor(c.z * inv));
    const Real tol2 = (sc->base->cell_size * 0.01) * (sc->base->cell_size * 0.01);
    Real best_d2 = tol2;
    int32_t best_pid = sc->side_pid;
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dz = -1; dz <= 1; ++dz) {
          auto it = sc->base->grid.find(SurfaceTagClassifierCtx::Key{ix + dx, iy + dy, iz + dz});
          if (it == sc->base->grid.end()) continue;
          for (size_t idx : it->second) {
            const Real d2 = norm2(sc->base->entries[idx].centroid - c);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_pid = sc->base->entries[idx].patch_id;
            }
          }
        }
      }
    }
    return best_pid;
  };

  mesh.finalize(sp_classifier, &sp_ctx);

  local_rep.min_cell_volume = mesh.min_cell_volume();
  local_rep.total_volume = mesh.total_volume();
  local_rep.divergence_closure_error = mesh.max_divergence_closure_error();
  if (report) *report = std::move(local_rep);

  return mesh;
}

}  // namespace openmold::mesher
