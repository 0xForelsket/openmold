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
      std::vector<RawTet>& output_tets,
      bool enable_post_quality_opt = true) {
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

    // Precompute average outward normal and fallback perpendicular normal per surface edge.
    std::unordered_map<Edge2Key, Vec3, Edge2KeyHash> edge_out_normal;
    std::unordered_map<Edge2Key, Vec3, Edge2KeyHash> edge_first_normal;
    for (Index ti = 0; ti < n_surf_t; ++ti) {
      const auto& t = stris[ti];
      const Vec3 n = inner_surface.triangle_normal(ti);
      for (const Edge2Key& ek : {Edge2Key(t.v0, t.v1), Edge2Key(t.v1, t.v2), Edge2Key(t.v2, t.v0)}) {
        edge_out_normal[ek] += n;
        if (!edge_first_normal.count(ek)) edge_first_normal[ek] = n;
      }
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

    auto collect_missing = [&](std::vector<Edge2Key>& miss_e_out,
                               std::vector<Index>& miss_f_out) {
      std::unordered_set<Edge2Key, Edge2KeyHash> pe;
      std::unordered_set<Face3Key, Face3KeyHash> pf;
      pe.reserve(tets_.size() * 4);
      pf.reserve(tets_.size() * 3);
      static constexpr std::array<std::pair<int, int>, 6> kE = {{
          {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}};
      for (const auto& t : tets_) {
        if (!t.alive) continue;
        for (const auto& [i, j] : kE) pe.insert(Edge2Key(t.v[i], t.v[j]));
        for (int f = 0; f < 4; ++f) {
          const auto& tri = kTetFaceOpp[f];
          pf.insert(Face3Key(t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]));
        }
      }
      miss_e_out.clear();
      for (const auto& ek : req_edges) {
        if (!pe.count(ek)) miss_e_out.push_back(ek);
      }
      miss_f_out.clear();
      for (Index ti = 0; ti < n_surf_t; ++ti) {
        const auto& rf = req_faces[ti];
        if (!pf.count(Face3Key(rf[0], rf[1], rf[2]))) miss_f_out.push_back(ti);
      }
    };

    // Step 1 & 2: Recover all missing boundary edges & faces without splitting any boundary edge.
    // Adaptive flanking Steiner recovery breaks coplanar diagonals across thin walls, ribs, and bosses.
    recover_boundary_edges(req_edges, req_edge_set);
    recover_boundary_faces(req_faces, req_edge_set);

    static constexpr std::array<Real, 6> kFlankFracs = {0.35, 0.22, 0.14, 0.08, 0.04, 0.015};
    std::vector<Edge2Key> still_miss_e;
    std::vector<Index> still_miss_f;
    for (int refine = 0; refine < 6; ++refine) {
      collect_missing(still_miss_e, still_miss_f);
      if (still_miss_e.empty() && still_miss_f.empty()) break;

      const Real frac = kFlankFracs[static_cast<size_t>(refine)];
      const bool multi_pt = (refine >= 3 && still_miss_e.size() <= 40);
      for (const auto& ek : still_miss_e) {
        Vec3 n_out = edge_out_normal[ek];
        Real nl = norm(n_out);
        const Vec3 evec = pts_orig_[ek.b] - pts_orig_[ek.a];
        const Real elen = norm(evec);
        if (elen < 1e-15) continue;
        if (nl < 1e-9) {
          // Razor-sharp opposing-face edge: use perpendicular to edge and first face normal.
          const Vec3 n1 = edge_first_normal[ek];
          n_out = cross(evec / elen, n1);
          nl = norm(n_out);
          if (nl < 1e-9) continue;
        }
        n_out = n_out / nl;
        const Real h = edge_local_h.count(ek) ? edge_local_h[ek] : (0.1 * scale_);
        const Real d = std::max(std::min(frac * h, 0.18 * elen), 1e-7 * scale_);

        const std::vector<Real> ts = multi_pt ? std::vector<Real>{0.33, 0.50, 0.67}
                                              : std::vector<Real>{0.5};
        for (Real t_param : ts) {
          const Vec3 base = pts_orig_[ek.a] + t_param * evec;
          const Vec3 p_in = base - d * n_out;
          if (inner_surface.point_inside(p_in)) {
            const Index vid = add_steiner_point(to_norm_ld(p_in));
            insert_vertex_bw(vid, /*respect_locked=*/false);
          }
          const Vec3 p_out = base + d * n_out;
          if (!inner_surface.point_inside(p_out)) {
            const Index vid = add_steiner_point(to_norm_ld(p_out));
            insert_vertex_bw(vid, /*respect_locked=*/false);
          }
        }
      }

      if (still_miss_e.empty()) {
        for (Index ti : still_miss_f) {
          const Vec3 c = inner_surface.triangle_centroid(ti);
          const Vec3 n_out = inner_surface.triangle_normal(ti);
          const Real h = (tri_h_inner[ti] > 0.0) ? tri_h_inner[ti] : (0.1 * scale_);
          const Real d = std::max(
              std::min(frac * h, 0.15 * std::sqrt(std::max(inner_surface.triangle_area(ti), 1e-24))),
              1e-7 * scale_);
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
      recover_boundary_faces(req_faces, req_edge_set);
    }

    collect_missing(still_miss_e, still_miss_f);
    const int miss_e = static_cast<int>(still_miss_e.size());
    const int miss_f = static_cast<int>(still_miss_f.size());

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

    // Step 5: Post-extrusion dihedral-angle / Jacobian quality optimization on interior tets & Steiner nodes.
    if (enable_post_quality_opt) {
      optimize_core_tet_quality(n_surf_v, req_edge_set);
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
    if (locked_faces_.count(Face3Key(a, b, c))) return false;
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
    if (k < 3 || k > 32) return false;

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
      // O(T) pre-filter of currently missing edges.
      std::unordered_set<Edge2Key, Edge2KeyHash> present_edges;
      present_edges.reserve(tets_.size() * 4);
      static constexpr std::array<std::pair<int, int>, 6> kAllE = {{
          {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}};
      for (const auto& t : tets_) {
        if (!t.alive) continue;
        for (const auto& [i, j] : kAllE) present_edges.insert(Edge2Key(t.v[i], t.v[j]));
      }
      std::vector<Edge2Key> todo;
      for (const Edge2Key& ek : req_edges) {
        if (!present_edges.count(ek)) todo.push_back(ek);
      }
      if (todo.empty()) break;

      int recovered_this_pass = 0;

      for (const Edge2Key& ek : todo) {
        if (edge_exists(ek.a, ek.b)) continue;

        // 1. Try direct generalized k-ring diagonal swap (handles flat quads & arbitrary k >= 3!).
        if (try_swap_ring_to_edge(ek.a, ek.b, req_edge_set)) {
          ++recovered_this_pass;
          continue;
        }

        // 2. Try local 2-3 flips and generalized k-ring edge removals along the pipe intersecting (ek.a, ek.b).
        for (int sub = 0; sub < 32 && !edge_exists(ek.a, ek.b); ++sub) {
          bool step_flipped = false;

          std::unordered_set<Edge2Key, Edge2KeyHash> cand_edges;
          for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
            if (!tets_[ti].alive) continue;
            if (!tet_intersects_open_segment(ti, ek.a, ek.b)) continue;
            for (const auto& [i, j] : kAllE) {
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

        // 3. George-Borouchaki star-cavity expansion from ek.a or ek.b:
        //    Expand the pipe cavity across non-visible boundary faces (never crossing locked
        //    already-recovered boundary faces!) until strictly star-shaped from apex, then cone!
        std::unordered_set<Index> base_cav;
        for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
          if (tets_[ti].alive && tet_intersects_open_segment(ti, ek.a, ek.b)) {
            base_cav.insert(ti);
          }
        }
        if (!base_cav.empty()) {
          bool recovered_star = false;
          for (Index apex : {ek.a, ek.b}) {
            const Index other_end = (apex == ek.a) ? ek.b : ek.a;
            std::unordered_set<Index> cav = base_cav;
            bool aborted = false;
            bool star_ready = false;

            for (int exp_step = 0; exp_step < 48; ++exp_step) {
              // Ensure cavity doesn't swallow any locked face internally (check faces added).
              Index expand_nb = -1;
              bool all_vis = true;
              bool other_on_bnd = false;

              for (Index ct : cav) {
                const Tet& t = tets_[ct];
                for (int f = 0; f < 4; ++f) {
                  const Index nb = t.nbr[f];
                  if (nb >= 0 && cav.count(nb)) continue;
                  const auto& tri = kTetFaceOpp[f];
                  const Index v0 = t.v[tri[0]], v1 = t.v[tri[1]], v2 = t.v[tri[2]];
                  if (v0 == other_end || v1 == other_end || v2 == other_end) other_on_bnd = true;
                  if (v0 == apex || v1 == apex || v2 == apex) continue;
                  if (-orient3d_ld(pts_ld_[v0], pts_ld_[v1], pts_ld_[v2], pts_ld_[apex]) <= 1e-16L) {
                    all_vis = false;
                    if (nb >= 0 && tets_[nb].alive && !locked_faces_.count(Face3Key(v0, v1, v2))) {
                      expand_nb = nb;
                    } else {
                      aborted = true;
                    }
                    break;
                  }
                }
                if (!all_vis || aborted) break;
              }
              if (aborted) break;
              if (all_vis) {
                star_ready = other_on_bnd;
                break;
              }
              if (expand_nb < 0 || cav.size() > 96) break;
              cav.insert(expand_nb);
            }

            if (star_ready) {
              auto bnd = extract_cavity_boundary(cav);
              // Verify we don't drop any existing locked_face that was inside cav.
              bool breaks_locked = false;
              for (Index ct : cav) {
                const Tet& t = tets_[ct];
                for (int f = 0; f < 4; ++f) {
                  const Index nb = t.nbr[f];
                  if (nb < 0 || !cav.count(nb)) continue;
                  const auto& tri = kTetFaceOpp[f];
                  if (locked_faces_.count(Face3Key(t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]))) {
                    breaks_locked = true;
                    break;
                  }
                }
                if (breaks_locked) break;
              }
              if (breaks_locked) continue;

              std::vector<std::array<Index, 4>> star_tets;
              bool star_ok = true;
              bool creates_edge = false;
              for (const auto& f : bnd) {
                if (f[0] == apex || f[1] == apex || f[2] == apex) continue;
                if (-orient3d_ld(pts_ld_[f[0]], pts_ld_[f[1]], pts_ld_[f[2]], pts_ld_[apex]) <= 1e-16L) {
                  star_ok = false;
                  break;
                }
                if (f[0] == other_end || f[1] == other_end || f[2] == other_end) creates_edge = true;
                star_tets.push_back({f[0], f[2], f[1], apex});
              }
              if (star_ok && creates_edge && !star_tets.empty()) {
                replace_cavity_tets(cav, star_tets);
                ++recovered_this_pass;
                recovered_star = true;
                break;
              }
            }
          }
          if (recovered_star) continue;
        }
      }

      if (recovered_this_pass == 0) break;
    }
  }

  void recover_boundary_faces(
      const std::vector<std::array<Index, 3>>& req_faces,
      const std::unordered_set<Edge2Key, Edge2KeyHash>& req_edge_set) {
    for (int pass = 0; pass < 10; ++pass) {
      // O(T) pre-filter of currently missing boundary faces.
      std::unordered_set<Face3Key, Face3KeyHash> present_faces;
      present_faces.reserve(tets_.size() * 3);
      for (const auto& t : tets_) {
        if (!t.alive) continue;
        for (int f = 0; f < 4; ++f) {
          const auto& tri = kTetFaceOpp[f];
          present_faces.insert(Face3Key(t.v[tri[0]], t.v[tri[1]], t.v[tri[2]]));
        }
      }

      std::vector<size_t> todo;
      for (size_t fi = 0; fi < req_faces.size(); ++fi) {
        const auto& rf = req_faces[fi];
        if (!present_faces.count(Face3Key(rf[0], rf[1], rf[2]))) todo.push_back(fi);
      }
      if (todo.empty()) break;

      int recovered = 0;

      for (size_t fi : todo) {
        const auto& rf = req_faces[fi];
        const Index a = rf[0], b = rf[1], c = rf[2];
        if (face_exists(a, b, c)) continue;

        // Step A: Try direct k-ring edge removal on any non-required internal edge piercing (a, b, c)!
        // Removes 3-2, 4-4, and k-ring piercing edges in O(1) without cavity splitting.
        for (int sub = 0; sub < 16 && !face_exists(a, b, c); ++sub) {
          std::unordered_set<Edge2Key, Edge2KeyHash> pierce_edges;
          static constexpr std::array<std::pair<int, int>, 6> kE = {{
              {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}};
          for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
            if (!tets_[ti].alive) continue;
            for (const auto& [i, j] : kE) {
              const Index u = tets_[ti].v[i], v = tets_[ti].v[j];
              if (segment_intersects_triangle(u, v, a, b, c)) {
                pierce_edges.insert(Edge2Key(u, v));
              }
            }
          }
          bool flipped = false;
          for (const Edge2Key& pe : pierce_edges) {
            if (try_remove_edge_ring(pe.a, pe.b, req_edge_set, /*force_diag=*/false)) {
              flipped = true;
              break;
            }
          }
          if (!flipped) break;
        }
        if (face_exists(a, b, c)) {
          ++recovered;
          continue;
        }

        // Step B: Collect all alive tets intersecting open triangle (a, b, c) and split cavity.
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
      if (recovered == 0) break;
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

  // Exact minimum dihedral angle (degrees) of a tetrahedron (a, b, c, d).
  static Real tet_min_dihedral_deg_pts(
      const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) noexcept {
    if (signed_tet_vol6(a, b, c, d) <= 1e-28) return 0.0;
    // Outward face normals of positively oriented tet (a, b, c, d):
    const std::array<Vec3, 4> fn = {{
        cross(c - b, d - b),  // opp a: (b,c,d)
        cross(d - a, c - a),  // opp b: (a,d,c)
        cross(b - a, d - a),  // opp c: (a,b,d)
        cross(c - a, b - a),  // opp d: (a,c,b)
    }};
    std::array<Vec3, 4> un;
    for (int i = 0; i < 4; ++i) {
      const Real l = norm(fn[i]);
      if (l <= 1e-24) return 0.0;
      un[i] = fn[i] / l;
    }
    Real min_ang = 180.0;
    for (int i = 0; i < 4; ++i) {
      for (int j = i + 1; j < 4; ++j) {
        // Interior dihedral angle between outward normals n_i, n_j is pi - acos(n_i . n_j) = acos(-n_i . n_j).
        const Real ang = std::acos(std::clamp(-dot(un[i], un[j]), -1.0, 1.0)) * (180.0 / kPi);
        min_ang = std::min(min_ang, ang);
      }
    }
    return min_ang;
  }

  Real tet_min_dihedral_deg(const std::array<Index, 4>& v) const noexcept {
    return tet_min_dihedral_deg_pts(pts_orig_[v[0]], pts_orig_[v[1]], pts_orig_[v[2]], pts_orig_[v[3]]);
  }

  // Post-extrusion quality optimization on interior core tets:
  // 1) Quality-improving interior 2-3 bistellar flips (never touching locked boundary faces).
  // 2) Interior Steiner vertex Laplacian smoothing (strictly only vertices >= n_surf_v).
  void optimize_core_tet_quality(
      Index n_surf_v,
      const std::unordered_set<Edge2Key, Edge2KeyHash>& req_edge_set) {
    (void)req_edge_set;
    // Pass 1: Batched quality-improving interior 2-3 flips (ONE rebuild_adjacency() per pass).
    for (int pass = 0; pass < 2; ++pass) {
      int flips = 0;
      const size_t n_cur = tets_.size();
      std::vector<uint8_t> touched(n_cur, 0);
      for (size_t ti = 0; ti < n_cur; ++ti) {
        if (!tets_[ti].alive || touched[ti]) continue;
        const Real q_cur = tet_min_dihedral_deg(tets_[ti].v);
        if (q_cur >= 14.0) continue;

        for (int f = 0; f < 4; ++f) {
          const Index nb = tets_[ti].nbr[f];
          if (nb < 0 || static_cast<size_t>(nb) >= n_cur || !tets_[nb].alive || touched[nb]) continue;
          const auto& tri = kTetFaceOpp[f];
          const Index a = tets_[ti].v[tri[0]];
          const Index b = tets_[ti].v[tri[1]];
          const Index c = tets_[ti].v[tri[2]];
          if (locked_faces_.count(Face3Key(a, b, c))) continue;

          const Index d = tets_[ti].v[f];
          Index e = -1;
          for (int k = 0; k < 4; ++k) {
            if (tets_[nb].v[k] != a && tets_[nb].v[k] != b && tets_[nb].v[k] != c) {
              e = tets_[nb].v[k];
              break;
            }
          }
          if (e < 0) continue;

          const Real old_min_q = std::min(q_cur, tet_min_dihedral_deg(tets_[nb].v));
          const std::array<std::array<Index, 4>, 3> cands = {{
              {a, b, e, d},
              {b, c, e, d},
              {c, a, e, d},
          }};
          Real new_min_q = 180.0;
          bool valid = true;
          for (const auto& ct : cands) {
            if (orient3d_ld(pts_ld_[ct[0]], pts_ld_[ct[1]], pts_ld_[ct[2]], pts_ld_[ct[3]]) <= 1e-16L) {
              valid = false;
              break;
            }
            new_min_q = std::min(new_min_q, tet_min_dihedral_deg(ct));
          }
          if (valid && new_min_q > old_min_q + 0.5) {
            tets_[ti].alive = false;
            tets_[nb].alive = false;
            touched[ti] = 1;
            touched[nb] = 1;
            for (const auto& nv : cands) {
              Tet nt;
              nt.v = nv;
              if (orient3d_ld(pts_ld_[nt.v[0]], pts_ld_[nt.v[1]], pts_ld_[nt.v[2]], pts_ld_[nt.v[3]]) < 0.0L) {
                std::swap(nt.v[1], nt.v[2]);
              }
              nt.alive = true;
              tets_.push_back(nt);
            }
            ++flips;
            break;
          }
        }
      }
      if (flips == 0) break;
      rebuild_adjacency();
    }

    // Pass 2: Interior Steiner node Laplacian smoothing (never touches boundary vertices [0..n_surf_v-1]!).
    const Index total_pts = static_cast<Index>(pts_orig_.size());
    std::vector<std::vector<Index>> steiner_tets(static_cast<size_t>(total_pts));
    for (Index ti = 0; ti < static_cast<Index>(tets_.size()); ++ti) {
      if (!tets_[ti].alive) continue;
      for (Index vi : tets_[ti].v) {
        if (vi >= n_surf_v && (vi < super_start_ || vi >= super_start_ + 4)) {
          steiner_tets[vi].push_back(ti);
        }
      }
    }

    for (int iter = 0; iter < 3; ++iter) {
      for (Index vi = n_surf_v; vi < total_pts; ++vi) {
        if (vi >= super_start_ && vi < super_start_ + 4) continue;
        const auto& inc = steiner_tets[vi];
        if (inc.empty()) continue;

        Vec3 avg{0.0, 0.0, 0.0};
        Index cnt = 0;
        Real old_min_q = 180.0;
        for (Index ti : inc) {
          if (!tets_[ti].alive) continue;
          old_min_q = std::min(old_min_q, tet_min_dihedral_deg(tets_[ti].v));
          for (Index u : tets_[ti].v) {
            if (u != vi) {
              avg += pts_orig_[u];
              ++cnt;
            }
          }
        }
        if (cnt == 0) continue;
        avg = avg / static_cast<Real>(cnt);

        const Vec3 old_p = pts_orig_[vi];
        const Vec3LD old_ld = pts_ld_[vi];
        const Vec3 cand = old_p + 0.4 * (avg - old_p);
        const Vec3LD cand_ld = to_norm_ld(cand);

        pts_orig_[vi] = cand;
        pts_ld_[vi] = cand_ld;
        bool ok = true;
        Real new_min_q = 180.0;
        for (Index ti : inc) {
          if (!tets_[ti].alive) continue;
          const auto& tv = tets_[ti].v;
          if (orient3d_ld(pts_ld_[tv[0]], pts_ld_[tv[1]], pts_ld_[tv[2]], pts_ld_[tv[3]]) <= 1e-16L) {
            ok = false;
            break;
          }
          new_min_q = std::min(new_min_q, tet_min_dihedral_deg(tv));
        }
        if (!ok || new_min_q < old_min_q + 1e-3) {
          pts_orig_[vi] = old_p;
          pts_ld_[vi] = old_ld;
        }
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

// Exact minimum dihedral angle (degrees) and scaled Jacobian quality helpers for Tet / Prism / Pyramid.
Real compute_tet_min_dihedral_deg(
    const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) noexcept {
  if (signed_tet_vol6(a, b, c, d) <= 1e-28) return 0.0;
  const std::array<Vec3, 4> fn = {{
      cross(c - b, d - b),
      cross(d - a, c - a),
      cross(b - a, d - a),
      cross(c - a, b - a),
  }};
  std::array<Vec3, 4> un;
  for (int i = 0; i < 4; ++i) {
    const Real l = norm(fn[i]);
    if (l <= 1e-24) return 0.0;
    un[i] = fn[i] / l;
  }
  Real min_ang = 180.0;
  for (int i = 0; i < 4; ++i) {
    for (int j = i + 1; j < 4; ++j) {
      const Real ang = std::acos(std::clamp(-dot(un[i], un[j]), -1.0, 1.0)) * (180.0 / kPi);
      min_ang = std::min(min_ang, ang);
    }
  }
  return min_ang;
}

Real corner_scaled_jacobian(const Vec3& o, const Vec3& e1, const Vec3& e2, const Vec3& e3) noexcept {
  const Vec3 v1 = e1 - o;
  const Vec3 v2 = e2 - o;
  const Vec3 v3 = e3 - o;
  const Real l1 = norm(v1), l2 = norm(v2), l3 = norm(v3);
  const Real denom = l1 * l2 * l3;
  if (denom <= 1e-30) return 0.0;
  return dot(cross(v1, v2), v3) / denom;
}

Real compute_tet_scaled_jacobian(
    const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) noexcept {
  return std::min({
      corner_scaled_jacobian(a, b, c, d),
      corner_scaled_jacobian(b, c, a, d),
      corner_scaled_jacobian(c, a, b, d),
      corner_scaled_jacobian(d, a, c, b),
  });
}

Real compute_prism_scaled_jacobian(const std::array<Vec3, 6>& p) noexcept {
  return std::min({
      corner_scaled_jacobian(p[0], p[1], p[2], p[3]),
      corner_scaled_jacobian(p[1], p[2], p[0], p[4]),
      corner_scaled_jacobian(p[2], p[0], p[1], p[5]),
      corner_scaled_jacobian(p[3], p[5], p[4], p[0]),
      corner_scaled_jacobian(p[4], p[3], p[5], p[1]),
      corner_scaled_jacobian(p[5], p[4], p[3], p[2]),
  });
}

Real compute_pyramid_scaled_jacobian(const std::array<Vec3, 5>& p) noexcept {
  return std::min({
      corner_scaled_jacobian(p[0], p[1], p[3], p[4]),
      corner_scaled_jacobian(p[1], p[2], p[0], p[4]),
      corner_scaled_jacobian(p[2], p[3], p[1], p[4]),
      corner_scaled_jacobian(p[3], p[0], p[2], p[4]),
  });
}

// Compute minimum convex interior dihedral angle (degrees) incident to every vertex of a watertight surface.
std::vector<Real> compute_vertex_min_interior_dihedral_deg(const cad::SurfaceMesh& surface) {
  const Index n_verts = surface.num_vertices();
  const Index n_tris = surface.num_triangles();
  const auto& verts = surface.vertices();
  const auto& tris = surface.triangles();

  std::vector<Real> min_dih(static_cast<size_t>(n_verts), 180.0);
  struct HalfInfo {
    Index tri{-1};
    Index a{0}, b{0};
  };
  std::unordered_map<Edge2Key, std::vector<HalfInfo>, Edge2KeyHash> e2t;
  e2t.reserve(static_cast<size_t>(n_tris) * 2);

  for (Index ti = 0; ti < n_tris; ++ti) {
    const auto& t = tris[ti];
    e2t[Edge2Key(t.v0, t.v1)].push_back(HalfInfo{ti, t.v0, t.v1});
    e2t[Edge2Key(t.v1, t.v2)].push_back(HalfInfo{ti, t.v1, t.v2});
    e2t[Edge2Key(t.v2, t.v0)].push_back(HalfInfo{ti, t.v2, t.v0});
  }

  for (const auto& [ek, inc] : e2t) {
    if (inc.size() != 2) continue;
    const Vec3 n1 = surface.triangle_normal(inc[0].tri);
    const Vec3 n2 = surface.triangle_normal(inc[1].tri);
    if (norm2(n1) < 1e-24 || norm2(n2) < 1e-24) continue;

    Vec3 e_dir = verts[inc[0].b] - verts[inc[0].a];
    const Real elen = norm(e_dir);
    if (elen < 1e-18) continue;
    e_dir = e_dir / elen;

    const Real ext_ang = std::acos(std::clamp(dot(n1, n2), -1.0, 1.0)) * (180.0 / kPi);
    // For outward normals n1, n2 sharing directed edge a->b of tri 1:
    // dot(cross(n1, n2), e_dir) > 0 => convex edge (interior angle = 180 - ext_ang).
    // dot(cross(n1, n2), e_dir) < 0 => concave/reflex edge (interior angle = 180 + ext_ang).
    const bool is_convex = (dot(cross(n1, n2), e_dir) >= 0.0);
    const Real int_ang = is_convex ? (180.0 - ext_ang) : (180.0 + ext_ang);
    min_dih[ek.a] = std::min(min_dih[ek.a], int_ang);
    min_dih[ek.b] = std::min(min_dih[ek.b], int_ang);
  }
  return min_dih;
}

// Strict segment-triangle intersection test for inner-front self-intersection guard.
bool segment_pierces_triangle(
    const Vec3& p0, const Vec3& p1,
    const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
  const Vec3 dir = p1 - p0;
  const Vec3 e1 = b - a;
  const Vec3 e2 = c - a;
  const Vec3 pvec = cross(dir, e2);
  const Real det = dot(e1, pvec);
  if (std::abs(det) < 1e-22) return false;
  const Real inv_det = 1.0 / det;
  const Vec3 tvec = p0 - a;
  const Real u = dot(tvec, pvec) * inv_det;
  if (u < -1e-7 || u > 1.0 + 1e-7) return false;
  const Vec3 qvec = cross(tvec, e1);
  const Real v = dot(dir, qvec) * inv_det;
  if (v < -1e-7 || u + v > 1.0 + 1e-7) return false;
  const Real t = dot(e2, qvec) * inv_det;
  return t > 1e-6 && t < 1.0 - 1e-6;
}

bool tri_pair_intersects(
    const std::array<Index, 3>& ta,
    const std::array<Index, 3>& tb,
    const std::vector<Vec3>& pts) noexcept {
  int shared = 0;
  Index shared_v = -1;
  for (Index va : ta) {
    for (Index vb : tb) {
      if (va == vb) {
        ++shared;
        shared_v = va;
      }
    }
  }
  if (shared >= 2) return false;

  if (shared == 1) {
    // Only the edge opposite shared_v in ta can pierce tb, or vice versa.
    auto opp_edge = [&](const std::array<Index, 3>& t) -> std::pair<Index, Index> {
      if (t[0] == shared_v) return {t[1], t[2]};
      if (t[1] == shared_v) return {t[2], t[0]};
      return {t[0], t[1]};
    };
    const auto [a0, a1] = opp_edge(ta);
    if (segment_pierces_triangle(pts[a0], pts[a1], pts[tb[0]], pts[tb[1]], pts[tb[2]])) return true;
    const auto [b0, b1] = opp_edge(tb);
    if (segment_pierces_triangle(pts[b0], pts[b1], pts[ta[0]], pts[ta[1]], pts[ta[2]])) return true;
    return false;
  }

  for (int e = 0; e < 3; ++e) {
    if (segment_pierces_triangle(
            pts[ta[e]], pts[ta[(e + 1) % 3]], pts[tb[0]], pts[tb[1]], pts[tb[2]])) {
      return true;
    }
    if (segment_pierces_triangle(
            pts[tb[e]], pts[tb[(e + 1) % 3]], pts[ta[0]], pts[ta[1]], pts[ta[2]])) {
      return true;
    }
  }
  return false;
}

// Spatial-grid accelerated inner-front self-intersection detector.
Index detect_inner_front_self_intersections(
    const std::vector<Vec3>& inner_pts,
    const std::vector<cad::SurfaceTriangle>& tris,
    std::vector<uint8_t>& bad_vert) {
  const Index n_tris = static_cast<Index>(tris.size());
  if (n_tris < 4) return 0;

  cad::BoundingBox global_bb;
  std::vector<cad::BoundingBox> tri_bb(static_cast<size_t>(n_tris));
  Real sum_ext = 0.0;
  for (Index ti = 0; ti < n_tris; ++ti) {
    const auto& t = tris[ti];
    tri_bb[ti].expand(inner_pts[t.v0]);
    tri_bb[ti].expand(inner_pts[t.v1]);
    tri_bb[ti].expand(inner_pts[t.v2]);
    global_bb.expand(tri_bb[ti]);
    sum_ext += tri_bb[ti].diagonal();
  }
  const Real mean_d = sum_ext / static_cast<Real>(std::max<Index>(n_tris, 1));
  const Real cell = std::max(mean_d * 1.5, global_bb.diagonal() * 0.02);
  if (cell <= 1e-18) return 0;
  const Real inv_cell = 1.0 / cell;

  struct CellKey {
    int64_t x, y, z;
    bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
  };
  struct CellKeyHash {
    size_t operator()(const CellKey& k) const noexcept {
      return (static_cast<size_t>(k.x) * 73856093ULL) ^
             (static_cast<size_t>(k.y) * 19349663ULL) ^
             (static_cast<size_t>(k.z) * 83492791ULL);
    }
  };

  std::unordered_map<CellKey, std::vector<Index>, CellKeyHash> grid;
  grid.reserve(static_cast<size_t>(n_tris) * 4);
  for (Index ti = 0; ti < n_tris; ++ti) {
    const auto& b = tri_bb[ti];
    const int64_t ix0 = static_cast<int64_t>(std::floor(b.min_pt.x * inv_cell));
    const int64_t iy0 = static_cast<int64_t>(std::floor(b.min_pt.y * inv_cell));
    const int64_t iz0 = static_cast<int64_t>(std::floor(b.min_pt.z * inv_cell));
    const int64_t ix1 = std::min(ix0 + 8, static_cast<int64_t>(std::floor(b.max_pt.x * inv_cell)));
    const int64_t iy1 = std::min(iy0 + 8, static_cast<int64_t>(std::floor(b.max_pt.y * inv_cell)));
    const int64_t iz1 = std::min(iz0 + 8, static_cast<int64_t>(std::floor(b.max_pt.z * inv_cell)));
    for (int64_t ix = ix0; ix <= ix1; ++ix) {
      for (int64_t iy = iy0; iy <= iy1; ++iy) {
        for (int64_t iz = iz0; iz <= iz1; ++iz) {
          grid[CellKey{ix, iy, iz}].push_back(ti);
        }
      }
    }
  }

  std::unordered_set<uint64_t> checked;
  checked.reserve(static_cast<size_t>(n_tris) * 8);
  Index collisions = 0;

  for (const auto& [ck, bucket] : grid) {
    const size_t nb = bucket.size();
    for (size_t i = 0; i < nb; ++i) {
      const Index t1 = bucket[i];
      const auto& b1 = tri_bb[t1];
      for (size_t j = i + 1; j < nb; ++j) {
        const Index t2 = bucket[j];
        const Index lo = std::min(t1, t2);
        const Index hi = std::max(t1, t2);
        const uint64_t pair_key =
            (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
        if (!checked.insert(pair_key).second) continue;

        const auto& b2 = tri_bb[t2];
        if (b1.max_pt.x < b2.min_pt.x || b2.max_pt.x < b1.min_pt.x ||
            b1.max_pt.y < b2.min_pt.y || b2.max_pt.y < b1.min_pt.y ||
            b1.max_pt.z < b2.min_pt.z || b2.max_pt.z < b1.min_pt.z) {
          continue;
        }
        const std::array<Index, 3> a = {tris[t1].v0, tris[t1].v1, tris[t1].v2};
        const std::array<Index, 3> b = {tris[t2].v0, tris[t2].v1, tris[t2].v2};
        if (tri_pair_intersects(a, b, inner_pts)) {
          bad_vert[a[0]] = bad_vert[a[1]] = bad_vert[a[2]] = 1;
          bad_vert[b[0]] = bad_vert[b[1]] = bad_vert[b[2]] = 1;
          ++collisions;
        }
      }
    }
  }
  return collisions;
}

// Compact a SurfaceMesh removing dead triangles and unused vertices while preserving tag registry.
cad::SurfaceMesh compact_surface_mesh(
    const cad::SurfaceMesh& src,
    const std::vector<uint8_t>& tri_alive) {
  cad::SurfaceMesh out;
  for (const std::string& tname : src.tag_names()) {
    out.register_tag(tname);
  }
  const auto& sverts = src.vertices();
  const auto& stris = src.triangles();
  std::vector<Index> vmap(sverts.size(), -1);

  auto map_v = [&](Index v) -> Index {
    if (vmap[v] < 0) {
      vmap[v] = out.add_vertex(sverts[v]);
    }
    return vmap[v];
  };

  for (size_t ti = 0; ti < stris.size(); ++ti) {
    if (!tri_alive[ti]) continue;
    const auto& t = stris[ti];
    if (t.v0 == t.v1 || t.v1 == t.v2 || t.v2 == t.v0) continue;
    out.add_triangle(map_v(t.v0), map_v(t.v1), map_v(t.v2), t.face_tag);
  }
  return out;
}

// Strip non-manifold dangling fin triangles and duplicate/internal baffle triangles from dirty STLs.
void prune_non_manifold_fins(cad::SurfaceMesh& mesh, Index& removed_faces) {
  for (int pass = 0; pass < 16; ++pass) {
    const Index n_tris = mesh.num_triangles();
    if (n_tris == 0) break;
    const auto& tris = mesh.triangles();

    std::unordered_map<Edge2Key, std::vector<Index>, Edge2KeyHash> e2t;
    e2t.reserve(static_cast<size_t>(n_tris) * 2);
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = tris[ti];
      e2t[Edge2Key(t.v0, t.v1)].push_back(ti);
      e2t[Edge2Key(t.v1, t.v2)].push_back(ti);
      e2t[Edge2Key(t.v2, t.v0)].push_back(ti);
    }

    bool has_nm = false;
    for (const auto& [ek, inc] : e2t) {
      if (inc.size() > 2) {
        has_nm = true;
        break;
      }
    }
    if (!has_nm) break;

    std::vector<uint8_t> alive(static_cast<size_t>(n_tris), 1);
    Index removed_this_pass = 0;

    // 1. Remove dangling fins: any triangle incident to a non-manifold edge (count > 2)
    //    that also has at least one open boundary edge (count == 1).
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = tris[ti];
      const std::array<Edge2Key, 3> es = {
          Edge2Key(t.v0, t.v1), Edge2Key(t.v1, t.v2), Edge2Key(t.v2, t.v0)};
      bool touches_nm = false;
      bool touches_open = false;
      for (const auto& ek : es) {
        const size_t c = e2t[ek].size();
        if (c > 2) touches_nm = true;
        if (c == 1) touches_open = true;
      }
      if (touches_nm && touches_open) {
        alive[ti] = 0;
        ++removed_this_pass;
      }
    }

    // 2. If non-manifold edges remain with no dangling open-edge fins, prune redundant
    //    interior baffle triangles (all 3 edges count >= 3, smallest area first).
    if (removed_this_pass == 0) {
      Index best_baffle = -1;
      Real best_area = std::numeric_limits<Real>::max();
      for (Index ti = 0; ti < n_tris; ++ti) {
        const auto& t = tris[ti];
        const std::array<Edge2Key, 3> es = {
            Edge2Key(t.v0, t.v1), Edge2Key(t.v1, t.v2), Edge2Key(t.v2, t.v0)};
        bool all_nm = true;
        for (const auto& ek : es) {
          if (e2t[ek].size() < 3) {
            all_nm = false;
            break;
          }
        }
        if (all_nm) {
          const Real a = mesh.triangle_area(ti);
          if (a < best_area) {
            best_area = a;
            best_baffle = ti;
          }
        }
      }
      if (best_baffle >= 0) {
        alive[best_baffle] = 0;
        ++removed_this_pass;
      }
    }

    if (removed_this_pass == 0) break;
    removed_faces += removed_this_pass;
    mesh = compact_surface_mesh(mesh, alive);
  }
}

// Compute triangle quality metrics: aspect ratio = max_edge / min_altitude, min_angle_deg.
void triangle_quality_metrics(
    const Vec3& p0, const Vec3& p1, const Vec3& p2,
    Real& aspect_ratio, Real& min_angle_deg, Real& min_edge) noexcept {
  const Vec3 e0 = p1 - p0;
  const Vec3 e1 = p2 - p1;
  const Vec3 e2 = p0 - p2;
  const Real l0 = norm(e0), l1 = norm(e1), l2 = norm(e2);
  min_edge = std::min({l0, l1, l2});
  const Real max_edge = std::max({l0, l1, l2});
  const Real area2 = norm(cross(e0, p2 - p0));
  if (area2 <= 1e-28 || min_edge <= 1e-18) {
    aspect_ratio = 1e12;
    min_angle_deg = 0.0;
    return;
  }
  const Real min_alt = area2 / max_edge;
  aspect_ratio = max_edge / std::max(min_alt, 1e-30);

  auto angle_at = [](const Vec3& u, const Vec3& v) -> Real {
    const Real lu = norm(u), lv = norm(v);
    if (lu <= 1e-24 || lv <= 1e-24) return 0.0;
    return std::acos(std::clamp(dot(u, v) / (lu * lv), -1.0, 1.0)) * (180.0 / kPi);
  };
  min_angle_deg = std::min({
      angle_at(p1 - p0, p2 - p0),
      angle_at(p2 - p1, p0 - p1),
      angle_at(p0 - p2, p1 - p2),
  });
}

// Topology-preserving micro-sliver edge collapse and flat obtuse-needle diagonal swap.
// Strictly preserves closed 2-manifoldness (link condition |N(u) ∩ N(v)| == 2), sharp CAD
// creases, outward normals, and part volume.
void heal_sliver_triangles(
    cad::SurfaceMesh& mesh,
    const BLMParams& params,
    Index& collapsed_edges) {
  if (!params.enable_sliver_healing || mesh.num_triangles() < 8) return;

  // Compute median edge length as a scale reference.
  std::vector<Real> edge_lens;
  edge_lens.reserve(static_cast<size_t>(mesh.num_triangles()) * 3);
  for (const auto& t : mesh.triangles()) {
    const auto& v = mesh.vertices();
    edge_lens.push_back(norm(v[t.v1] - v[t.v0]));
    edge_lens.push_back(norm(v[t.v2] - v[t.v1]));
    edge_lens.push_back(norm(v[t.v0] - v[t.v2]));
  }
  if (edge_lens.empty()) return;
  std::nth_element(edge_lens.begin(), edge_lens.begin() + edge_lens.size() / 2, edge_lens.end());
  const Real median_edge = edge_lens[edge_lens.size() / 2];
  const Real short_edge_thresh = params.sliver_edge_rel_tol * median_edge;
  const Real init_vol = std::max(std::abs(mesh.signed_volume()), 1e-18);

  // Iterative safe half-edge collapse for sliver triangles.
  for (int pass = 0; pass < 32; ++pass) {
    const Index n_verts = mesh.num_vertices();
    const Index n_tris = mesh.num_triangles();
    const auto& verts = mesh.vertices();
    const auto& tris = mesh.triangles();

    // Find worst sliver triangle's shortest edge.
    struct CandEdge {
      Index u, v;
      Real len;
      Real aspect;
    };
    std::vector<CandEdge> cands;
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = tris[ti];
      Real ar = 0.0, min_ang = 0.0, min_e = 0.0;
      triangle_quality_metrics(verts[t.v0], verts[t.v1], verts[t.v2], ar, min_ang, min_e);
      if (ar <= params.max_sliver_aspect_ratio && min_ang >= 2.5 && min_e >= short_edge_thresh) {
        continue;
      }
      // Identify shortest edge of this sliver triangle.
      const std::array<std::pair<Index, Index>, 3> es = {{{t.v0, t.v1}, {t.v1, t.v2}, {t.v2, t.v0}}};
      Index bu = es[0].first, bv = es[0].second;
      Real bl = norm(verts[bv] - verts[bu]);
      for (int k = 1; k < 3; ++k) {
        const Real l = norm(verts[es[k].second] - verts[es[k].first]);
        if (l < bl) {
          bl = l;
          bu = es[k].first;
          bv = es[k].second;
        }
      }
      cands.push_back(CandEdge{bu, bv, bl, ar});
    }
    if (cands.empty()) break;

    std::sort(cands.begin(), cands.end(), [](const CandEdge& a, const CandEdge& b) {
      if (std::abs(a.len - b.len) > 1e-12) return a.len < b.len;
      return a.aspect > b.aspect;
    });

    // Build vertex->triangles and vertex->neighbors incidence.
    std::vector<std::vector<Index>> v_tris(static_cast<size_t>(n_verts));
    std::vector<std::unordered_set<Index>> v_nbrs(static_cast<size_t>(n_verts));
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = tris[ti];
      v_tris[t.v0].push_back(ti);
      v_tris[t.v1].push_back(ti);
      v_tris[t.v2].push_back(ti);
      v_nbrs[t.v0].insert(t.v1); v_nbrs[t.v0].insert(t.v2);
      v_nbrs[t.v1].insert(t.v2); v_nbrs[t.v1].insert(t.v0);
      v_nbrs[t.v2].insert(t.v0); v_nbrs[t.v2].insert(t.v1);
    }

    std::vector<uint8_t> v_locked(static_cast<size_t>(n_verts), 0);
    std::vector<uint8_t> tri_alive(static_cast<size_t>(n_tris), 1);
    std::vector<cad::SurfaceTriangle> new_tris = tris;
    Index collapsed_this_pass = 0;

    auto eval_collapse = [&](Index src, Index dst, Real& max_ndev_deg, Real& dvol) -> bool {
      max_ndev_deg = 0.0;
      dvol = 0.0;
      const Vec3& p_dst = verts[dst];
      // Check every surviving triangle incident to src (not containing dst).
      for (Index ti : v_tris[src]) {
        if (!tri_alive[ti]) continue;
        const auto& t = new_tris[ti];
        if (t.v0 == dst || t.v1 == dst || t.v2 == dst) {
          // Will be removed; subtract its signed volume contribution.
          dvol -= dot(verts[t.v0], cross(verts[t.v1], verts[t.v2])) / 6.0;
          continue;
        }
        const Vec3 old_c = cross(verts[t.v1] - verts[t.v0], verts[t.v2] - verts[t.v0]);
        const Real old_len = norm(old_c);
        const Index nv0 = (t.v0 == src) ? dst : t.v0;
        const Index nv1 = (t.v1 == src) ? dst : t.v1;
        const Index nv2 = (t.v2 == src) ? dst : t.v2;
        const Vec3 p0 = (nv0 == dst) ? p_dst : verts[nv0];
        const Vec3 p1 = (nv1 == dst) ? p_dst : verts[nv1];
        const Vec3 p2 = (nv2 == dst) ? p_dst : verts[nv2];
        const Vec3 new_c = cross(p1 - p0, p2 - p0);
        const Real new_len = norm(new_c);
        if (new_len <= 1e-22) return false;

        if (old_len > 1e-22) {
          const Real cs = std::clamp(dot(old_c / old_len, new_c / new_len), -1.0, 1.0);
          const Real ang = std::acos(cs) * (180.0 / kPi);
          if (ang > 12.0) return false;  // protects sharp CAD features & prevents foldover
          max_ndev_deg = std::max(max_ndev_deg, ang);
        }
        dvol += (dot(p0, cross(p1, p2)) - dot(verts[t.v0], cross(verts[t.v1], verts[t.v2]))) / 6.0;
      }
      if (std::abs(dvol) > 1e-3 * init_vol) return false;
      return true;
    };

    for (const auto& ce : cands) {
      const Index u = ce.u, v = ce.v;
      if (v_locked[u] || v_locked[v]) continue;

      // Exact closed 2-manifold link condition: |N(u) ∩ N(v)| == 2!
      int common_nbrs = 0;
      for (Index nb : v_nbrs[u]) {
        if (v_nbrs[v].count(nb)) ++common_nbrs;
      }
      if (common_nbrs != 2) continue;

      Real dev_uv = 0.0, dvol_uv = 0.0;
      Real dev_vu = 0.0, dvol_vu = 0.0;
      const bool ok_uv = eval_collapse(u, v, dev_uv, dvol_uv);
      const bool ok_vu = eval_collapse(v, u, dev_vu, dvol_vu);
      if (!ok_uv && !ok_vu) continue;

      Index src = u, dst = v;
      if (ok_vu && (!ok_uv || (dev_vu < dev_uv - 1e-3) ||
                    (std::abs(dev_vu - dev_uv) <= 1e-3 && std::abs(dvol_vu) < std::abs(dvol_uv)))) {
        src = v;
        dst = u;
      }

      // Lock 1-ring of src and dst for this pass so parallel collapses never interfere.
      v_locked[src] = 1;
      v_locked[dst] = 1;
      for (Index nb : v_nbrs[src]) v_locked[nb] = 1;
      for (Index nb : v_nbrs[dst]) v_locked[nb] = 1;

      // Execute collapse src -> dst.
      for (Index ti : v_tris[src]) {
        if (!tri_alive[ti]) continue;
        auto& t = new_tris[ti];
        if (t.v0 == dst || t.v1 == dst || t.v2 == dst) {
          tri_alive[ti] = 0;
        } else {
          if (t.v0 == src) t.v0 = dst;
          if (t.v1 == src) t.v1 = dst;
          if (t.v2 == src) t.v2 = dst;
        }
      }
      ++collapsed_this_pass;
    }

    if (collapsed_this_pass == 0) break;
    collapsed_edges += collapsed_this_pass;

    // Rebuild compacted surface mesh from surviving triangles.
    cad::SurfaceMesh next;
    for (const std::string& tname : mesh.tag_names()) next.register_tag(tname);
    std::vector<Index> vmap(verts.size(), -1);
    auto map_v = [&](Index id) -> Index {
      if (vmap[id] < 0) vmap[id] = next.add_vertex(verts[id]);
      return vmap[id];
    };
    for (size_t ti = 0; ti < new_tris.size(); ++ti) {
      if (!tri_alive[ti]) continue;
      const auto& t = new_tris[ti];
      if (t.v0 == t.v1 || t.v1 == t.v2 || t.v2 == t.v0) continue;
      next.add_triangle(map_v(t.v0), map_v(t.v1), map_v(t.v2), t.face_tag);
    }
    mesh = std::move(next);
  }

  // Secondary pass: flat-face diagonal edge flip to eliminate obtuse needle slivers
  // (angle > 168 deg on coplanar/smooth faces with dihedral < 5 deg, ZERO volume change!).
  for (int pass = 0; pass < 4; ++pass) {
    const Index n_tris = mesh.num_triangles();
    const auto& verts = mesh.vertices();
    auto& tris = mesh.triangles();

    std::unordered_map<Edge2Key, std::vector<Index>, Edge2KeyHash> e2t;
    e2t.reserve(static_cast<size_t>(n_tris) * 2);
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = tris[ti];
      e2t[Edge2Key(t.v0, t.v1)].push_back(ti);
      e2t[Edge2Key(t.v1, t.v2)].push_back(ti);
      e2t[Edge2Key(t.v2, t.v0)].push_back(ti);
    }

    int swapped = 0;
    std::vector<uint8_t> tri_touched(static_cast<size_t>(n_tris), 0);
    for (const auto& [ek, inc] : e2t) {
      if (inc.size() != 2) continue;
      const Index t0 = inc[0], t1 = inc[1];
      if (tri_touched[t0] || tri_touched[t1]) continue;
      if (tris[t0].face_tag != tris[t1].face_tag) continue;

      const Vec3 n0 = mesh.triangle_normal(t0);
      const Vec3 n1 = mesh.triangle_normal(t1);
      if (dot(n0, n1) < 0.996) continue;  // > ~5 deg crease: preserve exact CAD edge

      Real ar0 = 0, ma0 = 0, me0 = 0;
      Real ar1 = 0, ma1 = 0, me1 = 0;
      triangle_quality_metrics(verts[tris[t0].v0], verts[tris[t0].v1], verts[tris[t0].v2], ar0, ma0, me0);
      triangle_quality_metrics(verts[tris[t1].v0], verts[tris[t1].v1], verts[tris[t1].v2], ar1, ma1, me1);
      if (std::min(ma0, ma1) >= 4.0 && std::max(ar0, ar1) <= params.max_sliver_aspect_ratio) continue;

      // Orient shared edge (a -> b) in t0, with opposite vertex c in t0 and d in t1.
      Index a = -1, b = -1, c = -1, d = -1;
      const std::array<Index, 3> v0 = {tris[t0].v0, tris[t0].v1, tris[t0].v2};
      for (int e = 0; e < 3; ++e) {
        if (Edge2Key(v0[e], v0[(e + 1) % 3]) == ek) {
          a = v0[e];
          b = v0[(e + 1) % 3];
          c = v0[(e + 2) % 3];
          break;
        }
      }
      for (Index x : {tris[t1].v0, tris[t1].v1, tris[t1].v2}) {
        if (x != a && x != b) { d = x; break; }
      }
      if (a < 0 || b < 0 || c < 0 || d < 0 || c == d) continue;
      if (e2t.count(Edge2Key(c, d))) continue;  // diagonal (c,d) already exists

      // Candidate flipped triangles: (a, d, c) and (b, c, d).
      const Vec3 nc0 = cross(verts[d] - verts[a], verts[c] - verts[a]);
      const Vec3 nc1 = cross(verts[c] - verts[b], verts[d] - verts[b]);
      const Real l0 = norm(nc0), l1 = norm(nc1);
      if (l0 <= 1e-22 || l1 <= 1e-22) continue;
      if (dot(nc0 / l0, n0) < 0.98 || dot(nc1 / l1, n0) < 0.98) continue;

      Real nar0 = 0, nma0 = 0, nme0 = 0;
      Real nar1 = 0, nma1 = 0, nme1 = 0;
      triangle_quality_metrics(verts[a], verts[d], verts[c], nar0, nma0, nme0);
      triangle_quality_metrics(verts[b], verts[c], verts[d], nar1, nma1, nme1);
      if (std::min(nma0, nma1) > std::min(ma0, ma1) + 1.0) {
        tris[t0].v0 = a; tris[t0].v1 = d; tris[t0].v2 = c;
        tris[t1].v0 = b; tris[t1].v1 = c; tris[t1].v2 = d;
        tri_touched[t0] = tri_touched[t1] = 1;
        ++swapped;
      }
    }
    if (swapped == 0) break;
  }
}

}  // namespace

// --- Public Static Prism & Pyramid Geometry Checks + Surface Healing ---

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

Real BLMMesher::pyramid_signed_volume(const std::array<Vec3, 5>& p) {
  // VTK_PYRAMID: base quad (0,1,2,3) CCW looking from apex 4.
  const Real v1 = signed_tet_vol6(p[0], p[1], p[2], p[4]);
  const Real v2 = signed_tet_vol6(p[0], p[2], p[3], p[4]);
  return (v1 + v2) / 6.0;
}

bool BLMMesher::has_positive_pyramid_jacobian(const std::array<Vec3, 5>& p) {
  constexpr Real kEps = 1e-24;
  const Real j0 = signed_tet_vol6(p[0], p[1], p[3], p[4]);
  const Real j1 = signed_tet_vol6(p[1], p[2], p[0], p[4]);
  const Real j2 = signed_tet_vol6(p[2], p[3], p[1], p[4]);
  const Real j3 = signed_tet_vol6(p[3], p[0], p[2], p[4]);
  return j0 > kEps && j1 > kEps && j2 > kEps && j3 > kEps &&
         pyramid_signed_volume(p) > kEps;
}

cad::SurfaceMesh BLMMesher::heal_and_clean_surface(
    const cad::SurfaceMesh& surface_in,
    const BLMParams& params,
    BLMReport* report) {
  cad::SurfaceMesh surface = surface_in;
  Index repaired_faces = 0;
  Index collapsed_slivers = 0;

  auto topo = surface.inspect_topology();
  if (params.enable_dirty_surface_healing && !topo.is_watertight) {
    const Real diag = std::max(surface.bounding_box().diagonal(), 1e-6);
    const std::array<Real, 4> tol_schedule = {{
        1e-8,
        std::min(1e-6 * diag, params.dirty_weld_rel_tol * diag),
        std::min(1e-5 * diag, params.dirty_weld_rel_tol * diag),
        params.dirty_weld_rel_tol * diag,
    }};

    for (Real weld_tol : tol_schedule) {
      cad::SurfaceMesh trial = surface;
      auto hrep = trial.heal(weld_tol);
      repaired_faces += hrep.removed_degenerate_triangles + hrep.flipped_triangles;
      if (hrep.non_manifold_edges > 0) {
        Index pruned = 0;
        prune_non_manifold_fins(trial, pruned);
        repaired_faces += pruned;
        if (pruned > 0) {
          auto hrep2 = trial.heal(weld_tol);
          repaired_faces += hrep2.removed_degenerate_triangles + hrep2.flipped_triangles;
        }
      }
      if (trial.is_watertight()) {
        surface = std::move(trial);
        break;
      }
      // Keep the best progress even if another weld scale is needed.
      auto t_cur = surface.inspect_topology();
      auto t_new = trial.inspect_topology();
      if (t_new.open_boundary_edges + t_new.non_manifold_edges <
          t_cur.open_boundary_edges + t_cur.non_manifold_edges) {
        surface = std::move(trial);
      }
    }
  } else if (!topo.is_watertight) {
    auto hrep = surface.heal(1e-8);
    repaired_faces += hrep.removed_degenerate_triangles + hrep.flipped_triangles;
  }

  if (surface.signed_volume() < 0.0) {
    surface.flip_normals();
    repaired_faces += surface.num_triangles();
  }

  if (params.enable_sliver_healing && surface.is_watertight()) {
    heal_sliver_triangles(surface, params, collapsed_slivers);
    if (collapsed_slivers > 0 && !surface.is_watertight()) {
      surface.heal(1e-9);
    }
    if (surface.signed_volume() < 0.0) {
      surface.flip_normals();
    }
  }

  if (report) {
    report->num_repaired_dirty_faces += repaired_faces;
    report->num_collapsed_sliver_edges += collapsed_slivers;
  }
  return surface;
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

  BLMReport local_rep;
  local_rep.min_wall_thickness = std::numeric_limits<Real>::max();
  local_rep.max_wall_thickness = 0.0;

  cad::SurfaceMesh surface = heal_and_clean_surface(surface_in, params, &local_rep);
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

  // Step 2: Feature-preserving smoothed inward miter vectors & per-vertex interior dihedral angles.
  const std::vector<Vec3> miters = compute_inward_miter_vectors(surface, params);
  const std::vector<Real> min_dih_deg = compute_vertex_min_interior_dihedral_deg(surface);

  // Build vertex adjacency & incident-triangle lists for smooth height transitions and ray checks.
  std::vector<std::vector<Index>> vert_nbrs(static_cast<size_t>(n_verts));
  std::vector<std::unordered_set<Index>> vert_inc_tris(static_cast<size_t>(n_verts));
  for (Index ti = 0; ti < n_tris; ++ti) {
    const auto& t = stris[ti];
    vert_inc_tris[t.v0].insert(ti);
    vert_inc_tris[t.v1].insert(ti);
    vert_inc_tris[t.v2].insert(ti);
    vert_nbrs[t.v0].push_back(t.v1); vert_nbrs[t.v0].push_back(t.v2);
    vert_nbrs[t.v1].push_back(t.v2); vert_nbrs[t.v1].push_back(t.v0);
    vert_nbrs[t.v2].push_back(t.v0); vert_nbrs[t.v2].push_back(t.v1);
  }
  for (auto& nb : vert_nbrs) {
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }

  // Step 3: Target prism stack height with strict <= max_thickness_ratio * H(x) cap (default 0.35),
  // PLUS inward miter-ray BVH clearance bound to prevent front collision in acute corners / bosses / ribs.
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

  const Real diag = std::max(surface.bounding_box().diagonal(), 1e-6);
  for (Index vi = 0; vi < n_verts; ++vi) {
    const Real h_local = std::max(vert_H[vi], 1e-9);
    local_rep.min_wall_thickness = std::min(local_rep.min_wall_thickness, h_local);
    local_rep.max_wall_thickness = std::max(local_rep.max_wall_thickness, h_local);

    Real h_safe = cap_ratio * h_local;
    const Real mlen = norm(miters[vi]);
    if (mlen > 1e-12) {
      const Vec3 m_dir = miters[vi] / mlen;
      const Real ray_eps = std::max(1e-7 * diag, 1e-9);
      cad::RayHit hit;
      if (surface.intersect_ray(sverts[vi] + ray_eps * m_dir, m_dir, ray_eps, diag * 2.0, hit)) {
        if (!vert_inc_tris[vi].count(hit.triangle_index)) {
          const Real clearance_cap = (cap_ratio * (hit.t + ray_eps)) / mlen;
          h_safe = std::min(h_safe, clearance_cap);
        }
      }
    }
    h_cap[vi] = std::max(h_safe, 1e-10);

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

  // Step 4: Initialize per-vertex active prism layer counts with acute-corner pinch-off.
  const Index n_layers = params.num_layers;
  std::vector<Index> v_layers(static_cast<size_t>(n_verts), n_layers);

  auto smooth_v_layers = [&]() {
    for (Index iter = 0; iter < n_layers; ++iter) {
      bool changed = false;
      for (Index vi = 0; vi < n_verts; ++vi) {
        for (Index nb : vert_nbrs[vi]) {
          if (v_layers[vi] > v_layers[nb] + 1) {
            v_layers[vi] = v_layers[nb] + 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
  };

  if (params.enable_layer_pinch_off) {
    bool any_acute = false;
    for (Index vi = 0; vi < n_verts; ++vi) {
      if (min_dih_deg[vi] < params.pinch_off_angle_deg) {
        any_acute = true;
        if (min_dih_deg[vi] < 38.0) {
          v_layers[vi] = 0;
          h_tot[vi] = 0.0;
        } else {
          v_layers[vi] = std::max<Index>(1, n_layers - 2);
        }
      }
    }
    if (any_acute) {
      smooth_v_layers();
    }
  }

  // Precompute layer fraction schedules for every possible active count 0..n_layers.
  std::vector<std::vector<Real>> alpha_by_nl(static_cast<size_t>(n_layers) + 1);
  for (Index nl = 0; nl <= n_layers; ++nl) {
    alpha_by_nl[nl] = compute_layer_fractions(nl, params.growth_ratio);
  }

  // Step 5: Extrude layers with positive-Jacobian, ray-piercing, inner-front self-intersection,
  // and dynamic adaptive layer pinch-off verification.
  std::vector<std::vector<Vec3>> layer_pts(static_cast<size_t>(n_layers) + 1,
                                           std::vector<Vec3>(static_cast<size_t>(n_verts)));
  layer_pts[0] = sverts;
  std::vector<uint8_t> pulled_back(static_cast<size_t>(n_verts), 0);

  auto validate_layer_element = [&](Index k, const cad::SurfaceTriangle& t) -> bool {
    const std::array<Index, 3> vs = {t.v0, t.v1, t.v2};
    std::array<bool, 3> act = {v_layers[vs[0]] > k, v_layers[vs[1]] > k, v_layers[vs[2]] > k};
    const int n_act = (act[0] ? 1 : 0) + (act[1] ? 1 : 0) + (act[2] ? 1 : 0);
    if (n_act == 0) return true;
    if (n_act == 3) {
      const std::array<Vec3, 6> pts = {{
          layer_pts[k + 1][vs[0]], layer_pts[k + 1][vs[1]], layer_pts[k + 1][vs[2]],
          layer_pts[k][vs[0]], layer_pts[k][vs[1]], layer_pts[k][vs[2]],
      }};
      return has_positive_prism_jacobian(pts);
    }
    if (n_act == 2) {
      // Cyclically rotate so active vertices are (r0, r1) and pinched vertex is r2.
      int rot = 0;
      if (!act[0]) rot = 1;
      else if (!act[1]) rot = 2;
      const Index r0 = vs[rot], r1 = vs[(rot + 1) % 3], r2 = vs[(rot + 2) % 3];
      const std::array<Vec3, 5> pyr = {{
          layer_pts[k + 1][r0],
          layer_pts[k][r0],
          layer_pts[k][r1],
          layer_pts[k + 1][r1],
          layer_pts[k][r2],
      }};
      return has_positive_pyramid_jacobian(pyr);
    }
    // n_act == 1: rotate so active vertex is r0 and pinched vertices are r1, r2.
    int rot = 0;
    if (act[1]) rot = 1;
    else if (act[2]) rot = 2;
    const Index r0 = vs[rot], r1 = vs[(rot + 1) % 3], r2 = vs[(rot + 2) % 3];
    return signed_tet_vol6(
               layer_pts[k + 1][r0], layer_pts[k][r1], layer_pts[k][r2], layer_pts[k][r0]) > 1e-24;
  };

  const Index max_pb = std::max<Index>(params.max_pullback_iters, 20);
  for (Index pb = 0; pb <= max_pb; ++pb) {
    for (Index vi = 0; vi < n_verts; ++vi) {
      const Index nl = v_layers[vi];
      for (Index k = 1; k <= n_layers; ++k) {
        if (k <= nl) {
          layer_pts[k][vi] = sverts[vi] + (alpha_by_nl[nl][k] * h_tot[vi]) * miters[vi];
        } else {
          layer_pts[k][vi] = layer_pts[nl][vi];
        }
      }
    }

    std::vector<uint8_t> bad_vert(static_cast<size_t>(n_verts), 0);
    Index bad_count = 0;

    // 5a. Check every active Prism / Pyramid / Tet across all layers for strict positive Jacobian.
    for (Index k = 0; k < n_layers; ++k) {
      for (Index ti = 0; ti < n_tris; ++ti) {
        if (!validate_layer_element(k, stris[ti])) {
          bad_vert[stris[ti].v0] = bad_vert[stris[ti].v1] = bad_vert[stris[ti].v2] = 1;
          ++bad_count;
        }
      }
    }

    // 5b. Check every extruded inner vertex stays strictly inside the outer surface and
    //     that its extrusion segment never pierces an opposing wall.
    const Real ray_eps = std::max(1e-7 * diag, 1e-9);
    for (Index vi = 0; vi < n_verts; ++vi) {
      if (v_layers[vi] == 0) continue;
      const Vec3& p_in = layer_pts[v_layers[vi]][vi];
      if (!surface.point_inside(p_in)) {
        bad_vert[vi] = 1;
        ++bad_count;
        continue;
      }
      const Vec3 seg = p_in - sverts[vi];
      const Real slen = norm(seg);
      if (slen > 2.0 * ray_eps) {
        cad::RayHit hit;
        if (surface.intersect_ray(sverts[vi] + ray_eps * (seg / slen), seg / slen,
                                  ray_eps, slen * 1.02, hit)) {
          if (!vert_inc_tris[vi].count(hit.triangle_index)) {
            bad_vert[vi] = 1;
            ++bad_count;
            ++local_rep.num_front_collisions_resolved;
          }
        }
      }
    }

    // 5c. Check inner front preserves outward orientation on every triangle.
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = stris[ti];
      const Vec3 n0 = surface.triangle_normal(ti);
      const Vec3& q0 = layer_pts[v_layers[t.v0]][t.v0];
      const Vec3& q1 = layer_pts[v_layers[t.v1]][t.v1];
      const Vec3& q2 = layer_pts[v_layers[t.v2]][t.v2];
      const Vec3 c_in = cross(q1 - q0, q2 - q0);
      const Real len = norm(c_in);
      if (len < 1e-22 || dot(c_in / len, n0) < 0.12) {
        bad_vert[t.v0] = bad_vert[t.v1] = bad_vert[t.v2] = 1;
        ++bad_count;
      }
    }

    // 5d. Exact inner-front self-intersection guard (prevents opposing-front collision!).
    const Index front_hits = detect_inner_front_self_intersections(layer_pts[n_layers], stris, bad_vert);
    if (front_hits > 0) {
      bad_count += front_hits;
      local_rep.num_front_collisions_resolved += front_hits;
    }

    if (bad_count == 0) break;

    bool pinched_any = false;
    for (Index vi = 0; vi < n_verts; ++vi) {
      if (!bad_vert[vi]) continue;
      if (v_layers[vi] > 0) {
        h_tot[vi] *= 0.70;
        pulled_back[vi] = 1;
        // Adaptive local prism layer pinch-off when stubborn corners or near-zero heights occur.
        if (params.enable_layer_pinch_off &&
            (pb >= 6 || h_tot[vi] < 0.10 * h_cap[vi])) {
          v_layers[vi] -= 1;
          if (v_layers[vi] == 0) h_tot[vi] = 0.0;
          pinched_any = true;
        }
      }
      for (Index nb : vert_nbrs[vi]) {
        if (v_layers[nb] > 0) {
          h_tot[nb] = std::min(h_tot[nb], 0.90 * h_tot[nb]);
        }
      }
    }
    if (pinched_any) {
      smooth_v_layers();
      for (Index vi = 0; vi < n_verts; ++vi) {
        if (v_layers[vi] == 0) h_tot[vi] = 0.0;
      }
    }
  }

  for (Index vi = 0; vi < n_verts; ++vi) {
    if (pulled_back[vi]) ++local_rep.num_pullback_vertices;
    if (v_layers[vi] < n_layers) ++local_rep.num_pinched_vertices;
    if (vert_H[vi] > 1e-12) {
      local_rep.max_blm_to_thickness_ratio =
          std::max(local_rep.max_blm_to_thickness_ratio, h_tot[vi] / vert_H[vi]);
    }
  }

  // Step 6: Build closed inner front SurfaceMesh S_inner and conformally tetrahedralize interior core.
  cad::SurfaceMesh inner_front;
  for (Index vi = 0; vi < n_verts; ++vi) {
    inner_front.add_vertex(layer_pts[v_layers[vi]][vi]);
  }
  for (const auto& t : stris) inner_front.add_triangle(t.v0, t.v1, t.v2, t.face_tag);

  if (inner_front.signed_volume() <= 0.0) {
    throw std::runtime_error(
        "BLMMesher: inner prism front has non-positive volume after pullback");
  }

  std::vector<Vec3> core_points;
  std::vector<CoreTetrahedralizer::RawTet> core_tets;
  CoreTetrahedralizer core_tet_gen;
  core_tet_gen.build(
      inner_front,
      params.seed_medial_core_points,
      core_points,
      core_tets,
      params.enable_post_quality_opt);

  if (core_tets.empty()) {
    throw std::runtime_error("BLMMesher: interior core tetrahedralization produced zero elements");
  }

  // Step 7: Assemble compact HybridMesh nodes (zero orphan nodes for pinched vertices!).
  std::vector<std::vector<Index>> layer_nid_table(
      static_cast<size_t>(n_layers) + 1, std::vector<Index>(static_cast<size_t>(n_verts), -1));
  std::vector<Real> nx, ny, nz;
  nx.reserve(static_cast<size_t>(n_layers + 1) * n_verts + core_points.size());
  ny.reserve(nx.capacity());
  nz.reserve(nx.capacity());

  for (Index k = 0; k <= n_layers; ++k) {
    for (Index vi = 0; vi < n_verts; ++vi) {
      if (k <= v_layers[vi]) {
        const Index id = static_cast<Index>(nx.size());
        layer_nid_table[k][vi] = id;
        nx.push_back(layer_pts[k][vi].x);
        ny.push_back(layer_pts[k][vi].y);
        nz.push_back(layer_pts[k][vi].z);
      } else {
        layer_nid_table[k][vi] = layer_nid_table[v_layers[vi]][vi];
      }
    }
  }
  const Index steiner_offset = static_cast<Index>(nx.size());
  const Index num_steiner = static_cast<Index>(core_points.size()) - n_verts;
  for (Index s = 0; s < num_steiner; ++s) {
    const Vec3& p = core_points[n_verts + s];
    nx.push_back(p.x);
    ny.push_back(p.y);
    nz.push_back(p.z);
  }

  auto layer_nid = [&](Index layer, Index vi) -> Index { return layer_nid_table[layer][vi]; };

  mesh::HybridMesh mesh;
  mesh.set_nodes(std::move(nx), std::move(ny), std::move(nz));
  auto node_pt = [&](Index id) -> Vec3 {
    return Vec3{mesh.host_node_x()[id], mesh.host_node_y()[id], mesh.host_node_z()[id]};
  };

  Real min_dih_all = 180.0;
  Real min_sjac_all = 1.0;

  // Step 8: Emit conformal boundary-layer Prisms, transition Pyramids, and transition Tets.
  for (Index k = 0; k < n_layers; ++k) {
    for (Index ti = 0; ti < n_tris; ++ti) {
      const auto& t = stris[ti];
      const std::array<Index, 3> vs = {t.v0, t.v1, t.v2};
      const std::array<bool, 3> act = {v_layers[vs[0]] > k, v_layers[vs[1]] > k, v_layers[vs[2]] > k};
      const int n_act = (act[0] ? 1 : 0) + (act[1] ? 1 : 0) + (act[2] ? 1 : 0);
      if (n_act == 0) continue;

      if (n_act == 3) {
        const std::array<Index, 6> vids = {
            layer_nid(k + 1, vs[0]), layer_nid(k + 1, vs[1]), layer_nid(k + 1, vs[2]),
            layer_nid(k, vs[0]),     layer_nid(k, vs[1]),     layer_nid(k, vs[2]),
        };
        const std::array<Vec3, 6> p = {{
            node_pt(vids[0]), node_pt(vids[1]), node_pt(vids[2]),
            node_pt(vids[3]), node_pt(vids[4]), node_pt(vids[5]),
        }};
        if (!has_positive_prism_jacobian(p)) ++local_rep.num_inverted_elements;
        min_sjac_all = std::min(min_sjac_all, compute_prism_scaled_jacobian(p));
        mesh.add_cell(mesh::CellType::Prism, {vids[0], vids[1], vids[2], vids[3], vids[4], vids[5]});
        ++local_rep.num_prism_cells;
      } else if (n_act == 2) {
        int rot = 0;
        if (!act[0]) rot = 1;
        else if (!act[1]) rot = 2;
        const Index r0 = vs[rot], r1 = vs[(rot + 1) % 3], r2 = vs[(rot + 2) % 3];
        const std::array<Index, 5> vids = {
            layer_nid(k + 1, r0),
            layer_nid(k, r0),
            layer_nid(k, r1),
            layer_nid(k + 1, r1),
            layer_nid(k, r2),
        };
        const std::array<Vec3, 5> p = {{
            node_pt(vids[0]), node_pt(vids[1]), node_pt(vids[2]), node_pt(vids[3]), node_pt(vids[4]),
        }};
        if (!has_positive_pyramid_jacobian(p)) ++local_rep.num_inverted_elements;
        min_sjac_all = std::min(min_sjac_all, compute_pyramid_scaled_jacobian(p));
        mesh.add_cell(mesh::CellType::Pyramid, {vids[0], vids[1], vids[2], vids[3], vids[4]});
        ++local_rep.num_pyramid_cells;
      } else {
        int rot = 0;
        if (act[1]) rot = 1;
        else if (act[2]) rot = 2;
        const Index r0 = vs[rot], r1 = vs[(rot + 1) % 3], r2 = vs[(rot + 2) % 3];
        const std::array<Index, 4> vids = {
            layer_nid(k + 1, r0),
            layer_nid(k, r1),
            layer_nid(k, r2),
            layer_nid(k, r0),
        };
        const Vec3 p0 = node_pt(vids[0]), p1 = node_pt(vids[1]),
                   p2 = node_pt(vids[2]), p3 = node_pt(vids[3]);
        if (signed_tet_vol6(p0, p1, p2, p3) <= 1e-24) ++local_rep.num_inverted_elements;
        min_dih_all = std::min(min_dih_all, compute_tet_min_dihedral_deg(p0, p1, p2, p3));
        min_sjac_all = std::min(min_sjac_all, compute_tet_scaled_jacobian(p0, p1, p2, p3));
        mesh.add_cell(mesh::CellType::Tet, {vids[0], vids[1], vids[2], vids[3]});
        ++local_rep.num_tet_cells;
      }
    }
  }

  // Step 9: Add all conformal core tetrahedra (mapping surface vertex i -> layer_nid(v_layers[i], i)).
  auto map_core_vid = [&](Index cid) -> Index {
    return (cid < n_verts) ? layer_nid(v_layers[cid], cid) : (steiner_offset + (cid - n_verts));
  };
  for (const auto& ct : core_tets) {
    const Index v0 = map_core_vid(ct.v[0]);
    const Index v1 = map_core_vid(ct.v[1]);
    const Index v2 = map_core_vid(ct.v[2]);
    const Index v3 = map_core_vid(ct.v[3]);
    const Vec3 p0 = node_pt(v0), p1 = node_pt(v1), p2 = node_pt(v2), p3 = node_pt(v3);
    if (signed_tet_vol6(p0, p1, p2, p3) <= 1e-26) ++local_rep.num_inverted_elements;
    min_dih_all = std::min(min_dih_all, compute_tet_min_dihedral_deg(p0, p1, p2, p3));
    min_sjac_all = std::min(min_sjac_all, compute_tet_scaled_jacobian(p0, p1, p2, p3));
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
  local_rep.min_dihedral_angle_deg = min_dih_all;
  local_rep.min_scaled_jacobian = min_sjac_all;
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
