#include <openmold/cad/surface_mesh.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace openmold::cad {

namespace {

constexpr Real kEps = 1e-12;

struct UndirectedEdge {
  Index a{0};
  Index b{0};

  UndirectedEdge(Index u, Index v) : a(std::min(u, v)), b(std::max(u, v)) {}
  bool operator==(const UndirectedEdge& o) const noexcept { return a == o.a && b == o.b; }
};

struct UndirectedEdgeHash {
  size_t operator()(const UndirectedEdge& e) const noexcept {
    return (static_cast<size_t>(e.a) * 73856093ULL) ^ (static_cast<size_t>(e.b) * 19349663ULL);
  }
};

struct TriKey {
  std::array<Index, 3> v{0, 0, 0};
  bool operator==(const TriKey& o) const noexcept { return v == o.v; }
};

struct TriKeyHash {
  size_t operator()(const TriKey& k) const noexcept {
    size_t h = 1469598103934665603ULL;
    for (Index id : k.v) {
      h ^= static_cast<size_t>(id) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

struct GridKey {
  int64_t ix{0}, iy{0}, iz{0};
  bool operator==(const GridKey& o) const noexcept {
    return ix == o.ix && iy == o.iy && iz == o.iz;
  }
};

struct GridKeyHash {
  size_t operator()(const GridKey& k) const noexcept {
    size_t h = static_cast<size_t>(k.ix) * 73856093ULL;
    h ^= static_cast<size_t>(k.iy) * 19349663ULL;
    h ^= static_cast<size_t>(k.iz) * 83492791ULL;
    return h;
  }
};

class DisjointSet {
 public:
  explicit DisjointSet(size_t n) : parent_(n) {
    std::iota(parent_.begin(), parent_.end(), static_cast<Index>(0));
  }

  Index find(Index x) {
    while (parent_[x] != x) {
      parent_[x] = parent_[parent_[x]];
      x = parent_[x];
    }
    return x;
  }

  void unite(Index a, Index b) {
    a = find(a);
    b = find(b);
    if (a != b) {
      if (a < b) {
        parent_[b] = a;
      } else {
        parent_[a] = b;
      }
    }
  }

 private:
  std::vector<Index> parent_;
};

bool ray_aabb_intersect(
    const BoundingBox& box,
    const Vec3& origin,
    const Vec3& inv_dir,
    Real t_min,
    Real t_max) noexcept {
  const Real tx1 = (box.min_pt.x - origin.x) * inv_dir.x;
  const Real tx2 = (box.max_pt.x - origin.x) * inv_dir.x;
  Real t0 = std::min(tx1, tx2);
  Real t1 = std::max(tx1, tx2);

  const Real ty1 = (box.min_pt.y - origin.y) * inv_dir.y;
  const Real ty2 = (box.max_pt.y - origin.y) * inv_dir.y;
  t0 = std::max(t0, std::min(ty1, ty2));
  t1 = std::min(t1, std::max(ty1, ty2));

  const Real tz1 = (box.min_pt.z - origin.z) * inv_dir.z;
  const Real tz2 = (box.max_pt.z - origin.z) * inv_dir.z;
  t0 = std::max(t0, std::min(tz1, tz2));
  t1 = std::min(t1, std::max(tz1, tz2));

  return t1 >= std::max(t0, t_min) && t0 <= t_max;
}

bool ray_triangle_mt(
    const Vec3& origin,
    const Vec3& dir,
    const Vec3& v0,
    const Vec3& v1,
    const Vec3& v2,
    Real t_min,
    Real t_max,
    Real& t_out,
    Real& u_out,
    Real& v_out) noexcept {
  constexpr Real kBaryEps = 1e-9;
  const Vec3 e1 = v1 - v0;
  const Vec3 e2 = v2 - v0;
  const Vec3 pvec = cross(dir, e2);
  const Real det = dot(e1, pvec);
  if (std::abs(det) < 1e-18) return false;
  const Real inv_det = 1.0 / det;

  const Vec3 tvec = origin - v0;
  const Real u = dot(tvec, pvec) * inv_det;
  if (u < -kBaryEps || u > 1.0 + kBaryEps) return false;

  const Vec3 qvec = cross(tvec, e1);
  const Real v = dot(dir, qvec) * inv_det;
  if (v < -kBaryEps || u + v > 1.0 + kBaryEps) return false;

  const Real t = dot(e2, qvec) * inv_det;
  if (t < t_min || t > t_max) return false;

  t_out = t;
  u_out = u;
  v_out = v;
  return true;
}

std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string sanitize_usd_identifier(const std::string& name) {
  if (name.empty()) return "tag_0";
  std::string out;
  out.reserve(name.size() + 1);
  if (!std::isalpha(static_cast<unsigned char>(name[0])) && name[0] != '_') {
    out.push_back('_');
  }
  for (char c : name) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out;
}

bool is_binary_stl(const std::string& filepath) {
  std::ifstream in(filepath, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Failed to open STL file: " + filepath);
  }
  const std::streamsize file_size = in.tellg();
  if (file_size < 84) return false;

  in.seekg(80, std::ios::beg);
  uint32_t tri_count = 0;
  in.read(reinterpret_cast<char*>(&tri_count), sizeof(uint32_t));
  const std::streamsize expected_bin_size =
      84 + static_cast<std::streamsize>(tri_count) * 50;
  if (file_size == expected_bin_size) {
    // Double-check if the header is purely ASCII "solid ... facet normal"
    in.seekg(0, std::ios::beg);
    std::string probe(std::min<std::streamsize>(file_size, 256), '\0');
    in.read(probe.data(), static_cast<std::streamsize>(probe.size()));
    if (probe.find("solid") == 0 && probe.find("facet") != std::string::npos &&
        probe.find("vertex") != std::string::npos) {
      return false;
    }
    return true;
  }
  return false;
}

// Parse numbers inside the first [...] block following a keyword in USDA content.
std::string extract_bracket_block(const std::string& content, size_t start_pos, size_t* end_pos_out = nullptr) {
  const size_t open = content.find('[', start_pos);
  if (open == std::string::npos) return {};
  int depth = 0;
  for (size_t i = open; i < content.size(); ++i) {
    if (content[i] == '[') ++depth;
    else if (content[i] == ']') {
      --depth;
      if (depth == 0) {
        if (end_pos_out) *end_pos_out = i + 1;
        return content.substr(open + 1, i - open - 1);
      }
    }
  }
  return {};
}

std::vector<int64_t> parse_int_list(const std::string& block) {
  std::vector<int64_t> vals;
  const char* p = block.c_str();
  char* end = nullptr;
  while (*p) {
    while (*p && !(std::isdigit(static_cast<unsigned char>(*p)) || *p == '-' || *p == '+')) {
      ++p;
    }
    if (!*p) break;
    long long v = std::strtoll(p, &end, 10);
    if (end == p) {
      ++p;
      continue;
    }
    vals.push_back(static_cast<int64_t>(v));
    p = end;
  }
  return vals;
}

std::vector<Vec3> parse_vec3_list(const std::string& block) {
  std::vector<Vec3> pts;
  const char* p = block.c_str();
  char* end = nullptr;
  std::vector<Real> nums;
  while (*p) {
    while (*p && !(std::isdigit(static_cast<unsigned char>(*p)) || *p == '-' || *p == '+' || *p == '.')) {
      ++p;
    }
    if (!*p) break;
    double v = std::strtod(p, &end);
    if (end == p) {
      ++p;
      continue;
    }
    nums.push_back(static_cast<Real>(v));
    p = end;
  }
  const size_t n = nums.size() / 3;
  pts.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    pts.emplace_back(nums[3 * i], nums[3 * i + 1], nums[3 * i + 2]);
  }
  return pts;
}

}  // namespace

SurfaceMesh::SurfaceMesh() {
  tag_names_.push_back("wall");
}

Index SurfaceMesh::add_vertex(const Vec3& p) {
  bvh_dirty_ = true;
  const Index id = static_cast<Index>(vertices_.size());
  vertices_.push_back(p);
  return id;
}

Index SurfaceMesh::add_triangle(Index v0, Index v1, Index v2, int32_t face_tag) {
  bvh_dirty_ = true;
  if (face_tag >= static_cast<int32_t>(tag_names_.size())) {
    while (static_cast<int32_t>(tag_names_.size()) <= face_tag) {
      tag_names_.push_back("patch_" + std::to_string(tag_names_.size()));
    }
  }
  const Index id = static_cast<Index>(triangles_.size());
  triangles_.push_back(SurfaceTriangle{v0, v1, v2, face_tag});
  return id;
}

int32_t SurfaceMesh::register_tag(const std::string& name) {
  for (size_t i = 0; i < tag_names_.size(); ++i) {
    if (tag_names_[i] == name) return static_cast<int32_t>(i);
  }
  const int32_t id = static_cast<int32_t>(tag_names_.size());
  tag_names_.push_back(name);
  return id;
}

int32_t SurfaceMesh::tag_id(const std::string& name) const {
  for (size_t i = 0; i < tag_names_.size(); ++i) {
    if (tag_names_[i] == name) return static_cast<int32_t>(i);
  }
  return -1;
}

std::string SurfaceMesh::tag_name(int32_t id) const {
  if (id >= 0 && id < static_cast<int32_t>(tag_names_.size())) {
    return tag_names_[id];
  }
  return "patch_" + std::to_string(id);
}

void SurfaceMesh::set_triangle_tag(Index tri_idx, int32_t face_tag) {
  if (tri_idx < 0 || tri_idx >= num_triangles()) {
    throw std::out_of_range("SurfaceMesh::set_triangle_tag index out of range");
  }
  if (face_tag >= static_cast<int32_t>(tag_names_.size())) {
    while (static_cast<int32_t>(tag_names_.size()) <= face_tag) {
      tag_names_.push_back("patch_" + std::to_string(tag_names_.size()));
    }
  }
  triangles_[tri_idx].face_tag = face_tag;
}

void SurfaceMesh::tag_triangles_by_box(const BoundingBox& box, int32_t face_tag) {
  for (Index i = 0; i < num_triangles(); ++i) {
    if (box.contains(triangle_centroid(i))) {
      triangles_[i].face_tag = face_tag;
    }
  }
}

void SurfaceMesh::tag_triangles_by_normal(const Vec3& dir, Real min_dot, int32_t face_tag) {
  const Real d_len = norm(dir);
  if (d_len < kEps) return;
  const Vec3 unit_dir = dir / d_len;
  for (Index i = 0; i < num_triangles(); ++i) {
    if (dot(triangle_normal(i), unit_dir) >= min_dot) {
      triangles_[i].face_tag = face_tag;
    }
  }
}

Vec3 SurfaceMesh::triangle_normal(Index tri_idx) const {
  const auto& t = triangles_[tri_idx];
  const Vec3 c = cross(vertices_[t.v1] - vertices_[t.v0], vertices_[t.v2] - vertices_[t.v0]);
  const Real len = norm(c);
  return (len > 1e-30) ? (c / len) : Vec3{0.0, 0.0, 0.0};
}

Real SurfaceMesh::triangle_area(Index tri_idx) const {
  const auto& t = triangles_[tri_idx];
  return 0.5 * norm(cross(vertices_[t.v1] - vertices_[t.v0], vertices_[t.v2] - vertices_[t.v0]));
}

Vec3 SurfaceMesh::triangle_centroid(Index tri_idx) const {
  const auto& t = triangles_[tri_idx];
  return (vertices_[t.v0] + vertices_[t.v1] + vertices_[t.v2]) / 3.0;
}

BoundingBox SurfaceMesh::bounding_box() const {
  BoundingBox box;
  for (const auto& p : vertices_) box.expand(p);
  return box;
}

Real SurfaceMesh::surface_area() const {
  Real sum = 0.0;
  for (Index i = 0; i < num_triangles(); ++i) {
    sum += triangle_area(i);
  }
  return sum;
}

Real SurfaceMesh::signed_volume() const {
  Real vol6 = 0.0;
  for (const auto& t : triangles_) {
    vol6 += dot(vertices_[t.v0], cross(vertices_[t.v1], vertices_[t.v2]));
  }
  return vol6 / 6.0;
}

HealingReport SurfaceMesh::inspect_topology() const {
  HealingReport rep;
  rep.initial_vertices = num_vertices();
  rep.final_vertices = num_vertices();
  rep.initial_triangles = num_triangles();
  rep.final_triangles = num_triangles();
  rep.signed_volume = signed_volume();

  struct EdgeStats {
    int count{0};
    int dir_balance{0};  // +1 for (a->b), -1 for (b->a)
  };
  std::unordered_map<UndirectedEdge, EdgeStats, UndirectedEdgeHash> edges;
  edges.reserve(static_cast<size_t>(num_triangles()) * 2);

  for (const auto& t : triangles_) {
    const std::array<std::pair<Index, Index>, 3> tri_edges = {{
        {t.v0, t.v1},
        {t.v1, t.v2},
        {t.v2, t.v0},
    }};
    for (const auto& [u, v] : tri_edges) {
      UndirectedEdge ue(u, v);
      auto& st = edges[ue];
      st.count += 1;
      st.dir_balance += (u < v) ? 1 : -1;
    }
  }

  bool all_oriented = true;
  for (const auto& [ue, st] : edges) {
    if (st.count == 1) {
      ++rep.open_boundary_edges;
    } else if (st.count > 2) {
      ++rep.non_manifold_edges;
    } else if (st.count == 2 && st.dir_balance != 0) {
      all_oriented = false;
    }
  }

  rep.is_manifold = (num_triangles() > 0 && rep.non_manifold_edges == 0);
  rep.is_watertight =
      (rep.is_manifold && rep.open_boundary_edges == 0 && all_oriented);
  return rep;
}

bool SurfaceMesh::is_watertight() const {
  return inspect_topology().is_watertight;
}

void SurfaceMesh::flip_normals() {
  for (auto& t : triangles_) {
    std::swap(t.v1, t.v2);
  }
  bvh_dirty_ = true;
}

HealingReport SurfaceMesh::heal(Real weld_tolerance) {
  HealingReport rep;
  rep.initial_vertices = num_vertices();
  rep.initial_triangles = num_triangles();
  if (vertices_.empty() || triangles_.empty()) {
    return rep;
  }

  // 1. Spatial-grid + Disjoint-Set vertex welding within weld_tolerance.
  const Real tol = std::max(weld_tolerance, 1e-14);
  const Real inv_cell = 1.0 / tol;
  const Index n_verts = num_vertices();
  DisjointSet dsu(static_cast<size_t>(n_verts));

  std::unordered_map<GridKey, std::vector<Index>, GridKeyHash> grid;
  grid.reserve(static_cast<size_t>(n_verts) * 2);

  for (Index i = 0; i < n_verts; ++i) {
    const Vec3& p = vertices_[i];
    const int64_t ix = static_cast<int64_t>(std::floor(p.x * inv_cell));
    const int64_t iy = static_cast<int64_t>(std::floor(p.y * inv_cell));
    const int64_t iz = static_cast<int64_t>(std::floor(p.z * inv_cell));
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dz = -1; dz <= 1; ++dz) {
          auto it = grid.find(GridKey{ix + dx, iy + dy, iz + dz});
          if (it == grid.end()) continue;
          for (Index j : it->second) {
            if (norm2(vertices_[j] - p) <= tol * tol) {
              dsu.unite(i, j);
            }
          }
        }
      }
    }
    grid[GridKey{ix, iy, iz}].push_back(i);
  }

  // Map DSU roots to welded vertex centroids.
  std::vector<Index> root_to_new(static_cast<size_t>(n_verts), -1);
  std::vector<Vec3> acc_pos;
  std::vector<Index> acc_cnt;
  for (Index i = 0; i < n_verts; ++i) {
    const Index r = dsu.find(i);
    if (root_to_new[r] < 0) {
      root_to_new[r] = static_cast<Index>(acc_pos.size());
      acc_pos.push_back(vertices_[i]);
      acc_cnt.push_back(1);
    } else {
      const Index nid = root_to_new[r];
      acc_pos[nid] += vertices_[i];
      acc_cnt[nid] += 1;
    }
  }
  std::vector<Vec3> welded_verts(acc_pos.size());
  for (size_t i = 0; i < acc_pos.size(); ++i) {
    welded_verts[i] = acc_pos[i] / static_cast<Real>(acc_cnt[i]);
  }
  rep.welded_vertices = n_verts - static_cast<Index>(welded_verts.size());

  // 2. Remap triangles, remove degenerate & duplicate triangles.
  std::vector<SurfaceTriangle> clean_tris;
  clean_tris.reserve(triangles_.size());
  std::unordered_map<TriKey, Index, TriKeyHash> seen_tris;
  seen_tris.reserve(triangles_.size() * 2);

  for (const auto& t : triangles_) {
    const Index v0 = root_to_new[dsu.find(t.v0)];
    const Index v1 = root_to_new[dsu.find(t.v1)];
    const Index v2 = root_to_new[dsu.find(t.v2)];
    if (v0 == v1 || v1 == v2 || v2 == v0) {
      ++rep.removed_degenerate_triangles;
      continue;
    }
    const Real area2 = norm(cross(welded_verts[v1] - welded_verts[v0],
                                  welded_verts[v2] - welded_verts[v0]));
    if (area2 <= 1e-24) {
      ++rep.removed_degenerate_triangles;
      continue;
    }
    TriKey key{{v0, v1, v2}};
    std::sort(key.v.begin(), key.v.end());
    if (seen_tris.find(key) != seen_tris.end()) {
      ++rep.removed_degenerate_triangles;
      continue;
    }
    seen_tris.emplace(key, static_cast<Index>(clean_tris.size()));
    clean_tris.push_back(SurfaceTriangle{v0, v1, v2, t.face_tag});
  }

  // 3. Compact unused vertices.
  std::vector<Index> used_remap(welded_verts.size(), -1);
  std::vector<Vec3> final_verts;
  final_verts.reserve(welded_verts.size());
  for (auto& t : clean_tris) {
    for (Index* vp : {&t.v0, &t.v1, &t.v2}) {
      if (used_remap[*vp] < 0) {
        used_remap[*vp] = static_cast<Index>(final_verts.size());
        final_verts.push_back(welded_verts[*vp]);
      }
      *vp = used_remap[*vp];
    }
  }

  vertices_ = std::move(final_verts);
  triangles_ = std::move(clean_tris);
  bvh_dirty_ = true;

  // 4. Consistent normal orientation via BFS over manifold edges + shell outward check.
  const Index n_tris = num_triangles();
  struct EdgeIncidence {
    Index tri{-1};
    bool forward{true};  // true if edge traversed min->max in triangle
  };
  std::unordered_map<UndirectedEdge, std::vector<EdgeIncidence>, UndirectedEdgeHash> edge_to_tris;
  edge_to_tris.reserve(static_cast<size_t>(n_tris) * 2);

  for (Index ti = 0; ti < n_tris; ++ti) {
    const auto& t = triangles_[ti];
    const std::array<std::pair<Index, Index>, 3> es = {{{t.v0, t.v1}, {t.v1, t.v2}, {t.v2, t.v0}}};
    for (const auto& [u, v] : es) {
      edge_to_tris[UndirectedEdge(u, v)].push_back(EdgeIncidence{ti, u < v});
    }
  }

  std::vector<int8_t> visited(static_cast<size_t>(n_tris), 0);
  std::vector<int8_t> flipped(static_cast<size_t>(n_tris), 0);
  std::vector<std::vector<Index>> components;

  for (Index start = 0; start < n_tris; ++start) {
    if (visited[start]) continue;
    std::vector<Index> comp;
    std::queue<Index> q;
    visited[start] = 1;
    q.push(start);

    while (!q.empty()) {
      const Index cur = q.front();
      q.pop();
      comp.push_back(cur);

      const auto& t = triangles_[cur];
      const std::array<std::pair<Index, Index>, 3> es = {{{t.v0, t.v1}, {t.v1, t.v2}, {t.v2, t.v0}}};
      for (const auto& [u, v] : es) {
        const auto& inc = edge_to_tris[UndirectedEdge(u, v)];
        if (inc.size() != 2) continue;
        // Find our current directed orientation (accounting for whether cur was flipped)
        const bool cur_fwd = (u < v);
        for (const auto& nbr_inc : inc) {
          if (nbr_inc.tri == cur) continue;
          if (visited[nbr_inc.tri]) continue;
          visited[nbr_inc.tri] = 1;
          // Adjacent triangles must traverse shared edge in OPPOSITE directions.
          const bool nbr_fwd = nbr_inc.forward;
          if (nbr_fwd == cur_fwd) {
            std::swap(triangles_[nbr_inc.tri].v1, triangles_[nbr_inc.tri].v2);
            flipped[nbr_inc.tri] = 1;
            ++rep.flipped_triangles;
          }
          q.push(nbr_inc.tri);
        }
      }
    }
    components.push_back(std::move(comp));
  }

  // Enforce outward orientation on closed shells (accounting for nested cavities).
  // First compute each component's signed volume and bounding box.
  std::vector<Real> comp_vol(components.size(), 0.0);
  std::vector<BoundingBox> comp_bbox(components.size());
  for (size_t ci = 0; ci < components.size(); ++ci) {
    Real v6 = 0.0;
    for (Index ti : components[ci]) {
      const auto& t = triangles_[ti];
      v6 += dot(vertices_[t.v0], cross(vertices_[t.v1], vertices_[t.v2]));
      comp_bbox[ci].expand(vertices_[t.v0]);
      comp_bbox[ci].expand(vertices_[t.v1]);
      comp_bbox[ci].expand(vertices_[t.v2]);
    }
    comp_vol[ci] = v6 / 6.0;
  }

  // Determine nesting depth of each component inside larger components via ray-parity.
  for (size_t ci = 0; ci < components.size(); ++ci) {
    int nesting = 0;
    const Vec3 sample = triangle_centroid(components[ci][0]);
    const Vec3 ray_dir{0.73104, 0.51231, 0.45089};  // irrational-like ray avoiding edges
    for (size_t cj = 0; cj < components.size(); ++cj) {
      if (ci == cj) continue;
      if (!comp_bbox[cj].contains(sample, 1e-9)) continue;
      if (std::abs(comp_vol[cj]) <= std::abs(comp_vol[ci])) continue;
      int hits = 0;
      for (Index ti : components[cj]) {
        const auto& t = triangles_[ti];
        Real hit_t = 0.0, u = 0.0, v = 0.0;
        if (ray_triangle_mt(sample, ray_dir, vertices_[t.v0], vertices_[t.v1], vertices_[t.v2],
                            1e-12, std::numeric_limits<Real>::max(), hit_t, u, v)) {
          ++hits;
        }
      }
      if (hits % 2 == 1) ++nesting;
    }
    const bool should_be_positive = (nesting % 2 == 0);
    const bool is_positive = (comp_vol[ci] >= 0.0);
    if (should_be_positive != is_positive) {
      for (Index ti : components[ci]) {
        std::swap(triangles_[ti].v1, triangles_[ti].v2);
        flipped[ti] = static_cast<int8_t>(1 - flipped[ti]);
      }
      comp_vol[ci] = -comp_vol[ci];
    }
  }

  rep.flipped_triangles = 0;
  for (int8_t f : flipped) rep.flipped_triangles += f;

  bvh_dirty_ = true;
  auto topo = inspect_topology();
  rep.final_vertices = num_vertices();
  rep.final_triangles = num_triangles();
  rep.open_boundary_edges = topo.open_boundary_edges;
  rep.non_manifold_edges = topo.non_manifold_edges;
  rep.is_manifold = topo.is_manifold;
  rep.is_watertight = topo.is_watertight;
  rep.signed_volume = topo.signed_volume;
  return rep;
}

// --- BVH Construction & Traversal ---

void SurfaceMesh::build_bvh() const {
  bvh_nodes_.clear();
  bvh_tri_indices_.resize(triangles_.size());
  std::iota(bvh_tri_indices_.begin(), bvh_tri_indices_.end(), static_cast<Index>(0));
  if (!triangles_.empty()) {
    bvh_nodes_.reserve(triangles_.size() * 2);
    build_bvh_recursive(0, num_triangles());
  }
  bvh_dirty_ = false;
}

Index SurfaceMesh::build_bvh_recursive(Index start, Index count) const {
  const Index node_idx = static_cast<Index>(bvh_nodes_.size());
  bvh_nodes_.push_back(BVHNode{});

  BoundingBox bounds;
  BoundingBox cent_bounds;
  for (Index i = 0; i < count; ++i) {
    const Index ti = bvh_tri_indices_[start + i];
    const auto& t = triangles_[ti];
    bounds.expand(vertices_[t.v0]);
    bounds.expand(vertices_[t.v1]);
    bounds.expand(vertices_[t.v2]);
    cent_bounds.expand((vertices_[t.v0] + vertices_[t.v1] + vertices_[t.v2]) / 3.0);
  }
  bvh_nodes_[node_idx].bbox = bounds;

  constexpr Index kMaxLeafTris = 4;
  if (count <= kMaxLeafTris) {
    bvh_nodes_[node_idx].first_tri = start;
    bvh_nodes_[node_idx].tri_count = count;
    return node_idx;
  }

  const Vec3 ext = cent_bounds.extent();
  int axis = 0;
  if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
  else if (ext.z > ext.x && ext.z >= ext.y) axis = 2;

  const Index mid = start + count / 2;
  std::nth_element(
      bvh_tri_indices_.begin() + start,
      bvh_tri_indices_.begin() + mid,
      bvh_tri_indices_.begin() + start + count,
      [&](Index a, Index b) {
        const Vec3 ca = triangle_centroid(a);
        const Vec3 cb = triangle_centroid(b);
        if (axis == 0) return ca.x < cb.x;
        if (axis == 1) return ca.y < cb.y;
        return ca.z < cb.z;
      });

  const Index left_idx = build_bvh_recursive(start, mid - start);
  const Index right_idx = build_bvh_recursive(mid, start + count - mid);
  bvh_nodes_[node_idx].left = left_idx;
  bvh_nodes_[node_idx].right = right_idx;
  return node_idx;
}

bool SurfaceMesh::intersect_ray(
    const Vec3& origin,
    const Vec3& dir,
    Real t_min,
    Real t_max,
    RayHit& hit,
    Index ignore_tri) const {
  if (triangles_.empty()) return false;
  if (bvh_dirty_) build_bvh();
  if (bvh_nodes_.empty()) return false;

  const Vec3 inv_dir{
      (std::abs(dir.x) > 1e-30) ? (1.0 / dir.x) : std::copysign(1e30, dir.x),
      (std::abs(dir.y) > 1e-30) ? (1.0 / dir.y) : std::copysign(1e30, dir.y),
      (std::abs(dir.z) > 1e-30) ? (1.0 / dir.z) : std::copysign(1e30, dir.z),
  };

  bool found = false;
  Real best_t = t_max;
  Index stack[128];
  int sp = 0;
  stack[sp++] = 0;

  while (sp > 0) {
    const Index ni = stack[--sp];
    const BVHNode& node = bvh_nodes_[ni];
    if (!ray_aabb_intersect(node.bbox, origin, inv_dir, t_min, best_t)) {
      continue;
    }
    if (node.tri_count > 0) {
      for (Index i = 0; i < node.tri_count; ++i) {
        const Index ti = bvh_tri_indices_[node.first_tri + i];
        if (ti == ignore_tri) continue;
        const auto& t = triangles_[ti];
        Real th = 0.0, u = 0.0, v = 0.0;
        if (ray_triangle_mt(origin, dir, vertices_[t.v0], vertices_[t.v1], vertices_[t.v2],
                            t_min, best_t, th, u, v)) {
          best_t = th;
          found = true;
          hit.t = th;
          hit.triangle_index = ti;
          hit.u = u;
          hit.v = v;
        }
      }
    } else {
      if (node.left >= 0) stack[sp++] = node.left;
      if (node.right >= 0) stack[sp++] = node.right;
    }
  }

  if (found) {
    hit.point = origin + best_t * dir;
    hit.normal = triangle_normal(hit.triangle_index);
  }
  return found;
}

bool SurfaceMesh::point_inside(const Vec3& p) const {
  if (triangles_.empty()) return false;
  if (bvh_dirty_) build_bvh();
  if (!bvh_nodes_[0].bbox.contains(p, 1e-12)) return false;

  // Cast 3 non-axis-aligned rays and use majority parity to handle rare edge/vertex grazes.
  const std::array<Vec3, 3> dirs = {{
      Vec3{0.731043, 0.512317, 0.450891},
      Vec3{-0.418271, 0.809123, 0.412761},
      Vec3{0.289134, -0.371842, 0.882119},
  }};
  int inside_votes = 0;
  for (Vec3 d : dirs) {
    d = d / norm(d);
    const Vec3 inv_dir{1.0 / d.x, 1.0 / d.y, 1.0 / d.z};
    int hits = 0;
    Index stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
      const BVHNode& node = bvh_nodes_[stack[--sp]];
      if (!ray_aabb_intersect(node.bbox, p, inv_dir, 1e-12, 1e30)) continue;
      if (node.tri_count > 0) {
        for (Index i = 0; i < node.tri_count; ++i) {
          const Index ti = bvh_tri_indices_[node.first_tri + i];
          const auto& t = triangles_[ti];
          Real th = 0.0, u = 0.0, v = 0.0;
          if (ray_triangle_mt(p, d, vertices_[t.v0], vertices_[t.v1], vertices_[t.v2],
                              1e-12, 1e30, th, u, v)) {
            ++hits;
          }
        }
      } else {
        if (node.left >= 0) stack[sp++] = node.left;
        if (node.right >= 0) stack[sp++] = node.right;
      }
    }
    if (hits % 2 == 1) ++inside_votes;
  }
  return inside_votes >= 2;
}

// --- BVH-Accelerated Opposing-Normal Wall-Thickness Estimator H(x) ---

Real SurfaceMesh::estimate_local_thickness_at(
    const Vec3& point,
    const Vec3& outward_normal,
    Index ignore_tri) const {
  if (triangles_.empty()) return 0.0;
  if (bvh_dirty_) build_bvh();

  const Real nlen = norm(outward_normal);
  if (nlen < kEps) return 0.0;
  const Vec3 n_out = outward_normal / nlen;
  const Vec3 dir = -n_out;

  const Real diag = std::max(bvh_nodes_[0].bbox.diagonal(), 1e-6);
  const Real eps = 1e-7 * diag;
  const Vec3 origin = point + eps * dir;

  // Find closest opposing-normal exit hit (dot(hit.normal, n_out) < -1e-3, i.e. dot(hit.normal, dir) > 1e-3).
  const Vec3 inv_dir{
      (std::abs(dir.x) > 1e-30) ? (1.0 / dir.x) : std::copysign(1e30, dir.x),
      (std::abs(dir.y) > 1e-30) ? (1.0 / dir.y) : std::copysign(1e30, dir.y),
      (std::abs(dir.z) > 1e-30) ? (1.0 / dir.z) : std::copysign(1e30, dir.z),
  };

  Real best_opposing_t = std::numeric_limits<Real>::max();
  Real best_any_t = std::numeric_limits<Real>::max();
  Index stack[128];
  int sp = 0;
  stack[sp++] = 0;

  while (sp > 0) {
    const BVHNode& node = bvh_nodes_[stack[--sp]];
    if (!ray_aabb_intersect(node.bbox, origin, inv_dir, 0.0, best_opposing_t)) {
      continue;
    }
    if (node.tri_count > 0) {
      for (Index i = 0; i < node.tri_count; ++i) {
        const Index ti = bvh_tri_indices_[node.first_tri + i];
        if (ti == ignore_tri) continue;
        const auto& t = triangles_[ti];
        Real th = 0.0, u = 0.0, v = 0.0;
        if (ray_triangle_mt(origin, dir, vertices_[t.v0], vertices_[t.v1], vertices_[t.v2],
                            0.0, best_opposing_t, th, u, v)) {
          if (th < best_any_t) best_any_t = th;
          const Vec3 hn = triangle_normal(ti);
          if (dot(hn, n_out) < -1e-3) {
            best_opposing_t = th;
          }
        }
      }
    } else {
      if (node.left >= 0) stack[sp++] = node.left;
      if (node.right >= 0) stack[sp++] = node.right;
    }
  }

  if (best_opposing_t < std::numeric_limits<Real>::max()) {
    return best_opposing_t + eps;
  }
  if (best_any_t < std::numeric_limits<Real>::max()) {
    return best_any_t + eps;
  }
  return 0.0;
}

std::vector<Real> SurfaceMesh::estimate_wall_thickness_triangles() const {
  const Index n_tris = num_triangles();
  std::vector<Real> thickness(static_cast<size_t>(n_tris), 0.0);
  if (n_tris == 0) return thickness;
  if (bvh_dirty_) build_bvh();

  for (Index ti = 0; ti < n_tris; ++ti) {
    const auto& t = triangles_[ti];
    const Vec3 n_out = triangle_normal(ti);
    const Vec3 c = triangle_centroid(ti);
    Real h = estimate_local_thickness_at(c, n_out, ti);
    if (h <= 0.0) {
      // Fallback: sample 3 interior barycentric points in case centroid ray grazed a seam.
      const std::array<Vec3, 3> samples = {{
          0.6 * vertices_[t.v0] + 0.2 * vertices_[t.v1] + 0.2 * vertices_[t.v2],
          0.2 * vertices_[t.v0] + 0.6 * vertices_[t.v1] + 0.2 * vertices_[t.v2],
          0.2 * vertices_[t.v0] + 0.2 * vertices_[t.v1] + 0.6 * vertices_[t.v2],
      }};
      Real best = std::numeric_limits<Real>::max();
      for (const Vec3& sp : samples) {
        const Real hs = estimate_local_thickness_at(sp, n_out, ti);
        if (hs > 0.0 && hs < best) best = hs;
      }
      if (best < std::numeric_limits<Real>::max()) h = best;
    }
    thickness[ti] = h;
  }
  return thickness;
}

std::vector<Real> SurfaceMesh::estimate_wall_thickness_vertices() const {
  const auto tri_h = estimate_wall_thickness_triangles();
  const Index n_verts = num_vertices();
  std::vector<Real> vert_h(static_cast<size_t>(n_verts), std::numeric_limits<Real>::max());

  for (Index ti = 0; ti < num_triangles(); ++ti) {
    const Real h = tri_h[ti];
    if (h <= 0.0) continue;
    const auto& t = triangles_[ti];
    vert_h[t.v0] = std::min(vert_h[t.v0], h);
    vert_h[t.v1] = std::min(vert_h[t.v1], h);
    vert_h[t.v2] = std::min(vert_h[t.v2], h);
  }

  // Fallback for any isolated vertex without valid thickness.
  Real fallback_h = 0.0;
  for (Real h : tri_h) {
    if (h > 0.0) {
      fallback_h = (fallback_h == 0.0) ? h : std::min(fallback_h, h);
    }
  }
  for (Real& vh : vert_h) {
    if (vh == std::numeric_limits<Real>::max()) vh = fallback_h;
  }
  return vert_h;
}

// --- Native File I/O ---

void SurfaceMesh::write_stl_ascii(const std::string& filepath) const {
  std::ofstream out(filepath);
  if (!out) {
    throw std::runtime_error("Failed to open ASCII STL for writing: " + filepath);
  }
  out << std::setprecision(10);

  // Group triangles by face_tag into named multi-solid blocks so face tags round-trip cleanly!
  std::map<int32_t, std::vector<Index>> by_tag;
  for (Index ti = 0; ti < num_triangles(); ++ti) {
    by_tag[triangles_[ti].face_tag].push_back(ti);
  }

  for (const auto& [tag, tri_list] : by_tag) {
    const std::string sname = tag_name(tag);
    out << "solid " << sname << "\n";
    for (Index ti : tri_list) {
      const auto& t = triangles_[ti];
      const Vec3 n = triangle_normal(ti);
      out << "  facet normal " << n.x << " " << n.y << " " << n.z << "\n";
      out << "    outer loop\n";
      for (Index vid : {t.v0, t.v1, t.v2}) {
        const Vec3& p = vertices_[vid];
        out << "      vertex " << p.x << " " << p.y << " " << p.z << "\n";
      }
      out << "    endloop\n";
      out << "  endfacet\n";
    }
    out << "endsolid " << sname << "\n";
  }
}

void SurfaceMesh::write_stl_binary(const std::string& filepath) const {
  std::ofstream out(filepath, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open binary STL for writing: " + filepath);
  }

  char header[80];
  std::memset(header, 0, sizeof(header));
  const std::string hdr_str = "OpenMold Binary STL (Apache-2.0)";
  std::memcpy(header, hdr_str.data(), std::min(hdr_str.size(), sizeof(header)));
  out.write(header, 80);

  const uint32_t count = static_cast<uint32_t>(triangles_.size());
  out.write(reinterpret_cast<const char*>(&count), sizeof(uint32_t));

  for (Index ti = 0; ti < num_triangles(); ++ti) {
    const auto& t = triangles_[ti];
    const Vec3 n = triangle_normal(ti);
    const std::array<float, 12> data = {
        static_cast<float>(n.x),
        static_cast<float>(n.y),
        static_cast<float>(n.z),
        static_cast<float>(vertices_[t.v0].x),
        static_cast<float>(vertices_[t.v0].y),
        static_cast<float>(vertices_[t.v0].z),
        static_cast<float>(vertices_[t.v1].x),
        static_cast<float>(vertices_[t.v1].y),
        static_cast<float>(vertices_[t.v1].z),
        static_cast<float>(vertices_[t.v2].x),
        static_cast<float>(vertices_[t.v2].y),
        static_cast<float>(vertices_[t.v2].z),
    };
    out.write(reinterpret_cast<const char*>(data.data()), sizeof(data));
    const uint16_t attr = static_cast<uint16_t>(std::max<int32_t>(0, t.face_tag));
    out.write(reinterpret_cast<const char*>(&attr), sizeof(uint16_t));
  }
}

SurfaceMesh SurfaceMesh::read_stl(const std::string& filepath, Real weld_tolerance) {
  SurfaceMesh mesh;
  if (is_binary_stl(filepath)) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open binary STL: " + filepath);
    char header[80];
    in.read(header, 80);
    uint32_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(uint32_t));

    mesh.vertices_.reserve(static_cast<size_t>(count) * 3);
    mesh.triangles_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      float data[12];
      uint16_t attr = 0;
      in.read(reinterpret_cast<char*>(data), sizeof(data));
      in.read(reinterpret_cast<char*>(&attr), sizeof(uint16_t));
      if (!in) throw std::runtime_error("Unexpected EOF in binary STL: " + filepath);

      const Index v0 = mesh.add_vertex(Vec3{data[3], data[4], data[5]});
      const Index v1 = mesh.add_vertex(Vec3{data[6], data[7], data[8]});
      const Index v2 = mesh.add_vertex(Vec3{data[9], data[10], data[11]});
      mesh.add_triangle(v0, v1, v2, static_cast<int32_t>(attr));
    }
  } else {
    std::ifstream in(filepath);
    if (!in) throw std::runtime_error("Failed to open ASCII STL: " + filepath);

    int32_t current_tag = 0;
    std::array<Index, 3> tri_verts{};
    int vcount = 0;
    std::string line;
    while (std::getline(in, line)) {
      const std::string tline = trim(line);
      if (tline.empty()) continue;
      std::istringstream iss(tline);
      std::string kw;
      iss >> kw;
      if (kw == "solid") {
        std::string sname;
        std::getline(iss, sname);
        sname = trim(sname);
        if (!sname.empty()) {
          current_tag = mesh.register_tag(sname);
        }
      } else if (kw == "vertex") {
        Real x = 0.0, y = 0.0, z = 0.0;
        if (iss >> x >> y >> z) {
          tri_verts[vcount++] = mesh.add_vertex(Vec3{x, y, z});
          if (vcount == 3) {
            mesh.add_triangle(tri_verts[0], tri_verts[1], tri_verts[2], current_tag);
            vcount = 0;
          }
        }
      } else if (kw == "endloop" || kw == "endfacet") {
        vcount = 0;
      }
    }
  }

  if (weld_tolerance > 0.0 && mesh.num_triangles() > 0) {
    mesh.heal(weld_tolerance);
  }
  return mesh;
}

void SurfaceMesh::write_obj(const std::string& filepath) const {
  std::ofstream out(filepath);
  if (!out) {
    throw std::runtime_error("Failed to open OBJ for writing: " + filepath);
  }
  out << std::setprecision(10);
  out << "# OpenMold SurfaceMesh OBJ (Apache-2.0)\n";
  for (const auto& p : vertices_) {
    out << "v " << p.x << " " << p.y << " " << p.z << "\n";
  }

  std::map<int32_t, std::vector<Index>> by_tag;
  for (Index ti = 0; ti < num_triangles(); ++ti) {
    by_tag[triangles_[ti].face_tag].push_back(ti);
  }
  for (const auto& [tag, tri_list] : by_tag) {
    out << "g " << tag_name(tag) << "\n";
    for (Index ti : tri_list) {
      const auto& t = triangles_[ti];
      out << "f " << (t.v0 + 1) << " " << (t.v1 + 1) << " " << (t.v2 + 1) << "\n";
    }
  }
}

SurfaceMesh SurfaceMesh::read_obj(const std::string& filepath) {
  std::ifstream in(filepath);
  if (!in) {
    throw std::runtime_error("Failed to open OBJ file: " + filepath);
  }

  SurfaceMesh mesh;
  int32_t current_tag = 0;
  std::string line;
  while (std::getline(in, line)) {
    const std::string tline = trim(line);
    if (tline.empty() || tline[0] == '#') continue;
    std::istringstream iss(tline);
    std::string kw;
    iss >> kw;
    if (kw == "v") {
      Real x = 0.0, y = 0.0, z = 0.0;
      if (iss >> x >> y >> z) {
        mesh.add_vertex(Vec3{x, y, z});
      }
    } else if (kw == "g" || kw == "usemtl") {
      std::string gname;
      iss >> gname;
      if (!gname.empty()) {
        current_tag = mesh.register_tag(gname);
      }
    } else if (kw == "f") {
      std::vector<Index> poly;
      std::string tok;
      while (iss >> tok) {
        const size_t slash = tok.find('/');
        const std::string vstr = (slash == std::string::npos) ? tok : tok.substr(0, slash);
        if (vstr.empty()) continue;
        int64_t idx = std::stoll(vstr);
        if (idx < 0) {
          idx = mesh.num_vertices() + idx;
        } else {
          idx -= 1;
        }
        if (idx < 0 || idx >= mesh.num_vertices()) {
          throw std::runtime_error("OBJ face vertex index out of bounds in " + filepath);
        }
        poly.push_back(static_cast<Index>(idx));
      }
      for (size_t k = 1; k + 1 < poly.size(); ++k) {
        mesh.add_triangle(poly[0], poly[k], poly[k + 1], current_tag);
      }
    }
  }
  return mesh;
}

void SurfaceMesh::write_usda(const std::string& filepath, const std::string& prim_name) const {
  std::ofstream out(filepath);
  if (!out) {
    throw std::runtime_error("Failed to open USDA for writing: " + filepath);
  }
  const std::string safe_prim = sanitize_usd_identifier(prim_name);
  out << std::setprecision(10);
  out << "#usda 1.0\n";
  out << "(\n";
  out << "    defaultPrim = \"" << safe_prim << "\"\n";
  out << "    metersPerUnit = 1\n";
  out << "    upAxis = \"Z\"\n";
  out << ")\n\n";

  out << "def Mesh \"" << safe_prim << "\"\n";
  out << "{\n";
  out << "    uniform token orientation = \"rightHanded\"\n";
  out << "    uniform token subdivisionScheme = \"none\"\n";

  // faceVertexCounts
  out << "    int[] faceVertexCounts = [";
  for (Index ti = 0; ti < num_triangles(); ++ti) {
    if (ti > 0) out << ", ";
    out << "3";
  }
  out << "]\n";

  // faceVertexIndices
  out << "    int[] faceVertexIndices = [";
  for (Index ti = 0; ti < num_triangles(); ++ti) {
    if (ti > 0) out << ", ";
    const auto& t = triangles_[ti];
    out << t.v0 << ", " << t.v1 << ", " << t.v2;
  }
  out << "]\n";

  // points
  out << "    point3f[] points = [";
  for (Index vi = 0; vi < num_vertices(); ++vi) {
    if (vi > 0) out << ", ";
    const auto& p = vertices_[vi];
    out << "(" << p.x << ", " << p.y << ", " << p.z << ")";
  }
  out << "]\n";

  // Face-tag primvar & standard UsdGeomSubset per face tag for Omniverse / CAD interop.
  out << "    int[] primvars:openmold:faceTag = [";
  for (Index ti = 0; ti < num_triangles(); ++ti) {
    if (ti > 0) out << ", ";
    out << triangles_[ti].face_tag;
  }
  out << "] (\n";
  out << "        interpolation = \"uniform\"\n";
  out << "    )\n";

  std::map<int32_t, std::vector<Index>> by_tag;
  for (Index ti = 0; ti < num_triangles(); ++ti) {
    by_tag[triangles_[ti].face_tag].push_back(ti);
  }
  for (const auto& [tag, tri_list] : by_tag) {
    const std::string tname = tag_name(tag);
    const std::string subset_name = sanitize_usd_identifier(tname);
    out << "\n    def GeomSubset \"" << subset_name << "\"\n";
    out << "    {\n";
    out << "        uniform token elementType = \"face\"\n";
    out << "        uniform token familyName = \"openmoldFaceTags\"\n";
    out << "        string openmold:tagName = \"" << tname << "\"\n";
    out << "        int[] indices = [";
    for (size_t k = 0; k < tri_list.size(); ++k) {
      if (k > 0) out << ", ";
      out << tri_list[k];
    }
    out << "]\n";
    out << "    }\n";
  }

  out << "}\n";
}

SurfaceMesh SurfaceMesh::read_usda(const std::string& filepath) {
  std::ifstream in(filepath);
  if (!in) {
    throw std::runtime_error("Failed to open USDA file: " + filepath);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();

  const size_t counts_pos = content.find("faceVertexCounts");
  const size_t indices_pos = content.find("faceVertexIndices");
  const size_t points_pos = content.find("points");
  if (counts_pos == std::string::npos || indices_pos == std::string::npos ||
      points_pos == std::string::npos) {
    throw std::runtime_error("Invalid USDA UsdGeomMesh (missing required mesh attributes): " +
                             filepath);
  }

  const auto counts = parse_int_list(extract_bracket_block(content, counts_pos));
  const auto indices = parse_int_list(extract_bracket_block(content, indices_pos));
  const auto pts = parse_vec3_list(extract_bracket_block(content, points_pos));

  SurfaceMesh mesh;
  for (const auto& p : pts) mesh.add_vertex(p);

  // Track mapping from original USDA polygon face index -> generated triangle indices.
  std::vector<std::vector<Index>> face_to_tris(counts.size());
  size_t cursor = 0;
  for (size_t fi = 0; fi < counts.size(); ++fi) {
    const size_t n = static_cast<size_t>(counts[fi]);
    if (cursor + n > indices.size() || n < 3) {
      throw std::runtime_error("Malformed faceVertexCounts/Indices in USDA: " + filepath);
    }
    const Index v0 = static_cast<Index>(indices[cursor]);
    for (size_t k = 1; k + 1 < n; ++k) {
      const Index v1 = static_cast<Index>(indices[cursor + k]);
      const Index v2 = static_cast<Index>(indices[cursor + k + 1]);
      const Index ti = mesh.add_triangle(v0, v1, v2, 0);
      face_to_tris[fi].push_back(ti);
    }
    cursor += n;
  }

  // First check primvars:openmold:faceTag if present.
  const size_t ptag_pos = content.find("primvars:openmold:faceTag");
  if (ptag_pos != std::string::npos) {
    const auto ptags = parse_int_list(extract_bracket_block(content, ptag_pos));
    for (size_t fi = 0; fi < std::min(ptags.size(), face_to_tris.size()); ++fi) {
      for (Index ti : face_to_tris[fi]) {
        mesh.set_triangle_tag(ti, static_cast<int32_t>(ptags[fi]));
      }
    }
  }

  // Parse GeomSubset blocks for exact named face tags.
  size_t search_pos = 0;
  while (true) {
    const size_t sub_pos = content.find("def GeomSubset", search_pos);
    if (sub_pos == std::string::npos) break;
    const size_t q1 = content.find('"', sub_pos);
    const size_t q2 = (q1 != std::string::npos) ? content.find('"', q1 + 1) : std::string::npos;
    if (q1 == std::string::npos || q2 == std::string::npos) break;
    std::string subset_name = content.substr(q1 + 1, q2 - q1 - 1);

    const size_t brace_open = content.find('{', q2);
    const size_t brace_close = (brace_open != std::string::npos)
                                   ? content.find('}', brace_open)
                                   : std::string::npos;
    if (brace_open == std::string::npos || brace_close == std::string::npos) break;

    const std::string sub_body = content.substr(brace_open, brace_close - brace_open);
    // Prefer explicit openmold:tagName if present.
    const size_t tn_pos = sub_body.find("openmold:tagName");
    if (tn_pos != std::string::npos) {
      const size_t eq = sub_body.find('=', tn_pos);
      const size_t sq1 = (eq != std::string::npos) ? sub_body.find('"', eq) : std::string::npos;
      const size_t sq2 = (sq1 != std::string::npos) ? sub_body.find('"', sq1 + 1) : std::string::npos;
      if (sq1 != std::string::npos && sq2 != std::string::npos) {
        subset_name = sub_body.substr(sq1 + 1, sq2 - sq1 - 1);
      }
    }

    const size_t idx_pos = sub_body.find("indices");
    if (idx_pos != std::string::npos) {
      const auto face_ids = parse_int_list(extract_bracket_block(sub_body, idx_pos));
      const int32_t tid = mesh.register_tag(subset_name);
      for (int64_t fi : face_ids) {
        if (fi >= 0 && static_cast<size_t>(fi) < face_to_tris.size()) {
          for (Index ti : face_to_tris[static_cast<size_t>(fi)]) {
            mesh.set_triangle_tag(ti, tid);
          }
        }
      }
    }
    search_pos = brace_close + 1;
  }

  return mesh;
}

}  // namespace openmold::cad
