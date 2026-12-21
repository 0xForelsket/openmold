#include <openmold/mesh/mesh.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace openmold::mesh {

namespace {

struct FaceKey {
  std::array<Index, 4> v{-1, -1, -1, -1};
  uint8_t n{0};

  bool operator==(const FaceKey& o) const noexcept { return n == o.n && v == o.v; }
};

struct FaceKeyHash {
  size_t operator()(const FaceKey& k) const noexcept {
    size_t h = 1469598103934665603ULL;
    for (uint8_t i = 0; i < k.n; ++i) {
      h ^= static_cast<size_t>(k.v[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

FaceKey make_face_key(const std::vector<Index>& fnodes) {
  FaceKey key;
  key.n = static_cast<uint8_t>(fnodes.size());
  for (uint8_t i = 0; i < key.n; ++i) key.v[i] = fnodes[i];
  std::sort(key.v.begin(), key.v.begin() + key.n);
  return key;
}

// Local face definitions using VTK node ordering, oriented outward for positive-volume cells.
std::vector<std::vector<Index>> extract_cell_faces(CellType type, const Index* cn) {
  switch (type) {
    case CellType::Tet:
      // VTK_TETRA: (0,1,2) base CCW looking from 3; 3 is apex above base.
      return {
          {cn[0], cn[2], cn[1]},
          {cn[0], cn[1], cn[3]},
          {cn[1], cn[2], cn[3]},
          {cn[2], cn[0], cn[3]},
      };
    case CellType::Hex:
      // VTK_HEXAHEDRON: bottom 0-1-2-3 (CCW from +z), top 4-5-6-7.
      return {
          {cn[0], cn[3], cn[2], cn[1]},  // z-
          {cn[4], cn[5], cn[6], cn[7]},  // z+
          {cn[0], cn[1], cn[5], cn[4]},  // y-
          {cn[1], cn[2], cn[6], cn[5]},  // x+
          {cn[2], cn[3], cn[7], cn[6]},  // y+
          {cn[3], cn[0], cn[4], cn[7]},  // x-
      };
    case CellType::Prism:
      // VTK_WEDGE: bottom triangle (0,1,2), top triangle (3,4,5) in +z.
      return {
          {cn[0], cn[2], cn[1]},         // bottom
          {cn[3], cn[4], cn[5]},         // top
          {cn[0], cn[1], cn[4], cn[3]},  // side 0-1
          {cn[1], cn[2], cn[5], cn[4]},  // side 1-2
          {cn[2], cn[0], cn[3], cn[5]},  // side 2-0
      };
    case CellType::Pyramid:
      // VTK_PYRAMID: base quad (0,1,2,3), apex 4.
      return {
          {cn[0], cn[3], cn[2], cn[1]},
          {cn[0], cn[1], cn[4]},
          {cn[1], cn[2], cn[4]},
          {cn[2], cn[3], cn[4]},
          {cn[3], cn[0], cn[4]},
      };
  }
  throw std::runtime_error("Unsupported CellType in extract_cell_faces");
}

void compute_polygon_face_geometry(
    const std::vector<Index>& fnodes,
    const std::vector<Real>& nx,
    const std::vector<Real>& ny,
    const std::vector<Real>& nz,
    Vec3& centroid,
    Vec3& area_vec) {
  const size_t n = fnodes.size();
  Vec3 approx_c{0.0, 0.0, 0.0};
  for (size_t i = 0; i < n; ++i) {
    const Index id = fnodes[i];
    approx_c += Vec3{nx[id], ny[id], nz[id]};
  }
  approx_c = approx_c / static_cast<Real>(n);

  if (n == 3) {
    const Vec3 p0{nx[fnodes[0]], ny[fnodes[0]], nz[fnodes[0]]};
    const Vec3 p1{nx[fnodes[1]], ny[fnodes[1]], nz[fnodes[1]]};
    const Vec3 p2{nx[fnodes[2]], ny[fnodes[2]], nz[fnodes[2]]};
    area_vec = 0.5 * cross(p1 - p0, p2 - p0);
    centroid = approx_c;
    return;
  }

  // Exact area-weighted centroid and vector area via fan triangulation from approx_c.
  Vec3 sum_s{0.0, 0.0, 0.0};
  Vec3 weighted_c{0.0, 0.0, 0.0};
  Real sum_a = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const Index id0 = fnodes[i];
    const Index id1 = fnodes[(i + 1) % n];
    const Vec3 p0{nx[id0], ny[id0], nz[id0]};
    const Vec3 p1{nx[id1], ny[id1], nz[id1]};
    const Vec3 st = 0.5 * cross(p0 - approx_c, p1 - approx_c);
    const Real at = norm(st);
    const Vec3 ct = (approx_c + p0 + p1) / 3.0;
    sum_s += st;
    weighted_c += ct * at;
    sum_a += at;
  }
  area_vec = sum_s;
  centroid = (sum_a > 1e-30) ? (weighted_c / sum_a) : approx_c;
}

template <typename T>
View1D<T> copy_vec_to_device(const std::string& label, const std::vector<T>& src) {
  View1D<T> dev(label, src.size());
  auto h = Kokkos::create_mirror_view(dev);
  for (size_t i = 0; i < src.size(); ++i) h(i) = src[i];
  Kokkos::deep_copy(dev, h);
  return dev;
}

}  // namespace

void HybridMesh::set_nodes(std::vector<Real> x, std::vector<Real> y, std::vector<Real> z) {
  if (x.size() != y.size() || x.size() != z.size()) {
    throw std::invalid_argument("HybridMesh::set_nodes coordinate vector size mismatch");
  }
  h_node_x_ = std::move(x);
  h_node_y_ = std::move(y);
  h_node_z_ = std::move(z);
  num_nodes_ = static_cast<Index>(h_node_x_.size());
}

void HybridMesh::add_cell(CellType type, const std::vector<Index>& nodes) {
  h_cell_types_.push_back(static_cast<uint8_t>(type));
  h_cell_nodes_.insert(h_cell_nodes_.end(), nodes.begin(), nodes.end());
  h_cell_node_offsets_.push_back(static_cast<Offset>(h_cell_nodes_.size()));
  ++num_cells_;
}

void HybridMesh::add_beam(Index n0, Index n1, Real radius, int32_t region_id) {
  beams_.push_back(BeamSegment{n0, n1, radius, region_id});
}

int32_t HybridMesh::register_patch(const std::string& name) {
  for (const auto& p : patches_) {
    if (p.name == name) return p.id;
  }
  const int32_t id = static_cast<int32_t>(patches_.size());
  patches_.push_back(BoundaryPatch{name, id, {}});
  return id;
}

int32_t HybridMesh::patch_id(const std::string& name) const {
  for (const auto& p : patches_) {
    if (p.name == name) return p.id;
  }
  return -1;
}

void HybridMesh::finalize(PatchClassifier classifier, void* user_data) {
  if (num_cells_ == 0 || num_nodes_ == 0) {
    throw std::runtime_error("HybridMesh::finalize called on empty mesh");
  }

  struct RawFace {
    std::vector<Index> nodes;
    Index owner{-1};
    Index neighbor{-1};
    Vec3 centroid{};
    Vec3 area_vec{};
  };

  std::vector<RawFace> raw_faces;
  raw_faces.reserve(static_cast<size_t>(num_cells_) * 3);
  std::unordered_map<FaceKey, Index, FaceKeyHash> face_map;
  face_map.reserve(static_cast<size_t>(num_cells_) * 4);

  // Approximate cell centroids from vertex averages first to guarantee outward face orientation.
  std::vector<Vec3> approx_cell_c(num_cells_);
  for (Index c = 0; c < num_cells_; ++c) {
    const Offset b = h_cell_node_offsets_[c];
    const Offset e = h_cell_node_offsets_[c + 1];
    Vec3 acc{0.0, 0.0, 0.0};
    for (Offset k = b; k < e; ++k) {
      const Index nid = h_cell_nodes_[k];
      acc += Vec3{h_node_x_[nid], h_node_y_[nid], h_node_z_[nid]};
    }
    approx_cell_c[c] = acc / static_cast<Real>(e - b);
  }

  for (Index c = 0; c < num_cells_; ++c) {
    const auto type = static_cast<CellType>(h_cell_types_[c]);
    const Index* cn = h_cell_nodes_.data() + h_cell_node_offsets_[c];
    auto cfaces = extract_cell_faces(type, cn);
    for (auto& fn : cfaces) {
      const FaceKey key = make_face_key(fn);
      auto it = face_map.find(key);
      if (it == face_map.end()) {
        RawFace rf;
        rf.nodes = std::move(fn);
        rf.owner = c;
        rf.neighbor = -1;
        compute_polygon_face_geometry(
            rf.nodes, h_node_x_, h_node_y_, h_node_z_, rf.centroid, rf.area_vec);
        // Ensure face area vector points strictly outward from owner cell.
        if (dot(rf.area_vec, rf.centroid - approx_cell_c[c]) < 0.0) {
          rf.area_vec = -rf.area_vec;
          std::reverse(rf.nodes.begin(), rf.nodes.end());
        }
        const Index fid = static_cast<Index>(raw_faces.size());
        raw_faces.push_back(std::move(rf));
        face_map.emplace(key, fid);
      } else {
        raw_faces[it->second].neighbor = c;
      }
    }
  }

  // Partition faces: interior faces first [0, num_interior), then boundary faces [num_interior, num_faces).
  std::vector<RawFace> ordered_faces;
  ordered_faces.reserve(raw_faces.size());
  for (auto& rf : raw_faces) {
    if (rf.neighbor >= 0) ordered_faces.push_back(std::move(rf));
  }
  num_interior_faces_ = static_cast<Index>(ordered_faces.size());
  for (auto& rf : raw_faces) {
    if (rf.neighbor < 0) ordered_faces.push_back(std::move(rf));
  }
  num_faces_ = static_cast<Index>(ordered_faces.size());

  // Build cell-to-face gather adjacency.
  std::vector<std::vector<std::pair<Index, int8_t>>> cf_lists(num_cells_);
  for (Index f = 0; f < num_faces_; ++f) {
    const Index o = ordered_faces[f].owner;
    const Index n = ordered_faces[f].neighbor;
    cf_lists[o].push_back({f, int8_t{1}});
    if (n >= 0) {
      cf_lists[n].push_back({f, int8_t{-1}});
    }
  }

  h_cell_face_offsets_.assign(num_cells_ + 1, 0);
  h_cell_faces_.clear();
  h_cell_face_signs_.clear();
  for (Index c = 0; c < num_cells_; ++c) {
    for (const auto& [fid, sgn] : cf_lists[c]) {
      h_cell_faces_.push_back(fid);
      h_cell_face_signs_.push_back(sgn);
    }
    h_cell_face_offsets_[c + 1] = static_cast<Offset>(h_cell_faces_.size());
  }

  // Exact cell volumes & centroids via pyramid decomposition from approx_cell_c.
  h_cell_vol_.assign(num_cells_, 0.0);
  h_cell_cx_.assign(num_cells_, 0.0);
  h_cell_cy_.assign(num_cells_, 0.0);
  h_cell_cz_.assign(num_cells_, 0.0);

  for (Index c = 0; c < num_cells_; ++c) {
    const Vec3 p_ref = approx_cell_c[c];
    Real vol_sum = 0.0;
    Vec3 cent_sum{0.0, 0.0, 0.0};
    for (Offset k = h_cell_face_offsets_[c]; k < h_cell_face_offsets_[c + 1]; ++k) {
      const Index fid = h_cell_faces_[k];
      const Real sgn = static_cast<Real>(h_cell_face_signs_[k]);
      const Vec3 sf = ordered_faces[fid].area_vec * sgn;
      const Vec3 fc = ordered_faces[fid].centroid;
      const Real v_pyr = dot(fc - p_ref, sf) / 3.0;
      const Vec3 c_pyr = 0.75 * fc + 0.25 * p_ref;
      vol_sum += v_pyr;
      cent_sum += c_pyr * v_pyr;
    }
    if (vol_sum <= 0.0) {
      throw std::runtime_error(
          "HybridMesh::finalize detected non-positive cell volume at cell " + std::to_string(c));
    }
    h_cell_vol_[c] = vol_sum;
    const Vec3 exact_c = cent_sum / vol_sum;
    h_cell_cx_[c] = exact_c.x;
    h_cell_cy_[c] = exact_c.y;
    h_cell_cz_[c] = exact_c.z;
  }

  // Populate face geometric arrays and over-relaxed non-orthogonal decomposition.
  h_face_owner_.resize(num_faces_);
  h_face_neighbor_.resize(num_faces_);
  h_face_patch_.assign(num_faces_, -1);
  h_face_cx_.resize(num_faces_);
  h_face_cy_.resize(num_faces_);
  h_face_cz_.resize(num_faces_);
  h_face_sx_.resize(num_faces_);
  h_face_sy_.resize(num_faces_);
  h_face_sz_.resize(num_faces_);
  h_face_area_.resize(num_faces_);
  h_face_dx_.resize(num_faces_);
  h_face_dy_.resize(num_faces_);
  h_face_dz_.resize(num_faces_);
  h_face_dmag_.resize(num_faces_);
  h_face_kx_.resize(num_faces_);
  h_face_ky_.resize(num_faces_);
  h_face_kz_.resize(num_faces_);
  h_face_dist_.resize(num_faces_);
  h_face_weight_.resize(num_faces_);

  for (auto& p : patches_) p.faces.clear();

  for (Index f = 0; f < num_faces_; ++f) {
    const auto& rf = ordered_faces[f];
    h_face_owner_[f] = rf.owner;
    h_face_neighbor_[f] = rf.neighbor;
    h_face_cx_[f] = rf.centroid.x;
    h_face_cy_[f] = rf.centroid.y;
    h_face_cz_[f] = rf.centroid.z;
    h_face_sx_[f] = rf.area_vec.x;
    h_face_sy_[f] = rf.area_vec.y;
    h_face_sz_[f] = rf.area_vec.z;
    const Real area = norm(rf.area_vec);
    h_face_area_[f] = area;

    const Vec3 xp{h_cell_cx_[rf.owner], h_cell_cy_[rf.owner], h_cell_cz_[rf.owner]};
    Vec3 d_vec{};
    if (rf.neighbor >= 0) {
      const Vec3 xn{h_cell_cx_[rf.neighbor], h_cell_cy_[rf.neighbor], h_cell_cz_[rf.neighbor]};
      d_vec = xn - xp;
      const Real d_mag = norm(d_vec);
      h_face_dist_[f] = d_mag;
      const Vec3 n_hat = rf.area_vec / area;
      const Real dn = std::abs(dot(xn - rf.centroid, n_hat));
      const Real dp = std::abs(dot(rf.centroid - xp, n_hat));
      h_face_weight_[f] = (dn + dp > 1e-30) ? (dn / (dn + dp)) : 0.5;
    } else {
      d_vec = rf.centroid - xp;
      h_face_dist_[f] = norm(d_vec);
      h_face_weight_[f] = 1.0;
      if (classifier) {
        const Vec3 n_hat = rf.area_vec / area;
        const int32_t pid = classifier(rf.centroid, n_hat, user_data);
        h_face_patch_[f] = pid;
        if (pid >= 0 && pid < static_cast<int32_t>(patches_.size())) {
          patches_[pid].faces.push_back(f);
        }
      }
    }

    // Over-relaxed non-orthogonal decomposition: Delta_f = (|S_f|^2 / (S_f . d)) * d
    const Real s_dot_d = dot(rf.area_vec, d_vec);
    const Real safe_denom = (std::abs(s_dot_d) > 1e-30) ? s_dot_d : 1e-30;
    const Vec3 delta = ((area * area) / safe_denom) * d_vec;
    const Vec3 k_vec = rf.area_vec - delta;

    h_face_dx_[f] = delta.x;
    h_face_dy_[f] = delta.y;
    h_face_dz_[f] = delta.z;
    h_face_dmag_[f] = norm(delta);
    h_face_kx_[f] = k_vec.x;
    h_face_ky_[f] = k_vec.y;
    h_face_kz_[f] = k_vec.z;
  }

  sync_to_device();
}

void HybridMesh::sync_to_device() {
  node_x = copy_vec_to_device("node_x", h_node_x_);
  node_y = copy_vec_to_device("node_y", h_node_y_);
  node_z = copy_vec_to_device("node_z", h_node_z_);

  cell_type = copy_vec_to_device("cell_type", h_cell_types_);
  cell_node_offsets = copy_vec_to_device("cell_node_offsets", h_cell_node_offsets_);
  cell_nodes = copy_vec_to_device("cell_nodes", h_cell_nodes_);
  cell_vol = copy_vec_to_device("cell_vol", h_cell_vol_);
  cell_cx = copy_vec_to_device("cell_cx", h_cell_cx_);
  cell_cy = copy_vec_to_device("cell_cy", h_cell_cy_);
  cell_cz = copy_vec_to_device("cell_cz", h_cell_cz_);

  cell_face_offsets = copy_vec_to_device("cell_face_offsets", h_cell_face_offsets_);
  cell_faces = copy_vec_to_device("cell_faces", h_cell_faces_);
  cell_face_signs = copy_vec_to_device("cell_face_signs", h_cell_face_signs_);

  face_owner = copy_vec_to_device("face_owner", h_face_owner_);
  face_neighbor = copy_vec_to_device("face_neighbor", h_face_neighbor_);
  face_patch = copy_vec_to_device("face_patch", h_face_patch_);
  face_cx = copy_vec_to_device("face_cx", h_face_cx_);
  face_cy = copy_vec_to_device("face_cy", h_face_cy_);
  face_cz = copy_vec_to_device("face_cz", h_face_cz_);
  face_sx = copy_vec_to_device("face_sx", h_face_sx_);
  face_sy = copy_vec_to_device("face_sy", h_face_sy_);
  face_sz = copy_vec_to_device("face_sz", h_face_sz_);
  face_area = copy_vec_to_device("face_area", h_face_area_);
  face_delta_x = copy_vec_to_device("face_delta_x", h_face_dx_);
  face_delta_y = copy_vec_to_device("face_delta_y", h_face_dy_);
  face_delta_z = copy_vec_to_device("face_delta_z", h_face_dz_);
  face_delta_mag = copy_vec_to_device("face_delta_mag", h_face_dmag_);
  face_kx = copy_vec_to_device("face_kx", h_face_kx_);
  face_ky = copy_vec_to_device("face_ky", h_face_ky_);
  face_kz = copy_vec_to_device("face_kz", h_face_kz_);
  face_dist = copy_vec_to_device("face_dist", h_face_dist_);
  face_weight = copy_vec_to_device("face_weight", h_face_weight_);
}

Real HybridMesh::total_volume() const {
  Real sum = 0.0;
  for (Real v : h_cell_vol_) sum += v;
  return sum;
}

Real HybridMesh::min_cell_volume() const {
  Real m = std::numeric_limits<Real>::max();
  for (Real v : h_cell_vol_) m = std::min(m, v);
  return m;
}

Real HybridMesh::max_divergence_closure_error() const {
  Real max_err = 0.0;
  for (Index c = 0; c < num_cells_; ++c) {
    Vec3 sum_s{0.0, 0.0, 0.0};
    Real sum_a = 0.0;
    for (Offset k = h_cell_face_offsets_[c]; k < h_cell_face_offsets_[c + 1]; ++k) {
      const Index fid = h_cell_faces_[k];
      const Real sgn = static_cast<Real>(h_cell_face_signs_[k]);
      sum_s += Vec3{h_face_sx_[fid], h_face_sy_[fid], h_face_sz_[fid]} * sgn;
      sum_a += h_face_area_[fid];
    }
    const Real rel = norm(sum_s) / std::max(sum_a, 1e-30);
    max_err = std::max(max_err, rel);
  }
  return max_err;
}

}  // namespace openmold::mesh
