#include <openmold/mesher/external_importers.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace openmold::mesher {

namespace {

std::string read_file_to_string(const std::string& filepath) {
  std::ifstream in(filepath);
  if (!in) {
    throw std::runtime_error("Failed to open mesh file: " + filepath);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string strip_quotes(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  if (e - b >= 2 && s[b] == '"' && s[e - 1] == '"') {
    ++b;
    --e;
  }
  return s.substr(b, e - b);
}

// Compute exact face centroid matching HybridMesh::finalize's compute_polygon_face_geometry.
Vec3 compute_face_centroid(
    const std::vector<Index>& fnodes,
    const std::vector<Real>& nx,
    const std::vector<Real>& ny,
    const std::vector<Real>& nz) {
  const size_t n = fnodes.size();
  Vec3 approx_c{0.0, 0.0, 0.0};
  for (Index id : fnodes) {
    approx_c += Vec3{nx[id], ny[id], nz[id]};
  }
  approx_c = approx_c / static_cast<Real>(n);
  if (n == 3) return approx_c;

  Vec3 weighted_c{0.0, 0.0, 0.0};
  Real sum_a = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const Index id0 = fnodes[i];
    const Index id1 = fnodes[(i + 1) % n];
    const Vec3 p0{nx[id0], ny[id0], nz[id0]};
    const Vec3 p1{nx[id1], ny[id1], nz[id1]};
    const Real at = 0.5 * norm(cross(p0 - approx_c, p1 - approx_c));
    const Vec3 ct = (approx_c + p0 + p1) / 3.0;
    weighted_c += ct * at;
    sum_a += at;
  }
  return (sum_a > 1e-30) ? (weighted_c / sum_a) : approx_c;
}

void ensure_positive_orientation(
    mesh::CellType type,
    std::vector<Index>& nodes,
    const std::vector<Real>& x,
    const std::vector<Real>& y,
    const std::vector<Real>& z) {
  auto pt = [&](Index i) -> Vec3 { return Vec3{x[i], y[i], z[i]}; };
  switch (type) {
    case mesh::CellType::Tet: {
      const Real v6 = dot(cross(pt(nodes[1]) - pt(nodes[0]), pt(nodes[2]) - pt(nodes[0])),
                          pt(nodes[3]) - pt(nodes[0]));
      if (v6 < 0.0) std::swap(nodes[1], nodes[2]);
      break;
    }
    case mesh::CellType::Prism: {
      const Real v = dot(cross(pt(nodes[1]) - pt(nodes[0]), pt(nodes[2]) - pt(nodes[0])),
                         pt(nodes[3]) - pt(nodes[0]));
      if (v < 0.0) {
        std::swap(nodes[1], nodes[2]);
        std::swap(nodes[4], nodes[5]);
      }
      break;
    }
    case mesh::CellType::Hex: {
      const Real v = dot(cross(pt(nodes[1]) - pt(nodes[0]), pt(nodes[3]) - pt(nodes[0])),
                         pt(nodes[4]) - pt(nodes[0]));
      if (v < 0.0) {
        std::swap(nodes[1], nodes[3]);
        std::swap(nodes[5], nodes[7]);
      }
      break;
    }
    case mesh::CellType::Pyramid: {
      const Real v = dot(cross(pt(nodes[1]) - pt(nodes[0]), pt(nodes[3]) - pt(nodes[0])),
                         pt(nodes[4]) - pt(nodes[0]));
      if (v < 0.0) {
        std::swap(nodes[1], nodes[3]);
      }
      break;
    }
  }
}

struct SurfaceFaceLookup {
  struct Entry {
    Vec3 centroid;
    int32_t patch_id;
  };
  struct CellKey {
    int64_t ix, iy, iz;
    bool operator==(const CellKey& o) const noexcept {
      return ix == o.ix && iy == o.iy && iz == o.iz;
    }
  };
  struct CellKeyHash {
    size_t operator()(const CellKey& k) const noexcept {
      return (static_cast<size_t>(k.ix) * 73856093ULL) ^
             (static_cast<size_t>(k.iy) * 19349663ULL) ^
             (static_cast<size_t>(k.iz) * 83492791ULL);
    }
  };

  std::vector<Entry> entries;
  std::unordered_map<CellKey, std::vector<size_t>, CellKeyHash> grid;
  Real cell_size{1e-3};
  Real match_tol{1e-6};
  int32_t default_patch{-1};

  void build(Real domain_diag) {
    cell_size = std::max(domain_diag * 0.02, 1e-6);
    match_tol = std::max(domain_diag * 1e-6, 1e-10);
    grid.clear();
    grid.reserve(entries.size() * 2);
    const Real inv = 1.0 / cell_size;
    for (size_t i = 0; i < entries.size(); ++i) {
      const Vec3& c = entries[i].centroid;
      CellKey key{
          static_cast<int64_t>(std::floor(c.x * inv)),
          static_cast<int64_t>(std::floor(c.y * inv)),
          static_cast<int64_t>(std::floor(c.z * inv)),
      };
      grid[key].push_back(i);
    }
  }

  int32_t lookup(const Vec3& c) const {
    if (entries.empty()) return default_patch;
    const Real inv = 1.0 / cell_size;
    const int64_t ix = static_cast<int64_t>(std::floor(c.x * inv));
    const int64_t iy = static_cast<int64_t>(std::floor(c.y * inv));
    const int64_t iz = static_cast<int64_t>(std::floor(c.z * inv));

    Real best_d2 = match_tol * match_tol;
    int32_t best_patch = default_patch;
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dz = -1; dz <= 1; ++dz) {
          auto it = grid.find(CellKey{ix + dx, iy + dy, iz + dz});
          if (it == grid.end()) continue;
          for (size_t idx : it->second) {
            const Real d2 = norm2(entries[idx].centroid - c);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_patch = entries[idx].patch_id;
            }
          }
        }
      }
    }
    return best_patch;
  }
};

int32_t surface_lookup_classifier(const Vec3& centroid, const Vec3& /*normal*/, void* user_data) {
  const auto* lookup = static_cast<const SurfaceFaceLookup*>(user_data);
  return lookup->lookup(centroid);
}

int gmsh_num_nodes_for_type(int elm_type) {
  switch (elm_type) {
    case 1: return 2;   // 2-node line
    case 2: return 3;   // 3-node triangle
    case 3: return 4;   // 4-node quadrangle
    case 4: return 4;   // 4-node tetrahedron
    case 5: return 8;   // 8-node hexahedron
    case 6: return 6;   // 6-node prism
    case 7: return 5;   // 5-node pyramid
    case 15: return 1;  // 1-node point
    default: return -1;
  }
}

// --- XML Helpers for VTU ---

std::string extract_xml_attr(const std::string& tag, const std::string& attr_name) {
  size_t pos = 0;
  while (true) {
    pos = tag.find(attr_name, pos);
    if (pos == std::string::npos) return {};
    // Ensure word boundary before attribute name
    if (pos > 0 && (std::isalnum(static_cast<unsigned char>(tag[pos - 1])) || tag[pos - 1] == '_')) {
      pos += attr_name.size();
      continue;
    }
    size_t eq = pos + attr_name.size();
    while (eq < tag.size() && std::isspace(static_cast<unsigned char>(tag[eq]))) ++eq;
    if (eq >= tag.size() || tag[eq] != '=') {
      pos += attr_name.size();
      continue;
    }
    ++eq;
    while (eq < tag.size() && std::isspace(static_cast<unsigned char>(tag[eq]))) ++eq;
    if (eq >= tag.size() || (tag[eq] != '"' && tag[eq] != '\'')) return {};
    const char quote = tag[eq++];
    const size_t end = tag.find(quote, eq);
    if (end == std::string::npos) return {};
    return tag.substr(eq, end - eq);
  }
}

struct XmlDataArray {
  std::string name;
  std::string type;
  std::string format;
  int num_components{1};
  std::string body;
};

std::vector<XmlDataArray> extract_data_arrays(const std::string& section) {
  std::vector<XmlDataArray> out;
  size_t pos = 0;
  while (true) {
    const size_t open = section.find("<DataArray", pos);
    if (open == std::string::npos) break;
    const size_t tag_end = section.find('>', open);
    if (tag_end == std::string::npos) break;
    const std::string open_tag = section.substr(open, tag_end - open + 1);

    XmlDataArray arr;
    arr.name = extract_xml_attr(open_tag, "Name");
    arr.type = extract_xml_attr(open_tag, "type");
    arr.format = extract_xml_attr(open_tag, "format");
    if (arr.format.empty()) arr.format = "ascii";
    const std::string nc = extract_xml_attr(open_tag, "NumberOfComponents");
    if (!nc.empty()) arr.num_components = std::stoi(nc);

    if (open_tag.size() >= 2 && open_tag[open_tag.size() - 2] == '/') {
      pos = tag_end + 1;
      out.push_back(std::move(arr));
      continue;
    }
    const size_t close = section.find("</DataArray>", tag_end + 1);
    if (close == std::string::npos) {
      throw std::runtime_error("Malformed VTU: unclosed <DataArray>");
    }
    arr.body = section.substr(tag_end + 1, close - (tag_end + 1));
    out.push_back(std::move(arr));
    pos = close + std::string("</DataArray>").size();
  }
  return out;
}

std::string extract_xml_section(const std::string& xml, const std::string& tag_name) {
  const std::string open_pat = "<" + tag_name;
  const std::string close_pat = "</" + tag_name + ">";
  const size_t open = xml.find(open_pat);
  if (open == std::string::npos) return {};
  const size_t open_end = xml.find('>', open);
  if (open_end == std::string::npos) return {};
  if (xml[open_end - 1] == '/') return {};
  const size_t close = xml.find(close_pat, open_end + 1);
  if (close == std::string::npos) return {};
  return xml.substr(open_end + 1, close - (open_end + 1));
}

std::vector<Real> parse_reals(const std::string& text) {
  std::vector<Real> vals;
  const char* p = text.c_str();
  char* end = nullptr;
  while (*p) {
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (!*p) break;
    double v = std::strtod(p, &end);
    if (end == p) {
      ++p;
      continue;
    }
    vals.push_back(static_cast<Real>(v));
    p = end;
  }
  return vals;
}

std::vector<int64_t> parse_ints(const std::string& text) {
  std::vector<int64_t> vals;
  const char* p = text.c_str();
  char* end = nullptr;
  while (*p) {
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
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

}  // namespace

// --- Gmsh .msh (v2.2 & v4.1 ASCII) Importer ---

mesh::HybridMesh import_gmsh_msh(const std::string& filepath, ImportedMeshInfo* info) {
  return import_gmsh_msh_from_string(read_file_to_string(filepath), info);
}

mesh::HybridMesh import_gmsh_msh_from_string(const std::string& content, ImportedMeshInfo* info) {
  std::istringstream in(content);
  std::string line;

  Real version = 0.0;
  int file_type = 0;

  std::map<int, std::string> phys_surface_names;
  std::map<int, int> surface_entity_to_phys;

  std::vector<Real> nx, ny, nz;
  std::unordered_map<int64_t, Index> node_tag_to_idx;

  struct RawSurfElem {
    std::vector<Index> nodes;
    int phys_tag{0};
  };
  struct RawVolElem {
    mesh::CellType type;
    std::vector<Index> nodes;
  };
  std::vector<RawSurfElem> surf_elems;
  std::vector<RawVolElem> vol_elems;

  auto register_element = [&](int elm_type, int phys_tag, const std::vector<int64_t>& raw_nodes) {
    std::vector<Index> idx_nodes;
    idx_nodes.reserve(raw_nodes.size());
    for (int64_t tag : raw_nodes) {
      auto it = node_tag_to_idx.find(tag);
      if (it == node_tag_to_idx.end()) {
        throw std::runtime_error("Gmsh importer: unknown node tag " + std::to_string(tag));
      }
      idx_nodes.push_back(it->second);
    }
    switch (elm_type) {
      case 2:  // Tri
      case 3:  // Quad
        surf_elems.push_back(RawSurfElem{std::move(idx_nodes), phys_tag});
        break;
      case 4:  // Tet
        vol_elems.push_back(RawVolElem{mesh::CellType::Tet, std::move(idx_nodes)});
        break;
      case 5:  // Hex
        vol_elems.push_back(RawVolElem{mesh::CellType::Hex, std::move(idx_nodes)});
        break;
      case 6:  // Prism
        vol_elems.push_back(RawVolElem{mesh::CellType::Prism, std::move(idx_nodes)});
        break;
      case 7:  // Pyramid
        vol_elems.push_back(RawVolElem{mesh::CellType::Pyramid, std::move(idx_nodes)});
        break;
      default:
        break;
    }
  };

  while (std::getline(in, line)) {
    // Strip trailing \r
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "$MeshFormat") {
      int data_size = 8;
      if (!(in >> version >> file_type >> data_size)) {
        throw std::runtime_error("Gmsh importer: failed to parse $MeshFormat");
      }
      if (file_type != 0) {
        throw std::runtime_error("Gmsh importer: binary .msh not supported; use ASCII format");
      }
      std::getline(in, line);  // consume rest of line
    } else if (line == "$PhysicalNames") {
      int n_names = 0;
      in >> n_names;
      std::getline(in, line);
      for (int i = 0; i < n_names; ++i) {
        std::getline(in, line);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream lss(line);
        int dim = 0, tag = 0;
        lss >> dim >> tag;
        std::string rest;
        std::getline(lss, rest);
        std::string name = strip_quotes(rest);
        if (dim == 2) {
          phys_surface_names[tag] = name;
        }
      }
    } else if (line == "$Entities") {
      // Gmsh v4.1 Entities section
      size_t n_pts = 0, n_curves = 0, n_surfs = 0, n_vols = 0;
      in >> n_pts >> n_curves >> n_surfs >> n_vols;
      for (size_t i = 0; i < n_pts; ++i) {
        int tag = 0;
        Real x = 0, y = 0, z = 0;
        size_t n_phys = 0;
        in >> tag >> x >> y >> z >> n_phys;
        for (size_t p = 0; p < n_phys; ++p) {
          int pt = 0;
          in >> pt;
        }
      }
      for (size_t i = 0; i < n_curves; ++i) {
        int tag = 0;
        Real b[6];
        size_t n_phys = 0, n_bp = 0;
        in >> tag >> b[0] >> b[1] >> b[2] >> b[3] >> b[4] >> b[5] >> n_phys;
        for (size_t p = 0; p < n_phys; ++p) {
          int pt = 0;
          in >> pt;
        }
        in >> n_bp;
        for (size_t p = 0; p < n_bp; ++p) {
          int bp = 0;
          in >> bp;
        }
      }
      for (size_t i = 0; i < n_surfs; ++i) {
        int tag = 0;
        Real b[6];
        size_t n_phys = 0, n_bc = 0;
        in >> tag >> b[0] >> b[1] >> b[2] >> b[3] >> b[4] >> b[5] >> n_phys;
        for (size_t p = 0; p < n_phys; ++p) {
          int pt = 0;
          in >> pt;
          if (p == 0) surface_entity_to_phys[tag] = pt;
        }
        in >> n_bc;
        for (size_t p = 0; p < n_bc; ++p) {
          int bc = 0;
          in >> bc;
        }
      }
      for (size_t i = 0; i < n_vols; ++i) {
        int tag = 0;
        Real b[6];
        size_t n_phys = 0, n_bs = 0;
        in >> tag >> b[0] >> b[1] >> b[2] >> b[3] >> b[4] >> b[5] >> n_phys;
        for (size_t p = 0; p < n_phys; ++p) {
          int pt = 0;
          in >> pt;
        }
        in >> n_bs;
        for (size_t p = 0; p < n_bs; ++p) {
          int bs = 0;
          in >> bs;
        }
      }
    } else if (line == "$Nodes") {
      if (version < 3.0) {
        // Gmsh v2.2
        size_t n_nodes = 0;
        in >> n_nodes;
        nx.reserve(n_nodes);
        ny.reserve(n_nodes);
        nz.reserve(n_nodes);
        node_tag_to_idx.reserve(n_nodes * 2);
        for (size_t i = 0; i < n_nodes; ++i) {
          int64_t tag = 0;
          Real x = 0, y = 0, z = 0;
          in >> tag >> x >> y >> z;
          const Index idx = static_cast<Index>(nx.size());
          node_tag_to_idx[tag] = idx;
          nx.push_back(x);
          ny.push_back(y);
          nz.push_back(z);
        }
      } else {
        // Gmsh v4.1
        size_t n_blocks = 0, n_nodes = 0;
        int64_t min_tag = 0, max_tag = 0;
        in >> n_blocks >> n_nodes >> min_tag >> max_tag;
        nx.reserve(n_nodes);
        ny.reserve(n_nodes);
        nz.reserve(n_nodes);
        node_tag_to_idx.reserve(n_nodes * 2);
        for (size_t b = 0; b < n_blocks; ++b) {
          int entity_dim = 0, entity_tag = 0, parametric = 0;
          size_t count = 0;
          in >> entity_dim >> entity_tag >> parametric >> count;
          std::vector<int64_t> tags(count);
          for (size_t i = 0; i < count; ++i) in >> tags[i];
          for (size_t i = 0; i < count; ++i) {
            Real x = 0, y = 0, z = 0;
            in >> x >> y >> z;
            if (parametric != 0) {
              for (int d = 0; d < entity_dim; ++d) {
                Real u_param = 0;
                in >> u_param;
              }
            }
            const Index idx = static_cast<Index>(nx.size());
            node_tag_to_idx[tags[i]] = idx;
            nx.push_back(x);
            ny.push_back(y);
            nz.push_back(z);
          }
        }
      }
    } else if (line == "$Elements") {
      if (version < 3.0) {
        // Gmsh v2.2
        size_t n_elems = 0;
        in >> n_elems;
        for (size_t i = 0; i < n_elems; ++i) {
          int64_t elm_id = 0;
          int elm_type = 0, n_tags = 0;
          in >> elm_id >> elm_type >> n_tags;
          int phys_tag = 0;
          for (int t = 0; t < n_tags; ++t) {
            int tv = 0;
            in >> tv;
            if (t == 0) phys_tag = tv;
          }
          const int nn = gmsh_num_nodes_for_type(elm_type);
          if (nn < 0) {
            std::string rest;
            std::getline(in, rest);
            continue;
          }
          std::vector<int64_t> raw_nodes(static_cast<size_t>(nn));
          for (int k = 0; k < nn; ++k) in >> raw_nodes[k];
          register_element(elm_type, phys_tag, raw_nodes);
        }
      } else {
        // Gmsh v4.1
        size_t n_blocks = 0, n_elems = 0;
        int64_t min_tag = 0, max_tag = 0;
        in >> n_blocks >> n_elems >> min_tag >> max_tag;
        for (size_t b = 0; b < n_blocks; ++b) {
          int entity_dim = 0, entity_tag = 0, elm_type = 0;
          size_t count = 0;
          in >> entity_dim >> entity_tag >> elm_type >> count;
          const int nn = gmsh_num_nodes_for_type(elm_type);
          int phys_tag = entity_tag;
          if (entity_dim == 2) {
            auto it = surface_entity_to_phys.find(entity_tag);
            if (it != surface_entity_to_phys.end()) phys_tag = it->second;
          }
          for (size_t i = 0; i < count; ++i) {
            int64_t elm_id = 0;
            in >> elm_id;
            if (nn < 0) {
              std::string rest;
              std::getline(in, rest);
              continue;
            }
            std::vector<int64_t> raw_nodes(static_cast<size_t>(nn));
            for (int k = 0; k < nn; ++k) in >> raw_nodes[k];
            register_element(elm_type, phys_tag, raw_nodes);
          }
        }
      }
    }
  }

  if (nx.empty() || vol_elems.empty()) {
    throw std::runtime_error("Gmsh importer: no 3D elements found in .msh file");
  }

  mesh::HybridMesh m;
  ImportedMeshInfo local_info;
  local_info.format = (version < 3.0) ? "gmsh_v2" : "gmsh_v4";
  local_info.num_surface_elements = static_cast<Index>(surf_elems.size());

  // Compute domain diagonal for spatial lookup scaling.
  Vec3 bb_min{std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max(),
              std::numeric_limits<Real>::max()};
  Vec3 bb_max{std::numeric_limits<Real>::lowest(), std::numeric_limits<Real>::lowest(),
              std::numeric_limits<Real>::lowest()};
  for (size_t i = 0; i < nx.size(); ++i) {
    bb_min.x = std::min(bb_min.x, nx[i]);
    bb_min.y = std::min(bb_min.y, ny[i]);
    bb_min.z = std::min(bb_min.z, nz[i]);
    bb_max.x = std::max(bb_max.x, nx[i]);
    bb_max.y = std::max(bb_max.y, ny[i]);
    bb_max.z = std::max(bb_max.z, nz[i]);
  }
  const Real diag = norm(bb_max - bb_min);

  // Register patches for physical surface groups.
  std::map<int, int32_t> phys_to_patch;
  for (const auto& [ptag, pname] : phys_surface_names) {
    phys_to_patch[ptag] = m.register_patch(pname);
  }
  for (const auto& se : surf_elems) {
    if (phys_to_patch.find(se.phys_tag) == phys_to_patch.end()) {
      phys_to_patch[se.phys_tag] =
          m.register_patch("surface_" + std::to_string(se.phys_tag));
    }
  }

  SurfaceFaceLookup lookup;
  lookup.entries.reserve(surf_elems.size());
  for (const auto& se : surf_elems) {
    const Vec3 c = compute_face_centroid(se.nodes, nx, ny, nz);
    lookup.entries.push_back(SurfaceFaceLookup::Entry{c, phys_to_patch[se.phys_tag]});
  }
  lookup.build(diag);

  // Orient and add all 3D cells.
  for (auto& ve : vol_elems) {
    ensure_positive_orientation(ve.type, ve.nodes, nx, ny, nz);
    m.add_cell(ve.type, ve.nodes);
    switch (ve.type) {
      case mesh::CellType::Tet: ++local_info.num_tets; break;
      case mesh::CellType::Hex: ++local_info.num_hexes; break;
      case mesh::CellType::Prism: ++local_info.num_prisms; break;
      case mesh::CellType::Pyramid: ++local_info.num_pyramids; break;
    }
  }

  m.set_nodes(std::move(nx), std::move(ny), std::move(nz));
  if (!surf_elems.empty()) {
    m.finalize(surface_lookup_classifier, &lookup);
  } else {
    m.finalize();
  }

  for (const auto& p : m.patches()) {
    local_info.patch_names.push_back(p.name);
  }
  if (info) *info = std::move(local_info);
  return m;
}

// --- VTK XML UnstructuredGrid (.vtu ASCII) Importer ---

mesh::HybridMesh import_vtu(
    const std::string& filepath,
    ImportedMeshInfo* info,
    const std::vector<std::string>& patch_names,
    mesh::HybridMesh::PatchClassifier classifier,
    void* user_data) {
  return import_vtu_from_string(
      read_file_to_string(filepath), info, patch_names, classifier, user_data);
}

mesh::HybridMesh import_vtu_from_string(
    const std::string& content,
    ImportedMeshInfo* info,
    const std::vector<std::string>& patch_names,
    mesh::HybridMesh::PatchClassifier classifier,
    void* user_data) {
  const size_t piece_pos = content.find("<Piece");
  if (piece_pos == std::string::npos) {
    throw std::runtime_error("VTU importer: missing <Piece> element");
  }
  const size_t piece_end = content.find('>', piece_pos);
  const std::string piece_tag = content.substr(piece_pos, piece_end - piece_pos + 1);
  const std::string npts_str = extract_xml_attr(piece_tag, "NumberOfPoints");
  const std::string ncells_str = extract_xml_attr(piece_tag, "NumberOfCells");
  const Index n_pts = npts_str.empty() ? 0 : static_cast<Index>(std::stoll(npts_str));
  const Index n_cells = ncells_str.empty() ? 0 : static_cast<Index>(std::stoll(ncells_str));

  // Parse Points
  const std::string pts_sec = extract_xml_section(content, "Points");
  const auto pts_arrays = extract_data_arrays(pts_sec);
  if (pts_arrays.empty()) {
    throw std::runtime_error("VTU importer: missing <Points><DataArray>");
  }
  if (pts_arrays[0].format != "ascii") {
    throw std::runtime_error("VTU importer: only ASCII DataArray format is supported");
  }
  const auto coords = parse_reals(pts_arrays[0].body);
  const Index actual_pts = static_cast<Index>(coords.size() / 3);
  if (actual_pts == 0 || (n_pts > 0 && actual_pts != n_pts)) {
    throw std::runtime_error("VTU importer: point coordinate count mismatch");
  }
  std::vector<Real> nx(actual_pts), ny(actual_pts), nz(actual_pts);
  for (Index i = 0; i < actual_pts; ++i) {
    nx[i] = coords[3 * i + 0];
    ny[i] = coords[3 * i + 1];
    nz[i] = coords[3 * i + 2];
  }

  // Parse Cells
  const std::string cells_sec = extract_xml_section(content, "Cells");
  const auto cell_arrays = extract_data_arrays(cells_sec);
  std::vector<int64_t> connectivity, offsets, types;
  for (const auto& arr : cell_arrays) {
    if (arr.format != "ascii") {
      throw std::runtime_error("VTU importer: non-ASCII cell array: " + arr.name);
    }
    if (arr.name == "connectivity") connectivity = parse_ints(arr.body);
    else if (arr.name == "offsets") offsets = parse_ints(arr.body);
    else if (arr.name == "types") types = parse_ints(arr.body);
  }
  const Index actual_cells = static_cast<Index>(types.size());
  if (actual_cells == 0 || offsets.size() != types.size() ||
      (n_cells > 0 && actual_cells != n_cells)) {
    throw std::runtime_error("VTU importer: cell offsets/types count mismatch");
  }

  mesh::HybridMesh m;
  ImportedMeshInfo local_info;
  local_info.format = "vtu";

  int64_t prev_off = 0;
  for (Index c = 0; c < actual_cells; ++c) {
    const int64_t cur_off = offsets[c];
    if (cur_off < prev_off || static_cast<size_t>(cur_off) > connectivity.size()) {
      throw std::runtime_error("VTU importer: invalid cell connectivity offset");
    }
    std::vector<Index> cnodes;
    cnodes.reserve(static_cast<size_t>(cur_off - prev_off));
    for (int64_t k = prev_off; k < cur_off; ++k) {
      cnodes.push_back(static_cast<Index>(connectivity[static_cast<size_t>(k)]));
    }
    prev_off = cur_off;

    const auto ctype = static_cast<mesh::CellType>(types[c]);
    switch (ctype) {
      case mesh::CellType::Tet: ++local_info.num_tets; break;
      case mesh::CellType::Hex: ++local_info.num_hexes; break;
      case mesh::CellType::Prism: ++local_info.num_prisms; break;
      case mesh::CellType::Pyramid: ++local_info.num_pyramids; break;
      default:
        throw std::runtime_error(
            "VTU importer: unsupported VTK cell type " + std::to_string(types[c]));
    }
    ensure_positive_orientation(ctype, cnodes, nx, ny, nz);
    m.add_cell(ctype, cnodes);
  }

  // Parse optional CellData scalar fields
  const std::string cdata_sec = extract_xml_section(content, "CellData");
  if (!cdata_sec.empty()) {
    const auto field_arrays = extract_data_arrays(cdata_sec);
    for (const auto& arr : field_arrays) {
      if (arr.format != "ascii" || arr.num_components != 1) continue;
      auto vals = parse_reals(arr.body);
      if (static_cast<Index>(vals.size()) == actual_cells) {
        local_info.cell_fields.push_back(io::CellField{arr.name, std::move(vals)});
      }
    }
  }

  for (const auto& pname : patch_names) {
    m.register_patch(pname);
  }
  m.set_nodes(std::move(nx), std::move(ny), std::move(nz));
  m.finalize(classifier, user_data);

  for (const auto& p : m.patches()) {
    local_info.patch_names.push_back(p.name);
  }
  if (info) *info = std::move(local_info);
  return m;
}

}  // namespace openmold::mesher
