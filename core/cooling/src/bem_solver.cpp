#include <openmold/cooling/bem_solver.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace openmold::cooling {

namespace {

constexpr Real kPi = 3.141592653589793238462643383279502884;
constexpr Real kInv4Pi = 1.0 / (4.0 * kPi);

// 7-point degree-5 Dunavant Gauss quadrature rule on reference triangle.
struct TriQuadPt {
  Real l0, l1, l2, w;
};

constexpr TriQuadPt kDunavant7[7] = {
    {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.225},
    {0.059715871789770, 0.470142064105115, 0.470142064105115, 0.132394152788506},
    {0.470142064105115, 0.059715871789770, 0.470142064105115, 0.132394152788506},
    {0.470142064105115, 0.470142064105115, 0.059715871789770, 0.132394152788506},
    {0.797426985353087, 0.101286507323456, 0.101286507323456, 0.125939180544827},
    {0.101286507323456, 0.797426985353087, 0.101286507323456, 0.125939180544827},
    {0.101286507323456, 0.101286507323456, 0.797426985353087, 0.125939180544827},
};

// 3-point degree-2 edge-midpoint quadrature rule on reference triangle.
constexpr TriQuadPt kMidpoint3[3] = {
    {0.5, 0.5, 0.0, 1.0 / 3.0},
    {0.0, 0.5, 0.5, 1.0 / 3.0},
    {0.5, 0.0, 0.5, 1.0 / 3.0},
};

/// Factorize an m x m dense matrix in-place via LU with partial pivoting.
void dense_lu_factor(int m, std::vector<Real>& lu, std::vector<int>& piv) {
  piv.resize(m);
  std::iota(piv.begin(), piv.end(), 0);
  for (int k = 0; k < m; ++k) {
    int p = k;
    Real max_v = std::abs(lu[static_cast<size_t>(k) * m + k]);
    for (int i = k + 1; i < m; ++i) {
      const Real v = std::abs(lu[static_cast<size_t>(i) * m + k]);
      if (v > max_v) {
        max_v = v;
        p = i;
      }
    }
    if (p != k) {
      std::swap(piv[k], piv[p]);
      for (int j = 0; j < m; ++j) {
        std::swap(lu[static_cast<size_t>(k) * m + j], lu[static_cast<size_t>(p) * m + j]);
      }
    }
    const Real diag = lu[static_cast<size_t>(k) * m + k];
    if (std::abs(diag) <= 1e-30) continue;
    for (int i = k + 1; i < m; ++i) {
      const Real f = lu[static_cast<size_t>(i) * m + k] / diag;
      lu[static_cast<size_t>(i) * m + k] = f;
      for (int j = k + 1; j < m; ++j) {
        lu[static_cast<size_t>(i) * m + j] -= f * lu[static_cast<size_t>(k) * m + j];
      }
    }
  }
}

/// Solve P*L*U * x = b using factorization from dense_lu_factor.
void dense_lu_solve(int m,
                    const std::vector<Real>& lu,
                    const std::vector<int>& piv,
                    const Real* b,
                    Real* x) {
  for (int i = 0; i < m; ++i) x[i] = b[piv[i]];
  for (int i = 1; i < m; ++i) {
    Real s = x[i];
    for (int j = 0; j < i; ++j) s -= lu[static_cast<size_t>(i) * m + j] * x[j];
    x[i] = s;
  }
  for (int i = m - 1; i >= 0; --i) {
    Real s = x[i];
    for (int j = i + 1; j < m; ++j) s -= lu[static_cast<size_t>(i) * m + j] * x[j];
    const Real d = lu[static_cast<size_t>(i) * m + i];
    x[i] = (std::abs(d) > 1e-30) ? (s / d) : 0.0;
  }
}

/// Partial-pivoting Adaptive Cross Approximation (ACA) for an m x n matrix block.
/// Returns true if compressed with rank <= max_rank and rank*(m+n) < m*n;
/// otherwise returns false (caller falls back to dense storage with zero accuracy loss).
template <typename EvalFn>
bool aca_compress(int m,
                  int n,
                  int max_rank,
                  Real tol,
                  EvalFn&& eval,
                  int& out_rank,
                  std::vector<Real>& out_U,
                  std::vector<Real>& out_V) {
  const int rank_cap = std::min(max_rank, (m * n) / std::max(m + n, 1));
  if (rank_cap <= 0) return false;

  std::vector<uint8_t> row_used(m, 0);
  std::vector<uint8_t> col_used(n, 0);
  std::vector<std::vector<Real>> U_cols;
  std::vector<std::vector<Real>> V_cols;
  U_cols.reserve(rank_cap);
  V_cols.reserve(rank_cap);

  std::vector<Real> row_buf(n, 0.0);
  std::vector<Real> col_buf(m, 0.0);

  Real frob_sq = 0.0;
  int next_row = 0;

  for (int k = 0; k < rank_cap; ++k) {
    // Select pivot row; if zero row (e.g. coplanar H-block), probe several spread rows.
    int i_star = -1;
    int j_star = -1;
    Real max_row_val = 0.0;

    auto try_row = [&](int r_idx) -> bool {
      if (r_idx < 0 || r_idx >= m || row_used[r_idx]) return false;
      Real best_v = 0.0;
      int best_j = -1;
      for (int j = 0; j < n; ++j) {
        Real val = eval(r_idx, j);
        for (size_t l = 0; l < U_cols.size(); ++l) {
          val -= U_cols[l][r_idx] * V_cols[l][j];
        }
        row_buf[j] = val;
        if (!col_used[j] && std::abs(val) > best_v) {
          best_v = std::abs(val);
          best_j = j;
        }
      }
      if (best_j >= 0 && best_v > 1e-15) {
        i_star = r_idx;
        j_star = best_j;
        max_row_val = best_v;
        return true;
      }
      row_used[r_idx] = 1;
      return false;
    };

    if (!try_row(next_row)) {
      // Probe up to 4 well-spaced unused rows before declaring block numerically zero.
      const int probes[4] = {0, m / 3, (2 * m) / 3, m - 1};
      bool found = false;
      for (int pr : probes) {
        if (try_row(pr)) {
          found = true;
          break;
        }
      }
      if (!found) {
        for (int r = 0; r < m; ++r) {
          if (try_row(r)) {
            found = true;
            break;
          }
        }
      }
      if (!found) {
        // Remaining residual is numerically zero -> exact convergence!
        break;
      }
    }

    const Real pivot = row_buf[j_star];
    std::vector<Real> vk(n);
    Real vk_norm_sq = 0.0;
    for (int j = 0; j < n; ++j) {
      vk[j] = row_buf[j] / pivot;
      vk_norm_sq += vk[j] * vk[j];
    }

    std::vector<Real> uk(m);
    Real uk_norm_sq = 0.0;
    Real max_u_unused = 0.0;
    int cand_next_row = -1;
    for (int i = 0; i < m; ++i) {
      Real val = eval(i, j_star);
      for (size_t l = 0; l < U_cols.size(); ++l) {
        val -= U_cols[l][i] * V_cols[l][j_star];
      }
      uk[i] = val;
      uk_norm_sq += val * val;
      if (!row_used[i] && i != i_star && std::abs(val) > max_u_unused) {
        max_u_unused = std::abs(val);
        cand_next_row = i;
      }
    }

    row_used[i_star] = 1;
    col_used[j_star] = 1;

    // Update running Frobenius norm estimate ||U V^T||_F^2.
    Real cross_term = 0.0;
    for (size_t l = 0; l < U_cols.size(); ++l) {
      Real du = 0.0, dv = 0.0;
      for (int i = 0; i < m; ++i) du += U_cols[l][i] * uk[i];
      for (int j = 0; j < n; ++j) dv += V_cols[l][j] * vk[j];
      cross_term += du * dv;
    }
    const Real step_sq = uk_norm_sq * vk_norm_sq;
    frob_sq = std::max(frob_sq + step_sq + 2.0 * cross_term, step_sq);

    U_cols.push_back(std::move(uk));
    V_cols.push_back(std::move(vk));

    if (step_sq <= tol * tol * std::max(frob_sq, 1e-30)) {
      out_rank = static_cast<int>(U_cols.size());
      out_U.resize(static_cast<size_t>(m) * out_rank);
      out_V.resize(static_cast<size_t>(n) * out_rank);
      for (int r = 0; r < out_rank; ++r) {
        for (int i = 0; i < m; ++i) out_U[static_cast<size_t>(i) * out_rank + r] = U_cols[r][i];
        for (int j = 0; j < n; ++j) out_V[static_cast<size_t>(j) * out_rank + r] = V_cols[r][j];
      }
      return true;
    }

    if (cand_next_row < 0) {
      for (int i = 0; i < m; ++i) {
        if (!row_used[i]) {
          cand_next_row = i;
          break;
        }
      }
    }
    if (cand_next_row < 0) break;
    next_row = cand_next_row;
  }

  // If loop broke early on exact zero residual (frob_sq == 0 or converged), succeed!
  if (static_cast<int>(U_cols.size()) < rank_cap) {
    out_rank = static_cast<int>(U_cols.size());
    out_U.resize(static_cast<size_t>(m) * out_rank);
    out_V.resize(static_cast<size_t>(n) * out_rank);
    for (int r = 0; r < out_rank; ++r) {
      for (int i = 0; i < m; ++i) out_U[static_cast<size_t>(i) * out_rank + r] = U_cols[r][i];
      for (int j = 0; j < n; ++j) out_V[static_cast<size_t>(j) * out_rank + r] = V_cols[r][j];
    }
    return true;
  }

  return false;
}

}  // namespace

// ============================================================================
// BEMSurfaceMesh
// ============================================================================

int32_t BEMSurfaceMesh::register_patch(const std::string& name) {
  for (size_t i = 0; i < patch_names_.size(); ++i) {
    if (patch_names_[i] == name) return static_cast<int32_t>(i);
  }
  patch_names_.push_back(name);
  return static_cast<int32_t>(patch_names_.size() - 1);
}

int32_t BEMSurfaceMesh::patch_id(const std::string& name) const {
  for (size_t i = 0; i < patch_names_.size(); ++i) {
    if (patch_names_[i] == name) return static_cast<int32_t>(i);
  }
  return -1;
}

Index BEMSurfaceMesh::add_triangle(const Vec3& v0,
                                   const Vec3& v1,
                                   const Vec3& v2,
                                   int32_t patch_id) {
  const Vec3 cr = cross(v1 - v0, v2 - v0);
  const Real two_a = norm(cr);
  if (two_a <= 1e-30) {
    throw std::invalid_argument("BEMSurfaceMesh::add_triangle degenerate zero-area triangle");
  }
  BEMPanel p;
  p.v0 = v0;
  p.v1 = v1;
  p.v2 = v2;
  p.centroid = (v0 + v1 + v2) / 3.0;
  p.area = 0.5 * two_a;
  p.normal = cr / two_a;
  p.diameter = std::max({norm(v1 - v0), norm(v2 - v1), norm(v0 - v2)});
  p.patch_id = patch_id;
  panels_.push_back(p);
  return static_cast<Index>(panels_.size() - 1);
}

Real BEMSurfaceMesh::total_area() const noexcept {
  Real s = 0.0;
  for (const auto& p : panels_) s += p.area;
  return s;
}

Real BEMSurfaceMesh::signed_volume() const noexcept {
  Real v = 0.0;
  for (const auto& p : panels_) {
    v += dot(p.v0, cross(p.v1, p.v2)) / 6.0;
  }
  return v;
}

BEMSurfaceMesh BEMSurfaceMesh::make_box(Real lx, Real ly, Real lz, int nx, int ny, int nz) {
  BEMSurfaceMesh surf;
  const int32_t px_min = surf.register_patch("x_min");
  const int32_t px_max = surf.register_patch("x_max");
  const int32_t py_min = surf.register_patch("y_min");
  const int32_t py_max = surf.register_patch("y_max");
  const int32_t pz_min = surf.register_patch("z_min");
  const int32_t pz_max = surf.register_patch("z_max");

  auto add_quad = [&](const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d,
                      int32_t pid, bool flip_diag) {
    if (!flip_diag) {
      surf.add_triangle(a, b, c, pid);
      surf.add_triangle(a, c, d, pid);
    } else {
      surf.add_triangle(a, b, d, pid);
      surf.add_triangle(b, c, d, pid);
    }
  };

  const Real dx = lx / nx;
  const Real dy = ly / ny;
  const Real dz = lz / nz;

  // x = 0 (outward normal -x) and x = lx (outward normal +x)
  for (int j = 0; j < ny; ++j) {
    for (int k = 0; k < nz; ++k) {
      const Real y0 = j * dy, y1 = (j + 1) * dy;
      const Real z0 = k * dz, z1 = (k + 1) * dz;
      const bool alt = ((j + k) & 1) != 0;
      add_quad({0, y0, z0}, {0, y0, z1}, {0, y1, z1}, {0, y1, z0}, px_min, alt);
      add_quad({lx, y0, z0}, {lx, y1, z0}, {lx, y1, z1}, {lx, y0, z1}, px_max, alt);
    }
  }
  // y = 0 (outward normal -y) and y = ly (outward normal +y)
  for (int i = 0; i < nx; ++i) {
    for (int k = 0; k < nz; ++k) {
      const Real x0 = i * dx, x1 = (i + 1) * dx;
      const Real z0 = k * dz, z1 = (k + 1) * dz;
      const bool alt = ((i + k) & 1) != 0;
      add_quad({x0, 0, z0}, {x1, 0, z0}, {x1, 0, z1}, {x0, 0, z1}, py_min, alt);
      add_quad({x0, ly, z0}, {x0, ly, z1}, {x1, ly, z1}, {x1, ly, z0}, py_max, alt);
    }
  }
  // z = 0 (outward normal -z) and z = lz (outward normal +z)
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      const Real x0 = i * dx, x1 = (i + 1) * dx;
      const Real y0 = j * dy, y1 = (j + 1) * dy;
      const bool alt = ((i + j) & 1) != 0;
      add_quad({x0, y0, 0}, {x0, y1, 0}, {x1, y1, 0}, {x1, y0, 0}, pz_min, alt);
      add_quad({x0, y0, lz}, {x1, y0, lz}, {x1, y1, lz}, {x0, y1, lz}, pz_max, alt);
    }
  }
  return surf;
}

BEMSurfaceMesh BEMSurfaceMesh::from_hybrid_mesh_boundary(const mesh::HybridMesh& mesh) {
  BEMSurfaceMesh surf;
  for (const auto& p : mesh.patches()) {
    surf.register_patch(p.name);
  }

  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const auto& ctypes = mesh.host_cell_types();
  const auto& cn_off = mesh.host_cell_node_offsets();
  const auto& cnodes = mesh.host_cell_nodes();
  const auto& c_cx = mesh.host_cell_cx();
  const auto& c_cy = mesh.host_cell_cy();
  const auto& c_cz = mesh.host_cell_cz();
  const auto& f_own = mesh.host_face_owner();
  const auto& f_pat = mesh.host_face_patch();

  auto f_cx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
  auto f_cy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
  auto f_cz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);
  auto f_sx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sx);
  auto f_sy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sy);
  auto f_sz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sz);

  auto cell_local_faces = [](mesh::CellType t, const Index* cn) -> std::vector<std::vector<Index>> {
    switch (t) {
      case mesh::CellType::Tet:
        return {{cn[0], cn[2], cn[1]}, {cn[0], cn[1], cn[3]},
                {cn[1], cn[2], cn[3]}, {cn[2], cn[0], cn[3]}};
      case mesh::CellType::Hex:
        return {{cn[0], cn[3], cn[2], cn[1]}, {cn[4], cn[5], cn[6], cn[7]},
                {cn[0], cn[1], cn[5], cn[4]}, {cn[1], cn[2], cn[6], cn[5]},
                {cn[2], cn[3], cn[7], cn[6]}, {cn[3], cn[0], cn[4], cn[7]}};
      case mesh::CellType::Prism:
        return {{cn[0], cn[2], cn[1]}, {cn[3], cn[4], cn[5]},
                {cn[0], cn[1], cn[4], cn[3]}, {cn[1], cn[2], cn[5], cn[4]},
                {cn[2], cn[0], cn[3], cn[5]}};
      case mesh::CellType::Pyramid:
        return {{cn[0], cn[3], cn[2], cn[1]}, {cn[0], cn[1], cn[4]},
                {cn[1], cn[2], cn[4]}, {cn[2], cn[3], cn[4]}, {cn[3], cn[0], cn[4]}};
    }
    return {};
  };

  auto node_pt = [&](Index id) -> Vec3 { return {nx[id], ny[id], nz[id]}; };

  for (Index fid = mesh.num_interior_faces(); fid < mesh.num_faces(); ++fid) {
    const Index own = f_own[fid];
    const int32_t pid = std::max(0, f_pat[fid]);
    const Vec3 target_c{f_cx(fid), f_cy(fid), f_cz(fid)};
    const Vec3 target_s{f_sx(fid), f_sy(fid), f_sz(fid)};
    const auto cfaces = cell_local_faces(static_cast<mesh::CellType>(ctypes[own]),
                                         cnodes.data() + cn_off[own]);

    // Match the exact cell local face matching this boundary face centroid.
    int best_idx = -1;
    Real best_d2 = std::numeric_limits<Real>::max();
    for (int lf = 0; lf < static_cast<int>(cfaces.size()); ++lf) {
      Vec3 c_est{0, 0, 0};
      for (Index nid : cfaces[lf]) c_est += node_pt(nid);
      c_est = c_est / static_cast<Real>(cfaces[lf].size());
      const Real d2 = norm2(c_est - target_c);
      if (d2 < best_d2) {
        best_d2 = d2;
        best_idx = lf;
      }
    }
    if (best_idx < 0) continue;

    std::vector<Index> fn = cfaces[best_idx];
    const Vec3 cell_c{c_cx[own], c_cy[own], c_cz[own]};
    auto add_oriented_tri = [&](Vec3 a, Vec3 b, Vec3 c) {
      Vec3 n = cross(b - a, c - a);
      if (dot(n, target_s) < 0.0 || (norm2(target_s) <= 1e-30 && dot(n, (a + b + c) / 3.0 - cell_c) < 0.0)) {
        std::swap(b, c);
      }
      surf.add_triangle(a, b, c, pid);
    };

    if (fn.size() == 3) {
      add_oriented_tri(node_pt(fn[0]), node_pt(fn[1]), node_pt(fn[2]));
    } else if (fn.size() == 4) {
      const Vec3 p0 = node_pt(fn[0]), p1 = node_pt(fn[1]), p2 = node_pt(fn[2]), p3 = node_pt(fn[3]);
      add_oriented_tri(p0, p1, p2);
      add_oriented_tri(p0, p2, p3);
    }
  }
  return surf;
}

// ============================================================================
// BEMSolver Analytical Panel Integrals & Hierarchical H-Matrix
// ============================================================================

void BEMSolver::AABB::expand(const Vec3& p) noexcept {
  min_pt.x = std::min(min_pt.x, p.x);
  min_pt.y = std::min(min_pt.y, p.y);
  min_pt.z = std::min(min_pt.z, p.z);
  max_pt.x = std::max(max_pt.x, p.x);
  max_pt.y = std::max(max_pt.y, p.y);
  max_pt.z = std::max(max_pt.z, p.z);
}

Real BEMSolver::AABB::diameter() const noexcept {
  return norm(max_pt - min_pt);
}

Real BEMSolver::AABB::dist_to(const AABB& o) const noexcept {
  const Real dx = std::max({0.0, min_pt.x - o.max_pt.x, o.min_pt.x - max_pt.x});
  const Real dy = std::max({0.0, min_pt.y - o.max_pt.y, o.min_pt.y - max_pt.y});
  const Real dz = std::max({0.0, min_pt.z - o.max_pt.z, o.min_pt.z - max_pt.z});
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

std::pair<Real, Real> BEMSolver::integrate_panel_exact(const Vec3& x, const BEMPanel& panel) {
  const Vec3 a = panel.v0 - x;
  const Vec3 b = panel.v1 - x;
  const Vec3 c = panel.v2 - x;
  const Real la = norm(a);
  const Real lb = norm(b);
  const Real lc = norm(c);

  // Exact signed solid angle via van Oosterom & Strackee (1983).
  // Matches int_Gamma ((y - x) . n) / |y - x|^3 dGamma identically to machine precision.
  const Real triple = dot(a, cross(b, c));
  const Real denom = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
  Real solid_angle = 0.0;
  if (std::abs(triple) > 1e-30 || std::abs(denom) > 1e-30) {
    solid_angle = 2.0 * std::atan2(triple, denom);
  }
  const Real H_hat = -kInv4Pi * solid_angle;

  // Signed normal height of triangle plane relative to observation point x.
  const Real z0 = dot(a, panel.normal);
  const Vec3 x_proj = x + z0 * panel.normal;

  // Exact analytical Wilton (1984) integral for int_Gamma 1/(4*pi*r) dGamma:
  //   I = sum_{k=0..2} p_k * [asinh(s_b / R0_k) - asinh(s_a / R0_k)] - z0 * solid_angle
  const Vec3 verts[3] = {panel.v0, panel.v1, panel.v2};
  Real line_sum = 0.0;
  for (int k = 0; k < 3; ++k) {
    const Vec3& pa = verts[k];
    const Vec3& pb = verts[(k + 1) % 3];
    const Vec3 edge = pb - pa;
    const Real L = norm(edge);
    if (L <= 1e-30) continue;
    const Vec3 e_hat = edge / L;
    // Outward in-plane edge normal (CCW triangle around panel.normal).
    const Vec3 m_hat = cross(e_hat, panel.normal);
    const Vec3 ra = pa - x_proj;
    const Vec3 rb = pb - x_proj;
    const Real pk = dot(ra, m_hat);
    const Real R0 = std::hypot(pk, z0);
    if (std::abs(pk) > 1e-15 * L && R0 > 1e-15 * L) {
      const Real sa = dot(ra, e_hat);
      const Real sb = dot(rb, e_hat);
      line_sum += pk * (std::asinh(sb / R0) - std::asinh(sa / R0));
    }
  }
  const Real G_val = kInv4Pi * (line_sum - z0 * solid_angle);
  return {G_val, H_hat};
}

BEMSolver::BEMSolver(BEMSurfaceMesh surface, Real conductivity_k, BEMOptions opts)
    : surface_(std::move(surface)), k_(conductivity_k), opts_(opts) {
  if (surface_.num_panels() <= 0) {
    throw std::invalid_argument("BEMSolver requires a non-empty BEMSurfaceMesh");
  }
  if (k_ <= 0.0) {
    throw std::invalid_argument("BEMSolver requires strictly positive thermal conductivity");
  }
}

void BEMSolver::set_patch_bc(int32_t patch_id, BEMPatchBC bc) {
  patch_bcs_[patch_id] = std::move(bc);
}

void BEMSolver::set_patch_bc(const std::string& patch_name, BEMPatchBC bc) {
  const int32_t pid = surface_.patch_id(patch_name);
  if (pid < 0) {
    throw std::invalid_argument("BEMSolver::set_patch_bc unknown patch: " + patch_name);
  }
  patch_bcs_[pid] = std::move(bc);
}

void BEMSolver::set_conductivity(Real k) {
  if (k <= 0.0) throw std::invalid_argument("Thermal conductivity must be positive");
  k_ = k;
}

int BEMSolver::build_cluster_tree(Index begin, Index end) {
  const int node_id = static_cast<int>(tree_.size());
  tree_.push_back({});
  ClusterNode node;
  node.begin = begin;
  node.end = end;

  const auto& panels = surface_.panels();
  for (Index p = begin; p < end; ++p) {
    const auto& pan = panels[perm_[p]];
    node.bbox.expand(pan.v0);
    node.bbox.expand(pan.v1);
    node.bbox.expand(pan.v2);
  }
  tree_[node_id] = node;

  const Index count = end - begin;
  if (count <= opts_.leaf_size) {
    leaf_nodes_.push_back(node_id);
    return node_id;
  }

  // Normal-cone separation first: on watertight 3D surfaces (mold blocks, channels, cavities),
  // separating panels with strongly opposing normals prevents hollow L-shaped clusters whose
  // AABBs falsely touch across the interior. Once normals are coherent, bisect along the longest
  // centroid bounding-box axis.
  Vec3 n_sum{0.0, 0.0, 0.0};
  Vec3 n_min{1e30, 1e30, 1e30}, n_max{-1e30, -1e30, -1e30};
  Vec3 c_min{1e30, 1e30, 1e30}, c_max{-1e30, -1e30, -1e30};
  for (Index p = begin; p < end; ++p) {
    const auto& pan = panels[perm_[p]];
    n_sum += pan.normal;
    n_min.x = std::min(n_min.x, pan.normal.x);
    n_min.y = std::min(n_min.y, pan.normal.y);
    n_min.z = std::min(n_min.z, pan.normal.z);
    n_max.x = std::max(n_max.x, pan.normal.x);
    n_max.y = std::max(n_max.y, pan.normal.y);
    n_max.z = std::max(n_max.z, pan.normal.z);
    c_min.x = std::min(c_min.x, pan.centroid.x);
    c_min.y = std::min(c_min.y, pan.centroid.y);
    c_min.z = std::min(c_min.z, pan.centroid.z);
    c_max.x = std::max(c_max.x, pan.centroid.x);
    c_max.y = std::max(c_max.y, pan.centroid.y);
    c_max.z = std::max(c_max.z, pan.centroid.z);
  }
  const Real mean_n_len = norm(n_sum) / static_cast<Real>(count);
  Index mid = begin + count / 2;

  if (mean_n_len < 0.85) {
    const Vec3 n_ext = n_max - n_min;
    int n_axis = 0;
    if (n_ext.y >= n_ext.x && n_ext.y >= n_ext.z) n_axis = 1;
    else if (n_ext.z >= n_ext.x && n_ext.z >= n_ext.y) n_axis = 2;

    const Real n_mid_val = (n_axis == 0)
                               ? (0.5 * (n_min.x + n_max.x))
                               : ((n_axis == 1) ? (0.5 * (n_min.y + n_max.y))
                                                : (0.5 * (n_min.z + n_max.z)));
    auto it_part = std::partition(
        perm_.begin() + begin, perm_.begin() + end, [&](Index a) {
          const Vec3& na = panels[a].normal;
          const Real va = (n_axis == 0) ? na.x : ((n_axis == 1) ? na.y : na.z);
          return va < n_mid_val;
        });
    const Index split_idx = static_cast<Index>(it_part - perm_.begin());
    if (split_idx > begin && split_idx < end) {
      mid = split_idx;
    } else {
      std::nth_element(perm_.begin() + begin, perm_.begin() + mid, perm_.begin() + end,
                       [&](Index a, Index b) {
                         const Vec3& na = panels[a].normal;
                         const Vec3& nb = panels[b].normal;
                         const Real va = (n_axis == 0) ? na.x : ((n_axis == 1) ? na.y : na.z);
                         const Real vb = (n_axis == 0) ? nb.x : ((n_axis == 1) ? nb.y : nb.z);
                         return va < vb;
                       });
    }
  } else {
    const Vec3 ext = c_max - c_min;
    int axis = 0;
    if (ext.y >= ext.x && ext.y >= ext.z) axis = 1;
    else if (ext.z >= ext.x && ext.z >= ext.y) axis = 2;

    std::nth_element(perm_.begin() + begin, perm_.begin() + mid, perm_.begin() + end,
                     [&](Index a, Index b) {
                       const Vec3& ca = panels[a].centroid;
                       const Vec3& cb = panels[b].centroid;
                       if (axis == 0) return ca.x < cb.x;
                       if (axis == 1) return ca.y < cb.y;
                       return ca.z < cb.z;
                     });
  }

  const int left_id = build_cluster_tree(begin, mid);
  const int right_id = build_cluster_tree(mid, end);
  tree_[node_id].left = left_id;
  tree_[node_id].right = right_id;
  return node_id;
}

std::pair<Real, Real> BEMSolver::eval_entry(Index perm_i, Index perm_j) const {
  const auto& panels = surface_.panels();
  const Index oi = perm_[perm_i];
  const Index oj = perm_[perm_j];
  const auto& pi = panels[oi];
  const auto& pj = panels[oj];

  if (oi == oj) {
    auto [G_self, H_unused] = integrate_panel_exact(pi.centroid, pj);
    (void)H_unused;
    return {G_self, 0.5};
  }

  const Vec3 diff = pj.centroid - pi.centroid;
  const Real dist = norm(diff);
  const Real ratio = dist / std::max(pj.diameter, 1e-30);

  if (ratio < 3.5) {
    return integrate_panel_exact(pi.centroid, pj);
  }

  if (ratio < 8.0) {
    Real g_sum = 0.0, h_sum = 0.0;
    for (const auto& qp : kDunavant7) {
      const Vec3 y = qp.l0 * pj.v0 + qp.l1 * pj.v1 + qp.l2 * pj.v2;
      const Vec3 r = y - pi.centroid;
      const Real r2 = norm2(r);
      const Real inv_r = 1.0 / std::sqrt(r2);
      g_sum += qp.w * inv_r;
      h_sum -= qp.w * dot(r, pj.normal) * (inv_r / r2);
    }
    const Real scale = kInv4Pi * pj.area;
    return {scale * g_sum, scale * h_sum};
  }

  // Far panel: 3-point degree-2 triangle quadrature (or centroid for very far).
  if (ratio < 20.0) {
    Real g_sum = 0.0, h_sum = 0.0;
    for (const auto& qp : kMidpoint3) {
      const Vec3 y = qp.l0 * pj.v0 + qp.l1 * pj.v1 + qp.l2 * pj.v2;
      const Vec3 r = y - pi.centroid;
      const Real r2 = norm2(r);
      const Real inv_r = 1.0 / std::sqrt(r2);
      g_sum += qp.w * inv_r;
      h_sum -= qp.w * dot(r, pj.normal) * (inv_r / r2);
    }
    const Real scale = kInv4Pi * pj.area;
    return {scale * g_sum, scale * h_sum};
  }

  const Real r2 = norm2(diff);
  const Real inv_r = 1.0 / std::sqrt(r2);
  const Real scale = kInv4Pi * pj.area;
  return {scale * inv_r, -scale * dot(diff, pj.normal) * (inv_r / r2)};
}

void BEMSolver::build_block_tree(int t_node, int s_node) {
  const auto& tn = tree_[t_node];
  const auto& sn = tree_[s_node];
  const int m = tn.end - tn.begin;
  const int n = sn.end - sn.begin;

  const Real diam = std::min(tn.bbox.diameter(), sn.bbox.diameter());
  const Real dist = tn.bbox.dist_to(sn.bbox);
  const bool admissible = opts_.enable_hmatrix && (t_node != s_node) &&
                          (dist > 1e-15) && (diam <= opts_.eta_admissibility * dist) &&
                          (m >= 6 && n >= 6);

  if (admissible) {
    LowRankBlock blk;
    blk.row_begin = tn.begin;
    blk.row_end = tn.end;
    blk.col_begin = sn.begin;
    blk.col_end = sn.end;

    const bool ok_G = aca_compress(
        m, n, opts_.max_aca_rank, opts_.aca_tol,
        [&](int li, int lj) { return eval_entry(tn.begin + li, sn.begin + lj).first; },
        blk.rank_G, blk.U_G, blk.V_G);
    const bool ok_H = aca_compress(
        m, n, opts_.max_aca_rank, opts_.aca_tol,
        [&](int li, int lj) { return eval_entry(tn.begin + li, sn.begin + lj).second; },
        blk.rank_H, blk.U_H, blk.V_H);

    if (ok_G && ok_H) {
      lowrank_blocks_.push_back(std::move(blk));
      return;
    }
  }

  if (tn.is_leaf() && sn.is_leaf()) {
    DenseBlock blk;
    blk.target_node = t_node;
    blk.source_node = s_node;
    blk.row_begin = tn.begin;
    blk.row_end = tn.end;
    blk.col_begin = sn.begin;
    blk.col_end = sn.end;
    blk.G_data.resize(static_cast<size_t>(m) * n);
    blk.H_data.resize(static_cast<size_t>(m) * n);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        const auto [gv, hv] = eval_entry(tn.begin + i, sn.begin + j);
        blk.G_data[static_cast<size_t>(i) * n + j] = gv;
        blk.H_data[static_cast<size_t>(i) * n + j] = hv;
      }
    }
    const int blk_idx = static_cast<int>(dense_blocks_.size());
    dense_blocks_.push_back(std::move(blk));
    if (t_node == s_node) {
      for (size_t li = 0; li < leaf_nodes_.size(); ++li) {
        if (leaf_nodes_[li] == t_node) {
          self_leaf_block_idx_[li] = blk_idx;
          break;
        }
      }
    }
    return;
  }

  // Subdivide the larger cluster (or both if equal).
  if (tn.is_leaf()) {
    build_block_tree(t_node, sn.left);
    build_block_tree(t_node, sn.right);
  } else if (sn.is_leaf()) {
    build_block_tree(tn.left, s_node);
    build_block_tree(tn.right, s_node);
  } else if (tn.bbox.diameter() >= sn.bbox.diameter()) {
    build_block_tree(tn.left, s_node);
    build_block_tree(tn.right, s_node);
  } else {
    build_block_tree(t_node, sn.left);
    build_block_tree(t_node, sn.right);
  }
}

void BEMSolver::build_operators() {
  const Index N = surface_.num_panels();
  perm_.resize(N);
  std::iota(perm_.begin(), perm_.end(), 0);
  tree_.clear();
  leaf_nodes_.clear();
  dense_blocks_.clear();
  lowrank_blocks_.clear();

  build_cluster_tree(0, N);
  inv_perm_.resize(N);
  for (Index p = 0; p < N; ++p) inv_perm_[perm_[p]] = p;

  self_leaf_block_idx_.assign(leaf_nodes_.size(), -1);
  build_block_tree(0, 0);

  // Collect H-matrix compression diagnostics.
  stats_ = {};
  stats_.num_panels = N;
  stats_.num_tree_nodes = static_cast<int>(tree_.size());
  stats_.num_dense_blocks = static_cast<int>(dense_blocks_.size());
  stats_.num_lowrank_blocks = static_cast<int>(lowrank_blocks_.size());
  stats_.dense_entries_uncompressed = static_cast<size_t>(N) * static_cast<size_t>(N);

  size_t entries_G = 0, entries_H = 0;
  for (const auto& db : dense_blocks_) {
    entries_G += db.G_data.size();
    entries_H += db.H_data.size();
  }
  long long rank_sum = 0;
  int rank_cnt = 0;
  for (const auto& lb : lowrank_blocks_) {
    const size_t m = static_cast<size_t>(lb.row_end - lb.row_begin);
    const size_t n = static_cast<size_t>(lb.col_end - lb.col_begin);
    entries_G += static_cast<size_t>(lb.rank_G) * (m + n);
    entries_H += static_cast<size_t>(lb.rank_H) * (m + n);
    stats_.max_rank = std::max({stats_.max_rank, lb.rank_G, lb.rank_H});
    rank_sum += lb.rank_G + lb.rank_H;
    rank_cnt += 2;
  }
  stats_.compressed_entries_G = entries_G;
  stats_.compressed_entries_H = entries_H;
  stats_.avg_rank = (rank_cnt > 0) ? (static_cast<Real>(rank_sum) / rank_cnt) : 0.0;
  stats_.compression_ratio_G =
      static_cast<Real>(entries_G) / std::max<Real>(stats_.dense_entries_uncompressed, 1.0);
  stats_.compression_ratio_H =
      static_cast<Real>(entries_H) / std::max<Real>(stats_.dense_entries_uncompressed, 1.0);
  operators_built_ = true;
}

void BEMSolver::apply_G(const std::vector<Real>& x_perm, std::vector<Real>& y_perm) const {
  const Index N = surface_.num_panels();
  y_perm.assign(N, 0.0);

  for (const auto& db : dense_blocks_) {
    const int m = db.row_end - db.row_begin;
    const int n = db.col_end - db.col_begin;
    for (int i = 0; i < m; ++i) {
      Real sum = 0.0;
      const Real* row = db.G_data.data() + static_cast<size_t>(i) * n;
      for (int j = 0; j < n; ++j) sum += row[j] * x_perm[db.col_begin + j];
      y_perm[db.row_begin + i] += sum;
    }
  }

  std::vector<Real> tmp;
  for (const auto& lb : lowrank_blocks_) {
    const int r = lb.rank_G;
    if (r == 0) continue;
    const int m = lb.row_end - lb.row_begin;
    const int n = lb.col_end - lb.col_begin;
    tmp.assign(r, 0.0);
    for (int j = 0; j < n; ++j) {
      const Real xj = x_perm[lb.col_begin + j];
      const Real* vj = lb.V_G.data() + static_cast<size_t>(j) * r;
      for (int k = 0; k < r; ++k) tmp[k] += vj[k] * xj;
    }
    for (int i = 0; i < m; ++i) {
      const Real* ui = lb.U_G.data() + static_cast<size_t>(i) * r;
      Real sum = 0.0;
      for (int k = 0; k < r; ++k) sum += ui[k] * tmp[k];
      y_perm[lb.row_begin + i] += sum;
    }
  }
}

void BEMSolver::apply_H(const std::vector<Real>& x_perm, std::vector<Real>& y_perm) const {
  const Index N = surface_.num_panels();
  y_perm.assign(N, 0.0);

  for (const auto& db : dense_blocks_) {
    const int m = db.row_end - db.row_begin;
    const int n = db.col_end - db.col_begin;
    for (int i = 0; i < m; ++i) {
      Real sum = 0.0;
      const Real* row = db.H_data.data() + static_cast<size_t>(i) * n;
      for (int j = 0; j < n; ++j) sum += row[j] * x_perm[db.col_begin + j];
      y_perm[db.row_begin + i] += sum;
    }
  }

  std::vector<Real> tmp;
  for (const auto& lb : lowrank_blocks_) {
    const int r = lb.rank_H;
    if (r == 0) continue;
    const int m = lb.row_end - lb.row_begin;
    const int n = lb.col_end - lb.col_begin;
    tmp.assign(r, 0.0);
    for (int j = 0; j < n; ++j) {
      const Real xj = x_perm[lb.col_begin + j];
      const Real* vj = lb.V_H.data() + static_cast<size_t>(j) * r;
      for (int k = 0; k < r; ++k) tmp[k] += vj[k] * xj;
    }
    for (int i = 0; i < m; ++i) {
      const Real* ui = lb.U_H.data() + static_cast<size_t>(i) * r;
      Real sum = 0.0;
      for (int k = 0; k < r; ++k) sum += ui[k] * tmp[k];
      y_perm[lb.row_begin + i] += sum;
    }
  }
}

BEMSolveResult BEMSolver::solve() {
  if (!operators_built_) {
    build_operators();
  }

  const Index N = surface_.num_panels();
  const auto& panels = surface_.panels();
  const Real L_char = std::max(tree_[0].bbox.diameter(), 1e-6);

  // Unified affine BC encoding per permuted panel:
  //   T_j = alpha_j * x_j + beta_j
  //   q_j = gamma_j * x_j + delta_j  (where q = dT/dn = q''_in / k)
  // System: (H * diag(alpha) - G * diag(gamma)) * x = G * delta - H * beta
  std::vector<Real> alpha(N, 1.0), beta(N, 0.0), gamma(N, 0.0), delta(N, 0.0);
  for (Index p = 0; p < N; ++p) {
    const auto& pan = panels[perm_[p]];
    BEMPatchBC bc;
    auto it = patch_bcs_.find(pan.patch_id);
    if (it != patch_bcs_.end()) bc = it->second;

    if (bc.type == BEMBCType::Dirichlet) {
      const Real Tb = bc.temp_fn ? bc.temp_fn(pan.centroid) : bc.temperature_K;
      alpha[p] = 0.0;
      beta[p] = Tb;
      gamma[p] = 1.0 / L_char;  // Scaled unknown x_p = L_char * q_p for O(1) conditioning!
      delta[p] = 0.0;
    } else if (bc.type == BEMBCType::Neumann) {
      const Real q_in = bc.flux_fn ? bc.flux_fn(pan.centroid) : bc.heat_flux_in;
      alpha[p] = 1.0;
      beta[p] = 0.0;
      gamma[p] = 0.0;
      delta[p] = q_in / k_;
    } else {
      Real h = bc.htc;
      Real T_inf = bc.temperature_K;
      if (bc.robin_fn) std::tie(h, T_inf) = bc.robin_fn(pan.centroid);
      alpha[p] = 1.0;
      beta[p] = 0.0;
      gamma[p] = -h / k_;
      delta[p] = (h / k_) * T_inf;
    }
  }

  // Assemble RHS b = G * delta - H * beta.
  std::vector<Real> G_delta, H_beta;
  apply_G(delta, G_delta);
  apply_H(beta, H_beta);
  std::vector<Real> rhs(N);
  for (Index i = 0; i < N; ++i) rhs[i] = G_delta[i] - H_beta[i];

  // Build Leaf-Block-Jacobi preconditioner from self-leaf dense blocks.
  const size_t n_leaves = leaf_nodes_.size();
  struct LeafLU {
    Index begin{0}, end{0};
    std::vector<Real> lu;
    std::vector<int> piv;
  };
  std::vector<LeafLU> precond(n_leaves);
  for (size_t li = 0; li < n_leaves; ++li) {
    const auto& db = dense_blocks_[self_leaf_block_idx_[li]];
    const int m = db.row_end - db.row_begin;
    precond[li].begin = db.row_begin;
    precond[li].end = db.row_end;
    precond[li].lu.resize(static_cast<size_t>(m) * m);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < m; ++j) {
        const size_t idx = static_cast<size_t>(i) * m + j;
        precond[li].lu[idx] =
            db.H_data[idx] * alpha[db.col_begin + j] - db.G_data[idx] * gamma[db.col_begin + j];
      }
    }
    dense_lu_factor(m, precond[li].lu, precond[li].piv);
  }

  auto apply_M = [&](const std::vector<Real>& r, std::vector<Real>& z) {
    z.resize(N);
    for (const auto& lf : precond) {
      const int m = lf.end - lf.begin;
      dense_lu_solve(m, lf.lu, lf.piv, r.data() + lf.begin, z.data() + lf.begin);
    }
  };

  std::vector<Real> tmp_a(N), tmp_g(N), Ha, Gg;
  auto apply_A = [&](const std::vector<Real>& x, std::vector<Real>& y) {
    for (Index i = 0; i < N; ++i) {
      tmp_a[i] = alpha[i] * x[i];
      tmp_g[i] = gamma[i] * x[i];
    }
    apply_H(tmp_a, Ha);
    apply_G(tmp_g, Gg);
    y.resize(N);
    for (Index i = 0; i < N; ++i) y[i] = Ha[i] - Gg[i];
  };

  auto vec_dot = [](const std::vector<Real>& a, const std::vector<Real>& b) -> Real {
    Real s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
  };
  auto vec_norm = [&](const std::vector<Real>& a) -> Real {
    return std::sqrt(std::max(0.0, vec_dot(a, a)));
  };

  // Right-Preconditioned Flexible GMRES(m).
  std::vector<Real> x(N, 0.0);
  // Good initial guess: apply block-Jacobi once.
  apply_M(rhs, x);

  const int m = std::max(1, std::min<int>(opts_.fgmres_restart, N));
  std::vector<std::vector<Real>> V(m + 1, std::vector<Real>(N, 0.0));
  std::vector<std::vector<Real>> Z(m, std::vector<Real>(N, 0.0));
  std::vector<Real> H_hess(static_cast<size_t>(m + 1) * m, 0.0);
  std::vector<Real> cs(m, 0.0), sn(m, 0.0), g_vec(m + 1, 0.0);
  std::vector<Real> r(N, 0.0), w(N, 0.0), Ax(N, 0.0);

  const Real b_norm = std::max(vec_norm(rhs), 1e-30);
  apply_A(x, Ax);
  for (Index i = 0; i < N; ++i) r[i] = rhs[i] - Ax[i];
  Real beta_res = vec_norm(r);

  int total_iters = 0;
  bool converged = (beta_res <= opts_.fgmres_abs_tol || beta_res / b_norm <= opts_.fgmres_rel_tol);

  while (!converged && total_iters < opts_.fgmres_max_iters) {
    const Real inv_beta = 1.0 / std::max(beta_res, 1e-30);
    for (Index i = 0; i < N; ++i) V[0][i] = r[i] * inv_beta;
    std::fill(g_vec.begin(), g_vec.end(), 0.0);
    std::fill(H_hess.begin(), H_hess.end(), 0.0);
    g_vec[0] = beta_res;

    int k_done = 0;
    bool inner_conv = false;

    for (int j = 0; j < m && total_iters < opts_.fgmres_max_iters; ++j) {
      ++total_iters;
      k_done = j + 1;

      apply_M(V[j], Z[j]);
      apply_A(Z[j], w);

      // Modified Gram-Schmidt with re-orthogonalization for rock-solid accuracy.
      for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i <= j; ++i) {
          const Real hij = vec_dot(w, V[i]);
          H_hess[static_cast<size_t>(i) * m + j] += hij;
          for (Index idx = 0; idx < N; ++idx) w[idx] -= hij * V[i][idx];
        }
      }
      const Real h_next = vec_norm(w);
      H_hess[static_cast<size_t>(j + 1) * m + j] = h_next;
      if (h_next > 1e-30) {
        const Real inv_h = 1.0 / h_next;
        for (Index idx = 0; idx < N; ++idx) V[j + 1][idx] = w[idx] * inv_h;
      }

      for (int i = 0; i < j; ++i) {
        const Real h1 = H_hess[static_cast<size_t>(i) * m + j];
        const Real h2 = H_hess[static_cast<size_t>(i + 1) * m + j];
        H_hess[static_cast<size_t>(i) * m + j] = cs[i] * h1 + sn[i] * h2;
        H_hess[static_cast<size_t>(i + 1) * m + j] = -sn[i] * h1 + cs[i] * h2;
      }

      const Real a_g = H_hess[static_cast<size_t>(j) * m + j];
      const Real b_g = H_hess[static_cast<size_t>(j + 1) * m + j];
      const Real den = std::hypot(a_g, b_g);
      if (den > 1e-30) {
        cs[j] = a_g / den;
        sn[j] = b_g / den;
      } else {
        cs[j] = 1.0;
        sn[j] = 0.0;
      }
      H_hess[static_cast<size_t>(j) * m + j] = cs[j] * a_g + sn[j] * b_g;
      H_hess[static_cast<size_t>(j + 1) * m + j] = 0.0;

      const Real gj = g_vec[j];
      g_vec[j] = cs[j] * gj;
      g_vec[j + 1] = -sn[j] * gj;

      const Real est = std::abs(g_vec[j + 1]);
      if (est <= opts_.fgmres_abs_tol || est / b_norm <= opts_.fgmres_rel_tol) {
        inner_conv = true;
        break;
      }
    }

    std::vector<Real> y(k_done, 0.0);
    for (int i = k_done - 1; i >= 0; --i) {
      Real s = g_vec[i];
      for (int j = i + 1; j < k_done; ++j) s -= H_hess[static_cast<size_t>(i) * m + j] * y[j];
      const Real d = H_hess[static_cast<size_t>(i) * m + i];
      y[i] = (std::abs(d) > 1e-30) ? (s / d) : 0.0;
    }
    for (int j = 0; j < k_done; ++j) {
      for (Index idx = 0; idx < N; ++idx) x[idx] += y[j] * Z[j][idx];
    }

    apply_A(x, Ax);
    for (Index i = 0; i < N; ++i) r[i] = rhs[i] - Ax[i];
    beta_res = vec_norm(r);
    if (inner_conv || beta_res <= opts_.fgmres_abs_tol || beta_res / b_norm <= opts_.fgmres_rel_tol) {
      converged = (beta_res <= opts_.fgmres_abs_tol || beta_res / b_norm <= opts_.fgmres_rel_tol);
      break;
    }
  }

  // Unpermute solution back to original panel indexing.
  BEMSolveResult res;
  res.converged = converged;
  res.fgmres_iterations = total_iters;
  res.relative_residual = beta_res / b_norm;
  res.stats = stats_;
  res.panel_temp_K.resize(N);
  res.panel_dTdn.resize(N);
  res.panel_flux_in_W_m2.resize(N);

  Real net_Q = 0.0;
  for (Index p = 0; p < N; ++p) {
    const Index orig = perm_[p];
    const Real T_val = alpha[p] * x[p] + beta[p];
    const Real q_val = gamma[p] * x[p] + delta[p];
    res.panel_temp_K[orig] = T_val;
    res.panel_dTdn[orig] = q_val;
    res.panel_flux_in_W_m2[orig] = k_ * q_val;
    net_Q += k_ * q_val * panels[orig].area;
  }
  res.net_heat_balance_W = net_Q;
  return res;
}

Real BEMSolver::evaluate_interior_temperature(const Vec3& x, const BEMSolveResult& sol) const {
  const auto& panels = surface_.panels();
  Real T_val = 0.0;
  for (Index j = 0; j < surface_.num_panels(); ++j) {
    const auto [G_j, H_hat_j] = integrate_panel_exact(x, panels[j]);
    T_val += G_j * sol.panel_dTdn[j] - H_hat_j * sol.panel_temp_K[j];
  }
  return T_val;
}

BEMPatchSummary BEMSolver::compute_patch_summary(const BEMSolveResult& sol,
                                                 int32_t patch_id) const {
  BEMPatchSummary out;
  out.min_temp_K = std::numeric_limits<Real>::max();
  out.max_temp_K = std::numeric_limits<Real>::lowest();

  const auto& panels = surface_.panels();
  Real T_area = 0.0;
  for (Index i = 0; i < surface_.num_panels(); ++i) {
    if (panels[i].patch_id != patch_id) continue;
    const Real a = panels[i].area;
    const Real Ti = sol.panel_temp_K[i];
    out.area_m2 += a;
    T_area += Ti * a;
    out.total_heat_in_W += sol.panel_flux_in_W_m2[i] * a;
    out.min_temp_K = std::min(out.min_temp_K, Ti);
    out.max_temp_K = std::max(out.max_temp_K, Ti);
  }
  if (out.area_m2 > 1e-30) {
    out.mean_temp_K = T_area / out.area_m2;
    out.mean_flux_in_W_m2 = out.total_heat_in_W / out.area_m2;
  } else {
    out.min_temp_K = 0.0;
    out.max_temp_K = 0.0;
  }
  return out;
}

BEMPatchSummary BEMSolver::compute_patch_summary(const BEMSolveResult& sol,
                                                 const std::string& patch_name) const {
  const int32_t pid = surface_.patch_id(patch_name);
  if (pid < 0) {
    throw std::invalid_argument("BEMSolver::compute_patch_summary unknown patch: " + patch_name);
  }
  return compute_patch_summary(sol, pid);
}

}  // namespace openmold::cooling
