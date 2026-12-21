#pragma once

#include <openmold/linalg/sparse_matrix.hpp>
#include <openmold/mesh/mesh.hpp>
#include <algorithm>
#include <functional>
#include <vector>

namespace openmold::linalg {

struct DiffusionProblem {
  CSRMatrix<Real> A;
  View1D<Real> rhs;
};

/**
 * Assembles the cell-centered FVM elliptic diffusion / Poisson system:
 *   -div(k * grad(phi)) = S(x)
 * on any HybridMesh (Hex, Prism, Tet, Pyramid) using over-relaxed orthogonal flux
 * discretization (|Delta_f| / |d_f|).
 *
 * Patch boundary conditions:
 * - If is_dirichlet_patch(patch_id) is true: phi = dirichlet_value(face_centroid, patch_id)
 * - Otherwise: homogeneous Neumann (zero normal flux)
 */
inline DiffusionProblem assemble_fvm_poisson(
    const mesh::HybridMesh& mesh,
    Real diffusivity,
    const std::function<bool(int32_t)>& is_dirichlet_patch,
    const std::function<Real(const Vec3&, int32_t)>& dirichlet_value,
    const std::function<Real(const Vec3&)>& source_term) {
  const Index n_cells = mesh.num_cells();

  // Mirror geometry needed for assembly on host (Phase 1 moves assembly directly into Kokkos kernels
  // over pre-allocated sparsity graphs; Phase 0 builds exact CSR sparsity from mesh topology).
  auto cf_off = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_face_offsets);
  auto cf_ids = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_faces);
  auto f_own = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_owner);
  auto f_nei = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_neighbor);
  auto f_pat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_patch);
  auto f_dmag = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_delta_mag);
  auto f_dist = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_dist);
  auto f_cx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
  auto f_cy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
  auto f_cz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);

  const auto& c_vol = mesh.host_cell_volumes();
  const auto& c_cx = mesh.host_cell_cx();
  const auto& c_cy = mesh.host_cell_cy();
  const auto& c_cz = mesh.host_cell_cz();

  std::vector<Offset> rp(n_cells + 1, 0);
  std::vector<Index> ci;
  std::vector<Real> val;
  std::vector<Real> h_rhs(n_cells, 0.0);

  ci.reserve(static_cast<size_t>(n_cells) * 7);
  val.reserve(static_cast<size_t>(n_cells) * 7);

  std::vector<std::pair<Index, Real>> row_entries;
  row_entries.reserve(16);

  for (Index c = 0; c < n_cells; ++c) {
    row_entries.clear();
    Real diag = 0.0;
    Real rhs_c = source_term(Vec3{c_cx[c], c_cy[c], c_cz[c]}) * c_vol[c];

    for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
      const Index fid = cf_ids(k);
      const Index own = f_own(fid);
      const Index nei = f_nei(fid);
      const Real trans = diffusivity * f_dmag(fid) / std::max(f_dist(fid), 1e-30);

      if (nei >= 0) {
        const Index other = (own == c) ? nei : own;
        diag += trans;
        row_entries.push_back({other, -trans});
      } else {
        const int32_t pid = f_pat(fid);
        if (is_dirichlet_patch(pid)) {
          const Real phi_b = dirichlet_value(Vec3{f_cx(fid), f_cy(fid), f_cz(fid)}, pid);
          diag += trans;
          rhs_c += trans * phi_b;
        }
      }
    }

    row_entries.push_back({c, diag});
    std::sort(row_entries.begin(), row_entries.end(), [](const auto& a, const auto& b) {
      return a.first < b.first;
    });

    // Merge duplicate neighbor entries if any (possible on degenerate polyhedral faces).
    for (const auto& [col, v] : row_entries) {
      if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[c] && ci.back() == col) {
        val.back() += v;
      } else {
        ci.push_back(col);
        val.push_back(v);
      }
    }
    rp[c + 1] = static_cast<Offset>(ci.size());
    h_rhs[c] = rhs_c;
  }

  DiffusionProblem prob;
  prob.A = CSRMatrix<Real>::from_host(n_cells, n_cells, rp, ci, val);
  prob.rhs = View1D<Real>("poisson_rhs", n_cells);
  auto rhs_m = Kokkos::create_mirror_view(prob.rhs);
  for (Index c = 0; c < n_cells; ++c) rhs_m(c) = h_rhs[c];
  Kokkos::deep_copy(prob.rhs, rhs_m);
  return prob;
}

/**
 * Adds over-relaxed non-orthogonal cross-diffusion deferred correction
 *   rhs_c += sum_f sgn_{c,f} * k * dot(k_f, grad(phi)_f)
 * using Weighted Least-Squares (WLSQ) cell-centered gradients on any HybridMesh.
 * Eliminates non-orthogonal flux errors on slanted tetrahedral faces in hybrid BLM meshes.
 */
inline void add_nonorthogonal_correction(
    const mesh::HybridMesh& mesh,
    Real diffusivity,
    const View1D<Real>& phi,
    const View1D<Real>& base_rhs,
    View1D<Real>& corrected_rhs,
    const std::function<bool(int32_t)>& is_dirichlet_patch,
    const std::function<Real(const Vec3&, int32_t)>& dirichlet_value) {
  const Index n_cells = mesh.num_cells();
  auto phi_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, phi);
  auto base_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, base_rhs);

  auto cf_off = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_face_offsets);
  auto cf_ids = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_faces);
  auto cf_sgn = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_face_signs);
  auto f_own = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_owner);
  auto f_nei = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_neighbor);
  auto f_pat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_patch);
  auto f_cx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
  auto f_cy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
  auto f_cz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);
  auto f_kx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_kx);
  auto f_ky = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_ky);
  auto f_kz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_kz);
  auto f_w = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_weight);

  const auto& c_cx = mesh.host_cell_cx();
  const auto& c_cy = mesh.host_cell_cy();
  const auto& c_cz = mesh.host_cell_cz();

  // 1. Weighted Least-Squares (1/|d|^2) cell-centered gradient reconstruction.
  std::vector<Vec3> grad(n_cells, Vec3{0.0, 0.0, 0.0});
  for (Index c = 0; c < n_cells; ++c) {
    Real m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
    Real r0 = 0, r1 = 0, r2 = 0;
    const Vec3 xc{c_cx[c], c_cy[c], c_cz[c]};
    const Real pc = phi_h(c);

    for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
      const Index fid = cf_ids(k);
      const Index own = f_own(fid);
      const Index nei = f_nei(fid);
      Vec3 dr{};
      Real dphi = 0.0;
      if (nei >= 0) {
        const Index other = (own == c) ? nei : own;
        dr = Vec3{c_cx[other], c_cy[other], c_cz[other]} - xc;
        dphi = phi_h(other) - pc;
      } else {
        const int32_t pid = f_pat(fid);
        if (!is_dirichlet_patch(pid)) continue;
        const Vec3 xf{f_cx(fid), f_cy(fid), f_cz(fid)};
        dr = xf - xc;
        dphi = dirichlet_value(xf, pid) - pc;
      }
      const Real d2 = norm2(dr);
      if (d2 <= 1e-30) continue;
      const Real w = 1.0 / d2;
      m00 += w * dr.x * dr.x;
      m01 += w * dr.x * dr.y;
      m02 += w * dr.x * dr.z;
      m11 += w * dr.y * dr.y;
      m12 += w * dr.y * dr.z;
      m22 += w * dr.z * dr.z;
      r0 += w * dr.x * dphi;
      r1 += w * dr.y * dphi;
      r2 += w * dr.z * dphi;
    }

    // Solve 3x3 symmetric linear system M * grad = r via Cramer's rule.
    const Real c00 = m11 * m22 - m12 * m12;
    const Real c01 = m02 * m12 - m01 * m22;
    const Real c02 = m01 * m12 - m02 * m11;
    const Real c11 = m00 * m22 - m02 * m02;
    const Real c12 = m01 * m02 - m00 * m12;
    const Real c22 = m00 * m11 - m01 * m01;
    const Real det = m00 * c00 + m01 * c01 + m02 * c02;
    if (std::abs(det) > 1e-30) {
      grad[c] = Vec3{
          (c00 * r0 + c01 * r1 + c02 * r2) / det,
          (c01 * r0 + c11 * r1 + c12 * r2) / det,
          (c02 * r0 + c12 * r1 + c22 * r2) / det,
      };
    }
  }

  // 2. Accumulate non-orthogonal flux correction into corrected_rhs.
  auto out_h = Kokkos::create_mirror_view(corrected_rhs);
  for (Index c = 0; c < n_cells; ++c) {
    Real corr = 0.0;
    for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
      const Index fid = cf_ids(k);
      const Real sgn = static_cast<Real>(cf_sgn(k));
      const Vec3 kf{f_kx(fid), f_ky(fid), f_kz(fid)};
      if (norm2(kf) <= 1e-30) continue;

      const Index own = f_own(fid);
      const Index nei = f_nei(fid);
      Vec3 gf{};
      if (nei >= 0) {
        const Real g = f_w(fid);
        gf = g * grad[own] + (1.0 - g) * grad[nei];
      } else {
        if (!is_dirichlet_patch(f_pat(fid))) continue;
        gf = grad[own];
      }
      corr += sgn * diffusivity * dot(kf, gf);
    }
    out_h(c) = base_h(c) + corr;
  }
  Kokkos::deep_copy(corrected_rhs, out_h);
}

}  // namespace openmold::linalg
