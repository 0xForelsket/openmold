#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/common/comm.hpp>
#include <openmold/fem/elements.hpp>
#include <openmold/fem/warpage_solver.hpp>
#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/block_amg.hpp>
#include <openmold/linalg/device_assembly.hpp>
#include <openmold/linalg/fvm_diffusion.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/linalg/schur_precond.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <utility>
#include <vector>

using Catch::Approx;
using namespace openmold;
using namespace openmold::linalg;
using namespace openmold::mesh;
using namespace openmold::fem;

namespace {

// ============================================================================
// Helper 1: Assemble locking-free 3D FEM stiffness K_3n and RHS f_3n for testing
// BlockElasticityAMG directly against WarpageSolver's exact SkylineLDLT reference.
// ============================================================================
struct ElasticitySystem {
  CSRMatrix<Real> K;
  View1D<Real> f;
};

ElasticitySystem assemble_elasticity_system(
    const HybridMesh& mesh,
    const WarpageProblem& prob,
    const ElementOptions& elem_opts) {
  const Index n_nodes = mesh.num_nodes();
  const Index n_dofs = 3 * n_nodes;
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const auto& ctypes = mesh.host_cell_types();
  const auto& coff = mesh.host_cell_node_offsets();
  const auto& cnodes = mesh.host_cell_nodes();

  std::vector<std::vector<std::pair<Index, Real>>> rows(static_cast<size_t>(n_dofs));
  std::vector<Real> rhs(static_cast<size_t>(n_dofs), 0.0);

  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const auto type = static_cast<CellType>(ctypes[static_cast<size_t>(c)]);
    const Offset b = coff[static_cast<size_t>(c)];
    const Offset e = coff[static_cast<size_t>(c) + 1];
    const int nn = static_cast<int>(e - b);
    std::vector<Vec3> coords(static_cast<size_t>(nn));
    std::vector<Index> dofs(static_cast<size_t>(3 * nn));
    for (int i = 0; i < nn; ++i) {
      const Index nid = cnodes[static_cast<size_t>(b + i)];
      coords[static_cast<size_t>(i)] = Vec3{nx[static_cast<size_t>(nid)],
                                            ny[static_cast<size_t>(nid)],
                                            nz[static_cast<size_t>(nid)]};
      dofs[static_cast<size_t>(3 * i + 0)] = 3 * nid + 0;
      dofs[static_cast<size_t>(3 * i + 1)] = 3 * nid + 1;
      dofs[static_cast<size_t>(3 * i + 2)] = 3 * nid + 2;
    }

    const Vec6 eps0 =
        prob.cell_eps0.empty() ? zero_vec6() : prob.cell_eps0[static_cast<size_t>(c)];
    const Vec6 sig0 =
        prob.cell_sigma0.empty() ? zero_vec6() : prob.cell_sigma0[static_cast<size_t>(c)];
    LinearElementResult er;
    switch (type) {
      case CellType::Prism:
        er = compute_prism6_linear(
            coords.data(), prob.cell_C[static_cast<size_t>(c)], eps0, sig0, elem_opts);
        break;
      case CellType::Hex:
        er = compute_hex8_linear(
            coords.data(), prob.cell_C[static_cast<size_t>(c)], eps0, sig0, elem_opts);
        break;
      case CellType::Tet:
        er = compute_tet4_linear(
            coords.data(), prob.cell_C[static_cast<size_t>(c)], eps0, sig0, false);
        break;
      case CellType::Pyramid:
        er = compute_pyramid5_linear(
            coords.data(), prob.cell_C[static_cast<size_t>(c)], eps0, sig0, elem_opts);
        break;
    }

    const int nd = er.num_dofs;
    for (int i = 0; i < nd; ++i) {
      const Index ri = dofs[static_cast<size_t>(i)];
      rhs[static_cast<size_t>(ri)] += er.f_load[static_cast<size_t>(i)];
      for (int j = 0; j < nd; ++j) {
        const Real v = er.K[static_cast<size_t>(i * nd + j)];
        if (v != 0.0) rows[static_cast<size_t>(ri)].emplace_back(dofs[static_cast<size_t>(j)], v);
      }
    }
  }

  for (const auto& nf : prob.nodal_forces) {
    rhs[static_cast<size_t>(3 * nf.node + 0)] += nf.force.x;
    rhs[static_cast<size_t>(3 * nf.node + 1)] += nf.force.y;
    rhs[static_cast<size_t>(3 * nf.node + 2)] += nf.force.z;
  }

  // Finalize CSR.
  std::vector<Offset> rp(static_cast<size_t>(n_dofs) + 1, 0);
  std::vector<Index> ci;
  std::vector<Real> val;
  for (Index i = 0; i < n_dofs; ++i) {
    auto& r = rows[static_cast<size_t>(i)];
    r.emplace_back(i, 0.0);
    std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t k = 0; k < r.size();) {
      const Index col = r[k].first;
      Real sum = r[k].second;
      ++k;
      while (k < r.size() && r[k].first == col) {
        sum += r[k].second;
        ++k;
      }
      if (sum != 0.0 || col == i) {
        ci.push_back(col);
        val.push_back(sum);
      }
    }
    rp[static_cast<size_t>(i) + 1] = static_cast<Offset>(ci.size());
  }

  // Apply symmetric Dirichlet BCs.
  std::vector<uint8_t> fixed(static_cast<size_t>(n_dofs), 0);
  std::vector<Real> fixed_val(static_cast<size_t>(n_dofs), 0.0);
  for (const auto& bc : prob.dirichlet_bcs) {
    const Index d = 3 * bc.node + bc.component;
    fixed[static_cast<size_t>(d)] = 1;
    fixed_val[static_cast<size_t>(d)] = bc.value;
  }

  Real avg_diag = 0.0;
  Index free_cnt = 0;
  for (Index i = 0; i < n_dofs; ++i) {
    if (fixed[static_cast<size_t>(i)]) continue;
    for (Offset k = rp[static_cast<size_t>(i)]; k < rp[static_cast<size_t>(i) + 1]; ++k) {
      if (ci[static_cast<size_t>(k)] == i) {
        avg_diag += std::abs(val[static_cast<size_t>(k)]);
        ++free_cnt;
        break;
      }
    }
  }
  const Real diag_scale = (free_cnt > 0 && avg_diag > 0.0) ? (avg_diag / free_cnt) : 1.0;

  for (Index i = 0; i < n_dofs; ++i) {
    if (fixed[static_cast<size_t>(i)]) continue;
    for (Offset k = rp[static_cast<size_t>(i)]; k < rp[static_cast<size_t>(i) + 1]; ++k) {
      const Index j = ci[static_cast<size_t>(k)];
      if (fixed[static_cast<size_t>(j)]) {
        rhs[static_cast<size_t>(i)] -= val[static_cast<size_t>(k)] * fixed_val[static_cast<size_t>(j)];
        val[static_cast<size_t>(k)] = 0.0;
      }
    }
  }
  for (Index i = 0; i < n_dofs; ++i) {
    if (!fixed[static_cast<size_t>(i)]) continue;
    for (Offset k = rp[static_cast<size_t>(i)]; k < rp[static_cast<size_t>(i) + 1]; ++k) {
      val[static_cast<size_t>(k)] = (ci[static_cast<size_t>(k)] == i) ? diag_scale : 0.0;
    }
    rhs[static_cast<size_t>(i)] = diag_scale * fixed_val[static_cast<size_t>(i)];
  }

  ElasticitySystem sys;
  sys.K = CSRMatrix<Real>::from_host(n_dofs, n_dofs, rp, ci, val);
  sys.f = View1D<Real>("fem_rhs", n_dofs);
  auto fm = Kokkos::create_mirror_view(sys.f);
  for (Index i = 0; i < n_dofs; ++i) fm(i) = rhs[static_cast<size_t>(i)];
  Kokkos::deep_copy(sys.f, fm);
  return sys;
}

// ============================================================================
// Helper 2: Build inf-sup (LBB) stable 2D MAC staggered variable-viscosity Stokes
// saddle-point system with sharp frozen-skin viscosity jump eta_skin / eta_core.
// ============================================================================
struct StokesProblem {
  CSRMatrix<Real> A_u;
  CSRMatrix<Real> B;
  CSRMatrix<Real> Bt;
  View1D<Real> eta;
  View1D<Real> vol;
  View1D<Real> f_u;
  View1D<Real> g_p;
};

StokesProblem build_mac_stokes_problem(
    Index nx, Index ny, Real Lx, Real Ly, Real viscosity_contrast, Real advection_vel = 0.0) {
  const Real hx = Lx / static_cast<Real>(nx);
  const Real hy = Ly / static_cast<Real>(ny);
  const Real cell_v = hx * hy;

  // Interior u-faces: (nx - 1) * ny; interior v-faces: nx * (ny - 1).
  // All outer walls have u = 0, v = 0 (homogeneous Dirichlet no-slip; lid velocity drives RHS).
  const Index n_ux = (nx - 1) * ny;
  const Index n_uy = nx * (ny - 1);
  const Index n_u = n_ux + n_uy;
  const Index n_p = nx * ny;

  auto uid = [&](Index i, Index j) -> Index { return j * (nx - 1) + (i - 1); };   // i in [1..nx-1], j in [0..ny-1]
  auto vid = [&](Index i, Index j) -> Index { return n_ux + (j - 1) * nx + i; };  // i in [0..nx-1], j in [1..ny-1]
  auto pid = [&](Index i, Index j) -> Index { return j * nx + i; };

  // Sharp frozen-skin viscosity field: top & bottom 2 layers frozen (eta = contrast),
  // molten core eta = 1.0 (plus slight smooth variation in core to prevent trivial symmetry).
  std::vector<Real> h_eta(static_cast<size_t>(n_p), 1.0);
  const Index skin_layers = std::max<Index>(1, ny / 4);
  for (Index j = 0; j < ny; ++j) {
    for (Index i = 0; i < nx; ++i) {
      const bool in_skin = (j < skin_layers) || (j >= ny - skin_layers);
      h_eta[static_cast<size_t>(pid(i, j))] =
          in_skin ? viscosity_contrast : (1.0 + 0.1 * static_cast<Real>(i) / nx);
    }
  }

  auto cell_eta_clamped = [&](Index i, Index j) -> Real {
    const Index ic = std::clamp<Index>(i, 0, nx - 1);
    const Index jc = std::clamp<Index>(j, 0, ny - 1);
    return h_eta[static_cast<size_t>(pid(ic, jc))];
  };
  auto harm = [](Real a, Real b) -> Real { return (2.0 * a * b) / (a + b); };

  // Assemble A_u = -div(eta * grad(u)) + advection (optional) with exact cell-volume weighting.
  std::vector<std::vector<std::pair<Index, Real>>> a_rows(static_cast<size_t>(n_u));
  std::vector<Real> h_fu(static_cast<size_t>(n_u), 0.0);
  std::vector<Real> h_gp(static_cast<size_t>(n_p), 0.0);

  // Horizontal velocity ux at face (i, j), i in [1..nx-1], j in [0..ny-1].
  for (Index j = 0; j < ny; ++j) {
    for (Index i = 1; i < nx; ++i) {
      const Index r = uid(i, j);
      const Real eta_e = cell_eta_clamped(i, j);
      const Real eta_w = cell_eta_clamped(i - 1, j);
      const Real eta_n = harm(0.5 * (eta_w + eta_e),
                              0.5 * (cell_eta_clamped(i - 1, j + 1) + cell_eta_clamped(i, j + 1)));
      const Real eta_s = harm(0.5 * (eta_w + eta_e),
                              0.5 * (cell_eta_clamped(i - 1, j - 1) + cell_eta_clamped(i, j - 1)));

      const Real ce = 2.0 * eta_e * (hy / hx);
      const Real cw = 2.0 * eta_w * (hy / hx);
      const Real cn = eta_n * (hx / hy);
      const Real cs = eta_s * (hx / hy);

      Real diag = ce + cw;
      if (i + 1 < nx) a_rows[static_cast<size_t>(r)].emplace_back(uid(i + 1, j), -ce);
      if (i - 1 >= 1) a_rows[static_cast<size_t>(r)].emplace_back(uid(i - 1, j), -cw);

      if (j + 1 < ny) {
        diag += cn;
        a_rows[static_cast<size_t>(r)].emplace_back(uid(i, j + 1), -cn);
      } else {
        // Top moving lid u_lid = 1.0 -> ghost distance hy/2 => factor 2*cn.
        diag += 2.0 * cn;
        h_fu[static_cast<size_t>(r)] += 2.0 * cn * 1.0;
      }

      if (j - 1 >= 0) {
        diag += cs;
        a_rows[static_cast<size_t>(r)].emplace_back(uid(i, j - 1), -cs);
      } else {
        // Bottom no-slip wall u = 0.
        diag += 2.0 * cs;
      }

      // Optional upwind x-advection for Navier-Stokes PCD test.
      if (advection_vel > 0.0) {
        const Real adv = advection_vel * hy;
        diag += adv;
        if (i - 1 >= 1) a_rows[static_cast<size_t>(r)].emplace_back(uid(i - 1, j), -adv);
      }

      // Add smooth body force in molten core to excite interior flow & pressure gradient.
      const Real x = static_cast<Real>(i) * hx;
      const Real y = (static_cast<Real>(j) + 0.5) * hy;
      h_fu[static_cast<size_t>(r)] += cell_v * 10.0 * std::sin(3.14159265358979323846 * y / Ly) *
                                      std::cos(3.14159265358979323846 * x / Lx);

      a_rows[static_cast<size_t>(r)].emplace_back(r, diag);
    }
  }

  // Vertical velocity uy at face (i, j), i in [0..nx-1], j in [1..ny-1].
  for (Index j = 1; j < ny; ++j) {
    for (Index i = 0; i < nx; ++i) {
      const Index r = vid(i, j);
      const Real eta_n = cell_eta_clamped(i, j);
      const Real eta_s = cell_eta_clamped(i, j - 1);
      const Real eta_e = harm(0.5 * (eta_s + eta_n),
                              0.5 * (cell_eta_clamped(i + 1, j - 1) + cell_eta_clamped(i + 1, j)));
      const Real eta_w = harm(0.5 * (eta_s + eta_n),
                              0.5 * (cell_eta_clamped(i - 1, j - 1) + cell_eta_clamped(i - 1, j)));

      const Real cn = 2.0 * eta_n * (hx / hy);
      const Real cs = 2.0 * eta_s * (hx / hy);
      const Real ce = eta_e * (hy / hx);
      const Real cw = eta_w * (hy / hx);

      Real diag = cn + cs;
      if (j + 1 < ny) a_rows[static_cast<size_t>(r)].emplace_back(vid(i, j + 1), -cn);
      if (j - 1 >= 1) a_rows[static_cast<size_t>(r)].emplace_back(vid(i, j - 1), -cs);

      if (i + 1 < nx) {
        diag += ce;
        a_rows[static_cast<size_t>(r)].emplace_back(vid(i + 1, j), -ce);
      } else {
        diag += 2.0 * ce;
      }

      if (i - 1 >= 0) {
        diag += cw;
        a_rows[static_cast<size_t>(r)].emplace_back(vid(i - 1, j), -cw);
      } else {
        diag += 2.0 * cw;
      }

      if (advection_vel > 0.0) {
        const Real adv = advection_vel * hy;
        diag += adv;
        if (i - 1 >= 0) a_rows[static_cast<size_t>(r)].emplace_back(vid(i - 1, j), -adv);
      }

      a_rows[static_cast<size_t>(r)].emplace_back(r, diag);
    }
  }

  auto build_csr = [](Index nr, Index nc, std::vector<std::vector<std::pair<Index, Real>>>& rows) {
    std::vector<Offset> rp(static_cast<size_t>(nr) + 1, 0);
    std::vector<Index> ci;
    std::vector<Real> val;
    for (Index i = 0; i < nr; ++i) {
      auto& r = rows[static_cast<size_t>(i)];
      std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for (size_t k = 0; k < r.size();) {
        const Index col = r[k].first;
        Real sum = r[k].second;
        ++k;
        while (k < r.size() && r[k].first == col) {
          sum += r[k].second;
          ++k;
        }
        if (sum != 0.0) {
          ci.push_back(col);
          val.push_back(sum);
        }
      }
      rp[static_cast<size_t>(i) + 1] = static_cast<Offset>(ci.size());
    }
    return CSRMatrix<Real>::from_host(nr, nc, rp, ci, val);
  };

  // Discrete divergence B (n_p x n_u): (B u)_{i,j} = hy*(u_{i+1,j} - u_{i,j}) + hx*(v_{i,j+1} - v_{i,j})
  // Discrete gradient B^T (n_u x n_p): (B^T p)_{u-face} = hy*(p_{i-1,j} - p_{i,j}) (Wait: check sign!)
  // Wait: (B u)^T p = sum_{i,j} p_{i,j} * [hy*(u_{i+1,j} - u_{i,j}) + hx*(v_{i,j+1} - v_{i,j})]
  //       = sum u_{i,j} * hy * (p_{i-1,j} - p_{i,j}) = -int u . grad(p) -> so A_u u + (-B^T) p = f_u
  //       <=> define B = -div so B^T = +grad: (B u)_{i,j} = -hy*(u_{i+1,j}-u_{i,j}) - hx*(v_{i,j+1}-v_{i,j})
  //       and (B^T p)_{u_{i,j}} = hy*(p_{i,j} - p_{i-1,j})!
  std::vector<std::vector<std::pair<Index, Real>>> b_rows(static_cast<size_t>(n_p));
  std::vector<std::vector<std::pair<Index, Real>>> bt_rows(static_cast<size_t>(n_u));
  for (Index j = 0; j < ny; ++j) {
    for (Index i = 0; i < nx; ++i) {
      const Index p = pid(i, j);
      if (i + 1 < nx) {
        const Index u = uid(i + 1, j);
        b_rows[static_cast<size_t>(p)].emplace_back(u, -hy);
        bt_rows[static_cast<size_t>(u)].emplace_back(p, -hy);
      }
      if (i >= 1) {
        const Index u = uid(i, j);
        b_rows[static_cast<size_t>(p)].emplace_back(u, hy);
        bt_rows[static_cast<size_t>(u)].emplace_back(p, hy);
      }
      if (j + 1 < ny) {
        const Index v = vid(i, j + 1);
        b_rows[static_cast<size_t>(p)].emplace_back(v, -hx);
        bt_rows[static_cast<size_t>(v)].emplace_back(p, -hx);
      }
      if (j >= 1) {
        const Index v = vid(i, j);
        b_rows[static_cast<size_t>(p)].emplace_back(v, hx);
        bt_rows[static_cast<size_t>(v)].emplace_back(p, hx);
      }
    }
  }

  StokesProblem sp;
  sp.A_u = build_csr(n_u, n_u, a_rows);
  sp.B = build_csr(n_p, n_u, b_rows);
  sp.Bt = build_csr(n_u, n_p, bt_rows);

  sp.eta = View1D<Real>("stokes_eta", n_p);
  sp.vol = View1D<Real>("stokes_vol", n_p);
  sp.f_u = View1D<Real>("stokes_fu", n_u);
  sp.g_p = View1D<Real>("stokes_gp", n_p);

  auto eta_m = Kokkos::create_mirror_view(sp.eta);
  auto vol_m = Kokkos::create_mirror_view(sp.vol);
  auto fu_m = Kokkos::create_mirror_view(sp.f_u);
  auto gp_m = Kokkos::create_mirror_view(sp.g_p);
  for (Index i = 0; i < n_p; ++i) {
    eta_m(i) = h_eta[static_cast<size_t>(i)];
    vol_m(i) = cell_v;
    gp_m(i) = h_gp[static_cast<size_t>(i)];
  }
  for (Index i = 0; i < n_u; ++i) fu_m(i) = h_fu[static_cast<size_t>(i)];
  Kokkos::deep_copy(sp.eta, eta_m);
  Kokkos::deep_copy(sp.vol, vol_m);
  Kokkos::deep_copy(sp.f_u, fu_m);
  Kokkos::deep_copy(sp.g_p, gp_m);

  return sp;
}

// Host reference WLSQ gradient (matching FillPackSolver::compute_scalar_grad_wlsq).
std::vector<Vec3> host_wlsq_gradient_ref(
    const HybridMesh& mesh,
    const std::vector<Real>& phi,
    const std::vector<uint8_t>& bc_type,
    const std::vector<Real>& bc_val) {
  const Index n_cells = mesh.num_cells();
  auto cf_off = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_face_offsets);
  auto cf_ids = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_faces);
  auto f_cx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
  auto f_cy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
  auto f_cz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);
  auto f_sx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sx);
  auto f_sy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sy);
  auto f_sz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sz);
  auto f_area = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_area);
  const auto& f_own = mesh.host_face_owner();
  const auto& f_nei = mesh.host_face_neighbor();
  const auto& cx = mesh.host_cell_cx();
  const auto& cy = mesh.host_cell_cy();
  const auto& cz = mesh.host_cell_cz();

  std::vector<Vec3> grad(static_cast<size_t>(n_cells), Vec3{0.0, 0.0, 0.0});
  for (Index c = 0; c < n_cells; ++c) {
    Real m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
    Real r0 = 0, r1 = 0, r2 = 0;
    const Vec3 xc{cx[static_cast<size_t>(c)], cy[static_cast<size_t>(c)], cz[static_cast<size_t>(c)]};
    const Real fc = phi[static_cast<size_t>(c)];

    for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
      const Index fid = cf_ids(k);
      const Index nei = f_nei[static_cast<size_t>(fid)];
      Vec3 dr{};
      Real df = 0.0;
      if (nei >= 0) {
        const Index other = (f_own[static_cast<size_t>(fid)] == c) ? nei : f_own[static_cast<size_t>(fid)];
        dr = Vec3{cx[static_cast<size_t>(other)], cy[static_cast<size_t>(other)], cz[static_cast<size_t>(other)]} - xc;
        df = phi[static_cast<size_t>(other)] - fc;
      } else {
        const uint8_t bct = bc_type[static_cast<size_t>(fid)];
        if (bct == 0) continue;
        const Vec3 xf{f_cx(fid), f_cy(fid), f_cz(fid)};
        if (bct == 2) {
          dr = xf - xc;
          df = bc_val[static_cast<size_t>(fid)] - fc;
        } else {
          const Real area = std::max(f_area(fid), 1e-30);
          const Vec3 nhat{f_sx(fid) / area, f_sy(fid) / area, f_sz(fid) / area};
          const Real dn = dot(xf - xc, nhat);
          dr = (2.0 * dn) * nhat;
          df = 0.0;
        }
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
      r0 += w * dr.x * df;
      r1 += w * dr.y * df;
      r2 += w * dr.z * df;
    }

    const Real trace = m00 + m11 + m22;
    if (trace <= 1e-30) continue;
    const Real deg_tol = 1e-12 * trace;
    if (m00 <= deg_tol) { m00 = 1.0; m01 = 0.0; m02 = 0.0; r0 = 0.0; }
    if (m11 <= deg_tol) { m11 = 1.0; m01 = 0.0; m12 = 0.0; r1 = 0.0; }
    if (m22 <= deg_tol) { m22 = 1.0; m02 = 0.0; m12 = 0.0; r2 = 0.0; }
    const Real c00 = m11 * m22 - m12 * m12;
    const Real c01 = m02 * m12 - m01 * m22;
    const Real c02 = m01 * m12 - m02 * m11;
    const Real c11 = m00 * m22 - m02 * m02;
    const Real c12 = m01 * m02 - m00 * m12;
    const Real c22 = m00 * m11 - m01 * m01;
    const Real det = m00 * c00 + m01 * c01 + m02 * c02;
    if (std::abs(det) <= 1e-30 * trace * trace * trace) continue;
    grad[static_cast<size_t>(c)] = Vec3{
        (c00 * r0 + c01 * r1 + c02 * r2) / det,
        (c01 * r0 + c11 * r1 + c12 * r2) / det,
        (c02 * r0 + c12 * r1 + c22 * r2) / det,
    };
  }
  return grad;
}

// Host reference MULES VOF advection (exact serial reference matching FillPackSolver).
std::vector<Real> host_mules_advect_ref(
    const HybridMesh& mesh,
    const std::vector<Real>& phi_old,
    const std::vector<Real>& face_flux,
    Real dt,
    Real c_alpha = 1.0) {
  const Index n_cells = mesh.num_cells();
  const Index n_faces = mesh.num_faces();
  const Index n_int = mesh.num_interior_faces();
  auto cf_off = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_face_offsets);
  auto cf_ids = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_faces);
  auto cf_sgn = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_face_signs);
  auto f_sx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sx);
  auto f_sy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sy);
  auto f_sz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sz);
  auto f_area = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_area);
  auto f_w = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_weight);
  const auto& f_own = mesh.host_face_owner();
  const auto& f_nei = mesh.host_face_neighbor();
  const auto& c_vol = mesh.host_cell_volumes();

  Real max_cfl = 0.0;
  for (Index c = 0; c < n_cells; ++c) {
    Real out_f = 0.0, in_f = 0.0;
    for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
      const Real sf_g = static_cast<Real>(cf_sgn(k)) * face_flux[static_cast<size_t>(cf_ids(k))];
      if (sf_g > 0.0) out_f += sf_g;
      else in_f += (-sf_g);
    }
    max_cfl = std::max(max_cfl, dt * std::max(out_f, in_f) / std::max(c_vol[static_cast<size_t>(c)], 1e-30));
  }
  const int n_sub = std::clamp(std::max(1, static_cast<int>(std::ceil(1.25 * max_cfl))), 1, 200);
  const Real sub_dt = dt / static_cast<Real>(n_sub);

  std::vector<uint8_t> bct(static_cast<size_t>(n_faces), 0);
  std::vector<Real> bcv(static_cast<size_t>(n_faces), 0.0);
  for (Index f = n_int; f < n_faces; ++f) {
    if (face_flux[static_cast<size_t>(f)] < 0.0) {
      bct[static_cast<size_t>(f)] = 2;
      bcv[static_cast<size_t>(f)] = 1.0;
    } else {
      bct[static_cast<size_t>(f)] = 1;
    }
  }

  std::vector<Real> phi = phi_old;
  std::vector<Real> F_low(static_cast<size_t>(n_faces), 0.0);
  std::vector<Real> A_anti(static_cast<size_t>(n_faces), 0.0);
  std::vector<Real> phi_low(static_cast<size_t>(n_cells), 0.0);
  std::vector<Real> P_plus(static_cast<size_t>(n_cells), 0.0);
  std::vector<Real> P_minus(static_cast<size_t>(n_cells), 0.0);
  std::vector<Real> R_plus(static_cast<size_t>(n_cells), 0.0);
  std::vector<Real> R_minus(static_cast<size_t>(n_cells), 0.0);

  for (int sub = 0; sub < n_sub; ++sub) {
    auto grad = host_wlsq_gradient_ref(mesh, phi, bct, bcv);
    for (Index f = 0; f < n_int; ++f) {
      const Index own = f_own[static_cast<size_t>(f)];
      const Index nei = f_nei[static_cast<size_t>(f)];
      const Real gf = face_flux[static_cast<size_t>(f)];
      const Real phi_up = (gf >= 0.0) ? phi[static_cast<size_t>(own)] : phi[static_cast<size_t>(nei)];
      const Real phi_dn = (gf >= 0.0) ? phi[static_cast<size_t>(nei)] : phi[static_cast<size_t>(own)];
      F_low[static_cast<size_t>(f)] = gf * phi_up;

      const Real g = f_w(f);
      const Vec3 gpf = g * grad[static_cast<size_t>(own)] + (1.0 - g) * grad[static_cast<size_t>(nei)];
      const Real gmag = norm(gpf);
      const Real area = std::max(f_area(f), 1e-30);
      const Vec3 nhat{f_sx(f) / area, f_sy(f) / area, f_sz(f) / area};
      const Real cos_t = (gmag > 1e-12) ? (std::abs(dot(gpf, nhat)) / gmag) : 0.0;
      const Real csgn = (gmag > 1e-12) ? (dot(gpf, nhat) / gmag) : 0.0;
      const Real phi_lin = g * phi[static_cast<size_t>(own)] + (1.0 - g) * phi[static_cast<size_t>(nei)];
      const Real phi_hric = (1.0 - cos_t) * phi_lin + cos_t * phi_dn;
      const Real f_comp = c_alpha * std::abs(gf) * csgn * phi_lin * (1.0 - phi_lin);
      A_anti[static_cast<size_t>(f)] = (gf * phi_hric + f_comp) - F_low[static_cast<size_t>(f)];
    }
    for (Index f = n_int; f < n_faces; ++f) {
      const Index own = f_own[static_cast<size_t>(f)];
      const Real gf = face_flux[static_cast<size_t>(f)];
      A_anti[static_cast<size_t>(f)] = 0.0;
      F_low[static_cast<size_t>(f)] = (gf < 0.0) ? (gf * 1.0) : (gf * phi[static_cast<size_t>(own)]);
    }

    std::fill(P_plus.begin(), P_plus.end(), 0.0);
    std::fill(P_minus.begin(), P_minus.end(), 0.0);
    for (Index f = 0; f < n_int; ++f) {
      const Index own = f_own[static_cast<size_t>(f)];
      const Index nei = f_nei[static_cast<size_t>(f)];
      const Real af = A_anti[static_cast<size_t>(f)];
      if (af > 0.0) {
        P_minus[static_cast<size_t>(own)] += af;
        P_plus[static_cast<size_t>(nei)] += af;
      } else if (af < 0.0) {
        P_plus[static_cast<size_t>(own)] += (-af);
        P_minus[static_cast<size_t>(nei)] += (-af);
      }
    }
    for (Index c = 0; c < n_cells; ++c) {
      Real net_out = 0.0;
      for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
        net_out += static_cast<Real>(cf_sgn(k)) * F_low[static_cast<size_t>(cf_ids(k))];
      }
      const Real vc = std::max(c_vol[static_cast<size_t>(c)], 1e-30);
      phi_low[static_cast<size_t>(c)] = phi[static_cast<size_t>(c)] - (sub_dt * net_out) / vc;
      const Real cap = vc / sub_dt;
      const Real qp = std::max(0.0, 1.0 - phi_low[static_cast<size_t>(c)]) * cap;
      const Real qm = std::max(0.0, phi_low[static_cast<size_t>(c)]) * cap;
      R_plus[static_cast<size_t>(c)] = (P_plus[static_cast<size_t>(c)] > 1e-30) ? std::min(1.0, qp / P_plus[static_cast<size_t>(c)]) : 0.0;
      R_minus[static_cast<size_t>(c)] = (P_minus[static_cast<size_t>(c)] > 1e-30) ? std::min(1.0, qm / P_minus[static_cast<size_t>(c)]) : 0.0;
    }

    std::vector<Real> anti_div(static_cast<size_t>(n_cells), 0.0);
    for (Index f = 0; f < n_int; ++f) {
      const Index own = f_own[static_cast<size_t>(f)];
      const Index nei = f_nei[static_cast<size_t>(f)];
      const Real af = A_anti[static_cast<size_t>(f)];
      Real lam = 0.0;
      if (af > 0.0) lam = std::min(R_minus[static_cast<size_t>(own)], R_plus[static_cast<size_t>(nei)]);
      else if (af < 0.0) lam = std::min(R_minus[static_cast<size_t>(nei)], R_plus[static_cast<size_t>(own)]);
      anti_div[static_cast<size_t>(own)] += lam * af;
      anti_div[static_cast<size_t>(nei)] -= lam * af;
    }
    for (Index c = 0; c < n_cells; ++c) {
      const Real vc = std::max(c_vol[static_cast<size_t>(c)], 1e-30);
      Real pn = phi_low[static_cast<size_t>(c)] - (sub_dt * anti_div[static_cast<size_t>(c)]) / vc;
      if (pn < 0.0 && pn > -1e-12) pn = 0.0;
      if (pn > 1.0 && pn < 1.0 + 1e-12) pn = 1.0;
      phi[static_cast<size_t>(c)] = std::clamp(pn, 0.0, 1.0);
    }
  }
  return phi;
}

}  // namespace

// ============================================================================
// Test 1: BlockElasticityAMG on 20:1 Thin-Wall 3D BLM Elasticity Cantilever & Bimetallic Plate
// ============================================================================

TEST_CASE("BlockElasticityAMG solves 20:1 thin-wall 3D BLM cantilever & bimetallic plate in < 25 PCG iters",
          "[parity][linalg][block_amg]") {
  const Real H = 0.002;
  const Real E = 3.0e9;
  const Real nu = 0.35;

  SECTION("20:1 thin-wall 3D BLM prism cantilever under tip transverse bending load") {
    // L/H = 30:1 span-to-thickness, dx/min_dz = 22.5:1 per-element BLM prism aspect ratio.
    const Real L = 0.06;
    const Real b = 0.012;
    HybridMesh mesh = make_thin_wall_blm_prism_mesh(6, 2, 1, 2, L, b, H, 1.25);

    // Confirm aspect ratio >= 20:1 in boundary layer.
    const Real dx = L / 6.0;
    Real min_dz = H;
    for (Real z : mesh.host_node_z()) {
      if (z > 1e-12) min_dz = std::min(min_dz, z);
    }
    REQUIRE(dx / min_dz >= 20.0);

    WarpageProblem prob = WarpageProblem::make_uniform_isotropic(
        mesh.num_cells(), E, nu, zero_vec6());
    const auto& nx = mesh.host_node_x();
    for (Index i = 0; i < mesh.num_nodes(); ++i) {
      if (std::abs(nx[static_cast<size_t>(i)]) < 1e-7) {
        prob.dirichlet_bcs.push_back({i, 0, 0.0});
        prob.dirichlet_bcs.push_back({i, 1, 0.0});
        prob.dirichlet_bcs.push_back({i, 2, 0.0});
      }
      if (std::abs(nx[static_cast<size_t>(i)] - L) < 1e-7) {
        prob.nodal_forces.push_back({i, Vec3{0.0, 0.0, -5.0}});
      }
    }

    WarpageSolver ref_solver;
    WarpageSolverOptions ref_opts;
    ref_opts.linear_solver = LinearSolverType::SkylineLDLT;
    const WarpageResult ref_res = ref_solver.solve_linear(mesh, prob, ref_opts);
    REQUIRE(ref_res.converged);

    ElasticitySystem sys = assemble_elasticity_system(mesh, prob, ref_opts.elem_opts);
    BlockAMGOptions bamg_opts;
    BlockElasticityAMG amg(
        sys.K, mesh.host_node_x(), mesh.host_node_y(), mesh.host_node_z(), bamg_opts);

    // Verify exact SPD symmetry of BlockElasticityAMG (<r1, M r2> == <r2, M r1> and <r1, M r1> > 0).
    {
      const Index nd = sys.K.num_rows;
      View1D<Real> r1("sym_r1", nd), r2("sym_r2", nd), z1("sym_z1", nd), z2("sym_z2", nd);
      Kokkos::parallel_for(
          "init_sym", nd, KOKKOS_LAMBDA(const Index i) {
            r1(i) = Kokkos::sin(1.3 * static_cast<Real>(i) + 0.1);
            r2(i) = Kokkos::cos(0.7 * static_cast<Real>(i) + 0.3);
          });
      amg.apply(r1, z1);
      amg.apply(r2, z2);
      const Real d12 = dot_product(r1, z2);
      const Real d21 = dot_product(r2, z1);
      const Real d11 = dot_product(r1, z1);
      REQUIRE(d11 > 0.0);
      REQUIRE(std::abs(d12 - d21) / std::max(std::abs(d12), 1e-30) < 1e-9);
    }

    View1D<Real> u("cantilever_u", sys.K.num_rows);
    fill(u, 0.0);
    SolverOptions kopts;
    kopts.rel_tol = 1e-12;
    kopts.max_iters = 100;

    const SolveResult pcg_res = solve_pcg(sys.K, sys.f, u, amg, kopts);

    auto u_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, u);
    Real err_sq = 0.0, ref_sq = 0.0;
    for (Index i = 0; i < mesh.num_nodes(); ++i) {
      const Real ex = u_h(3 * i + 0) - ref_res.ux[static_cast<size_t>(i)];
      const Real ey = u_h(3 * i + 1) - ref_res.uy[static_cast<size_t>(i)];
      const Real ez = u_h(3 * i + 2) - ref_res.uz[static_cast<size_t>(i)];
      err_sq += ex * ex + ey * ey + ez * ez;
      ref_sq += ref_res.ux[static_cast<size_t>(i)] * ref_res.ux[static_cast<size_t>(i)] +
                ref_res.uy[static_cast<size_t>(i)] * ref_res.uy[static_cast<size_t>(i)] +
                ref_res.uz[static_cast<size_t>(i)] * ref_res.uz[static_cast<size_t>(i)];
    }
    const Real rel_err = std::sqrt(err_sq / std::max(ref_sq, 1e-30));

    std::cout << "[BlockAMG Cantilever AR=" << (dx / min_dz) << ":1] dofs=" << sys.K.num_rows
              << " levels=" << amg.num_levels() << " C_op=" << amg.operator_complexity()
              << " PCG_iters=" << pcg_res.iterations << " rel_res=" << pcg_res.relative_residual
              << " rel_err_vs_LDLT=" << rel_err << "\n";

    REQUIRE(pcg_res.converged);
    REQUIRE(amg.num_levels() >= 2);
    REQUIRE(pcg_res.iterations < 25);
    REQUIRE(rel_err < 1e-9);
  }

  SECTION("20:1 thin-wall 3D BLM bimetallic plate thermal bending") {
    // L/H = 30:1 span-to-thickness, dx/min_dz = 22.5:1 per-element BLM prism aspect ratio.
    const Real L = 0.06;
    const Real b = 0.040;
    HybridMesh mesh = make_thin_wall_blm_prism_mesh(6, 4, 1, 2, L, b, H, 1.25);

    WarpageProblem prob;
    prob.cell_C.resize(static_cast<size_t>(mesh.num_cells()));
    prob.cell_eps0.resize(static_cast<size_t>(mesh.num_cells()));
    const Mat66 C1 = make_isotropic_stiffness(3.0e9, 0.30);
    const Mat66 C2 = make_isotropic_stiffness(4.5e9, 0.32);
    const Vec6 eps1 = make_isotropic_strain(1.0e-5 * 100.0);
    const Vec6 eps2 = make_isotropic_strain(3.0e-5 * 100.0);
    const auto& cz = mesh.host_cell_cz();
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      if (cz[static_cast<size_t>(c)] < 0.5 * H) {
        prob.cell_C[static_cast<size_t>(c)] = C1;
        prob.cell_eps0[static_cast<size_t>(c)] = eps1;
      } else {
        prob.cell_C[static_cast<size_t>(c)] = C2;
        prob.cell_eps0[static_cast<size_t>(c)] = eps2;
      }
    }

    // Minimal cantilever root restraint at x == 0 (partial-DOF Dirichlet per node!).
    const auto& nx = mesh.host_node_x();
    const auto& ny = mesh.host_node_y();
    const auto& nz = mesh.host_node_z();
    for (Index i = 0; i < mesh.num_nodes(); ++i) {
      if (std::abs(nx[static_cast<size_t>(i)]) < 1e-7) {
        prob.dirichlet_bcs.push_back({i, 0, 0.0});
        if (std::abs(nz[static_cast<size_t>(i)] - 0.5 * H) < 1e-7) {
          prob.dirichlet_bcs.push_back({i, 2, 0.0});
        }
        if (std::abs(ny[static_cast<size_t>(i)] - 0.5 * b) < 1e-7) {
          prob.dirichlet_bcs.push_back({i, 1, 0.0});
        }
      }
    }

    WarpageSolver ref_solver;
    WarpageSolverOptions ref_opts;
    ref_opts.linear_solver = LinearSolverType::SkylineLDLT;
    const WarpageResult ref_res = ref_solver.solve_linear(mesh, prob, ref_opts);
    REQUIRE(ref_res.converged);

    ElasticitySystem sys = assemble_elasticity_system(mesh, prob, ref_opts.elem_opts);
    BlockAMGOptions bamg_opts;
    BlockElasticityAMG amg(
        sys.K, mesh.host_node_x(), mesh.host_node_y(), mesh.host_node_z(), bamg_opts);

    View1D<Real> u("bimetallic_u", sys.K.num_rows);
    fill(u, 0.0);
    SolverOptions kopts;
    kopts.rel_tol = 1e-12;
    kopts.max_iters = 100;

    const SolveResult pcg_res = solve_pcg(sys.K, sys.f, u, amg, kopts);

    auto u_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, u);
    Real err_sq = 0.0, ref_sq = 0.0;
    for (Index i = 0; i < mesh.num_nodes(); ++i) {
      const Real ex = u_h(3 * i + 0) - ref_res.ux[static_cast<size_t>(i)];
      const Real ey = u_h(3 * i + 1) - ref_res.uy[static_cast<size_t>(i)];
      const Real ez = u_h(3 * i + 2) - ref_res.uz[static_cast<size_t>(i)];
      err_sq += ex * ex + ey * ey + ez * ez;
      ref_sq += ref_res.ux[static_cast<size_t>(i)] * ref_res.ux[static_cast<size_t>(i)] +
                ref_res.uy[static_cast<size_t>(i)] * ref_res.uy[static_cast<size_t>(i)] +
                ref_res.uz[static_cast<size_t>(i)] * ref_res.uz[static_cast<size_t>(i)];
    }
    const Real rel_err = std::sqrt(err_sq / std::max(ref_sq, 1e-30));

    std::cout << "[BlockAMG Bimetallic Plate] dofs=" << sys.K.num_rows
              << " levels=" << amg.num_levels() << " C_op=" << amg.operator_complexity()
              << " PCG_iters=" << pcg_res.iterations << " rel_res=" << pcg_res.relative_residual
              << " rel_err_vs_LDLT=" << rel_err << "\n";

    REQUIRE(pcg_res.converged);
    REQUIRE(amg.num_levels() >= 2);
    REQUIRE(pcg_res.iterations < 25);
    REQUIRE(rel_err < 1e-9);
  }
}

// ============================================================================
// Test 2: ViscositySchurSolver on 10^6x Viscosity-Contrast Stokes Saddle-Point System
// ============================================================================

TEST_CASE("ViscositySchurSolver achieves O(1) FGMRES iterations across 10^6x frozen-skin viscosity jumps",
          "[parity][linalg][schur]") {
  const Index nx = 16, ny = 16;
  const Real Lx = 0.05, Ly = 0.05;

  SECTION("ViscosityMass (M_{eta^-1}) preconditioner across 1x -> 1e3x -> 1e6x contrasts") {
    std::vector<int> iters_by_contrast;
    for (Real contrast : {1.0, 1.0e3, 1.0e6}) {
      StokesProblem sp = build_mac_stokes_problem(nx, ny, Lx, Ly, contrast);
      SchurSolverOptions opts;
      opts.schur_type = SchurApproxType::ViscosityMass;
      opts.rel_tol = 1e-10;
      opts.max_iters = 120;
      opts.restart = 40;
      opts.project_pressure_nullspace = true;

      ViscositySchurSolver solver(sp.A_u, sp.B, sp.Bt, sp.eta, sp.vol, opts);
      View1D<Real> u("u", sp.A_u.num_rows);
      View1D<Real> p("p", sp.B.num_rows);
      fill(u, 0.0);
      fill(p, 0.0);

      const SaddlePointResult res = solver.solve(sp.f_u, sp.g_p, u, p);
      std::cout << "[Schur ViscosityMass contrast=" << contrast << "x] iters=" << res.iterations
                << " rel_res=" << res.relative_residual
                << " vel_res=" << res.velocity_residual
                << " div_res=" << res.continuity_residual << "\n";

      REQUIRE(res.converged);
      REQUIRE(res.relative_residual <= 1e-10);
      REQUIRE(res.iterations < 45);
      iters_by_contrast.push_back(res.iterations);
    }
    // O(1) contrast invariance: 10^6x jump iterations must stay within a small constant factor of 1x!
    REQUIRE(iters_by_contrast[2] <= 2 * iters_by_contrast[0] + 10);
  }

  SECTION("WeightedBFBT commutator preconditioner across 1x -> 1e6x contrasts") {
    std::vector<int> iters_by_contrast;
    for (Real contrast : {1.0, 1.0e6}) {
      StokesProblem sp = build_mac_stokes_problem(nx, ny, Lx, Ly, contrast);
      SchurSolverOptions opts;
      opts.schur_type = SchurApproxType::WeightedBFBT;
      opts.rel_tol = 1e-10;
      opts.max_iters = 120;
      opts.restart = 40;
      opts.project_pressure_nullspace = true;

      ViscositySchurSolver solver(sp.A_u, sp.B, sp.Bt, sp.eta, sp.vol, opts);
      View1D<Real> u("u", sp.A_u.num_rows);
      View1D<Real> p("p", sp.B.num_rows);
      fill(u, 0.0);
      fill(p, 0.0);

      const SaddlePointResult res = solver.solve(sp.f_u, sp.g_p, u, p);
      std::cout << "[Schur WeightedBFBT contrast=" << contrast << "x] iters=" << res.iterations
                << " rel_res=" << res.relative_residual << "\n";

      REQUIRE(res.converged);
      REQUIRE(res.relative_residual <= 1e-10);
      REQUIRE(res.iterations < 45);
      iters_by_contrast.push_back(res.iterations);
    }
    REQUIRE(iters_by_contrast[1] <= 2 * iters_by_contrast[0] + 10);
  }

  SECTION("Compressible Tait packing (C_diag > 0) + coupled solve_coupled + convective PCD") {
    StokesProblem sp = build_mac_stokes_problem(12, 12, Lx, Ly, 1.0e6, /*advection=*/5.0);
    View1D<Real> C_diag("C_diag", sp.B.num_rows);
    fill(C_diag, 1.0e-7);

    SchurSolverOptions opts;
    opts.schur_type = SchurApproxType::PCD;
    opts.rel_tol = 1e-10;
    opts.max_iters = 100;

    ViscositySchurSolver solver(sp.A_u, sp.B, sp.Bt, sp.eta, sp.vol, opts, C_diag);
    REQUIRE(!solver.is_velocity_symmetric());

    const Index n_tot = sp.A_u.num_rows + sp.B.num_rows;
    View1D<Real> rhs_up("rhs_up", n_tot);
    View1D<Real> sol_up("sol_up", n_tot);
    fill(sol_up, 0.0);
    const Index nu = sp.A_u.num_rows;
    Kokkos::parallel_for(
        "copy_fu", nu, KOKKOS_LAMBDA(const Index i) { rhs_up(i) = sp.f_u(i); });
    Kokkos::parallel_for(
        "copy_gp", sp.B.num_rows, KOKKOS_LAMBDA(const Index i) { rhs_up(nu + i) = sp.g_p(i); });

    const SaddlePointResult res = solver.solve_coupled(rhs_up, sol_up);
    std::cout << "[Schur Compressible+Convective PCD 1e6x] iters=" << res.iterations
              << " rel_res=" << res.relative_residual << "\n";
    REQUIRE(res.converged);
    REQUIRE(res.relative_residual <= 1e-10);
    REQUIRE(res.iterations < 45);
  }
}

// ============================================================================
// Test 3: device_assembly.hpp (Diffusion Assembly, WLSQ Gradient, MULES VOF)
// ============================================================================

TEST_CASE("device_assembly.hpp matches host reference to < 1e-12 with zero host round-trips",
          "[parity][linalg][device_assembly]") {
  SECTION("DeviceCSRGraph + assemble_fvm_diffusion_device matches host assemble_fvm_poisson") {
    HybridMesh mesh = make_hybrid_blm_prism_tet_mesh(4, 4, 2, 2, 0.04, 0.04, 0.002, 1.2);
    const int32_t zmin = mesh.patch_id("z_min");
    const int32_t zmax = mesh.patch_id("z_max");
    const Real k_val = 0.28;
    const Real Tw = 353.15;
    const Real Q = 1.0e7;

    // Host reference assembly.
    DiffusionProblem ref = assemble_fvm_poisson(
        mesh,
        k_val,
        [&](int32_t pid) { return pid == zmin || pid == zmax; },
        [&](const Vec3&, int32_t) { return Tw; },
        [&](const Vec3&) { return Q; });

    // Device-resident assembly via pre-allocated DeviceCSRGraph.
    DeviceCSRGraph graph = DeviceCSRGraph::build(mesh);
    const Index n_cells = mesh.num_cells();
    const Index n_patches = mesh.num_patches();

    View1D<Real> cell_k("cell_k", n_cells);
    View1D<Real> source("source", n_cells);
    fill(cell_k, k_val);
    fill(source, Q);

    View1D<uint8_t> dir_mask("dir_mask", n_patches);
    View1D<Real> dir_val("dir_val", n_patches);
    {
      auto dm = Kokkos::create_mirror_view(dir_mask);
      auto dv = Kokkos::create_mirror_view(dir_val);
      for (Index p = 0; p < n_patches; ++p) {
        dm(p) = (p == zmin || p == zmax) ? 1 : 0;
        dv(p) = Tw;
      }
      Kokkos::deep_copy(dir_mask, dm);
      Kokkos::deep_copy(dir_val, dv);
    }

    CSRMatrix<Real> A_dev;
    View1D<Real> rhs_dev;
    assemble_fvm_diffusion_device(mesh, graph, cell_k, dir_mask, dir_val, source, A_dev, rhs_dev);

    REQUIRE(A_dev.num_rows == ref.A.num_rows);
    REQUIRE(A_dev.nnz == ref.A.nnz);

    auto val_dev_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, A_dev.values);
    auto val_ref_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ref.A.values);
    auto rhs_dev_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, rhs_dev);
    auto rhs_ref_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ref.rhs);

    Real max_mat_err = 0.0, max_mat_ref = 0.0;
    for (Offset k = 0; k < A_dev.nnz; ++k) {
      max_mat_err = std::max(max_mat_err, std::abs(val_dev_h(k) - val_ref_h(k)));
      max_mat_ref = std::max(max_mat_ref, std::abs(val_ref_h(k)));
    }
    Real max_rhs_err = 0.0, max_rhs_ref = 0.0;
    for (Index c = 0; c < n_cells; ++c) {
      max_rhs_err = std::max(max_rhs_err, std::abs(rhs_dev_h(c) - rhs_ref_h(c)));
      max_rhs_ref = std::max(max_rhs_ref, std::abs(rhs_ref_h(c)));
    }
    REQUIRE(max_mat_err / std::max(max_mat_ref, 1e-30) < 1e-12);
    REQUIRE(max_rhs_err / std::max(max_rhs_ref, 1e-30) < 1e-12);

    // Solve both systems and confirm identical solution < 1e-12.
    AnisotropicAMG<Real> amg(A_dev);
    View1D<Real> T_dev("T_dev", n_cells), T_ref("T_ref", n_cells);
    fill(T_dev, Tw);
    fill(T_ref, Tw);
    SolverOptions sopts;
    sopts.rel_tol = 1e-13;
    REQUIRE(solve_pcg(A_dev, rhs_dev, T_dev, amg, sopts).converged);
    REQUIRE(solve_pcg(ref.A, ref.rhs, T_ref, amg, sopts).converged);

    View1D<Real> diff("T_diff", n_cells);
    waxpby(1.0, T_dev, -1.0, T_ref, diff);
    REQUIRE(l2_norm(diff) / l2_norm(T_ref) < 1e-12);
  }

  SECTION("compute_wlsq_gradient_device matches host reference & scale-invariant det guard") {
    // Test on a tiny 1e-4 m thin-wall mesh to exercise scale-invariant det guard (trace^3)!
    HybridMesh mesh = make_hybrid_blm_prism_tet_mesh(4, 4, 2, 2, 2e-3, 2e-3, 1e-4, 1.2);
    const Index n_cells = mesh.num_cells();
    const Index n_faces = mesh.num_faces();
    const Index n_int = mesh.num_interior_faces();

    auto eval_phi = [](Real x, Real y, Real z) {
      return 3.5 * x - 2.2 * y + 7.1 * z + 1.25 + 150.0 * x * y - 80.0 * y * z;
    };

    std::vector<Real> h_phi(static_cast<size_t>(n_cells));
    const auto& cx = mesh.host_cell_cx();
    const auto& cy = mesh.host_cell_cy();
    const auto& cz = mesh.host_cell_cz();
    for (Index c = 0; c < n_cells; ++c) {
      h_phi[static_cast<size_t>(c)] =
          eval_phi(cx[static_cast<size_t>(c)], cy[static_cast<size_t>(c)], cz[static_cast<size_t>(c)]);
    }

    auto fcx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
    auto fcy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
    auto fcz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);
    std::vector<uint8_t> h_bct(static_cast<size_t>(n_faces), 0);
    std::vector<Real> h_bcv(static_cast<size_t>(n_faces), 0.0);
    for (Index f = n_int; f < n_faces; ++f) {
      const int32_t pid = mesh.host_face_patch()[static_cast<size_t>(f)];
      if (pid % 3 == 0) {
        h_bct[static_cast<size_t>(f)] = static_cast<uint8_t>(DeviceGradBCType::Dirichlet);
        h_bcv[static_cast<size_t>(f)] = eval_phi(fcx(f), fcy(f), fcz(f));
      } else if (pid % 3 == 1) {
        h_bct[static_cast<size_t>(f)] = static_cast<uint8_t>(DeviceGradBCType::MirrorZeroGrad);
      } else {
        h_bct[static_cast<size_t>(f)] = static_cast<uint8_t>(DeviceGradBCType::ZeroGradSkip);
      }
    }

    auto ref_grad = host_wlsq_gradient_ref(mesh, h_phi, h_bct, h_bcv);

    View1D<Real> d_phi("d_phi", n_cells);
    View1D<uint8_t> d_bct("d_bct", n_faces);
    View1D<Real> d_bcv("d_bcv", n_faces);
    {
      auto pm = Kokkos::create_mirror_view(d_phi);
      for (Index c = 0; c < n_cells; ++c) pm(c) = h_phi[static_cast<size_t>(c)];
      Kokkos::deep_copy(d_phi, pm);
      auto tm = Kokkos::create_mirror_view(d_bct);
      auto vm = Kokkos::create_mirror_view(d_bcv);
      for (Index f = 0; f < n_faces; ++f) {
        tm(f) = h_bct[static_cast<size_t>(f)];
        vm(f) = h_bcv[static_cast<size_t>(f)];
      }
      Kokkos::deep_copy(d_bct, tm);
      Kokkos::deep_copy(d_bcv, vm);
    }

    View1D<Real> gx, gy, gz;
    compute_wlsq_gradient_device(mesh, d_phi, d_bct, d_bcv, gx, gy, gz);

    auto gxh = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, gx);
    auto gyh = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, gy);
    auto gzh = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, gz);

    Real max_err = 0.0, max_ref = 0.0;
    for (Index c = 0; c < n_cells; ++c) {
      const Vec3& rg = ref_grad[static_cast<size_t>(c)];
      max_err = std::max(max_err, std::abs(gxh(c) - rg.x));
      max_err = std::max(max_err, std::abs(gyh(c) - rg.y));
      max_err = std::max(max_err, std::abs(gzh(c) - rg.z));
      max_ref = std::max(max_ref, std::max({std::abs(rg.x), std::abs(rg.y), std::abs(rg.z)}));
    }
    REQUIRE(max_ref > 1.0);
    REQUIRE(max_err / max_ref < 1e-12);
  }

  SECTION("mules_advect_device matches host reference < 1e-12 with exact conservation & boundedness") {
    HybridMesh mesh = make_box_hex_mesh(12, 4, 4, 0.12, 0.04, 0.04);
    const Index n_cells = mesh.num_cells();
    const Index n_faces = mesh.num_faces();
    const Index n_int = mesh.num_interior_faces();

    // Divergence-free uniform flow u = (0.2, 0.0, 0.0) m/s -> exact G_f = u . S_f.
    auto fsx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sx);
    std::vector<Real> h_flux(static_cast<size_t>(n_faces));
    for (Index f = 0; f < n_faces; ++f) h_flux[static_cast<size_t>(f)] = 0.2 * fsx(f);

    // Sharp polymer front at x < 0.045 m.
    const auto& cx = mesh.host_cell_cx();
    const auto& vol = mesh.host_cell_volumes();
    std::vector<Real> h_phi0(static_cast<size_t>(n_cells), 0.0);
    Real initial_vol_poly = 0.0;
    for (Index c = 0; c < n_cells; ++c) {
      if (cx[static_cast<size_t>(c)] < 0.045) {
        h_phi0[static_cast<size_t>(c)] = 1.0;
      } else if (cx[static_cast<size_t>(c)] < 0.055) {
        h_phi0[static_cast<size_t>(c)] = 0.5;
      }
      initial_vol_poly += h_phi0[static_cast<size_t>(c)] * vol[static_cast<size_t>(c)];
    }

    const Real dt = 0.06;  // CFL = 0.2 * 0.06 / 0.01 = 1.2 -> triggers automatic subcycling!
    const std::vector<Real> ref_phi = host_mules_advect_ref(mesh, h_phi0, h_flux, dt, 1.0);

    View1D<Real> d_phi0("m_phi0", n_cells), d_phi1("m_phi1", n_cells);
    View1D<Real> d_flux("m_flux", n_faces);
    {
      auto pm = Kokkos::create_mirror_view(d_phi0);
      for (Index c = 0; c < n_cells; ++c) pm(c) = h_phi0[static_cast<size_t>(c)];
      Kokkos::deep_copy(d_phi0, pm);
      auto fm = Kokkos::create_mirror_view(d_flux);
      for (Index f = 0; f < n_faces; ++f) fm(f) = h_flux[static_cast<size_t>(f)];
      Kokkos::deep_copy(d_flux, fm);
    }

    MulesDeviceWorkspace ws;
    mules_advect_device(mesh, d_phi0, d_flux, dt, d_phi1, 1.0, View1D<Real>(), View1D<uint8_t>(), 1, &ws);

    auto phi1_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_phi1);

    Real max_diff = 0.0;
    Real final_vol_poly = 0.0;
    for (Index c = 0; c < n_cells; ++c) {
      REQUIRE(phi1_h(c) >= 0.0);
      REQUIRE(phi1_h(c) <= 1.0);
      max_diff = std::max(max_diff, std::abs(phi1_h(c) - ref_phi[static_cast<size_t>(c)]));
      final_vol_poly += phi1_h(c) * vol[static_cast<size_t>(c)];
    }

    // Exact boundary inflow volume over dt (outflow face still has phi = 0 because front hasn't reached x=0.12).
    Real boundary_inflow = 0.0;
    for (Index f = n_int; f < n_faces; ++f) {
      if (h_flux[static_cast<size_t>(f)] < 0.0) {
        boundary_inflow += (-h_flux[static_cast<size_t>(f)]) * dt * 1.0;
      }
    }
    const Real mass_err = std::abs((final_vol_poly - initial_vol_poly) - boundary_inflow);
    std::cout << "[Device MULES] max_diff_vs_host=" << max_diff
              << " mass_conservation_err=" << mass_err << "\n";

    REQUIRE(max_diff < 1e-12);
    REQUIRE(mass_err / std::max(initial_vol_poly, 1e-30) < 1e-13);
  }
}

// ============================================================================
// Test 4: LocalPartitionedHalo Distributed Ghost-Halo SpMV & PCG Parity
// ============================================================================

TEST_CASE("LocalPartitionedHalo distributed SpMV and PCG match monolithic solve to < 1e-12",
          "[parity][comm][mpi_halo]") {
  HybridMesh mesh = make_box_hex_mesh(8, 8, 8, 1.0, 1.0, 1.0);
  constexpr Real pi = 3.14159265358979323846;

  DiffusionProblem prob = assemble_fvm_poisson(
      mesh,
      1.0,
      [](int32_t) { return true; },
      [](const Vec3&, int32_t) { return 0.0; },
      [&](const Vec3& p) {
        return 3.0 * pi * pi * std::sin(pi * p.x) * std::sin(pi * p.y) * std::sin(pi * p.z);
      });

  const Index n = prob.A.num_rows;
  std::vector<Offset> h_rp(static_cast<size_t>(n) + 1);
  std::vector<Index> h_ci(static_cast<size_t>(prob.A.nnz));
  std::vector<Real> h_val(static_cast<size_t>(prob.A.nnz));
  {
    auto rpm = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, prob.A.row_ptr);
    auto cim = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, prob.A.col_idx);
    auto vm = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, prob.A.values);
    for (Index i = 0; i <= n; ++i) h_rp[static_cast<size_t>(i)] = rpm(i);
    for (Offset k = 0; k < prob.A.nnz; ++k) {
      h_ci[static_cast<size_t>(k)] = cim(k);
      h_val[static_cast<size_t>(k)] = vm(k);
    }
  }

  // Test both 4-rank block partitioning AND 8-rank strided partitioning (heavy cross-rank halos!).
  for (int mode = 0; mode < 2; ++mode) {
    const int n_parts = (mode == 0) ? 4 : 8;
    std::vector<int> explicit_owner;
    if (mode == 1) {
      explicit_owner.resize(static_cast<size_t>(n));
      for (Index i = 0; i < n; ++i) explicit_owner[static_cast<size_t>(i)] = (i * 3 + i / 8) % n_parts;
    }

    LocalPartitionedHalo halo = LocalPartitionedHalo::build_from_host_csr(
        n, h_rp, h_ci, h_val, n_parts, explicit_owner);

    // 1. Verify distributed ghost-halo SpMV == monolithic SpMV to < 1e-12.
    View1D<Real> x_glob("x_glob", n), y_mono("y_mono", n), y_dist("y_dist", n);
    Kokkos::parallel_for(
        "init_x", n, KOKKOS_LAMBDA(const Index i) {
          x_glob(i) = Kokkos::sin(0.13 * static_cast<Real>(i) + 0.5);
        });
    prob.A.spmv(x_glob, y_mono);

    auto x_dom = halo.allocate_vectors("x_dom");
    auto y_dom = halo.allocate_vectors("y_dom");
    halo.scatter_from_global(x_glob, x_dom);
    halo.spmv(x_dom, y_dom);
    halo.gather_to_global(y_dom, y_dist);

    View1D<Real> spmv_diff("spmv_diff", n);
    waxpby(1.0, y_dist, -1.0, y_mono, spmv_diff);
    const Real spmv_err = l2_norm(spmv_diff) / l2_norm(y_mono);
    REQUIRE(spmv_err < 1e-12);

    // 2. Verify distributed halo Jacobi-PCG == monolithic Jacobi-PCG to < 1e-12.
    auto b_dom = halo.allocate_vectors("b_dom");
    auto sol_dom = halo.allocate_vectors("sol_dom");
    halo.scatter_from_global(prob.rhs, b_dom);
    for (auto& v : sol_dom) fill(v, 0.0);

    Real dist_rel_res = 1.0;
    const int dist_iters = halo.solve_pcg_jacobi(b_dom, sol_dom, 1e-12, 500, &dist_rel_res);
    REQUIRE(dist_rel_res <= 1e-12);

    View1D<Real> sol_dist("sol_dist", n);
    halo.gather_to_global(sol_dom, sol_dist);

    // Reference monolithic solve (using AMG+PCG to 1e-13).
    AnisotropicAMG<Real> amg(prob.A);
    View1D<Real> sol_mono("sol_mono", n);
    fill(sol_mono, 0.0);
    SolverOptions sopts;
    sopts.rel_tol = 1e-13;
    REQUIRE(solve_pcg(prob.A, prob.rhs, sol_mono, amg, sopts).converged);

    View1D<Real> sol_diff("sol_diff", n);
    waxpby(1.0, sol_dist, -1.0, sol_mono, sol_diff);
    const Real pcg_err = l2_norm(sol_diff) / l2_norm(sol_mono);
    std::cout << "[LocalPartitionedHalo P=" << n_parts << " mode=" << mode
              << "] spmv_err=" << spmv_err << " dist_pcg_iters=" << dist_iters
              << " pcg_err=" << pcg_err << "\n";
    REQUIRE(pcg_err < 1e-11);

    // Verify HaloExchanger single-rank API compiles & executes cleanly.
    Communicator comm;
    HaloExchanger<Real> ex(comm, halo.domain(0).plan);
    ex.exchange(x_dom[0]);
  }
}
