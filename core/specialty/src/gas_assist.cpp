#include <openmold/specialty/gas_assist.hpp>

#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/linalg/smoothers.hpp>
#include <openmold/linalg/sparse_matrix.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

namespace openmold::specialty {

namespace {

constexpr Real R_GAS_GA = 8.314462618;

template <typename TVal>
std::vector<TVal> copy_view_host(const View1D<TVal>& v) {
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
  std::vector<TVal> out(h.extent(0));
  for (size_t i = 0; i < out.size(); ++i) out[i] = h(i);
  return out;
}

template <typename TVal>
void copy_host_to_view(const std::vector<TVal>& src, View1D<TVal>& dst) {
  auto h = Kokkos::create_mirror_view(dst);
  for (size_t i = 0; i < src.size(); ++i) h(i) = src[i];
  Kokkos::deep_copy(dst, h);
}

template <typename TVal>
using HostMirror1D = typename View1D<TVal>::host_mirror_type;

struct HostMeshGeom {
  Index n_cells{0};
  Index n_faces{0};
  Index n_int{0};
  HostMirror1D<Offset> cf_off;
  HostMirror1D<Index> cf_ids;
  HostMirror1D<int8_t> cf_sgn;
  HostMirror1D<Index> f_own;
  HostMirror1D<Index> f_nei;
  HostMirror1D<int32_t> f_pat;
  HostMirror1D<Real> f_cx, f_cy, f_cz;
  HostMirror1D<Real> f_sx, f_sy, f_sz, f_area;
  HostMirror1D<Real> f_dmag, f_dist, f_w;
  const std::vector<Real>& c_vol;
  const std::vector<Real>& c_cx;
  const std::vector<Real>& c_cy;
  const std::vector<Real>& c_cz;

  explicit HostMeshGeom(const mesh::HybridMesh& m)
      : n_cells(m.num_cells()),
        n_faces(m.num_faces()),
        n_int(m.num_interior_faces()),
        cf_off(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.cell_face_offsets)),
        cf_ids(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.cell_faces)),
        cf_sgn(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.cell_face_signs)),
        f_own(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_owner)),
        f_nei(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_neighbor)),
        f_pat(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_patch)),
        f_cx(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_cx)),
        f_cy(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_cy)),
        f_cz(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_cz)),
        f_sx(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_sx)),
        f_sy(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_sy)),
        f_sz(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_sz)),
        f_area(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_area)),
        f_dmag(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_delta_mag)),
        f_dist(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_dist)),
        f_w(Kokkos::create_mirror_view_and_copy(HostMemSpace{}, m.face_weight)),
        c_vol(m.host_cell_volumes()),
        c_cx(m.host_cell_cx()),
        c_cy(m.host_cell_cy()),
        c_cz(m.host_cell_cz()) {}
};

/// Weighted Least-Squares (1/|d|^2) cell-centered gradient reconstruction on HybridMesh.
std::vector<Vec3> compute_wlsq_gradient(
    const HostMeshGeom& g,
    const std::vector<Real>& phi,
    const std::vector<uint8_t>* face_is_dirichlet = nullptr,
    const std::vector<Real>* face_dirichlet_val = nullptr) {
  std::vector<Vec3> grad(g.n_cells, Vec3{0.0, 0.0, 0.0});
  for (Index c = 0; c < g.n_cells; ++c) {
    Real m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
    Real r0 = 0, r1 = 0, r2 = 0;
    const Vec3 xc{g.c_cx[c], g.c_cy[c], g.c_cz[c]};
    const Real pc = phi[c];

    for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
      const Index fid = g.cf_ids(k);
      const Index own = g.f_own(fid);
      const Index nei = g.f_nei(fid);
      Vec3 dr{};
      Real dp = 0.0;
      if (nei >= 0) {
        const Index other = (own == c) ? nei : own;
        dr = Vec3{g.c_cx[other], g.c_cy[other], g.c_cz[other]} - xc;
        dp = phi[other] - pc;
      } else if (face_is_dirichlet && (*face_is_dirichlet)[fid]) {
        dr = Vec3{g.f_cx(fid), g.f_cy(fid), g.f_cz(fid)} - xc;
        dp = (*face_dirichlet_val)[fid] - pc;
      } else {
        continue;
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
      r0 += w * dr.x * dp;
      r1 += w * dr.y * dp;
      r2 += w * dr.z * dp;
    }

    // Small Tikhonov regularization for 1D/2D boundary cells
    const Real tr = m00 + m11 + m22;
    const Real eps = 1e-12 * std::max(tr, 1.0);
    m00 += eps;
    m11 += eps;
    m22 += eps;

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
  return grad;
}

/// Solve SPD CSR system via PCG (with AMG for large meshes, zero-setup L1-Jacobi for small/medium).
linalg::SolveResult solve_spd_system(
    const linalg::CSRMatrix<Real>& A,
    const View1D<Real>& rhs,
    View1D<Real>& x,
    Real rel_tol,
    int max_iters) {
  linalg::SolverOptions sopts;
  sopts.rel_tol = rel_tol;
  sopts.abs_tol = 1e-15;
  sopts.max_iters = max_iters;

  if (A.num_rows >= 2048) {
    linalg::AMGOptions aopts;
    aopts.strength_threshold = 0.25;
    aopts.smoother_degree = 2;
    linalg::AnisotropicAMG<Real> amg(A, aopts);
    auto res = linalg::solve_pcg(A, rhs, x, amg, sopts);
    if (res.converged) return res;
  }
  linalg::L1JacobiSmoother<Real> jac(A, 2, 1.0);
  return linalg::solve_pcg(A, rhs, x, jac, sopts);
}

Real eval_polymer_viscosity(
    const materials::PolymerMaterial& mat, const GasAssistConfig& cfg, Real T, Real gd, Real p) {
  if (cfg.use_opms_viscosity) {
    return std::clamp(mat.viscosity(gd, T, p), 1.0, cfg.eta_polymer_cold);
  }
  if (T <= cfg.T_no_flow) {
    return cfg.eta_polymer_cold;
  }
  const Real T_safe = std::max(T, 1.0);
  const Real arrh =
      (cfg.E_visc_arrhenius / R_GAS_GA) * (1.0 / T_safe - 1.0 / std::max(cfg.T_melt, 1.0));
  Real eta = cfg.eta_polymer_hot * std::exp(std::clamp(arrh, -5.0, 20.0));
  // Smooth solidification viscosity rise approaching T_no_flow (frozen skin layer)
  const Real dT_nf = T - cfg.T_no_flow;
  if (dT_nf < 25.0) {
    const Real w = (25.0 - dT_nf) / 25.0;  // 0 at T_nf+25, 1 at T_nf
    const Real log_e = std::log(std::max(eta, 1.0));
    const Real log_max = std::log(std::max(cfg.eta_polymer_cold, 1.0));
    eta = std::exp(log_e + (w * w) * (log_max - log_e));
  }
  return std::clamp(eta, cfg.eta_polymer_hot * 0.2, cfg.eta_polymer_cold);
}

Real get_axis_coord(const Vec3& p, int axis) {
  if (axis == 0) return p.x;
  if (axis == 1) return p.y;
  return p.z;
}

}  // namespace

// ============================================================================
// ThreePhaseCLSVOFState
// ============================================================================

void ThreePhaseCLSVOFState::allocate(Index n_cells, Index n_faces) {
  num_cells = n_cells;
  num_faces = n_faces;

  phi_p = View1D<Real>("ga_phi_p", n_cells);
  phi_g = View1D<Real>("ga_phi_g", n_cells);
  phi_a = View1D<Real>("ga_phi_a", n_cells);
  psi_ls = View1D<Real>("ga_psi_ls", n_cells);
  nx = View1D<Real>("ga_nx", n_cells);
  ny = View1D<Real>("ga_ny", n_cells);
  nz = View1D<Real>("ga_nz", n_cells);
  kappa = View1D<Real>("ga_kappa", n_cells);
  f_sig_x = View1D<Real>("ga_fsig_x", n_cells);
  f_sig_y = View1D<Real>("ga_fsig_y", n_cells);
  f_sig_z = View1D<Real>("ga_fsig_z", n_cells);

  ux = View1D<Real>("ga_ux", n_cells);
  uy = View1D<Real>("ga_uy", n_cells);
  uz = View1D<Real>("ga_uz", n_cells);
  p = View1D<Real>("ga_p", n_cells);
  T = View1D<Real>("ga_T", n_cells);
  eta = View1D<Real>("ga_eta", n_cells);
  rho = View1D<Real>("ga_rho", n_cells);
  vol_flux = View1D<Real>("ga_vol_flux", n_faces);

  initialize(0.0, 0.0, 1.0, 323.15, 0.0);
}

void ThreePhaseCLSVOFState::initialize(Real phi_p0, Real phi_g0, Real phi_a0, Real T0, Real p0) {
  const Real pp = std::max(phi_p0, 0.0);
  const Real pg = std::max(phi_g0, 0.0);
  const Real pa = std::max(phi_a0, 0.0);
  const Real sum = pp + pg + pa;
  const Real sp = (sum > 0.0) ? (pp / sum) : 0.0;
  const Real sg = (sum > 0.0) ? (pg / sum) : 0.0;
  const Real sa = (sum > 0.0) ? (1.0 - sp - sg) : 1.0;

  auto vp = phi_p;
  auto vg = phi_g;
  auto va = phi_a;
  auto vpsi = psi_ls;
  auto vnx = nx;
  auto vny = ny;
  auto vnz = nz;
  auto vk = kappa;
  auto vfx = f_sig_x;
  auto vfy = f_sig_y;
  auto vfz = f_sig_z;
  auto vux = ux;
  auto vuy = uy;
  auto vuz = uz;
  auto vpr = p;
  auto vT = T;
  auto veta = eta;
  auto vrho = rho;
  auto vvf = vol_flux;

  Kokkos::parallel_for(
      "ga::init_cells", num_cells, KOKKOS_LAMBDA(const Index c) {
        vp(c) = sp;
        vg(c) = sg;
        va(c) = sa;
        vpsi(c) = (sg >= 0.5) ? 1.0 : -1.0;
        vnx(c) = 0.0;
        vny(c) = 0.0;
        vnz(c) = 0.0;
        vk(c) = 0.0;
        vfx(c) = 0.0;
        vfy(c) = 0.0;
        vfz(c) = 0.0;
        vux(c) = 0.0;
        vuy(c) = 0.0;
        vuz(c) = 0.0;
        vpr(c) = p0;
        vT(c) = T0;
        veta(c) = 100.0;
        vrho(c) = 1000.0;
      });
  Kokkos::parallel_for(
      "ga::init_faces", num_faces, KOKKOS_LAMBDA(const Index f) { vvf(f) = 0.0; });
}

std::vector<Real> ThreePhaseCLSVOFState::host_phi_p() const { return copy_view_host(phi_p); }
std::vector<Real> ThreePhaseCLSVOFState::host_phi_g() const { return copy_view_host(phi_g); }
std::vector<Real> ThreePhaseCLSVOFState::host_phi_a() const { return copy_view_host(phi_a); }
std::vector<Real> ThreePhaseCLSVOFState::host_psi_ls() const { return copy_view_host(psi_ls); }
std::vector<Real> ThreePhaseCLSVOFState::host_kappa() const { return copy_view_host(kappa); }
std::vector<Real> ThreePhaseCLSVOFState::host_T() const { return copy_view_host(T); }
std::vector<Real> ThreePhaseCLSVOFState::host_p() const { return copy_view_host(p); }
std::vector<Real> ThreePhaseCLSVOFState::host_ux() const { return copy_view_host(ux); }
std::vector<Real> ThreePhaseCLSVOFState::host_uy() const { return copy_view_host(uy); }
std::vector<Real> ThreePhaseCLSVOFState::host_uz() const { return copy_view_host(uz); }

// ============================================================================
// GasAssistSolver
// ============================================================================

GasAssistSolver::GasAssistSolver(const mesh::HybridMesh& mesh) : mesh_(mesh) {}

void GasAssistSolver::transport_three_phase_mules(
    const View1D<Real>& face_vol_flux,
    Real dt,
    Real cfl_max,
    Real compression_c_alpha,
    const std::vector<BoundaryPhaseInflow>& inflow_bcs,
    ThreePhaseCLSVOFState& state,
    Real boundary_outflow_vol[3]) const {
  if (dt <= 0.0 || mesh_.num_cells() == 0) return;

  const HostMeshGeom g(mesh_);
  const std::vector<Real> Gf = copy_view_host(face_vol_flux);

  std::array<std::vector<Real>, 3> phi = {
      state.host_phi_p(),
      state.host_phi_g(),
      state.host_phi_a(),
  };

  // Pre-build per-boundary-face inflow composition lookup (strictly summing to 1)
  std::vector<std::array<Real, 3>> face_inflow(g.n_faces, {0.0, 0.0, 1.0});
  for (Index fid = g.n_int; fid < g.n_faces; ++fid) {
    const int32_t pid = g.f_pat(fid);
    for (const auto& bc : inflow_bcs) {
      if (bc.patch_id == pid) {
        const Real s = bc.phi_p + bc.phi_g + bc.phi_a;
        if (s > 0.0) {
          const Real p0 = std::max(bc.phi_p, 0.0) / s;
          const Real p1 = std::max(bc.phi_g, 0.0) / s;
          face_inflow[fid] = {p0, p1, 1.0 - p0 - p1};
        }
        break;
      }
    }
  }

  // Compute max inflow/outflow Courant number to guarantee strict convex boundedness Co <= 1
  Real max_co = 0.0;
  std::vector<Real> div_u(g.n_cells, 0.0);
  for (Index c = 0; c < g.n_cells; ++c) {
    Real flux_out = 0.0;
    Real flux_in = 0.0;
    for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
      const Index fid = g.cf_ids(k);
      const Real gf = static_cast<Real>(g.cf_sgn(k)) * Gf[fid];
      if (gf > 0.0) {
        flux_out += gf;
      } else {
        flux_in -= gf;
      }
    }
    div_u[c] = flux_out - flux_in;
    const Real co = std::max(flux_out, flux_in) * dt / std::max(g.c_vol[c], 1e-30);
    max_co = std::max(max_co, co);
  }

  const Real safe_cfl = std::clamp(cfl_max, 0.05, 0.90);
  const int n_sub = std::max(1, static_cast<int>(std::ceil(max_co / safe_cfl)));
  const Real dt_s = dt / static_cast<Real>(n_sub);

  std::array<std::vector<Real>, 3> phi_L = {
      std::vector<Real>(g.n_cells, 0.0),
      std::vector<Real>(g.n_cells, 0.0),
      std::vector<Real>(g.n_cells, 0.0),
  };
  std::array<std::vector<Real>, 3> A_flux = {
      std::vector<Real>(g.n_int, 0.0),
      std::vector<Real>(g.n_int, 0.0),
      std::vector<Real>(g.n_int, 0.0),
  };
  std::array<std::vector<Real>, 3> R_plus = {
      std::vector<Real>(g.n_cells, 1.0),
      std::vector<Real>(g.n_cells, 1.0),
      std::vector<Real>(g.n_cells, 1.0),
  };
  std::array<std::vector<Real>, 3> R_minus = {
      std::vector<Real>(g.n_cells, 1.0),
      std::vector<Real>(g.n_cells, 1.0),
      std::vector<Real>(g.n_cells, 1.0),
  };

  for (int sub = 0; sub < n_sub; ++sub) {
    // 1. Low-order upwind fluxes F_L (guaranteed sum_k F_L = Gf)
    std::array<std::vector<Real>, 3> F_L = {
        std::vector<Real>(g.n_faces, 0.0),
        std::vector<Real>(g.n_faces, 0.0),
        std::vector<Real>(g.n_faces, 0.0),
    };

    for (Index fid = 0; fid < g.n_int; ++fid) {
      const Index own = g.f_own(fid);
      const Index nei = g.f_nei(fid);
      const Real gf = Gf[fid];
      const Index upwind = (gf >= 0.0) ? own : nei;
      for (int p_idx = 0; p_idx < 3; ++p_idx) {
        F_L[p_idx][fid] = gf * phi[p_idx][upwind];
      }
    }
    for (Index fid = g.n_int; fid < g.n_faces; ++fid) {
      const Index own = g.f_own(fid);
      const Real gf = Gf[fid];
      for (int p_idx = 0; p_idx < 3; ++p_idx) {
        const Real p_face = (gf >= 0.0) ? phi[p_idx][own] : face_inflow[fid][p_idx];
        F_L[p_idx][fid] = gf * p_face;
        boundary_outflow_vol[p_idx] += dt_s * F_L[p_idx][fid];
      }
    }

    // Low-order cell update: exact convex combination => phi_L in [0,1] AND sum_k phi_L = 1!
    for (Index c = 0; c < g.n_cells; ++c) {
      const Real inv_v = dt_s / std::max(g.c_vol[c], 1e-30);
      for (int p_idx = 0; p_idx < 3; ++p_idx) {
        Real net_F = 0.0;
        for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
          const Index fid = g.cf_ids(k);
          net_F += static_cast<Real>(g.cf_sgn(k)) * F_L[p_idx][fid];
        }
        phi_L[p_idx][c] = phi[p_idx][c] - inv_v * (net_F - div_u[c] * phi[p_idx][c]);
      }
    }

    // 2. Unlimited anti-diffusive + pairwise compressive fluxes A_flux on interior faces.
    //    Strictly satisfies sum_{k=0..2} A_flux[k][fid] == 0 on EVERY face!
    std::array<std::vector<Vec3>, 3> grads;
    if (compression_c_alpha > 0.0) {
      for (int p_idx = 0; p_idx < 3; ++p_idx) {
        grads[p_idx] = compute_wlsq_gradient(g, phi[p_idx]);
      }
    }

    for (Index fid = 0; fid < g.n_int; ++fid) {
      const Index own = g.f_own(fid);
      const Index nei = g.f_nei(fid);
      const Real gf = Gf[fid];
      const Real w = g.f_w(fid);
      const Real area = std::max(g.f_area(fid), 1e-30);
      const Vec3 sf{g.f_sx(fid), g.f_sy(fid), g.f_sz(fid)};

      std::array<Real, 3> pf{};
      for (int p_idx = 0; p_idx < 3; ++p_idx) {
        pf[p_idx] = w * phi[p_idx][own] + (1.0 - w) * phi[p_idx][nei];
        A_flux[p_idx][fid] = gf * pf[p_idx] - F_L[p_idx][fid];
      }

      if (compression_c_alpha > 0.0) {
        const Real un_mag = std::abs(gf) / area;
        constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int pr = 0; pr < 3; ++pr) {
          const int a = pairs[pr][0];
          const int b = pairs[pr][1];
          const Real prod = pf[a] * pf[b];
          if (prod <= 1e-12) continue;
          const Vec3 ga = w * grads[a][own] + (1.0 - w) * grads[a][nei];
          const Vec3 gb = w * grads[b][own] + (1.0 - w) * grads[b][nei];
          // Interface normal pointing from b -> a (compressing a toward higher phi_a)
          const Vec3 diff_g = pf[b] * ga - pf[a] * gb;
          const Real gmag = norm(diff_g);
          if (gmag <= 1e-14) continue;
          const Vec3 n_ab = diff_g / gmag;
          const Real f_comp = compression_c_alpha * un_mag * dot(n_ab, sf) * prod;
          // Antisymmetric transfer: preserves sum_k A_flux[k] == 0 identically!
          A_flux[a][fid] += f_comp;
          A_flux[b][fid] -= f_comp;
        }
      }
      // Enforce exact floating-point zero sum across phases on this face
      A_flux[2][fid] = -(A_flux[0][fid] + A_flux[1][fid]);
    }

    // 3. Zalesak / MULES cell-wise boundedness ratios R_plus, R_minus for each phase
    for (int p_idx = 0; p_idx < 3; ++p_idx) {
      for (Index c = 0; c < g.n_cells; ++c) {
        Real P_plus = 0.0;
        Real P_minus = 0.0;
        for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
          const Index fid = g.cf_ids(k);
          if (fid >= g.n_int) continue;
          const Real a_signed = static_cast<Real>(g.cf_sgn(k)) * A_flux[p_idx][fid];
          if (a_signed < 0.0) {
            P_plus += -a_signed;  // Anti-diffusive inflow increases phi
          } else if (a_signed > 0.0) {
            P_minus += a_signed;  // Anti-diffusive outflow decreases phi
          }
        }
        const Real cap = g.c_vol[c] / dt_s;
        const Real Q_plus = std::max(0.0, 1.0 - phi_L[p_idx][c]) * cap;
        const Real Q_minus = std::max(0.0, phi_L[p_idx][c]) * cap;
        R_plus[p_idx][c] = (P_plus > 1e-30) ? std::min(1.0, Q_plus / P_plus) : 1.0;
        R_minus[p_idx][c] = (P_minus > 1e-30) ? std::min(1.0, Q_minus / P_minus) : 1.0;
      }
    }

    // 4. Synchronized 3-phase face limiter lambda_f = min_k(lambda_{f,k}) in [0, 1]
    //    Guarantees simultaneously: boundedness [0,1], exact conservation, AND exact sum_k phi_k = 1!
    std::vector<Real> lambda_f(g.n_int, 1.0);
    for (Index fid = 0; fid < g.n_int; ++fid) {
      const Index own = g.f_own(fid);
      const Index nei = g.f_nei(fid);
      Real lam = 1.0;
      for (int p_idx = 0; p_idx < 3; ++p_idx) {
        const Real af = A_flux[p_idx][fid];
        Real lam_k = 1.0;
        if (af > 0.0) {
          lam_k = std::min(R_minus[p_idx][own], R_plus[p_idx][nei]);
        } else if (af < 0.0) {
          lam_k = std::min(R_minus[p_idx][nei], R_plus[p_idx][own]);
        }
        lam = std::min(lam, lam_k);
      }
      lambda_f[fid] = std::clamp(lam, 0.0, 1.0);
    }

    // 5. Final conservative bounded update
    for (Index c = 0; c < g.n_cells; ++c) {
      const Real inv_v = dt_s / std::max(g.c_vol[c], 1e-30);
      for (int p_idx = 0; p_idx < 3; ++p_idx) {
        Real net_A = 0.0;
        for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
          const Index fid = g.cf_ids(k);
          if (fid >= g.n_int) continue;
          net_A += static_cast<Real>(g.cf_sgn(k)) * lambda_f[fid] * A_flux[p_idx][fid];
        }
        phi[p_idx][c] = phi_L[p_idx][c] - inv_v * net_A;
      }
    }
  }

  copy_host_to_view(phi[0], state.phi_p);
  copy_host_to_view(phi[1], state.phi_g);
  copy_host_to_view(phi[2], state.phi_a);
}

void GasAssistSolver::redistance_level_set(
    ThreePhaseCLSVOFState& state, int narrow_band_layers) const {
  const HostMeshGeom g(mesh_);
  if (g.n_cells == 0) return;

  const std::vector<Real> phi_g = state.host_phi_g();

  // Compute characteristic mesh spacing h_avg for narrow-band width
  Real h_sum = 0.0;
  for (Index c = 0; c < g.n_cells; ++c) {
    h_sum += std::cbrt(std::max(g.c_vol[c], 1e-30));
  }
  const Real h_avg = h_sum / static_cast<Real>(g.n_cells);
  const Real band_width = static_cast<Real>(std::max(narrow_band_layers, 2)) * h_avg;

  // 1. Locate exact phi_g = 0.5 crossing points on straddling interior faces
  std::vector<Vec3> iface_pts;
  std::vector<int> layer_dist(g.n_cells, -1);
  std::queue<Index> bfs;

  for (Index fid = 0; fid < g.n_int; ++fid) {
    const Index own = g.f_own(fid);
    const Index nei = g.f_nei(fid);
    const Real d0 = phi_g[own] - 0.5;
    const Real d1 = phi_g[nei] - 0.5;
    if ((d0 <= 0.0 && d1 >= 0.0) || (d0 >= 0.0 && d1 <= 0.0)) {
      const Real denom = phi_g[nei] - phi_g[own];
      Real t = 0.5;
      if (std::abs(denom) > 1e-14) {
        t = std::clamp((0.5 - phi_g[own]) / denom, 0.0, 1.0);
      }
      const Vec3 x0{g.c_cx[own], g.c_cy[own], g.c_cz[own]};
      const Vec3 x1{g.c_cx[nei], g.c_cy[nei], g.c_cz[nei]};
      iface_pts.push_back(x0 + t * (x1 - x0));

      if (layer_dist[own] < 0) {
        layer_dist[own] = 0;
        bfs.push(own);
      }
      if (layer_dist[nei] < 0) {
        layer_dist[nei] = 0;
        bfs.push(nei);
      }
    }
  }

  std::vector<Real> psi(g.n_cells, -band_width);
  if (iface_pts.empty()) {
    for (Index c = 0; c < g.n_cells; ++c) {
      psi[c] = (phi_g[c] >= 0.5) ? band_width : -band_width;
    }
    copy_host_to_view(psi, state.psi_ls);
    return;
  }

  // 2. Topological BFS narrow band expansion
  const int max_layers = std::max(narrow_band_layers, 2);
  while (!bfs.empty()) {
    const Index c = bfs.front();
    bfs.pop();
    if (layer_dist[c] >= max_layers) continue;
    for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
      const Index fid = g.cf_ids(k);
      const Index nei = g.f_nei(fid);
      if (nei < 0) continue;
      const Index other = (g.f_own(fid) == c) ? nei : g.f_own(fid);
      if (layer_dist[other] < 0) {
        layer_dist[other] = layer_dist[c] + 1;
        bfs.push(other);
      }
    }
  }

  // 3. Exact signed Euclidean distance to the reconstructed phi_g = 0.5 isosurface inside the band
  for (Index c = 0; c < g.n_cells; ++c) {
    const Real sgn = (phi_g[c] >= 0.5) ? 1.0 : -1.0;
    if (layer_dist[c] < 0) {
      psi[c] = sgn * band_width;
      continue;
    }
    const Vec3 xc{g.c_cx[c], g.c_cy[c], g.c_cz[c]};
    Real min_d2 = std::numeric_limits<Real>::max();
    for (const auto& pt : iface_pts) {
      const Real d2 = norm2(xc - pt);
      if (d2 < min_d2) min_d2 = d2;
    }
    const Real d = std::min(std::sqrt(min_d2), band_width);
    psi[c] = sgn * d;
  }

  // 4. Two light Sussman pseudo-time Eikonal smoothing iterations inside the narrow band
  //    to ensure smooth |grad(psi)| ~ 1 for accurate WLSQ normals & curvature
  const std::vector<Real> psi0 = psi;
  const Real dtau = 0.25 * h_avg;
  for (int it = 0; it < 2; ++it) {
    const std::vector<Vec3> gpsi = compute_wlsq_gradient(g, psi);
    std::vector<Real> psi_next = psi;
    for (Index c = 0; c < g.n_cells; ++c) {
      if (layer_dist[c] <= 0) continue;  // Keep interface-adjacent cells anchored to exact crossing
      const Real s0 = psi0[c] / std::sqrt(psi0[c] * psi0[c] + h_avg * h_avg);
      const Real gmag = norm(gpsi[c]);
      psi_next[c] = std::clamp(psi[c] - dtau * s0 * (gmag - 1.0), -band_width, band_width);
    }
    psi.swap(psi_next);
  }

  copy_host_to_view(psi, state.psi_ls);
}

void GasAssistSolver::compute_curvature_and_csf(
    ThreePhaseCLSVOFState& state, Real sigma) const {
  const HostMeshGeom g(mesh_);
  if (g.n_cells == 0) return;

  const std::vector<Real> psi = state.host_psi_ls();
  const std::vector<Real> phi_g = state.host_phi_g();

  // 1. Unit normals n = grad(psi_ls) / |grad(psi_ls)|
  const std::vector<Vec3> grad_psi = compute_wlsq_gradient(g, psi);
  std::vector<Real> nx(g.n_cells, 0.0), ny(g.n_cells, 0.0), nz(g.n_cells, 0.0);
  std::vector<Vec3> n_vec(g.n_cells, Vec3{0.0, 0.0, 0.0});
  for (Index c = 0; c < g.n_cells; ++c) {
    const Real mag = norm(grad_psi[c]);
    if (mag > 1e-12) {
      n_vec[c] = grad_psi[c] / mag;
      nx[c] = n_vec[c].x;
      ny[c] = n_vec[c].y;
      nz[c] = n_vec[c].z;
    }
  }

  // 2. Mean curvature kappa = -div(n) via Gauss divergence over faces
  std::vector<Real> kappa(g.n_cells, 0.0);
  for (Index c = 0; c < g.n_cells; ++c) {
    if (norm2(n_vec[c]) <= 1e-12) continue;
    Real div_n = 0.0;
    for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
      const Index fid = g.cf_ids(k);
      const Index own = g.f_own(fid);
      const Index nei = g.f_nei(fid);
      const Real sgn = static_cast<Real>(g.cf_sgn(k));
      const Vec3 sf{g.f_sx(fid), g.f_sy(fid), g.f_sz(fid)};
      Vec3 nf = n_vec[c];
      if (nei >= 0) {
        const Real w = g.f_w(fid);
        nf = w * n_vec[own] + (1.0 - w) * n_vec[nei];
      }
      div_n += sgn * dot(nf, sf);
    }
    const Real hc = std::cbrt(std::max(g.c_vol[c], 1e-30));
    const Real k_raw = -div_n / std::max(g.c_vol[c], 1e-30);
    const Real k_cap = 2.0 / std::max(hc, 1e-9);
    kappa[c] = std::clamp(k_raw, -k_cap, k_cap);
  }

  // 3. CSF surface tension volume force f_sigma = sigma * kappa * grad(phi_g)
  const std::vector<Vec3> grad_phig = compute_wlsq_gradient(g, phi_g);
  std::vector<Real> fx(g.n_cells, 0.0), fy(g.n_cells, 0.0), fz(g.n_cells, 0.0);
  for (Index c = 0; c < g.n_cells; ++c) {
    const Real coef = sigma * kappa[c];
    fx[c] = coef * grad_phig[c].x;
    fy[c] = coef * grad_phig[c].y;
    fz[c] = coef * grad_phig[c].z;
  }

  copy_host_to_view(nx, state.nx);
  copy_host_to_view(ny, state.ny);
  copy_host_to_view(nz, state.nz);
  copy_host_to_view(kappa, state.kappa);
  copy_host_to_view(fx, state.f_sig_x);
  copy_host_to_view(fy, state.f_sig_y);
  copy_host_to_view(fz, state.f_sig_z);
}

std::vector<RWTStation> GasAssistSolver::compute_rwt_profile(
    const ThreePhaseCLSVOFState& state, int channel_axis, int num_stations) const {
  const int n_st = std::max(num_stations, 1);
  const std::vector<Real> pp = state.host_phi_p();
  const std::vector<Real> pg = state.host_phi_g();
  const std::vector<Real> pa = state.host_phi_a();

  const auto& c_vol = mesh_.host_cell_volumes();
  const auto& c_cx = mesh_.host_cell_cx();
  const auto& c_cy = mesh_.host_cell_cy();
  const auto& c_cz = mesh_.host_cell_cz();
  const Index n_cells = mesh_.num_cells();

  Real s_min = std::numeric_limits<Real>::max();
  Real s_max = std::numeric_limits<Real>::lowest();
  for (Index c = 0; c < n_cells; ++c) {
    const Real sc = get_axis_coord(Vec3{c_cx[c], c_cy[c], c_cz[c]}, channel_axis);
    s_min = std::min(s_min, sc);
    s_max = std::max(s_max, sc);
  }
  // Use node bounds if available so bins span the full geometry cleanly
  const auto& nx_h = mesh_.host_node_x();
  const auto& ny_h = mesh_.host_node_y();
  const auto& nz_h = mesh_.host_node_z();
  for (size_t i = 0; i < nx_h.size(); ++i) {
    const Real sc = get_axis_coord(Vec3{nx_h[i], ny_h[i], nz_h[i]}, channel_axis);
    s_min = std::min(s_min, sc);
    s_max = std::max(s_max, sc);
  }
  const Real len = std::max(s_max - s_min, 1e-12);

  std::vector<Real> v_tot(n_st, 0.0), v_p(n_st, 0.0), v_g(n_st, 0.0), v_a(n_st, 0.0);
  for (Index c = 0; c < n_cells; ++c) {
    const Real sc = get_axis_coord(Vec3{c_cx[c], c_cy[c], c_cz[c]}, channel_axis);
    int b = static_cast<int>(std::floor(((sc - s_min) / len) * static_cast<Real>(n_st)));
    b = std::clamp(b, 0, n_st - 1);
    v_tot[b] += c_vol[c];
    v_p[b] += c_vol[c] * pp[c];
    v_g[b] += c_vol[c] * pg[c];
    v_a[b] += c_vol[c] * pa[c];
  }

  std::vector<RWTStation> stations(n_st);
  for (int b = 0; b < n_st; ++b) {
    stations[b].axial_pos_m = s_min + (static_cast<Real>(b) + 0.5) * (len / static_cast<Real>(n_st));
    if (v_tot[b] > 1e-30) {
      const Real fp = std::clamp(v_p[b] / v_tot[b], 0.0, 1.0);
      const Real fg = std::clamp(v_g[b] / v_tot[b], 0.0, 1.0);
      const Real fa = std::clamp(v_a[b] / v_tot[b], 0.0, 1.0);
      stations[b].polymer_fraction = fp;
      stations[b].assist_fraction = fg;
      stations[b].air_fraction = fa;
      // Tube/square-rib radial residual wall thickness ratio: t_wall / R = 1 - sqrt(1 - f_p)
      // (when core is filled with assist fluid f_g, this equals 1 - sqrt(f_g) in gas-cored region)
      stations[b].rwt_radial = 1.0 - std::sqrt(std::max(0.0, 1.0 - fp));
      stations[b].rwt_slit = fp;
    }
  }
  return stations;
}

GasAssistResult GasAssistSolver::run_core_out(
    const materials::PolymerMaterial& polymer_mat,
    const GasAssistConfig& cfg,
    ThreePhaseCLSVOFState& state) const {
  GasAssistResult res{};
  const HostMeshGeom g(mesh_);
  const Index n_cells = g.n_cells;
  const Index n_faces = g.n_faces;
  if (n_cells == 0) return res;

  const int32_t gate_pid = mesh_.patch_id(cfg.polymer_gate_patch);
  const int32_t pin_pid = mesh_.patch_id(cfg.assist_pin_patch);
  const int32_t vent_pid = mesh_.patch_id(cfg.vent_patch);
  if (gate_pid < 0 || pin_pid < 0 || vent_pid < 0) {
    throw std::invalid_argument(
        "GasAssistSolver::run_core_out: gate, assist_pin, or vent patch not found on HybridMesh");
  }

  // Determine transverse geometry of assist_pin_patch to identify central gas-injection pin faces
  Real t1_min = std::numeric_limits<Real>::max(), t1_max = std::numeric_limits<Real>::lowest();
  Real t2_min = std::numeric_limits<Real>::max(), t2_max = std::numeric_limits<Real>::lowest();
  const int ax1 = (cfg.channel_axis + 1) % 3;
  const int ax2 = (cfg.channel_axis + 2) % 3;
  for (Index fid = g.n_int; fid < n_faces; ++fid) {
    if (g.f_pat(fid) != pin_pid) continue;
    const Vec3 xf{g.f_cx(fid), g.f_cy(fid), g.f_cz(fid)};
    const Real c1 = get_axis_coord(xf, ax1);
    const Real c2 = get_axis_coord(xf, ax2);
    t1_min = std::min(t1_min, c1);
    t1_max = std::max(t1_max, c1);
    t2_min = std::min(t2_min, c2);
    t2_max = std::max(t2_max, c2);
  }
  // Include node extents on the full mesh for accurate channel half-width
  const auto& nx_h = mesh_.host_node_x();
  const auto& ny_h = mesh_.host_node_y();
  const auto& nz_h = mesh_.host_node_z();
  Real dom_t1_min = std::numeric_limits<Real>::max(), dom_t1_max = std::numeric_limits<Real>::lowest();
  Real dom_t2_min = std::numeric_limits<Real>::max(), dom_t2_max = std::numeric_limits<Real>::lowest();
  Real ax_min = std::numeric_limits<Real>::max(), ax_max = std::numeric_limits<Real>::lowest();
  for (size_t i = 0; i < nx_h.size(); ++i) {
    const Vec3 pt{nx_h[i], ny_h[i], nz_h[i]};
    const Real c0 = get_axis_coord(pt, cfg.channel_axis);
    const Real c1 = get_axis_coord(pt, ax1);
    const Real c2 = get_axis_coord(pt, ax2);
    ax_min = std::min(ax_min, c0);
    ax_max = std::max(ax_max, c0);
    dom_t1_min = std::min(dom_t1_min, c1);
    dom_t1_max = std::max(dom_t1_max, c1);
    dom_t2_min = std::min(dom_t2_min, c2);
    dom_t2_max = std::max(dom_t2_max, c2);
  }
  const Real t1_mid = 0.5 * (dom_t1_min + dom_t1_max);
  const Real t2_mid = 0.5 * (dom_t2_min + dom_t2_max);
  const Real R1_half = 0.5 * std::max(dom_t1_max - dom_t1_min, 1e-12);
  const Real R2_half = 0.5 * std::max(dom_t2_max - dom_t2_min, 1e-12);

  std::vector<uint8_t> is_pin_open_face(n_faces, uint8_t{0});
  Index pin_face_count = 0;
  Real min_r_norm = std::numeric_limits<Real>::max();
  Index closest_pin_face = -1;
  for (Index fid = g.n_int; fid < n_faces; ++fid) {
    if (g.f_pat(fid) != pin_pid) continue;
    const Vec3 xf{g.f_cx(fid), g.f_cy(fid), g.f_cz(fid)};
    const Real r1 = (get_axis_coord(xf, ax1) - t1_mid) / R1_half;
    const Real r2 = (get_axis_coord(xf, ax2) - t2_mid) / R2_half;
    const Real r_norm = std::sqrt(0.5 * (r1 * r1 + r2 * r2));
    if (r_norm < min_r_norm) {
      min_r_norm = r_norm;
      closest_pin_face = fid;
    }
    if (std::max(std::abs(r1), std::abs(r2)) <= cfg.pin_radius_fraction) {
      is_pin_open_face[fid] = uint8_t{1};
      ++pin_face_count;
    }
  }
  if (pin_face_count == 0 && closest_pin_face >= 0) {
    is_pin_open_face[closest_pin_face] = uint8_t{1};
  }

  // Track initial volumes and exact boundary fluxes for Tier-2 mass conservation check
  Real total_vol = 0.0;
  for (Index c = 0; c < n_cells; ++c) total_vol += g.c_vol[c];

  // Record initial phase volumes BEFORE any stage modifies state
  Real init_vol[3] = {0.0, 0.0, 0.0};
  {
    const auto pp0 = state.host_phi_p();
    const auto pg0 = state.host_phi_g();
    const auto pa0 = state.host_phi_a();
    for (Index c = 0; c < n_cells; ++c) {
      init_vol[0] += g.c_vol[c] * pp0[c];
      init_vol[1] += g.c_vol[c] * pg0[c];
      init_vol[2] += g.c_vol[c] * pa0[c];
    }
  }
  Real boundary_outflow_vol[3] = {0.0, 0.0, 0.0};

  // Working host vectors for coupled SIMPLE + thermal solver
  std::vector<Real> ux = state.host_ux();
  std::vector<Real> uy = state.host_uy();
  std::vector<Real> uz = state.host_uz();
  std::vector<Real> p = state.host_p();
  std::vector<Real> T = state.host_T();
  std::vector<Real> Gf(n_faces, 0.0);

  View1D<Real> d_vec("ga_d_vec", n_cells);
  View1D<Real> d_rhs("ga_d_rhs", n_cells);
  auto h_vec = Kokkos::create_mirror_view(d_vec);
  auto h_rhs = Kokkos::create_mirror_view(d_rhs);

  std::vector<Offset> rp(n_cells + 1, 0);
  std::vector<Index> ci;
  std::vector<Real> val;
  ci.reserve(static_cast<size_t>(n_cells) * 8);
  val.reserve(static_cast<size_t>(n_cells) * 8);
  std::vector<std::pair<Index, Real>> row_entries;
  row_entries.reserve(16);

  Real max_pu_err = 0.0;
  Real min_phi_obs = 1.0;
  Real max_phi_obs = 0.0;
  bool all_converged = true;
  int step_count = 0;
  Real sim_time = 0.0;

  auto update_bounds_diagnostics = [&]() {
    const auto pp = state.host_phi_p();
    const auto pg = state.host_phi_g();
    const auto pa = state.host_phi_a();
    for (Index c = 0; c < n_cells; ++c) {
      const Real sum = pp[c] + pg[c] + pa[c];
      if (!std::isfinite(sum) || !std::isfinite(pp[c]) || !std::isfinite(pg[c]) || !std::isfinite(pa[c])) {
        max_pu_err = std::numeric_limits<Real>::infinity();
        all_converged = false;
        continue;
      }
      max_pu_err = std::max(max_pu_err, std::abs(sum - 1.0));
      min_phi_obs = std::min({min_phi_obs, pp[c], pg[c], pa[c]});
      max_phi_obs = std::max({max_phi_obs, pp[c], pg[c], pa[c]});
    }
  };

  // Helper: Implicit thermal advection-diffusion step on HybridMesh
  // Uses phase-heat-capacity-weighted (enthalpy) advection so hot polymer displacing
  // low-heat-capacity air/gas preserves melt temperature until cooled by mold walls.
  auto solve_thermal_step = [&](Real dt_th,
                                Real T_inflow,
                                const std::vector<Real>& flux_f,
                                const std::vector<Real>& pp_old,
                                const std::vector<Real>& pg_old,
                                const std::vector<Real>& pa_old,
                                const std::vector<Real>& pp_new,
                                const std::vector<Real>& pg_new,
                                const std::vector<Real>& pa_new) {
    if (dt_th <= 0.0) return;
    const Real rcp_p = cfg.rho_polymer * cfg.cp_polymer;
    const Real rcp_g = cfg.rho_assist * cfg.cp_assist;
    const Real rcp_a = cfg.rho_air * cfg.cp_air;

    std::vector<Real> rcp_old(n_cells), rcp_new(n_cells), k_c(n_cells);
    for (Index c = 0; c < n_cells; ++c) {
      rcp_old[c] = std::max(pp_old[c] * rcp_p + pg_old[c] * rcp_g + pa_old[c] * rcp_a, 1.0);
      rcp_new[c] = std::max(pp_new[c] * rcp_p + pg_new[c] * rcp_g + pa_new[c] * rcp_a, 1.0);
      k_c[c] = std::max(pp_new[c] * cfg.k_polymer + pg_new[c] * cfg.k_assist + pa_new[c] * cfg.k_air, 1e-4);
    }

    // Enthalpy-weighted upwind advection (bounded in [min_T, max_T])
    Real max_co = 0.0;
    for (Index c = 0; c < n_cells; ++c) {
      Real out_f = 0.0;
      for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
        const Real gf = static_cast<Real>(g.cf_sgn(k)) * flux_f[g.cf_ids(k)];
        if (gf > 0.0) out_f += gf;
      }
      max_co = std::max(max_co, out_f * dt_th / std::max(g.c_vol[c], 1e-30));
    }
    if (max_co > 1e-12) {
      const int nsub = std::max(1, static_cast<int>(std::ceil(max_co / 0.8)));
      const Real dts = dt_th / static_cast<Real>(nsub);
      std::vector<Real> T_tmp(n_cells);
      for (int s = 0; s < nsub; ++s) {
        for (Index c = 0; c < n_cells; ++c) {
          // Weight incoming streams by their actual volumetric heat capacity (rho*cp)
          Real w_stay = g.c_vol[c] * rcp_old[c];
          Real wT_sum = 0.0;
          Real w_in_sum = 0.0;
          for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
            const Index fid = g.cf_ids(k);
            const Real gf = static_cast<Real>(g.cf_sgn(k)) * flux_f[fid];
            if (gf >= 0.0) continue;  // Outflow leaves at T[c]
            const Real v_in = -gf * dts;
            const Index nei = g.f_nei(fid);
            Real T_src = T_inflow;
            Real rcp_src = rcp_p;
            if (nei >= 0) {
              const Index other = (g.f_own(fid) == c) ? nei : g.f_own(fid);
              T_src = T[other];
              rcp_src = rcp_new[other];
            } else {
              // Inflow boundary: polymer during Stage 1, assist fluid during Stage 3
              rcp_src = (T_inflow > 0.5 * (cfg.T_melt + cfg.T_mold_wall)) ? rcp_p : rcp_g;
            }
            const Real w_in = v_in * rcp_src;
            w_in_sum += w_in;
            wT_sum += w_in * T_src;
          }
          const Real w_rem = std::max(0.0, w_stay - w_in_sum * 0.5);
          const Real denom = std::max(w_rem + w_in_sum, 1e-30);
          T_tmp[c] = (w_rem * T[c] + wT_sum) / denom;
        }
        T.swap(T_tmp);
        rcp_old = rcp_new;
      }
    }

    // Implicit symmetric thermal conduction + mold-wall cooling
    ci.clear();
    val.clear();
    rp[0] = 0;
    for (Index c = 0; c < n_cells; ++c) {
      row_entries.clear();
      const Real cap = rcp_new[c] * g.c_vol[c] / dt_th;
      Real diag = cap;
      Real rhs_c = cap * T[c];
      const Vec3 xc{g.c_cx[c], g.c_cy[c], g.c_cz[c]};

      for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
        const Index fid = g.cf_ids(k);
        const Index own = g.f_own(fid);
        const Index nei = g.f_nei(fid);
        const Real Af = g.f_area(fid);
        const Vec3 xf{g.f_cx(fid), g.f_cy(fid), g.f_cz(fid)};
        const Real dc = std::max(norm(xf - xc), 1e-12);
        if (nei >= 0) {
          const Index other = (own == c) ? nei : own;
          const Vec3 xo{g.c_cx[other], g.c_cy[other], g.c_cz[other]};
          const Real do_ = std::max(norm(xf - xo), 1e-12);
          const Real G_th = Af / (dc / k_c[c] + do_ / k_c[other]);
          diag += G_th;
          row_entries.push_back({other, -G_th});
        } else {
          const int32_t pid = g.f_pat(fid);
          if (pid != gate_pid && pid != vent_pid) {
            // Cold mold cavity wall
            const Real G_wall =
                Af / (dc / k_c[c] + 1.0 / std::max(cfg.h_mold_wall, 1e-3));
            diag += G_wall;
            rhs_c += G_wall * cfg.T_mold_wall;
          }
        }
      }
      row_entries.push_back({c, diag});
      std::sort(row_entries.begin(), row_entries.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
      });
      for (const auto& [col, v] : row_entries) {
        if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[c] && ci.back() == col) {
          val.back() += v;
        } else {
          ci.push_back(col);
          val.push_back(v);
        }
      }
      rp[c + 1] = static_cast<Offset>(ci.size());
      h_rhs(c) = rhs_c;
      h_vec(c) = T[c];
    }

    auto A_th = linalg::CSRMatrix<Real>::from_host(n_cells, n_cells, rp, ci, val);
    Kokkos::deep_copy(d_rhs, h_rhs);
    Kokkos::deep_copy(d_vec, h_vec);
    auto sr = solve_spd_system(A_th, d_rhs, d_vec, 1e-10, cfg.pcg_max_iters);
    if (!sr.converged) all_converged = false;
    Kokkos::deep_copy(h_vec, d_vec);
    for (Index c = 0; c < n_cells; ++c) T[c] = h_vec(c);
  };

  // Helper: Creeping-flow variable-viscosity Stokes SIMPLE pressure-velocity solve
  // Uses momentum-consistent aP-weighted Rhie-Chow face interpolation + Perot (2000)
  // divergence-free face-to-cell velocity reconstruction for unconditional stability across
  // 10^5x frozen-skin / polymer-gas viscosity jumps!
  auto solve_flow_step = [&](Real dt_flow,
                             Real P_inlet,
                             bool is_gas_stage,
                             const std::vector<Real>& pp,
                             const std::vector<Real>& pg,
                             const std::vector<Real>& pa,
                             const std::vector<Real>& fsig_x,
                             const std::vector<Real>& fsig_y,
                             const std::vector<Real>& fsig_z) {
    // Classify boundary faces: pressure Dirichlet (inlet/vent) vs no-slip solid wall
    std::vector<uint8_t> face_is_p_dirichlet(n_faces, uint8_t{0});
    std::vector<Real> face_p_val(n_faces, 0.0);
    for (Index fid = g.n_int; fid < n_faces; ++fid) {
      const int32_t pid = g.f_pat(fid);
      if (pid == vent_pid) {
        face_is_p_dirichlet[fid] = uint8_t{1};
        face_p_val[fid] = cfg.P_vent;
      } else if (!is_gas_stage && pid == gate_pid) {
        face_is_p_dirichlet[fid] = uint8_t{1};
        face_p_val[fid] = P_inlet;
      } else if (is_gas_stage && is_pin_open_face[fid]) {
        face_is_p_dirichlet[fid] = uint8_t{1};
        face_p_val[fid] = P_inlet;
      }
    }

    // Evaluate cell mixture viscosity and density
    std::vector<Real> eta_c(n_cells), rho_c(n_cells);
    for (Index c = 0; c < n_cells; ++c) {
      const Real eta_p = eval_polymer_viscosity(polymer_mat, cfg, T[c], 10.0, p[c]);
      eta_c[c] = std::max(
          pp[c] * eta_p + pg[c] * cfg.eta_assist + pa[c] * cfg.eta_air, 1e-3);
      rho_c[c] = std::max(
          pp[c] * cfg.rho_polymer + pg[c] * cfg.rho_assist + pa[c] * cfg.rho_air, 0.1);
    }

    // Assemble symmetric momentum diffusion matrix A_mom with Patankar implicit under-relaxation
    const Real dt_mom = std::max(dt_flow, 1e-4);
    const Real alpha_u = 0.5;
    const Real alpha_p = 0.35;
    std::vector<Real> aP_raw(n_cells, 1.0);
    std::vector<Real> aP_eff(n_cells, 1.0);
    ci.clear();
    val.clear();
    rp[0] = 0;

    for (Index c = 0; c < n_cells; ++c) {
      row_entries.clear();
      Real diag = rho_c[c] * g.c_vol[c] / dt_mom;
      for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
        const Index fid = g.cf_ids(k);
        const Index own = g.f_own(fid);
        const Index nei = g.f_nei(fid);
        const Real geom_f = g.f_dmag(fid) / std::max(g.f_dist(fid), 1e-12);
        if (nei >= 0) {
          const Index other = (own == c) ? nei : own;
          const Real eta_f = (2.0 * eta_c[c] * eta_c[other]) /
                             std::max(eta_c[c] + eta_c[other], 1e-12);
          const Real D_f = eta_f * geom_f;
          diag += D_f;
          row_entries.push_back({other, -D_f});
        } else if (!face_is_p_dirichlet[fid]) {
          // No-slip solid mold wall: u_wall = 0
          const Real D_wall = eta_c[c] * geom_f;
          diag += D_wall;
        }
      }
      aP_raw[c] = std::max(diag, 1e-12);
      aP_eff[c] = aP_raw[c] / alpha_u;
      row_entries.push_back({c, aP_eff[c]});
      std::sort(row_entries.begin(), row_entries.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
      });
      for (const auto& [col, v] : row_entries) {
        if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[c] && ci.back() == col) {
          val.back() += v;
        } else {
          ci.push_back(col);
          val.push_back(v);
        }
      }
      rp[c + 1] = static_cast<Offset>(ci.size());
    }
    auto A_mom = linalg::CSRMatrix<Real>::from_host(n_cells, n_cells, rp, ci, val);

    // Precompute exact momentum-averaged face pressure mobility H_f = (V_P + V_N) / (aP_P + aP_N)
    // and assemble symmetric positive-definite pressure-correction matrix A_p
    std::vector<Real> H_c(n_cells);
    for (Index c = 0; c < n_cells; ++c) {
      H_c[c] = g.c_vol[c] / aP_eff[c];
    }

    std::vector<Real> p_trans(n_faces, 0.0);
    std::vector<Real> H_face(n_faces, 0.0);
    ci.clear();
    val.clear();
    rp[0] = 0;
    for (Index c = 0; c < n_cells; ++c) {
      row_entries.clear();
      Real diag = 0.0;
      for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
        const Index fid = g.cf_ids(k);
        const Index own = g.f_own(fid);
        const Index nei = g.f_nei(fid);
        const Real geom_f = g.f_dmag(fid) / std::max(g.f_dist(fid), 1e-12);
        if (nei >= 0) {
          const Index other = (own == c) ? nei : own;
          const Real H_f = (g.c_vol[c] + g.c_vol[other]) / std::max(aP_eff[c] + aP_eff[other], 1e-30);
          const Real t_p = H_f * geom_f;
          H_face[fid] = H_f;
          p_trans[fid] = t_p;
          diag += t_p;
          row_entries.push_back({other, -t_p});
        } else if (face_is_p_dirichlet[fid]) {
          const Real t_p = H_c[c] * geom_f;
          H_face[fid] = H_c[c];
          p_trans[fid] = t_p;
          diag += t_p;
        }
      }
      row_entries.push_back({c, std::max(diag, 1e-30)});
      std::sort(row_entries.begin(), row_entries.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
      });
      for (const auto& [col, v] : row_entries) {
        if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[c] && ci.back() == col) {
          val.back() += v;
        } else {
          ci.push_back(col);
          val.push_back(v);
        }
      }
      rp[c + 1] = static_cast<Offset>(ci.size());
    }
    auto A_p = linalg::CSRMatrix<Real>::from_host(n_cells, n_cells, rp, ci, val);

    // Precompute preconditioners ONCE outside the SIMPLE loop (zero redundant setup!)
    linalg::L1JacobiSmoother<Real> prec_mom(A_mom, 2, 1.0);
    linalg::L1JacobiSmoother<Real> prec_p(A_p, 2, 1.0);

    const std::vector<Real> ux_old = ux;
    const std::vector<Real> uy_old = uy;
    const std::vector<Real> uz_old = uz;

    linalg::SolverOptions mom_opts;
    mom_opts.rel_tol = 1e-10;
    mom_opts.abs_tol = 1e-15;
    mom_opts.max_iters = cfg.pcg_max_iters;

    linalg::SolverOptions p_opts;
    p_opts.rel_tol = cfg.pcg_rel_tol;
    p_opts.abs_tol = 1e-18;
    p_opts.max_iters = cfg.pcg_max_iters;

    // Run SIMPLE momentum-pressure correction loops
    const int n_corr = std::max(cfg.simple_correctors, 3);
    for (int corr = 0; corr < n_corr; ++corr) {
      const std::vector<Vec3> grad_p =
          compute_wlsq_gradient(g, p, &face_is_p_dirichlet, &face_p_val);

      // 1. Solve momentum predictors for ux, uy, uz
      auto solve_comp = [&](std::vector<Real>& u_comp,
                            const std::vector<Real>& u_old_comp,
                            const std::vector<Real>& fsig_comp,
                            int comp_idx) {
        const Real ur_coef = (1.0 - alpha_u) / alpha_u;
        for (Index c = 0; c < n_cells; ++c) {
          const Real gp_c = (comp_idx == 0) ? grad_p[c].x
                            : ((comp_idx == 1) ? grad_p[c].y : grad_p[c].z);
          h_rhs(c) = (rho_c[c] * g.c_vol[c] / dt_mom) * u_old_comp[c] +
                     ur_coef * aP_raw[c] * u_comp[c] +
                     g.c_vol[c] * (-gp_c + fsig_comp[c]);
          h_vec(c) = u_comp[c];
        }
        Kokkos::deep_copy(d_rhs, h_rhs);
        Kokkos::deep_copy(d_vec, h_vec);
        auto sr = linalg::solve_pcg(A_mom, d_rhs, d_vec, prec_mom, mom_opts);
        if (!sr.converged) all_converged = false;
        Kokkos::deep_copy(h_vec, d_vec);
        for (Index c = 0; c < n_cells; ++c) u_comp[c] = h_vec(c);
      };

      solve_comp(ux, ux_old, fsig_x, 0);
      solve_comp(uy, uy_old, fsig_y, 1);
      solve_comp(uz, uz_old, fsig_z, 2);

      // 2. Momentum-consistent aP-weighted Rhie-Chow face volumetric flux Gf*
      //    Exact identity: (aP_P*u_P + aP_N*u_N)/(aP_P + aP_N) + (V_P*gp_P + V_N*gp_N)/(aP_P + aP_N)
      //                    - H_f * (p_N - p_P) / d_f
      for (Index fid = 0; fid < g.n_int; ++fid) {
        const Index own = g.f_own(fid);
        const Index nei = g.f_nei(fid);
        const Real inv_sum_aP = 1.0 / std::max(aP_eff[own] + aP_eff[nei], 1e-30);
        const Real wa = aP_eff[own] * inv_sum_aP;
        const Real wb = aP_eff[nei] * inv_sum_aP;
        const Vec3 sf{g.f_sx(fid), g.f_sy(fid), g.f_sz(fid)};
        const Vec3 u_f{
            wa * ux[own] + wb * ux[nei],
            wa * uy[own] + wb * uy[nei],
            wa * uz[own] + wb * uz[nei],
        };
        const Vec3 vgp_f = (g.c_vol[own] * grad_p[own] + g.c_vol[nei] * grad_p[nei]) * inv_sum_aP;
        Gf[fid] = dot(u_f, sf) + dot(vgp_f, sf) - p_trans[fid] * (p[nei] - p[own]);
      }
      for (Index fid = g.n_int; fid < n_faces; ++fid) {
        if (!face_is_p_dirichlet[fid]) {
          Gf[fid] = 0.0;  // Impermeable no-slip wall
        } else {
          const Index own = g.f_own(fid);
          const Vec3 sf{g.f_sx(fid), g.f_sy(fid), g.f_sz(fid)};
          const Vec3 u_f{ux[own], uy[own], uz[own]};
          Gf[fid] = dot(u_f, sf) + H_c[own] * dot(grad_p[own], sf) -
                    p_trans[fid] * (face_p_val[fid] - p[own]);
        }
      }

      // 3. Solve pressure-correction equation A_p * p' = -div(Gf*) to tight tolerance
      for (Index c = 0; c < n_cells; ++c) {
        Real div_g = 0.0;
        for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
          div_g += static_cast<Real>(g.cf_sgn(k)) * Gf[g.cf_ids(k)];
        }
        h_rhs(c) = -div_g;
        h_vec(c) = 0.0;
      }
      Kokkos::deep_copy(d_rhs, h_rhs);
      Kokkos::deep_copy(d_vec, h_vec);
      auto sr_p = linalg::solve_pcg(A_p, d_rhs, d_vec, prec_p, p_opts);
      if (!sr_p.converged) all_converged = false;
      Kokkos::deep_copy(h_vec, d_vec);

      std::vector<Real> p_corr(n_cells);
      for (Index c = 0; c < n_cells; ++c) p_corr[c] = h_vec(c);

      // 4. Correct pressure & exact divergence-free face fluxes Gf
      for (Index c = 0; c < n_cells; ++c) {
        p[c] += alpha_p * p_corr[c];
      }
      for (Index fid = 0; fid < g.n_int; ++fid) {
        const Index own = g.f_own(fid);
        const Index nei = g.f_nei(fid);
        Gf[fid] -= p_trans[fid] * (p_corr[nei] - p_corr[own]);
      }
      for (Index fid = g.n_int; fid < n_faces; ++fid) {
        if (face_is_p_dirichlet[fid]) {
          const Index own = g.f_own(fid);
          Gf[fid] -= p_trans[fid] * (0.0 - p_corr[own]);
        }
      }

      // 5. Perot (2000) exact conservative face-to-cell velocity reconstruction from divergence-free Gf:
      //    u_c = (1 / V_c) * sum_f sgn_{c,f} * Gf * (x_f - x_c)
      //    Immune to 10^5x viscosity-jump pressure-gradient amplification!
      for (Index c = 0; c < n_cells; ++c) {
        const Vec3 xc{g.c_cx[c], g.c_cy[c], g.c_cz[c]};
        Vec3 u_rec{0.0, 0.0, 0.0};
        for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
          const Index fid = g.cf_ids(k);
          const Real gf = static_cast<Real>(g.cf_sgn(k)) * Gf[fid];
          const Vec3 dr = Vec3{g.f_cx(fid), g.f_cy(fid), g.f_cz(fid)} - xc;
          u_rec += gf * dr;
        }
        const Real inv_v = 1.0 / std::max(g.c_vol[c], 1e-30);
        ux[c] = u_rec.x * inv_v;
        uy[c] = u_rec.y * inv_v;
        uz[c] = u_rec.z * inv_v;
      }
    }

    copy_host_to_view(eta_c, state.eta);
    copy_host_to_view(rho_c, state.rho);
  };

  auto compute_phase_vols = [&]() -> std::array<Real, 3> {
    const auto pp = state.host_phi_p();
    const auto pg = state.host_phi_g();
    const auto pa = state.host_phi_a();
    std::array<Real, 3> v{0.0, 0.0, 0.0};
    for (Index c = 0; c < n_cells; ++c) {
      v[0] += g.c_vol[c] * pp[c];
      v[1] += g.c_vol[c] * pg[c];
      v[2] += g.c_vol[c] * pa[c];
    }
    return v;
  };

  auto init_linear_pressure = [&](Real P_in) {
    const Real len = std::max(ax_max - ax_min, 1e-12);
    for (Index c = 0; c < n_cells; ++c) {
      const Real sc = get_axis_coord(Vec3{g.c_cx[c], g.c_cy[c], g.c_cz[c]}, cfg.channel_axis);
      const Real xi = std::clamp((sc - ax_min) / len, 0.0, 1.0);
      p[c] = P_in * (1.0 - xi) + cfg.P_vent * xi;
    }
  };

  // =========================================================================
  // STAGE 1: Polymer Short-Shot Filling (until short_shot_fill_fraction)
  // =========================================================================
  {
    init_linear_pressure(cfg.P_polymer_inj);
    const std::vector<BoundaryPhaseInflow> poly_inflow = {
        {gate_pid, 1.0, 0.0, 0.0},
        {vent_pid, 0.0, 0.0, 1.0},
    };
    const int max_short_steps = 400;
    for (int s = 0; s < max_short_steps; ++s) {
      const auto vols = compute_phase_vols();
      if (vols[0] / std::max(total_vol, 1e-30) >= cfg.short_shot_fill_fraction) break;

      const auto pp = state.host_phi_p();
      const auto pg = state.host_phi_g();
      const auto pa = state.host_phi_a();
      std::vector<Real> zvec(n_cells, 0.0);

      solve_flow_step(cfg.dt, cfg.P_polymer_inj, false, pp, pg, pa, zvec, zvec, zvec);

      // Adaptive step size so polymer short-shot advances smoothly
      Real max_rate = 0.0;
      for (Index c = 0; c < n_cells; ++c) {
        Real out_f = 0.0;
        for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
          const Real gf = static_cast<Real>(g.cf_sgn(k)) * Gf[g.cf_ids(k)];
          if (gf > 0.0) out_f += gf;
        }
        max_rate = std::max(max_rate, out_f / std::max(g.c_vol[c], 1e-30));
      }
      Real dt_step = cfg.dt;
      if (max_rate > 1e-12) {
        dt_step = std::min(cfg.dt, 0.45 / max_rate);
      }

      copy_host_to_view(Gf, state.vol_flux);
      transport_three_phase_mules(
          state.vol_flux, dt_step, cfg.cfl_max, cfg.compression_c_alpha,
          poly_inflow, state, boundary_outflow_vol);

      const auto pp_new = state.host_phi_p();
      const auto pg_new = state.host_phi_g();
      const auto pa_new = state.host_phi_a();
      solve_thermal_step(dt_step, cfg.T_melt, Gf, pp, pg, pa, pp_new, pg_new, pa_new);

      update_bounds_diagnostics();
      sim_time += dt_step;
      ++step_count;
    }
  }

  // =========================================================================
  // STAGE 2: Short-Shot Delay / Dwell Cooling (builds frozen polymer wall skin)
  // =========================================================================
  if (cfg.t_short_shot_delay > 0.0) {
    std::fill(ux.begin(), ux.end(), 0.0);
    std::fill(uy.begin(), uy.end(), 0.0);
    std::fill(uz.begin(), uz.end(), 0.0);
    std::fill(Gf.begin(), Gf.end(), 0.0);
    const auto pp = state.host_phi_p();
    const auto pg = state.host_phi_g();
    const auto pa = state.host_phi_a();
    const int n_delay = std::max(1, static_cast<int>(std::ceil(cfg.t_short_shot_delay / 0.1)));
    const Real dt_d = cfg.t_short_shot_delay / static_cast<Real>(n_delay);
    for (int s = 0; s < n_delay; ++s) {
      solve_thermal_step(dt_d, cfg.T_melt, Gf, pp, pg, pa, pp, pg, pa);
      sim_time += dt_d;
      ++step_count;
    }
  }

  // =========================================================================
  // STAGE 3: Pressure-Controlled Gas/Water Injection Pin Core-Out (CLSVOF)
  // =========================================================================
  {
    init_linear_pressure(cfg.P_assist_pin);
    const std::vector<BoundaryPhaseInflow> assist_inflow = {
        {pin_pid, 0.0, 1.0, 0.0},
        {vent_pid, 0.0, 0.0, 1.0},
    };
    Real t_assist = 0.0;
    const int max_assist_steps = 500;
    for (int s = 0; s < max_assist_steps && t_assist < cfg.t_assist_duration; ++s) {
      const auto vols = compute_phase_vols();
      if (vols[1] / std::max(total_vol, 1e-30) >= cfg.target_assist_fill_fraction) {
        break;
      }

      // CLSVOF narrow-band level-set re-distancing + curvature + CSF surface tension
      if (s % std::max(cfg.redistance_every, 1) == 0) {
        redistance_level_set(state, cfg.narrow_band_layers);
        compute_curvature_and_csf(state, cfg.surface_tension_sigma);
      }

      const auto pp = state.host_phi_p();
      const auto pg = state.host_phi_g();
      const auto pa = state.host_phi_a();
      const auto fsx = copy_view_host(state.f_sig_x);
      const auto fsy = copy_view_host(state.f_sig_y);
      const auto fsz = copy_view_host(state.f_sig_z);

      solve_flow_step(cfg.dt, cfg.P_assist_pin, true, pp, pg, pa, fsx, fsy, fsz);

      Real max_rate = 0.0;
      for (Index c = 0; c < n_cells; ++c) {
        Real out_f = 0.0;
        for (Offset k = g.cf_off(c); k < g.cf_off(c + 1); ++k) {
          const Real gf = static_cast<Real>(g.cf_sgn(k)) * Gf[g.cf_ids(k)];
          if (gf > 0.0) out_f += gf;
        }
        max_rate = std::max(max_rate, out_f / std::max(g.c_vol[c], 1e-30));
      }
      Real dt_step = std::min(cfg.dt, cfg.t_assist_duration - t_assist);
      if (max_rate > 1e-12) {
        dt_step = std::min(dt_step, 0.45 / max_rate);
      }

      copy_host_to_view(Gf, state.vol_flux);
      transport_three_phase_mules(
          state.vol_flux, dt_step, cfg.cfl_max, cfg.compression_c_alpha,
          assist_inflow, state, boundary_outflow_vol);

      const auto pp_new = state.host_phi_p();
      const auto pg_new = state.host_phi_g();
      const auto pa_new = state.host_phi_a();
      solve_thermal_step(dt_step, cfg.T_assist, Gf, pp, pg, pa, pp_new, pg_new, pa_new);

      update_bounds_diagnostics();
      t_assist += dt_step;
      sim_time += dt_step;
      ++step_count;
    }
  }

  // Final CLSVOF level-set & curvature update and state sync
  redistance_level_set(state, cfg.narrow_band_layers);
  compute_curvature_and_csf(state, cfg.surface_tension_sigma);
  copy_host_to_view(ux, state.ux);
  copy_host_to_view(uy, state.uy);
  copy_host_to_view(uz, state.uz);
  copy_host_to_view(p, state.p);
  copy_host_to_view(T, state.T);
  copy_host_to_view(Gf, state.vol_flux);
  update_bounds_diagnostics();

  // Compute exact Tier-2 global phase conservation errors
  const auto final_vols = compute_phase_vols();
  const Real denom_v = std::max(total_vol, 1e-30);
  res.polymer_mass_error =
      std::abs((final_vols[0] - init_vol[0]) + boundary_outflow_vol[0]) / denom_v;
  res.assist_mass_error =
      std::abs((final_vols[1] - init_vol[1]) + boundary_outflow_vol[1]) / denom_v;
  res.air_mass_error =
      std::abs((final_vols[2] - init_vol[2]) + boundary_outflow_vol[2]) / denom_v;
  res.max_mass_error =
      std::max({res.polymer_mass_error, res.assist_mass_error, res.air_mass_error});

  res.converged = all_converged;
  res.total_steps = step_count;
  res.final_time_s = sim_time;
  res.max_partition_unity_error = max_pu_err;
  res.min_phi_observed = min_phi_obs;
  res.max_phi_observed = max_phi_obs;
  res.final_polymer_fill_fraction = final_vols[0] / denom_v;
  res.final_assist_volume_fraction = final_vols[1] / denom_v;
  res.final_air_volume_fraction = final_vols[2] / denom_v;

  // Compute axial RWT profile and gas penetration length
  res.rwt_profile = compute_rwt_profile(state, cfg.channel_axis, cfg.rwt_num_stations);
  const Real chan_len = std::max(ax_max - ax_min, 1e-12);

  // Penetration length from maximum axial station with assist fraction >= 0.10
  Real max_pen = 0.0;
  for (const auto& st : res.rwt_profile) {
    if (st.assist_fraction >= 0.10) {
      max_pen = std::max(max_pen, st.axial_pos_m - ax_min);
    }
  }
  res.gas_penetration_length_m = max_pen;
  res.gas_penetration_fraction = std::clamp(max_pen / chan_len, 0.0, 1.0);

  // Compute mean/min/max RWT across gas-cored stations (assist_fraction >= 0.15)
  Real rwt_sum = 0.0;
  Real rwt_min = std::numeric_limits<Real>::max();
  Real rwt_max = 0.0;
  int rwt_cnt = 0;
  for (const auto& st : res.rwt_profile) {
    if (st.assist_fraction >= 0.15) {
      rwt_sum += st.rwt_radial;
      rwt_min = std::min(rwt_min, st.rwt_radial);
      rwt_max = std::max(rwt_max, st.rwt_radial);
      ++rwt_cnt;
    }
  }
  if (rwt_cnt > 0) {
    res.mean_rwt_radial = rwt_sum / static_cast<Real>(rwt_cnt);
    res.min_rwt_radial = rwt_min;
    res.max_rwt_radial = rwt_max;
  }

  return res;
}

}  // namespace openmold::specialty
