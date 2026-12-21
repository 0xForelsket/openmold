// Benchmark 2: Pollock-Rebholz QR-Filtered Anderson Acceleration AA(m) &
// Analytical Cross-WLF Tangent Quasi-Newton vs Standard & Under-Relaxed Picard
// on Strongly Shear-Thinning Cross-WLF Flows (n = 0.22 - 0.30).
//
// Uses OpenMold's exact PolymerMaterial Cross-WLF model (opms.hpp) and real
// Kokkos Phase 0 HybridMesh + AnisotropicAMG + PCG solvers!
//
// Part 2A: Coupled 1D Graded BLM Thin-Wall Cross-WLF Slit Poiseuille + Brinkman Heating
// Part 2B: Full 3D Thin-Wall BLM Prism Mesh Nonlinear Cross-WLF Momentum Solve

#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

using namespace openmold;
using namespace openmold::mesh;
using namespace openmold::linalg;
using namespace openmold::materials;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ============================================================================
// Pollock-Rebholz (2023) QR-Filtered Anderson Acceleration AA(m)
// Uses Modified Gram-Schmidt thin QR on F_k = [df_{k-m}, ..., df_{k-1}]
// (avoids normal-equations kappa^2 squaring!) with angle/condition filtering
// so collinear history columns are cleanly dropped before solving R*gamma = Q^T*f_k.
// ============================================================================
class FilteredAnderson {
 public:
  FilteredAnderson(int m, Real beta = 1.0, Real sin_tol = 1e-6, Real gamma_cap = 50.0)
      : m_(m), beta_(beta), sin_tol_(sin_tol), gamma_cap_(gamma_cap) {}

  void reset() {
    has_prev_ = false;
    dX_.clear();
    dF_.clear();
  }

  // Given x_k and fixed-point evaluation g_k = G(x_k), returns x_{k+1}.
  // Residual f_k = g_k - x_k.
  std::vector<Real> step(const std::vector<Real>& x_k, const std::vector<Real>& g_k) {
    const size_t n = x_k.size();
    std::vector<Real> f_k(n);
    for (size_t i = 0; i < n; ++i) f_k[i] = g_k[i] - x_k[i];

    if (m_ <= 0 || !has_prev_) {
      x_prev_ = x_k;
      f_prev_ = f_k;
      has_prev_ = true;
      std::vector<Real> xn(n);
      for (size_t i = 0; i < n; ++i) xn[i] = x_k[i] + beta_ * f_k[i];
      return xn;
    }

    // Push newest secant pair (dx = x_k - x_prev, df = f_k - f_prev)
    std::vector<Real> dx(n), df(n);
    Real df_nrm2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
      dx[i] = x_k[i] - x_prev_[i];
      df[i] = f_k[i] - f_prev_[i];
      df_nrm2 += df[i] * df[i];
    }
    x_prev_ = x_k;
    f_prev_ = f_k;

    if (std::sqrt(df_nrm2) > 1e-30) {
      if (static_cast<int>(dF_.size()) >= m_) {
        dX_.erase(dX_.begin());
        dF_.erase(dF_.begin());
      }
      dX_.push_back(std::move(dx));
      dF_.push_back(std::move(df));
    }

    // Build filtered MGS thin QR from NEWEST column backward so newest secant info
    // is ALWAYS prioritized and older near-collinear columns are dropped!
    const int k_avail = static_cast<int>(dF_.size());
    std::vector<int> kept;
    std::vector<std::vector<Real>> Q;
    std::vector<std::vector<Real>> R;  // R[j] stores column j of upper-triangular R (size j+1)

    for (int idx = k_avail - 1; idx >= 0; --idx) {
      std::vector<Real> v = dF_[idx];
      Real v_orig = 0.0;
      for (Real val : v) v_orig += val * val;
      v_orig = std::sqrt(v_orig);
      if (v_orig <= 1e-30) continue;

      const int col = static_cast<int>(Q.size());
      std::vector<Real> r_col(col + 1, 0.0);
      // Two-pass Modified Gram-Schmidt for full machine-precision orthogonality
      for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < col; ++j) {
          Real h = 0.0;
          for (size_t i = 0; i < n; ++i) h += Q[j][i] * v[i];
          r_col[j] += h;
          for (size_t i = 0; i < n; ++i) v[i] -= h * Q[j][i];
        }
      }
      Real v_rem = 0.0;
      for (Real val : v) v_rem += val * val;
      v_rem = std::sqrt(v_rem);

      // Pollock-Rebholz angle filter: keep column only if sin(theta) = v_rem / v_orig >= sin_tol_
      if (v_rem >= sin_tol_ * v_orig) {
        r_col[col] = v_rem;
        for (Real& val : v) val /= v_rem;
        Q.push_back(std::move(v));
        R.push_back(std::move(r_col));
        kept.push_back(idx);
      }
    }

    const int mk = static_cast<int>(kept.size());
    if (mk == 0) {
      std::vector<Real> xn(n);
      for (size_t i = 0; i < n; ++i) xn[i] = x_k[i] + beta_ * f_k[i];
      return xn;
    }

    // Solve R * gamma = Q^T * f_k by back-substitution
    std::vector<Real> qtf(mk, 0.0);
    for (int j = 0; j < mk; ++j) {
      Real s = 0.0;
      for (size_t i = 0; i < n; ++i) s += Q[j][i] * f_k[i];
      qtf[j] = s;
    }
    std::vector<Real> gamma(mk, 0.0);
    for (int i = mk - 1; i >= 0; --i) {
      Real s = qtf[i];
      for (int j = i + 1; j < mk; ++j) s -= R[j][i] * gamma[j];
      gamma[i] = s / R[i][i];
    }

    // Safeguard: if ||gamma||_1 explodes (extreme nonlinearity jump), damp gracefully
    Real g_l1 = 0.0;
    for (Real c : gamma) g_l1 += std::abs(c);
    if (!std::isfinite(g_l1) || g_l1 > gamma_cap_) {
      const Real scale = std::isfinite(g_l1) ? (gamma_cap_ / g_l1) : 0.0;
      for (Real& c : gamma) c *= scale;
    }

    // Standard Walker-Ni / Pollock-Rebholz update using dX and dF:
    //   x_{k+1} = x_k + beta * f_k - sum_{j} gamma_j * (dX_j + beta * dF_j)
    std::vector<Real> xn(n);
    for (size_t i = 0; i < n; ++i) {
      Real v = x_k[i] + beta_ * f_k[i];
      for (int j = 0; j < mk; ++j) {
        const int idx = kept[j];
        v -= gamma[j] * (dX_[idx][i] + beta_ * dF_[idx][i]);
      }
      xn[i] = v;
    }
    return xn;
  }

 private:
  int m_;
  Real beta_;
  Real sin_tol_;
  Real gamma_cap_;
  bool has_prev_{false};
  std::vector<Real> x_prev_;
  std::vector<Real> f_prev_;
  std::vector<std::vector<Real>> dX_;
  std::vector<std::vector<Real>> dF_;
};

// Build realistic strongly shear-thinning Cross-WLF resin with specified power-law index n
PolymerMaterial make_cross_wlf_resin(Real n_index, Real tau_star = 48000.0) {
  PolymerMaterial mat;
  mat.use_power_law = false;
  mat.use_castro_macosko = false;
  mat.cross_wlf.n = n_index;
  mat.cross_wlf.tau_star = tau_star;
  mat.cross_wlf.D1 = 1.5e11;
  mat.cross_wlf.D2 = 373.15;
  mat.cross_wlf.D3 = 0.0;
  mat.cross_wlf.A1 = 25.5;
  mat.cross_wlf.A2_tilde = 51.6;
  mat.cross_wlf.T_no_flow = 393.15;
  mat.cross_wlf.eta_max = 1.0e7;
  mat.T_melt_ref = 513.15;
  mat.T_mold_ref = 333.15;
  return mat;
}

// Exact analytical Cross-WLF directional tangent viscosity:
//   s = r^(1-n) / (1 + r^(1-n)) in [0, 1),  eta_tan = eta * (1 - (1 - n) * s) in (n*eta, eta].
// Zero singularity at gamma_dot = 0 and strictly positive/SPD for all n > 0!
Real cross_wlf_tangent_viscosity(const PolymerMaterial& mat, Real gd, Real T, Real p) {
  const Real eta = mat.viscosity(gd, T, p);
  if (T <= mat.cross_wlf.T_no_flow || gd <= 1e-12 || eta >= mat.cross_wlf.eta_max * 0.999999) {
    return eta;
  }
  const Real eta0 = mat.viscosity(0.0, T, p);
  const Real r_pow = std::pow((eta0 * gd) / mat.cross_wlf.tau_star, 1.0 - mat.cross_wlf.n);
  const Real s = r_pow / (1.0 + r_pow);
  return eta * (1.0 - (1.0 - mat.cross_wlf.n) * s);
}

std::vector<Real> solve_tridiag(
    const std::vector<Real>& a, const std::vector<Real>& b,
    const std::vector<Real>& c, const std::vector<Real>& rhs) {
  const int n = static_cast<int>(b.size());
  std::vector<Real> cp(n, 0.0), dp(n, 0.0), x(n, 0.0);
  cp[0] = c[0] / b[0];
  dp[0] = rhs[0] / b[0];
  for (int i = 1; i < n; ++i) {
    const Real denom = b[i] - a[i] * cp[i - 1];
    cp[i] = (i < n - 1) ? (c[i] / denom) : 0.0;
    dp[i] = (rhs[i] - a[i] * dp[i - 1]) / denom;
  }
  x[n - 1] = dp[n - 1];
  for (int i = n - 2; i >= 0; --i) x[i] = dp[i] - cp[i] * x[i + 1];
  return x;
}

// ============================================================================
// PART 2A: 1D Graded BLM Thin-Wall Cross-WLF Slit Poiseuille + Brinkman Flow
// Realistic hot-core molten polymer flow with high-viscosity cooled wall layer
// and strong viscous shear heating (+10 to +35 K Brinkman rise).
// ============================================================================
struct SlitProblem {
  int N{64};
  Real half_H{0.00075};   // 1.5 mm thin-wall cavity -> 0.75 mm half-gap
  Real dP_dx{1.8e8};      // 180 MPa/m filling pressure gradient
  Real k_th{0.18};        // W/(m*K)
  Real rho_cp{2.1e6};     // J/(m^3*K)
  Real L_char{0.012};     // Graetz axial thermal entry length (m)
  Real T_wall{453.15};    // mold-polymer interface temp during fast filling (180 C, above T_no_flow)
  Real T_inlet{513.15};   // melt inlet temp (240 C)
  PolymerMaterial mat;

  std::vector<Real> z_face, z_cell, dz;

  void build_graded_mesh(int n_cells, Real growth = 1.06) {
    N = n_cells;
    z_face.resize(N + 1, 0.0);
    std::vector<Real> w(N);
    Real sum_w = 0.0;
    for (int i = 0; i < N; ++i) {
      w[i] = std::pow(growth, i);
      sum_w += w[i];
    }
    dz.resize(N);
    z_cell.resize(N);
    for (int i = 0; i < N; ++i) {
      dz[i] = half_H * (w[i] / sum_w);
      z_face[i + 1] = z_face[i] + dz[i];
      z_cell[i] = 0.5 * (z_face[i] + z_face[i + 1]);
    }
  }

  void eval_face_props(
      const std::vector<Real>& u, const std::vector<Real>& T,
      std::vector<Real>& gd_f, std::vector<Real>& eta_f, std::vector<Real>& T_f) const {
    gd_f.resize(N + 1);
    eta_f.resize(N + 1);
    T_f.resize(N + 1);
    gd_f[0] = std::abs(u[0]) / z_cell[0];
    T_f[0] = 0.5 * (T_wall + T[0]);
    eta_f[0] = mat.viscosity(gd_f[0], T_f[0], 0.0);
    for (int f = 1; f < N; ++f) {
      const Real dist = z_cell[f] - z_cell[f - 1];
      gd_f[f] = std::abs(u[f] - u[f - 1]) / dist;
      const Real alpha = (z_face[f] - z_cell[f - 1]) / dist;
      T_f[f] = (1.0 - alpha) * T[f - 1] + alpha * T[f];
      eta_f[f] = mat.viscosity(gd_f[f], T_f[f], 0.0);
    }
    gd_f[N] = 0.0;
    T_f[N] = T[N - 1];
    eta_f[N] = mat.viscosity(0.0, T_f[N], 0.0);
  }

  Real nonlinear_residual(
      const std::vector<Real>& u, const std::vector<Real>& T,
      std::vector<Real>& Ru, std::vector<Real>& RT) const {
    std::vector<Real> gd_f, eta_f, T_f;
    eval_face_props(u, T, gd_f, eta_f, T_f);
    Ru.assign(N, 0.0);
    RT.assign(N, 0.0);

    Real nrm_u = 0.0, nrm_rhs_u = 0.0;
    Real nrm_T = 0.0, nrm_rhs_T = 0.0;
    for (int i = 0; i < N; ++i) {
      const Real dist_L = (i == 0) ? z_cell[0] : (z_cell[i] - z_cell[i - 1]);
      const Real tau_L = eta_f[i] * ((i == 0) ? u[0] : (u[i] - u[i - 1])) / dist_L;
      Real tau_R = 0.0;
      if (i + 1 < N) {
        const Real dist_R = z_cell[i + 1] - z_cell[i];
        tau_R = eta_f[i + 1] * (u[i + 1] - u[i]) / dist_R;
      }
      const Real rhs_u = dP_dx * dz[i];
      Ru[i] = (tau_L - tau_R) - rhs_u;
      nrm_u += Ru[i] * Ru[i];
      nrm_rhs_u += rhs_u * rhs_u;

      const Real q_L = k_th * ((i == 0) ? (T[0] - T_wall) : (T[i] - T[i - 1])) / dist_L;
      Real q_R = 0.0;
      if (i + 1 < N) {
        const Real dist_R = z_cell[i + 1] - z_cell[i];
        q_R = k_th * (T[i + 1] - T[i]) / dist_R;
      }
      const Real gd_c = 0.5 * (gd_f[i] + gd_f[i + 1]);
      const Real eta_c = mat.viscosity(gd_c, T[i], 0.0);
      const Real q_visc = eta_c * gd_c * gd_c * dz[i];
      const Real conv = (rho_cp * std::max(u[i], 0.0) / L_char) * dz[i];
      const Real rhs_T = q_visc + conv * T_inlet;
      RT[i] = (q_L - q_R) + conv * T[i] - rhs_T;
      nrm_T += RT[i] * RT[i];
      nrm_rhs_T += rhs_T * rhs_T;
    }
    const Real rel_u = std::sqrt(nrm_u) / std::max(std::sqrt(nrm_rhs_u), 1e-30);
    const Real rel_T = std::sqrt(nrm_T) / std::max(std::sqrt(nrm_rhs_T), 1e-30);
    return std::max(rel_u, rel_T);
  }

  // Standard Picard fixed-point evaluation (u, T) -> G(u, T) = (u_new, T_new)
  void picard_map(
      const std::vector<Real>& u, const std::vector<Real>& T,
      std::vector<Real>& u_new, std::vector<Real>& T_new) const {
    std::vector<Real> gd_f, eta_f, T_f;
    eval_face_props(u, T, gd_f, eta_f, T_f);

    std::vector<Real> a(N, 0.0), b(N, 0.0), c(N, 0.0), rhs(N, 0.0);
    for (int i = 0; i < N; ++i) {
      const Real dist_L = (i == 0) ? z_cell[0] : (z_cell[i] - z_cell[i - 1]);
      const Real gL = eta_f[i] / dist_L;
      b[i] += gL;
      if (i > 0) a[i] = -gL;
      if (i + 1 < N) {
        const Real dist_R = z_cell[i + 1] - z_cell[i];
        const Real gR = eta_f[i + 1] / dist_R;
        b[i] += gR;
        c[i] = -gR;
      }
      rhs[i] = dP_dx * dz[i];
    }
    u_new = solve_tridiag(a, b, c, rhs);

    // Solve implicit energy using updated velocity u_new
    std::fill(a.begin(), a.end(), 0.0);
    std::fill(b.begin(), b.end(), 0.0);
    std::fill(c.begin(), c.end(), 0.0);
    std::fill(rhs.begin(), rhs.end(), 0.0);
    std::vector<Real> gd_n, eta_n, Tf_n;
    eval_face_props(u_new, T, gd_n, eta_n, Tf_n);
    for (int i = 0; i < N; ++i) {
      const Real dist_L = (i == 0) ? z_cell[0] : (z_cell[i] - z_cell[i - 1]);
      const Real gL = k_th / dist_L;
      b[i] += gL;
      if (i > 0) a[i] = -gL;
      else rhs[i] += gL * T_wall;
      if (i + 1 < N) {
        const Real dist_R = z_cell[i + 1] - z_cell[i];
        const Real gR = k_th / dist_R;
        b[i] += gR;
        c[i] = -gR;
      }
      const Real gd_c = 0.5 * (gd_n[i] + gd_n[i + 1]);
      const Real eta_c = mat.viscosity(gd_c, T[i], 0.0);
      const Real q_visc = eta_c * gd_c * gd_c * dz[i];
      const Real conv = (rho_cp * std::max(u_new[i], 0.0) / L_char) * dz[i];
      b[i] += conv;
      rhs[i] += q_visc + conv * T_inlet;
    }
    T_new = solve_tridiag(a, b, c, rhs);
  }

  // Analytical Cross-WLF Tangent Quasi-Newton step (exact SPD momentum tangent + energy)
  void tangent_map(
      const std::vector<Real>& u, const std::vector<Real>& T,
      std::vector<Real>& u_new, std::vector<Real>& T_new) const {
    std::vector<Real> gd_f, eta_f, T_f, Ru, RT;
    eval_face_props(u, T, gd_f, eta_f, T_f);
    nonlinear_residual(u, T, Ru, RT);

    std::vector<Real> a(N, 0.0), b(N, 0.0), c(N, 0.0), rhs(N, 0.0);
    for (int i = 0; i < N; ++i) {
      const Real dist_L = (i == 0) ? z_cell[0] : (z_cell[i] - z_cell[i - 1]);
      const Real gL = cross_wlf_tangent_viscosity(mat, gd_f[i], T_f[i], 0.0) / dist_L;
      b[i] += gL;
      if (i > 0) a[i] = -gL;
      if (i + 1 < N) {
        const Real dist_R = z_cell[i + 1] - z_cell[i];
        const Real gR = cross_wlf_tangent_viscosity(mat, gd_f[i + 1], T_f[i + 1], 0.0) / dist_R;
        b[i] += gR;
        c[i] = -gR;
      }
      rhs[i] = -Ru[i];
    }
    auto du = solve_tridiag(a, b, c, rhs);
    u_new.resize(N);
    for (int i = 0; i < N; ++i) u_new[i] = std::max(0.0, u[i] + du[i]);

    // Update energy using u_new
    std::vector<Real> u_dummy;
    picard_map(u_new, T, u_dummy, T_new);
  }
};

Real vec_rel_err(const std::vector<Real>& ref, const std::vector<Real>& x) {
  Real num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const Real d = ref[i] - x[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

// ============================================================================
// PART 2B: Full 3D BLM Prism Mesh Nonlinear Cross-WLF Solve using OpenMold AMG
// ============================================================================
struct BLM3DCrossWLF {
  HybridMesh mesh;
  Real H{0.0015};
  Real dP_dx{2.5e8};
  PolymerMaterial mat;
  std::vector<Real> cell_T;
  int32_t pid_zmin{-1}, pid_zmax{-1};

  std::vector<Offset> cf_off;
  std::vector<Index> cf_ids, f_own, f_nei;
  std::vector<int32_t> f_pat;
  std::vector<Real> f_dmag, f_dist;

  void init(Index nx, Index ny, Real n_index) {
    mesh = make_thin_wall_blm_prism_mesh(nx, ny, 4, 2, 0.06, 0.04, H, 1.3);
    pid_zmin = mesh.patch_id("z_min");
    pid_zmax = mesh.patch_id("z_max");
    mat = make_cross_wlf_resin(n_index, 48000.0);

    const Index nc = mesh.num_cells();
    const auto& cz = mesh.host_cell_cz();
    cell_T.resize(nc);
    for (Index c = 0; c < nc; ++c) {
      const Real s = 2.0 * std::min(cz[c], H - cz[c]) / H;
      const Real profile = 1.0 - std::pow(1.0 - s, 3.0);
      cell_T[c] = 408.15 + 110.0 * profile;
    }

    auto cf_off_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_face_offsets);
    auto cf_ids_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_faces);
    auto f_own_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_owner);
    auto f_nei_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_neighbor);
    auto f_pat_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_patch);
    auto f_dmag_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_delta_mag);
    auto f_dist_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_dist);

    cf_off.resize(cf_off_m.extent(0));
    for (size_t i = 0; i < cf_off.size(); ++i) cf_off[i] = cf_off_m(i);
    cf_ids.resize(cf_ids_m.extent(0));
    for (size_t i = 0; i < cf_ids.size(); ++i) cf_ids[i] = cf_ids_m(i);
    const size_t nf = f_own_m.extent(0);
    f_own.resize(nf); f_nei.resize(nf); f_pat.resize(nf); f_dmag.resize(nf); f_dist.resize(nf);
    for (size_t i = 0; i < nf; ++i) {
      f_own[i] = f_own_m(i); f_nei[i] = f_nei_m(i); f_pat[i] = f_pat_m(i);
      f_dmag[i] = f_dmag_m(i); f_dist[i] = f_dist_m(i);
    }
  }

  std::tuple<CSRMatrix<Real>, View1D<Real>, Real> assemble(
      const std::vector<Real>& u, bool use_tangent) const {
    const Index nc = mesh.num_cells();
    const auto& c_vol = mesh.host_cell_volumes();

    std::vector<Offset> rp(nc + 1, 0);
    std::vector<Index> ci;
    std::vector<Real> val;
    std::vector<Real> h_rhs(nc, 0.0);
    ci.reserve(static_cast<size_t>(nc) * 7);
    val.reserve(static_cast<size_t>(nc) * 7);
    std::vector<std::pair<Index, Real>> entries;
    entries.reserve(16);

    Real res_sq = 0.0, rhs_sq = 0.0;
    for (Index c = 0; c < nc; ++c) {
      entries.clear();
      Real diag = 0.0;
      Real flux_sum = 0.0;
      const Real rhs_c = dP_dx * c_vol[c];

      for (Offset k = cf_off[c]; k < cf_off[c + 1]; ++k) {
        const Index fid = cf_ids[k];
        const Index own = f_own[fid];
        const Index nei = f_nei[fid];
        const Real dist = std::max(f_dist[fid], 1e-30);
        const Real geom = f_dmag[fid] / dist;

        if (nei >= 0) {
          const Index other = (own == c) ? nei : own;
          const Real du = u[c] - u[other];
          const Real gd = std::abs(du) / dist;
          const Real Tf = 0.5 * (cell_T[c] + cell_T[other]);
          const Real eta_sec = mat.viscosity(gd, Tf, 0.0);
          flux_sum += eta_sec * geom * du;
          const Real eta_op = use_tangent
              ? cross_wlf_tangent_viscosity(mat, gd, Tf, 0.0)
              : eta_sec;
          const Real trans = eta_op * geom;
          diag += trans;
          entries.push_back({other, -trans});
        } else {
          const int32_t pid = f_pat[fid];
          if (pid == pid_zmin || pid == pid_zmax) {
            const Real du = u[c];
            const Real gd = std::abs(du) / dist;
            const Real Tf = 0.5 * (cell_T[c] + 403.15);
            const Real eta_sec = mat.viscosity(gd, Tf, 0.0);
            flux_sum += eta_sec * geom * du;
            const Real eta_op = use_tangent
                ? cross_wlf_tangent_viscosity(mat, gd, Tf, 0.0)
                : eta_sec;
            diag += eta_op * geom;
          }
        }
      }

      entries.push_back({c, diag});
      std::sort(entries.begin(), entries.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      for (const auto& [col, v] : entries) {
        if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[c] && ci.back() == col) {
          val.back() += v;
        } else {
          ci.push_back(col);
          val.push_back(v);
        }
      }
      rp[c + 1] = static_cast<Offset>(ci.size());

      const Real r_c = flux_sum - rhs_c;
      h_rhs[c] = use_tangent ? (-r_c) : rhs_c;
      res_sq += r_c * r_c;
      rhs_sq += rhs_c * rhs_c;
    }

    CSRMatrix<Real> A = CSRMatrix<Real>::from_host(nc, nc, rp, ci, val);
    View1D<Real> rhs_v("nl_rhs", nc);
    auto rm = Kokkos::create_mirror_view(rhs_v);
    for (Index c = 0; c < nc; ++c) rm(c) = h_rhs[c];
    Kokkos::deep_copy(rhs_v, rm);
    return {A, rhs_v, std::sqrt(res_sq) / std::max(std::sqrt(rhs_sq), 1e-30)};
  }

  std::vector<Real> solve_linear(
      const CSRMatrix<Real>& A, const View1D<Real>& rhs,
      const std::vector<Real>& x0, Real lin_tol, int& total_lin_iters) const {
    AMGOptions aopts;
    aopts.strength_threshold = 0.25;
    aopts.double_pairwise = true;
    aopts.smooth_prolongation = true;
    aopts.smoother_degree = 2;
    AnisotropicAMG<Real> amg(A, aopts);

    SolverOptions sopts;
    sopts.rel_tol = lin_tol;
    sopts.max_iters = 100;

    View1D<Real> x("nl_x", A.num_rows);
    auto xm = Kokkos::create_mirror_view(x);
    for (Index i = 0; i < A.num_rows; ++i) xm(i) = x0[i];
    Kokkos::deep_copy(x, xm);

    auto res = solve_pcg(A, rhs, x, amg, sopts);
    total_lin_iters += res.iterations;

    Kokkos::deep_copy(xm, x);
    std::vector<Real> out(A.num_rows);
    for (Index i = 0; i < A.num_rows; ++i) out[i] = xm(i);
    return out;
  }
};

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "==============================================================================\n";
    std::cout << "BENCHMARK 2: QR-Filtered Anderson AA(m) & Cross-WLF Tangent vs Picard\n";
    std::cout << "==============================================================================\n\n";

    const Real tol = 1e-10;
    const int max_nl = 250;

    // ------------------------------------------------------------------------
    // PART 2A: Coupled 1D Non-Isothermal Cross-WLF Slit + Brinkman Heating
    // ------------------------------------------------------------------------
    std::cout << "--- PART 2A: Coupled Non-Isothermal Cross-WLF Slit + Brinkman (tol = 1e-10) ---\n";
    for (Real n_idx : {0.30, 0.28, 0.25, 0.22}) {
      SlitProblem prob;
      prob.mat = make_cross_wlf_resin(n_idx, 48000.0);
      prob.build_graded_mesh(64, 1.06);

      // Realistic warm initial guess
      std::vector<Real> u0(prob.N, 0.20);
      std::vector<Real> T0(prob.N, 500.0);

      // Compute exact reference to 1e-13 with Tangent QN
      std::vector<Real> u_ref = u0, T_ref = T0;
      {
        for (int it = 0; it < 200; ++it) {
          std::vector<Real> Ru, RT;
          if (prob.nonlinear_residual(u_ref, T_ref, Ru, RT) < 1e-13) break;
          std::vector<Real> ug, Tg;
          prob.tangent_map(u_ref, T_ref, ug, Tg);
          u_ref = std::move(ug);
          T_ref = std::move(Tg);
        }
      }
      const Real u_max = *std::max_element(u_ref.begin(), u_ref.end());
      const Real T_max = *std::max_element(T_ref.begin(), T_ref.end());
      const Real gd_wall = u_ref[0] / prob.z_cell[0];
      std::cout << "\nCross-WLF n = " << std::setprecision(2) << n_idx
                << " | u_max=" << std::setprecision(3) << u_max << " m/s"
                << " | T_max=" << std::setprecision(2) << T_max << " K (Brinkman +dT="
                << (T_max - prob.T_inlet) << " K)"
                << " | wall shear_rate=" << std::setprecision(0) << gd_wall << " s^-1\n";

      struct RunMetric {
        std::string name;
        bool conv;
        int iters;
        double ms;
        Real final_res;
        Real err_u;
      };
      std::vector<RunMetric> results;
      const int reps = 20;

      auto run_picard = [&](Real omega, const std::string& name) {
        bool conv = false;
        int iters = max_nl;
        Real fres = 1.0;
        std::vector<Real> u, T;
        auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
          u = u0; T = T0;
          conv = false; iters = max_nl;
          for (int it = 1; it <= max_nl; ++it) {
            std::vector<Real> ug, Tg;
            prob.picard_map(u, T, ug, Tg);
            for (int i = 0; i < prob.N; ++i) {
              u[i] = std::max(0.0, (1.0 - omega) * u[i] + omega * ug[i]);
              T[i] = (1.0 - omega) * T[i] + omega * Tg[i];
            }
            std::vector<Real> Ru, RT;
            fres = prob.nonlinear_residual(u, T, Ru, RT);
            if (fres < tol) { conv = true; iters = it; break; }
          }
        }
        auto t1 = Clock::now();
        results.push_back({name, conv, iters, elapsed_ms(t0, t1) / reps, fres, vec_rel_err(u_ref, u)});
      };

      auto run_aa = [&](int m, Real beta, const std::string& name, bool on_tangent = false) {
        bool conv = false;
        int iters = max_nl;
        Real fres = 1.0;
        std::vector<Real> u, T;
        const Real T_scale = 1.0 / 500.0;
        auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
          u = u0; T = T0;
          FilteredAnderson aa(m, beta, 1e-6, 15.0);
          conv = false; iters = max_nl;
          for (int it = 1; it <= max_nl; ++it) {
            std::vector<Real> ug, Tg;
            if (on_tangent) prob.tangent_map(u, T, ug, Tg);
            else prob.picard_map(u, T, ug, Tg);

            if (m > 0) {
              std::vector<Real> x(2 * prob.N), g(2 * prob.N);
              for (int i = 0; i < prob.N; ++i) {
                x[i] = u[i]; x[prob.N + i] = T[i] * T_scale;
                g[i] = ug[i]; g[prob.N + i] = Tg[i] * T_scale;
              }
              auto xn = aa.step(x, g);
              // Positivity safeguard on u and physical bounds on T
              bool bad = false;
              for (int i = 0; i < prob.N; ++i) {
                if (xn[i] <= 0.0 || xn[prob.N + i] / T_scale < 350.0 || xn[prob.N + i] / T_scale > 700.0) {
                  bad = true; break;
                }
              }
              if (bad) {
                Real blend = 0.5;
                bool ok = false;
                for (int bs = 0; bs < 6; ++bs) {
                  bool b2 = false;
                  for (int i = 0; i < prob.N; ++i) {
                    const Real ui = (1.0 - blend) * ug[i] + blend * xn[i];
                    const Real Ti = ((1.0 - blend) * Tg[i] * T_scale + blend * xn[prob.N + i]) / T_scale;
                    if (ui <= 0.0 || Ti < 350.0 || Ti > 700.0) { b2 = true; break; }
                  }
                  if (!b2) {
                    for (int i = 0; i < prob.N; ++i) {
                      u[i] = (1.0 - blend) * ug[i] + blend * xn[i];
                      T[i] = ((1.0 - blend) * Tg[i] * T_scale + blend * xn[prob.N + i]) / T_scale;
                    }
                    ok = true;
                    break;
                  }
                  blend *= 0.5;
                }
                if (!ok) { u = ug; T = Tg; aa.reset(); }
              } else {
                for (int i = 0; i < prob.N; ++i) {
                  u[i] = xn[i];
                  T[i] = xn[prob.N + i] / T_scale;
                }
              }
            } else {
              u = ug; T = Tg;
            }
            std::vector<Real> Ru, RT;
            fres = prob.nonlinear_residual(u, T, Ru, RT);
            if (fres < tol) { conv = true; iters = it; break; }
          }
        }
        auto t1 = Clock::now();
        results.push_back({name, conv, iters, elapsed_ms(t0, t1) / reps, fres, vec_rel_err(u_ref, u)});
      };

      run_picard(0.6, "Picard (alpha=0.6, OM def)");
      run_picard(1.0, "Picard (alpha=1.0)");
      run_aa(3, 1.0, "Filtered Anderson AA(3)");
      run_aa(5, 1.0, "Filtered Anderson AA(5)");
      run_aa(0, 1.0, "Cross-WLF Tangent QN", true);
      run_aa(3, 1.0, "Tangent QN + AA(3)", true);

      // Baseline = OpenMold default under-relaxed Picard (alpha=0.6)
      const double base_ms = results[0].ms;
      const int base_it = results[0].iters;

      std::cout << "  Method                     | Conv | Iters | Time(ms) | IterRed | WallSpd | FinalRes | RelErr(u)\n";
      std::cout << "  ---------------------------+------+-------+----------+---------+---------+----------+----------\n";
      for (const auto& m : results) {
        std::cout << "  " << std::left << std::setw(26) << m.name << " | "
                  << (m.conv ? " YES" : "  NO") << " | "
                  << std::right << std::setw(5) << m.iters << " | "
                  << std::setw(8) << std::setprecision(3) << m.ms << " | "
                  << std::setw(6) << std::setprecision(2) << (static_cast<double>(base_it) / std::max(m.iters, 1)) << "x | "
                  << std::setw(6) << (base_ms / std::max(m.ms, 1e-6)) << "x | "
                  << std::scientific << std::setprecision(1) << m.final_res << " | "
                  << m.err_u << std::fixed << "\n";
      }
    }

    // ------------------------------------------------------------------------
    // PART 2B: Full 3D BLM Prism Mesh Nonlinear Cross-WLF Momentum (OpenMold AMG!)
    // ------------------------------------------------------------------------
    std::cout << "\n--- PART 2B: 3D BLM Prism Mesh Cross-WLF Momentum Solve (OpenMold AMG+PCG, tol=1e-10) ---\n";
    for (Real n_idx : {0.28, 0.22}) {
      BLM3DCrossWLF prob3d;
      prob3d.init(12, 10, n_idx);  // 2,400 graded BLM prisms (~67:1 aspect ratio)
      const Index nc = prob3d.mesh.num_cells();
      std::vector<Real> u_init(nc, 0.10);

      std::cout << "\n3D BLM Prism Mesh (cells=" << nc << ", Cross-WLF n=" << std::setprecision(2) << n_idx << "):\n";

      // Reference via Tangent Newton to 1e-13
      std::vector<Real> u_ref = u_init;
      {
        int dummy_lin = 0;
        for (int it = 1; it <= 30; ++it) {
          auto [J, rhs, r] = prob3d.assemble(u_ref, true);
          if (r < 1e-13) break;
          auto du = prob3d.solve_linear(J, rhs, std::vector<Real>(nc, 0.0), 1e-12, dummy_lin);
          for (Index i = 0; i < nc; ++i) u_ref[i] = std::max(0.0, u_ref[i] + du[i]);
        }
      }

      struct M3D {
        std::string name;
        bool conv;
        int nl_iters;
        int lin_iters;
        double ms;
        Real fres;
        Real err;
      };
      std::vector<M3D> r3d;
      const int max_nl_3d = 150;

      // 1) Under-relaxed Picard (alpha = 0.6 — OpenMold fill_pack_solver default)
      {
        std::vector<Real> u = u_init;
        int lin_it = 0, nl_it = max_nl_3d;
        bool conv = false;
        Real fres = 1.0;
        auto t0 = Clock::now();
        for (int it = 1; it <= max_nl_3d; ++it) {
          auto [A, rhs, r] = prob3d.assemble(u, false);
          fres = r;
          if (r < tol) { conv = true; nl_it = it - 1; break; }
          auto ug = prob3d.solve_linear(A, rhs, u, std::max(1e-12, std::min(1e-4, 0.05 * r)), lin_it);
          for (Index i = 0; i < nc; ++i) u[i] = 0.4 * u[i] + 0.6 * ug[i];
        }
        auto t1 = Clock::now();
        r3d.push_back({"Picard (alpha=0.6, OM def)", conv, nl_it, lin_it, elapsed_ms(t0, t1), fres, vec_rel_err(u_ref, u)});
      }

      // 2) Unrelaxed Picard (alpha = 1.0)
      {
        std::vector<Real> u = u_init;
        int lin_it = 0, nl_it = max_nl_3d;
        bool conv = false;
        Real fres = 1.0;
        auto t0 = Clock::now();
        for (int it = 1; it <= max_nl_3d; ++it) {
          auto [A, rhs, r] = prob3d.assemble(u, false);
          fres = r;
          if (r < tol) { conv = true; nl_it = it - 1; break; }
          u = prob3d.solve_linear(A, rhs, u, std::max(1e-12, std::min(1e-4, 0.05 * r)), lin_it);
        }
        auto t1 = Clock::now();
        r3d.push_back({"Picard (alpha=1.0)", conv, nl_it, lin_it, elapsed_ms(t0, t1), fres, vec_rel_err(u_ref, u)});
      }

      // 3) Pollock-Rebholz QR-Filtered Anderson AA(3) & AA(5) with positivity safeguard
      for (int m_aa : {3, 5}) {
        std::vector<Real> u = u_init;
        FilteredAnderson aa(m_aa, 0.85, 1e-6, 15.0);
        int lin_it = 0, nl_it = max_nl_3d;
        bool conv = false;
        Real fres = 1.0;
        auto t0 = Clock::now();
        for (int it = 1; it <= max_nl_3d; ++it) {
          auto [A, rhs, r] = prob3d.assemble(u, false);
          fres = r;
          if (r < tol) { conv = true; nl_it = it - 1; break; }
          auto ug = prob3d.solve_linear(A, rhs, u, std::max(1e-12, 1e-3 * r), lin_it);
          auto un = aa.step(u, ug);
          // Positivity safeguard: if extrapolation overshoots below 0, blend back toward Picard ug
          Real min_un = *std::min_element(un.begin(), un.end());
          if (min_un <= 0.0) {
            Real blend = 0.5;
            bool ok = false;
            for (int bs = 0; bs < 6; ++bs) {
              Real mval = 1e30;
              for (Index i = 0; i < nc; ++i) {
                const Real v = (1.0 - blend) * ug[i] + blend * un[i];
                if (v < mval) mval = v;
              }
              if (mval > 0.0) {
                for (Index i = 0; i < nc; ++i) un[i] = (1.0 - blend) * ug[i] + blend * un[i];
                ok = true;
                break;
              }
              blend *= 0.5;
            }
            if (!ok) {
              un = ug;
              aa.reset();
            }
          }
          u = std::move(un);
        }
        auto t1 = Clock::now();
        r3d.push_back({"Filtered Anderson AA(" + std::to_string(m_aa) + ")", conv, nl_it, lin_it,
                       elapsed_ms(t0, t1), fres, vec_rel_err(u_ref, u)});
      }

      // 4) Exact Analytical Cross-WLF Directional Tangent Newton (SPD!)
      {
        std::vector<Real> u = u_init;
        int lin_it = 0, nl_it = max_nl_3d;
        bool conv = false;
        Real fres = 1.0;
        auto t0 = Clock::now();
        for (int it = 1; it <= max_nl_3d; ++it) {
          auto [J, rhs, r] = prob3d.assemble(u, true);
          fres = r;
          if (r < tol) { conv = true; nl_it = it - 1; break; }
          auto du = prob3d.solve_linear(J, rhs, std::vector<Real>(nc, 0.0),
                                        std::max(1e-12, std::min(1e-4, 0.05 * r)), lin_it);
          for (Index i = 0; i < nc; ++i) u[i] = std::max(0.0, u[i] + du[i]);
        }
        auto t1 = Clock::now();
        r3d.push_back({"Cross-WLF Tangent Newton", conv, nl_it, lin_it, elapsed_ms(t0, t1), fres, vec_rel_err(u_ref, u)});
      }

      const double base_ms = r3d[0].ms;
      const int base_nl = r3d[0].nl_iters;
      std::cout << "  Method                     | Conv | NL_It | AMG_PCG | Time(ms) | IterRed | WallSpd | FinalRes | RelErr\n";
      std::cout << "  ---------------------------+------+-------+---------+----------+---------+---------+----------+----------\n";
      for (const auto& m : r3d) {
        std::cout << "  " << std::left << std::setw(26) << m.name << " | "
                  << (m.conv ? " YES" : "  NO") << " | "
                  << std::right << std::setw(5) << m.nl_iters << " | "
                  << std::setw(7) << m.lin_iters << " | "
                  << std::setw(8) << std::setprecision(1) << m.ms << " | "
                  << std::setw(6) << std::setprecision(2) << (static_cast<double>(base_nl) / std::max(m.nl_iters, 1)) << "x | "
                  << std::setw(6) << (base_ms / std::max(m.ms, 1e-6)) << "x | "
                  << std::scientific << std::setprecision(1) << m.fres << " | "
                  << m.err << std::fixed << "\n";
      }
    }
  }
  Kokkos::finalize();
  return 0;
}
