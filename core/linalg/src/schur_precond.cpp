#include <openmold/linalg/schur_precond.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace openmold::linalg {

namespace {

struct HostCSR {
  Index rows{0};
  Index cols{0};
  std::vector<Offset> rp;
  std::vector<Index> ci;
  std::vector<Real> val;
};

HostCSR copy_to_host(const CSRMatrix<Real>& A) {
  HostCSR h;
  h.rows = A.num_rows;
  h.cols = A.num_cols;
  h.rp.resize(A.row_ptr.extent(0));
  h.ci.resize(A.col_idx.extent(0));
  h.val.resize(A.values.extent(0));
  auto rp_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, A.row_ptr);
  auto ci_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, A.col_idx);
  auto val_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, A.values);
  for (size_t i = 0; i < h.rp.size(); ++i) h.rp[i] = rp_m(i);
  for (size_t i = 0; i < h.ci.size(); ++i) {
    h.ci[i] = ci_m(i);
    h.val[i] = val_m(i);
  }
  return h;
}

HostCSR transpose_csr(const HostCSR& A) {
  HostCSR AT;
  AT.rows = A.cols;
  AT.cols = A.rows;
  AT.rp.assign(static_cast<size_t>(AT.rows) + 1, 0);
  for (Index c : A.ci) AT.rp[static_cast<size_t>(c) + 1]++;
  for (Index i = 0; i < AT.rows; ++i) {
    AT.rp[static_cast<size_t>(i) + 1] += AT.rp[static_cast<size_t>(i)];
  }
  AT.ci.resize(A.ci.size());
  AT.val.resize(A.val.size());
  std::vector<Offset> cur = AT.rp;
  for (Index r = 0; r < A.rows; ++r) {
    for (Offset k = A.rp[static_cast<size_t>(r)]; k < A.rp[static_cast<size_t>(r) + 1]; ++k) {
      const Index c = A.ci[static_cast<size_t>(k)];
      const Offset pos = cur[static_cast<size_t>(c)]++;
      AT.ci[static_cast<size_t>(pos)] = r;
      AT.val[static_cast<size_t>(pos)] = A.val[static_cast<size_t>(k)];
    }
  }
  return AT;
}

// Compute K = B * diag(w) * Bt + diag(c_diag) on host.
HostCSR build_weighted_bbt(
    const HostCSR& B,
    const HostCSR& Bt,
    const std::vector<Real>& w_u,
    const std::vector<Real>& c_diag) {
  HostCSR K;
  K.rows = B.rows;
  K.cols = Bt.cols;
  K.rp.assign(static_cast<size_t>(K.rows) + 1, 0);

  std::vector<Index> marker(static_cast<size_t>(K.cols), -1);
  std::vector<Real> accum(static_cast<size_t>(K.cols), 0.0);
  std::vector<Index> cols;
  cols.reserve(64);

  K.ci.reserve(static_cast<size_t>(K.rows) * 15);
  K.val.reserve(static_cast<size_t>(K.rows) * 15);

  for (Index i = 0; i < B.rows; ++i) {
    cols.clear();
    if (!c_diag.empty() && c_diag[static_cast<size_t>(i)] != 0.0) {
      marker[static_cast<size_t>(i)] = i;
      accum[static_cast<size_t>(i)] = c_diag[static_cast<size_t>(i)];
      cols.push_back(i);
    }
    for (Offset kb = B.rp[static_cast<size_t>(i)]; kb < B.rp[static_cast<size_t>(i) + 1]; ++kb) {
      const Index u = B.ci[static_cast<size_t>(kb)];
      const Real biu = B.val[static_cast<size_t>(kb)] * w_u[static_cast<size_t>(u)];
      if (biu == 0.0) continue;
      for (Offset kt = Bt.rp[static_cast<size_t>(u)]; kt < Bt.rp[static_cast<size_t>(u) + 1]; ++kt) {
        const Index j = Bt.ci[static_cast<size_t>(kt)];
        const Real prod = biu * Bt.val[static_cast<size_t>(kt)];
        if (marker[static_cast<size_t>(j)] != i) {
          marker[static_cast<size_t>(j)] = i;
          accum[static_cast<size_t>(j)] = prod;
          cols.push_back(j);
        } else {
          accum[static_cast<size_t>(j)] += prod;
        }
      }
    }
    std::sort(cols.begin(), cols.end());
    for (Index j : cols) {
      const Real v = accum[static_cast<size_t>(j)];
      if (j == i || std::abs(v) > 0.0) {
        K.ci.push_back(j);
        K.val.push_back(v);
      }
    }
    K.rp[static_cast<size_t>(i) + 1] = static_cast<Offset>(K.ci.size());
  }
  return K;
}

bool detect_symmetry_host(const HostCSR& A) {
  if (A.rows != A.cols) return false;
  for (Index i = 0; i < A.rows; ++i) {
    for (Offset k = A.rp[static_cast<size_t>(i)]; k < A.rp[static_cast<size_t>(i) + 1]; ++k) {
      const Index j = A.ci[static_cast<size_t>(k)];
      if (j <= i) continue;
      const Real aij = A.val[static_cast<size_t>(k)];
      Real aji = 0.0;
      for (Offset kj = A.rp[static_cast<size_t>(j)]; kj < A.rp[static_cast<size_t>(j) + 1]; ++kj) {
        if (A.ci[static_cast<size_t>(kj)] == i) {
          aji = A.val[static_cast<size_t>(kj)];
          break;
        }
      }
      if (std::abs(aij - aji) > 1e-10 * (std::abs(aij) + std::abs(aji) + 1e-300)) {
        return false;
      }
    }
  }
  return true;
}

// Detect whether K_p has an unpinned constant pressure nullspace (all row sums ~ 0).
bool has_constant_nullspace(const HostCSR& K) {
  Real max_diag = 0.0;
  Real max_row_sum = 0.0;
  for (Index i = 0; i < K.rows; ++i) {
    Real rs = 0.0;
    for (Offset k = K.rp[static_cast<size_t>(i)]; k < K.rp[static_cast<size_t>(i) + 1]; ++k) {
      rs += K.val[static_cast<size_t>(k)];
      if (K.ci[static_cast<size_t>(k)] == i) {
        max_diag = std::max(max_diag, std::abs(K.val[static_cast<size_t>(k)]));
      }
    }
    max_row_sum = std::max(max_row_sum, std::abs(rs));
  }
  return (max_diag > 0.0) && (max_row_sum <= 1e-9 * max_diag);
}

// Symmetrically pin row/col 0 of K_p so K_p becomes strictly SPD for AMG.
void pin_dof_zero_symmetric(HostCSR& K) {
  if (K.rows <= 0) return;
  Real d0 = 1.0;
  for (Offset k = K.rp[0]; k < K.rp[1]; ++k) {
    if (K.ci[static_cast<size_t>(k)] == 0) {
      d0 = std::max(std::abs(K.val[static_cast<size_t>(k)]), 1e-12);
      break;
    }
  }
  for (Offset k = K.rp[0]; k < K.rp[1]; ++k) {
    K.val[static_cast<size_t>(k)] = (K.ci[static_cast<size_t>(k)] == 0) ? d0 : 0.0;
  }
  for (Index i = 1; i < K.rows; ++i) {
    for (Offset k = K.rp[static_cast<size_t>(i)]; k < K.rp[static_cast<size_t>(i) + 1]; ++k) {
      if (K.ci[static_cast<size_t>(k)] == 0) {
        K.val[static_cast<size_t>(k)] = 0.0;
      }
    }
  }
}

}  // namespace

ViscositySchurSolver::ViscositySchurSolver(
    const CSRMatrix<Real>& A_u,
    const CSRMatrix<Real>& B,
    const CSRMatrix<Real>& Bt,
    const View1D<Real>& cell_eta,
    const View1D<Real>& cell_vol,
    const SchurSolverOptions& opts,
    const View1D<Real>& C_diag,
    const CSRMatrix<Real>& F_p)
    : n_u_(A_u.num_rows),
      n_p_(B.num_rows),
      opts_(opts),
      has_C_(C_diag.extent(0) == static_cast<size_t>(B.num_rows) && B.num_rows > 0),
      has_Fp_(F_p.num_rows == B.num_rows && B.num_rows > 0),
      A_u_(A_u),
      B_(B),
      Bt_(Bt),
      F_p_(F_p),
      cell_eta_(cell_eta),
      cell_vol_(cell_vol),
      C_diag_(C_diag) {
  if (n_u_ <= 0 || A_u_.num_cols != n_u_) {
    throw std::invalid_argument("ViscositySchurSolver: A_u must be square and non-empty");
  }
  if (n_p_ <= 0 || B_.num_cols != n_u_) {
    throw std::invalid_argument("ViscositySchurSolver: B dimensions must match (n_p x n_u)");
  }
  if (cell_eta_.extent(0) != static_cast<size_t>(n_p_) ||
      cell_vol_.extent(0) != static_cast<size_t>(n_p_)) {
    throw std::invalid_argument("ViscositySchurSolver: cell_eta and cell_vol must have length n_p");
  }

  // Build Bt by transposing B if caller passed an empty Bt.
  HostCSR B_h = copy_to_host(B_);
  HostCSR Bt_h;
  if (Bt_.num_rows == 0) {
    Bt_h = transpose_csr(B_h);
    Bt_ = CSRMatrix<Real>::from_host(Bt_h.rows, Bt_h.cols, Bt_h.rp, Bt_h.ci, Bt_h.val);
  } else {
    if (Bt_.num_rows != n_u_ || Bt_.num_cols != n_p_) {
      throw std::invalid_argument("ViscositySchurSolver: Bt dimensions must match (n_u x n_p)");
    }
    Bt_h = copy_to_host(Bt_);
  }

  // Detect symmetry of A_u and build AnisotropicAMG velocity preconditioner.
  HostCSR Au_h = copy_to_host(A_u_);
  vel_symmetric_ = detect_symmetry_host(Au_h);
  vel_amg_ = std::make_unique<AnisotropicAMG<Real>>(A_u_, opts_.vel_amg_opts);

  // Extract 1 / diag(A_u) on device.
  inv_diag_u_ = View1D<Real>("schur_inv_du", n_u_);
  {
    auto du = A_u_.diag;
    auto inv_du = inv_diag_u_;
    Kokkos::parallel_for(
        "schur::inv_du", n_u_, KOKKOS_LAMBDA(const Index i) {
          const Real d = du(i);
          inv_du(i) = (Kokkos::abs(d) > 1e-30) ? (1.0 / d) : 0.0;
        });
  }

  // Build inverse viscosity-weighted pressure mass diagonal: 1 / (C_i + alpha_S * vol_i / eta_i).
  inv_s_mass_ = View1D<Real>("schur_inv_mass", n_p_);
  {
    auto eta = cell_eta_;
    auto vol = cell_vol_;
    auto cdiag = C_diag_;
    auto inv_sm = inv_s_mass_;
    const bool use_c = has_C_;
    const Real mscale = opts_.mass_scale;
    Kokkos::parallel_for(
        "schur::inv_mass", n_p_, KOKKOS_LAMBDA(const Index i) {
          const Real ei = Kokkos::fmax(eta(i), 1e-30);
          const Real vi = Kokkos::fmax(vol(i), 1e-30);
          const Real ci = use_c ? cdiag(i) : 0.0;
          const Real si = ci + mscale * (vi / ei);
          inv_sm(i) = (si > 1e-300) ? (1.0 / si) : 0.0;
        });
  }

  // Allocate device scratch buffers.
  tmp_u1_ = View1D<Real>("schur_tu1", n_u_);
  tmp_u2_ = View1D<Real>("schur_tu2", n_u_);
  tmp_p1_ = View1D<Real>("schur_tp1", n_p_);
  tmp_p2_ = View1D<Real>("schur_tp2", n_p_);

  // Build pressure-Poisson operator K_p & AMG hierarchy when w-BFBT or PCD requires it.
  const bool need_kp =
      (opts_.schur_type == SchurApproxType::WeightedBFBT) ||
      (opts_.schur_type == SchurApproxType::PCD && (has_Fp_ || !vel_symmetric_));

  if (need_kp) {
    std::vector<Real> w_u(static_cast<size_t>(n_u_), 0.0);
    if (opts_.schur_type == SchurApproxType::PCD && has_Fp_) {
      // Unweighted scaled pressure Laplacian A_p = (1 / V_avg) * B * B^T (units h^{d-2}).
      auto vol_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, cell_vol_);
      Real v_sum = 0.0;
      for (Index i = 0; i < n_p_; ++i) v_sum += vol_h(i);
      const Real v_avg = std::max(v_sum / static_cast<Real>(n_p_), 1e-30);
      std::fill(w_u.begin(), w_u.end(), 1.0 / v_avg);
    } else {
      // Viscosity-weighted w-BFBT operator K_p = C + B * D_u^{-1} * B^T.
      auto inv_du_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, inv_diag_u_);
      for (Index i = 0; i < n_u_; ++i) w_u[static_cast<size_t>(i)] = inv_du_h(i);
    }

    std::vector<Real> c_h;
    if (has_C_) {
      c_h.resize(static_cast<size_t>(n_p_));
      auto cm = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, C_diag_);
      for (Index i = 0; i < n_p_; ++i) c_h[static_cast<size_t>(i)] = cm(i);
    }

    HostCSR Kp_h = build_weighted_bbt(B_h, Bt_h, w_u, c_h);
    if (!has_C_ && (opts_.project_pressure_nullspace || has_constant_nullspace(Kp_h))) {
      pin_kp_zero_ = true;
      pin_dof_zero_symmetric(Kp_h);
    }
    K_p_ = CSRMatrix<Real>::from_host(Kp_h.rows, Kp_h.cols, Kp_h.rp, Kp_h.ci, Kp_h.val);
    kp_amg_ = std::make_unique<AnisotropicAMG<Real>>(K_p_, opts_.schur_amg_opts);
  }
}

void ViscositySchurSolver::project_zero_mean(View1D<Real>& p) const {
  Real sum = 0.0;
  Kokkos::parallel_reduce(
      "schur::mean_p",
      n_p_,
      KOKKOS_LAMBDA(const Index i, Real& acc) { acc += p(i); },
      sum);
  const Real mean = sum / static_cast<Real>(n_p_);
  Kokkos::parallel_for(
      "schur::sub_mean_p", n_p_, KOKKOS_LAMBDA(const Index i) { p(i) -= mean; });
}

void ViscositySchurSolver::solve_kp(const View1D<Real>& rhs_p, View1D<Real>& sol_p) const {
  SolverOptions kopts;
  kopts.rel_tol = opts_.inner_schur_tol;
  kopts.abs_tol = 1e-30;
  kopts.max_iters = opts_.inner_schur_max_iters;

  fill(sol_p, 0.0);
  if (pin_kp_zero_) {
    // Copy rhs_p, remove mean and pin DOF 0 to compute exact pseudoinverse K_p^+.
    copy(rhs_p, tmp_p2_);
    project_zero_mean(tmp_p2_);
    auto rhs_mod = tmp_p2_;
    Kokkos::parallel_for(
        "schur::pin0", 1, KOKKOS_LAMBDA(const Index) { rhs_mod(0) = 0.0; });
    solve_pcg(K_p_, tmp_p2_, sol_p, *kp_amg_, kopts);
    project_zero_mean(sol_p);
  } else {
    solve_pcg(K_p_, rhs_p, sol_p, *kp_amg_, kopts);
  }
}

void ViscositySchurSolver::apply_vel_inv(const View1D<Real>& rhs_u, View1D<Real>& z_u) const {
  SolverOptions vopts;
  vopts.rel_tol = opts_.inner_vel_tol;
  vopts.abs_tol = 1e-30;
  vopts.max_iters = opts_.inner_vel_max_iters;
  vopts.restart = std::min(opts_.inner_vel_max_iters, 20);

  fill(z_u, 0.0);
  if (vel_symmetric_) {
    solve_pcg(A_u_, rhs_u, z_u, *vel_amg_, vopts);
  } else {
    solve_fgmres(A_u_, rhs_u, z_u, *vel_amg_, vopts);
  }
}

void ViscositySchurSolver::apply_schur_inv(const View1D<Real>& r_p, View1D<Real>& z_p) const {
  if (opts_.schur_type == SchurApproxType::ViscosityMass ||
      (opts_.schur_type == SchurApproxType::PCD && !has_Fp_ && vel_symmetric_)) {
    // z_p = - (C + alpha_S * M_{eta^-1})^{-1} r_p
    auto inv_sm = inv_s_mass_;
    Kokkos::parallel_for(
        "schur::apply_mass", n_p_, KOKKOS_LAMBDA(const Index i) { z_p(i) = -inv_sm(i) * r_p(i); });
    if (opts_.project_pressure_nullspace && !has_C_) {
      project_zero_mean(z_p);
    }
    return;
  }

  if (opts_.schur_type == SchurApproxType::PCD && has_Fp_) {
    // Explicit PCD: z_p = - M_p^{-1} F_p A_p^{-1} r_p
    solve_kp(r_p, tmp_p1_);
    F_p_.spmv(tmp_p1_, tmp_p2_);
    auto vol = cell_vol_;
    auto tp2 = tmp_p2_;
    Kokkos::parallel_for(
        "schur::pcd_mp_inv", n_p_, KOKKOS_LAMBDA(const Index i) {
          z_p(i) = -tp2(i) / Kokkos::fmax(vol(i), 1e-30);
        });
    if (opts_.project_pressure_nullspace && !has_C_) {
      project_zero_mean(z_p);
    }
    return;
  }

  // Weighted BFBT commutator:
  //   y_1 = K_p^{-1} r_p
  //   t_3 = C * y_1 + B * D_u^{-1} * A_u * D_u^{-1} * B^T * y_1
  //   z_p = - K_p^{-1} t_3
  solve_kp(r_p, tmp_p1_);
  Bt_.spmv(tmp_p1_, tmp_u1_);
  {
    auto inv_du = inv_diag_u_;
    auto tu1 = tmp_u1_;
    Kokkos::parallel_for(
        "schur::bfbt_scale1", n_u_, KOKKOS_LAMBDA(const Index i) { tu1(i) *= inv_du(i); });
  }
  A_u_.spmv(tmp_u1_, tmp_u2_);
  {
    auto inv_du = inv_diag_u_;
    auto tu2 = tmp_u2_;
    Kokkos::parallel_for(
        "schur::bfbt_scale2", n_u_, KOKKOS_LAMBDA(const Index i) { tu2(i) *= inv_du(i); });
  }
  B_.spmv(tmp_u2_, tmp_p2_);
  if (has_C_) {
    auto cdiag = C_diag_;
    auto tp1 = tmp_p1_;
    auto tp2 = tmp_p2_;
    Kokkos::parallel_for(
        "schur::bfbt_addC", n_p_, KOKKOS_LAMBDA(const Index i) { tp2(i) += cdiag(i) * tp1(i); });
  }
  // Solve K_p * z_p = tmp_p2_ (note solve_kp uses tmp_p2_ when pin_kp_zero_ -> copy to tmp_p1_ first).
  copy(tmp_p2_, tmp_p1_);
  solve_kp(tmp_p1_, z_p);
  Kokkos::parallel_for(
      "schur::bfbt_neg", n_p_, KOKKOS_LAMBDA(const Index i) { z_p(i) = -z_p(i); });
}

void ViscositySchurSolver::apply_operator(
    const View1D<Real>& u,
    const View1D<Real>& p,
    View1D<Real>& y_u,
    View1D<Real>& y_p) const {
  // y_u = A_u * u + B^T * p
  A_u_.spmv(u, y_u);
  Bt_.spmv(p, tmp_u1_);
  axpy(1.0, tmp_u1_, y_u);

  // y_p = B * u - C * p
  B_.spmv(u, y_p);
  if (has_C_) {
    auto cdiag = C_diag_;
    Kokkos::parallel_for(
        "schur::op_C", n_p_, KOKKOS_LAMBDA(const Index i) { y_p(i) -= cdiag(i) * p(i); });
  }
}

void ViscositySchurSolver::apply_preconditioner(
    const View1D<Real>& r_u,
    const View1D<Real>& r_p,
    View1D<Real>& z_u,
    View1D<Real>& z_p) const {
  // 1. Pressure Schur solve: z_p = -S_hat^{-1} r_p
  apply_schur_inv(r_p, z_p);

  // 2. Velocity back-substitution: rhs_u = r_u - B^T z_p, z_u = A_hat_u^{-1} rhs_u
  Bt_.spmv(z_p, tmp_u1_);
  waxpby(1.0, r_u, -1.0, tmp_u1_, tmp_u2_);
  apply_vel_inv(tmp_u2_, z_u);
}

SaddlePointResult ViscositySchurSolver::solve(
    const View1D<Real>& f_u,
    const View1D<Real>& g_p,
    View1D<Real>& u,
    View1D<Real>& p,
    const Communicator& comm) const {
  const int m = std::max(1, opts_.restart);

  View1D<Real> r_u("sf_ru", n_u_);
  View1D<Real> r_p("sf_rp", n_p_);
  View1D<Real> w_u("sf_wu", n_u_);
  View1D<Real> w_p("sf_wp", n_p_);

  std::vector<View1D<Real>> Vu(static_cast<size_t>(m + 1));
  std::vector<View1D<Real>> Vp(static_cast<size_t>(m + 1));
  std::vector<View1D<Real>> Zu(static_cast<size_t>(m));
  std::vector<View1D<Real>> Zp(static_cast<size_t>(m));
  for (int j = 0; j <= m; ++j) {
    Vu[static_cast<size_t>(j)] = View1D<Real>("sf_Vu", n_u_);
    Vp[static_cast<size_t>(j)] = View1D<Real>("sf_Vp", n_p_);
  }
  for (int j = 0; j < m; ++j) {
    Zu[static_cast<size_t>(j)] = View1D<Real>("sf_Zu", n_u_);
    Zp[static_cast<size_t>(j)] = View1D<Real>("sf_Zp", n_p_);
  }

  auto coupled_dot = [&](const View1D<Real>& au,
                         const View1D<Real>& ap,
                         const View1D<Real>& bu,
                         const View1D<Real>& bp) -> Real {
    return dot_product(au, bu, comm) + dot_product(ap, bp, comm);
  };
  auto coupled_norm = [&](const View1D<Real>& au, const View1D<Real>& ap) -> Real {
    return std::sqrt(std::max(0.0, coupled_dot(au, ap, au, ap)));
  };
  auto compute_residual = [&]() {
    apply_operator(u, p, w_u, w_p);
    waxpby(1.0, f_u, -1.0, w_u, r_u);
    waxpby(1.0, g_p, -1.0, w_p, r_p);
  };

  std::vector<Real> H(static_cast<size_t>(m + 1) * static_cast<size_t>(m), 0.0);
  std::vector<Real> cs(static_cast<size_t>(m), 0.0);
  std::vector<Real> sn(static_cast<size_t>(m), 0.0);
  std::vector<Real> g(static_cast<size_t>(m + 1), 0.0);

  const Real b_norm = std::max(coupled_norm(f_u, g_p), 1e-300);
  compute_residual();
  const Real r0 = coupled_norm(r_u, r_p);
  if (r0 <= opts_.abs_tol || r0 / b_norm <= opts_.rel_tol) {
    return {true, 0, r0, r0, r0 / b_norm, l2_norm(r_u, comm), l2_norm(r_p, comm)};
  }

  int total_iters = 0;
  Real beta = r0;

  while (total_iters < opts_.max_iters) {
    const Real inv_beta = 1.0 / beta;
    {
      auto v0u = Vu[0];
      auto v0p = Vp[0];
      Kokkos::parallel_for(
          "sf::v0u", n_u_, KOKKOS_LAMBDA(const Index i) { v0u(i) = r_u(i) * inv_beta; });
      Kokkos::parallel_for(
          "sf::v0p", n_p_, KOKKOS_LAMBDA(const Index i) { v0p(i) = r_p(i) * inv_beta; });
    }
    std::fill(g.begin(), g.end(), 0.0);
    g[0] = beta;

    int k_done = 0;
    bool converged = false;

    for (int j = 0; j < m && total_iters < opts_.max_iters; ++j) {
      ++total_iters;
      k_done = j + 1;

      apply_preconditioner(
          Vu[static_cast<size_t>(j)],
          Vp[static_cast<size_t>(j)],
          Zu[static_cast<size_t>(j)],
          Zp[static_cast<size_t>(j)]);
      apply_operator(Zu[static_cast<size_t>(j)], Zp[static_cast<size_t>(j)], w_u, w_p);

      // 2-pass Modified Gram-Schmidt for machine-precision orthogonality across 10^6x jumps.
      for (int i = 0; i <= j; ++i) H[static_cast<size_t>(i) * m + j] = 0.0;
      for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i <= j; ++i) {
          const Real hij =
              coupled_dot(w_u, w_p, Vu[static_cast<size_t>(i)], Vp[static_cast<size_t>(i)]);
          H[static_cast<size_t>(i) * m + j] += hij;
          axpy(-hij, Vu[static_cast<size_t>(i)], w_u);
          axpy(-hij, Vp[static_cast<size_t>(i)], w_p);
        }
      }

      const Real h_next = coupled_norm(w_u, w_p);
      H[static_cast<size_t>(j + 1) * m + j] = h_next;
      if (h_next > 1e-300) {
        const Real inv_h = 1.0 / h_next;
        auto vnu = Vu[static_cast<size_t>(j + 1)];
        auto vnp = Vp[static_cast<size_t>(j + 1)];
        Kokkos::parallel_for(
            "sf::vnu", n_u_, KOKKOS_LAMBDA(const Index i) { vnu(i) = w_u(i) * inv_h; });
        Kokkos::parallel_for(
            "sf::vnp", n_p_, KOKKOS_LAMBDA(const Index i) { vnp(i) = w_p(i) * inv_h; });
      }

      for (int i = 0; i < j; ++i) {
        const Real h1 = H[static_cast<size_t>(i) * m + j];
        const Real h2 = H[static_cast<size_t>(i + 1) * m + j];
        H[static_cast<size_t>(i) * m + j] =
            cs[static_cast<size_t>(i)] * h1 + sn[static_cast<size_t>(i)] * h2;
        H[static_cast<size_t>(i + 1) * m + j] =
            -sn[static_cast<size_t>(i)] * h1 + cs[static_cast<size_t>(i)] * h2;
      }

      const Real ag = H[static_cast<size_t>(j) * m + j];
      const Real bg = H[static_cast<size_t>(j + 1) * m + j];
      const Real denom = std::hypot(ag, bg);
      if (denom > 1e-300) {
        cs[static_cast<size_t>(j)] = ag / denom;
        sn[static_cast<size_t>(j)] = bg / denom;
      } else {
        cs[static_cast<size_t>(j)] = 1.0;
        sn[static_cast<size_t>(j)] = 0.0;
      }
      H[static_cast<size_t>(j) * m + j] =
          cs[static_cast<size_t>(j)] * ag + sn[static_cast<size_t>(j)] * bg;
      H[static_cast<size_t>(j + 1) * m + j] = 0.0;

      const Real gj = g[static_cast<size_t>(j)];
      g[static_cast<size_t>(j)] = cs[static_cast<size_t>(j)] * gj;
      g[static_cast<size_t>(j + 1)] = -sn[static_cast<size_t>(j)] * gj;

      const Real est = std::abs(g[static_cast<size_t>(j + 1)]);
      if (est <= opts_.abs_tol || est / b_norm <= opts_.rel_tol) {
        converged = true;
        break;
      }
    }

    // Back-substitution H y = g.
    std::vector<Real> y(static_cast<size_t>(k_done), 0.0);
    for (int i = k_done - 1; i >= 0; --i) {
      Real s = g[static_cast<size_t>(i)];
      for (int j = i + 1; j < k_done; ++j) s -= H[static_cast<size_t>(i) * m + j] * y[static_cast<size_t>(j)];
      const Real hii = H[static_cast<size_t>(i) * m + i];
      y[static_cast<size_t>(i)] = (std::abs(hii) > 1e-300) ? (s / hii) : 0.0;
    }

    for (int j = 0; j < k_done; ++j) {
      axpy(y[static_cast<size_t>(j)], Zu[static_cast<size_t>(j)], u);
      axpy(y[static_cast<size_t>(j)], Zp[static_cast<size_t>(j)], p);
    }

    if (opts_.project_pressure_nullspace && !has_C_) {
      project_zero_mean(p);
    }

    compute_residual();
    beta = coupled_norm(r_u, r_p);
    const Real ru_nrm = l2_norm(r_u, comm);
    const Real rp_nrm = l2_norm(r_p, comm);
    if (converged || beta <= opts_.abs_tol || beta / b_norm <= opts_.rel_tol) {
      const bool ok = (beta <= opts_.abs_tol || beta / b_norm <= opts_.rel_tol);
      if (ok || total_iters >= opts_.max_iters) {
        return {ok, total_iters, r0, beta, beta / b_norm, ru_nrm, rp_nrm};
      }
    }
  }

  return {false, total_iters, r0, beta, beta / b_norm, l2_norm(r_u, comm), l2_norm(r_p, comm)};
}

SaddlePointResult ViscositySchurSolver::solve_coupled(
    const View1D<Real>& rhs_up, View1D<Real>& sol_up, const Communicator& comm) const {
  const Index n_tot = n_u_ + n_p_;
  if (static_cast<Index>(rhs_up.extent(0)) != n_tot ||
      static_cast<Index>(sol_up.extent(0)) != n_tot) {
    throw std::invalid_argument("ViscositySchurSolver::solve_coupled: vector length must be n_u + n_p");
  }

  View1D<Real> f_u("sc_fu", n_u_), g_p("sc_gp", n_p_);
  View1D<Real> u("sc_u", n_u_), p("sc_p", n_p_);
  const Index nu = n_u_;
  Kokkos::parallel_for(
      "sc::split_u", n_u_, KOKKOS_LAMBDA(const Index i) {
        f_u(i) = rhs_up(i);
        u(i) = sol_up(i);
      });
  Kokkos::parallel_for(
      "sc::split_p", n_p_, KOKKOS_LAMBDA(const Index i) {
        g_p(i) = rhs_up(nu + i);
        p(i) = sol_up(nu + i);
      });

  const SaddlePointResult res = solve(f_u, g_p, u, p, comm);

  Kokkos::parallel_for(
      "sc::join_u", n_u_, KOKKOS_LAMBDA(const Index i) { sol_up(i) = u(i); });
  Kokkos::parallel_for(
      "sc::join_p", n_p_, KOKKOS_LAMBDA(const Index i) { sol_up(nu + i) = p(i); });
  return res;
}

}  // namespace openmold::linalg
