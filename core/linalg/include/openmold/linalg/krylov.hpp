#pragma once

#include <openmold/common/comm.hpp>
#include <openmold/linalg/smoothers.hpp>
#include <openmold/linalg/sparse_matrix.hpp>
#include <cmath>
#include <vector>

namespace openmold::linalg {

struct SolverOptions {
  int max_iters{500};
  Real rel_tol{1e-10};
  Real abs_tol{1e-14};
  int restart{30};
};

struct SolveResult {
  bool converged{false};
  int iterations{0};
  Real initial_residual{0.0};
  Real final_residual{0.0};
  Real relative_residual{0.0};
};

/**
 * Notay (2000) Flexible Conjugate Gradient (FCG(m_trunc)) for SPD systems with
 * variable or nonlinear preconditioners (such as Notay K-cycle AMG).
 * Orthogonalizes each new search direction against the last m_trunc A-conjugate
 * directions, recovering exact CG optimality for linear preconditioners and
 * guaranteeing monotonic A-norm descent for nonlinear preconditioners.
 */
template <typename Scalar>
SolveResult solve_fcg(
    const CSRMatrix<Scalar>& A,
    const View1D<Scalar>& b,
    View1D<Scalar>& x,
    const Preconditioner<Scalar>& M,
    const SolverOptions& opts = {},
    int m_trunc = 5,
    const Communicator& comm = {}) {
  const Index n = A.num_rows;
  const int m = std::max(1, m_trunc);
  const int nslots = m + 1;

  View1D<Scalar> r("fcg_r", n);
  View1D<Scalar> u("fcg_u", n);
  std::vector<View1D<Scalar>> D(static_cast<size_t>(nslots));
  std::vector<View1D<Scalar>> AD(static_cast<size_t>(nslots));
  std::vector<Real> dAd(static_cast<size_t>(nslots), 0.0);
  for (int i = 0; i < nslots; ++i) {
    D[static_cast<size_t>(i)] = View1D<Scalar>("fcg_D", n);
    AD[static_cast<size_t>(i)] = View1D<Scalar>("fcg_AD", n);
  }

  A.residual(x, b, r);
  const Real b_norm = std::max(l2_norm(b, comm), 1e-300);
  const Real r0 = l2_norm(r, comm);
  if (r0 <= opts.abs_tol || r0 / b_norm <= opts.rel_tol) {
    return {true, 0, r0, r0, r0 / b_norm};
  }

  for (int it = 1; it <= opts.max_iters; ++it) {
    M.apply(r, u);
    const int slot = (it - 1) % nslots;
    copy(u, D[static_cast<size_t>(slot)]);

    const int k_prev = std::min(it - 1, m);
    for (int k = 0; k < k_prev; ++k) {
      const int idx = ((it - 2 - k) % nslots + nslots) % nslots;
      const Real denom_prev = dAd[static_cast<size_t>(idx)];
      if (denom_prev > 0.0 && std::isfinite(denom_prev)) {
        const Real beta = -dot_product(u, AD[static_cast<size_t>(idx)], comm) / denom_prev;
        axpy(static_cast<Scalar>(beta), D[static_cast<size_t>(idx)], D[static_cast<size_t>(slot)]);
      }
    }

    A.spmv(D[static_cast<size_t>(slot)], AD[static_cast<size_t>(slot)]);
    const Real denom = dot_product(D[static_cast<size_t>(slot)], AD[static_cast<size_t>(slot)], comm);
    if (denom <= 0.0 || !std::isfinite(denom)) {
      const Real rn = l2_norm(r, comm);
      return {rn <= opts.abs_tol || rn / b_norm <= opts.rel_tol, it, r0, rn, rn / b_norm};
    }

    dAd[static_cast<size_t>(slot)] = denom;
    const Real alpha = dot_product(D[static_cast<size_t>(slot)], r, comm) / denom;
    axpy(static_cast<Scalar>(alpha), D[static_cast<size_t>(slot)], x);
    axpy(static_cast<Scalar>(-alpha), AD[static_cast<size_t>(slot)], r);

    const Real rn = l2_norm(r, comm);
    if (rn <= opts.abs_tol || rn / b_norm <= opts.rel_tol) {
      return {true, it, r0, rn, rn / b_norm};
    }
  }

  const Real rn = l2_norm(r, comm);
  return {false, opts.max_iters, r0, rn, rn / b_norm};
}

/**
 * Preconditioned Conjugate Gradient (PCG) for symmetric positive definite systems.
 * Automatically dispatches to Notay FCG(5) when M.is_nonlinear() is true (e.g., K-cycle AMG).
 */
template <typename Scalar>
SolveResult solve_pcg(
    const CSRMatrix<Scalar>& A,
    const View1D<Scalar>& b,
    View1D<Scalar>& x,
    const Preconditioner<Scalar>& M,
    const SolverOptions& opts = {},
    const Communicator& comm = {}) {
  if (M.is_nonlinear()) {
    return solve_fcg(A, b, x, M, opts, 5, comm);
  }
  const Index n = A.num_rows;
  View1D<Scalar> r("pcg_r", n);
  View1D<Scalar> z("pcg_z", n);
  View1D<Scalar> p("pcg_p", n);
  View1D<Scalar> Ap("pcg_Ap", n);

  A.residual(x, b, r);
  const Real b_norm = std::max(l2_norm(b, comm), 1e-30);
  const Real r0 = l2_norm(r, comm);
  if (r0 <= opts.abs_tol || r0 / b_norm <= opts.rel_tol) {
    return {true, 0, r0, r0, r0 / b_norm};
  }

  M.apply(r, z);
  copy(z, p);
  Real rz = dot_product(r, z, comm);

  for (int it = 1; it <= opts.max_iters; ++it) {
    A.spmv(p, Ap);
    const Real pAp = dot_product(p, Ap, comm);
    if (std::abs(pAp) <= 1e-30) {
      const Real rn = l2_norm(r, comm);
      return {rn / b_norm <= opts.rel_tol, it, r0, rn, rn / b_norm};
    }

    const Scalar alpha = static_cast<Scalar>(rz / pAp);
    axpy(alpha, p, x);
    axpy(-alpha, Ap, r);

    const Real rn = l2_norm(r, comm);
    if (rn <= opts.abs_tol || rn / b_norm <= opts.rel_tol) {
      return {true, it, r0, rn, rn / b_norm};
    }

    M.apply(r, z);
    const Real rz_new = dot_product(r, z, comm);
    const Scalar beta = static_cast<Scalar>(rz_new / rz);
    axpby(Scalar(1), z, beta, p);
    rz = rz_new;
  }

  const Real rn = l2_norm(r, comm);
  return {false, opts.max_iters, r0, rn, rn / b_norm};
}

/**
 * Right-Preconditioned BiCGSTAB for general non-symmetric systems (convection-diffusion, momentum).
 */
template <typename Scalar>
SolveResult solve_bicgstab(
    const CSRMatrix<Scalar>& A,
    const View1D<Scalar>& b,
    View1D<Scalar>& x,
    const Preconditioner<Scalar>& M,
    const SolverOptions& opts = {},
    const Communicator& comm = {}) {
  const Index n = A.num_rows;
  View1D<Scalar> r("bicg_r", n);
  View1D<Scalar> r_hat("bicg_rhat", n);
  View1D<Scalar> p("bicg_p", n);
  View1D<Scalar> y("bicg_y", n);
  View1D<Scalar> v("bicg_v", n);
  View1D<Scalar> s("bicg_s", n);
  View1D<Scalar> z("bicg_z", n);
  View1D<Scalar> t("bicg_t", n);

  A.residual(x, b, r);
  const Real b_norm = std::max(l2_norm(b, comm), 1e-30);
  const Real r0 = l2_norm(r, comm);
  if (r0 <= opts.abs_tol || r0 / b_norm <= opts.rel_tol) {
    return {true, 0, r0, r0, r0 / b_norm};
  }

  copy(r, r_hat);
  fill(p, Scalar(0));
  fill(v, Scalar(0));

  Real rho_prev = 1.0;
  Real alpha = 1.0;
  Real omega = 1.0;

  for (int it = 1; it <= opts.max_iters; ++it) {
    const Real rho = dot_product(r_hat, r, comm);
    if (std::abs(rho) <= 1e-30) {
      const Real rn = l2_norm(r, comm);
      return {rn / b_norm <= opts.rel_tol, it, r0, rn, rn / b_norm};
    }

    if (it == 1) {
      copy(r, p);
    } else {
      const Real beta = (rho / rho_prev) * (alpha / omega);
      // p = r + beta * (p - omega * v)
      const Scalar b_s = static_cast<Scalar>(beta);
      const Scalar om_s = static_cast<Scalar>(omega);
      Kokkos::parallel_for(
          "bicg::p", n, KOKKOS_LAMBDA(const Index i) {
            p(i) = r(i) + b_s * (p(i) - om_s * v(i));
          });
    }

    M.apply(p, y);
    A.spmv(y, v);
    const Real rhat_v = dot_product(r_hat, v, comm);
    if (std::abs(rhat_v) <= 1e-30) {
      const Real rn = l2_norm(r, comm);
      return {rn / b_norm <= opts.rel_tol, it, r0, rn, rn / b_norm};
    }
    alpha = rho / rhat_v;

    waxpby(Scalar(1), r, static_cast<Scalar>(-alpha), v, s);
    const Real sn = l2_norm(s, comm);
    if (sn <= opts.abs_tol || sn / b_norm <= opts.rel_tol) {
      axpy(static_cast<Scalar>(alpha), y, x);
      return {true, it, r0, sn, sn / b_norm};
    }

    M.apply(s, z);
    A.spmv(z, t);
    const Real tt = dot_product(t, t, comm);
    omega = (tt > 1e-30) ? (dot_product(t, s, comm) / tt) : 0.0;

    // x += alpha * y + omega * z; r = s - omega * t
    const Scalar a_s = static_cast<Scalar>(alpha);
    const Scalar om_s = static_cast<Scalar>(omega);
    Kokkos::parallel_for(
        "bicg::update", n, KOKKOS_LAMBDA(const Index i) {
          x(i) += a_s * y(i) + om_s * z(i);
          r(i) = s(i) - om_s * t(i);
        });

    const Real rn = l2_norm(r, comm);
    if (rn <= opts.abs_tol || rn / b_norm <= opts.rel_tol) {
      return {true, it, r0, rn, rn / b_norm};
    }
    if (std::abs(omega) <= 1e-30) {
      return {false, it, r0, rn, rn / b_norm};
    }
    rho_prev = rho;
  }

  const Real rn = l2_norm(r, comm);
  return {false, opts.max_iters, r0, rn, rn / b_norm};
}

/**
 * Flexible GMRES (FGMRES(m)) with right preconditioning.
 * Stores preconditioned search vectors Z_j = M_j^{-1} V_j explicitly, enabling
 * variable and mixed-precision (FP32 AMG inside FP64 outer Krylov) preconditioners!
 */
template <typename Scalar>
SolveResult solve_fgmres(
    const CSRMatrix<Scalar>& A,
    const View1D<Scalar>& b,
    View1D<Scalar>& x,
    const Preconditioner<Scalar>& M,
    const SolverOptions& opts = {},
    const Communicator& comm = {}) {
  const Index n = A.num_rows;
  const int m = std::max(1, opts.restart);

  View1D<Scalar> r("fgmres_r", n);
  View1D<Scalar> w("fgmres_w", n);

  std::vector<View1D<Scalar>> V(m + 1);
  std::vector<View1D<Scalar>> Z(m);
  for (int j = 0; j <= m; ++j) V[j] = View1D<Scalar>("fgmres_V", n);
  for (int j = 0; j < m; ++j) Z[j] = View1D<Scalar>("fgmres_Z", n);

  std::vector<Real> H((m + 1) * m, 0.0);
  std::vector<Real> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0);

  const Real b_norm = std::max(l2_norm(b, comm), 1e-300);
  A.residual(x, b, r);
  const Real r0 = l2_norm(r, comm);
  if (r0 <= opts.abs_tol || r0 / b_norm <= opts.rel_tol) {
    return {true, 0, r0, r0, r0 / b_norm};
  }

  int total_iters = 0;
  Real beta = r0;

  while (total_iters < opts.max_iters) {
    const Scalar inv_beta = static_cast<Scalar>(1.0 / beta);
    Kokkos::parallel_for(
        "fgmres::v0", n, KOKKOS_LAMBDA(const Index i) { V[0](i) = r(i) * inv_beta; });
    std::fill(g.begin(), g.end(), 0.0);
    g[0] = beta;

    int k_done = 0;
    bool converged = false;

    for (int j = 0; j < m && total_iters < opts.max_iters; ++j) {
      ++total_iters;
      k_done = j + 1;

      M.apply(V[j], Z[j]);
      A.spmv(Z[j], w);

      // Modified Gram-Schmidt orthogonalization.
      for (int i = 0; i <= j; ++i) {
        const Real hij = dot_product(w, V[i], comm);
        H[i * m + j] = hij;
        axpy(static_cast<Scalar>(-hij), V[i], w);
      }
      const Real h_next = l2_norm(w, comm);
      H[(j + 1) * m + j] = h_next;
      if (h_next > 1e-300) {
        const Scalar inv_h = static_cast<Scalar>(1.0 / h_next);
        Kokkos::parallel_for(
            "fgmres::vj1", n, KOKKOS_LAMBDA(const Index i) { V[j + 1](i) = w(i) * inv_h; });
      }

      // Apply previous Givens rotations to column j of H.
      for (int i = 0; i < j; ++i) {
        const Real h1 = H[i * m + j];
        const Real h2 = H[(i + 1) * m + j];
        H[i * m + j] = cs[i] * h1 + sn[i] * h2;
        H[(i + 1) * m + j] = -sn[i] * h1 + cs[i] * h2;
      }

      // Compute new Givens rotation to eliminate H[j+1, j].
      const Real a_g = H[j * m + j];
      const Real b_g = H[(j + 1) * m + j];
      const Real denom = std::hypot(a_g, b_g);
      if (denom > 1e-300) {
        cs[j] = a_g / denom;
        sn[j] = b_g / denom;
      } else {
        cs[j] = 1.0;
        sn[j] = 0.0;
      }
      H[j * m + j] = cs[j] * a_g + sn[j] * b_g;
      H[(j + 1) * m + j] = 0.0;

      const Real g_j = g[j];
      g[j] = cs[j] * g_j;
      g[j + 1] = -sn[j] * g_j;

      const Real est_res = std::abs(g[j + 1]);
      if (est_res <= opts.abs_tol || est_res / b_norm <= opts.rel_tol) {
        converged = true;
        break;
      }
    }

    // Back-substitution for upper-triangular system H y = g.
    std::vector<Real> y(k_done, 0.0);
    for (int i = k_done - 1; i >= 0; --i) {
      Real sum = g[i];
      for (int j = i + 1; j < k_done; ++j) sum -= H[i * m + j] * y[j];
      y[i] = (std::abs(H[i * m + i]) > 1e-300) ? (sum / H[i * m + i]) : 0.0;
    }

    // Update solution: x += sum_j y_j * Z_j
    for (int j = 0; j < k_done; ++j) {
      axpy(static_cast<Scalar>(y[j]), Z[j], x);
    }

    A.residual(x, b, r);
    beta = l2_norm(r, comm);
    if (converged || beta <= opts.abs_tol || beta / b_norm <= opts.rel_tol) {
      return {beta <= opts.abs_tol || beta / b_norm <= opts.rel_tol,
              total_iters,
              r0,
              beta,
              beta / b_norm};
    }
  }

  return {false, total_iters, r0, beta, beta / b_norm};
}

}  // namespace openmold::linalg
