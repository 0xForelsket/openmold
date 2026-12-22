#include <openmold/linalg/block_amg.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace openmold::linalg {

namespace {

constexpr int kMaxSmootherBlockDofs = 24;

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

CSRMatrix<Real> copy_to_device(const HostCSR& h) {
  return CSRMatrix<Real>::from_host(h.rows, h.cols, h.rp, h.ci, h.val);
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
  std::vector<Offset> cursor = AT.rp;
  for (Index r = 0; r < A.rows; ++r) {
    for (Offset k = A.rp[static_cast<size_t>(r)]; k < A.rp[static_cast<size_t>(r) + 1]; ++k) {
      const Index c = A.ci[static_cast<size_t>(k)];
      const Offset pos = cursor[static_cast<size_t>(c)]++;
      AT.ci[static_cast<size_t>(pos)] = r;
      AT.val[static_cast<size_t>(pos)] = A.val[static_cast<size_t>(k)];
    }
  }
  return AT;
}

HostCSR spgemm_csr(const HostCSR& A, const HostCSR& B) {
  HostCSR C;
  C.rows = A.rows;
  C.cols = B.cols;
  C.rp.assign(static_cast<size_t>(C.rows) + 1, 0);

  std::vector<Index> marker(static_cast<size_t>(C.cols), -1);
  std::vector<Real> accum(static_cast<size_t>(C.cols), 0.0);
  std::vector<Index> row_cols;
  row_cols.reserve(128);

  C.ci.reserve(std::max<size_t>(A.ci.size(), B.ci.size()));
  C.val.reserve(std::max<size_t>(A.val.size(), B.val.size()));

  for (Index i = 0; i < A.rows; ++i) {
    row_cols.clear();
    for (Offset ka = A.rp[static_cast<size_t>(i)]; ka < A.rp[static_cast<size_t>(i) + 1]; ++ka) {
      const Index j = A.ci[static_cast<size_t>(ka)];
      const Real aij = A.val[static_cast<size_t>(ka)];
      if (aij == 0.0) continue;
      for (Offset kb = B.rp[static_cast<size_t>(j)]; kb < B.rp[static_cast<size_t>(j) + 1]; ++kb) {
        const Index c = B.ci[static_cast<size_t>(kb)];
        const Real prod = aij * B.val[static_cast<size_t>(kb)];
        if (marker[static_cast<size_t>(c)] != i) {
          marker[static_cast<size_t>(c)] = i;
          accum[static_cast<size_t>(c)] = prod;
          row_cols.push_back(c);
        } else {
          accum[static_cast<size_t>(c)] += prod;
        }
      }
    }
    std::sort(row_cols.begin(), row_cols.end());
    for (Index c : row_cols) {
      const Real v = accum[static_cast<size_t>(c)];
      if (v != 0.0) {
        C.ci.push_back(c);
        C.val.push_back(v);
      }
    }
    C.rp[static_cast<size_t>(i) + 1] = static_cast<Offset>(C.ci.size());
  }
  return C;
}

// Invert a small b x b symmetric positive definite block via Gauss-Jordan with partial pivoting.
void invert_small_block(int b, const Real* M_in, Real* Minv_out) {
  std::vector<Real> aug(static_cast<size_t>(b) * static_cast<size_t>(2 * b), 0.0);
  Real max_diag = 0.0;
  for (int i = 0; i < b; ++i) {
    max_diag = std::max(max_diag, std::abs(M_in[i * b + i]));
  }
  const Real reg = (max_diag > 0.0) ? (1e-13 * max_diag) : 1.0;

  for (int i = 0; i < b; ++i) {
    for (int j = 0; j < b; ++j) {
      aug[static_cast<size_t>(i) * (2 * b) + j] = M_in[i * b + j];
      aug[static_cast<size_t>(i) * (2 * b) + b + j] = (i == j) ? 1.0 : 0.0;
    }
    Real& dii = aug[static_cast<size_t>(i) * (2 * b) + i];
    if (std::abs(dii) < reg) dii = (dii >= 0.0) ? reg : -reg;
  }

  for (int k = 0; k < b; ++k) {
    int piv = k;
    Real max_v = std::abs(aug[static_cast<size_t>(k) * (2 * b) + k]);
    for (int i = k + 1; i < b; ++i) {
      const Real v = std::abs(aug[static_cast<size_t>(i) * (2 * b) + k]);
      if (v > max_v) {
        max_v = v;
        piv = i;
      }
    }
    if (piv != k) {
      for (int j = 0; j < 2 * b; ++j) {
        std::swap(
            aug[static_cast<size_t>(k) * (2 * b) + j],
            aug[static_cast<size_t>(piv) * (2 * b) + j]);
      }
    }
    const Real d = aug[static_cast<size_t>(k) * (2 * b) + k];
    if (std::abs(d) <= 1e-300) {
      for (int j = 0; j < b; ++j) aug[static_cast<size_t>(k) * (2 * b) + b + j] = 0.0;
      continue;
    }
    const Real inv_d = 1.0 / d;
    for (int j = k; j < 2 * b; ++j) aug[static_cast<size_t>(k) * (2 * b) + j] *= inv_d;
    for (int i = 0; i < b; ++i) {
      if (i == k) continue;
      const Real f = aug[static_cast<size_t>(i) * (2 * b) + k];
      if (f == 0.0) continue;
      for (int j = k; j < 2 * b; ++j) {
        aug[static_cast<size_t>(i) * (2 * b) + j] -= f * aug[static_cast<size_t>(k) * (2 * b) + j];
      }
    }
  }

  for (int i = 0; i < b; ++i) {
    for (int j = 0; j < b; ++j) {
      Minv_out[i * b + j] =
          0.5 * (aug[static_cast<size_t>(i) * (2 * b) + b + j] +
                 aug[static_cast<size_t>(j) * (2 * b) + b + i]);
    }
  }
}

void extract_inv_general_blocks_host(
    const HostCSR& A,
    const std::vector<Index>& sm_offsets,
    const std::vector<Index>& sm_dofs,
    std::vector<Offset>& inv_block_offsets,
    std::vector<Real>& inv_blocks) {
  const Index nb = static_cast<Index>(sm_offsets.size()) - 1;
  inv_block_offsets.assign(static_cast<size_t>(nb) + 1, 0);
  for (Index bi = 0; bi < nb; ++bi) {
    const int bs = sm_offsets[static_cast<size_t>(bi) + 1] - sm_offsets[static_cast<size_t>(bi)];
    inv_block_offsets[static_cast<size_t>(bi) + 1] =
        inv_block_offsets[static_cast<size_t>(bi)] + static_cast<Offset>(bs * bs);
  }
  inv_blocks.assign(static_cast<size_t>(inv_block_offsets.back()), 0.0);

  std::vector<Index> dof_to_blk(static_cast<size_t>(A.rows), -1);
  std::vector<int> dof_to_loc(static_cast<size_t>(A.rows), -1);
  for (Index bi = 0; bi < nb; ++bi) {
    const Index p0 = sm_offsets[static_cast<size_t>(bi)];
    const Index p1 = sm_offsets[static_cast<size_t>(bi) + 1];
    for (Index p = p0; p < p1; ++p) {
      const Index d = sm_dofs[static_cast<size_t>(p)];
      dof_to_blk[static_cast<size_t>(d)] = bi;
      dof_to_loc[static_cast<size_t>(d)] = static_cast<int>(p - p0);
    }
  }

  std::vector<Real> M;
  for (Index bi = 0; bi < nb; ++bi) {
    const Index p0 = sm_offsets[static_cast<size_t>(bi)];
    const Index p1 = sm_offsets[static_cast<size_t>(bi) + 1];
    const int bs = p1 - p0;
    M.assign(static_cast<size_t>(bs * bs), 0.0);
    for (int loc_r = 0; loc_r < bs; ++loc_r) {
      const Index row = sm_dofs[static_cast<size_t>(p0 + loc_r)];
      for (Offset k = A.rp[static_cast<size_t>(row)]; k < A.rp[static_cast<size_t>(row) + 1]; ++k) {
        const Index col = A.ci[static_cast<size_t>(k)];
        if (dof_to_blk[static_cast<size_t>(col)] == bi) {
          const int loc_c = dof_to_loc[static_cast<size_t>(col)];
          M[static_cast<size_t>(loc_r * bs + loc_c)] = A.val[static_cast<size_t>(k)];
        }
      }
    }
    invert_small_block(
        bs, M.data(), &inv_blocks[static_cast<size_t>(inv_block_offsets[static_cast<size_t>(bi)])]);
  }
}

// Greedy distance-1 graph coloring of smoother blocks so blocks of the same color have
// zero coupling in A (enabling 100% race-free GPU-parallel symmetric block Gauss-Seidel).
void color_smoother_blocks(
    const HostCSR& A,
    const std::vector<Index>& sm_offsets,
    const std::vector<Index>& sm_dofs,
    std::vector<Index>& h_color_offsets,
    std::vector<Index>& h_color_blocks) {
  const Index nb = static_cast<Index>(sm_offsets.size()) - 1;
  std::vector<Index> dof_to_blk(static_cast<size_t>(A.rows), -1);
  for (Index bi = 0; bi < nb; ++bi) {
    for (Index p = sm_offsets[static_cast<size_t>(bi)]; p < sm_offsets[static_cast<size_t>(bi) + 1]; ++p) {
      dof_to_blk[static_cast<size_t>(sm_dofs[static_cast<size_t>(p)])] = bi;
    }
  }

  std::vector<std::vector<Index>> adj(static_cast<size_t>(nb));
  std::vector<Index> marker(static_cast<size_t>(nb), -1);
  for (Index bi = 0; bi < nb; ++bi) {
    for (Index p = sm_offsets[static_cast<size_t>(bi)]; p < sm_offsets[static_cast<size_t>(bi) + 1]; ++p) {
      const Index r = sm_dofs[static_cast<size_t>(p)];
      for (Offset k = A.rp[static_cast<size_t>(r)]; k < A.rp[static_cast<size_t>(r) + 1]; ++k) {
        if (A.val[static_cast<size_t>(k)] == 0.0) continue;
        const Index bj = dof_to_blk[static_cast<size_t>(A.ci[static_cast<size_t>(k)])];
        if (bj != bi && bj >= 0 && marker[static_cast<size_t>(bj)] != bi) {
          marker[static_cast<size_t>(bj)] = bi;
          adj[static_cast<size_t>(bi)].push_back(bj);
        }
      }
    }
  }

  std::vector<int> color(static_cast<size_t>(nb), -1);
  std::vector<int> used;
  int max_color = -1;
  for (Index bi = 0; bi < nb; ++bi) {
    for (Index bj : adj[static_cast<size_t>(bi)]) {
      const int cj = color[static_cast<size_t>(bj)];
      if (cj >= 0) {
        if (cj >= static_cast<int>(used.size())) used.resize(static_cast<size_t>(cj) + 1, -1);
        used[static_cast<size_t>(cj)] = bi;
      }
    }
    int c = 0;
    while (c < static_cast<int>(used.size()) && used[static_cast<size_t>(c)] == bi) ++c;
    color[static_cast<size_t>(bi)] = c;
    if (c > max_color) max_color = c;
  }

  const int num_colors = max_color + 1;
  h_color_offsets.assign(static_cast<size_t>(num_colors) + 1, 0);
  for (Index bi = 0; bi < nb; ++bi) {
    h_color_offsets[static_cast<size_t>(color[static_cast<size_t>(bi)]) + 1]++;
  }
  for (int c = 0; c < num_colors; ++c) {
    h_color_offsets[static_cast<size_t>(c) + 1] += h_color_offsets[static_cast<size_t>(c)];
  }
  h_color_blocks.resize(static_cast<size_t>(nb));
  std::vector<Index> cursor = h_color_offsets;
  for (Index bi = 0; bi < nb; ++bi) {
    const int c = color[static_cast<size_t>(bi)];
    h_color_blocks[static_cast<size_t>(cursor[static_cast<size_t>(c)]++)] = bi;
  }
}

Real tridiag_max_eig(const std::vector<Real>& alpha, const std::vector<Real>& beta) {
  const int m = static_cast<int>(alpha.size());
  if (m == 0) return 1.0;
  if (m == 1) return std::abs(alpha[0]);

  Real lo = alpha[0] - (m > 1 ? std::abs(beta[0]) : 0.0);
  Real hi = alpha[0] + (m > 1 ? std::abs(beta[0]) : 0.0);
  for (int i = 1; i < m; ++i) {
    const Real r = std::abs(beta[static_cast<size_t>(i - 1)]) +
                   ((i + 1 < m) ? std::abs(beta[static_cast<size_t>(i)]) : 0.0);
    lo = std::min(lo, alpha[static_cast<size_t>(i)] - r);
    hi = std::max(hi, alpha[static_cast<size_t>(i)] + r);
  }

  auto count_gt = [&](Real x) -> int {
    int gt = 0;
    Real d = alpha[0] - x;
    if (d > 0.0) ++gt;
    for (int i = 1; i < m; ++i) {
      const Real b2 = beta[static_cast<size_t>(i - 1)] * beta[static_cast<size_t>(i - 1)];
      if (std::abs(d) < 1e-300) d = (d >= 0.0) ? 1e-300 : -1e-300;
      d = (alpha[static_cast<size_t>(i)] - x) - b2 / d;
      if (d > 0.0) ++gt;
    }
    return gt;
  };

  for (int it = 0; it < 50; ++it) {
    const Real mid = 0.5 * (lo + hi);
    if (count_gt(mid) > 0) lo = mid;
    else hi = mid;
  }
  return hi;
}

Real estimate_general_block_spectral_radius_host(
    const HostCSR& A,
    const std::vector<Index>& sm_offsets,
    const std::vector<Index>& sm_dofs,
    const std::vector<Offset>& inv_block_offsets,
    const std::vector<Real>& inv_blocks,
    int lanczos_steps = 16) {
  const Index n = A.rows;
  const Index nb = static_cast<Index>(sm_offsets.size()) - 1;
  if (n == 0) return 1.0;

  std::vector<Index> dof_to_blk(static_cast<size_t>(n), -1);
  for (Index bi = 0; bi < nb; ++bi) {
    for (Index p = sm_offsets[static_cast<size_t>(bi)]; p < sm_offsets[static_cast<size_t>(bi) + 1]; ++p) {
      dof_to_blk[static_cast<size_t>(sm_dofs[static_cast<size_t>(p)])] = bi;
    }
  }

  auto apply_Ds = [&](const std::vector<Real>& x, std::vector<Real>& y) {
    for (Index i = 0; i < n; ++i) {
      const Index bi = dof_to_blk[static_cast<size_t>(i)];
      Real s = 0.0;
      for (Offset k = A.rp[static_cast<size_t>(i)]; k < A.rp[static_cast<size_t>(i) + 1]; ++k) {
        const Index c = A.ci[static_cast<size_t>(k)];
        if (dof_to_blk[static_cast<size_t>(c)] == bi) s += A.val[static_cast<size_t>(k)] * x[static_cast<size_t>(c)];
      }
      y[static_cast<size_t>(i)] = s;
    }
  };

  auto apply_inv_Ds = [&](const std::vector<Real>& x, std::vector<Real>& y) {
    for (Index bi = 0; bi < nb; ++bi) {
      const Index p0 = sm_offsets[static_cast<size_t>(bi)];
      const Index p1 = sm_offsets[static_cast<size_t>(bi) + 1];
      const int bs = p1 - p0;
      const Real* invM = &inv_blocks[static_cast<size_t>(inv_block_offsets[static_cast<size_t>(bi)])];
      for (int p = 0; p < bs; ++p) {
        Real acc = 0.0;
        for (int q = 0; q < bs; ++q) {
          acc += invM[p * bs + q] * x[static_cast<size_t>(sm_dofs[static_cast<size_t>(p0 + q)])];
        }
        y[static_cast<size_t>(sm_dofs[static_cast<size_t>(p0 + p)])] = acc;
      }
    }
  };

  std::vector<Real> v_prev(static_cast<size_t>(n), 0.0);
  std::vector<Real> Dv_prev(static_cast<size_t>(n), 0.0);
  std::vector<Real> v(static_cast<size_t>(n), 0.0);
  std::vector<Real> Dv(static_cast<size_t>(n), 0.0);
  std::vector<Real> w(static_cast<size_t>(n), 0.0);
  std::vector<Real> z(static_cast<size_t>(n), 0.0);
  std::vector<Real> Dz(static_cast<size_t>(n), 0.0);

  for (Index i = 0; i < n; ++i) {
    const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ 0x5bd1e995u;
    v[static_cast<size_t>(i)] = (static_cast<Real>(h & 1023u) / 511.5) - 1.0;
  }
  apply_Ds(v, Dv);
  Real vDv = 0.0;
  for (Index i = 0; i < n; ++i) vDv += v[static_cast<size_t>(i)] * Dv[static_cast<size_t>(i)];
  if (vDv <= 1e-300) return 2.0;
  const Real inv_n0 = 1.0 / std::sqrt(vDv);
  for (Index i = 0; i < n; ++i) {
    v[static_cast<size_t>(i)] *= inv_n0;
    Dv[static_cast<size_t>(i)] *= inv_n0;
  }

  const int max_k = std::min<int>(lanczos_steps, static_cast<int>(n));
  std::vector<Real> alpha;
  std::vector<Real> beta;
  alpha.reserve(static_cast<size_t>(max_k));
  beta.reserve(static_cast<size_t>(max_k));

  Real beta_prev = 0.0;
  for (int k = 0; k < max_k; ++k) {
    for (Index i = 0; i < n; ++i) {
      Real s = 0.0;
      for (Offset p = A.rp[static_cast<size_t>(i)]; p < A.rp[static_cast<size_t>(i) + 1]; ++p) {
        s += A.val[static_cast<size_t>(p)] * v[static_cast<size_t>(A.ci[static_cast<size_t>(p)])];
      }
      w[static_cast<size_t>(i)] = s;
    }

    apply_inv_Ds(w, z);
    Real ak = 0.0;
    for (Index i = 0; i < n; ++i) ak += v[static_cast<size_t>(i)] * w[static_cast<size_t>(i)];
    alpha.push_back(ak);

    Real zDz = 0.0;
    for (Index i = 0; i < n; ++i) {
      z[static_cast<size_t>(i)] -= ak * v[static_cast<size_t>(i)] + beta_prev * v_prev[static_cast<size_t>(i)];
      Dz[static_cast<size_t>(i)] =
          w[static_cast<size_t>(i)] - ak * Dv[static_cast<size_t>(i)] - beta_prev * Dv_prev[static_cast<size_t>(i)];
      zDz += z[static_cast<size_t>(i)] * Dz[static_cast<size_t>(i)];
    }

    if (zDz <= 1e-26) break;
    const Real bk = std::sqrt(zDz);
    if (k + 1 < max_k) beta.push_back(bk);

    v_prev.swap(v);
    Dv_prev.swap(Dv);
    const Real inv_bk = 1.0 / bk;
    for (Index i = 0; i < n; ++i) {
      v[static_cast<size_t>(i)] = z[static_cast<size_t>(i)] * inv_bk;
      Dv[static_cast<size_t>(i)] = Dz[static_cast<size_t>(i)] * inv_bk;
    }
    beta_prev = bk;
  }

  const Real lam_max = tridiag_max_eig(alpha, beta);
  return std::max(1.05 * lam_max, 0.5);
}

void factorize_dense_lu(Index n, std::vector<Real>& lu, std::vector<Index>& piv) {
  piv.resize(static_cast<size_t>(n));
  std::iota(piv.begin(), piv.end(), 0);
  for (Index k = 0; k < n; ++k) {
    Index max_r = k;
    Real max_v = std::abs(lu[static_cast<size_t>(k) * n + k]);
    for (Index i = k + 1; i < n; ++i) {
      const Real v = std::abs(lu[static_cast<size_t>(i) * n + k]);
      if (v > max_v) {
        max_v = v;
        max_r = i;
      }
    }
    if (max_r != k) {
      std::swap(piv[static_cast<size_t>(k)], piv[static_cast<size_t>(max_r)]);
      for (Index j = 0; j < n; ++j) {
        std::swap(lu[static_cast<size_t>(k) * n + j], lu[static_cast<size_t>(max_r) * n + j]);
      }
    }
    const Real diag = lu[static_cast<size_t>(k) * n + k];
    if (std::abs(diag) < 1e-300) continue;
    for (Index i = k + 1; i < n; ++i) {
      lu[static_cast<size_t>(i) * n + k] /= diag;
      const Real lik = lu[static_cast<size_t>(i) * n + k];
      for (Index j = k + 1; j < n; ++j) {
        lu[static_cast<size_t>(i) * n + j] -= lik * lu[static_cast<size_t>(k) * n + j];
      }
    }
  }
}

void solve_dense_lu(
    Index n,
    const std::vector<Real>& lu,
    const std::vector<Index>& piv,
    const std::vector<Real>& b,
    std::vector<Real>& x) {
  std::vector<Real> y(static_cast<size_t>(n), 0.0);
  for (Index i = 0; i < n; ++i) y[static_cast<size_t>(i)] = b[static_cast<size_t>(piv[static_cast<size_t>(i)])];
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < i; ++j) {
      y[static_cast<size_t>(i)] -= lu[static_cast<size_t>(i) * n + j] * y[static_cast<size_t>(j)];
    }
  }
  x.assign(static_cast<size_t>(n), 0.0);
  for (Index i = n - 1; i >= 0; --i) {
    Real sum = y[static_cast<size_t>(i)];
    for (Index j = i + 1; j < n; ++j) {
      sum -= lu[static_cast<size_t>(i) * n + j] * x[static_cast<size_t>(j)];
    }
    const Real diag = lu[static_cast<size_t>(i) * n + i];
    x[static_cast<size_t>(i)] = (std::abs(diag) > 1e-300) ? (sum / diag) : 0.0;
  }
}

void build_dense_lu_from_host(
    const HostCSR& A, std::vector<Real>& coarse_lu, std::vector<Index>& coarse_piv) {
  const Index n = A.rows;
  coarse_lu.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
  for (Index i = 0; i < n; ++i) {
    for (Offset k = A.rp[static_cast<size_t>(i)]; k < A.rp[static_cast<size_t>(i) + 1]; ++k) {
      coarse_lu[static_cast<size_t>(i) * static_cast<size_t>(n) +
                static_cast<size_t>(A.ci[static_cast<size_t>(k)])] = A.val[static_cast<size_t>(k)];
    }
  }
  for (Index i = 0; i < n; ++i) {
    for (Index j = i + 1; j < n; ++j) {
      const Real sym = 0.5 * (coarse_lu[static_cast<size_t>(i) * n + j] +
                              coarse_lu[static_cast<size_t>(j) * n + i]);
      coarse_lu[static_cast<size_t>(i) * n + j] = sym;
      coarse_lu[static_cast<size_t>(j) * n + i] = sym;
    }
  }
  factorize_dense_lu(n, coarse_lu, coarse_piv);
}

struct AggregationOutput {
  std::vector<Index> agg;
  Index num_agg{0};
  std::vector<std::vector<Index>> strong_nbrs;
};

AggregationOutput aggregate_blocks(
    const HostCSR& A,
    const std::vector<Index>& block_offsets,
    const std::vector<uint8_t>& block_active,
    Real theta) {
  const Index nb = static_cast<Index>(block_offsets.size()) - 1;
  std::vector<Index> dof_to_block(static_cast<size_t>(A.rows), 0);
  for (Index bi = 0; bi < nb; ++bi) {
    for (Index d = block_offsets[static_cast<size_t>(bi)];
         d < block_offsets[static_cast<size_t>(bi) + 1];
         ++d) {
      dof_to_block[static_cast<size_t>(d)] = bi;
    }
  }

  std::vector<Real> diag_frob(static_cast<size_t>(nb), 0.0);
  std::vector<std::vector<std::pair<Index, Real>>> blk_edges(static_cast<size_t>(nb));
  std::vector<Index> marker(static_cast<size_t>(nb), -1);
  std::vector<Real> sq_acc(static_cast<size_t>(nb), 0.0);
  std::vector<Index> nbrs;
  nbrs.reserve(32);

  for (Index bi = 0; bi < nb; ++bi) {
    nbrs.clear();
    Real diag_sq = 0.0;
    for (Index r = block_offsets[static_cast<size_t>(bi)];
         r < block_offsets[static_cast<size_t>(bi) + 1];
         ++r) {
      for (Offset k = A.rp[static_cast<size_t>(r)]; k < A.rp[static_cast<size_t>(r) + 1]; ++k) {
        const Index bj = dof_to_block[static_cast<size_t>(A.ci[static_cast<size_t>(k)])];
        const Real v = A.val[static_cast<size_t>(k)];
        const Real v2 = v * v;
        if (bj == bi) {
          diag_sq += v2;
        } else {
          if (marker[static_cast<size_t>(bj)] != bi) {
            marker[static_cast<size_t>(bj)] = bi;
            sq_acc[static_cast<size_t>(bj)] = v2;
            nbrs.push_back(bj);
          } else {
            sq_acc[static_cast<size_t>(bj)] += v2;
          }
        }
      }
    }
    diag_frob[static_cast<size_t>(bi)] = std::sqrt(diag_sq);
    blk_edges[static_cast<size_t>(bi)].reserve(nbrs.size());
    for (Index bj : nbrs) {
      blk_edges[static_cast<size_t>(bi)].push_back({bj, std::sqrt(sq_acc[static_cast<size_t>(bj)])});
    }
  }

  std::vector<Real> max_s(static_cast<size_t>(nb), 0.0);
  std::vector<std::vector<std::pair<Index, Real>>> norm_edges(static_cast<size_t>(nb));
  for (Index bi = 0; bi < nb; ++bi) {
    if (!block_active[static_cast<size_t>(bi)] || diag_frob[static_cast<size_t>(bi)] <= 1e-300) {
      continue;
    }
    for (const auto& [bj, frob_ij] : blk_edges[static_cast<size_t>(bi)]) {
      if (!block_active[static_cast<size_t>(bj)] || diag_frob[static_cast<size_t>(bj)] <= 1e-300) {
        continue;
      }
      const Real s_ij =
          frob_ij / std::sqrt(diag_frob[static_cast<size_t>(bi)] * diag_frob[static_cast<size_t>(bj)]);
      norm_edges[static_cast<size_t>(bi)].push_back({bj, s_ij});
      if (s_ij > max_s[static_cast<size_t>(bi)]) max_s[static_cast<size_t>(bi)] = s_ij;
    }
  }

  std::vector<std::vector<std::pair<Index, Real>>> strong(static_cast<size_t>(nb));
  std::vector<std::vector<Index>> strong_nbrs(static_cast<size_t>(nb));
  for (Index bi = 0; bi < nb; ++bi) {
    if (!block_active[static_cast<size_t>(bi)] || max_s[static_cast<size_t>(bi)] <= 1e-14) continue;
    for (const auto& [bj, s_ij] : norm_edges[static_cast<size_t>(bi)]) {
      const Real rel_thresh =
          std::max(theta, 0.78 * std::min(max_s[static_cast<size_t>(bi)], max_s[static_cast<size_t>(bj)]));
      if (s_ij >= rel_thresh) {
        strong[static_cast<size_t>(bi)].push_back({bj, s_ij});
        strong_nbrs[static_cast<size_t>(bi)].push_back(bj);
      }
    }
    if (strong[static_cast<size_t>(bi)].empty()) {
      const Real fallback = 0.5 * max_s[static_cast<size_t>(bi)];
      for (const auto& [bj, s_ij] : norm_edges[static_cast<size_t>(bi)]) {
        if (s_ij >= fallback) {
          strong[static_cast<size_t>(bi)].push_back({bj, s_ij});
          strong_nbrs[static_cast<size_t>(bi)].push_back(bj);
        }
      }
    }
    std::sort(strong[static_cast<size_t>(bi)].begin(), strong[static_cast<size_t>(bi)].end(),
              [](const auto& a, const auto& b) {
                return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
              });
  }

  std::vector<Index> order;
  order.reserve(static_cast<size_t>(nb));
  for (Index bi = 0; bi < nb; ++bi) {
    if (block_active[static_cast<size_t>(bi)]) order.push_back(bi);
  }
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
    if (strong[static_cast<size_t>(a)].size() != strong[static_cast<size_t>(b)].size()) {
      return strong[static_cast<size_t>(a)].size() < strong[static_cast<size_t>(b)].size();
    }
    const Real sa = strong[static_cast<size_t>(a)].empty() ? 0.0 : strong[static_cast<size_t>(a)][0].second;
    const Real sb = strong[static_cast<size_t>(b)].empty() ? 0.0 : strong[static_cast<size_t>(b)][0].second;
    return sa > sb;
  });

  // Pairwise strong aggregation along dominant couplings (avoids Poisson thickness locking on
  // thin-wall bending while keeping aggregate DOF count <= kMaxSmootherBlockDofs).
  std::vector<Index> agg(static_cast<size_t>(nb), -1);
  std::vector<Index> agg_size;
  std::vector<Index> agg_dofs;
  Index num_agg = 0;

  for (Index bi : order) {
    if (agg[static_cast<size_t>(bi)] != -1) continue;
    const Index bi_dofs =
        block_offsets[static_cast<size_t>(bi) + 1] - block_offsets[static_cast<size_t>(bi)];
    Index best_j = -1;
    Real best_s = -1.0;
    for (const auto& [bj, s_ij] : strong[static_cast<size_t>(bi)]) {
      const Index bj_dofs =
          block_offsets[static_cast<size_t>(bj) + 1] - block_offsets[static_cast<size_t>(bj)];
      if (agg[static_cast<size_t>(bj)] == -1 && bi_dofs + bj_dofs <= kMaxSmootherBlockDofs &&
          s_ij > best_s) {
        best_s = s_ij;
        best_j = bj;
      }
    }
    const Index aid = num_agg++;
    agg[static_cast<size_t>(bi)] = aid;
    Index sz = 1;
    Index dsum = bi_dofs;
    if (best_j != -1) {
      agg[static_cast<size_t>(best_j)] = aid;
      ++sz;
      dsum += block_offsets[static_cast<size_t>(best_j) + 1] -
              block_offsets[static_cast<size_t>(best_j)];
    }
    agg_size.push_back(sz);
    agg_dofs.push_back(dsum);
  }

  bool merged_any = false;
  for (Index bi : order) {
    const Index ai = agg[static_cast<size_t>(bi)];
    if (ai < 0 || agg_size[static_cast<size_t>(ai)] > 1) continue;
    const Index bi_dofs =
        block_offsets[static_cast<size_t>(bi) + 1] - block_offsets[static_cast<size_t>(bi)];
    Index best_a = -1;
    Real best_w = -1.0;
    for (const auto& [bj, s_ij] : strong[static_cast<size_t>(bi)]) {
      const Index aj = agg[static_cast<size_t>(bj)];
      if (aj != -1 && aj != ai && agg_size[static_cast<size_t>(aj)] <= 2 &&
          agg_dofs[static_cast<size_t>(aj)] + bi_dofs <= kMaxSmootherBlockDofs && s_ij > best_w) {
        best_w = s_ij;
        best_a = aj;
      }
    }
    if (best_a != -1) {
      agg_size[static_cast<size_t>(ai)]--;
      agg_dofs[static_cast<size_t>(ai)] -= bi_dofs;
      agg[static_cast<size_t>(bi)] = best_a;
      agg_size[static_cast<size_t>(best_a)]++;
      agg_dofs[static_cast<size_t>(best_a)] += bi_dofs;
      merged_any = true;
    }
  }

  if (merged_any) {
    std::vector<Index> remap(static_cast<size_t>(num_agg), -1);
    Index dense = 0;
    for (Index bi = 0; bi < nb; ++bi) {
      const Index a = agg[static_cast<size_t>(bi)];
      if (a < 0) continue;
      if (remap[static_cast<size_t>(a)] == -1) remap[static_cast<size_t>(a)] = dense++;
      agg[static_cast<size_t>(bi)] = remap[static_cast<size_t>(a)];
    }
    num_agg = dense;
  }

  return {std::move(agg), num_agg, std::move(strong_nbrs)};
}

struct TentativeResult {
  HostCSR P0;
  std::vector<Index> coarse_block_offsets;
  std::vector<Real> B_next;
};

TentativeResult build_tentative_block_prolongation(
    Index n_dofs,
    const std::vector<Index>& block_offsets,
    const std::vector<Index>& agg,
    Index num_agg,
    const std::vector<Real>& B_cur) {
  constexpr int kNumModes = 6;
  const Index nb = static_cast<Index>(block_offsets.size()) - 1;

  std::vector<std::vector<Index>> agg_blocks(static_cast<size_t>(num_agg));
  for (Index bi = 0; bi < nb; ++bi) {
    const Index a = agg[static_cast<size_t>(bi)];
    if (a >= 0) agg_blocks[static_cast<size_t>(a)].push_back(bi);
  }

  std::vector<std::vector<std::pair<Index, Real>>> p0_rows(static_cast<size_t>(n_dofs));
  std::vector<Index> coarse_block_offsets;
  coarse_block_offsets.reserve(static_cast<size_t>(num_agg) + 1);
  coarse_block_offsets.push_back(0);
  std::vector<Real> B_next;
  B_next.reserve(static_cast<size_t>(num_agg) * kNumModes * kNumModes);

  std::vector<Index> fine_dofs;
  for (Index a = 0; a < num_agg; ++a) {
    fine_dofs.clear();
    for (Index bi : agg_blocks[static_cast<size_t>(a)]) {
      for (Index d = block_offsets[static_cast<size_t>(bi)];
           d < block_offsets[static_cast<size_t>(bi) + 1];
           ++d) {
        fine_dofs.push_back(d);
      }
    }
    const Index da = static_cast<Index>(fine_dofs.size());
    if (da == 0) continue;

    std::vector<Real> Ba_orig(static_cast<size_t>(da) * kNumModes, 0.0);
    Real col_orig_norm[kNumModes] = {};
    for (Index i = 0; i < da; ++i) {
      const Index d = fine_dofs[static_cast<size_t>(i)];
      for (int m = 0; m < kNumModes; ++m) {
        const Real v = B_cur[static_cast<size_t>(d) * kNumModes + m];
        Ba_orig[static_cast<size_t>(i) * kNumModes + m] = v;
        col_orig_norm[m] += v * v;
      }
    }
    for (int m = 0; m < kNumModes; ++m) col_orig_norm[m] = std::sqrt(col_orig_norm[m]);

    std::vector<std::vector<Real>> Q_cols;
    Q_cols.reserve(kNumModes);
    std::vector<Real> v(static_cast<size_t>(da));

    for (int m = 0; m < kNumModes; ++m) {
      if (col_orig_norm[m] <= 1e-14) continue;
      for (Index i = 0; i < da; ++i) v[static_cast<size_t>(i)] = Ba_orig[static_cast<size_t>(i) * kNumModes + m];

      for (int pass = 0; pass < 2; ++pass) {
        for (const auto& q : Q_cols) {
          Real dot = 0.0;
          for (Index i = 0; i < da; ++i) dot += q[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
          for (Index i = 0; i < da; ++i) v[static_cast<size_t>(i)] -= dot * q[static_cast<size_t>(i)];
        }
      }

      Real nv2 = 0.0;
      for (Index i = 0; i < da; ++i) nv2 += v[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
      const Real nv = std::sqrt(nv2);
      if (nv > 1e-8 * col_orig_norm[m]) {
        const Real inv_nv = 1.0 / nv;
        for (Index i = 0; i < da; ++i) v[static_cast<size_t>(i)] *= inv_nv;
        Q_cols.push_back(v);
      }
    }

    const int ra = static_cast<int>(Q_cols.size());
    if (ra == 0) continue;

    const Index c_base = coarse_block_offsets.back();
    coarse_block_offsets.push_back(c_base + ra);

    for (Index i = 0; i < da; ++i) {
      const Index d = fine_dofs[static_cast<size_t>(i)];
      auto& row = p0_rows[static_cast<size_t>(d)];
      row.reserve(static_cast<size_t>(ra));
      for (int p = 0; p < ra; ++p) {
        const Real qval = Q_cols[static_cast<size_t>(p)][static_cast<size_t>(i)];
        if (std::abs(qval) > 1e-15) row.push_back({c_base + p, qval});
      }
    }

    for (int p = 0; p < ra; ++p) {
      for (int m = 0; m < kNumModes; ++m) {
        Real proj = 0.0;
        for (Index i = 0; i < da; ++i) {
          proj += Q_cols[static_cast<size_t>(p)][static_cast<size_t>(i)] *
                  Ba_orig[static_cast<size_t>(i) * kNumModes + m];
        }
        B_next.push_back(proj);
      }
    }
  }

  TentativeResult res;
  res.coarse_block_offsets = std::move(coarse_block_offsets);
  res.B_next = std::move(B_next);

  const Index n_coarse = res.coarse_block_offsets.back();
  res.P0.rows = n_dofs;
  res.P0.cols = n_coarse;
  res.P0.rp.assign(static_cast<size_t>(n_dofs) + 1, 0);
  for (Index i = 0; i < n_dofs; ++i) {
    for (const auto& [col, val] : p0_rows[static_cast<size_t>(i)]) {
      res.P0.ci.push_back(col);
      res.P0.val.push_back(val);
    }
    res.P0.rp[static_cast<size_t>(i) + 1] = static_cast<Offset>(res.P0.ci.size());
  }
  return res;
}

void build_line_or_aggregate_smoother_blocks(
    const std::vector<Index>& block_offsets,
    const std::vector<Index>& agg,
    Index num_agg,
    const std::vector<std::vector<Index>>& strong_nbrs,
    const std::vector<uint8_t>& block_active,
    std::vector<Index>& sm_offsets,
    std::vector<Index>& sm_dofs) {
  const Index nb = static_cast<Index>(block_offsets.size()) - 1;

  // Detect 1D thin-wall anisotropic line structure (avg strong degree <= 2.2 on active blocks).
  Index active_cnt = 0;
  Offset strong_edge_sum = 0;
  for (Index bi = 0; bi < nb; ++bi) {
    if (block_active[static_cast<size_t>(bi)]) {
      ++active_cnt;
      strong_edge_sum += static_cast<Offset>(strong_nbrs[static_cast<size_t>(bi)].size());
    }
  }
  const Real avg_deg =
      (active_cnt > 0) ? (static_cast<Real>(strong_edge_sum) / static_cast<Real>(active_cnt)) : 0.0;

  sm_offsets.clear();
  sm_dofs.clear();
  sm_offsets.push_back(0);
  sm_dofs.reserve(static_cast<size_t>(block_offsets.back()));

  if (avg_deg > 0.0 && avg_deg <= 2.25) {
    // Line-column smoother blocks: trace each 1D strong-coupled stack through the thin wall
    // (capped at kMaxSmootherBlockDofs DOFs per line block) so the entire wall thickness is
    // inverted exactly in a single GPU-parallel color step!
    std::vector<uint8_t> visited(static_cast<size_t>(nb), 0);
    // Start from endpoints (strong degree <= 1) first so vertical stacks stay contiguous.
    std::vector<Index> seeds;
    seeds.reserve(static_cast<size_t>(nb));
    for (Index bi = 0; bi < nb; ++bi) {
      if (block_active[static_cast<size_t>(bi)] && strong_nbrs[static_cast<size_t>(bi)].size() <= 1) {
        seeds.push_back(bi);
      }
    }
    for (Index bi = 0; bi < nb; ++bi) {
      if (block_active[static_cast<size_t>(bi)] && strong_nbrs[static_cast<size_t>(bi)].size() > 1) {
        seeds.push_back(bi);
      }
    }

    for (Index start : seeds) {
      if (visited[static_cast<size_t>(start)]) continue;
      // BFS/DFS bounded to kMaxSmootherBlockDofs DOFs along strong_nbrs.
      std::vector<Index> line_blocks;
      Index cur_dofs = 0;
      std::vector<Index> queue;
      queue.push_back(start);
      visited[static_cast<size_t>(start)] = 1;

      for (size_t qi = 0; qi < queue.size(); ++qi) {
        const Index u = queue[qi];
        const Index u_dofs =
            block_offsets[static_cast<size_t>(u) + 1] - block_offsets[static_cast<size_t>(u)];
        if (cur_dofs + u_dofs > kMaxSmootherBlockDofs) {
          visited[static_cast<size_t>(u)] = 0;
          continue;
        }
        line_blocks.push_back(u);
        cur_dofs += u_dofs;
        for (Index v : strong_nbrs[static_cast<size_t>(u)]) {
          if (!visited[static_cast<size_t>(v)] && block_active[static_cast<size_t>(v)]) {
            const Index v_dofs =
                block_offsets[static_cast<size_t>(v) + 1] - block_offsets[static_cast<size_t>(v)];
            if (cur_dofs + v_dofs <= kMaxSmootherBlockDofs) {
              visited[static_cast<size_t>(v)] = 1;
              queue.push_back(v);
            }
          }
        }
      }

      for (Index bi : line_blocks) {
        for (Index d = block_offsets[static_cast<size_t>(bi)];
             d < block_offsets[static_cast<size_t>(bi) + 1];
             ++d) {
          sm_dofs.push_back(d);
        }
      }
      if (static_cast<Index>(sm_dofs.size()) > sm_offsets.back()) {
        sm_offsets.push_back(static_cast<Index>(sm_dofs.size()));
      }
    }

    // Add any remaining inactive (pure-Dirichlet) blocks separately.
    for (Index bi = 0; bi < nb; ++bi) {
      if (visited[static_cast<size_t>(bi)]) continue;
      for (Index d = block_offsets[static_cast<size_t>(bi)];
           d < block_offsets[static_cast<size_t>(bi) + 1];
           ++d) {
        sm_dofs.push_back(d);
      }
      sm_offsets.push_back(static_cast<Index>(sm_dofs.size()));
    }
    return;
  }

  // Isotropic / coarse 2D-3D levels: use aggregate-aligned smoother blocks.
  std::vector<std::vector<Index>> agg_blocks(static_cast<size_t>(num_agg));
  std::vector<Index> inactive_blocks;
  for (Index bi = 0; bi < nb; ++bi) {
    if (agg[static_cast<size_t>(bi)] >= 0) {
      agg_blocks[static_cast<size_t>(agg[static_cast<size_t>(bi)])].push_back(bi);
    } else {
      inactive_blocks.push_back(bi);
    }
  }

  for (Index a = 0; a < num_agg; ++a) {
    for (Index bi : agg_blocks[static_cast<size_t>(a)]) {
      for (Index d = block_offsets[static_cast<size_t>(bi)];
           d < block_offsets[static_cast<size_t>(bi) + 1];
           ++d) {
        sm_dofs.push_back(d);
      }
    }
    if (static_cast<Index>(sm_dofs.size()) > sm_offsets.back()) {
      sm_offsets.push_back(static_cast<Index>(sm_dofs.size()));
    }
  }

  for (Index bi : inactive_blocks) {
    for (Index d = block_offsets[static_cast<size_t>(bi)];
         d < block_offsets[static_cast<size_t>(bi) + 1];
         ++d) {
      sm_dofs.push_back(d);
    }
    sm_offsets.push_back(static_cast<Index>(sm_dofs.size()));
  }
}

HostCSR smooth_prolongation_general(
    const HostCSR& A_smooth,
    const HostCSR& P0,
    const std::vector<Index>& sm_offsets,
    const std::vector<Index>& sm_dofs,
    const std::vector<Offset>& inv_block_offsets,
    const std::vector<Real>& inv_blocks,
    Real omega_eff) {
  const Index n = A_smooth.rows;
  const Index nb = static_cast<Index>(sm_offsets.size()) - 1;

  std::vector<std::vector<std::pair<Index, Real>>> inv_rows(static_cast<size_t>(n));
  for (Index bi = 0; bi < nb; ++bi) {
    const Index p0 = sm_offsets[static_cast<size_t>(bi)];
    const Index p1 = sm_offsets[static_cast<size_t>(bi) + 1];
    const int bs = p1 - p0;
    const Real* invM = &inv_blocks[static_cast<size_t>(inv_block_offsets[static_cast<size_t>(bi)])];
    for (int p = 0; p < bs; ++p) {
      const Index row = sm_dofs[static_cast<size_t>(p0 + p)];
      auto& r = inv_rows[static_cast<size_t>(row)];
      r.reserve(static_cast<size_t>(bs));
      for (int q = 0; q < bs; ++q) {
        const Real v = -omega_eff * invM[p * bs + q];
        if (v != 0.0) r.emplace_back(sm_dofs[static_cast<size_t>(p0 + q)], v);
      }
      std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    }
  }

  HostCSR invD;
  invD.rows = n;
  invD.cols = n;
  invD.rp.assign(static_cast<size_t>(n) + 1, 0);
  for (Index i = 0; i < n; ++i) {
    for (const auto& [col, val] : inv_rows[static_cast<size_t>(i)]) {
      invD.ci.push_back(col);
      invD.val.push_back(val);
    }
    invD.rp[static_cast<size_t>(i) + 1] = static_cast<Offset>(invD.ci.size());
  }

  HostCSR AP0 = spgemm_csr(A_smooth, P0);
  HostCSR S = spgemm_csr(invD, AP0);

  HostCSR P;
  P.rows = P0.rows;
  P.cols = P0.cols;
  P.rp.assign(static_cast<size_t>(P.rows) + 1, 0);
  P.ci.reserve(S.ci.size() + P0.ci.size());
  P.val.reserve(S.val.size() + P0.val.size());

  std::vector<Index> marker(static_cast<size_t>(P.cols), -1);
  std::vector<Real> accum(static_cast<size_t>(P.cols), 0.0);
  std::vector<Index> cols;
  cols.reserve(64);

  for (Index i = 0; i < P.rows; ++i) {
    cols.clear();
    auto add_row = [&](const HostCSR& M) {
      for (Offset k = M.rp[static_cast<size_t>(i)]; k < M.rp[static_cast<size_t>(i) + 1]; ++k) {
        const Index c = M.ci[static_cast<size_t>(k)];
        const Real v = M.val[static_cast<size_t>(k)];
        if (marker[static_cast<size_t>(c)] != i) {
          marker[static_cast<size_t>(c)] = i;
          accum[static_cast<size_t>(c)] = v;
          cols.push_back(c);
        } else {
          accum[static_cast<size_t>(c)] += v;
        }
      }
    };
    add_row(P0);
    add_row(S);
    std::sort(cols.begin(), cols.end());
    Real row_max = 0.0;
    for (Index c : cols) row_max = std::max(row_max, std::abs(accum[static_cast<size_t>(c)]));
    const Real drop_tol = 1e-12 * row_max;
    for (Index c : cols) {
      const Real v = accum[static_cast<size_t>(c)];
      if (std::abs(v) > drop_tol) {
        P.ci.push_back(c);
        P.val.push_back(v);
      }
    }
    P.rp[static_cast<size_t>(i) + 1] = static_cast<Offset>(P.ci.size());
  }
  return P;
}

}  // namespace

BlockElasticityAMG::BlockElasticityAMG(
    const CSRMatrix<Real>& K_3n,
    const std::vector<Real>& node_x,
    const std::vector<Real>& node_y,
    const std::vector<Real>& node_z,
    const BlockAMGOptions& opts)
    : opts_(opts) {
  build_hierarchy(K_3n, node_x, node_y, node_z);
}

void BlockElasticityAMG::setup_block_smoother(
    Level& lvl,
    const std::vector<Index>& h_sm_offsets,
    const std::vector<Index>& h_sm_dofs,
    int degree) {
  const HostCSR A_h = copy_to_host(lvl.A);
  std::vector<Offset> h_inv_off;
  std::vector<Real> h_inv_blk;
  extract_inv_general_blocks_host(A_h, h_sm_offsets, h_sm_dofs, h_inv_off, h_inv_blk);

  std::vector<Index> h_color_blocks;
  color_smoother_blocks(A_h, h_sm_offsets, h_sm_dofs, lvl.h_color_offsets, h_color_blocks);
  lvl.num_colors = static_cast<int>(lvl.h_color_offsets.size()) - 1;
  lvl.sm_num_blocks = static_cast<Index>(h_sm_offsets.size()) - 1;
  lvl.smoother_degree = std::max(1, degree);

  lvl.color_blocks = View1D<Index>("bamg_cblks", h_color_blocks.size());
  lvl.sm_block_offsets = View1D<Index>("bamg_smoff", h_sm_offsets.size());
  lvl.sm_block_dofs = View1D<Index>("bamg_smdofs", h_sm_dofs.size());
  lvl.inv_block_offsets = View1D<Offset>("bamg_iboff", h_inv_off.size());
  lvl.inv_block_diag = View1D<Real>("bamg_ibdiag", h_inv_blk.size());

  auto upload = [](const auto& hv, auto& dv) {
    auto m = Kokkos::create_mirror_view(dv);
    for (size_t i = 0; i < hv.size(); ++i) m(i) = hv[i];
    Kokkos::deep_copy(dv, m);
  };
  upload(h_color_blocks, lvl.color_blocks);
  upload(h_sm_offsets, lvl.sm_block_offsets);
  upload(h_sm_dofs, lvl.sm_block_dofs);
  upload(h_inv_off, lvl.inv_block_offsets);
  upload(h_inv_blk, lvl.inv_block_diag);
}

void BlockElasticityAMG::smooth_mc_bgs(
    const Level& lvl, const View1D<Real>& b, View1D<Real>& x, bool zero_init, bool reverse) const {
  const Index n = lvl.A.num_rows;
  if (n == 0 || lvl.num_colors <= 0) return;

  if (zero_init) {
    fill(x, 0.0);
  }

  auto rp = lvl.A.row_ptr;
  auto ci = lvl.A.col_idx;
  auto val = lvl.A.values;
  auto cblks = lvl.color_blocks;
  auto bo = lvl.sm_block_offsets;
  auto dofs = lvl.sm_block_dofs;
  auto ibo = lvl.inv_block_offsets;
  auto invD = lvl.inv_block_diag;

  auto run_pass = [&](bool rev) {
    for (int ci_idx = 0; ci_idx < lvl.num_colors; ++ci_idx) {
      const int c = rev ? (lvl.num_colors - 1 - ci_idx) : ci_idx;
      const Index beg = lvl.h_color_offsets[static_cast<size_t>(c)];
      const Index end = lvl.h_color_offsets[static_cast<size_t>(c) + 1];
      const Index count = end - beg;
      if (count <= 0) continue;

      Kokkos::parallel_for(
          "bamg::mc_bgs_color", count, KOKKOS_LAMBDA(const Index k) {
            const Index bi = cblks(beg + k);
            const Index p0 = bo(bi);
            const Index p1 = bo(bi + 1);
            const int bs = p1 - p0;
            const Offset base = ibo(bi);

            Real loc_r[kMaxSmootherBlockDofs];
            for (int p = 0; p < bs; ++p) {
              const Index row = dofs(p0 + p);
              Real ax = 0.0;
              for (Offset m = rp(row); m < rp(row + 1); ++m) {
                ax += val(m) * x(ci(m));
              }
              loc_r[p] = b(row) - ax;
            }
            for (int p = 0; p < bs; ++p) {
              Real dx = 0.0;
              const Offset row_off = base + static_cast<Offset>(p * bs);
              for (int q = 0; q < bs; ++q) {
                dx += invD(row_off + q) * loc_r[q];
              }
              x(dofs(p0 + p)) += dx;
            }
          });
    }
  };

  // Each degree step applies one symmetric (forward then backward) multi-color block Gauss-Seidel
  // sweep: E_sym = E_B * E_F satisfies E_sym^T A = E_F^T E_B^T A = A E_B E_F = A E_sym,
  // guaranteeing exact SPD symmetry of the entire V/W-cycle preconditioner for PCG!
  (void)reverse;
  for (int sweep = 0; sweep < lvl.smoother_degree; ++sweep) {
    run_pass(false);
    run_pass(true);
  }
}

void BlockElasticityAMG::build_hierarchy(
    const CSRMatrix<Real>& K_3n,
    const std::vector<Real>& node_x,
    const std::vector<Real>& node_y,
    const std::vector<Real>& node_z) {
  levels_.clear();
  const Index n_dofs0 = K_3n.num_rows;
  if (n_dofs0 <= 0 || (n_dofs0 % 3) != 0) {
    throw std::invalid_argument("BlockElasticityAMG: K_3n must have positive 3*N dimensions");
  }
  const Index n_nodes = n_dofs0 / 3;
  if (static_cast<Index>(node_x.size()) != n_nodes ||
      static_cast<Index>(node_y.size()) != n_nodes ||
      static_cast<Index>(node_z.size()) != n_nodes) {
    throw std::invalid_argument("BlockElasticityAMG: node coordinate vector size mismatch");
  }

  HostCSR cur_A = copy_to_host(K_3n);

  Real cx = 0.0, cy = 0.0, cz = 0.0;
  for (Index i = 0; i < n_nodes; ++i) {
    cx += node_x[static_cast<size_t>(i)];
    cy += node_y[static_cast<size_t>(i)];
    cz += node_z[static_cast<size_t>(i)];
  }
  cx /= static_cast<Real>(n_nodes);
  cy /= static_cast<Real>(n_nodes);
  cz /= static_cast<Real>(n_nodes);

  Real max_r = 0.0;
  for (Index i = 0; i < n_nodes; ++i) {
    const Real dx = node_x[static_cast<size_t>(i)] - cx;
    const Real dy = node_y[static_cast<size_t>(i)] - cy;
    const Real dz = node_z[static_cast<size_t>(i)] - cz;
    max_r = std::max(max_r, std::sqrt(dx * dx + dy * dy + dz * dz));
  }
  const Real inv_L = (max_r > 1e-12) ? (1.0 / max_r) : 1.0;

  constexpr int kNumModes = 6;
  std::vector<Real> cur_B(static_cast<size_t>(n_dofs0) * kNumModes, 0.0);
  for (Index i = 0; i < n_nodes; ++i) {
    const Real dx = (node_x[static_cast<size_t>(i)] - cx) * inv_L;
    const Real dy = (node_y[static_cast<size_t>(i)] - cy) * inv_L;
    const Real dz = (node_z[static_cast<size_t>(i)] - cz) * inv_L;

    const size_t r0 = static_cast<size_t>(3 * i + 0) * kNumModes;
    const size_t r1 = static_cast<size_t>(3 * i + 1) * kNumModes;
    const size_t r2 = static_cast<size_t>(3 * i + 2) * kNumModes;

    cur_B[r0 + 0] = 1.0;
    cur_B[r1 + 1] = 1.0;
    cur_B[r2 + 2] = 1.0;

    cur_B[r1 + 3] = -dz;
    cur_B[r2 + 3] = dy;

    cur_B[r0 + 4] = dz;
    cur_B[r2 + 4] = -dx;

    cur_B[r0 + 5] = -dy;
    cur_B[r1 + 5] = dx;
  }

  std::vector<uint8_t> cur_active(static_cast<size_t>(n_nodes), 1);
  for (Index i = 0; i < n_nodes; ++i) {
    int free_cnt = 0;
    for (int c = 0; c < 3; ++c) {
      const Index d = 3 * i + c;
      Real diag = 0.0;
      Real off = 0.0;
      for (Offset k = cur_A.rp[static_cast<size_t>(d)]; k < cur_A.rp[static_cast<size_t>(d) + 1]; ++k) {
        if (cur_A.ci[static_cast<size_t>(k)] == d) {
          diag = std::abs(cur_A.val[static_cast<size_t>(k)]);
        } else {
          off += std::abs(cur_A.val[static_cast<size_t>(k)]);
        }
      }
      if (off <= 1e-12 * std::max(diag, 1e-300)) {
        for (int m = 0; m < kNumModes; ++m) cur_B[static_cast<size_t>(d) * kNumModes + m] = 0.0;
      } else {
        ++free_cnt;
      }
    }
    if (free_cnt == 0) cur_active[static_cast<size_t>(i)] = 0;
  }

  std::vector<Index> cur_block_offsets(static_cast<size_t>(n_nodes) + 1);
  for (Index i = 0; i <= n_nodes; ++i) cur_block_offsets[static_cast<size_t>(i)] = 3 * i;

  for (int lvl = 0; lvl < opts_.max_levels; ++lvl) {
    Level L;
    L.A = (lvl == 0) ? K_3n : copy_to_device(cur_A);
    const Index n = L.A.num_rows;
    const Index nb = static_cast<Index>(cur_block_offsets.size()) - 1;
    L.num_blocks = nb;

    L.res = View1D<Real>("bamg_res", n);
    L.rhs = View1D<Real>("bamg_rhs", n);
    L.sol = View1D<Real>("bamg_sol", n);

    const bool is_coarsest =
        (nb <= opts_.max_coarse_nodes) ||
        (n <= std::max<Index>(3 * opts_.max_coarse_nodes, 64)) ||
        (lvl == opts_.max_levels - 1);

    if (is_coarsest) {
      build_dense_lu_from_host(cur_A, L.coarse_lu, L.coarse_piv);
      levels_.push_back(std::move(L));
      break;
    }

    AggregationOutput ag =
        aggregate_blocks(cur_A, cur_block_offsets, cur_active, opts_.strength_threshold);
    if (ag.num_agg == 0) {
      build_dense_lu_from_host(cur_A, L.coarse_lu, L.coarse_piv);
      levels_.push_back(std::move(L));
      break;
    }

    TentativeResult tent =
        build_tentative_block_prolongation(n, cur_block_offsets, ag.agg, ag.num_agg, cur_B);
    const Index n_coarse = tent.P0.cols;
    const Index nb_coarse = static_cast<Index>(tent.coarse_block_offsets.size()) - 1;

    if (n_coarse == 0 || (lvl > 0 && n_coarse >= static_cast<Index>(0.90 * n)) ||
        (lvl == 0 && nb_coarse >= static_cast<Index>(0.90 * nb))) {
      if (n <= 600) {
        build_dense_lu_from_host(cur_A, L.coarse_lu, L.coarse_piv);
      } else {
        std::vector<Index> id_dofs(static_cast<size_t>(n));
        std::iota(id_dofs.begin(), id_dofs.end(), 0);
        setup_block_smoother(L, cur_block_offsets, id_dofs, opts_.smoother_degree + 2);
      }
      levels_.push_back(std::move(L));
      break;
    }

    // Build GPU-parallel multi-color line/aggregate-block symmetric Gauss-Seidel smoother.
    std::vector<Index> sm_offsets, sm_dofs;
    build_line_or_aggregate_smoother_blocks(
        cur_block_offsets, ag.agg, ag.num_agg, ag.strong_nbrs, cur_active, sm_offsets, sm_dofs);
    setup_block_smoother(L, sm_offsets, sm_dofs, opts_.smoother_degree);

    // Exact rigid-body-preserving smoothed prolongation P = (I - omega_eff * D_b^{-1} A) * P0.
    HostCSR P_h;
    if (opts_.smooth_prolongation) {
      std::vector<Index> id_dofs(static_cast<size_t>(n));
      std::iota(id_dofs.begin(), id_dofs.end(), 0);
      std::vector<Offset> h_inv_off;
      std::vector<Real> h_inv_blk;
      extract_inv_general_blocks_host(cur_A, cur_block_offsets, id_dofs, h_inv_off, h_inv_blk);
      const Real lam_nodal = estimate_general_block_spectral_radius_host(
          cur_A, cur_block_offsets, id_dofs, h_inv_off, h_inv_blk, 16);
      const Real omega_eff = opts_.prolong_omega / lam_nodal;
      P_h = smooth_prolongation_general(
          cur_A, tent.P0, cur_block_offsets, id_dofs, h_inv_off, h_inv_blk, omega_eff);
    } else {
      P_h = std::move(tent.P0);
    }

    HostCSR R_h = transpose_csr(P_h);
    HostCSR Ac_h = spgemm_csr(R_h, spgemm_csr(cur_A, P_h));

    L.P = copy_to_device(P_h);
    L.R = copy_to_device(R_h);
    levels_.push_back(std::move(L));

    cur_A = std::move(Ac_h);
    cur_block_offsets = std::move(tent.coarse_block_offsets);
    cur_B = std::move(tent.B_next);
    cur_active.assign(static_cast<size_t>(cur_block_offsets.size()) - 1, 1);
  }
}

Real BlockElasticityAMG::operator_complexity() const {
  if (levels_.empty() || levels_[0].A.nnz == 0) return 1.0;
  Offset total = 0;
  for (const auto& L : levels_) total += L.A.nnz;
  return static_cast<Real>(total) / static_cast<Real>(levels_[0].A.nnz);
}

void BlockElasticityAMG::solve_coarsest(
    const Level& lvl, const View1D<Real>& b, View1D<Real>& x) const {
  if (!lvl.coarse_lu.empty()) {
    const Index n = lvl.A.num_rows;
    auto b_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, b);
    std::vector<Real> b_vec(static_cast<size_t>(n));
    std::vector<Real> x_vec(static_cast<size_t>(n));
    for (Index i = 0; i < n; ++i) b_vec[static_cast<size_t>(i)] = b_h(i);
    solve_dense_lu(n, lvl.coarse_lu, lvl.coarse_piv, b_vec, x_vec);
    auto x_h = Kokkos::create_mirror_view(x);
    for (Index i = 0; i < n; ++i) x_h(i) = x_vec[static_cast<size_t>(i)];
    Kokkos::deep_copy(x, x_h);
  } else {
    smooth_mc_bgs(lvl, b, x, true, false);
    smooth_mc_bgs(lvl, b, x, false, true);
  }
}

void BlockElasticityAMG::v_cycle(
    int lvl_idx, const View1D<Real>& b, View1D<Real>& x, bool zero_init) const {
  const Level& L = levels_[static_cast<size_t>(lvl_idx)];
  const int last_lvl = static_cast<int>(levels_.size()) - 1;
  if (lvl_idx == last_lvl) {
    solve_coarsest(L, b, x);
    return;
  }

  // 1. Forward multi-color line/aggregate-block Gauss-Seidel pre-smooth.
  smooth_mc_bgs(L, b, x, zero_init, /*reverse=*/false);

  // 2. Restrict residual: r_c = R * (b - A x).
  L.A.residual(x, b, L.res);
  const Level& Lc = levels_[static_cast<size_t>(lvl_idx) + 1];
  L.R.spmv(L.res, Lc.rhs);

  // 3. Strictly linear SPD W-cycle on intermediate coarse levels.
  v_cycle(lvl_idx + 1, Lc.rhs, Lc.sol, true);
  if (lvl_idx + 1 < last_lvl) {
    v_cycle(lvl_idx + 1, Lc.rhs, Lc.sol, false);
  }

  // 4. Prolongate coarse correction: x += P * e_c.
  L.P.spmv(Lc.sol, L.res);
  axpy(1.0, L.res, x);

  // 5. Reverse multi-color line/aggregate-block Gauss-Seidel post-smooth (exact adjoint => SPD!).
  smooth_mc_bgs(L, b, x, false, /*reverse=*/true);
}

void BlockElasticityAMG::apply(const View1D<Real>& r, View1D<Real>& z) const {
  v_cycle(0, r, z, true);
}

}  // namespace openmold::linalg
