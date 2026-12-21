#include <openmold/linalg/amg.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace openmold::linalg {

namespace {

template <typename Scalar>
struct HostCSR {
  Index rows{0};
  Index cols{0};
  std::vector<Offset> rp;
  std::vector<Index> ci;
  std::vector<Scalar> val;
};

template <typename Scalar>
HostCSR<Scalar> copy_to_host(const CSRMatrix<Scalar>& A) {
  HostCSR<Scalar> h;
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

template <typename Scalar>
CSRMatrix<Scalar> copy_to_device(const HostCSR<Scalar>& h) {
  return CSRMatrix<Scalar>::from_host(h.rows, h.cols, h.rp, h.ci, h.val);
}

template <typename Scalar>
HostCSR<Scalar> transpose_csr(const HostCSR<Scalar>& A) {
  HostCSR<Scalar> AT;
  AT.rows = A.cols;
  AT.cols = A.rows;
  AT.rp.assign(AT.rows + 1, 0);
  for (Index c : A.ci) AT.rp[c + 1]++;
  for (Index i = 0; i < AT.rows; ++i) AT.rp[i + 1] += AT.rp[i];

  AT.ci.resize(A.ci.size());
  AT.val.resize(A.val.size());
  std::vector<Offset> cursor = AT.rp;
  for (Index r = 0; r < A.rows; ++r) {
    for (Offset k = A.rp[r]; k < A.rp[r + 1]; ++k) {
      const Index c = A.ci[k];
      const Offset pos = cursor[c]++;
      AT.ci[pos] = r;
      AT.val[pos] = A.val[k];
    }
  }
  return AT;
}

// Sparse matrix-matrix product C = A * B on host using dense marker array (O(nnz) per row).
template <typename Scalar>
HostCSR<Scalar> spgemm_csr(const HostCSR<Scalar>& A, const HostCSR<Scalar>& B) {
  HostCSR<Scalar> C;
  C.rows = A.rows;
  C.cols = B.cols;
  C.rp.assign(C.rows + 1, 0);

  std::vector<Index> marker(C.cols, -1);
  std::vector<Scalar> accum(C.cols, Scalar(0));
  std::vector<Index> row_cols;
  row_cols.reserve(64);

  C.ci.reserve(std::max<size_t>(A.ci.size(), B.ci.size()));
  C.val.reserve(std::max<size_t>(A.val.size(), B.val.size()));

  for (Index i = 0; i < A.rows; ++i) {
    row_cols.clear();
    for (Offset ka = A.rp[i]; ka < A.rp[i + 1]; ++ka) {
      const Index j = A.ci[ka];
      const Scalar aij = A.val[ka];
      if (aij == Scalar(0)) continue;
      for (Offset kb = B.rp[j]; kb < B.rp[j + 1]; ++kb) {
        const Index c = B.ci[kb];
        const Scalar prod = aij * B.val[kb];
        if (marker[c] != i) {
          marker[c] = i;
          accum[c] = prod;
          row_cols.push_back(c);
        } else {
          accum[c] += prod;
        }
      }
    }
    std::sort(row_cols.begin(), row_cols.end());
    for (Index c : row_cols) {
      if (std::abs(accum[c]) > Scalar(0)) {
        C.ci.push_back(c);
        C.val.push_back(accum[c]);
      }
    }
    C.rp[i + 1] = static_cast<Offset>(C.ci.size());
  }
  return C;
}

// Pairwise strength-filtered aggregation (Notay AGMG style) for anisotropic semi-coarsening.
// Returns {aggregate ID per fine DOF, num_aggregates, average strong degree}.
template <typename Scalar>
std::tuple<std::vector<Index>, Index, Real> pairwise_strong_aggregation(
    const HostCSR<Scalar>& A, Real theta) {
  const Index n = A.rows;
  // 1. Identify strong neighbors: -a_ij >= theta * max_{k != i}(-a_ik) (or |a_ij| for general).
  std::vector<std::vector<std::pair<Index, Real>>> strong(n);
  std::vector<Index> deg(n, 0);
  Offset total_strong_edges = 0;

  for (Index i = 0; i < n; ++i) {
    Real max_neg = 0.0;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
      const Index j = A.ci[k];
      if (j == i) continue;
      const Real w = -static_cast<Real>(A.val[k]);
      if (w > max_neg) max_neg = w;
    }
    if (max_neg <= 0.0) continue;
    const Real thresh = theta * max_neg;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
      const Index j = A.ci[k];
      if (j == i) continue;
      const Real w = -static_cast<Real>(A.val[k]);
      if (w >= thresh) {
        strong[i].push_back({j, w});
        deg[j]++;
        total_strong_edges++;
      }
    }
  }
  const Real avg_strong_deg =
      (n > 0) ? (static_cast<Real>(total_strong_edges) / static_cast<Real>(n)) : 0.0;

  // Visit nodes starting from lowest strong in-degree (boundary-first, ideal for 1D wall stacks!).
  std::vector<Index> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) { return deg[a] < deg[b]; });

  std::vector<Index> agg(n, -1);
  Index num_agg = 0;

  for (Index i : order) {
    if (agg[i] != -1) continue;
    // Find strongest unaggregated neighbor j in strong[i].
    Index best_j = -1;
    Real best_w = -1.0;
    for (const auto& [j, w] : strong[i]) {
      if (agg[j] == -1 && w > best_w) {
        best_w = w;
        best_j = j;
      }
    }
    const Index aid = num_agg++;
    agg[i] = aid;
    if (best_j != -1) {
      agg[best_j] = aid;
    }
  }

  // Merge isolated singletons into their strongest already-formed strong neighbor if possible,
  // preserving small aggregate sizes (<= 3).
  std::vector<Index> agg_size(num_agg, 0);
  for (Index i = 0; i < n; ++i) agg_size[agg[i]]++;

  bool merged_any = false;
  for (Index i = 0; i < n; ++i) {
    if (agg_size[agg[i]] > 1) continue;
    Index best_aid = -1;
    Real best_w = -1.0;
    for (const auto& [j, w] : strong[i]) {
      const Index aj = agg[j];
      if (aj != agg[i] && agg_size[aj] <= 2 && w > best_w) {
        best_w = w;
        best_aid = aj;
      }
    }
    if (best_aid != -1) {
      agg_size[agg[i]]--;
      agg[i] = best_aid;
      agg_size[best_aid]++;
      merged_any = true;
    }
  }

  if (merged_any) {
    // Re-number aggregates densely in [0, new_num_agg).
    std::vector<Index> remap(num_agg, -1);
    Index dense = 0;
    for (Index i = 0; i < n; ++i) {
      if (remap[agg[i]] == -1) remap[agg[i]] = dense++;
      agg[i] = remap[agg[i]];
    }
    num_agg = dense;
  }

  return {agg, num_agg, avg_strong_deg};
}

template <typename Scalar>
HostCSR<Scalar> build_tentative_prolongation(const std::vector<Index>& agg, Index num_agg) {
  HostCSR<Scalar> P0;
  P0.rows = static_cast<Index>(agg.size());
  P0.cols = num_agg;
  P0.rp.resize(P0.rows + 1);
  P0.ci.resize(P0.rows);
  P0.val.assign(P0.rows, Scalar(1));
  for (Index i = 0; i < P0.rows; ++i) {
    P0.rp[i] = i;
    P0.ci[i] = agg[i];
  }
  P0.rp[P0.rows] = P0.rows;
  return P0;
}

// Build strength-filtered matrix A_f with weak off-diagonals lumped onto the diagonal
// so A_f * 1 == A * 1 (exact preservation of constant modes without smearing across weak axes).
template <typename Scalar>
HostCSR<Scalar> build_filtered_matrix(const HostCSR<Scalar>& A, Real theta) {
  HostCSR<Scalar> Af;
  Af.rows = A.rows;
  Af.cols = A.cols;
  Af.rp.assign(A.rows + 1, 0);
  Af.ci.reserve(A.ci.size());
  Af.val.reserve(A.val.size());

  for (Index i = 0; i < A.rows; ++i) {
    Real max_neg = 0.0;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
      if (A.ci[k] != i) {
        max_neg = std::max(max_neg, -static_cast<Real>(A.val[k]));
      }
    }
    const Real thresh = theta * max_neg;
    Scalar diag_val = Scalar(0);
    Scalar lumped = Scalar(0);
    std::vector<std::pair<Index, Scalar>> kept;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
      const Index j = A.ci[k];
      const Scalar v = A.val[k];
      if (j == i) {
        diag_val = v;
      } else if (-static_cast<Real>(v) >= thresh && max_neg > 0.0) {
        kept.push_back({j, v});
      } else {
        lumped += v;
      }
    }
    kept.push_back({i, diag_val + lumped});
    std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) {
      return a.first < b.first;
    });
    for (const auto& [col, val] : kept) {
      Af.ci.push_back(col);
      Af.val.push_back(val);
    }
    Af.rp[i + 1] = static_cast<Offset>(Af.ci.size());
  }
  return Af;
}

// Compute smoothed prolongation P = (I - omega_eff * D_f^{-1} A_f) P_0 where
// omega_eff = (4/3) / lambda_max(D_f^{-1} A_f) (estimated safely via Gershgorin / power iter).
template <typename Scalar>
HostCSR<Scalar> smooth_prolongation_matrix(
    const HostCSR<Scalar>& A, const HostCSR<Scalar>& P0, Real theta, Real prolong_omega) {
  HostCSR<Scalar> Af = build_filtered_matrix(A, theta);

  // Extract diagonal of Af and compute max Gershgorin bound of D_f^{-1} A_f.
  std::vector<Real> inv_df(Af.rows, 0.0);
  Real rho_bound = 0.0;
  for (Index i = 0; i < Af.rows; ++i) {
    Real di = 0.0;
    Real row_abs = 0.0;
    for (Offset k = Af.rp[i]; k < Af.rp[i + 1]; ++k) {
      const Real v = static_cast<Real>(Af.val[k]);
      if (Af.ci[k] == i) {
        di = v;
      } else {
        row_abs += std::abs(v);
      }
    }
    if (std::abs(di) > 1e-30) {
      inv_df[i] = 1.0 / di;
      rho_bound = std::max(rho_bound, 1.0 + row_abs / std::abs(di));
    }
  }
  const Scalar omega =
      (rho_bound > 1e-12) ? static_cast<Scalar>(prolong_omega / rho_bound) : Scalar(0);

  // Form S = I - omega * D_f^{-1} * A_f
  HostCSR<Scalar> S = Af;
  for (Index i = 0; i < S.rows; ++i) {
    const Scalar scale = -omega * static_cast<Scalar>(inv_df[i]);
    for (Offset k = S.rp[i]; k < S.rp[i + 1]; ++k) {
      if (S.ci[k] == i) {
        S.val[k] = Scalar(1) + scale * S.val[k];
      } else {
        S.val[k] = scale * S.val[k];
      }
    }
  }
  return spgemm_csr(S, P0);
}

// Dense LU factorization with partial pivoting for coarsest AMG grid (n <= 64).
void factorize_dense_lu(Index n, std::vector<Real>& lu, std::vector<Index>& piv) {
  piv.resize(n);
  std::iota(piv.begin(), piv.end(), 0);
  for (Index k = 0; k < n; ++k) {
    Index max_r = k;
    Real max_v = std::abs(lu[k * n + k]);
    for (Index i = k + 1; i < n; ++i) {
      const Real v = std::abs(lu[i * n + k]);
      if (v > max_v) {
        max_v = v;
        max_r = i;
      }
    }
    if (max_r != k) {
      std::swap(piv[k], piv[max_r]);
      for (Index j = 0; j < n; ++j) {
        std::swap(lu[k * n + j], lu[max_r * n + j]);
      }
    }
    const Real diag = lu[k * n + k];
    if (std::abs(diag) < 1e-30) continue;
    for (Index i = k + 1; i < n; ++i) {
      lu[i * n + k] /= diag;
      const Real lik = lu[i * n + k];
      for (Index j = k + 1; j < n; ++j) {
        lu[i * n + j] -= lik * lu[k * n + j];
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
  std::vector<Real> y(n, 0.0);
  for (Index i = 0; i < n; ++i) y[i] = b[piv[i]];
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < i; ++j) y[i] -= lu[i * n + j] * y[j];
  }
  x.assign(n, 0.0);
  for (Index i = n - 1; i >= 0; --i) {
    Real sum = y[i];
    for (Index j = i + 1; j < n; ++j) sum -= lu[i * n + j] * x[j];
    const Real diag = lu[i * n + i];
    x[i] = (std::abs(diag) > 1e-30) ? (sum / diag) : 0.0;
  }
}

}  // namespace

template <typename Scalar>
AnisotropicAMG<Scalar>::AnisotropicAMG(const CSRMatrix<Scalar>& A, const AMGOptions& opts)
    : opts_(opts) {
  HostCSR<Scalar> cur_h = copy_to_host(A);

  for (int lvl = 0; lvl < opts_.max_levels; ++lvl) {
    Level L;
    L.A = (lvl == 0) ? A : copy_to_device(cur_h);
    L.res = View1D<Scalar>("amg_res", L.A.num_rows);
    L.rhs = View1D<Scalar>("amg_rhs", L.A.num_rows);
    L.sol = View1D<Scalar>("amg_sol", L.A.num_rows);

    const bool is_coarsest =
        (cur_h.rows <= opts_.max_coarse_size) || (lvl == opts_.max_levels - 1);

    if (is_coarsest) {
      const Index n = cur_h.rows;
      L.coarse_lu.assign(static_cast<size_t>(n) * n, 0.0);
      for (Index i = 0; i < n; ++i) {
        for (Offset k = cur_h.rp[i]; k < cur_h.rp[i + 1]; ++k) {
          L.coarse_lu[static_cast<size_t>(i) * n + cur_h.ci[k]] =
              static_cast<Real>(cur_h.val[k]);
        }
      }
      factorize_dense_lu(n, L.coarse_lu, L.coarse_piv);
      levels_.push_back(std::move(L));
      break;
    }

    // Step 1: First pairwise strength-filtered aggregation pass.
    auto [agg1, n_agg1, avg_deg1] = pairwise_strong_aggregation(cur_h, opts_.strength_threshold);
    if (n_agg1 >= static_cast<Index>(0.85 * cur_h.rows)) {
      // Fallback: coarsening stalled; terminate hierarchy here with direct solve if small,
      // otherwise smoother-only bottom level.
      if (cur_h.rows <= 512) {
        const Index n = cur_h.rows;
        L.coarse_lu.assign(static_cast<size_t>(n) * n, 0.0);
        for (Index i = 0; i < n; ++i) {
          for (Offset k = cur_h.rp[i]; k < cur_h.rp[i + 1]; ++k) {
            L.coarse_lu[static_cast<size_t>(i) * n + cur_h.ci[k]] =
                static_cast<Real>(cur_h.val[k]);
          }
        }
        factorize_dense_lu(n, L.coarse_lu, L.coarse_piv);
      } else {
        L.smoother = std::make_unique<ChebyshevSmoother<Scalar>>(L.A, opts_.smoother_degree + 2);
      }
      levels_.push_back(std::move(L));
      break;
    }

    HostCSR<Scalar> P0 = build_tentative_prolongation<Scalar>(agg1, n_agg1);
    HostCSR<Scalar> P_h;

    // In 1D anisotropic thin-wall BLM stacks (avg_strong_deg <= 2.6), single-pairwise 2x
    // semi-coarsening lets 1-step smoothed prolongation construct exact linear hat functions.
    // Once wall layers collapse to isotropic 2D/3D (avg_strong_deg > 2.6), double-pairwise
    // keeps operator complexity compact.
    const bool do_second_pass =
        opts_.double_pairwise && (avg_deg1 > 2.6) && (n_agg1 > opts_.max_coarse_size);
    if (do_second_pass) {
      HostCSR<Scalar> R0 = transpose_csr(P0);
      HostCSR<Scalar> A1 = spgemm_csr(R0, spgemm_csr(cur_h, P0));
      auto [agg2, n_agg2, avg_deg2] = pairwise_strong_aggregation(A1, opts_.strength_threshold);
      (void)avg_deg2;
      if (n_agg2 < static_cast<Index>(0.85 * n_agg1)) {
        std::vector<Index> agg_combined(cur_h.rows);
        for (Index i = 0; i < cur_h.rows; ++i) agg_combined[i] = agg2[agg1[i]];
        P0 = build_tentative_prolongation<Scalar>(agg_combined, n_agg2);
      }
    }

    if (opts_.smooth_prolongation) {
      P_h = smooth_prolongation_matrix(cur_h, P0, opts_.strength_threshold, opts_.prolong_omega);
    } else {
      P_h = std::move(P0);
    }

    HostCSR<Scalar> R_h = transpose_csr(P_h);
    HostCSR<Scalar> Ac_h = spgemm_csr(R_h, spgemm_csr(cur_h, P_h));

    L.P = copy_to_device(P_h);
    L.R = copy_to_device(R_h);
    L.smoother = std::make_unique<ChebyshevSmoother<Scalar>>(L.A, opts_.smoother_degree);
    levels_.push_back(std::move(L));

    cur_h = std::move(Ac_h);
  }
}

template <typename Scalar>
Real AnisotropicAMG<Scalar>::operator_complexity() const {
  if (levels_.empty() || levels_[0].A.nnz == 0) return 1.0;
  Offset total = 0;
  for (const auto& L : levels_) total += L.A.nnz;
  return static_cast<Real>(total) / static_cast<Real>(levels_[0].A.nnz);
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::solve_coarsest(
    const Level& lvl, const View1D<Scalar>& b, View1D<Scalar>& x) const {
  if (!lvl.coarse_lu.empty()) {
    const Index n = lvl.A.num_rows;
    auto b_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, b);
    std::vector<Real> b_vec(n), x_vec(n);
    for (Index i = 0; i < n; ++i) b_vec[i] = static_cast<Real>(b_h(i));
    solve_dense_lu(n, lvl.coarse_lu, lvl.coarse_piv, b_vec, x_vec);
    auto x_h = Kokkos::create_mirror_view(x);
    for (Index i = 0; i < n; ++i) x_h(i) = static_cast<Scalar>(x_vec[i]);
    Kokkos::deep_copy(x, x_h);
  } else if (lvl.smoother) {
    lvl.smoother->smooth(b, x, true);
  } else {
    fill(x, Scalar(0));
  }
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::v_cycle(
    int lvl, const View1D<Scalar>& b, View1D<Scalar>& x, bool zero_init) const {
  const Level& L = levels_[lvl];
  if (lvl == static_cast<int>(levels_.size()) - 1) {
    solve_coarsest(L, b, x);
    return;
  }

  // 1. Pre-smoothing
  L.smoother->smooth(b, x, zero_init);

  // 2. Residual r = b - A * x
  L.A.residual(x, b, L.res);

  // 3. Restriction b_c = R * r
  const Level& Lc = levels_[lvl + 1];
  L.R.spmv(L.res, Lc.rhs);

  // 4. Coarse grid solve (recursive V-cycle)
  v_cycle(lvl + 1, Lc.rhs, Lc.sol, true);

  // 5. Prolongation & correction: x += P * e_c
  L.P.spmv(Lc.sol, L.res);
  axpy(Scalar(1), L.res, x);

  // 6. Post-smoothing
  L.smoother->smooth(b, x, false);
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::apply(const View1D<Scalar>& r, View1D<Scalar>& z) const {
  v_cycle(0, r, z, true);
}

// Explicit template instantiations for FP64 and FP32.
template class AnisotropicAMG<Real>;
template class AnisotropicAMG<Real32>;

// --- Mixed-Precision AMG Wrapper ---
MixedPrecisionAMG::MixedPrecisionAMG(const CSRMatrix<Real>& A_fp64, const AMGOptions& opts) {
  CSRMatrix<Real32> A_fp32 = A_fp64.cast<Real32>();
  amg_fp32_ = std::make_unique<AnisotropicAMG<Real32>>(A_fp32, opts);
  r32_ = View1D<Real32>("mp_amg_r32", A_fp64.num_rows);
  z32_ = View1D<Real32>("mp_amg_z32", A_fp64.num_rows);
}

void MixedPrecisionAMG::apply(const View1D<Real>& r, View1D<Real>& z) const {
  cast_vector(r, r32_);
  amg_fp32_->apply(r32_, z32_);
  cast_vector(z32_, z);
}

}  // namespace openmold::linalg
