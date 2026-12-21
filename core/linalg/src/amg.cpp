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

// Direct O(nnz) Galerkin contraction A_c = P_0^T A P_0 for boolean piecewise-constant
// prolongation P_0 (exact, avoids triple SpGEMM fill-in and memory overhead).
template <typename Scalar>
HostCSR<Scalar> fast_aggregate_galerkin(
    const HostCSR<Scalar>& A, const std::vector<Index>& agg, Index num_agg) {
  std::vector<Offset> a_rp(static_cast<size_t>(num_agg) + 1, 0);
  for (Index i = 0; i < A.rows; ++i) a_rp[static_cast<size_t>(agg[static_cast<size_t>(i)]) + 1]++;
  for (Index a = 0; a < num_agg; ++a) a_rp[static_cast<size_t>(a) + 1] += a_rp[static_cast<size_t>(a)];

  std::vector<Index> a_nodes(static_cast<size_t>(A.rows));
  std::vector<Offset> cur = a_rp;
  for (Index i = 0; i < A.rows; ++i) {
    a_nodes[static_cast<size_t>(cur[static_cast<size_t>(agg[static_cast<size_t>(i)])]++)] = i;
  }

  HostCSR<Scalar> Ac;
  Ac.rows = num_agg;
  Ac.cols = num_agg;
  Ac.rp.assign(static_cast<size_t>(num_agg) + 1, 0);
  Ac.ci.reserve(A.ci.size() / 2 + static_cast<size_t>(num_agg));
  Ac.val.reserve(A.val.size() / 2 + static_cast<size_t>(num_agg));

  std::vector<Index> marker(static_cast<size_t>(num_agg), -1);
  std::vector<Scalar> accum(static_cast<size_t>(num_agg), Scalar(0));
  std::vector<Index> cols;
  cols.reserve(32);

  for (Index a = 0; a < num_agg; ++a) {
    cols.clear();
    for (Offset p = a_rp[static_cast<size_t>(a)]; p < a_rp[static_cast<size_t>(a) + 1]; ++p) {
      const Index i = a_nodes[static_cast<size_t>(p)];
      for (Offset k = A.rp[static_cast<size_t>(i)]; k < A.rp[static_cast<size_t>(i) + 1]; ++k) {
        const Index b = agg[static_cast<size_t>(A.ci[static_cast<size_t>(k)])];
        const Scalar v = A.val[static_cast<size_t>(k)];
        if (marker[static_cast<size_t>(b)] != a) {
          marker[static_cast<size_t>(b)] = a;
          accum[static_cast<size_t>(b)] = v;
          cols.push_back(b);
        } else {
          accum[static_cast<size_t>(b)] += v;
        }
      }
    }
    std::sort(cols.begin(), cols.end());
    for (Index b : cols) {
      const Scalar ab = accum[static_cast<size_t>(b)];
      if (b == a || std::abs(ab) > Scalar(0)) {
        Ac.ci.push_back(b);
        Ac.val.push_back(ab);
      }
    }
    Ac.rp[static_cast<size_t>(a) + 1] = static_cast<Offset>(Ac.ci.size());
  }
  return Ac;
}

template <typename Scalar>
bool detect_symmetry(const HostCSR<Scalar>& A) {
  if (A.rows != A.cols) return false;
  const Real tol = (sizeof(Scalar) == 4) ? 1e-4 : 1e-10;
  for (Index i = 0; i < A.rows; ++i) {
    for (Offset k = A.rp[static_cast<size_t>(i)]; k < A.rp[static_cast<size_t>(i) + 1]; ++k) {
      const Index j = A.ci[static_cast<size_t>(k)];
      if (j <= i) continue;
      const Real aij = static_cast<Real>(A.val[static_cast<size_t>(k)]);
      Real aji = 0.0;
      for (Offset kj = A.rp[static_cast<size_t>(j)]; kj < A.rp[static_cast<size_t>(j) + 1]; ++kj) {
        if (A.ci[static_cast<size_t>(kj)] == i) {
          aji = static_cast<Real>(A.val[static_cast<size_t>(kj)]);
          break;
        }
      }
      if (std::abs(aij - aji) > tol * (std::abs(aij) + std::abs(aji) + 1e-300)) {
        return false;
      }
    }
  }
  return true;
}

template <typename Scalar>
bool check_coarse_diagonals_valid(const HostCSR<Scalar>& A, bool require_positive) {
  for (Index i = 0; i < A.rows; ++i) {
    bool found = false;
    Real d = 0.0;
    for (Offset k = A.rp[static_cast<size_t>(i)]; k < A.rp[static_cast<size_t>(i) + 1]; ++k) {
      if (A.ci[static_cast<size_t>(k)] == i) {
        d = static_cast<Real>(A.val[static_cast<size_t>(k)]);
        found = true;
        break;
      }
    }
    if (!found || !std::isfinite(d)) return false;
    if (require_positive && d <= 0.0) return false;
    if (!require_positive && std::abs(d) <= 1e-300) return false;
  }
  return true;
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
    if (std::abs(diag) < 1e-300) continue;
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
    x[i] = (std::abs(diag) > 1e-300) ? (sum / diag) : 0.0;
  }
}

template <typename Scalar>
void build_dense_lu_from_host(
    const HostCSR<Scalar>& cur_h, std::vector<Real>& coarse_lu, std::vector<Index>& coarse_piv) {
  const Index n = cur_h.rows;
  coarse_lu.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
  for (Index i = 0; i < n; ++i) {
    for (Offset k = cur_h.rp[static_cast<size_t>(i)]; k < cur_h.rp[static_cast<size_t>(i) + 1];
         ++k) {
      coarse_lu[static_cast<size_t>(i) * static_cast<size_t>(n) +
                static_cast<size_t>(cur_h.ci[static_cast<size_t>(k)])] =
          static_cast<Real>(cur_h.val[static_cast<size_t>(k)]);
    }
  }
  factorize_dense_lu(n, coarse_lu, coarse_piv);
}

}  // namespace

template <typename Scalar>
AnisotropicAMG<Scalar>::AnisotropicAMG(const CSRMatrix<Scalar>& A, const AMGOptions& opts)
    : opts_(opts) {
  build_hierarchy(A);
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::init_smoother(Level& lvl, int degree) {
  if (opts_.use_lottes_chebyshev) {
    lvl.lottes_smoother = std::make_unique<LottesChebyshevSmoother<Scalar>>(lvl.A, degree, true);
    lvl.cheb_smoother.reset();
  } else {
    lvl.cheb_smoother = std::make_unique<ChebyshevSmoother<Scalar>>(lvl.A, degree);
    lvl.lottes_smoother.reset();
  }
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::refresh_smoother(Level& lvl, int degree) {
  if (opts_.use_lottes_chebyshev && lvl.lottes_smoother) {
    lvl.lottes_smoother->update_values(lvl.A);
  } else {
    init_smoother(lvl, degree);
  }
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::run_smoother(
    const Level& lvl, const View1D<Scalar>& b, View1D<Scalar>& x, bool zero_init) const {
  if (lvl.lottes_smoother) {
    lvl.lottes_smoother->smooth(b, x, zero_init);
  } else if (lvl.cheb_smoother) {
    lvl.cheb_smoother->smooth(b, x, zero_init);
  }
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::build_hierarchy(const CSRMatrix<Scalar>& A) {
  levels_.clear();
  HostCSR<Scalar> cur_h = copy_to_host(A);
  is_symmetric_ = detect_symmetry(cur_h);

  // Record finest-level reference metadata for update_values() automatic rebuild fallback guard.
  finest_rp_ = cur_h.rp;
  finest_ci_ = cur_h.ci;
  finest_diag_ref_.assign(static_cast<size_t>(cur_h.rows), 0.0);
  finest_strongest_col_.assign(static_cast<size_t>(cur_h.rows), -1);
  Real frob_sq = 0.0;
  for (Index i = 0; i < cur_h.rows; ++i) {
    Real max_neg = 0.0;
    Index best_col = -1;
    for (Offset k = cur_h.rp[static_cast<size_t>(i)]; k < cur_h.rp[static_cast<size_t>(i) + 1];
         ++k) {
      const Index j = cur_h.ci[static_cast<size_t>(k)];
      const Real v = static_cast<Real>(cur_h.val[static_cast<size_t>(k)]);
      frob_sq += v * v;
      if (j == i) {
        finest_diag_ref_[static_cast<size_t>(i)] = v;
      } else {
        const Real w = -v;
        if (w > max_neg) {
          max_neg = w;
          best_col = j;
        }
      }
    }
    finest_strongest_col_[static_cast<size_t>(i)] = best_col;
  }
  finest_frob_ref_ = std::sqrt(frob_sq);

  for (int lvl = 0; lvl < opts_.max_levels; ++lvl) {
    Level L;
    L.A = (lvl == 0) ? A : copy_to_device(cur_h);
    const Index n = L.A.num_rows;
    L.res = View1D<Scalar>("amg_res", n);
    L.rhs = View1D<Scalar>("amg_rhs", n);
    L.sol = View1D<Scalar>("amg_sol", n);
    if (lvl > 0 && opts_.cycle_type == CycleType::KCycle) {
      L.kc_c1 = View1D<Scalar>("amg_kc_c1", n);
      L.kc_v1 = View1D<Scalar>("amg_kc_v1", n);
      L.kc_r1 = View1D<Scalar>("amg_kc_r1", n);
      L.kc_d1 = View1D<Scalar>("amg_kc_d1", n);
      L.kc_w1 = View1D<Scalar>("amg_kc_w1", n);
    }

    const bool is_coarsest =
        (cur_h.rows <= opts_.max_coarse_size) || (lvl == opts_.max_levels - 1);

    if (is_coarsest) {
      build_dense_lu_from_host(cur_h, L.coarse_lu, L.coarse_piv);
      levels_.push_back(std::move(L));
      break;
    }

    // Step 1: First pairwise strength-filtered aggregation pass.
    auto [agg1, n_agg1, avg_deg1] = pairwise_strong_aggregation(cur_h, opts_.strength_threshold);
    if (n_agg1 >= static_cast<Index>(0.85 * cur_h.rows)) {
      // Fallback: coarsening stalled; terminate hierarchy here with direct solve if small,
      // otherwise smoother-only bottom level.
      if (cur_h.rows <= 512) {
        build_dense_lu_from_host(cur_h, L.coarse_lu, L.coarse_piv);
      } else {
        init_smoother(L, opts_.smoother_degree + 2);
      }
      levels_.push_back(std::move(L));
      break;
    }

    std::vector<Index> final_agg = agg1;
    Index final_n_agg = n_agg1;

    // In 1D anisotropic thin-wall BLM stacks (avg_strong_deg <= 2.6), single-pairwise 2x
    // semi-coarsening lets 1-step smoothed prolongation construct exact linear hat functions.
    // Once wall layers collapse to isotropic 2D/3D (avg_strong_deg > 2.6), double-pairwise
    // keeps operator complexity compact.
    const bool do_second_pass =
        opts_.double_pairwise && (avg_deg1 > 2.6) && (n_agg1 > opts_.max_coarse_size);
    if (do_second_pass) {
      HostCSR<Scalar> A1 = fast_aggregate_galerkin(cur_h, agg1, n_agg1);
      auto [agg2, n_agg2, avg_deg2] = pairwise_strong_aggregation(A1, opts_.strength_threshold);
      (void)avg_deg2;
      if (n_agg2 < static_cast<Index>(0.85 * n_agg1)) {
        final_agg.resize(static_cast<size_t>(cur_h.rows));
        for (Index i = 0; i < cur_h.rows; ++i) {
          final_agg[static_cast<size_t>(i)] = agg2[static_cast<size_t>(agg1[static_cast<size_t>(i)])];
        }
        final_n_agg = n_agg2;
      }
    }

    L.agg = final_agg;
    L.num_agg = final_n_agg;
    HostCSR<Scalar> P0 = build_tentative_prolongation<Scalar>(final_agg, final_n_agg);
    HostCSR<Scalar> Ac_h;

    if (opts_.smooth_prolongation) {
      HostCSR<Scalar> P_h =
          smooth_prolongation_matrix(cur_h, P0, opts_.strength_threshold, opts_.prolong_omega);
      HostCSR<Scalar> R_h = transpose_csr(P_h);
      Ac_h = spgemm_csr(R_h, spgemm_csr(cur_h, P_h));
      L.P = copy_to_device(P_h);
      L.R = copy_to_device(R_h);
      // Cache host transfer operators for O(nnz) Two-Tier update_values().
      L.P_h = {P_h.rows, P_h.cols, std::move(P_h.rp), std::move(P_h.ci), std::move(P_h.val)};
      L.R_h = {R_h.rows, R_h.cols, std::move(R_h.rp), std::move(R_h.ci), std::move(R_h.val)};
    } else {
      // Notay AGMG: direct O(nnz) aggregate contraction avoids triple SpGEMM completely!
      Ac_h = fast_aggregate_galerkin(cur_h, final_agg, final_n_agg);
      HostCSR<Scalar> R_h = transpose_csr(P0);
      L.P = copy_to_device(P0);
      L.R = copy_to_device(R_h);
    }

    init_smoother(L, opts_.smoother_degree);
    levels_.push_back(std::move(L));

    cur_h = std::move(Ac_h);
  }
  num_full_builds_++;
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::rebuild(const CSRMatrix<Scalar>& A_new) {
  build_hierarchy(A_new);
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::update_values(const CSRMatrix<Scalar>& A_new) {
  if (levels_.empty() || A_new.num_rows != levels_[0].A.num_rows ||
      A_new.num_cols != levels_[0].A.num_cols || A_new.nnz != levels_[0].A.nnz) {
    build_hierarchy(A_new);
    return;
  }

  HostCSR<Scalar> cur_h = copy_to_host(A_new);

  // Guard 1: exact sparsity pattern check.
  if (cur_h.rp != finest_rp_ || cur_h.ci != finest_ci_) {
    build_hierarchy(A_new);
    return;
  }

  // Guard 2: symmetry regime preservation.
  if (detect_symmetry(cur_h) != is_symmetric_) {
    build_hierarchy(A_new);
    return;
  }

  // Guard 3 (Theorem G.2): operator norm, diagonal sign/drift, and strong-edge shift guard.
  Real frob_sq = 0.0;
  for (const Scalar v : cur_h.val) {
    const Real vr = static_cast<Real>(v);
    frob_sq += vr * vr;
  }
  const Real frob_new = std::sqrt(frob_sq);
  if (!std::isfinite(frob_new) || frob_new <= 1e-300 || finest_frob_ref_ <= 1e-300) {
    build_hierarchy(A_new);
    return;
  }
  const Real global_ratio = frob_new / finest_frob_ref_;

  Index diag_drift_rows = 0;
  Index strong_flip_rows = 0;
  for (Index i = 0; i < cur_h.rows; ++i) {
    Real d_new = 0.0;
    Real max_neg = 0.0;
    Real w_old_strong = 0.0;
    const Index old_col = finest_strongest_col_[static_cast<size_t>(i)];

    for (Offset k = cur_h.rp[static_cast<size_t>(i)]; k < cur_h.rp[static_cast<size_t>(i) + 1];
         ++k) {
      const Index j = cur_h.ci[static_cast<size_t>(k)];
      const Real v = static_cast<Real>(cur_h.val[static_cast<size_t>(k)]);
      if (j == i) {
        d_new = v;
      } else {
        const Real w = -v;
        if (w > max_neg) max_neg = w;
        if (j == old_col) w_old_strong = w;
      }
    }

    if (!std::isfinite(d_new)) {
      build_hierarchy(A_new);
      return;
    }
    const Real d_ref = finest_diag_ref_[static_cast<size_t>(i)];
    if (std::abs(d_ref) > 1e-300) {
      if (d_new * d_ref <= 0.0) {
        build_hierarchy(A_new);
        return;
      }
      const Real rel_r = (std::abs(d_new) / std::abs(d_ref)) / global_ratio;
      if (rel_r > 10.0 || rel_r < 0.1) {
        diag_drift_rows++;
      }
    }
    if (old_col >= 0 && max_neg > 0.0) {
      if (w_old_strong < opts_.strength_threshold * max_neg) {
        strong_flip_rows++;
      }
    }
  }

  const Index drift_limit = std::max<Index>(1, static_cast<Index>(0.25 * cur_h.rows));
  if (diag_drift_rows > drift_limit || strong_flip_rows > drift_limit) {
    build_hierarchy(A_new);
    return;
  }

  // Tier-2 Fast Numeric Refresh: recompute only Galerkin coarse values, coarsest LU,
  // and Lottes smoother bounds while reusing existing aggregates / P / R!
  const int n_lvls = static_cast<int>(levels_.size());
  std::vector<HostCSR<Scalar>> coarse_ops(static_cast<size_t>(n_lvls));
  coarse_ops[0] = std::move(cur_h);

  for (int lvl = 0; lvl < n_lvls - 1; ++lvl) {
    const Level& L = levels_[static_cast<size_t>(lvl)];
    if (!opts_.smooth_prolongation) {
      coarse_ops[static_cast<size_t>(lvl) + 1] =
          fast_aggregate_galerkin(coarse_ops[static_cast<size_t>(lvl)], L.agg, L.num_agg);
    } else {
      HostCSR<Scalar> P_h{L.P_h.rows, L.P_h.cols, L.P_h.rp, L.P_h.ci, L.P_h.val};
      HostCSR<Scalar> R_h{L.R_h.rows, L.R_h.cols, L.R_h.rp, L.R_h.ci, L.R_h.val};
      coarse_ops[static_cast<size_t>(lvl) + 1] =
          spgemm_csr(R_h, spgemm_csr(coarse_ops[static_cast<size_t>(lvl)], P_h));
    }
    if (!check_coarse_diagonals_valid(coarse_ops[static_cast<size_t>(lvl) + 1], is_symmetric_)) {
      build_hierarchy(A_new);
      return;
    }
  }

  for (int lvl = 0; lvl < n_lvls; ++lvl) {
    Level& L = levels_[static_cast<size_t>(lvl)];
    L.A = (lvl == 0) ? A_new : copy_to_device(coarse_ops[static_cast<size_t>(lvl)]);
    if (lvl == n_lvls - 1) {
      if (!L.coarse_lu.empty()) {
        build_dense_lu_from_host(coarse_ops[static_cast<size_t>(lvl)], L.coarse_lu, L.coarse_piv);
      } else {
        refresh_smoother(L, opts_.smoother_degree + 2);
      }
    } else {
      refresh_smoother(L, opts_.smoother_degree);
    }
  }
  num_value_updates_++;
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
  } else if (lvl.lottes_smoother || lvl.cheb_smoother) {
    run_smoother(lvl, b, x, true);
  } else {
    fill(x, Scalar(0));
  }
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::kcycle_coarse_solve(
    int lvl, const View1D<Scalar>& bc, View1D<Scalar>& xc) const {
  const Level& L = levels_[static_cast<size_t>(lvl)];
  if (lvl == static_cast<int>(levels_.size()) - 1) {
    solve_coarsest(L, bc, xc);
    return;
  }

  // Step 1: First coarse multigrid solve c1 = B_lvl(bc), v1 = A_lvl * c1.
  cycle(lvl, bc, L.kc_c1, true);
  L.A.spmv(L.kc_c1, L.kc_v1);

  // Notay Algorithm 3.2: FCG(2) for symmetric SPD matrices, GCR(2) for non-symmetric matrices.
  const Real rho1 =
      is_symmetric_ ? dot_product(L.kc_c1, L.kc_v1) : dot_product(L.kc_v1, L.kc_v1);
  const Real alpha1 =
      is_symmetric_ ? dot_product(L.kc_c1, bc) : dot_product(L.kc_v1, bc);
  if (rho1 <= 0.0 || !std::isfinite(rho1)) {
    copy(L.kc_c1, xc);
    return;
  }
  const Real coeff1 = alpha1 / rho1;

  // Residual after 1st step: r1 = bc - coeff1 * v1.
  waxpby(Scalar(1), bc, static_cast<Scalar>(-coeff1), L.kc_v1, L.kc_r1);
  const Real nrm_b = l2_norm(bc);
  const Real nrm_r1 = l2_norm(L.kc_r1);

  auto c1_v = L.kc_c1;
  const Scalar c1_s = static_cast<Scalar>(coeff1);
  if (nrm_r1 <= opts_.kcycle_tol * nrm_b) {
    // Early exit (Theorem D): 1st coarse solve already reduced residual by >= 4x.
    Kokkos::parallel_for(
        "amg::kcycle_exit1",
        L.A.num_rows,
        KOKKOS_LAMBDA(const Index i) { xc(i) = c1_s * c1_v(i); });
    return;
  }

  // Step 2: Second coarse multigrid solve d1 = B_lvl(r1), w1 = A_lvl * d1.
  cycle(lvl, L.kc_r1, L.kc_d1, true);
  L.A.spmv(L.kc_d1, L.kc_w1);

  const Real gamma =
      is_symmetric_ ? dot_product(L.kc_d1, L.kc_v1) : dot_product(L.kc_w1, L.kc_v1);
  const Real beta =
      is_symmetric_ ? dot_product(L.kc_d1, L.kc_w1) : dot_product(L.kc_w1, L.kc_w1);
  const Real alpha2 =
      is_symmetric_ ? dot_product(L.kc_d1, L.kc_r1) : dot_product(L.kc_w1, L.kc_r1);
  const Real rho2 = beta - (gamma * gamma) / rho1;
  if (rho2 <= 1e-30 * std::max(beta, 1e-300) || !std::isfinite(rho2)) {
    Kokkos::parallel_for(
        "amg::kcycle_fallback",
        L.A.num_rows,
        KOKKOS_LAMBDA(const Index i) { xc(i) = c1_s * c1_v(i); });
    return;
  }

  const Scalar w_c1 = static_cast<Scalar>(coeff1 - (gamma * alpha2) / (rho1 * rho2));
  const Scalar w_d1 = static_cast<Scalar>(alpha2 / rho2);
  waxpby(w_c1, L.kc_c1, w_d1, L.kc_d1, xc);
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::cycle(
    int lvl, const View1D<Scalar>& b, View1D<Scalar>& x, bool zero_init) const {
  const Level& L = levels_[static_cast<size_t>(lvl)];
  if (lvl == static_cast<int>(levels_.size()) - 1) {
    solve_coarsest(L, b, x);
    return;
  }

  // 1. Pre-smoothing
  run_smoother(L, b, x, zero_init);

  // 2. Residual r = b - A * x
  L.A.residual(x, b, L.res);

  // 3. Restriction b_c = R * r
  const Level& Lc = levels_[static_cast<size_t>(lvl) + 1];
  L.R.spmv(L.res, Lc.rhs);

  // 4. Coarse grid solve (Notay K-cycle on intermediate coarse levels, or V-cycle)
  if (opts_.cycle_type == CycleType::KCycle &&
      (lvl + 1 < static_cast<int>(levels_.size()) - 1)) {
    kcycle_coarse_solve(lvl + 1, Lc.rhs, Lc.sol);
  } else {
    cycle(lvl + 1, Lc.rhs, Lc.sol, true);
  }

  // 5. Prolongation & correction: x += P * e_c
  L.P.spmv(Lc.sol, L.res);
  axpy(Scalar(1), L.res, x);

  // 6. Post-smoothing
  run_smoother(L, b, x, false);
}

template <typename Scalar>
void AnisotropicAMG<Scalar>::apply(const View1D<Scalar>& r, View1D<Scalar>& z) const {
  cycle(0, r, z, true);
}

// Explicit template instantiations for FP64 and FP32.
template class AnisotropicAMG<Real>;
template class AnisotropicAMG<Real32>;

// --- Mixed-Precision AMG Wrapper (Nullspace-Preserving Max-Entry Scaling) ---
CSRMatrix<Real32> MixedPrecisionAMG::scale_and_cast_fp32(
    const CSRMatrix<Real>& A_fp64, Real& out_scale) {
  auto v64 = A_fp64.values;
  Real max_entry = 0.0;
  Kokkos::parallel_reduce(
      "mp_amg::max_entry",
      v64.extent(0),
      KOKKOS_LAMBDA(const Offset k, Real& lmax) {
        const Real a = Kokkos::abs(v64(k));
        if (a > lmax) lmax = a;
      },
      Kokkos::Max<Real>(max_entry));

  out_scale = (max_entry > 1e-300 && std::isfinite(max_entry)) ? max_entry : 1.0;
  const Real inv_scale = 1.0 / out_scale;

  CSRMatrix<Real32> A32;
  A32.num_rows = A_fp64.num_rows;
  A32.num_cols = A_fp64.num_cols;
  A32.nnz = A_fp64.nnz;
  A32.row_ptr = View1D<Offset>("mp_amg_rp", A_fp64.row_ptr.extent(0));
  A32.col_idx = View1D<Index>("mp_amg_ci", A_fp64.col_idx.extent(0));
  A32.values = View1D<Real32>("mp_amg_val", A_fp64.values.extent(0));
  Kokkos::deep_copy(A32.row_ptr, A_fp64.row_ptr);
  Kokkos::deep_copy(A32.col_idx, A_fp64.col_idx);

  auto v32 = A32.values;
  Kokkos::parallel_for(
      "mp_amg::scale_cast",
      v64.extent(0),
      KOKKOS_LAMBDA(const Offset k) { v32(k) = static_cast<Real32>(inv_scale * v64(k)); });
  A32.extract_diagonal();
  return A32;
}

MixedPrecisionAMG::MixedPrecisionAMG(const CSRMatrix<Real>& A_fp64, const AMGOptions& opts) {
  CSRMatrix<Real32> A_fp32 = scale_and_cast_fp32(A_fp64, scale_);
  amg_fp32_ = std::make_unique<AnisotropicAMG<Real32>>(A_fp32, opts);
  r32_ = View1D<Real32>("mp_amg_r32", A_fp64.num_rows);
  z32_ = View1D<Real32>("mp_amg_z32", A_fp64.num_rows);
}

void MixedPrecisionAMG::update_values(const CSRMatrix<Real>& A_fp64_new) {
  CSRMatrix<Real32> A_fp32 = scale_and_cast_fp32(A_fp64_new, scale_);
  if (r32_.extent(0) != static_cast<size_t>(A_fp64_new.num_rows)) {
    r32_ = View1D<Real32>("mp_amg_r32", A_fp64_new.num_rows);
    z32_ = View1D<Real32>("mp_amg_z32", A_fp64_new.num_rows);
  }
  amg_fp32_->update_values(A_fp32);
}

void MixedPrecisionAMG::apply(const View1D<Real>& r, View1D<Real>& z) const {
  const Index n = static_cast<Index>(r.extent(0));
  if (n == 0) return;

  // Normalize RHS in FP64 into [-1, 1] before casting to FP32 so neither extreme matrix
  // scales (e.g. 1e40) nor tiny FGMRES/Krylov residual vectors ever underflow/overflow FP32.
  Real r_max = 0.0;
  Kokkos::parallel_reduce(
      "mp_amg::r_max",
      n,
      KOKKOS_LAMBDA(const Index i, Real& lmax) {
        const Real a = Kokkos::abs(r(i));
        if (a > lmax) lmax = a;
      },
      Kokkos::Max<Real>(r_max));

  if (r_max <= 0.0 || !std::isfinite(r_max)) {
    fill(z, Real(0));
    return;
  }

  const Real inv_rmax = 1.0 / r_max;
  auto r32 = r32_;
  Kokkos::parallel_for(
      "mp_amg::pre_scale",
      n,
      KOKKOS_LAMBDA(const Index i) { r32(i) = static_cast<Real32>(inv_rmax * r(i)); });

  amg_fp32_->apply(r32_, z32_);

  const Real post_scale = r_max / scale_;
  auto z32 = z32_;
  Kokkos::parallel_for(
      "mp_amg::post_scale",
      n,
      KOKKOS_LAMBDA(const Index i) { z(i) = post_scale * static_cast<Real>(z32(i)); });
}

}  // namespace openmold::linalg
