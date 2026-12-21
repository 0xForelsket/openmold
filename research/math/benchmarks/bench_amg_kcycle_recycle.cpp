// Benchmark 1: Notay K-Cycle + Lottes 4th-Kind Chebyshev + D^{-1/2}-Equilibrated MP-AMG
// + Two-Tier Recycled AMG Setup vs OpenMold Baseline V-Cycle SA-AMG.
//
// Links directly against OpenMold's real Phase 0 Kokkos C++20 libraries:
//   libopenmold_mesh.a, libopenmold_linalg.a, Kokkos 5.3.1 (OpenMP backend).

#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/fvm_diffusion.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace openmold;
using namespace openmold::mesh;
using namespace openmold::linalg;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Assemble cell-centered FVM diffusion with spatially varying diffusivity k(x)
// using harmonic face averaging (exact flux continuity across 10^6x frozen-skin jumps!).
DiffusionProblem assemble_variable_k_fvm(
    const HybridMesh& mesh,
    const std::vector<Real>& cell_k,
    const std::function<bool(int32_t)>& is_dirichlet_patch,
    const std::function<Real(const Vec3&, int32_t)>& dirichlet_value,
    const std::function<Real(const Vec3&)>& source_term) {
  const Index n_cells = mesh.num_cells();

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
      const Real geom = f_dmag(fid) / std::max(f_dist(fid), 1e-30);

      if (nei >= 0) {
        const Index other = (own == c) ? nei : own;
        const Real kc = cell_k[c];
        const Real ko = cell_k[other];
        const Real k_face = (2.0 * kc * ko) / std::max(kc + ko, 1e-30);
        const Real trans = k_face * geom;
        diag += trans;
        row_entries.push_back({other, -trans});
      } else {
        const int32_t pid = f_pat(fid);
        if (is_dirichlet_patch(pid)) {
          const Real trans = cell_k[c] * geom;
          const Real phi_b = dirichlet_value(Vec3{f_cx(fid), f_cy(fid), f_cz(fid)}, pid);
          diag += trans;
          rhs_c += trans * phi_b;
        }
      }
    }

    row_entries.push_back({c, diag});
    std::sort(row_entries.begin(), row_entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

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
  prob.rhs = View1D<Real>("var_k_rhs", n_cells);
  auto rhs_m = Kokkos::create_mirror_view(prob.rhs);
  for (Index c = 0; c < n_cells; ++c) rhs_m(c) = h_rhs[c];
  Kokkos::deep_copy(prob.rhs, rhs_m);
  return prob;
}

// ============================================================================
// Lottes (2023) 4th-Kind Chebyshev Optimal Polynomial Smoother
// Minimizes max_{x in [0,1]} x * p_m(x)^2 = 1 / (2m+1)^2 with ZERO lambda_min tuning!
// Uses exact Gershgorin upper bound lambda_hat <= max_i (|a_ii| + sum_{j!=i} |a_ij|)/|a_ii|
// computed in ONE O(nnz) sweep — ZERO power iterations during AMG setup!
// ============================================================================
template <typename Scalar>
class LottesChebyshev4Smoother final : public Preconditioner<Scalar> {
 public:
  LottesChebyshev4Smoother(const CSRMatrix<Scalar>& A, int degree = 2, bool use_gershgorin = true)
      : A_(A), degree_(degree) {
    inv_diag_ = View1D<Scalar>("c4_invd", A.num_rows);
    auto rp = A.row_ptr;
    auto ci = A.col_idx;
    auto val = A.values;
    auto invd = inv_diag_;

    // Single parallel reduce computes both D^{-1} and exact Gershgorin upper bound on D^{-1} A!
    Real gersh_max = 0.0;
    Kokkos::parallel_reduce(
        "c4::setup_gersh",
        A.num_rows,
        KOKKOS_LAMBDA(const Index i, Real& lmax) {
          Scalar d = Scalar(0);
          Scalar off = Scalar(0);
          for (Offset k = rp(i); k < rp(i + 1); ++k) {
            if (ci(k) == i) d = val(k);
            else off += Kokkos::abs(val(k));
          }
          const Scalar ad = Kokkos::abs(d);
          invd(i) = (ad > Scalar(1e-30)) ? (Scalar(1) / d) : Scalar(0);
          if (ad > Scalar(1e-30)) {
            const Real g = 1.0 + static_cast<Real>(off) / static_cast<Real>(ad);
            if (g > lmax) lmax = g;
          }
        },
        Kokkos::Max<Real>(gersh_max));

    if (use_gershgorin) {
      // Exact Gershgorin bound guarantees lambda_max(D^{-1}A) <= gersh_max with ZERO power iters!
      lambda_hat_ = static_cast<Scalar>(std::max(gersh_max, 0.5));
    } else {
      // Optional short 6-step power iteration for tighter bound
      View1D<Scalar> v("c4_v", A.num_rows), w("c4_w", A.num_rows);
      Kokkos::parallel_for(
          "c4::init", A.num_rows, KOKKOS_LAMBDA(const Index i) {
            const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ 0x5bd1e995u;
            v(i) = Scalar(((h & 1023u) / 511.5) - 1.0);
          });
      Real nrm = l2_norm(v);
      if (nrm > 0.0) {
        Scalar inv = static_cast<Scalar>(1.0 / nrm);
        Kokkos::parallel_for("c4::n0", A.num_rows, KOKKOS_LAMBDA(const Index i) { v(i) *= inv; });
      }
      Real lam = gersh_max;
      for (int it = 0; it < 6; ++it) {
        A_.spmv(v, w);
        Kokkos::parallel_for("c4::sc", A.num_rows, KOKKOS_LAMBDA(const Index i) { w(i) *= invd(i); });
        const Real vw = dot_product(v, w);
        const Real wn = l2_norm(w);
        if (wn <= 1e-30) break;
        lam = std::max(std::abs(vw), 0.1);
        Scalar inv = static_cast<Scalar>(1.0 / wn);
        Kokkos::parallel_for("c4::nv", A.num_rows, KOKKOS_LAMBDA(const Index i) { v(i) = w(i) * inv; });
      }
      lambda_hat_ = static_cast<Scalar>(std::min(gersh_max, 1.08 * lam));
    }

    r_buf_ = View1D<Scalar>("c4_r", A.num_rows);
    d_buf_ = View1D<Scalar>("c4_d", A.num_rows);
  }

  void smooth(const View1D<Scalar>& rhs, View1D<Scalar>& x, bool zero_initial_guess) const {
    const Scalar inv_lam = Scalar(1) / lambda_hat_;
    const Scalar c0 = (Scalar(4) / Scalar(3)) * inv_lam;
    auto invd = inv_diag_;
    auto r = r_buf_;
    auto d = d_buf_;

    if (zero_initial_guess) {
      Kokkos::parallel_for(
          "c4::s0z", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
            d(i) = c0 * invd(i) * rhs(i);
            x(i) = d(i);
          });
    } else {
      A_.residual(x, rhs, r);
      Kokkos::parallel_for(
          "c4::s0", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
            d(i) = c0 * invd(i) * r(i);
            x(i) += d(i);
          });
    }

    for (int k = 1; k < degree_; ++k) {
      A_.residual(x, rhs, r);
      const Scalar c1 = static_cast<Scalar>(2 * k - 1) / static_cast<Scalar>(2 * k + 3);
      const Scalar c2 = (static_cast<Scalar>(8 * k + 4) / static_cast<Scalar>(2 * k + 3)) * inv_lam;
      Kokkos::parallel_for(
          "c4::sk", A_.num_rows, KOKKOS_LAMBDA(const Index i) {
            d(i) = c1 * d(i) + c2 * invd(i) * r(i);
            x(i) += d(i);
          });
    }
  }

  void apply(const View1D<Scalar>& r, View1D<Scalar>& z) const override { smooth(r, z, true); }

 private:
  CSRMatrix<Scalar> A_;
  int degree_{2};
  Scalar lambda_hat_{2.0};
  View1D<Scalar> inv_diag_;
  mutable View1D<Scalar> r_buf_;
  mutable View1D<Scalar> d_buf_;
};

// ============================================================================
// Host CSR Utilities + Prototype Notay K-Cycle AMG (with 4th-Kind Chebyshev)
// ============================================================================
template <typename Scalar>
struct HostCSR {
  Index rows{0}, cols{0};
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
  for (size_t i = 0; i < h.ci.size(); ++i) { h.ci[i] = ci_m(i); h.val[i] = val_m(i); }
  return h;
}

template <typename Scalar>
CSRMatrix<Scalar> copy_to_device(const HostCSR<Scalar>& h) {
  return CSRMatrix<Scalar>::from_host(h.rows, h.cols, h.rp, h.ci, h.val);
}

template <typename Scalar>
HostCSR<Scalar> transpose_csr(const HostCSR<Scalar>& A) {
  HostCSR<Scalar> AT;
  AT.rows = A.cols; AT.cols = A.rows;
  AT.rp.assign(AT.rows + 1, 0);
  for (Index c : A.ci) AT.rp[c + 1]++;
  for (Index i = 0; i < AT.rows; ++i) AT.rp[i + 1] += AT.rp[i];
  AT.ci.resize(A.ci.size()); AT.val.resize(A.val.size());
  std::vector<Offset> cursor = AT.rp;
  for (Index r = 0; r < A.rows; ++r) {
    for (Offset k = A.rp[r]; k < A.rp[r + 1]; ++k) {
      const Index c = A.ci[k];
      const Offset pos = cursor[c]++;
      AT.ci[pos] = r; AT.val[pos] = A.val[k];
    }
  }
  return AT;
}

template <typename Scalar>
HostCSR<Scalar> spgemm_csr(const HostCSR<Scalar>& A, const HostCSR<Scalar>& B) {
  HostCSR<Scalar> C;
  C.rows = A.rows; C.cols = B.cols;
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
          marker[c] = i; accum[c] = prod; row_cols.push_back(c);
        } else {
          accum[c] += prod;
        }
      }
    }
    std::sort(row_cols.begin(), row_cols.end());
    for (Index c : row_cols) {
      if (std::abs(accum[c]) > Scalar(0)) { C.ci.push_back(c); C.val.push_back(accum[c]); }
    }
    C.rp[i + 1] = static_cast<Offset>(C.ci.size());
  }
  return C;
}

template <typename Scalar>
HostCSR<Scalar> fast_aggregate_galerkin(
    const HostCSR<Scalar>& A, const std::vector<Index>& agg, Index num_agg) {
  std::vector<Offset> a_rp(num_agg + 1, 0);
  for (Index i = 0; i < A.rows; ++i) a_rp[agg[i] + 1]++;
  for (Index a = 0; a < num_agg; ++a) a_rp[a + 1] += a_rp[a];
  std::vector<Index> a_nodes(A.rows);
  std::vector<Offset> cur = a_rp;
  for (Index i = 0; i < A.rows; ++i) a_nodes[cur[agg[i]]++] = i;

  HostCSR<Scalar> Ac;
  Ac.rows = num_agg; Ac.cols = num_agg;
  Ac.rp.assign(num_agg + 1, 0);
  Ac.ci.reserve(A.ci.size() / 2);
  Ac.val.reserve(A.val.size() / 2);

  std::vector<Index> marker(num_agg, -1);
  std::vector<Scalar> accum(num_agg, Scalar(0));
  std::vector<Index> cols;
  cols.reserve(32);

  for (Index a = 0; a < num_agg; ++a) {
    cols.clear();
    for (Offset p = a_rp[a]; p < a_rp[a + 1]; ++p) {
      const Index i = a_nodes[p];
      for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
        const Index b = agg[A.ci[k]];
        const Scalar v = A.val[k];
        if (marker[b] != a) {
          marker[b] = a; accum[b] = v; cols.push_back(b);
        } else {
          accum[b] += v;
        }
      }
    }
    std::sort(cols.begin(), cols.end());
    for (Index b : cols) {
      if (std::abs(accum[b]) > Scalar(0)) { Ac.ci.push_back(b); Ac.val.push_back(accum[b]); }
    }
    Ac.rp[a + 1] = static_cast<Offset>(Ac.ci.size());
  }
  return Ac;
}

template <typename Scalar>
std::tuple<std::vector<Index>, Index, Real> pairwise_strong_aggregation(
    const HostCSR<Scalar>& A, Real theta) {
  const Index n = A.rows;
  std::vector<std::vector<std::pair<Index, Real>>> strong(n);
  std::vector<Index> deg(n, 0);
  Offset total_strong = 0;

  for (Index i = 0; i < n; ++i) {
    Real max_neg = 0.0;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k)
      if (A.ci[k] != i) max_neg = std::max(max_neg, -static_cast<Real>(A.val[k]));
    if (max_neg <= 0.0) continue;
    const Real thresh = theta * max_neg;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
      const Index j = A.ci[k];
      if (j == i) continue;
      const Real w = -static_cast<Real>(A.val[k]);
      if (w >= thresh) { strong[i].push_back({j, w}); deg[j]++; total_strong++; }
    }
  }
  const Real avg_deg = (n > 0) ? (static_cast<Real>(total_strong) / static_cast<Real>(n)) : 0.0;

  std::vector<Index> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) { return deg[a] < deg[b]; });

  std::vector<Index> agg(n, -1);
  Index num_agg = 0;
  for (Index i : order) {
    if (agg[i] != -1) continue;
    Index best_j = -1;
    Real best_w = -1.0;
    for (const auto& [j, w] : strong[i]) {
      if (agg[j] == -1 && w > best_w) { best_w = w; best_j = j; }
    }
    const Index aid = num_agg++;
    agg[i] = aid;
    if (best_j != -1) agg[best_j] = aid;
  }

  std::vector<Index> agg_size(num_agg, 0);
  for (Index i = 0; i < n; ++i) agg_size[agg[i]]++;
  bool merged = false;
  for (Index i = 0; i < n; ++i) {
    if (agg_size[agg[i]] > 1) continue;
    Index best_aid = -1; Real best_w = -1.0;
    for (const auto& [j, w] : strong[i]) {
      const Index aj = agg[j];
      if (aj != agg[i] && agg_size[aj] <= 2 && w > best_w) { best_w = w; best_aid = aj; }
    }
    if (best_aid != -1) {
      agg_size[agg[i]]--; agg[i] = best_aid; agg_size[best_aid]++; merged = true;
    }
  }
  if (merged) {
    std::vector<Index> remap(num_agg, -1);
    Index dense = 0;
    for (Index i = 0; i < n; ++i) {
      if (remap[agg[i]] == -1) remap[agg[i]] = dense++;
      agg[i] = remap[agg[i]];
    }
    num_agg = dense;
  }
  return {agg, num_agg, avg_deg};
}

template <typename Scalar>
HostCSR<Scalar> build_tentative_P(const std::vector<Index>& agg, Index num_agg) {
  HostCSR<Scalar> P0;
  P0.rows = static_cast<Index>(agg.size()); P0.cols = num_agg;
  P0.rp.resize(P0.rows + 1); P0.ci.resize(P0.rows); P0.val.assign(P0.rows, Scalar(1));
  for (Index i = 0; i < P0.rows; ++i) { P0.rp[i] = i; P0.ci[i] = agg[i]; }
  P0.rp[P0.rows] = P0.rows;
  return P0;
}

template <typename Scalar>
HostCSR<Scalar> build_filtered_A(const HostCSR<Scalar>& A, Real theta) {
  HostCSR<Scalar> Af;
  Af.rows = A.rows; Af.cols = A.cols;
  Af.rp.assign(A.rows + 1, 0);
  Af.ci.reserve(A.ci.size()); Af.val.reserve(A.val.size());
  for (Index i = 0; i < A.rows; ++i) {
    Real max_neg = 0.0;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k)
      if (A.ci[k] != i) max_neg = std::max(max_neg, -static_cast<Real>(A.val[k]));
    const Real thresh = theta * max_neg;
    Scalar diag_val = Scalar(0), lumped = Scalar(0);
    std::vector<std::pair<Index, Scalar>> kept;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
      const Index j = A.ci[k]; const Scalar v = A.val[k];
      if (j == i) diag_val = v;
      else if (-static_cast<Real>(v) >= thresh && max_neg > 0.0) kept.push_back({j, v});
      else lumped += v;
    }
    kept.push_back({i, diag_val + lumped});
    std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [c, v] : kept) { Af.ci.push_back(c); Af.val.push_back(v); }
    Af.rp[i + 1] = static_cast<Offset>(Af.ci.size());
  }
  return Af;
}

template <typename Scalar>
HostCSR<Scalar> smooth_P(
    const HostCSR<Scalar>& A, const HostCSR<Scalar>& P0, Real theta, Real prolong_omega) {
  HostCSR<Scalar> Af = build_filtered_A(A, theta);
  std::vector<Real> inv_df(Af.rows, 0.0);
  Real rho_bound = 0.0;
  for (Index i = 0; i < Af.rows; ++i) {
    Real di = 0.0, row_abs = 0.0;
    for (Offset k = Af.rp[i]; k < Af.rp[i + 1]; ++k) {
      const Real v = static_cast<Real>(Af.val[k]);
      if (Af.ci[k] == i) di = v;
      else row_abs += std::abs(v);
    }
    if (std::abs(di) > 1e-30) {
      inv_df[i] = 1.0 / di;
      rho_bound = std::max(rho_bound, 1.0 + row_abs / std::abs(di));
    }
  }
  const Scalar omega = (rho_bound > 1e-12) ? static_cast<Scalar>(prolong_omega / rho_bound) : Scalar(0);
  HostCSR<Scalar> S = Af;
  for (Index i = 0; i < S.rows; ++i) {
    const Scalar sc = -omega * static_cast<Scalar>(inv_df[i]);
    for (Offset k = S.rp[i]; k < S.rp[i + 1]; ++k)
      S.val[k] = (S.ci[k] == i) ? (Scalar(1) + sc * S.val[k]) : (sc * S.val[k]);
  }
  return spgemm_csr(S, P0);
}

void factorize_lu(Index n, std::vector<Real>& lu, std::vector<Index>& piv) {
  piv.resize(n); std::iota(piv.begin(), piv.end(), 0);
  for (Index k = 0; k < n; ++k) {
    Index max_r = k; Real max_v = std::abs(lu[k * n + k]);
    for (Index i = k + 1; i < n; ++i)
      if (std::abs(lu[i * n + k]) > max_v) { max_v = std::abs(lu[i * n + k]); max_r = i; }
    if (max_r != k) {
      std::swap(piv[k], piv[max_r]);
      for (Index j = 0; j < n; ++j) std::swap(lu[k * n + j], lu[max_r * n + j]);
    }
    const Real d = lu[k * n + k];
    if (std::abs(d) < 1e-30) continue;
    for (Index i = k + 1; i < n; ++i) {
      lu[i * n + k] /= d;
      const Real lik = lu[i * n + k];
      for (Index j = k + 1; j < n; ++j) lu[i * n + j] -= lik * lu[k * n + j];
    }
  }
}

void solve_lu(
    Index n, const std::vector<Real>& lu, const std::vector<Index>& piv,
    const std::vector<Real>& b, std::vector<Real>& x) {
  std::vector<Real> y(n, 0.0);
  for (Index i = 0; i < n; ++i) y[i] = b[piv[i]];
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < i; ++j) y[i] -= lu[i * n + j] * y[j];
  x.assign(n, 0.0);
  for (Index i = n - 1; i >= 0; --i) {
    Real s = y[i];
    for (Index j = i + 1; j < n; ++j) s -= lu[i * n + j] * x[j];
    const Real d = lu[i * n + i];
    x[i] = (std::abs(d) > 1e-30) ? (s / d) : 0.0;
  }
}

struct KCycleOptions {
  Real strength_threshold{0.25};
  bool double_pairwise{true};
  bool smooth_prolongation{false};
  Real prolong_omega{4.0 / 3.0};
  int smoother_degree{2};
  bool use_kcycle{true};
  bool use_cheb4{true};  // Lottes 4th-kind Chebyshev with zero power iters!
  Real kcycle_tol{0.25};
  int max_levels{16};
  Index max_coarse_size{64};
};

template <typename Scalar>
class NotayKCycleAMG final : public Preconditioner<Scalar> {
 public:
  NotayKCycleAMG(const CSRMatrix<Scalar>& A, const KCycleOptions& opts = {}) : opts_(opts) {
    HostCSR<Scalar> cur_h = copy_to_host(A);

    for (int lvl = 0; lvl < opts_.max_levels; ++lvl) {
      Level L;
      L.A = (lvl == 0) ? A : copy_to_device(cur_h);
      const Index n = L.A.num_rows;
      L.res = View1D<Scalar>("k_res", n);
      L.rhs = View1D<Scalar>("k_rhs", n);
      L.sol = View1D<Scalar>("k_sol", n);
      if (lvl > 0) {
        L.c1 = View1D<Scalar>("k_c1", n);
        L.v1 = View1D<Scalar>("k_v1", n);
        L.r1 = View1D<Scalar>("k_r1", n);
        L.d1 = View1D<Scalar>("k_d1", n);
        L.w1 = View1D<Scalar>("k_w1", n);
      }

      const bool is_coarsest =
          (cur_h.rows <= opts_.max_coarse_size) || (lvl == opts_.max_levels - 1);
      if (is_coarsest) {
        build_coarsest_lu(L, cur_h);
        levels_.push_back(std::move(L));
        break;
      }

      auto [agg1, n_agg1, avg_deg1] = pairwise_strong_aggregation(cur_h, opts_.strength_threshold);
      if (n_agg1 >= static_cast<Index>(0.85 * cur_h.rows)) {
        if (cur_h.rows <= 512) build_coarsest_lu(L, cur_h);
        else make_smoother(L, opts_.smoother_degree + 2);
        levels_.push_back(std::move(L));
        break;
      }

      std::vector<Index> final_agg = agg1;
      Index final_n_agg = n_agg1;
      const bool do_second =
          opts_.double_pairwise && (avg_deg1 > 2.6) && (n_agg1 > opts_.max_coarse_size);
      if (do_second) {
        HostCSR<Scalar> A1 = fast_aggregate_galerkin(cur_h, agg1, n_agg1);
        auto [agg2, n_agg2, avg_deg2] = pairwise_strong_aggregation(A1, opts_.strength_threshold);
        (void)avg_deg2;
        if (n_agg2 < static_cast<Index>(0.85 * n_agg1)) {
          final_agg.resize(cur_h.rows);
          for (Index i = 0; i < cur_h.rows; ++i) final_agg[i] = agg2[agg1[i]];
          final_n_agg = n_agg2;
        }
      }

      L.agg = final_agg;
      L.num_agg = final_n_agg;
      HostCSR<Scalar> P0 = build_tentative_P<Scalar>(final_agg, final_n_agg);
      HostCSR<Scalar> Ac_h;
      if (opts_.smooth_prolongation) {
        HostCSR<Scalar> P_h = smooth_P(cur_h, P0, opts_.strength_threshold, opts_.prolong_omega);
        HostCSR<Scalar> R_h = transpose_csr(P_h);
        Ac_h = spgemm_csr(R_h, spgemm_csr(cur_h, P_h));
        L.P = copy_to_device(P_h);
        L.R = copy_to_device(R_h);
      } else {
        Ac_h = fast_aggregate_galerkin(cur_h, final_agg, final_n_agg);
        HostCSR<Scalar> R_h = transpose_csr(P0);
        L.P = copy_to_device(P0);
        L.R = copy_to_device(R_h);
      }

      make_smoother(L, opts_.smoother_degree);
      levels_.push_back(std::move(L));
      cur_h = std::move(Ac_h);
    }
  }

  // Tier-2 Numeric Refresh: O(nnz) Re-Galerkin + Zero-Power-Iter Lottes 4th-Kind Smoother Refresh!
  void recycle_numeric_setup(const CSRMatrix<Scalar>& A_new) {
    HostCSR<Scalar> cur_h = copy_to_host(A_new);
    const int n_lvls = static_cast<int>(levels_.size());
    for (int lvl = 0; lvl < n_lvls; ++lvl) {
      Level& L = levels_[lvl];
      L.A = (lvl == 0) ? A_new : copy_to_device(cur_h);
      if (lvl == n_lvls - 1) {
        if (!L.coarse_lu.empty()) build_coarsest_lu(L, cur_h);
        else make_smoother(L, opts_.smoother_degree + 2);
        break;
      }
      make_smoother(L, opts_.smoother_degree);
      if (!opts_.smooth_prolongation) {
        cur_h = fast_aggregate_galerkin(cur_h, L.agg, L.num_agg);
      } else {
        HostCSR<Scalar> P_h = copy_to_host(L.P);
        HostCSR<Scalar> R_h = copy_to_host(L.R);
        cur_h = spgemm_csr(R_h, spgemm_csr(cur_h, P_h));
      }
    }
  }

  void apply(const View1D<Scalar>& r, View1D<Scalar>& z) const override { cycle(0, r, z, true); }
  int num_levels() const { return static_cast<int>(levels_.size()); }
  Real operator_complexity() const {
    if (levels_.empty() || levels_[0].A.nnz == 0) return 1.0;
    Offset total = 0;
    for (const auto& L : levels_) total += L.A.nnz;
    return static_cast<Real>(total) / static_cast<Real>(levels_[0].A.nnz);
  }

 private:
  struct Level {
    CSRMatrix<Scalar> A, P, R;
    std::vector<Index> agg;
    Index num_agg{0};
    std::unique_ptr<ChebyshevSmoother<Scalar>> sm1;
    std::unique_ptr<LottesChebyshev4Smoother<Scalar>> sm4;
    std::vector<Real> coarse_lu;
    std::vector<Index> coarse_piv;
    mutable View1D<Scalar> res, rhs, sol, c1, v1, r1, d1, w1;
  };

  void make_smoother(Level& L, int deg) {
    if (opts_.use_cheb4) {
      L.sm4 = std::make_unique<LottesChebyshev4Smoother<Scalar>>(L.A, deg, true);
      L.sm1.reset();
    } else {
      L.sm1 = std::make_unique<ChebyshevSmoother<Scalar>>(L.A, deg);
      L.sm4.reset();
    }
  }

  void run_smooth(const Level& L, const View1D<Scalar>& b, View1D<Scalar>& x, bool zero_init) const {
    if (L.sm4) L.sm4->smooth(b, x, zero_init);
    else if (L.sm1) L.sm1->smooth(b, x, zero_init);
  }

  void build_coarsest_lu(Level& L, const HostCSR<Scalar>& cur_h) {
    const Index n = cur_h.rows;
    L.coarse_lu.assign(static_cast<size_t>(n) * n, 0.0);
    for (Index i = 0; i < n; ++i)
      for (Offset k = cur_h.rp[i]; k < cur_h.rp[i + 1]; ++k)
        L.coarse_lu[static_cast<size_t>(i) * n + cur_h.ci[k]] = static_cast<Real>(cur_h.val[k]);
    factorize_lu(n, L.coarse_lu, L.coarse_piv);
  }

  void solve_coarsest(const Level& L, const View1D<Scalar>& b, View1D<Scalar>& x) const {
    if (!L.coarse_lu.empty()) {
      const Index n = L.A.num_rows;
      auto b_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, b);
      std::vector<Real> bv(n), xv(n);
      for (Index i = 0; i < n; ++i) bv[i] = static_cast<Real>(b_h(i));
      solve_lu(n, L.coarse_lu, L.coarse_piv, bv, xv);
      auto x_h = Kokkos::create_mirror_view(x);
      for (Index i = 0; i < n; ++i) x_h(i) = static_cast<Scalar>(xv[i]);
      Kokkos::deep_copy(x, x_h);
    } else {
      run_smooth(L, b, x, true);
    }
  }

  void kcycle_coarse_solve(int lvl, const View1D<Scalar>& bc, View1D<Scalar>& xc) const {
    const Level& L = levels_[lvl];
    if (lvl == static_cast<int>(levels_.size()) - 1) { solve_coarsest(L, bc, xc); return; }

    cycle(lvl, bc, L.c1, true);
    L.A.spmv(L.c1, L.v1);
    const Real rho1 = dot_product(L.c1, L.v1);
    const Real alpha1 = dot_product(L.c1, bc);
    if (rho1 <= 1e-30) { copy(L.c1, xc); return; }
    const Real coeff1 = alpha1 / rho1;

    waxpby(Scalar(1), bc, static_cast<Scalar>(-coeff1), L.v1, L.r1);
    const Real nrm_b = l2_norm(bc);
    const Real nrm_r1 = l2_norm(L.r1);
    auto c1_v = L.c1;
    const Scalar c1_s = static_cast<Scalar>(coeff1);
    if (nrm_r1 <= opts_.kcycle_tol * nrm_b) {
      Kokkos::parallel_for("kc::e1", L.A.num_rows, KOKKOS_LAMBDA(const Index i) { xc(i) = c1_s * c1_v(i); });
      return;
    }

    cycle(lvl, L.r1, L.d1, true);
    L.A.spmv(L.d1, L.w1);
    const Real gamma = dot_product(L.d1, L.v1);
    const Real beta = dot_product(L.d1, L.w1);
    const Real alpha2 = dot_product(L.d1, L.r1);
    const Real rho2 = beta - (gamma * gamma) / rho1;
    if (rho2 <= 1e-30) {
      Kokkos::parallel_for("kc::fb", L.A.num_rows, KOKKOS_LAMBDA(const Index i) { xc(i) = c1_s * c1_v(i); });
      return;
    }
    const Scalar w_c1 = static_cast<Scalar>(coeff1 - (gamma * alpha2) / (rho1 * rho2));
    const Scalar w_d1 = static_cast<Scalar>(alpha2 / rho2);
    waxpby(w_c1, L.c1, w_d1, L.d1, xc);
  }

  void cycle(int lvl, const View1D<Scalar>& b, View1D<Scalar>& x, bool zero_init) const {
    const Level& L = levels_[lvl];
    if (lvl == static_cast<int>(levels_.size()) - 1) { solve_coarsest(L, b, x); return; }
    run_smooth(L, b, x, zero_init);
    L.A.residual(x, b, L.res);
    const Level& Lc = levels_[lvl + 1];
    L.R.spmv(L.res, Lc.rhs);
    if (opts_.use_kcycle && (lvl + 1 < static_cast<int>(levels_.size()) - 1)) {
      kcycle_coarse_solve(lvl + 1, Lc.rhs, Lc.sol);
    } else {
      cycle(lvl + 1, Lc.rhs, Lc.sol, true);
    }
    L.P.spmv(Lc.sol, L.res);
    axpy(Scalar(1), L.res, x);
    run_smooth(L, b, x, false);
  }

  KCycleOptions opts_;
  std::vector<Level> levels_;
};

// Nullspace-Preserving Max-Diagonal Equilibrated Mixed-Precision AMG (FP32 precond for FP64 FGMRES):
// Scales A_tilde = (1 / max_i A_ii) * A in FP64 so max_ij |A_tilde_ij| <= 1.0 BEFORE casting to FP32,
// while EXACTLY preserving the constant near-nullspace vector 1 (unlike raw D^{-1/2} A D^{-1/2} which
// warps the constant nullspace to D^{1/2}*1 and breaks piecewise-constant aggregation P_0!).
class EquilibratedMixedPrecisionAMG final : public Preconditioner<Real> {
 public:
  EquilibratedMixedPrecisionAMG(const CSRMatrix<Real>& A64, const KCycleOptions& opts) {
    const Index n = A64.num_rows;
    auto d64 = A64.diag;
    Real max_diag = 0.0;
    Kokkos::parallel_reduce(
        "eq::maxd", n,
        KOKKOS_LAMBDA(const Index i, Real& lmax) {
          const Real a = Kokkos::abs(d64(i));
          if (a > lmax) lmax = a;
        },
        Kokkos::Max<Real>(max_diag));
    scale_ = (max_diag > 1e-30) ? max_diag : 1.0;
    const Real inv_s = 1.0 / scale_;

    CSRMatrix<Real32> A32;
    A32.num_rows = n; A32.num_cols = n; A32.nnz = A64.nnz;
    A32.row_ptr = View1D<Offset>("eq_rp", A64.row_ptr.extent(0));
    A32.col_idx = View1D<Index>("eq_ci", A64.col_idx.extent(0));
    A32.values = View1D<Real32>("eq_val", A64.values.extent(0));
    Kokkos::deep_copy(A32.row_ptr, A64.row_ptr);
    Kokkos::deep_copy(A32.col_idx, A64.col_idx);

    auto v64 = A64.values;
    auto v32 = A32.values;
    Real max_abs_eq = 0.0;
    Kokkos::parallel_reduce(
        "eq::scale", A64.values.extent(0),
        KOKKOS_LAMBDA(const Offset k, Real& lmax) {
          const Real scaled = inv_s * v64(k);
          v32(k) = static_cast<Real32>(scaled);
          const Real a = Kokkos::abs(scaled);
          if (a > lmax) lmax = a;
        },
        Kokkos::Max<Real>(max_abs_eq));
    max_eq_entry_ = max_abs_eq;
    A32.extract_diagonal();

    amg32_ = std::make_unique<NotayKCycleAMG<Real32>>(A32, opts);
    r32_ = View1D<Real32>("eq_r32", n);
    z32_ = View1D<Real32>("eq_z32", n);
  }

  void apply(const View1D<Real>& r, View1D<Real>& z) const override {
    const Real inv_s = 1.0 / scale_;
    auto r32 = r32_;
    auto z32 = z32_;
    Kokkos::parallel_for("eq::pre", r.extent(0),
                         KOKKOS_LAMBDA(const Index i) { r32(i) = static_cast<Real32>(inv_s * r(i)); });
    amg32_->apply(r32_, z32_);
    Kokkos::parallel_for("eq::post", z.extent(0),
                         KOKKOS_LAMBDA(const Index i) { z(i) = static_cast<Real>(z32(i)); });
  }

  Real max_eq_entry() const { return max_eq_entry_; }
  Real operator_complexity() const { return amg32_->operator_complexity(); }
  int num_levels() const { return amg32_->num_levels(); }

 private:
  Real scale_{1.0};
  std::unique_ptr<NotayKCycleAMG<Real32>> amg32_;
  mutable View1D<Real32> r32_, z32_;
  Real max_eq_entry_{1.0};
};

// Notay (2000) Flexible Conjugate Gradient FCG(m_trunc)
template <typename Scalar>
SolveResult solve_fcg(
    const CSRMatrix<Scalar>& A, const View1D<Scalar>& b, View1D<Scalar>& x,
    const Preconditioner<Scalar>& M, const SolverOptions& opts = {}, int m_trunc = 5) {
  const Index n = A.num_rows;
  View1D<Scalar> r("fcg_r", n), u("fcg_u", n);
  const int m = std::max(1, m_trunc);
  std::vector<View1D<Scalar>> D(m), AD(m);
  std::vector<Real> dAd(m, 0.0);
  for (int i = 0; i < m; ++i) {
    D[i] = View1D<Scalar>("fcg_D", n);
    AD[i] = View1D<Scalar>("fcg_AD", n);
  }
  A.residual(x, b, r);
  const Real b_norm = std::max(l2_norm(b), 1e-30);
  const Real r0 = l2_norm(r);
  if (r0 <= opts.abs_tol || r0 / b_norm <= opts.rel_tol) return {true, 0, r0, r0, r0 / b_norm};

  int stored = 0;
  for (int it = 1; it <= opts.max_iters; ++it) {
    M.apply(r, u);
    const int slot = (it - 1) % m;
    copy(u, D[slot]);
    const int k_max = std::min(stored, m);
    for (int k = 0; k < k_max; ++k) {
      const int idx = (it - 2 - k + m * 1000) % m;
      if (idx == slot) continue;
      if (dAd[idx] > 1e-30) {
        const Real beta = -dot_product(u, AD[idx]) / dAd[idx];
        axpy(static_cast<Scalar>(beta), D[idx], D[slot]);
      }
    }
    A.spmv(D[slot], AD[slot]);
    const Real denom = dot_product(D[slot], AD[slot]);
    if (denom <= 1e-30) {
      const Real rn = l2_norm(r);
      return {rn / b_norm <= opts.rel_tol, it, r0, rn, rn / b_norm};
    }
    dAd[slot] = denom;
    stored = std::min(stored + 1, m);
    const Real alpha = dot_product(D[slot], r) / denom;
    axpy(static_cast<Scalar>(alpha), D[slot], x);
    axpy(static_cast<Scalar>(-alpha), AD[slot], r);
    const Real rn = l2_norm(r);
    if (rn <= opts.abs_tol || rn / b_norm <= opts.rel_tol) return {true, it, r0, rn, rn / b_norm};
  }
  const Real rn = l2_norm(r);
  return {false, opts.max_iters, r0, rn, rn / b_norm};
}

std::vector<Real> make_frozen_skin_mobility(
    const HybridMesh& mesh, Real H, Real skin_frac, Real contrast, Real x_grad = 0.0, Real scale = 1.0) {
  const Index n = mesh.num_cells();
  const auto& cx = mesh.host_cell_cx();
  const auto& cz = mesh.host_cell_cz();
  std::vector<Real> k(n, 1.0);
  const Real eps = 0.03 * H;
  for (Index c = 0; c < n; ++c) {
    const Real dist_wall = std::min(cz[c], H - cz[c]);
    const Real local_skin = skin_frac * H * (1.0 + x_grad * (cx[c] / 0.10));
    const Real s = 0.5 * (1.0 + std::tanh((dist_wall - local_skin) / eps));
    const Real log_k = (1.0 - s) * (-std::log10(contrast));
    k[c] = scale * std::pow(10.0, log_k);
  }
  return k;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "==============================================================================\n";
    std::cout << "BENCHMARK 1: Notay K-Cycle + 4th-Kind Cheb + D^-1/2 MP-AMG + Recycled Setup\n";
    std::cout << "==============================================================================\n\n";

    SolverOptions sopts;
    sopts.rel_tol = 1e-10;
    sopts.max_iters = 200;
    sopts.restart = 30;

    // ------------------------------------------------------------------------
    // PART 1A: Single-Solve on 67:1, 100:1, 150:1 BLM Prism & Hybrid Meshes
    // ------------------------------------------------------------------------
    struct TestCase {
      std::string name;
      Index nx, ny, blm_layers, core_layers;
      Real lx, ly, H, growth;
      bool hybrid_tet;
      Real contrast, skin_frac;
    };

    std::vector<TestCase> cases = {
        {"BLM-Prism 67:1 Homogeneous",
         24, 24, 4, 2, 0.10, 0.10, 0.0015, 1.3, false, 1.0, 0.0},
        {"BLM-Prism 100:1 FrozenSkin 1e6x",
         30, 30, 4, 2, 0.15, 0.15, 0.0015, 1.3, false, 1e6, 0.18},
        {"BLM-Prism 150:1 FrozenSkin 1e6x",
         32, 28, 5, 4, 0.20, 0.175, 0.0012, 1.35, false, 1e6, 0.20},
        {"Hybrid Prism+Tet 100:1 FrozenSkin 1e5x",
         24, 24, 4, 3, 0.12, 0.12, 0.0015, 1.3, true, 1e5, 0.18},
    };

    std::cout << "--- PART 1A: Single-Solve Comparison (tol = 1e-10) ---\n";
    for (const auto& tc : cases) {
      HybridMesh mesh = tc.hybrid_tet
          ? make_hybrid_blm_prism_tet_mesh(
                tc.nx, tc.ny, tc.blm_layers, tc.core_layers, tc.lx, tc.ly, tc.H, tc.growth)
          : make_thin_wall_blm_prism_mesh(
                tc.nx, tc.ny, tc.blm_layers, tc.core_layers, tc.lx, tc.ly, tc.H, tc.growth);

      const int32_t pid_xmin = mesh.patch_id("x_min");
      const int32_t pid_xmax = mesh.patch_id("x_max");
      auto k_cell = (tc.contrast > 1.0)
          ? make_frozen_skin_mobility(mesh, tc.H, tc.skin_frac, tc.contrast, 0.25)
          : std::vector<Real>(mesh.num_cells(), 1.0);

      auto prob = assemble_variable_k_fvm(
          mesh, k_cell,
          [&](int32_t pid) { return pid == pid_xmin || pid == pid_xmax; },
          [&](const Vec3&, int32_t pid) { return (pid == pid_xmin) ? 100.0 : 0.0; },
          [](const Vec3&) { return 500.0; });

      std::cout << "\nCase: " << tc.name << " | cells=" << mesh.num_cells() << " nnz=" << prob.A.nnz << "\n";

      AMGOptions base_opts;
      base_opts.strength_threshold = 0.25;
      base_opts.double_pairwise = true;
      base_opts.smooth_prolongation = true;
      base_opts.smoother_degree = 2;

      // 1) Baseline OpenMold AnisotropicAMG V-cycle (1st-kind Cheb, 15 power iters) + PCG
      Kokkos::fence();
      auto t0 = Clock::now();
      AnisotropicAMG<Real> amg_base(prob.A, base_opts);
      Kokkos::fence();
      auto t1 = Clock::now();
      View1D<Real> x_base("x_base", mesh.num_cells());
      fill(x_base, 0.0);
      auto r_base = solve_pcg(prob.A, prob.rhs, x_base, amg_base, sopts);
      Kokkos::fence();
      auto t2 = Clock::now();
      const double b_su = elapsed_ms(t0, t1), b_so = elapsed_ms(t1, t2), b_tot = b_su + b_so;

      // 2) SA-AMG V-cycle + Lottes 4th-Kind Cheb (ZERO power iters!) + PCG
      KCycleOptions v4_opts;
      v4_opts.smooth_prolongation = true;
      v4_opts.use_kcycle = false;
      v4_opts.use_cheb4 = true;
      v4_opts.smoother_degree = 2;
      Kokkos::fence();
      t0 = Clock::now();
      NotayKCycleAMG<Real> amg_v4(prob.A, v4_opts);
      Kokkos::fence();
      t1 = Clock::now();
      View1D<Real> x_v4("x_v4", mesh.num_cells());
      fill(x_v4, 0.0);
      auto r_v4 = solve_pcg(prob.A, prob.rhs, x_v4, amg_v4, sopts);
      Kokkos::fence();
      t2 = Clock::now();
      const double v4_su = elapsed_ms(t0, t1), v4_so = elapsed_ms(t1, t2), v4_tot = v4_su + v4_so;

      // 3) Notay AGMG K-Cycle (Unsmoothed Boolean P0) + Lottes 4th-Kind Cheb + FCG(5)
      KCycleOptions k4_opts;
      k4_opts.smooth_prolongation = false;
      k4_opts.use_kcycle = true;
      k4_opts.use_cheb4 = true;
      k4_opts.smoother_degree = 2;
      k4_opts.kcycle_tol = 0.25;
      Kokkos::fence();
      t0 = Clock::now();
      NotayKCycleAMG<Real> amg_k4(prob.A, k4_opts);
      Kokkos::fence();
      t1 = Clock::now();
      View1D<Real> x_k4("x_k4", mesh.num_cells());
      fill(x_k4, 0.0);
      auto r_k4 = solve_fcg(prob.A, prob.rhs, x_k4, amg_k4, sopts, 5);
      Kokkos::fence();
      t2 = Clock::now();
      const double k4_su = elapsed_ms(t0, t1), k4_so = elapsed_ms(t1, t2), k4_tot = k4_su + k4_so;

      // 4) SA-AMG + Notay K-Cycle + Lottes 4th-Kind Cheb + FCG(5)
      KCycleOptions sak4_opts = k4_opts;
      sak4_opts.smooth_prolongation = true;
      Kokkos::fence();
      t0 = Clock::now();
      NotayKCycleAMG<Real> amg_sak4(prob.A, sak4_opts);
      Kokkos::fence();
      t1 = Clock::now();
      View1D<Real> x_sak4("x_sak4", mesh.num_cells());
      fill(x_sak4, 0.0);
      auto r_sak4 = solve_fcg(prob.A, prob.rhs, x_sak4, amg_sak4, sopts, 5);
      Kokkos::fence();
      t2 = Clock::now();
      const double sak4_su = elapsed_ms(t0, t1), sak4_so = elapsed_ms(t1, t2), sak4_tot = sak4_su + sak4_so;

      // 5) Nullspace-Preserving Equilibrated FP32 Notay AGMG K-Cycle + FP64 FGMRES
      Kokkos::fence();
      t0 = Clock::now();
      EquilibratedMixedPrecisionAMG amg_eq(prob.A, k4_opts);
      Kokkos::fence();
      t1 = Clock::now();
      View1D<Real> x_eq("x_eq", mesh.num_cells());
      fill(x_eq, 0.0);
      auto r_eq = solve_fgmres(prob.A, prob.rhs, x_eq, amg_eq, sopts);
      Kokkos::fence();
      t2 = Clock::now();
      const double eq_su = elapsed_ms(t0, t1), eq_so = elapsed_ms(t1, t2), eq_tot = eq_su + eq_so;

      auto rel_err = [&](const View1D<Real>& x) {
        View1D<Real> d("d", mesh.num_cells());
        waxpby(1.0, x_base, -1.0, x, d);
        return l2_norm(d) / std::max(l2_norm(x_base), 1e-30);
      };

      std::cout << "  Method                          | Lvls | C_op | Iters | Setup(ms) | Solve(ms) | Total(ms) | Speedup | RelL2Err\n";
      std::cout << "  --------------------------------+------+------+-------+-----------+-----------+-----------+---------+----------\n";
      auto pr = [&](const std::string& lbl, int lv, Real cop, const SolveResult& sr,
                    double su, double so, double tot, Real err) {
        std::cout << "  " << std::left << std::setw(31) << lbl << " | "
                  << std::right << std::setw(4) << lv << " | "
                  << std::setw(4) << std::setprecision(2) << cop << " | "
                  << std::setw(5) << sr.iterations << (sr.converged ? " " : "*") << "| "
                  << std::setw(9) << su << " | " << std::setw(9) << so << " | "
                  << std::setw(9) << tot << " | "
                  << std::setw(6) << (b_tot / std::max(tot, 1e-6)) << "x | "
                  << std::scientific << std::setprecision(2) << err << std::fixed << "\n";
      };

      pr("Baseline SA-AMG V (Cheb1, PCG)", amg_base.num_levels(), amg_base.operator_complexity(), r_base, b_su, b_so, b_tot, 0.0);
      pr("SA-AMG V + Lottes Cheb4 (PCG)", amg_v4.num_levels(), amg_v4.operator_complexity(), r_v4, v4_su, v4_so, v4_tot, rel_err(x_v4));
      pr("Notay AGMG K + Cheb4 (FCG)", amg_k4.num_levels(), amg_k4.operator_complexity(), r_k4, k4_su, k4_so, k4_tot, rel_err(x_k4));
      pr("SA-AMG K + Cheb4 (FCG)", amg_sak4.num_levels(), amg_sak4.operator_complexity(), r_sak4, sak4_su, sak4_so, sak4_tot, rel_err(x_sak4));
      pr("Equil MP-FP32 K + Cheb4 (FGMRES)", amg_eq.num_levels(), amg_eq.operator_complexity(), r_eq, eq_su, eq_so, eq_tot, rel_err(x_eq));
    }

    // ------------------------------------------------------------------------
    // PART 1B: Equilibrated Mixed-Precision Stress Test (Scale 1e40 -> Raw FP32 Overflow!)
    // Demonstrates why unscaled MixedPrecisionAMG.cast<Real32>() overflows to Inf/NaN
    // while max-diagonal equilibration maps every entry into [-1, 1] identically!
    // ------------------------------------------------------------------------
    std::cout << "\n--- PART 1B: Equilibrated Mixed-Precision Overflow Stress Test (max |A_ij| ~ 1e40) ---\n";
    {
      HybridMesh mesh = make_thin_wall_blm_prism_mesh(20, 20, 4, 2, 0.10, 0.10, 0.0015, 1.3);
      const int32_t pid_xmin = mesh.patch_id("x_min");
      const int32_t pid_xmax = mesh.patch_id("x_max");
      auto k_cell = make_frozen_skin_mobility(mesh, 0.0015, 0.18, 1e6, 0.2, 1e38);
      auto prob = assemble_variable_k_fvm(
          mesh, k_cell,
          [&](int32_t pid) { return pid == pid_xmin || pid == pid_xmax; },
          [&](const Vec3&, int32_t pid) { return (pid == pid_xmin) ? 100.0 : 0.0; },
          [](const Vec3&) { return 500.0 * 1e38; });

      AMGOptions base_opts;
      AnisotropicAMG<Real> amg64(prob.A, base_opts);
      View1D<Real> x64("x64_s", mesh.num_cells()); fill(x64, 0.0);
      auto r64 = solve_pcg(prob.A, prob.rhs, x64, amg64, sopts);

      // Raw unscaled MixedPrecisionAMG (existing amg.cpp:538 -> overflows FP32 max 3.4e38!)
      MixedPrecisionAMG mp_raw(prob.A, base_opts);
      View1D<Real> x_raw("x_raw", mesh.num_cells()); fill(x_raw, 0.0);
      auto r_raw = solve_fgmres(prob.A, prob.rhs, x_raw, mp_raw, sopts);

      // Nullspace-preserving equilibrated FP32 Notay K-Cycle AMG + FP64 FGMRES
      KCycleOptions k4_opts;
      k4_opts.smooth_prolongation = false; k4_opts.use_kcycle = true; k4_opts.use_cheb4 = true;
      EquilibratedMixedPrecisionAMG mp_eq(prob.A, k4_opts);
      View1D<Real> x_eq("x_eq", mesh.num_cells()); fill(x_eq, 0.0);
      auto r_eq = solve_fgmres(prob.A, prob.rhs, x_eq, mp_eq, sopts);

      View1D<Real> d1("d1", mesh.num_cells()), d2("d2", mesh.num_cells());
      waxpby(1.0, x64, -1.0, x_raw, d1);
      waxpby(1.0, x64, -1.0, x_eq, d2);
      const Real e_raw = l2_norm(d1) / std::max(l2_norm(x64), 1e-30);
      const Real e_eq = l2_norm(d2) / std::max(l2_norm(x64), 1e-30);

      std::cout << "  Scaled BLM 100:1 matrix (max |A_ij| > 1e39, contrast 1e6x):\n";
      std::cout << "    FP64 Reference SA-AMG (PCG):          conv=" << (r64.converged ? "YES" : "NO ")
                << " iters=" << r64.iterations << "\n";
      std::cout << "    Unscaled MixedPrecisionAMG (amg.cpp): conv=" << (r_raw.converged ? "YES" : "NO ")
                << " iters=" << r_raw.iterations << " rel_err=" << std::scientific << std::setprecision(2) << e_raw << "\n";
      std::cout << "    Equilibrated FP32 K-Cycle (FGMRES):   conv=" << (r_eq.converged ? "YES" : "NO ")
                << " iters=" << r_eq.iterations << " rel_err=" << e_eq
                << std::fixed << " (max |A_tilde_ij| = " << std::setprecision(4) << mp_eq.max_eq_entry() << " <= 1.0!)\n";
    }

    // ------------------------------------------------------------------------
    // PART 1C: 20-Timestep Transient Sequences — Two-Tier Recycled AMG Setup
    // ------------------------------------------------------------------------
    HybridMesh mesh_tr = make_thin_wall_blm_prism_mesh(30, 30, 4, 2, 0.15, 0.15, 0.0015, 1.3);
    const int32_t pid_xmin = mesh_tr.patch_id("x_min");
    const int32_t pid_xmax = mesh_tr.patch_id("x_max");
    const int n_steps = 20;

    auto run_transient_suite = [&](const std::string& title, Real skin0, Real skin1,
                                   Real cont0, Real cont1) {
      std::cout << "\n--- " << title << " ---\n";
      std::vector<DiffusionProblem> seq(n_steps);
      for (int t = 0; t < n_steps; ++t) {
        const Real f = static_cast<Real>(t) / static_cast<Real>(n_steps - 1);
        const Real skin = skin0 + (skin1 - skin0) * f;
        const Real contrast = cont0 * std::pow(cont1 / cont0, f);
        // Smooth spatial-temporal viscosity modulation (~20% drift across 20 steps)
        auto k_cell = make_frozen_skin_mobility(mesh_tr, 0.0015, skin, contrast, 0.20, 1.0 + 0.25 * f);
        seq[t] = assemble_variable_k_fvm(
            mesh_tr, k_cell,
            [&](int32_t pid) { return pid == pid_xmin || pid == pid_xmax; },
            [&](const Vec3&, int32_t pid) { return (pid == pid_xmin) ? (100.0 + 5.0 * f) : 0.0; },
            [f](const Vec3&) { return 500.0 * (1.0 - 0.2 * f); });
      }

      AMGOptions base_opts;
      // 0) Baseline: Rebuild OpenMold SA-AMG V-cycle every step
      double b_su = 0.0, b_so = 0.0; int b_it = 0;
      std::vector<View1D<Real>> refs(n_steps);
      for (int t = 0; t < n_steps; ++t) {
        Kokkos::fence(); auto a = Clock::now();
        AnisotropicAMG<Real> amg(seq[t].A, base_opts);
        Kokkos::fence(); auto b = Clock::now();
        refs[t] = View1D<Real>("ref_t", mesh_tr.num_cells()); fill(refs[t], 0.0);
        auto r = solve_pcg(seq[t].A, seq[t].rhs, refs[t], amg, sopts);
        Kokkos::fence(); auto c = Clock::now();
        b_su += elapsed_ms(a, b); b_so += elapsed_ms(b, c); b_it += r.iterations;
      }

      // 1) Tier-1 Frozen SA-AMG + Lottes Cheb4 (adaptive rebuild when iters > 1.35 * base_it)
      KCycleOptions v4_opts;
      v4_opts.smooth_prolongation = true; v4_opts.use_kcycle = false; v4_opts.use_cheb4 = true;
      double t1_su = 0.0, t1_so = 0.0; int t1_it = 0, t1_reb = 0, t1_base = 10; Real t1_err = 0.0;
      std::unique_ptr<NotayKCycleAMG<Real>> c_v4;
      for (int t = 0; t < n_steps; ++t) {
        Kokkos::fence(); auto a = Clock::now();
        if (!c_v4) { c_v4 = std::make_unique<NotayKCycleAMG<Real>>(seq[t].A, v4_opts); t1_reb++; }
        Kokkos::fence(); auto b = Clock::now();
        View1D<Real> x("x1", mesh_tr.num_cells()); fill(x, 0.0);
        auto r = solve_pcg(seq[t].A, seq[t].rhs, x, *c_v4, sopts);
        Kokkos::fence(); auto c = Clock::now();
        t1_su += elapsed_ms(a, b); t1_so += elapsed_ms(b, c); t1_it += r.iterations;
        if (t == 0) t1_base = std::max(r.iterations, 8);
        if (r.iterations > static_cast<int>(std::ceil(1.5 * t1_base))) c_v4.reset();
        View1D<Real> d("d", mesh_tr.num_cells()); waxpby(1.0, refs[t], -1.0, x, d);
        t1_err = std::max(t1_err, l2_norm(d) / std::max(l2_norm(refs[t]), 1e-30));
      }

      // 2) Tier-1 + Tier-2 Adaptive Notay AGMG K-Cycle + Lottes Cheb4
      //    - Reuse frozen preconditioner while iters <= 1.35 * base
      //    - Trigger O(nnz) Tier-2 numeric Re-Galerkin if iters > 1.35 * base
      //    - Trigger Tier-3 full re-aggregation ONLY if numeric refresh still has iters > 1.8 * base!
      KCycleOptions k4_opts;
      k4_opts.smooth_prolongation = false; k4_opts.use_kcycle = true; k4_opts.use_cheb4 = true;
      double t2_su = 0.0, t2_so = 0.0; int t2_it = 0, t2_full = 0, t2_num = 0, t2_base = 12; Real t2_err = 0.0;
      std::unique_ptr<NotayKCycleAMG<Real>> c_k4;
      bool need_num = false, need_full = true;
      for (int t = 0; t < n_steps; ++t) {
        Kokkos::fence(); auto a = Clock::now();
        if (need_full) {
          c_k4 = std::make_unique<NotayKCycleAMG<Real>>(seq[t].A, k4_opts);
          t2_full++; need_full = false; need_num = false;
        } else if (need_num) {
          c_k4->recycle_numeric_setup(seq[t].A);
          t2_num++; need_num = false;
        }
        Kokkos::fence(); auto b = Clock::now();
        View1D<Real> x("x2", mesh_tr.num_cells()); fill(x, 0.0);
        auto r = solve_fcg(seq[t].A, seq[t].rhs, x, *c_k4, sopts, 5);
        Kokkos::fence(); auto c = Clock::now();
        t2_su += elapsed_ms(a, b); t2_so += elapsed_ms(b, c); t2_it += r.iterations;
        if (t == 0) t2_base = std::max(r.iterations, 10);
        if (r.iterations > static_cast<int>(std::ceil(1.8 * t2_base))) need_full = true;
        else if (r.iterations > static_cast<int>(std::ceil(1.35 * t2_base))) need_num = true;
        View1D<Real> d("d", mesh_tr.num_cells()); waxpby(1.0, refs[t], -1.0, x, d);
        t2_err = std::max(t2_err, l2_norm(d) / std::max(l2_norm(refs[t]), 1e-30));
      }

      // 3) Same Two-Tier Adaptive Notay AGMG K-Cycle + Warm-Starting x^t = x^{t-1}
      double t3_su = 0.0, t3_so = 0.0; int t3_it = 0, t3_full = 0, t3_num = 0, t3_base = 12; Real t3_err = 0.0;
      std::unique_ptr<NotayKCycleAMG<Real>> c_ws;
      View1D<Real> x_ws("x_ws", mesh_tr.num_cells()); fill(x_ws, 0.0);
      need_num = false; need_full = true;
      for (int t = 0; t < n_steps; ++t) {
        Kokkos::fence(); auto a = Clock::now();
        if (need_full) {
          c_ws = std::make_unique<NotayKCycleAMG<Real>>(seq[t].A, k4_opts);
          t3_full++; need_full = false; need_num = false;
        } else if (need_num) {
          c_ws->recycle_numeric_setup(seq[t].A);
          t3_num++; need_num = false;
        }
        Kokkos::fence(); auto b = Clock::now();
        auto r = solve_fcg(seq[t].A, seq[t].rhs, x_ws, *c_ws, sopts, 5);
        Kokkos::fence(); auto c = Clock::now();
        t3_su += elapsed_ms(a, b); t3_so += elapsed_ms(b, c); t3_it += r.iterations;
        if (t == 0) t3_base = std::max(r.iterations, 10);
        if (r.iterations > static_cast<int>(std::ceil(1.8 * t3_base))) need_full = true;
        else if (r.iterations > static_cast<int>(std::ceil(1.35 * t3_base))) need_num = true;
        View1D<Real> d("d", mesh_tr.num_cells()); waxpby(1.0, refs[t], -1.0, x_ws, d);
        t3_err = std::max(t3_err, l2_norm(d) / std::max(l2_norm(refs[t]), 1e-30));
      }

      const double b_tot = b_su + b_so;
      std::cout << "  Strategy                                | Setups | TotIt | Setup(ms) | Solve(ms) | Total(ms) | SetupSpd | TotSpd | MaxErr\n";
      std::cout << "  ----------------------------------------+--------+-------+-----------+-----------+-----------+----------+--------+--------\n";
      auto prt = [&](const std::string& lbl, const std::string& ss, int it, double su, double so, Real err) {
        const double tot = su + so;
        std::cout << "  " << std::left << std::setw(39) << lbl << " | "
                  << std::right << std::setw(6) << ss << " | " << std::setw(5) << it << " | "
                  << std::setw(9) << std::setprecision(2) << su << " | " << std::setw(9) << so << " | "
                  << std::setw(9) << tot << " | " << std::setw(7) << (b_su / std::max(su, 1e-6)) << "x | "
                  << std::setw(5) << (b_tot / std::max(tot, 1e-6)) << "x | "
                  << std::scientific << std::setprecision(1) << err << std::fixed << "\n";
      };
      prt("Baseline: Rebuild SA-AMG every step", "20", b_it, b_su, b_so, 0.0);
      prt("SA-AMG + Cheb4 + Adaptive Frozen Reuse", std::to_string(t1_reb), t1_it, t1_su, t1_so, t1_err);
      prt("Two-Tier Notay AGMG K + Cheb4", std::to_string(t2_full) + "+" + std::to_string(t2_num) + "n", t2_it, t2_su, t2_so, t2_err);
      prt("Two-Tier AGMG K + Cheb4 + WarmStart x", std::to_string(t3_full) + "+" + std::to_string(t3_num) + "n", t3_it, t3_su, t3_so, t3_err);
    };

    run_transient_suite("PART 1C-i: 20-Step Smooth Viscosity Drift (skin 14%->16%, contrast 1e5->1.5e5x)",
                        0.14, 0.16, 1e5, 1.5e5);
    run_transient_suite("PART 1C-ii: 20-Step Aggressive Frozen-Skin Growth (skin 8%->28%, contrast 1e4->2e5x)",
                        0.08, 0.28, 1e4, 2e5);
  }
  Kokkos::finalize();
  return 0;
}
