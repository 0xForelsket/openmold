#include <openmold/fem/warpage_solver.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace openmold::fem {

namespace {

// ============================================================================
// VTK Local Face Tables (matching core/mesh/src/mesh.cpp exactly)
// ============================================================================

std::vector<std::vector<Index>> extract_cell_local_faces(mesh::CellType type, const Index* cn) {
  switch (type) {
    case mesh::CellType::Tet:
      return {
          {cn[0], cn[2], cn[1]},
          {cn[0], cn[1], cn[3]},
          {cn[1], cn[2], cn[3]},
          {cn[2], cn[0], cn[3]},
      };
    case mesh::CellType::Hex:
      return {
          {cn[0], cn[3], cn[2], cn[1]},
          {cn[4], cn[5], cn[6], cn[7]},
          {cn[0], cn[1], cn[5], cn[4]},
          {cn[1], cn[2], cn[6], cn[5]},
          {cn[2], cn[3], cn[7], cn[6]},
          {cn[3], cn[0], cn[4], cn[7]},
      };
    case mesh::CellType::Prism:
      return {
          {cn[0], cn[2], cn[1]},
          {cn[3], cn[4], cn[5]},
          {cn[0], cn[1], cn[4], cn[3]},
          {cn[1], cn[2], cn[5], cn[4]},
          {cn[2], cn[0], cn[3], cn[5]},
      };
    case mesh::CellType::Pyramid:
      return {
          {cn[0], cn[3], cn[2], cn[1]},
          {cn[0], cn[1], cn[4]},
          {cn[1], cn[2], cn[4]},
          {cn[2], cn[3], cn[4]},
          {cn[3], cn[0], cn[4]},
      };
  }
  return {};
}

// Match boundary face f of HybridMesh to its exact list of corner node IDs.
std::vector<Index> get_boundary_face_nodes(
    const mesh::HybridMesh& mesh,
    Index f,
    const Vec3& target_fc) {
  const auto& ctypes = mesh.host_cell_types();
  const auto& coff = mesh.host_cell_node_offsets();
  const auto& cnodes = mesh.host_cell_nodes();
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();

  const Index owner = mesh.host_face_owner()[f];
  const auto type = static_cast<mesh::CellType>(ctypes[owner]);
  const Index* cn = &cnodes[coff[owner]];
  auto lfaces = extract_cell_local_faces(type, cn);

  int best_idx = 0;
  Real best_d2 = std::numeric_limits<Real>::max();
  for (int i = 0; i < static_cast<int>(lfaces.size()); ++i) {
    Vec3 c{0.0, 0.0, 0.0};
    for (Index nid : lfaces[i]) c += Vec3{nx[nid], ny[nid], nz[nid]};
    c = c / static_cast<Real>(lfaces[i].size());
    const Real d2 = norm2(c - target_fc);
    if (d2 < best_d2) {
      best_d2 = d2;
      best_idx = i;
    }
  }
  return lfaces[best_idx];
}

// ============================================================================
// Host CSR Builder & Sparse Matrix Operations
// ============================================================================

struct HostCSR {
  Index n{0};
  std::vector<Offset> rp;
  std::vector<Index> ci;
  std::vector<Real> val;

  void spmv(const std::vector<Real>& x, std::vector<Real>& y) const {
    y.assign(n, 0.0);
    for (Index i = 0; i < n; ++i) {
      Real s = 0.0;
      for (Offset k = rp[i]; k < rp[i + 1]; ++k) s += val[k] * x[ci[k]];
      y[i] = s;
    }
  }

  Real average_free_diagonal(const std::vector<uint8_t>& fixed) const {
    Real sum = 0.0;
    Index cnt = 0;
    for (Index i = 0; i < n; ++i) {
      if (fixed[i]) continue;
      for (Offset k = rp[i]; k < rp[i + 1]; ++k) {
        if (ci[k] == i) {
          sum += std::abs(val[k]);
          ++cnt;
          break;
        }
      }
    }
    return (cnt > 0 && sum > 0.0) ? (sum / static_cast<Real>(cnt)) : 1.0;
  }
};

class TripletAssembler {
 public:
  explicit TripletAssembler(Index n_dofs) : n_(n_dofs), rows_(n_dofs) {}

  void add(Index r, Index c, Real v) {
    if (v == 0.0) return;
    rows_[r].emplace_back(c, v);
  }

  void add_dense(const std::vector<Index>& dofs, const std::vector<Real>& Ke) {
    const int nd = static_cast<int>(dofs.size());
    for (int i = 0; i < nd; ++i) {
      const Index ri = dofs[i];
      auto& row = rows_[ri];
      const int base = i * nd;
      for (int j = 0; j < nd; ++j) {
        const Real v = Ke[base + j];
        if (v != 0.0) row.emplace_back(dofs[j], v);
      }
    }
  }

  void add_rank1(const std::vector<std::pair<Index, Real>>& vec, Real weight) {
    if (weight == 0.0) return;
    for (const auto& [ri, vi] : vec) {
      const Real wvi = weight * vi;
      auto& row = rows_[ri];
      for (const auto& [cj, vj] : vec) {
        row.emplace_back(cj, wvi * vj);
      }
    }
  }

  HostCSR finalize() {
    HostCSR A;
    A.n = n_;
    A.rp.assign(n_ + 1, 0);

    size_t est_nnz = 0;
    for (Index i = 0; i < n_; ++i) est_nnz += rows_[i].size();
    A.ci.reserve(est_nnz);
    A.val.reserve(est_nnz);

    for (Index i = 0; i < n_; ++i) {
      auto& r = rows_[i];
      // Ensure diagonal entry always exists for Dirichlet enforcement / AMG.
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
          A.ci.push_back(col);
          A.val.push_back(sum);
        }
      }
      A.rp[i + 1] = static_cast<Offset>(A.ci.size());
    }
    return A;
  }

 private:
  Index n_{0};
  std::vector<std::vector<std::pair<Index, Real>>> rows_;
};

// Apply exact symmetric Dirichlet BCs to CSR matrix A and RHS b.
void apply_dirichlet_symmetric(
    HostCSR& A,
    std::vector<Real>& b,
    const std::vector<uint8_t>& fixed,
    const std::vector<Real>& fixed_val,
    Real diag_scale) {
  const Index n = A.n;
  // Pass 1: Move fixed columns to RHS for free rows.
  for (Index i = 0; i < n; ++i) {
    if (fixed[i]) continue;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
      const Index j = A.ci[k];
      if (fixed[j]) {
        b[i] -= A.val[k] * fixed_val[j];
        A.val[k] = 0.0;
      }
    }
  }
  // Pass 2: Replace fixed rows with diag_scale * x_i = diag_scale * fixed_val[i].
  for (Index i = 0; i < n; ++i) {
    if (!fixed[i]) continue;
    for (Offset k = A.rp[i]; k < A.rp[i + 1]; ++k) {
      A.val[k] = (A.ci[k] == i) ? diag_scale : 0.0;
    }
    b[i] = diag_scale * fixed_val[i];
  }
}

// Zero out constrained rows and columns of geometric stiffness matrix K_G.
void apply_dirichlet_zero_matrix(HostCSR& G, const std::vector<uint8_t>& fixed) {
  for (Index i = 0; i < G.n; ++i) {
    if (fixed[i]) {
      for (Offset k = G.rp[i]; k < G.rp[i + 1]; ++k) G.val[k] = 0.0;
    } else {
      for (Offset k = G.rp[i]; k < G.rp[i + 1]; ++k) {
        if (fixed[G.ci[k]]) G.val[k] = 0.0;
      }
    }
  }
}

// ============================================================================
// Reverse Cuthill-McKee (RCM) Skyline / Profile Symmetric LDL^T Direct Solver
// ============================================================================

class ProfileLDLT {
 public:
  bool factorize(const HostCSR& A) {
    n_ = A.n;
    if (n_ == 0) return true;

    // Build nodal (3-DOF block) adjacency graph if n_ % 3 == 0 for fast RCM bandwidth reduction.
    perm_.resize(n_);
    inv_perm_.resize(n_);
    compute_rcm_ordering(A);

    // Compute skyline row start indices in reordered system.
    first_col_.resize(n_);
    for (Index new_i = 0; new_i < n_; ++new_i) {
      const Index old_i = perm_[new_i];
      Index min_c = new_i;
      for (Offset k = A.rp[old_i]; k < A.rp[old_i + 1]; ++k) {
        if (A.val[k] == 0.0) continue;
        const Index new_j = inv_perm_[A.ci[k]];
        if (new_j < min_c) min_c = new_j;
      }
      first_col_[new_i] = min_c;
    }

    row_off_.assign(n_ + 1, 0);
    for (Index i = 0; i < n_; ++i) {
      row_off_[i + 1] = row_off_[i] + static_cast<Offset>(i - first_col_[i]);
    }

    L_.assign(static_cast<size_t>(row_off_[n_]), 0.0);
    D_.assign(n_, 0.0);

    // Populate lower triangle and diagonal from A.
    for (Index new_i = 0; new_i < n_; ++new_i) {
      const Index old_i = perm_[new_i];
      const Index fc = first_col_[new_i];
      const Offset off = row_off_[new_i];
      for (Offset k = A.rp[old_i]; k < A.rp[old_i + 1]; ++k) {
        const Index new_j = inv_perm_[A.ci[k]];
        if (new_j == new_i) {
          D_[new_i] = A.val[k];
        } else if (new_j < new_i && new_j >= fc) {
          L_[off + (new_j - fc)] = A.val[k];
        }
      }
    }

    // In-place skyline Crout/Cholesky LDL^T factorization.
    std::vector<Real> v_buf(n_, 0.0);
    for (Index i = 0; i < n_; ++i) {
      const Index fc_i = first_col_[i];
      const Offset off_i = row_off_[i];

      // Compute v[j] = L[i, j] * D[j] for j in [fc_i, i).
      for (Index j = fc_i; j < i; ++j) {
        Real sum = L_[off_i + (j - fc_i)];
        const Index fc_j = first_col_[j];
        const Index k_start = std::max(fc_i, fc_j);
        const Offset off_j = row_off_[j];
        for (Index k = k_start; k < j; ++k) {
          sum -= L_[off_j + (k - fc_j)] * v_buf[k];
        }
        v_buf[j] = sum;
        const Real dj = D_[j];
        L_[off_i + (j - fc_i)] = (std::abs(dj) > 1e-30) ? (sum / dj) : 0.0;
      }

      Real diag = D_[i];
      for (Index j = fc_i; j < i; ++j) {
        diag -= L_[off_i + (j - fc_i)] * v_buf[j];
      }
      if (!std::isfinite(diag)) return false;
      if (std::abs(diag) < 1e-30) {
        diag = (diag >= 0.0) ? 1e-30 : -1e-30;
      }
      D_[i] = diag;
    }

    factored_ = true;
    return true;
  }

  void solve(const std::vector<Real>& b, std::vector<Real>& x) const {
    std::vector<Real> y(n_, 0.0);
    for (Index i = 0; i < n_; ++i) y[i] = b[perm_[i]];

    // Forward substitution: L * z = y
    for (Index i = 0; i < n_; ++i) {
      const Index fc_i = first_col_[i];
      const Offset off_i = row_off_[i];
      Real sum = y[i];
      for (Index j = fc_i; j < i; ++j) {
        sum -= L_[off_i + (j - fc_i)] * y[j];
      }
      y[i] = sum;
    }

    // Diagonal scaling: D * w = z
    for (Index i = 0; i < n_; ++i) {
      y[i] /= D_[i];
    }

    // Backward substitution: L^T * p = w
    for (Index i = n_ - 1; i >= 0; --i) {
      const Index fc_i = first_col_[i];
      const Offset off_i = row_off_[i];
      const Real yi = y[i];
      if (yi == 0.0) continue;
      for (Index j = fc_i; j < i; ++j) {
        y[j] -= L_[off_i + (j - fc_i)] * yi;
      }
    }

    x.resize(n_);
    for (Index i = 0; i < n_; ++i) x[perm_[i]] = y[i];
  }

  bool is_factored() const { return factored_; }

 private:
  void compute_rcm_ordering(const HostCSR& A) {
    // Coarsen to 3-DOF nodal graph when divisible by 3.
    const bool block3 = (n_ % 3 == 0);
    const Index nb = block3 ? (n_ / 3) : n_;
    std::vector<std::vector<Index>> adj(nb);

    if (block3) {
      for (Index br = 0; br < nb; ++br) {
        auto& nbrs = adj[br];
        for (int d = 0; d < 3; ++d) {
          const Index row = 3 * br + d;
          for (Offset k = A.rp[row]; k < A.rp[row + 1]; ++k) {
            const Index bc = A.ci[k] / 3;
            if (bc != br) nbrs.push_back(bc);
          }
        }
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
      }
    } else {
      for (Index r = 0; r < nb; ++r) {
        for (Offset k = A.rp[r]; k < A.rp[r + 1]; ++k) {
          if (A.ci[k] != r) adj[r].push_back(A.ci[k]);
        }
      }
    }

    std::vector<uint8_t> visited(nb, 0);
    std::vector<Index> order;
    order.reserve(nb);
    std::queue<Index> q;

    // Sort adjacency lists by ascending vertex degree for Cuthill-McKee.
    for (Index i = 0; i < nb; ++i) {
      std::sort(adj[i].begin(), adj[i].end(), [&](Index a, Index b) {
        return adj[a].size() < adj[b].size();
      });
    }

    for (Index start = 0; start < nb; ++start) {
      if (visited[start]) continue;
      // Find minimum-degree unvisited node in this connected component (pseudo-peripheral start).
      Index best_s = start;
      size_t best_deg = adj[start].size();
      for (Index u = start + 1; u < nb; ++u) {
        if (!visited[u] && adj[u].size() < best_deg) {
          best_deg = adj[u].size();
          best_s = u;
        }
      }
      visited[best_s] = 1;
      q.push(best_s);
      while (!q.empty()) {
        const Index u = q.front();
        q.pop();
        order.push_back(u);
        for (Index v : adj[u]) {
          if (!visited[v]) {
            visited[v] = 1;
            q.push(v);
          }
        }
      }
    }

    // Reverse for Reverse Cuthill-McKee (minimizes skyline profile!).
    std::reverse(order.begin(), order.end());

    if (block3) {
      for (Index bi = 0; bi < nb; ++bi) {
        const Index old_b = order[bi];
        for (int d = 0; d < 3; ++d) {
          perm_[3 * bi + d] = 3 * old_b + d;
          inv_perm_[3 * old_b + d] = 3 * bi + d;
        }
      }
    } else {
      for (Index i = 0; i < nb; ++i) {
        perm_[i] = order[i];
        inv_perm_[order[i]] = i;
      }
    }
  }

  Index n_{0};
  bool factored_{false};
  std::vector<Index> perm_;
  std::vector<Index> inv_perm_;
  std::vector<Index> first_col_;
  std::vector<Offset> row_off_;
  std::vector<Real> L_;
  std::vector<Real> D_;
};

// ============================================================================
// Linear System Dispatcher (AnisotropicAMG + PCG with RCM LDL^T Fallback)
// ============================================================================

struct LinearSolveInfo {
  bool converged{false};
  int iterations{0};
  Real rel_residual{0.0};
  std::string solver_name;
};

Real vec_norm2(const std::vector<Real>& v) {
  Real s = 0.0;
  for (Real x : v) s += x * x;
  return std::sqrt(s);
}

Real vec_dot(const std::vector<Real>& a, const std::vector<Real>& b) {
  Real s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

Real compute_relative_residual(
    const HostCSR& A, const std::vector<Real>& x, const std::vector<Real>& b) {
  std::vector<Real> Ax;
  A.spmv(x, Ax);
  Real r2 = 0.0;
  Real b2 = 0.0;
  for (Index i = 0; i < A.n; ++i) {
    const Real r = b[i] - Ax[i];
    r2 += r * r;
    b2 += b[i] * b[i];
  }
  const Real bn = std::max(std::sqrt(b2), 1e-30);
  return std::sqrt(r2) / bn;
}

LinearSolveInfo solve_linear_system(
    const HostCSR& A_h,
    const std::vector<Real>& b_h,
    std::vector<Real>& x_h,
    const WarpageSolverOptions& opts) {
  const Index n = A_h.n;
  x_h.assign(n, 0.0);

  if (vec_norm2(b_h) <= 1e-30) {
    return {true, 0, 0.0, "ZeroRHS"};
  }

  // Try Kokkos AnisotropicAMG + PCG when requested (AMG_PCG or Auto).
  if (opts.linear_solver == LinearSolverType::AMG_PCG ||
      opts.linear_solver == LinearSolverType::Auto) {
    try {
      linalg::CSRMatrix<Real> A_dev =
          linalg::CSRMatrix<Real>::from_host(n, n, A_h.rp, A_h.ci, A_h.val);
      View1D<Real> b_dev("fem_b", n);
      View1D<Real> x_dev("fem_x", n);
      auto b_m = Kokkos::create_mirror_view(b_dev);
      for (Index i = 0; i < n; ++i) b_m(i) = b_h[i];
      Kokkos::deep_copy(b_dev, b_m);
      linalg::fill(x_dev, 0.0);

      // For coupled 3-DOF vector elasticity matrices (which have mixed-sign off-diagonals),
      // unsmoothed pairwise aggregation guarantees strictly SPD Galerkin coarse operators.
      linalg::AMGOptions amg_cfg = opts.amg_opts;
      linalg::SolverOptions krylov_cfg = opts.krylov_opts;
      if (opts.linear_solver == LinearSolverType::Auto) {
        amg_cfg.smooth_prolongation = false;
        if (n <= 8000) {
          krylov_cfg.max_iters = std::min(krylov_cfg.max_iters, 200);
        }
      }
      linalg::AnisotropicAMG<Real> amg(A_dev, amg_cfg);
      const linalg::SolveResult sr =
          linalg::solve_pcg(A_dev, b_dev, x_dev, amg, krylov_cfg);

      auto x_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, x_dev);
      for (Index i = 0; i < n; ++i) x_h[i] = x_m(i);

      const Real true_res = compute_relative_residual(A_h, x_h, b_h);
      if (std::isfinite(true_res) && true_res <= std::max(opts.krylov_opts.rel_tol * 10.0, 1e-9)) {
        return {true, sr.iterations, true_res, "AnisotropicAMG+PCG"};
      }
      if (opts.linear_solver == LinearSolverType::AMG_PCG) {
        return {sr.converged, sr.iterations, true_res, "AnisotropicAMG+PCG"};
      }
    } catch (...) {
      if (opts.linear_solver == LinearSolverType::AMG_PCG) throw;
    }
  }

  // RCM Skyline Symmetric LDL^T Direct Solver (exact to machine precision even at kappa ~ 1e10).
  ProfileLDLT ldlt;
  const bool ok = ldlt.factorize(A_h);
  if (ok) {
    ldlt.solve(b_h, x_h);
    const Real true_res = compute_relative_residual(A_h, x_h, b_h);
    return {std::isfinite(true_res) && true_res < 1e-6, 1, true_res, "RCM-Profile-LDLT"};
  }
  return {false, 0, 1.0, "Failed"};
}

// ============================================================================
// Small Dense Symmetric Jacobi Eigensolver (for p x p Rayleigh-Ritz in Subspace Iter)
// ============================================================================

void jacobi_symmetric_eigen(
    int n, std::vector<Real>& A, std::vector<Real>& eigvals, std::vector<Real>& eigvecs) {
  eigvecs.assign(n * n, 0.0);
  for (int i = 0; i < n; ++i) eigvecs[i * n + i] = 1.0;

  const int max_sweeps = 100;
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    Real max_off = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        max_off = std::max(max_off, std::abs(A[i * n + j]));
      }
    }
    if (max_off < 1e-14) break;

    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const Real apq = A[p * n + q];
        if (std::abs(apq) < 1e-16) continue;
        const Real app = A[p * n + p];
        const Real aqq = A[q * n + q];
        const Real tau = (aqq - app) / (2.0 * apq);
        const Real t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                    : (-1.0 / (-tau + std::hypot(1.0, tau)));
        const Real c = 1.0 / std::hypot(1.0, t);
        const Real s = t * c;

        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = A[q * n + p] = 0.0;

        for (int k = 0; k < n; ++k) {
          if (k == p || k == q) continue;
          const Real akp = A[k * n + p];
          const Real akq = A[k * n + q];
          A[k * n + p] = A[p * n + k] = c * akp - s * akq;
          A[k * n + q] = A[q * n + k] = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          const Real vkp = eigvecs[k * n + p];
          const Real vkq = eigvecs[k * n + q];
          eigvecs[k * n + p] = c * vkp - s * vkq;
          eigvecs[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }

  eigvals.resize(n);
  for (int i = 0; i < n; ++i) eigvals[i] = A[i * n + i];
}

// ============================================================================
// Boundary Condition & External Load Assembly Helpers
// ============================================================================

struct BoundarySetup {
  std::vector<uint8_t> fixed;
  std::vector<Real> fixed_val;
  std::array<Index, 3> stab_nodes{-1, -1, -1};
  // Optional oblique 3-2-1 kinematic stabilization constraints (node, unit_dir).
  std::vector<std::pair<Index, Vec3>> penalty_constraints;
};

BoundarySetup build_boundary_setup(
    const std::vector<Real>& nx,
    const std::vector<Real>& ny,
    const std::vector<Real>& nz,
    const std::function<std::vector<Index>(const std::string&)>& get_patch_nodes,
    const WarpageProblem& problem,
    bool auto_321) {
  const Index n_nodes = static_cast<Index>(nx.size());
  const Index n_dofs = 3 * n_nodes;

  BoundarySetup bs;
  bs.fixed.assign(n_dofs, 0);
  bs.fixed_val.assign(n_dofs, 0.0);

  bool any_bc = false;
  for (const auto& bc : problem.dirichlet_bcs) {
    if (bc.node < 0 || bc.node >= n_nodes || bc.component < 0 || bc.component > 2) {
      throw std::out_of_range("DirichletBC node or component out of range");
    }
    const Index dof = 3 * bc.node + bc.component;
    bs.fixed[dof] = 1;
    bs.fixed_val[dof] = bc.value;
    any_bc = true;
  }

  for (const auto& pbc : problem.patch_bcs) {
    const auto pnodes = get_patch_nodes(pbc.patch_name);
    for (Index nid : pnodes) {
      if (pbc.fix_x) { bs.fixed[3 * nid + 0] = 1; bs.fixed_val[3 * nid + 0] = pbc.value.x; any_bc = true; }
      if (pbc.fix_y) { bs.fixed[3 * nid + 1] = 1; bs.fixed_val[3 * nid + 1] = pbc.value.y; any_bc = true; }
      if (pbc.fix_z) { bs.fixed[3 * nid + 2] = 1; bs.fixed_val[3 * nid + 2] = pbc.value.z; any_bc = true; }
    }
  }

  // Automatic 3-2-1 kinematic stabilization when no essential BCs are specified.
  if (!any_bc && auto_321 && n_nodes >= 3) {
    bs.stab_nodes = WarpageSolver::select_321_nodes(nx, ny, nz);
    const Index p0 = bs.stab_nodes[0];
    const Index p1 = bs.stab_nodes[1];
    const Index p2 = bs.stab_nodes[2];

    // Node p0: constrain all 3 translations (ux = uy = uz = 0).
    for (int d = 0; d < 3; ++d) {
      bs.fixed[3 * p0 + d] = 1;
      bs.fixed_val[3 * p0 + d] = 0.0;
    }

    const Vec3 x0{nx[p0], ny[p0], nz[p0]};
    const Vec3 x1{nx[p1], ny[p1], nz[p1]};
    const Vec3 x2{nx[p2], ny[p2], nz[p2]};

    const Vec3 d1 = x1 - x0;
    const Real l1 = norm(d1);
    if (l1 > 1e-15) {
      const Vec3 e1 = d1 / l1;
      const Vec3 cr = cross(e1, x2 - x0);
      const Real l3 = norm(cr);
      if (l3 > 1e-15) {
        const Vec3 e3 = cr / l3;
        const Vec3 e2 = cross(e3, e1);

        auto try_axis_bc = [&](Index nid, const Vec3& dir) {
          if (std::abs(dir.x) > 1.0 - 1e-10) {
            bs.fixed[3 * nid + 0] = 1; bs.fixed_val[3 * nid + 0] = 0.0;
          } else if (std::abs(dir.y) > 1.0 - 1e-10) {
            bs.fixed[3 * nid + 1] = 1; bs.fixed_val[3 * nid + 1] = 0.0;
          } else if (std::abs(dir.z) > 1.0 - 1e-10) {
            bs.fixed[3 * nid + 2] = 1; bs.fixed_val[3 * nid + 2] = 0.0;
          } else {
            bs.penalty_constraints.emplace_back(nid, dir);
          }
        };

        // Node p1: constrain the 2 directions orthogonal to e1 (free expansion along e1!).
        try_axis_bc(p1, e2);
        try_axis_bc(p1, e3);
        // Node p2: constrain the 1 direction normal to plane (p0, p1, p2) (free in-plane expansion!).
        try_axis_bc(p2, e3);
      }
    }
  }

  return bs;
}

void add_external_loads(
    const mesh::HybridMesh& mesh,
    const WarpageProblem& problem,
    std::vector<Real>& f_ext) {
  const Index n_nodes = mesh.num_nodes();
  for (const auto& nf : problem.nodal_forces) {
    if (nf.node < 0 || nf.node >= n_nodes) {
      throw std::out_of_range("NodalForce node index out of range");
    }
    f_ext[3 * nf.node + 0] += nf.force.x;
    f_ext[3 * nf.node + 1] += nf.force.y;
    f_ext[3 * nf.node + 2] += nf.force.z;
  }

  if (problem.patch_tractions.empty()) return;

  auto fc_x = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
  auto fc_y = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
  auto fc_z = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);
  auto f_area = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_area);
  const auto& f_patch = mesh.host_face_patch();

  for (const auto& pt : problem.patch_tractions) {
    const int32_t pid = mesh.patch_id(pt.patch_name);
    if (pid < 0) continue;
    for (Index f = mesh.num_interior_faces(); f < mesh.num_faces(); ++f) {
      if (f_patch[f] != pid) continue;
      const Vec3 fc{fc_x(f), fc_y(f), fc_z(f)};
      const auto fnodes = get_boundary_face_nodes(mesh, f, fc);
      const Real area = f_area(f);
      const Real share = area / static_cast<Real>(fnodes.size());
      for (Index nid : fnodes) {
        f_ext[3 * nid + 0] += share * pt.traction.x;
        f_ext[3 * nid + 1] += share * pt.traction.y;
        f_ext[3 * nid + 2] += share * pt.traction.z;
      }
    }
  }
}

void add_oblique_321_penalties(
    TripletAssembler& K_asm,
    const BoundarySetup& bs,
    Real penalty_scale) {
  for (const auto& [nid, dir] : bs.penalty_constraints) {
    const Real d[3] = {dir.x, dir.y, dir.z};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        K_asm.add(3 * nid + a, 3 * nid + b, penalty_scale * d[a] * d[b]);
      }
    }
  }
}

void add_oblique_321_internal_force(
    const BoundarySetup& bs,
    Real penalty_scale,
    const std::vector<Real>& u,
    std::vector<Real>& f_int) {
  for (const auto& [nid, dir] : bs.penalty_constraints) {
    const Real du = dir.x * u[3 * nid + 0] + dir.y * u[3 * nid + 1] + dir.z * u[3 * nid + 2];
    const Real pen = penalty_scale * du;
    f_int[3 * nid + 0] += pen * dir.x;
    f_int[3 * nid + 1] += pen * dir.y;
    f_int[3 * nid + 2] += pen * dir.z;
  }
}

// Assemble linear stiffness K and thermal/residual RHS f_load on a HybridMesh (with Tet F-bar).
void assemble_linear_hybrid(
    const mesh::HybridMesh& mesh,
    const WarpageProblem& problem,
    const ElementOptions& elem_opts,
    TripletAssembler& K_asm,
    std::vector<Real>& f_rhs) {
  const Index n_nodes = mesh.num_nodes();
  const Index n_cells = mesh.num_cells();
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const auto& ctypes = mesh.host_cell_types();
  const auto& coff = mesh.host_cell_node_offsets();
  const auto& cnodes = mesh.host_cell_nodes();

  const bool has_sigma0 = (static_cast<Index>(problem.cell_sigma0.size()) == n_cells);

  // Nodal-averaged F-bar accumulators for 4-node Tets.
  bool any_tet_fbar = false;
  std::vector<Real> nodal_vol;
  std::vector<Real> nodal_K_weighted;
  std::vector<Real> nodal_ev0_weighted;
  std::vector<std::unordered_map<Index, Real>> nodal_bv;

  for (Index c = 0; c < n_cells; ++c) {
    const auto type = static_cast<mesh::CellType>(ctypes[c]);
    const Offset beg = coff[c];
    const Offset end = coff[c + 1];
    const int nn = static_cast<int>(end - beg);
    const Index* cn = &cnodes[beg];

    Vec3 coords[8];
    std::vector<Index> dofs(3 * nn);
    for (int a = 0; a < nn; ++a) {
      const Index nid = cn[a];
      coords[a] = {nx[nid], ny[nid], nz[nid]};
      dofs[3 * a + 0] = 3 * nid + 0;
      dofs[3 * a + 1] = 3 * nid + 1;
      dofs[3 * a + 2] = 3 * nid + 2;
    }

    const Mat66& C = problem.cell_C[c];
    const Vec6& eps0 = problem.cell_eps0[c];
    const Vec6 sig0 = has_sigma0 ? problem.cell_sigma0[c] : zero_vec6();

    LinearElementResult er;
    if (type == mesh::CellType::Prism) {
      er = compute_prism6_linear(coords, C, eps0, sig0, elem_opts);
    } else if (type == mesh::CellType::Hex) {
      er = compute_hex8_linear(coords, C, eps0, sig0, elem_opts);
    } else if (type == mesh::CellType::Tet) {
      if (elem_opts.tet_fbar) {
        if (!any_tet_fbar) {
          any_tet_fbar = true;
          nodal_vol.assign(n_nodes, 0.0);
          nodal_K_weighted.assign(n_nodes, 0.0);
          nodal_ev0_weighted.assign(n_nodes, 0.0);
          nodal_bv.resize(n_nodes);
        }
        er = compute_tet4_linear(coords, C, eps0, sig0, /*deviatoric_only=*/true);

        Real vol = 0.0;
        std::array<Real, 12> bv{};
        compute_tet4_volumetric_gradient(coords, vol, bv);
        const Real K_eff = (C[0] + C[1] + C[2] + C[6] + C[7] + C[8] + C[12] + C[13] + C[14]) / 9.0;
        const Real G_eff = (C[3 * 6 + 3] + C[4 * 6 + 4] + C[5 * 6 + 5]) / 3.0;
        const Real K_stab = std::min(elem_opts.tet_fbar_stab * G_eff, 0.25 * K_eff);
        const Real K_nodal = std::max(K_eff - K_stab, 0.0);
        const Real ev0 = eps0[0] + eps0[1] + eps0[2];

        // Local shear-scaled volumetric stabilization (preserves exact patch test!).
        if (K_stab > 0.0) {
          for (int i = 0; i < 12; ++i) {
            er.f_load[i] += vol * K_stab * ev0 * bv[i];
            for (int j = 0; j < 12; ++j) {
              er.K[i * 12 + j] += vol * K_stab * bv[i] * bv[j];
            }
          }
        }

        // Accumulate dual-cell nodal volumetric strain operators.
        const Real w = 0.25 * vol;
        for (int a = 0; a < 4; ++a) {
          const Index nid = cn[a];
          nodal_vol[nid] += w;
          nodal_K_weighted[nid] += w * K_nodal;
          nodal_ev0_weighted[nid] += w * K_nodal * ev0;
          auto& row_map = nodal_bv[nid];
          for (int k = 0; k < 12; ++k) {
            row_map[dofs[k]] += w * bv[k];
          }
        }
      } else {
        er = compute_tet4_linear(coords, C, eps0, sig0, /*deviatoric_only=*/false);
      }
    } else if (type == mesh::CellType::Pyramid) {
      er = compute_pyramid5_linear(coords, C, eps0, sig0, elem_opts);
    }

    K_asm.add_dense(dofs, er.K);
    for (int i = 0; i < er.num_dofs; ++i) {
      f_rhs[dofs[i]] += er.f_load[i];
    }
  }

  // Assemble nodal-averaged F-bar volumetric stiffness and thermal volumetric load.
  if (any_tet_fbar) {
    for (Index nid = 0; nid < n_nodes; ++nid) {
      const Real Vi = nodal_vol[nid];
      if (Vi <= 1e-30) continue;
      const Real Ki = nodal_K_weighted[nid] / Vi;
      const Real inv_Vi = 1.0 / Vi;
      std::vector<std::pair<Index, Real>> bv_bar;
      bv_bar.reserve(nodal_bv[nid].size());
      for (const auto& [dof, sum_wb] : nodal_bv[nid]) {
        const Real val = sum_wb * inv_Vi;
        if (std::abs(val) > 1e-30) bv_bar.emplace_back(dof, val);
      }
      K_asm.add_rank1(bv_bar, Vi * Ki);
      const Real f_coef = nodal_ev0_weighted[nid];  // = Vi * Ki * ev0_bar
      if (f_coef != 0.0) {
        for (const auto& [dof, bval] : bv_bar) {
          f_rhs[dof] += f_coef * bval;
        }
      }
    }
  }
}

void populate_displacement_and_stress(
    const mesh::HybridMesh& mesh,
    const WarpageProblem& problem,
    const ElementOptions& elem_opts,
    const std::vector<Real>& u,
    WarpageResult& res) {
  const Index n_nodes = mesh.num_nodes();
  const Index n_cells = mesh.num_cells();
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const auto& ctypes = mesh.host_cell_types();
  const auto& coff = mesh.host_cell_node_offsets();
  const auto& cnodes = mesh.host_cell_nodes();
  const bool has_sigma0 = (static_cast<Index>(problem.cell_sigma0.size()) == n_cells);

  res.ux.resize(n_nodes);
  res.uy.resize(n_nodes);
  res.uz.resize(n_nodes);
  res.max_displacement = 0.0;
  for (Index i = 0; i < n_nodes; ++i) {
    res.ux[i] = u[3 * i + 0];
    res.uy[i] = u[3 * i + 1];
    res.uz[i] = u[3 * i + 2];
    const Real umag = std::sqrt(res.ux[i] * res.ux[i] + res.uy[i] * res.uy[i] + res.uz[i] * res.uz[i]);
    if (umag > res.max_displacement) res.max_displacement = umag;
  }

  res.cell_strain.resize(n_cells);
  res.cell_stress.resize(n_cells);
  res.cell_von_mises.resize(n_cells);
  res.max_von_mises = 0.0;

  for (Index c = 0; c < n_cells; ++c) {
    const auto type = static_cast<mesh::CellType>(ctypes[c]);
    const Offset beg = coff[c];
    const int nn = static_cast<int>(coff[c + 1] - beg);
    Vec3 coords[8];
    Real u_e[24];
    for (int a = 0; a < nn; ++a) {
      const Index nid = cnodes[beg + a];
      coords[a] = {nx[nid], ny[nid], nz[nid]};
      u_e[3 * a + 0] = u[3 * nid + 0];
      u_e[3 * a + 1] = u[3 * nid + 1];
      u_e[3 * a + 2] = u[3 * nid + 2];
    }
    const Vec6 sig0 = has_sigma0 ? problem.cell_sigma0[c] : zero_vec6();
    evaluate_element_stress_linear(
        type, coords, u_e, problem.cell_C[c], problem.cell_eps0[c], sig0, elem_opts,
        res.cell_strain[c], res.cell_stress[c]);
    res.cell_von_mises[c] = von_mises_stress(res.cell_stress[c]);
    if (res.cell_von_mises[c] > res.max_von_mises) res.max_von_mises = res.cell_von_mises[c];
  }
}

}  // namespace

// ============================================================================
// WarpageProblem Helpers
// ============================================================================

WarpageProblem WarpageProblem::make_uniform_isotropic(
    Index n_cells, Real E, Real nu, const Vec6& eps0) {
  WarpageProblem prob;
  prob.cell_C.assign(n_cells, make_isotropic_stiffness(E, nu));
  prob.cell_eps0.assign(n_cells, eps0);
  return prob;
}

// ============================================================================
// WarpageSolver Static Utilities
// ============================================================================

std::vector<Index> WarpageSolver::collect_patch_nodes(
    const mesh::HybridMesh& mesh, const std::string& patch_name) {
  const int32_t pid = mesh.patch_id(patch_name);
  if (pid < 0) return {};

  auto fc_x = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
  auto fc_y = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
  auto fc_z = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);
  const auto& f_patch = mesh.host_face_patch();

  std::vector<Index> nodes;
  for (Index f = mesh.num_interior_faces(); f < mesh.num_faces(); ++f) {
    if (f_patch[f] != pid) continue;
    const auto fn = get_boundary_face_nodes(mesh, f, Vec3{fc_x(f), fc_y(f), fc_z(f)});
    nodes.insert(nodes.end(), fn.begin(), fn.end());
  }
  std::sort(nodes.begin(), nodes.end());
  nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
  return nodes;
}

std::array<Index, 3> WarpageSolver::select_321_nodes(
    const std::vector<Real>& x, const std::vector<Real>& y, const std::vector<Real>& z) {
  const Index n = static_cast<Index>(x.size());
  if (n < 3) return {0, 0, 0};

  // p0: node closest to bounding-box min corner (maximizes lever arms across the part).
  Real min_x = x[0], min_y = y[0], min_z = z[0];
  for (Index i = 1; i < n; ++i) {
    min_x = std::min(min_x, x[i]);
    min_y = std::min(min_y, y[i]);
    min_z = std::min(min_z, z[i]);
  }
  Index p0 = 0;
  Real best_d0 = std::numeric_limits<Real>::max();
  for (Index i = 0; i < n; ++i) {
    const Real d2 = norm2(Vec3{x[i] - min_x, y[i] - min_y, z[i] - min_z});
    if (d2 < best_d0) {
      best_d0 = d2;
      p0 = i;
    }
  }
  const Vec3 x0{x[p0], y[p0], z[p0]};

  // p1: node farthest from p0.
  Index p1 = (p0 == 0) ? 1 : 0;
  Real best_d1 = -1.0;
  for (Index i = 0; i < n; ++i) {
    if (i == p0) continue;
    const Real d2 = norm2(Vec3{x[i] - x0.x, y[i] - x0.y, z[i] - x0.z});
    if (d2 > best_d1) {
      best_d1 = d2;
      p1 = i;
    }
  }
  const Vec3 e1 = (Vec3{x[p1], y[p1], z[p1]} - x0) / std::max(std::sqrt(best_d1), 1e-30);

  // p2: node maximizing perpendicular distance from line (p0, p1).
  Index p2 = 0;
  Real best_area2 = -1.0;
  for (Index i = 0; i < n; ++i) {
    if (i == p0 || i == p1) continue;
    const Vec3 vi{x[i] - x0.x, y[i] - x0.y, z[i] - x0.z};
    const Real a2 = norm2(cross(e1, vi));
    if (a2 > best_area2) {
      best_area2 = a2;
      p2 = i;
    }
  }

  return {p0, p1, p2};
}

// ============================================================================
// Mode A: Fast Linear Anisotropic Thermo-Elastic Warpage Solver
// ============================================================================

WarpageResult WarpageSolver::solve_linear(
    const mesh::HybridMesh& mesh,
    const WarpageProblem& problem,
    const WarpageSolverOptions& opts) const {
  const Index n_nodes = mesh.num_nodes();
  const Index n_cells = mesh.num_cells();
  const Index n_dofs = 3 * n_nodes;

  if (static_cast<Index>(problem.cell_C.size()) != n_cells ||
      static_cast<Index>(problem.cell_eps0.size()) != n_cells) {
    throw std::invalid_argument("WarpageSolver::solve_linear: cell_C / cell_eps0 size mismatch");
  }

  TripletAssembler K_asm(n_dofs);
  std::vector<Real> rhs(n_dofs, 0.0);

  assemble_linear_hybrid(mesh, problem, opts.elem_opts, K_asm, rhs);
  add_external_loads(mesh, problem, rhs);

  auto get_patch = [&](const std::string& name) { return collect_patch_nodes(mesh, name); };
  const BoundarySetup bs = build_boundary_setup(
      mesh.host_node_x(), mesh.host_node_y(), mesh.host_node_z(),
      get_patch, problem, opts.auto_321_stabilization);

  HostCSR K = K_asm.finalize();
  const Real diag_scale = K.average_free_diagonal(bs.fixed);
  if (!bs.penalty_constraints.empty()) {
    add_oblique_321_penalties(K_asm, bs, 1e4 * diag_scale);
    K = K_asm.finalize();
  }
  apply_dirichlet_symmetric(K, rhs, bs.fixed, bs.fixed_val, diag_scale);

  std::vector<Real> u(n_dofs, 0.0);
  const LinearSolveInfo info = solve_linear_system(K, rhs, u, opts);

  WarpageResult res;
  res.converged = info.converged;
  res.linear_iterations = info.iterations;
  res.load_steps_completed = 1;
  res.final_relative_residual = info.rel_residual;
  res.solver_used = info.solver_name;
  res.stab_nodes = bs.stab_nodes;

  populate_displacement_and_stress(mesh, problem, opts.elem_opts, u, res);
  return res;
}

// ============================================================================
// Mode A on Upgraded P2 (10-Node Quadratic) Tetrahedral Mesh
// ============================================================================

WarpageResult WarpageSolver::solve_linear_p2(
    const QuadraticTetMesh& p2_mesh,
    const WarpageProblem& problem,
    const WarpageSolverOptions& opts) const {
  const Index n_nodes = p2_mesh.num_nodes;
  const Index n_cells = p2_mesh.num_cells;
  const Index n_dofs = 3 * n_nodes;

  if (static_cast<Index>(problem.cell_C.size()) != n_cells ||
      static_cast<Index>(problem.cell_eps0.size()) != n_cells) {
    throw std::invalid_argument("WarpageSolver::solve_linear_p2: cell_C / cell_eps0 size mismatch");
  }
  const bool has_sigma0 = (static_cast<Index>(problem.cell_sigma0.size()) == n_cells);

  TripletAssembler K_asm(n_dofs);
  std::vector<Real> rhs(n_dofs, 0.0);

  for (Index c = 0; c < n_cells; ++c) {
    const Index* cn = &p2_mesh.cell_nodes[static_cast<size_t>(c) * 10];
    Vec3 coords[10];
    std::vector<Index> dofs(30);
    for (int a = 0; a < 10; ++a) {
      const Index nid = cn[a];
      coords[a] = {p2_mesh.node_x[nid], p2_mesh.node_y[nid], p2_mesh.node_z[nid]};
      dofs[3 * a + 0] = 3 * nid + 0;
      dofs[3 * a + 1] = 3 * nid + 1;
      dofs[3 * a + 2] = 3 * nid + 2;
    }
    const Vec6 sig0 = has_sigma0 ? problem.cell_sigma0[c] : zero_vec6();
    const LinearElementResult er =
        compute_tet10_linear(coords, problem.cell_C[c], problem.cell_eps0[c], sig0, false);
    K_asm.add_dense(dofs, er.K);
    for (int i = 0; i < 30; ++i) rhs[dofs[i]] += er.f_load[i];
  }

  for (const auto& nf : problem.nodal_forces) {
    rhs[3 * nf.node + 0] += nf.force.x;
    rhs[3 * nf.node + 1] += nf.force.y;
    rhs[3 * nf.node + 2] += nf.force.z;
  }

  auto get_p2_patch = [&](const std::string& name) -> std::vector<Index> {
    const int32_t pid = p2_mesh.patch_id(name);
    if (pid < 0) return {};
    return p2_mesh.patch_nodes[pid];
  };
  const BoundarySetup bs = build_boundary_setup(
      p2_mesh.node_x, p2_mesh.node_y, p2_mesh.node_z,
      get_p2_patch, problem, opts.auto_321_stabilization);

  HostCSR K = K_asm.finalize();
  const Real diag_scale = K.average_free_diagonal(bs.fixed);
  if (!bs.penalty_constraints.empty()) {
    add_oblique_321_penalties(K_asm, bs, 1e4 * diag_scale);
    K = K_asm.finalize();
  }
  apply_dirichlet_symmetric(K, rhs, bs.fixed, bs.fixed_val, diag_scale);

  std::vector<Real> u(n_dofs, 0.0);
  const LinearSolveInfo info = solve_linear_system(K, rhs, u, opts);

  WarpageResult res;
  res.converged = info.converged;
  res.linear_iterations = info.iterations;
  res.load_steps_completed = 1;
  res.final_relative_residual = info.rel_residual;
  res.solver_used = info.solver_name;
  res.stab_nodes = bs.stab_nodes;

  res.ux.resize(n_nodes);
  res.uy.resize(n_nodes);
  res.uz.resize(n_nodes);
  res.max_displacement = 0.0;
  for (Index i = 0; i < n_nodes; ++i) {
    res.ux[i] = u[3 * i + 0];
    res.uy[i] = u[3 * i + 1];
    res.uz[i] = u[3 * i + 2];
    res.max_displacement = std::max(
        res.max_displacement,
        std::sqrt(res.ux[i] * res.ux[i] + res.uy[i] * res.uy[i] + res.uz[i] * res.uz[i]));
  }

  res.cell_strain.resize(n_cells);
  res.cell_stress.resize(n_cells);
  res.cell_von_mises.resize(n_cells);
  res.max_von_mises = 0.0;
  for (Index c = 0; c < n_cells; ++c) {
    const Index* cn = &p2_mesh.cell_nodes[static_cast<size_t>(c) * 10];
    Vec3 coords[10];
    Real u_e[30];
    for (int a = 0; a < 10; ++a) {
      const Index nid = cn[a];
      coords[a] = {p2_mesh.node_x[nid], p2_mesh.node_y[nid], p2_mesh.node_z[nid]};
      u_e[3 * a + 0] = u[3 * nid + 0];
      u_e[3 * a + 1] = u[3 * nid + 1];
      u_e[3 * a + 2] = u[3 * nid + 2];
    }
    const Vec6 sig0 = has_sigma0 ? problem.cell_sigma0[c] : zero_vec6();
    evaluate_tet10_stress_linear(
        coords, u_e, problem.cell_C[c], problem.cell_eps0[c], sig0, false,
        res.cell_strain[c], res.cell_stress[c]);
    res.cell_von_mises[c] = von_mises_stress(res.cell_stress[c]);
    res.max_von_mises = std::max(res.max_von_mises, res.cell_von_mises[c]);
  }
  return res;
}

// ============================================================================
// Mode B (Static): Total Lagrangian Geometric Nonlinear Newton-Raphson Solver
// ============================================================================

WarpageResult WarpageSolver::solve_nonlinear(
    const mesh::HybridMesh& mesh,
    const WarpageProblem& problem,
    const NonlinearSolverOptions& opts) const {
  const Index n_nodes = mesh.num_nodes();
  const Index n_cells = mesh.num_cells();
  const Index n_dofs = 3 * n_nodes;

  if (static_cast<Index>(problem.cell_C.size()) != n_cells ||
      static_cast<Index>(problem.cell_eps0.size()) != n_cells) {
    throw std::invalid_argument("WarpageSolver::solve_nonlinear: cell_C / cell_eps0 size mismatch");
  }

  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const auto& ctypes = mesh.host_cell_types();
  const auto& coff = mesh.host_cell_node_offsets();
  const auto& cnodes = mesh.host_cell_nodes();
  const bool has_sigma0 = (static_cast<Index>(problem.cell_sigma0.size()) == n_cells);

  std::vector<Real> f_ext_full(n_dofs, 0.0);
  add_external_loads(mesh, problem, f_ext_full);

  auto get_patch = [&](const std::string& name) { return collect_patch_nodes(mesh, name); };
  const BoundarySetup bs = build_boundary_setup(
      nx, ny, nz, get_patch, problem, opts.base.auto_321_stabilization);

  // Estimate characteristic diagonal stiffness scale once at u = 0 for penalty/Dirichlet scaling.
  Real diag_scale = 1.0;
  {
    TripletAssembler K0(n_dofs);
    std::vector<Real> dummy(n_dofs, 0.0);
    assemble_linear_hybrid(mesh, problem, opts.base.elem_opts, K0, dummy);
    diag_scale = K0.finalize().average_free_diagonal(bs.fixed);
  }
  const Real penalty_scale = 1e4 * diag_scale;

  // Assemble internal force & total tangent K_T = K_M + K_G at displacement u and load factor lam.
  auto assemble_state = [&](const std::vector<Real>& u_cur,
                            Real lam,
                            bool build_tangent,
                            std::vector<Real>& f_int,
                            HostCSR* K_T_out,
                            std::vector<Vec6>* cell_eps_out,
                            std::vector<Vec6>* cell_sig_out) {
    f_int.assign(n_dofs, 0.0);
    std::unique_ptr<TripletAssembler> K_asm;
    if (build_tangent) K_asm = std::make_unique<TripletAssembler>(n_dofs);

    for (Index c = 0; c < n_cells; ++c) {
      const auto type = static_cast<mesh::CellType>(ctypes[c]);
      const Offset beg = coff[c];
      const int nn = static_cast<int>(coff[c + 1] - beg);
      Vec3 coords[8];
      Real u_e[24];
      std::vector<Index> dofs(3 * nn);
      for (int a = 0; a < nn; ++a) {
        const Index nid = cnodes[beg + a];
        coords[a] = {nx[nid], ny[nid], nz[nid]};
        u_e[3 * a + 0] = u_cur[3 * nid + 0];
        u_e[3 * a + 1] = u_cur[3 * nid + 1];
        u_e[3 * a + 2] = u_cur[3 * nid + 2];
        dofs[3 * a + 0] = 3 * nid + 0;
        dofs[3 * a + 1] = 3 * nid + 1;
        dofs[3 * a + 2] = 3 * nid + 2;
      }

      const Vec6 eps0_lam = scale6(lam, problem.cell_eps0[c]);
      const Vec6 sig0_lam = has_sigma0 ? scale6(lam, problem.cell_sigma0[c]) : zero_vec6();

      NonlinearElementResult ner;
      if (type == mesh::CellType::Prism) {
        ner = compute_prism6_nonlinear(coords, u_e, problem.cell_C[c], eps0_lam, sig0_lam, opts.base.elem_opts);
      } else if (type == mesh::CellType::Hex) {
        ner = compute_hex8_nonlinear(coords, u_e, problem.cell_C[c], eps0_lam, sig0_lam, opts.base.elem_opts);
      } else if (type == mesh::CellType::Tet) {
        ner = compute_tet4_nonlinear(coords, u_e, problem.cell_C[c], eps0_lam, sig0_lam);
      } else if (type == mesh::CellType::Pyramid) {
        ner = compute_pyramid5_nonlinear(coords, u_e, problem.cell_C[c], eps0_lam, sig0_lam);
      }

      for (int i = 0; i < ner.num_dofs; ++i) {
        f_int[dofs[i]] += ner.f_int[i];
      }
      if (build_tangent) {
        const int nd = ner.num_dofs;
        std::vector<Real> Kt(nd * nd);
        for (int i = 0; i < nd * nd; ++i) Kt[i] = ner.K_M[i] + ner.K_G[i];
        K_asm->add_dense(dofs, Kt);
      }
      if (cell_eps_out) (*cell_eps_out)[c] = ner.avg_strain;
      if (cell_sig_out) (*cell_sig_out)[c] = ner.avg_stress;
    }

    if (!bs.penalty_constraints.empty()) {
      add_oblique_321_internal_force(bs, penalty_scale, u_cur, f_int);
      if (build_tangent) add_oblique_321_penalties(*K_asm, bs, penalty_scale);
    }

    if (build_tangent && K_T_out != nullptr) {
      *K_T_out = K_asm->finalize();
    }
  };

  // Optional tiny imperfection vector along Z for triggering bifurcation on flat plates.
  std::vector<Real> f_imp(n_dofs, 0.0);
  if (opts.imperfection_force != 0.0) {
    Real min_x = nx[0], max_x = nx[0], min_y = ny[0], max_y = ny[0];
    for (Index i = 1; i < n_nodes; ++i) {
      min_x = std::min(min_x, nx[i]); max_x = std::max(max_x, nx[i]);
      min_y = std::min(min_y, ny[i]); max_y = std::max(max_y, ny[i]);
    }
    const Real lx = std::max(max_x - min_x, 1e-12);
    const Real ly = std::max(max_y - min_y, 1e-12);
    const Real pi = 3.14159265358979323846;
    for (Index i = 0; i < n_nodes; ++i) {
      if (bs.fixed[3 * i + 2]) continue;
      const Real sx = std::sin(pi * (nx[i] - min_x) / lx);
      const Real sy = std::sin(pi * (ny[i] - min_y) / ly);
      f_imp[3 * i + 2] = opts.imperfection_force * sx * sy;
    }
  }

  std::vector<Real> u(n_dofs, 0.0);
  Real lam = 0.0;
  Real dlam = 1.0 / static_cast<Real>(std::max(1, opts.num_load_steps));
  int bisections = 0;
  int total_newton = 0;
  int total_linear = 0;
  int steps_done = 0;
  Real last_rel_res = 0.0;
  bool all_converged = true;
  std::string last_solver = "RCM-Profile-LDLT";

  std::vector<Real> zero_fixed(n_dofs, 0.0);

  while (lam < 1.0 - 1e-12) {
    const Real lam_target = std::min(1.0, lam + dlam);
    std::vector<Real> u_trial = u;
    // Apply incremental Dirichlet BCs at lam_target.
    for (Index d = 0; d < n_dofs; ++d) {
      if (bs.fixed[d]) u_trial[d] = lam_target * bs.fixed_val[d];
    }

    std::vector<Real> f_ext_step(n_dofs, 0.0);
    for (Index d = 0; d < n_dofs; ++d) {
      f_ext_step[d] = lam_target * f_ext_full[d] + lam_target * f_imp[d];
    }

    bool step_ok = false;
    std::vector<Real> f_int(n_dofs, 0.0);
    std::vector<Real> res_vec(n_dofs, 0.0);
    std::vector<Real> du(n_dofs, 0.0);

    for (int it = 0; it < opts.max_newton_iters; ++it) {
      HostCSR K_T;
      assemble_state(u_trial, lam_target, true, f_int, &K_T, nullptr, nullptr);

      Real r_norm2 = 0.0;
      Real ref_norm2 = 0.0;
      for (Index d = 0; d < n_dofs; ++d) {
        if (bs.fixed[d]) {
          res_vec[d] = 0.0;
        } else {
          res_vec[d] = f_ext_step[d] - f_int[d];
          r_norm2 += res_vec[d] * res_vec[d];
          const Real ref = std::max(std::abs(f_ext_step[d]), std::abs(f_int[d]));
          ref_norm2 += ref * ref;
        }
      }
      const Real r_norm = std::sqrt(r_norm2);
      const Real ref_norm = std::max(std::sqrt(ref_norm2), 1e-12);
      last_rel_res = r_norm / ref_norm;

      if (it > 0 && last_rel_res <= opts.rel_force_tol) {
        step_ok = true;
        break;
      }

      const Real k_diag = K_T.average_free_diagonal(bs.fixed);
      apply_dirichlet_symmetric(K_T, res_vec, bs.fixed, zero_fixed, k_diag);

      // In Auto mode, use RCM-Profile-LDLT for Total Lagrangian Newton steps on moderate
      // meshes because K_T = K_M + K_G can become indefinite near buckling bifurcations
      // (where SPD-only PCG can stall).
      WarpageSolverOptions step_lin_opts = opts.base;
      if (step_lin_opts.linear_solver == LinearSolverType::Auto && n_dofs <= 8000) {
        step_lin_opts.linear_solver = LinearSolverType::DirectLDLT;
      }
      const LinearSolveInfo linfo = solve_linear_system(K_T, res_vec, du, step_lin_opts);
      total_linear += linfo.iterations;
      last_solver = linfo.solver_name;
      ++total_newton;

      if (!linfo.converged) break;

      // Total Lagrangian Newton step with guarded backtracking line search:
      // On early iterations (especially iter 0 from a straight beam/plate), a full Newton
      // step can temporarily increase ||r||_2 via quadratic axial stretching before iter 1
      // relaxes axial foreshortening quadratically. Take full step (alpha=1) on early iters
      // unless residual blows up catastrophically, and engage backtracking on later iters.
      Real step_alpha = 1.0;
      if (opts.use_line_search && it >= 2) {
        std::vector<Real> u_ls(n_dofs);
        std::vector<Real> f_int_ls(n_dofs);
        Real best_alpha = 1.0;
        Real best_r = std::numeric_limits<Real>::max();
        for (int ls = 0; ls < 5; ++ls) {
          for (Index d = 0; d < n_dofs; ++d) {
            u_ls[d] = bs.fixed[d] ? u_trial[d] : (u_trial[d] + step_alpha * du[d]);
          }
          assemble_state(u_ls, lam_target, false, f_int_ls, nullptr, nullptr, nullptr);
          Real r_new2 = 0.0;
          for (Index d = 0; d < n_dofs; ++d) {
            if (!bs.fixed[d]) {
              const Real r = f_ext_step[d] - f_int_ls[d];
              r_new2 += r * r;
            }
          }
          const Real r_new = std::sqrt(r_new2);
          if (std::isfinite(r_new) && r_new < best_r) {
            best_r = r_new;
            best_alpha = step_alpha;
          }
          if (std::isfinite(r_new) &&
              (r_new <= 0.98 * r_norm || r_new / ref_norm <= opts.rel_force_tol)) {
            best_alpha = step_alpha;
            break;
          }
          step_alpha *= 0.5;
        }
        step_alpha = best_alpha;
      }

      Real du_norm2 = 0.0;
      Real u_norm2 = 0.0;
      for (Index d = 0; d < n_dofs; ++d) {
        if (!bs.fixed[d]) {
          u_trial[d] += step_alpha * du[d];
          du_norm2 += (step_alpha * du[d]) * (step_alpha * du[d]);
          u_norm2 += u_trial[d] * u_trial[d];
        }
      }
      const Real rel_du = std::sqrt(du_norm2) / std::max(std::sqrt(u_norm2), 1e-12);
      if (rel_du <= opts.rel_disp_tol && last_rel_res <= opts.rel_force_tol * 10.0) {
        // Recompute final residual to confirm equilibrium.
        assemble_state(u_trial, lam_target, false, f_int, nullptr, nullptr, nullptr);
        Real r_fin2 = 0.0;
        for (Index d = 0; d < n_dofs; ++d) {
          if (!bs.fixed[d]) {
            const Real r = f_ext_step[d] - f_int[d];
            r_fin2 += r * r;
          }
        }
        last_rel_res = std::sqrt(r_fin2) / ref_norm;
        if (last_rel_res <= opts.rel_force_tol * 10.0) {
          step_ok = true;
          break;
        }
      }
    }

    if (step_ok) {
      u = std::move(u_trial);
      lam = lam_target;
      ++steps_done;
      // Gently grow step size back if convergence was fast.
      if (bisections > 0) dlam = std::min(dlam * 1.25, 1.0 - lam);
    } else {
      ++bisections;
      if (bisections > opts.max_step_bisections) {
        all_converged = false;
        break;
      }
      dlam *= 0.5;
    }
  }

  WarpageResult res;
  res.converged = all_converged;
  res.linear_iterations = total_linear;
  res.nonlinear_iterations = total_newton;
  res.load_steps_completed = steps_done;
  res.final_relative_residual = last_rel_res;
  res.solver_used = last_solver;
  res.stab_nodes = bs.stab_nodes;

  res.ux.resize(n_nodes);
  res.uy.resize(n_nodes);
  res.uz.resize(n_nodes);
  res.max_displacement = 0.0;
  for (Index i = 0; i < n_nodes; ++i) {
    res.ux[i] = u[3 * i + 0];
    res.uy[i] = u[3 * i + 1];
    res.uz[i] = u[3 * i + 2];
    res.max_displacement = std::max(
        res.max_displacement,
        std::sqrt(res.ux[i] * res.ux[i] + res.uy[i] * res.uy[i] + res.uz[i] * res.uz[i]));
  }

  res.cell_strain.resize(n_cells);
  res.cell_stress.resize(n_cells);
  res.cell_von_mises.resize(n_cells);
  std::vector<Real> dummy_fint;
  assemble_state(u, lam, false, dummy_fint, nullptr, &res.cell_strain, &res.cell_stress);
  res.max_von_mises = 0.0;
  for (Index c = 0; c < n_cells; ++c) {
    res.cell_von_mises[c] = von_mises_stress(res.cell_stress[c]);
    res.max_von_mises = std::max(res.max_von_mises, res.cell_von_mises[c]);
  }
  return res;
}

// ============================================================================
// Mode B (Buckling): Linearized Eigenvalue Buckling (K_M * phi = -lambda * K_G * phi)
// ============================================================================

BucklingResult WarpageSolver::solve_buckling(
    const mesh::HybridMesh& mesh,
    const WarpageProblem& problem,
    const BucklingOptions& opts) const {
  const Index n_nodes = mesh.num_nodes();
  const Index n_cells = mesh.num_cells();
  const Index n_dofs = 3 * n_nodes;

  BucklingResult out;

  // 1. Solve Mode A linear static pre-buckling problem for reference stress S_ref.
  out.prebuckling = solve_linear(mesh, problem, opts.base);
  if (!out.prebuckling.converged) {
    return out;
  }

  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const auto& ctypes = mesh.host_cell_types();
  const auto& coff = mesh.host_cell_node_offsets();
  const auto& cnodes = mesh.host_cell_nodes();

  // 2. Assemble global K_M (locking-free linear stiffness) and K_G(S_ref).
  TripletAssembler Km_asm(n_dofs);
  TripletAssembler Kg_asm(n_dofs);
  std::vector<Real> dummy_rhs(n_dofs, 0.0);

  assemble_linear_hybrid(mesh, problem, opts.base.elem_opts, Km_asm, dummy_rhs);

  for (Index c = 0; c < n_cells; ++c) {
    const auto type = static_cast<mesh::CellType>(ctypes[c]);
    const Offset beg = coff[c];
    const int nn = static_cast<int>(coff[c + 1] - beg);
    Vec3 coords[8];
    std::vector<Index> dofs(3 * nn);
    for (int a = 0; a < nn; ++a) {
      const Index nid = cnodes[beg + a];
      coords[a] = {nx[nid], ny[nid], nz[nid]};
      dofs[3 * a + 0] = 3 * nid + 0;
      dofs[3 * a + 1] = 3 * nid + 1;
      dofs[3 * a + 2] = 3 * nid + 2;
    }
    std::vector<Real> Kg_e;
    compute_element_geometric_stiffness(type, coords, out.prebuckling.cell_stress[c], Kg_e);
    Kg_asm.add_dense(dofs, Kg_e);
  }

  auto get_patch = [&](const std::string& name) { return collect_patch_nodes(mesh, name); };
  const BoundarySetup bs = build_boundary_setup(
      nx, ny, nz, get_patch, problem, opts.base.auto_321_stabilization);

  HostCSR Km = Km_asm.finalize();
  const Real diag_scale = Km.average_free_diagonal(bs.fixed);
  if (!bs.penalty_constraints.empty()) {
    add_oblique_321_penalties(Km_asm, bs, 1e4 * diag_scale);
    Km = Km_asm.finalize();
  }
  std::vector<Real> zero_val(n_dofs, 0.0);
  apply_dirichlet_symmetric(Km, dummy_rhs, bs.fixed, zero_val, diag_scale);

  HostCSR Kg = Kg_asm.finalize();
  apply_dirichlet_zero_matrix(Kg, bs.fixed);

  // Count free DOFs.
  Index n_free = 0;
  for (Index d = 0; d < n_dofs; ++d) {
    if (!bs.fixed[d]) ++n_free;
  }
  const int n_modes = std::max(1, std::min<int>(opts.num_modes, static_cast<int>(n_free)));
  const int p = std::min<int>(
      (opts.subspace_size > 0) ? opts.subspace_size : std::max(2 * n_modes, n_modes + 6),
      static_cast<int>(n_free));

  // 3. Factor K_M once via RCM Skyline LDL^T for fast shift-invert subspace iteration.
  ProfileLDLT km_factor;
  if (!km_factor.factorize(Km)) {
    return out;
  }

  // Deterministic pseudo-random vector initializer (zero on fixed DOFs).
  auto fill_random_free = [&](std::vector<Real>& v, uint64_t seed) {
    v.assign(n_dofs, 0.0);
    uint64_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (Index d = 0; d < n_dofs; ++d) {
      if (bs.fixed[d]) continue;
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      v[d] = (static_cast<Real>((state >> 11) & 0xFFFFFFFFULL) / 2147483648.0) - 1.0;
    }
  };

  // K_M-orthonormalize column vectors Q[0..p-1] via modified Gram-Schmidt (2 passes for stability).
  auto km_orthonormalize = [&](std::vector<std::vector<Real>>& Q,
                               std::vector<std::vector<Real>>& KmQ,
                               uint64_t& seed_counter) {
    KmQ.resize(p);
    for (int j = 0; j < p; ++j) {
      for (int attempt = 0; attempt < 3; ++attempt) {
        for (int pass = 0; pass < 2; ++pass) {
          for (int i = 0; i < j; ++i) {
            const Real proj = vec_dot(Q[j], KmQ[i]);
            for (Index d = 0; d < n_dofs; ++d) Q[j][d] -= proj * Q[i][d];
          }
        }
        for (Index d = 0; d < n_dofs; ++d) {
          if (bs.fixed[d]) Q[j][d] = 0.0;
        }
        Km.spmv(Q[j], KmQ[j]);
        const Real nrm2 = vec_dot(Q[j], KmQ[j]);
        if (nrm2 > 1e-24) {
          const Real inv_n = 1.0 / std::sqrt(nrm2);
          for (Index d = 0; d < n_dofs; ++d) {
            Q[j][d] *= inv_n;
            KmQ[j][d] *= inv_n;
          }
          break;
        }
        fill_random_free(Q[j], ++seed_counter);
      }
    }
  };

  // 4. Bathe Shift-Invert Subspace Iteration for (-K_M^{-1} K_G) phi = mu phi (lambda = 1 / mu).
  uint64_t seed_counter = 101;
  std::vector<std::vector<Real>> V(p), KmV(p);
  for (int j = 0; j < p; ++j) {
    fill_random_free(V[j], ++seed_counter);
  }
  km_orthonormalize(V, KmV, seed_counter);

  std::vector<Real> prev_mu(p, 0.0);
  std::vector<Real> cur_mu(p, 0.0);
  bool converged = false;
  int iter_done = 0;

  std::vector<std::vector<Real>> Z(p), KmZ(p), KgZ(p);
  std::vector<Real> W(n_dofs, 0.0);

  for (int iter = 1; iter <= opts.max_subspace_iters; ++iter) {
    iter_done = iter;

    // Power step: Z_j = K_M^{-1} (-K_G * V_j)
    for (int j = 0; j < p; ++j) {
      Kg.spmv(V[j], W);
      for (Index d = 0; d < n_dofs; ++d) W[d] = bs.fixed[d] ? 0.0 : -W[d];
      km_factor.solve(W, Z[j]);
      for (Index d = 0; d < n_dofs; ++d) {
        if (bs.fixed[d]) Z[j][d] = 0.0;
      }
    }

    // K_M-orthonormalize Z -> Q_new = Z, KmZ = K_M * Z (so Z^T K_M Z = I_p!).
    km_orthonormalize(Z, KmZ, seed_counter);

    // Rayleigh-Ritz projection: G_hat[i, j] = -Z_i^T * (K_G * Z_j)
    for (int j = 0; j < p; ++j) Kg.spmv(Z[j], KgZ[j]);
    std::vector<Real> G_hat(p * p, 0.0);
    for (int i = 0; i < p; ++i) {
      for (int j = i; j < p; ++j) {
        const Real gij = -0.5 * (vec_dot(Z[i], KgZ[j]) + vec_dot(Z[j], KgZ[i]));
        G_hat[i * p + j] = gij;
        G_hat[j * p + i] = gij;
      }
    }

    std::vector<Real> eigvals, eigvecs;
    jacobi_symmetric_eigen(p, G_hat, eigvals, eigvecs);

    // Sort Ritz eigenpairs by |mu| descending (keeps dominant buckling subspace).
    std::vector<int> idx(p);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
      return std::abs(eigvals[a]) > std::abs(eigvals[b]);
    });

    // Update Ritz vectors V = Z * U (already K_M-orthonormal).
    for (int k = 0; k < p; ++k) {
      const int col = idx[k];
      cur_mu[k] = eigvals[col];
      V[k].assign(n_dofs, 0.0);
      for (int j = 0; j < p; ++j) {
        const Real u_jk = eigvecs[j * p + col];
        if (u_jk == 0.0) continue;
        for (Index d = 0; d < n_dofs; ++d) V[k][d] += u_jk * Z[j][d];
      }
    }

    // Check convergence on the top n_modes positive (compressive) eigenvalues.
    int pos_count = 0;
    Real max_rel_diff = 0.0;
    for (int k = 0; k < p && pos_count < n_modes; ++k) {
      if (cur_mu[k] > 1e-18) {
        const Real rel =
            std::abs(cur_mu[k] - prev_mu[k]) / std::max(std::abs(cur_mu[k]), 1e-30);
        max_rel_diff = std::max(max_rel_diff, rel);
        ++pos_count;
      }
    }
    prev_mu = cur_mu;

    if (iter >= 3 && pos_count >= n_modes && max_rel_diff < opts.eig_tol) {
      converged = true;
      break;
    }
  }

  // Extract positive critical buckling load factors lambda = 1 / mu sorted ascending.
  std::vector<int> pos_indices;
  for (int k = 0; k < p; ++k) {
    if (cur_mu[k] > 1e-18) pos_indices.push_back(k);
  }
  std::sort(pos_indices.begin(), pos_indices.end(), [&](int a, int b) {
    return (1.0 / cur_mu[a]) < (1.0 / cur_mu[b]);
  });

  const int n_out = std::min<int>(n_modes, static_cast<int>(pos_indices.size()));
  out.converged = converged || (n_out > 0);
  out.subspace_iterations = iter_done;
  out.load_factors.reserve(n_out);
  out.mode_shapes.reserve(n_out);
  out.residual_norms.reserve(n_out);

  std::vector<Real> km_phi, kg_phi;
  for (int m = 0; m < n_out; ++m) {
    const int k = pos_indices[m];
    const Real lam = 1.0 / cur_mu[k];
    Km.spmv(V[k], km_phi);
    Kg.spmv(V[k], kg_phi);
    Real r2 = 0.0;
    Real km2 = 0.0;
    for (Index d = 0; d < n_dofs; ++d) {
      if (bs.fixed[d]) continue;
      const Real r = km_phi[d] + lam * kg_phi[d];
      r2 += r * r;
      km2 += km_phi[d] * km_phi[d];
    }
    const Real eig_res = std::sqrt(r2) / std::max(std::sqrt(km2), 1e-30);
    out.load_factors.push_back(lam);
    out.mode_shapes.push_back(V[k]);
    out.residual_norms.push_back(eig_res);
    if (eig_res > 1e-3) out.converged = false;
  }

  return out;
}

}  // namespace openmold::fem
