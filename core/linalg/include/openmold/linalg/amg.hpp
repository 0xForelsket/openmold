#pragma once

#include <openmold/linalg/smoothers.hpp>
#include <openmold/linalg/sparse_matrix.hpp>
#include <memory>
#include <vector>

namespace openmold::linalg {

enum class CycleType {
  VCycle,
  KCycle,
};

struct AMGOptions {
  // Classical strength-of-connection threshold: -a_ij >= theta * max_{k != i}(-a_ik).
  // Automatically detects anisotropic thin-wall BLM prism couplings and semi-coarsens!
  Real strength_threshold{0.25};
  // Use double-pairwise aggregation (coarsening factor ~4) vs single pairwise (~2).
  bool double_pairwise{true};
  // Apply strength-filtered Jacobi prolongation smoothing (Smoothed Aggregation AMG).
  // Set to false with CycleType::KCycle for Notay AGMG (boolean P_0, ~2.25x lower C_op).
  bool smooth_prolongation{true};
  // Prolongation damping factor (auto-scaled by spectral radius of D_f^{-1} A_f).
  Real prolong_omega{4.0 / 3.0};
  // Pre- and post-smoothing Chebyshev polynomial degree.
  int smoother_degree{2};
  // Maximum hierarchy depth and coarsest direct-solve threshold.
  int max_levels{16};
  Index max_coarse_size{64};
  // Multigrid cycle type: Notay K-cycle (2-step FCG/GCR with early exit, Theorem D) or V-cycle.
  CycleType cycle_type{CycleType::KCycle};
  // Use Lottes 4th-kind Chebyshev smoother (zero lambda_min tuning, optimal (2m+1)^{-2}, Theorem E).
  bool use_lottes_chebyshev{true};
  // Notay K-cycle early-exit relative residual threshold (0.25 avoids 2nd coarse solve when 1st suffices).
  Real kcycle_tol{0.25};
};

/**
 * From-scratch Anisotropic Semi-Coarsened Algebraic Multigrid (SA-AMG / Notay AGMG K-Cycle).
 *
 * Key properties for injection molding BLM prism meshes:
 * - Strength-of-connection filters weak in-plane couplings on 50:1-150:1 thin-wall prisms,
 *   forcing pairwise aggregation to semi-coarsen across the thin wall first.
 * - Filtered prolongation smoothing P = (I - omega D_f^{-1} A_f) P_0 (or unsmoothed boolean P_0
 *   for Notay AGMG) preserves constant nullspace without smearing across weak directions.
 * - Lottes 4th-kind Chebyshev optimal polynomial smoother eliminates lambda_min tuning and
 *   power-iteration setup overhead (Theorem E).
 * - Notay K-cycle (2-step FCG/GCR with 0.25 early exit) guarantees O(1) level-independent
 *   condition numbers across extreme anisotropy and 10^6x frozen-skin contrasts (Theorem D).
 * - Two-tier recycled setup (`update_values`) reuses aggregates/P/R across transient timesteps
 *   with automatic full-rebuild fallback when sparsity pattern or operator structure shifts (Theorem G).
 * - Supports both FP64 and FP32 instantiations for mixed-precision FGMRES preconditioning.
 */
template <typename Scalar>
class AnisotropicAMG final : public Preconditioner<Scalar> {
 public:
  AnisotropicAMG(const CSRMatrix<Scalar>& A, const AMGOptions& opts = {});

  void apply(const View1D<Scalar>& r, View1D<Scalar>& z) const override;
  bool is_nonlinear() const override { return opts_.cycle_type == CycleType::KCycle; }

  /**
   * Two-tier recycled AMG numeric setup (Theorem G):
   * Reuses existing aggregates / P / R and recomputes only Galerkin coarse values,
   * coarsest LU factorization, and Lottes smoother bounds in O(nnz).
   * Automatically falls back to a full symbolic+numeric rebuild if the sparsity pattern,
   * operator symmetry/positivity, or bulk anisotropy/diagonal structure changes significantly.
   */
  void update_values(const CSRMatrix<Scalar>& A_new);

  /**
   * Explicitly rebuilds the complete AMG hierarchy (symbolic aggregation + numeric Galerkin).
   */
  void rebuild(const CSRMatrix<Scalar>& A_new);

  int num_levels() const { return static_cast<int>(levels_.size()); }
  Index level_rows(int lvl) const { return levels_[lvl].A.num_rows; }
  Offset level_nnz(int lvl) const { return levels_[lvl].A.nnz; }
  Real operator_complexity() const;
  CycleType cycle_type() const { return opts_.cycle_type; }
  int num_full_builds() const { return num_full_builds_; }
  int num_value_updates() const { return num_value_updates_; }

 private:
  struct HostCSRStorage {
    Index rows{0};
    Index cols{0};
    std::vector<Offset> rp;
    std::vector<Index> ci;
    std::vector<Scalar> val;
  };

  struct Level {
    CSRMatrix<Scalar> A;
    CSRMatrix<Scalar> P;  // Prolongation: coarse -> fine
    CSRMatrix<Scalar> R;  // Restriction: fine -> coarse (P^T)
    // Cached host aggregation / transfer operators for O(nnz) Two-Tier update_values().
    std::vector<Index> agg;
    Index num_agg{0};
    HostCSRStorage P_h;
    HostCSRStorage R_h;

    std::unique_ptr<ChebyshevSmoother<Scalar>> cheb_smoother;
    std::unique_ptr<LottesChebyshevSmoother<Scalar>> lottes_smoother;
    // Dense coarsest matrix factorization (only populated on coarsest level).
    std::vector<Real> coarse_lu;
    std::vector<Index> coarse_piv;

    mutable View1D<Scalar> res;
    mutable View1D<Scalar> rhs;
    mutable View1D<Scalar> sol;
    // Notay K-cycle workspace (allocated only for lvl > 0 when cycle_type == KCycle).
    mutable View1D<Scalar> kc_c1;
    mutable View1D<Scalar> kc_v1;
    mutable View1D<Scalar> kc_r1;
    mutable View1D<Scalar> kc_d1;
    mutable View1D<Scalar> kc_w1;
  };

  void build_hierarchy(const CSRMatrix<Scalar>& A);
  void init_smoother(Level& lvl, int degree);
  void refresh_smoother(Level& lvl, int degree);
  void run_smoother(const Level& lvl, const View1D<Scalar>& b, View1D<Scalar>& x, bool zero_init) const;
  void cycle(int lvl, const View1D<Scalar>& b, View1D<Scalar>& x, bool zero_init) const;
  void kcycle_coarse_solve(int lvl, const View1D<Scalar>& bc, View1D<Scalar>& xc) const;
  void solve_coarsest(const Level& lvl, const View1D<Scalar>& b, View1D<Scalar>& x) const;

  AMGOptions opts_;
  std::vector<Level> levels_;
  bool is_symmetric_{true};

  // Reference finest-level metadata for update_values() automatic rebuild fallback guard.
  std::vector<Offset> finest_rp_;
  std::vector<Index> finest_ci_;
  std::vector<Real> finest_diag_ref_;
  std::vector<Index> finest_strongest_col_;
  Real finest_frob_ref_{0.0};
  int num_full_builds_{0};
  int num_value_updates_{0};
};

/**
 * Mixed-Precision AMG Preconditioner:
 * Applies nullspace-preserving max-entry global scaling (1 / max|a_ij|) in FP64 BEFORE casting
 * to FP32 so 10^6x frozen-skin viscosity contrasts and extreme SI scales never overflow or
 * underflow FP32 while preserving the constant near-nullspace vector 1 identically.
 * Exposes a Preconditioner<double> interface for FP64 outer FGMRES/FCG solves.
 */
class MixedPrecisionAMG final : public Preconditioner<Real> {
 public:
  MixedPrecisionAMG(const CSRMatrix<Real>& A_fp64, const AMGOptions& opts = {});

  void apply(const View1D<Real>& r, View1D<Real>& z) const override;
  bool is_nonlinear() const override { return true; }

  /**
   * Re-scales A_fp64_new in FP64 -> FP32 and forwards to AnisotropicAMG<Real32>::update_values().
   */
  void update_values(const CSRMatrix<Real>& A_fp64_new);

  int num_levels() const { return amg_fp32_->num_levels(); }
  Real operator_complexity() const { return amg_fp32_->operator_complexity(); }
  Real scale_factor() const { return scale_; }
  int num_full_builds() const { return amg_fp32_->num_full_builds(); }
  int num_value_updates() const { return amg_fp32_->num_value_updates(); }

 private:
  static CSRMatrix<Real32> scale_and_cast_fp32(const CSRMatrix<Real>& A_fp64, Real& out_scale);

  Real scale_{1.0};
  std::unique_ptr<AnisotropicAMG<Real32>> amg_fp32_;
  mutable View1D<Real32> r32_;
  mutable View1D<Real32> z32_;
};

}  // namespace openmold::linalg
