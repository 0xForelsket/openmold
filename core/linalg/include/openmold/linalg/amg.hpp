#pragma once

#include <openmold/linalg/smoothers.hpp>
#include <openmold/linalg/sparse_matrix.hpp>
#include <memory>
#include <vector>

namespace openmold::linalg {

struct AMGOptions {
  // Classical strength-of-connection threshold: -a_ij >= theta * max_{k != i}(-a_ik).
  // Automatically detects anisotropic thin-wall BLM prism couplings and semi-coarsens!
  Real strength_threshold{0.25};
  // Use double-pairwise aggregation (coarsening factor ~4) vs single pairwise (~2).
  bool double_pairwise{true};
  // Apply strength-filtered Jacobi prolongation smoothing (Smoothed Aggregation AMG).
  bool smooth_prolongation{true};
  // Prolongation damping factor (auto-scaled by spectral radius of D_f^{-1} A_f).
  Real prolong_omega{4.0 / 3.0};
  // Pre- and post-smoothing Chebyshev polynomial degree.
  int smoother_degree{2};
  // Maximum hierarchy depth and coarsest direct-solve threshold.
  int max_levels{16};
  Index max_coarse_size{64};
};

/**
 * From-scratch Anisotropic Semi-Coarsened Smoothed-Aggregation Algebraic Multigrid (SA-AMG).
 *
 * Key properties for injection molding BLM prism meshes:
 * - Strength-of-connection filters weak in-plane couplings on 50:1 thin-wall prisms,
 *   forcing pairwise aggregation to semi-coarsen across the thin wall first.
 * - Filtered prolongation smoothing P = (I - omega D_f^{-1} A_f) P_0 preserves constant
 *   nullspace and avoids smearing across weak directions.
 * - Galerkin coarse operators A_c = P^T A P remain strictly SPD for symmetric problems.
 * - Supports both FP64 and FP32 instantiations for mixed-precision FGMRES preconditioning.
 */
template <typename Scalar>
class AnisotropicAMG final : public Preconditioner<Scalar> {
 public:
  AnisotropicAMG(const CSRMatrix<Scalar>& A, const AMGOptions& opts = {});

  void apply(const View1D<Scalar>& r, View1D<Scalar>& z) const override;

  int num_levels() const { return static_cast<int>(levels_.size()); }
  Index level_rows(int lvl) const { return levels_[lvl].A.num_rows; }
  Offset level_nnz(int lvl) const { return levels_[lvl].A.nnz; }
  Real operator_complexity() const;

 private:
  struct Level {
    CSRMatrix<Scalar> A;
    CSRMatrix<Scalar> P;  // Prolongation: coarse -> fine
    CSRMatrix<Scalar> R;  // Restriction: fine -> coarse (P^T)
    std::unique_ptr<ChebyshevSmoother<Scalar>> smoother;
    // Dense coarsest matrix factorization (only populated on coarsest level).
    std::vector<Real> coarse_lu;
    std::vector<Index> coarse_piv;

    mutable View1D<Scalar> res;
    mutable View1D<Scalar> rhs;
    mutable View1D<Scalar> sol;
  };

  void v_cycle(int lvl, const View1D<Scalar>& b, View1D<Scalar>& x, bool zero_init) const;
  void solve_coarsest(const Level& lvl, const View1D<Scalar>& b, View1D<Scalar>& x) const;

  AMGOptions opts_;
  std::vector<Level> levels_;
};

/**
 * Mixed-Precision AMG Preconditioner:
 * Builds and runs an FP32 AnisotropicAMG hierarchy on device while exposing a
 * Preconditioner<double> interface for FP64 outer FGMRES solves.
 */
class MixedPrecisionAMG final : public Preconditioner<Real> {
 public:
  MixedPrecisionAMG(const CSRMatrix<Real>& A_fp64, const AMGOptions& opts = {});

  void apply(const View1D<Real>& r, View1D<Real>& z) const override;

  int num_levels() const { return amg_fp32_->num_levels(); }
  Real operator_complexity() const { return amg_fp32_->operator_complexity(); }

 private:
  std::unique_ptr<AnisotropicAMG<Real32>> amg_fp32_;
  mutable View1D<Real32> r32_;
  mutable View1D<Real32> z32_;
};

}  // namespace openmold::linalg
