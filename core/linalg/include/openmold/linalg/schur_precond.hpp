#pragma once

#include <openmold/common/comm.hpp>
#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/linalg/sparse_matrix.hpp>

#include <memory>

namespace openmold::linalg {

enum class SchurApproxType {
  // Inverse-viscosity-weighted pressure mass matrix: S_hat = C + alpha_S * M_{eta^-1}
  // Provably contrast-independent across 10^6x frozen-skin viscosity jumps (Grinevich-Olshanskii).
  ViscosityMass,
  // Weighted BFBT least-squares commutator (Rudi-Stadler-Ghattas 2017):
  //   S_hat^{-1} = K_p^{-1} (C + B D_u^{-1} A_u D_u^{-1} B^T) K_p^{-1},  K_p = C + B D_u^{-1} B^T.
  WeightedBFBT,
  // Pressure Convection-Diffusion (Kay-Loghin-Wathen):
  // Uses explicit pressure convection-diffusion operator F_p if provided, or falls back to
  // commutator w-BFBT (convective) / viscosity-weighted mass (creeping Stokes).
  PCD,
};

struct SchurSolverOptions {
  SchurApproxType schur_type{SchurApproxType::ViscosityMass};
  int max_iters{200};
  int restart{40};
  Real rel_tol{1e-10};
  Real abs_tol{1e-14};
  Real inner_vel_tol{1e-2};
  int inner_vel_max_iters{30};
  Real inner_schur_tol{1e-2};
  int inner_schur_max_iters{30};
  Real mass_scale{1.0};
  bool project_pressure_nullspace{false};
  AMGOptions vel_amg_opts{};
  AMGOptions schur_amg_opts{};
};

struct SaddlePointResult {
  bool converged{false};
  int iterations{0};
  Real initial_residual{0.0};
  Real final_residual{0.0};
  Real relative_residual{0.0};
  Real velocity_residual{0.0};
  Real continuity_residual{0.0};
};

/**
 * Coupled variable-viscosity Stokes / Navier-Stokes saddle-point solver & block-triangular
 * right preconditioner:
 *
 *   [ A_u   B^T ] [ u ] = [ f_u ]
 *   [ B    -C   ] [ p ]   [ g_p ]
 *
 * Preconditioner:
 *   P = [ A_hat_u   B^T    ]
 *       [ 0        -S_hat  ]
 *
 * where A_hat_u^{-1} uses OpenMold's AnisotropicAMG (Notay K-cycle + Lottes 4th-kind Chebyshev)
 * and S_hat^{-1} uses either the viscosity-weighted pressure mass matrix M_{eta^-1}, weighted
 * BFBT commutator (w-BFBT), or Pressure Convection-Diffusion (PCD).
 *
 * Solved with right-preconditioned Flexible GMRES (FGMRES) achieving O(1) iterations even
 * across 10^6x molten-core to frozen-skin viscosity jumps.
 */
class ViscositySchurSolver {
 public:
  ViscositySchurSolver(
      const CSRMatrix<Real>& A_u,
      const CSRMatrix<Real>& B,
      const CSRMatrix<Real>& Bt,
      const View1D<Real>& cell_eta,
      const View1D<Real>& cell_vol,
      const SchurSolverOptions& opts = {},
      const View1D<Real>& C_diag = View1D<Real>(),
      const CSRMatrix<Real>& F_p = CSRMatrix<Real>{});

  // Apply coupled saddle-point operator: [y_u; y_p] = K * [u; p].
  void apply_operator(
      const View1D<Real>& u,
      const View1D<Real>& p,
      View1D<Real>& y_u,
      View1D<Real>& y_p) const;

  // Apply block-triangular right preconditioner: P * [z_u; z_p] = [r_u; r_p].
  void apply_preconditioner(
      const View1D<Real>& r_u,
      const View1D<Real>& r_p,
      View1D<Real>& z_u,
      View1D<Real>& z_p) const;

  // Solve coupled [u; p] system using right-preconditioned FGMRES.
  SaddlePointResult solve(
      const View1D<Real>& f_u,
      const View1D<Real>& g_p,
      View1D<Real>& u,
      View1D<Real>& p,
      const Communicator& comm = {}) const;

  // Convenience overload operating on concatenated [u; p] vector of length n_u + n_p.
  SaddlePointResult solve_coupled(
      const View1D<Real>& rhs_up,
      View1D<Real>& sol_up,
      const Communicator& comm = {}) const;

  Index num_vel_dofs() const { return n_u_; }
  Index num_pres_dofs() const { return n_p_; }
  SchurApproxType schur_type() const { return opts_.schur_type; }
  bool is_velocity_symmetric() const { return vel_symmetric_; }

 private:
  void apply_schur_inv(const View1D<Real>& r_p, View1D<Real>& z_p) const;
  void apply_vel_inv(const View1D<Real>& rhs_u, View1D<Real>& z_u) const;
  void solve_kp(const View1D<Real>& rhs_p, View1D<Real>& sol_p) const;
  void project_zero_mean(View1D<Real>& p) const;

  Index n_u_{0};
  Index n_p_{0};
  SchurSolverOptions opts_;
  bool vel_symmetric_{true};
  bool has_C_{false};
  bool has_Fp_{false};
  bool pin_kp_zero_{false};

  CSRMatrix<Real> A_u_;
  CSRMatrix<Real> B_;
  CSRMatrix<Real> Bt_;
  CSRMatrix<Real> F_p_;
  CSRMatrix<Real> K_p_;

  View1D<Real> cell_eta_;
  View1D<Real> cell_vol_;
  View1D<Real> C_diag_;
  View1D<Real> inv_s_mass_;  // 1 / (C_i + mass_scale * vol_i / eta_i)
  View1D<Real> inv_diag_u_;  // 1 / diag(A_u)

  std::unique_ptr<AnisotropicAMG<Real>> vel_amg_;
  std::unique_ptr<AnisotropicAMG<Real>> kp_amg_;

  // Reusable device scratch buffers for preconditioner application.
  mutable View1D<Real> tmp_u1_;
  mutable View1D<Real> tmp_u2_;
  mutable View1D<Real> tmp_p1_;
  mutable View1D<Real> tmp_p2_;
};

}  // namespace openmold::linalg
