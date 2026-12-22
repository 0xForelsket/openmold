#pragma once

#include <openmold/common/types.hpp>
#include <openmold/fem/elements.hpp>

#include <array>
#include <cmath>
#include <vector>

namespace openmold::fem {

// ============================================================================
// CRIMS (Corrected Residual In-Mold Stress) & Empirical-Hybrid Shrinkage Model
// ============================================================================
//
// Industry-standard Moldflow CRIMS anisotropic parallel/perpendicular shrinkage
// calibration model mapping local thermo-mechanical molding state:
//   - pvT volumetric shrinkage S_v
//   - Crystallization & cooling-rate history (chi_c, dT/dt)
//   - Cavity packing pressure at freeze-off P_pack
//   - Frozen-layer skin fraction f_frozen
//   - 2nd-order symmetric fiber orientation tensor A (trace = 1)
//
// into calibrated principal shrinkage strains S_1 (parallel to primary fiber
// axis e_1), S_2 (perpendicular in-plane e_2), S_3 (through-thickness e_3) via
// 6 material calibration coefficients A1..A6:
//
//   S_k = A1 * (S_v / 3)
//       + A2 * (chi_c + w_cool * ln(1 + Tdot_ref / Tdot))
//       + A3 * (P_pack / P_ref)
//       + A4 * f_frozen
//       + A5 * S_v * (lambda_k - 1/3)
//       + A6 * f_frozen * (lambda_k - 1/3)
//
// Because sum_k (lambda_k - 1/3) = trace(A) - 1 = 0, the anisotropic orientation
// terms (A5, A6) are strictly trace-free and redistribute shrinkage between
// parallel and perpendicular fiber axes without distorting volumetric balance.
//
// Principal incompatible strain eps_local = [-S_1, -S_2, -S_3, 0, 0, 0]^T is
// transformed to global XYZ coordinates using the exact 6x6 Bond strain matrix
// M_eps(Q) constructed from the right-handed orthonormal eigenvector frame Q of A.

/// Lightweight symmetric 2nd-order 3D fiber orientation tensor A = <p (x) p>.
/// Avoids coupling openmold_fem to openmold_fibers while matching its layout.
struct OrientationTensor3D {
  Real a11{1.0 / 3.0};
  Real a22{1.0 / 3.0};
  Real a33{1.0 / 3.0};
  Real a12{0.0};
  Real a13{0.0};
  Real a23{0.0};

  static constexpr OrientationTensor3D isotropic() noexcept {
    return {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0};
  }

  static constexpr OrientationTensor3D aligned_x() noexcept {
    return {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  }

  static OrientationTensor3D from_direction(const Vec3& p) noexcept;

  constexpr Real trace() const noexcept { return a11 + a22 + a33; }
};

/// Exact eigendecomposition of a symmetric 3x3 orientation tensor A = Q * diag(lambda) * Q^T.
/// Eigenvalues are sorted descending: lambda[0] >= lambda[1] >= lambda[2].
/// Columns of row-major 3x3 Q are right-handed orthonormal eigenvectors (det(Q) = +1).
struct PrincipalFrame {
  std::array<Real, 3> lambda{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
  Mat33 Q{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

  Vec3 axis(int k) const noexcept {
    return {Q[0 * 3 + k], Q[1 * 3 + k], Q[2 * 3 + k]};
  }
};

/// Compute exact right-handed symmetric eigendecomposition of fiber orientation tensor A.
/// Projects slightly non-physical inputs onto the valid simplex (lambda_k >= 0, sum = 1).
PrincipalFrame eigendecompose_orientation(const OrientationTensor3D& A);

/// Explicit 6x6 Auld/Bond stress transformation matrix M_sigma(Q) in engineering Voigt
/// ordering [xx, yy, zz, yz, xz, xy], mapping local principal stress to global XYZ:
///   sigma_global = M_sigma(Q) * sigma_local
///   C_global     = M_sigma(Q) * C_local * M_sigma(Q)^T.
Mat66 bond_stress_matrix(const Mat33& Q) noexcept;

/// Explicit 6x6 Auld/Bond engineering strain transformation matrix M_eps(Q) in Voigt
/// ordering [xx, yy, zz, gamma_yz, gamma_xz, gamma_xy], mapping local principal strain
/// to global XYZ:
///   eps_global = M_eps(Q) * eps_local,  satisfying M_sigma(Q)^T * M_eps(Q) = I_6.
Mat66 bond_strain_matrix(const Mat33& Q) noexcept;

/// 6-parameter Moldflow CRIMS calibration constants A1..A6 and normalization scales.
struct CRIMSCoefficients {
  Real A1{0.65};    ///< Isotropic pvT volumetric shrinkage multiplier (S_v / 3)
  Real A2{0.008};   ///< Crystallization & cooling-rate shrinkage multiplier
  Real A3{-0.0022}; ///< Packing pressure shrinkage reduction multiplier (P_pack / P_ref)
  Real A4{-0.004};  ///< Frozen-layer fraction isotropic restraint multiplier (f_frozen)
  Real A5{-0.25};   ///< Fiber-orientation anisotropic volumetric coupling (S_v * (lambda - 1/3))
  Real A6{-0.002};  ///< Frozen-layer orientation anisotropy coupling (f_frozen * (lambda - 1/3))

  Real P_ref{50.0e6};         ///< Reference cavity packing pressure [Pa]
  Real Tdot_ref{10.0};        ///< Reference cooling rate [K/s]
  Real cool_rate_weight{0.1}; ///< Weight of log cooling-rate term in crystallization descriptor

  std::array<Real, 6> as_array() const noexcept { return {A1, A2, A3, A4, A5, A6}; }

  static CRIMSCoefficients from_array(
      const std::array<Real, 6>& a,
      Real P_ref_val = 50.0e6,
      Real Tdot_ref_val = 10.0,
      Real cool_weight = 0.1) noexcept {
    CRIMSCoefficients c;
    c.A1 = a[0];
    c.A2 = a[1];
    c.A3 = a[2];
    c.A4 = a[3];
    c.A5 = a[4];
    c.A6 = a[5];
    c.P_ref = P_ref_val;
    c.Tdot_ref = Tdot_ref_val;
    c.cool_rate_weight = cool_weight;
    return c;
  }

  /// Pre-calibrated industrial PA66-GF30 (30% glass fiber polyamide 66):
  /// Yields ~0.35-0.45% parallel shrinkage vs ~1.0-1.2% transverse shrinkage.
  static CRIMSCoefficients pa66_gf30() noexcept;

  /// Pre-calibrated unfilled amorphous ABS:
  /// Yields ~0.45-0.55% nearly isotropic shrinkage with slight flow-direction chain recoil.
  static CRIMSCoefficients unfilled_abs() noexcept;

  /// Pre-calibrated semi-crystalline unfilled PP homopolymer:
  /// High volumetric + crystallization shrinkage (~1.4-1.8%), strong pressure sensitivity.
  static CRIMSCoefficients pp_homopolymer() noexcept;
};

/// Local cell/coupon molding history state input to the CRIMS shrinkage evaluator.
struct CRIMSLocalState {
  Real volumetric_shrinkage{0.045};  ///< pvT / Tait volumetric shrinkage S_v >= 0 [-]
  Real crystallinity{0.0};           ///< Crystallinity fraction chi_c in [0, 1] [-]
  Real cooling_rate{10.0};           ///< Local cooling rate magnitude |dT/dt| [K/s] (> 0)
  Real packing_pressure{50.0e6};     ///< Packing pressure at solidification [Pa] (>= 0)
  Real frozen_layer_fraction{0.25};  ///< Frozen skin layer fraction f_frozen in [0, 1] [-]
  OrientationTensor3D orientation{}; ///< 2nd-order symmetric fiber orientation tensor A
};

/// Output of CRIMS anisotropic shrinkage evaluation at one material point / cell.
struct CRIMSEvalResult {
  /// Calibrated positive linear shrinkages along principal axes (e_1, e_2, e_3) [-].
  Real shrinkage_parallel{0.0};
  Real shrinkage_perpendicular{0.0};
  Real shrinkage_thickness{0.0};

  /// Incompatible CRIMS strain in principal fiber coordinates: [-S_1, -S_2, -S_3, 0, 0, 0].
  Vec6 eps_local{zero_vec6()};

  /// Incompatible CRIMS strain rotated to global XYZ coordinates via Bond matrix M_eps(Q).
  /// Plugs directly into WarpageProblem::cell_eps0.
  Vec6 eps_global{zero_vec6()};

  /// Equivalent constrained residual stress sigma_crims = -C_global * eps_global [Pa]
  /// (populated when a non-null C_global stiffness tensor is supplied).
  Vec6 sigma_residual_global{zero_vec6()};

  /// Principal fiber orientation frame (eigenvalues + right-handed Q).
  PrincipalFrame frame{};
};

/// Compute the 6-element CRIMS linear regressor basis vector phi(state, lambda_k)
/// such that S_k = dot(A1..A6, phi).
std::array<Real, 6> crims_basis_vector(
    const CRIMSLocalState& state,
    Real lambda_k,
    Real P_ref = 50.0e6,
    Real Tdot_ref = 10.0,
    Real cool_rate_weight = 0.1) noexcept;

/// Evaluate the CRIMS anisotropic shrinkage model at a single material point / cell.
CRIMSEvalResult evaluate_crims(
    const CRIMSCoefficients& coeffs,
    const CRIMSLocalState& state,
    const Mat66* C_global = nullptr);

/// Evaluate CRIMS across an entire mesh of cells in parallel using Kokkos::parallel_for,
/// writing global incompatible strains into cell_eps0_out (and optionally equivalent
/// constrained residual stresses into cell_sigma0_out if both cell_C_global and
/// cell_sigma0_out are provided).
void evaluate_crims_field(
    const CRIMSCoefficients& coeffs,
    const std::vector<CRIMSLocalState>& states,
    std::vector<Vec6>& cell_eps0_out,
    const std::vector<Mat66>* cell_C_global = nullptr,
    std::vector<Vec6>* cell_sigma0_out = nullptr);

// ============================================================================
// Pure-C++ Least-Squares CRIMS Calibration Fitter (Coupon DOE -> A1..A6)
// ============================================================================

/// Single measured molding shrinkage coupon DOE run (e.g. Taguchi / full-factorial
/// sweep over packing pressure, wall thickness, and mold temperature).
struct CRIMSCouponRun {
  CRIMSLocalState state{};
  Real measured_parallel_shrinkage{0.0};      ///< Measured parallel linear shrinkage S_par [-]
  Real measured_perpendicular_shrinkage{0.0}; ///< Measured perpendicular linear shrinkage S_perp [-]
  bool has_thickness_measurement{false};      ///< Optional 3rd equation for through-thickness S_3
  Real measured_thickness_shrinkage{0.0};     ///< Measured thickness linear shrinkage S_3 [-]
  Real weight{1.0};                           ///< Positive statistical weight (> 0)
};

/// Options controlling the Householder QR least-squares CRIMS calibration fitter.
struct CRIMSFitOptions {
  Real ridge_lambda{0.0};     ///< Optional Tikhonov L2 regularization (>= 0; 0 = exact OLS)
  Real P_ref{50.0e6};         ///< Reference packing pressure [Pa]
  Real Tdot_ref{10.0};        ///< Reference cooling rate [K/s]
  Real cool_rate_weight{0.1}; ///< Weight of log cooling-rate term in crystallization descriptor
};

/// Diagnostics and calibrated A1..A6 coefficients returned by fit_crims_coefficients().
struct CRIMSFitResult {
  CRIMSCoefficients coeffs{};
  bool converged{false};
  int num_equations{0};
  Real rmse_parallel{0.0};
  Real rmse_perpendicular{0.0};
  Real rmse_total{0.0};
  Real max_abs_error{0.0};
  Real r_squared{0.0};
  Real condition_number{0.0};
};

/// Fit CRIMS calibration coefficients A1..A6 from measured parallel & perpendicular
/// shrinkage coupon DOE runs using pure-C++ weighted Householder QR least squares.
CRIMSFitResult fit_crims_coefficients(
    const std::vector<CRIMSCouponRun>& runs,
    const CRIMSFitOptions& opts = {});

}  // namespace openmold::fem
