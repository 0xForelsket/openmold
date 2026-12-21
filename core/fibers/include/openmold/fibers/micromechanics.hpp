#pragma once

#include <openmold/common/types.hpp>
#include <openmold/fibers/orientation_solver.hpp>

#include <array>
#include <vector>

namespace openmold::fibers {

/**
 * Isotropic polymer matrix thermoelastic properties (SI units).
 */
struct MatrixProperties {
  Real E{2.8e9};      // Young's modulus [Pa]
  Real nu{0.39};      // Poisson's ratio [-]
  Real alpha{8.5e-5}; // Isotropic linear CTE [1/K]
};

/**
 * Transversely isotropic reinforcing fiber properties (axis 1 = fiber axis, SI units).
 */
struct FiberProperties {
  Real E1{7.2e10};          // Longitudinal Young's modulus [Pa]
  Real E2{7.2e10};          // Transverse Young's modulus [Pa]
  Real G12{2.950819672e10}; // Longitudinal shear modulus [Pa] (if <= 0, isotropic E1/(2*(1+nu12)))
  Real nu12{0.22};          // Major Poisson's ratio (-eps2 / eps1 under uniaxial 1-loading)
  Real nu23{0.22};          // Transverse-plane Poisson's ratio
  Real alpha1{5.0e-6};      // Longitudinal CTE [1/K]
  Real alpha2{5.0e-6};      // Transverse CTE [1/K]
  Real aspect_ratio{25.0};  // Fiber aspect ratio a_r = L / D (> 1 for prolate fibers)
  Real volume_fraction{0.18}; // Fiber volume fraction v_f in [0, 1]

  static FiberProperties isotropic_glass(
      Real E, Real nu, Real alpha, Real aspect_ratio, Real volume_fraction) {
    FiberProperties f;
    f.E1 = E;
    f.E2 = E;
    f.G12 = E / (2.0 * (1.0 + nu));
    f.nu12 = nu;
    f.nu23 = nu;
    f.alpha1 = alpha;
    f.alpha2 = alpha;
    f.aspect_ratio = aspect_ratio;
    f.volume_fraction = volume_fraction;
    return f;
  }

  static FiberProperties transversely_isotropic(
      Real E1,
      Real E2,
      Real G12,
      Real nu12,
      Real nu23,
      Real alpha1,
      Real alpha2,
      Real aspect_ratio,
      Real volume_fraction) {
    FiberProperties f;
    f.E1 = E1;
    f.E2 = E2;
    f.G12 = G12;
    f.nu12 = nu12;
    f.nu23 = nu23;
    f.alpha1 = alpha1;
    f.alpha2 = alpha2;
    f.aspect_ratio = aspect_ratio;
    f.volume_fraction = volume_fraction;
    return f;
  }
};

/**
 * Full 6x6 symmetric anisotropic stiffness (or compliance) matrix in engineering Voigt notation:
 *   Index order: 0:(xx), 1:(yy), 2:(zz), 3:(yz), 4:(xz), 5:(xy)
 *   Stress: sigma_V = [s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]^T
 *   Strain: eps_V   = [e_xx, e_yy, e_zz, 2*e_yz, 2*e_xz, 2*e_xy]^T
 *   Constitutive law: sigma_V = C_V * (eps_V - alpha_V * dT)
 */
struct StiffnessMatrix6x6 {
  Real c[6][6]{};

  Real& operator()(int i, int j) { return c[i][j]; }
  Real operator()(int i, int j) const { return c[i][j]; }

  void symmetrize();
  Real max_symmetry_error() const;
  StiffnessMatrix6x6 inverse() const;
  Real min_eigenvalue() const;
  bool is_positive_definite(Real tol = 0.0) const;

  std::array<Real, 6> multiply(const std::array<Real, 6>& v) const;
  std::array<Real, 36> to_row_major() const;
};

/**
 * 6-component anisotropic CTE vector in engineering Voigt notation:
 *   v = [alpha_xx, alpha_yy, alpha_zz, 2*alpha_yz, 2*alpha_xz, 2*alpha_xy]^T
 * so that engineering thermal strain is eps_th_V = alpha_V * dT.
 */
struct CTEVector6 {
  Real v[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  Real& operator[](int i) { return v[i]; }
  Real operator[](int i) const { return v[i]; }

  Real alpha_xx() const { return v[0]; }
  Real alpha_yy() const { return v[1]; }
  Real alpha_zz() const { return v[2]; }
  Real gamma_yz() const { return v[3]; }
  Real gamma_xz() const { return v[4]; }
  Real gamma_xy() const { return v[5]; }

  // Returns the true symmetric 2nd-order thermal expansion tensor alpha_ij (shear halved).
  SymTensor2 to_sym_tensor() const {
    return SymTensor2{v[0], v[1], v[2], 0.5 * v[5], 0.5 * v[4], 0.5 * v[3]};
  }
};

/**
 * Exact 4th-order Eshelby tensor S_ijkl (minor-symmetric, NOT major-symmetric)
 * stored in Voigt index ordering (0:11, 1:22, 2:33, 3:23, 4:13, 5:12):
 *   s[I][J] = raw tensor component S_{(ij)(kl)}
 *   mandel[I][J] = w_I * w_J * S_{(ij)(kl)} with w = (1, 1, 1, sqrt(2), sqrt(2), sqrt(2)).
 */
struct EshelbyTensor {
  Real s[6][6]{};
  Real mandel[6][6]{};

  Real operator()(int i, int j, int k, int l) const;
};

/**
 * Unidirectional composite effective properties (fibers aligned along axis 1).
 */
struct UnidirectionalProperties {
  StiffnessMatrix6x6 C_ud;
  Real alpha1{0.0};  // Longitudinal CTE [1/K]
  Real alpha2{0.0};  // Transverse CTE [1/K]

  // Extracted engineering moduli from C_ud^{-1}:
  Real E1{0.0};
  Real E2{0.0};
  Real G12{0.0};
  Real G23{0.0};
  Real nu12{0.0};
  Real nu23{0.0};
};

/**
 * Orientation-averaged effective anisotropic stiffness and CTE for FEM warpage input.
 */
struct EffectiveProperties {
  StiffnessMatrix6x6 C_eff;
  CTEVector6 alpha_eff;
};

/**
 * Classical Voigt-Reuss and Hashin-Shtrikman elastic bounds for isotropic two-phase composites
 * (valid when both phases are isotropic; uses isotropic equivalent moduli if fiber is anisotropic).
 */
struct ElasticBounds {
  Real K_reuss{0.0};
  Real K_hs_lower{0.0};
  Real K_hs_upper{0.0};
  Real K_voigt{0.0};

  Real G_reuss{0.0};
  Real G_hs_lower{0.0};
  Real G_hs_upper{0.0};
  Real G_voigt{0.0};
};

/**
 * Constructs an isotropic 6x6 Voigt stiffness matrix from (E, nu).
 */
StiffnessMatrix6x6 isotropic_stiffness(Real E, Real nu);

/**
 * Constructs a transversely isotropic 6x6 Voigt stiffness matrix (symmetry axis 1).
 */
StiffnessMatrix6x6 transversely_isotropic_stiffness(
    Real E1, Real E2, Real G12, Real nu12, Real nu23);

/**
 * Computes the exact analytical Eshelby tensor S_ijkl (Mura 1987 / Tandon-Weng 1984)
 * for a spheroidal inclusion aligned along axis 1 (prolate a_r > 1, sphere a_r = 1,
 * or oblate 0 < a_r < 1) embedded in an isotropic matrix with Poisson's ratio nu_m.
 */
EshelbyTensor eshelby_spheroid(Real aspect_ratio, Real nu_matrix);

/**
 * Computes unidirectional effective stiffness C_ud (Benveniste 1987 Mori-Tanaka)
 * and exact Rosen-Hashin / Levin-Benveniste unidirectional CTE (alpha1, alpha2).
 */
UnidirectionalProperties mori_tanaka_unidirectional(
    const MatrixProperties& mat, const FiberProperties& fib);

/**
 * Performs Advani-Tucker (1987) 4th-order orientation averaging of C_ud using (A, A4)
 * and Camacho-Tucker (1990) thermoelastic orientation averaging for alpha_eff:
 *   C_eff = <C_ud>(A, A4)
 *   alpha_eff = C_eff^{-1} : <C_ud : alpha_ud>(A)
 */
EffectiveProperties advani_tucker_average(
    const UnidirectionalProperties& ud,
    const SymTensor2& A,
    const SymTensor4& A4);

/**
 * End-to-end micromechanical homogenization: Mori-Tanaka + closure + Advani-Tucker averaging.
 */
EffectiveProperties homogenize(
    const MatrixProperties& mat,
    const FiberProperties& fib,
    const SymTensor2& A,
    ClosureModel closure = ClosureModel::IBOF);

/**
 * Homogenizes an entire 3D FVM FiberFieldState into per-cell effective (C_eff, alpha_eff)
 * for direct 1-to-1 transfer into core/fem structural warpage elements.
 * If use_local_length is true, updates aspect_ratio = L_c / fiber_diameter per cell.
 */
std::vector<EffectiveProperties> homogenize_field(
    const MatrixProperties& mat,
    const FiberProperties& fib,
    const FiberFieldState& field,
    ClosureModel closure = ClosureModel::IBOF,
    bool use_local_length = false,
    Real fiber_diameter = 1.3e-5);

/**
 * Computes classical Voigt-Reuss and Hashin-Shtrikman bulk and shear modulus bounds
 * for an isotropic two-phase composite (using matrix and isotropic fiber properties).
 */
ElasticBounds compute_isotropic_bounds(
    const MatrixProperties& mat, const FiberProperties& fib);

}  // namespace openmold::fibers
