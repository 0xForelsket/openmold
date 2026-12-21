#include <openmold/fibers/micromechanics.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace openmold::fibers {

namespace {

constexpr Real kPi = 3.14159265358979323846;

constexpr int kVoigtIdx[3][3] = {
    {0, 5, 4},
    {5, 1, 3},
    {4, 3, 2},
};

constexpr int kVoigtPair[6][2] = {
    {0, 0},
    {1, 1},
    {2, 2},
    {1, 2},
    {0, 2},
    {0, 1},
};

constexpr Real kMandelWeight[6] = {
    1.0,
    1.0,
    1.0,
    1.4142135623730950488,
    1.4142135623730950488,
    1.4142135623730950488,
};

using Mat6 = std::array<std::array<Real, 6>, 6>;
using Vec6 = std::array<Real, 6>;

inline Real kronecker(int i, int j) { return (i == j) ? 1.0 : 0.0; }

Mat6 mat6_zero() {
  Mat6 M{};
  for (auto& row : M) row.fill(0.0);
  return M;
}

Mat6 mat6_identity() {
  Mat6 M = mat6_zero();
  for (int i = 0; i < 6; ++i) M[i][i] = 1.0;
  return M;
}

Mat6 mat6_add(const Mat6& A, const Mat6& B) {
  Mat6 C{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) C[i][j] = A[i][j] + B[i][j];
  return C;
}

Mat6 mat6_sub(const Mat6& A, const Mat6& B) {
  Mat6 C{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) C[i][j] = A[i][j] - B[i][j];
  return C;
}

Mat6 mat6_scale(Real s, const Mat6& A) {
  Mat6 C{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) C[i][j] = s * A[i][j];
  return C;
}

Mat6 mat6_mul(const Mat6& A, const Mat6& B) {
  Mat6 C = mat6_zero();
  for (int i = 0; i < 6; ++i) {
    for (int k = 0; k < 6; ++k) {
      const Real aik = A[i][k];
      if (aik == 0.0) continue;
      for (int j = 0; j < 6; ++j) {
        C[i][j] += aik * B[k][j];
      }
    }
  }
  return C;
}

Mat6 mat6_transpose(const Mat6& A) {
  Mat6 T{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) T[i][j] = A[j][i];
  return T;
}

Vec6 mat6_vec(const Mat6& A, const Vec6& x) {
  Vec6 y{};
  y.fill(0.0);
  for (int i = 0; i < 6; ++i) {
    Real s = 0.0;
    for (int j = 0; j < 6; ++j) s += A[i][j] * x[j];
    y[i] = s;
  }
  return y;
}

// Gauss-Jordan 6x6 matrix inversion with partial pivoting.
Mat6 mat6_inv(const Mat6& A_in) {
  Real aug[6][12]{};
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      aug[i][j] = A_in[i][j];
      aug[i][6 + j] = (i == j) ? 1.0 : 0.0;
    }
  }

  for (int col = 0; col < 6; ++col) {
    int pivot = col;
    Real max_val = std::abs(aug[col][col]);
    for (int row = col + 1; row < 6; ++row) {
      const Real v = std::abs(aug[row][col]);
      if (v > max_val) {
        max_val = v;
        pivot = row;
      }
    }
    if (max_val <= 1e-30) {
      throw std::runtime_error("Singular 6x6 matrix encountered in micromechanics inversion");
    }
    if (pivot != col) {
      for (int j = 0; j < 12; ++j) std::swap(aug[col][j], aug[pivot][j]);
    }
    const Real inv_piv = 1.0 / aug[col][col];
    for (int j = 0; j < 12; ++j) aug[col][j] *= inv_piv;
    for (int row = 0; row < 6; ++row) {
      if (row == col) continue;
      const Real factor = aug[row][col];
      if (factor == 0.0) continue;
      for (int j = 0; j < 12; ++j) aug[row][j] -= factor * aug[col][j];
    }
  }

  Mat6 inv{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) inv[i][j] = aug[i][6 + j];
  return inv;
}

// Exact 6x6 symmetric matrix minimum eigenvalue via cyclic Jacobi iteration.
Real min_eigenvalue_sym6(const Real mat_in[6][6]) {
  Real a[6][6];
  Real scale = 0.0;
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      a[i][j] = 0.5 * (mat_in[i][j] + mat_in[j][i]);
      scale = std::max(scale, std::abs(a[i][j]));
    }
  }
  if (scale <= 1e-30) return 0.0;

  for (int sweep = 0; sweep < 60; ++sweep) {
    Real max_off = 0.0;
    for (int p = 0; p < 6; ++p)
      for (int q = p + 1; q < 6; ++q) max_off = std::max(max_off, std::abs(a[p][q]));
    if (max_off <= 1e-14 * scale) break;

    for (int p = 0; p < 6; ++p) {
      for (int q = p + 1; q < 6; ++q) {
        const Real apq = a[p][q];
        if (std::abs(apq) <= 1e-16 * (std::abs(a[p][p]) + std::abs(a[q][q]) + 1e-30 * scale)) {
          continue;
        }
        const Real tau = (a[q][q] - a[p][p]) / (2.0 * apq);
        const Real t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const Real c = 1.0 / std::sqrt(1.0 + t * t);
        const Real s = t * c;

        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for (int r = 0; r < 6; ++r) {
          if (r == p || r == q) continue;
          const Real arp = a[r][p];
          const Real arq = a[r][q];
          a[r][p] = a[p][r] = c * arp - s * arq;
          a[r][q] = a[q][r] = s * arp + c * arq;
        }
      }
    }
  }

  Real min_ev = a[0][0];
  for (int i = 1; i < 6; ++i) min_ev = std::min(min_ev, a[i][i]);
  return min_ev;
}

Mat6 voigt_stiffness_to_mandel(const StiffnessMatrix6x6& C_v) {
  Mat6 M{};
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      M[i][j] = kMandelWeight[i] * kMandelWeight[j] * C_v.c[i][j];
    }
  }
  return M;
}

StiffnessMatrix6x6 mandel_to_voigt_stiffness(const Mat6& C_m) {
  StiffnessMatrix6x6 C_v{};
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      C_v.c[i][j] = C_m[i][j] / (kMandelWeight[i] * kMandelWeight[j]);
    }
  }
  C_v.symmetrize();
  return C_v;
}

}  // namespace

// ============================================================================
// StiffnessMatrix6x6 & EshelbyTensor
// ============================================================================

void StiffnessMatrix6x6::symmetrize() {
  for (int i = 0; i < 6; ++i) {
    for (int j = i + 1; j < 6; ++j) {
      const Real avg = 0.5 * (c[i][j] + c[j][i]);
      c[i][j] = avg;
      c[j][i] = avg;
    }
  }
}

Real StiffnessMatrix6x6::max_symmetry_error() const {
  Real err = 0.0;
  for (int i = 0; i < 6; ++i) {
    for (int j = i + 1; j < 6; ++j) {
      err = std::max(err, std::abs(c[i][j] - c[j][i]));
    }
  }
  return err;
}

StiffnessMatrix6x6 StiffnessMatrix6x6::inverse() const {
  Mat6 M{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) M[i][j] = c[i][j];
  const Mat6 Minv = mat6_inv(M);
  StiffnessMatrix6x6 out{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) out.c[i][j] = Minv[i][j];
  out.symmetrize();
  return out;
}

Real StiffnessMatrix6x6::min_eigenvalue() const {
  return min_eigenvalue_sym6(c);
}

bool StiffnessMatrix6x6::is_positive_definite(Real tol) const {
  return min_eigenvalue() > tol;
}

std::array<Real, 6> StiffnessMatrix6x6::multiply(const std::array<Real, 6>& v) const {
  std::array<Real, 6> out{};
  for (int i = 0; i < 6; ++i) {
    Real s = 0.0;
    for (int j = 0; j < 6; ++j) s += c[i][j] * v[j];
    out[i] = s;
  }
  return out;
}

std::array<Real, 36> StiffnessMatrix6x6::to_row_major() const {
  std::array<Real, 36> flat{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) flat[static_cast<size_t>(6 * i + j)] = c[i][j];
  return flat;
}

Real EshelbyTensor::operator()(int i, int j, int k, int l) const {
  return s[kVoigtIdx[i][j]][kVoigtIdx[k][l]];
}

// ============================================================================
// Stiffness Constructors
// ============================================================================

StiffnessMatrix6x6 isotropic_stiffness(Real E, Real nu) {
  if (E <= 0.0 || nu <= -1.0 || nu >= 0.5) {
    throw std::invalid_argument("Invalid isotropic elastic constants (require E > 0, -1 < nu < 0.5)");
  }
  const Real mu = E / (2.0 * (1.0 + nu));
  const Real lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
  const Real c11 = lam + 2.0 * mu;

  StiffnessMatrix6x6 C{};
  C(0, 0) = C(1, 1) = C(2, 2) = c11;
  C(0, 1) = C(1, 0) = C(0, 2) = C(2, 0) = C(1, 2) = C(2, 1) = lam;
  C(3, 3) = C(4, 4) = C(5, 5) = mu;
  return C;
}

StiffnessMatrix6x6 transversely_isotropic_stiffness(
    Real E1, Real E2, Real G12, Real nu12, Real nu23) {
  if (E1 <= 0.0 || E2 <= 0.0) {
    throw std::invalid_argument("Fiber Young's moduli E1, E2 must be positive");
  }
  const Real g12_eff = (G12 > 0.0) ? G12 : (E1 / (2.0 * (1.0 + nu12)));
  const Real g23 = E2 / (2.0 * (1.0 + nu23));
  const Real nu21 = nu12 * (E2 / E1);
  const Real delta = (1.0 + nu23) * (1.0 - nu23 - 2.0 * nu12 * nu21);
  if (g12_eff <= 0.0 || g23 <= 0.0 || delta <= 0.0) {
    throw std::invalid_argument(
        "Transversely isotropic fiber constants violate thermodynamic positive definiteness");
  }

  // Exact analytical inverse of the 6x6 transversely isotropic compliance matrix (axis 1).
  const Real c11 = E1 * (1.0 - nu23 * nu23) / delta;
  const Real c22 = E2 * (1.0 - nu12 * nu21) / delta;
  const Real c12 = E2 * nu12 * (1.0 + nu23) / delta;
  const Real c23 = E2 * (nu23 + nu12 * nu21) / delta;

  StiffnessMatrix6x6 C{};
  C(0, 0) = c11;
  C(1, 1) = C(2, 2) = c22;
  C(0, 1) = C(1, 0) = C(0, 2) = C(2, 0) = c12;
  C(1, 2) = C(2, 1) = c23;
  C(3, 3) = g23;
  C(4, 4) = C(5, 5) = g12_eff;
  return C;
}

// ============================================================================
// Exact Analytical Eshelby Tensor for Spheroid (Mura 1987 / Tandon-Weng 1984)
// ============================================================================

EshelbyTensor eshelby_spheroid(Real aspect_ratio, Real nu_m) {
  if (aspect_ratio <= 0.0 || nu_m <= -1.0 || nu_m >= 0.5) {
    throw std::invalid_argument("Invalid Eshelby parameters (require a_r > 0, -1 < nu_m < 0.5)");
  }

  EshelbyTensor E{};
  Real S1111 = 0.0, S2222 = 0.0, S1122 = 0.0, S2211 = 0.0, S2233 = 0.0;
  Real S2323 = 0.0, S1212 = 0.0;

  if (std::abs(aspect_ratio - 1.0) <= 1e-4) {
    // Exact sphere limit (avoids 0/0 cancellation near a_r = 1).
    const Real inv = 1.0 / (15.0 * (1.0 - nu_m));
    S1111 = S2222 = (7.0 - 5.0 * nu_m) * inv;
    S1122 = S2211 = S2233 = (5.0 * nu_m - 1.0) * inv;
    S2323 = S1212 = (4.0 - 5.0 * nu_m) * inv;
  } else if (aspect_ratio >= 1e5) {
    // Exact infinite circular cylinder limit (avoids floating-point cancellation for huge a_r).
    const Real inv = 1.0 / (8.0 * (1.0 - nu_m));
    S1111 = 0.0;
    S1122 = 0.0;
    S2211 = nu_m / (2.0 * (1.0 - nu_m));
    S2222 = (5.0 - 4.0 * nu_m) * inv;
    S2233 = (4.0 * nu_m - 1.0) * inv;
    S2323 = (3.0 - 4.0 * nu_m) * inv;
    S1212 = 0.25;
  } else {
    const Real a = aspect_ratio;
    const Real a2 = a * a;
    Real g = 0.0;
    if (a > 1.0) {
      // Prolate spheroid (a_1 = a > a_2 = a_3 = 1)
      const Real rt = std::sqrt(a2 - 1.0);
      g = (a / ((a2 - 1.0) * rt)) * (a * rt - std::acosh(a));
    } else {
      // Oblate spheroid (a_1 = a < a_2 = a_3 = 1)
      const Real rt = std::sqrt(1.0 - a2);
      g = (a / ((1.0 - a2) * rt)) * (std::acos(a) - a * rt);
    }

    // Exact Mura (1987) I-integrals for spheroid (a1 = a, a2 = a3 = 1):
    const Real I2 = 2.0 * kPi * g;
    const Real I1 = 4.0 * kPi * (1.0 - g);
    const Real I12 = 2.0 * kPi * (3.0 * g - 2.0) / (a2 - 1.0);
    const Real I11 = (4.0 * kPi / a2 - 2.0 * I12) / 3.0;
    const Real I22 = kPi - 0.25 * I12;

    const Real c = 1.0 / (8.0 * kPi * (1.0 - nu_m));
    const Real k12nu = 1.0 - 2.0 * nu_m;

    S1111 = c * (3.0 * a2 * I11 + k12nu * I1);
    S2222 = c * (3.0 * I22 + k12nu * I2);
    S1122 = c * (I12 - k12nu * I1);
    S2211 = c * (a2 * I12 - k12nu * I2);
    S2233 = c * (I22 - k12nu * I2);
    S2323 = 0.5 * c * (2.0 * I22 + k12nu * (2.0 * I2));
    S1212 = 0.5 * c * ((a2 + 1.0) * I12 + k12nu * (I1 + I2));
  }

  // Raw tensor components S_{(ij)(kl)} in Voigt order (0:11, 1:22, 2:33, 3:23, 4:13, 5:12)
  E.s[0][0] = S1111;
  E.s[1][1] = E.s[2][2] = S2222;
  E.s[0][1] = E.s[0][2] = S1122;
  E.s[1][0] = E.s[2][0] = S2211;
  E.s[1][2] = E.s[2][1] = S2233;
  E.s[3][3] = S2323;
  E.s[4][4] = E.s[5][5] = S1212;

  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      E.mandel[i][j] = kMandelWeight[i] * kMandelWeight[j] * E.s[i][j];
    }
  }
  return E;
}

// ============================================================================
// Mori-Tanaka Unidirectional Stiffness & Rosen-Hashin/Levin CTE
// ============================================================================

UnidirectionalProperties mori_tanaka_unidirectional(
    const MatrixProperties& mat, const FiberProperties& fib) {
  if (fib.volume_fraction < 0.0 || fib.volume_fraction > 1.0) {
    throw std::invalid_argument("Fiber volume fraction v_f must lie in [0, 1]");
  }

  const Real vf = fib.volume_fraction;
  const Real vm = 1.0 - vf;

  const StiffnessMatrix6x6 Cm_v = isotropic_stiffness(mat.E, mat.nu);
  const StiffnessMatrix6x6 Cf_v =
      transversely_isotropic_stiffness(fib.E1, fib.E2, fib.G12, fib.nu12, fib.nu23);

  UnidirectionalProperties ud{};
  if (vf <= 0.0) {
    ud.C_ud = Cm_v;
    ud.alpha1 = mat.alpha;
    ud.alpha2 = mat.alpha;
    ud.E1 = ud.E2 = mat.E;
    ud.G12 = ud.G23 = mat.E / (2.0 * (1.0 + mat.nu));
    ud.nu12 = ud.nu23 = mat.nu;
    return ud;
  }

  if (vf >= 1.0) {
    ud.C_ud = Cf_v;
    ud.alpha1 = fib.alpha1;
    ud.alpha2 = fib.alpha2;
    ud.E1 = fib.E1;
    ud.E2 = fib.E2;
    ud.G12 = (fib.G12 > 0.0) ? fib.G12 : (fib.E1 / (2.0 * (1.0 + fib.nu12)));
    ud.G23 = fib.E2 / (2.0 * (1.0 + fib.nu23));
    ud.nu12 = fib.nu12;
    ud.nu23 = fib.nu23;
    return ud;
  }

  // Perform all 4th-order tensor algebra in orthonormal Kelvin-Mandel 6x6 representation.
  const Mat6 Cm = voigt_stiffness_to_mandel(Cm_v);
  const Mat6 Cf = voigt_stiffness_to_mandel(Cf_v);
  const Mat6 Cm_inv = mat6_inv(Cm);
  const Mat6 dC = mat6_sub(Cf, Cm);

  const EshelbyTensor Esh = eshelby_spheroid(fib.aspect_ratio, mat.nu);
  Mat6 S_m{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) S_m[i][j] = Esh.mandel[i][j];

  const Mat6 I6 = mat6_identity();

  // Dilute strain concentration tensor: A_dil = [I + S * Cm^{-1} * (Cf - Cm)]^{-1}
  const Mat6 A_dil = mat6_inv(mat6_add(I6, mat6_mul(S_m, mat6_mul(Cm_inv, dC))));

  // Mori-Tanaka strain concentration tensor: A_mt = A_dil * [(1 - vf)*I + vf*A_dil]^{-1}
  const Mat6 denom = mat6_add(mat6_scale(vm, I6), mat6_scale(vf, A_dil));
  const Mat6 A_f = mat6_mul(A_dil, mat6_inv(denom));

  // Effective unidirectional stiffness: C_ud = Cm + vf * (Cf - Cm) * A_f
  const Mat6 C_ud_m = mat6_add(Cm, mat6_scale(vf, mat6_mul(dC, A_f)));
  ud.C_ud = mandel_to_voigt_stiffness(C_ud_m);

  // Exact Rosen-Hashin (1970) / Benveniste-Dvorak (1990) / Levin unidirectional CTE:
  //   C_ud * alpha_ud = vf * A_f^T * Cf * alpha_f + (1 - vf) * A_m^T * Cm * alpha_m
  // where (1 - vf) * A_m = I - vf * A_f (exact for all C_f, including C_f == C_m!).
  const Mat6 vm_Am = mat6_sub(I6, mat6_scale(vf, A_f));
  const Vec6 alpha_m = {mat.alpha, mat.alpha, mat.alpha, 0.0, 0.0, 0.0};
  const Vec6 alpha_f = {fib.alpha1, fib.alpha2, fib.alpha2, 0.0, 0.0, 0.0};

  const Vec6 term_f = mat6_vec(mat6_transpose(A_f), mat6_vec(Cf, alpha_f));
  const Vec6 term_m = mat6_vec(mat6_transpose(vm_Am), mat6_vec(Cm, alpha_m));

  Vec6 beta_ud{};
  for (int i = 0; i < 6; ++i) beta_ud[i] = vf * term_f[i] + term_m[i];

  // Symmetrize C_ud_m before inversion
  Mat6 C_ud_sym{};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) C_ud_sym[i][j] = 0.5 * (C_ud_m[i][j] + C_ud_m[j][i]);

  const Vec6 alpha_ud = mat6_vec(mat6_inv(C_ud_sym), beta_ud);
  ud.alpha1 = alpha_ud[0];
  ud.alpha2 = 0.5 * (alpha_ud[1] + alpha_ud[2]);

  // Extract engineering moduli from compliance S_ud = C_ud^{-1}
  const StiffnessMatrix6x6 S_ud = ud.C_ud.inverse();
  ud.E1 = 1.0 / S_ud(0, 0);
  ud.E2 = 2.0 / (S_ud(1, 1) + S_ud(2, 2));
  ud.G12 = 2.0 / (S_ud(4, 4) + S_ud(5, 5));
  ud.G23 = 1.0 / S_ud(3, 3);
  ud.nu12 = -0.5 * (S_ud(0, 1) + S_ud(0, 2)) * ud.E1;
  ud.nu23 = -S_ud(1, 2) * ud.E2;

  return ud;
}

// ============================================================================
// Advani-Tucker (1987) 4th-Order Orientation Averaging & Camacho-Tucker CTE
// ============================================================================

EffectiveProperties advani_tucker_average(
    const UnidirectionalProperties& ud,
    const SymTensor2& A,
    const SymTensor4& A4) {
  const Real C11 = ud.C_ud(0, 0);
  const Real C22 = 0.5 * (ud.C_ud(1, 1) + ud.C_ud(2, 2));
  const Real C12 = 0.5 * (ud.C_ud(0, 1) + ud.C_ud(0, 2));
  const Real C23 = ud.C_ud(1, 2);
  const Real C66 = 0.5 * (ud.C_ud(4, 4) + ud.C_ud(5, 5));

  // Advani & Tucker (1987) Table I invariants for transversely isotropic stiffness
  const Real B1 = C11 + C22 - 2.0 * C12 - 4.0 * C66;
  const Real B2 = C12 - C23;
  const Real B3 = C66 + 0.5 * (C23 - C22);
  const Real B4 = C23;
  const Real B5 = 0.5 * (C22 - C23);

  EffectiveProperties eff{};
  for (int I = 0; I < 6; ++I) {
    const int i = kVoigtPair[I][0];
    const int j = kVoigtPair[I][1];
    for (int J = I; J < 6; ++J) {
      const int k = kVoigtPair[J][0];
      const int l = kVoigtPair[J][1];

      const Real dij = kronecker(i, j);
      const Real dik = kronecker(i, k);
      const Real dil = kronecker(i, l);
      const Real djk = kronecker(j, k);
      const Real djl = kronecker(j, l);
      const Real dkl = kronecker(k, l);

      const Real val =
          B1 * A4(i, j, k, l) +
          B2 * (A(i, j) * dkl + dij * A(k, l)) +
          B3 * (A(i, k) * djl + A(i, l) * djk + A(j, k) * dil + A(j, l) * dik) +
          B4 * (dij * dkl) +
          B5 * (dik * djl + dil * djk);

      eff.C_eff(I, J) = val;
      eff.C_eff(J, I) = val;
    }
  }
  eff.C_eff.symmetrize();

  // Camacho-Tucker (1990) orientation-averaged thermoelastic CTE:
  //   <beta>_{ij} = <C_ud : alpha_ud>_{ij} = (beta1 - beta2) * A_{ij} + beta2 * delta_{ij}
  //   alpha_eff_V = C_eff^{-1} * beta_V
  const Real beta1 = C11 * ud.alpha1 + 2.0 * C12 * ud.alpha2;
  const Real beta2 = C12 * ud.alpha1 + (C22 + C23) * ud.alpha2;
  const Real dbeta = beta1 - beta2;

  const std::array<Real, 6> beta_v = {
      dbeta * A.a11 + beta2,
      dbeta * A.a22 + beta2,
      dbeta * A.a33 + beta2,
      dbeta * A.a23,
      dbeta * A.a13,
      dbeta * A.a12,
  };

  const StiffnessMatrix6x6 S_eff = eff.C_eff.inverse();
  const std::array<Real, 6> alpha_v = S_eff.multiply(beta_v);
  for (int i = 0; i < 6; ++i) eff.alpha_eff[i] = alpha_v[i];

  return eff;
}

EffectiveProperties homogenize(
    const MatrixProperties& mat,
    const FiberProperties& fib,
    const SymTensor2& A_in,
    ClosureModel closure) {
  const SymTensor2 A = A_in.project_realizable();
  const UnidirectionalProperties ud = mori_tanaka_unidirectional(mat, fib);
  const SymTensor4 A4 = compute_closure(A, closure);
  return advani_tucker_average(ud, A, A4);
}

std::vector<EffectiveProperties> homogenize_field(
    const MatrixProperties& mat,
    const FiberProperties& fib,
    const FiberFieldState& field,
    ClosureModel closure,
    bool use_local_length,
    Real fiber_diameter) {
  const auto tensors = field.host_all_tensors();
  const size_t n = tensors.size();
  std::vector<EffectiveProperties> out(n);

  if (!use_local_length) {
    // Constant aspect ratio: compute unidirectional Mori-Tanaka stiffness ONCE for all cells!
    const UnidirectionalProperties ud = mori_tanaka_unidirectional(mat, fib);
    for (size_t c = 0; c < n; ++c) {
      const SymTensor2 A = tensors[c].project_realizable();
      const SymTensor4 A4 = compute_closure(A, closure);
      out[c] = advani_tucker_average(ud, A, A4);
    }
  } else {
    const auto lengths = field.host_fiber_length();
    const Real d_f = (fiber_diameter > 1e-12) ? fiber_diameter : 1.3e-5;
    for (size_t c = 0; c < n; ++c) {
      FiberProperties local_fib = fib;
      local_fib.aspect_ratio = std::max(1.0, lengths[c] / d_f);
      out[c] = homogenize(mat, local_fib, tensors[c], closure);
    }
  }
  return out;
}

// ============================================================================
// Classical Voigt-Reuss & Hashin-Shtrikman Bounds
// ============================================================================

ElasticBounds compute_isotropic_bounds(
    const MatrixProperties& mat, const FiberProperties& fib) {
  const Real vf = std::clamp(fib.volume_fraction, 0.0, 1.0);
  const Real vm = 1.0 - vf;

  const Real Km = mat.E / (3.0 * (1.0 - 2.0 * mat.nu));
  const Real Gm = mat.E / (2.0 * (1.0 + mat.nu));

  // Extract isotropic equivalent K_f, G_f (exact for isotropic fibers; Voigt average for TI).
  const StiffnessMatrix6x6 Cf =
      transversely_isotropic_stiffness(fib.E1, fib.E2, fib.G12, fib.nu12, fib.nu23);
  const Real Kf = (Cf(0, 0) + 2.0 * Cf(1, 1) + 4.0 * Cf(0, 1) + 2.0 * Cf(1, 2)) / 9.0;
  const Real Gf =
      (Cf(0, 0) + 2.0 * Cf(1, 1) - 2.0 * Cf(0, 1) - Cf(1, 2) + 6.0 * Cf(5, 5) + 3.0 * Cf(3, 3)) /
      15.0;

  ElasticBounds b{};
  b.K_voigt = vm * Km + vf * Kf;
  b.G_voigt = vm * Gm + vf * Gf;
  b.K_reuss = 1.0 / (vm / Km + vf / Kf);
  b.G_reuss = 1.0 / (vm / Gm + vf / Gf);

  if (vf <= 0.0 || vf >= 1.0 || (std::abs(Kf - Km) <= 1e-12 * Km && std::abs(Gf - Gm) <= 1e-12 * Gm)) {
    b.K_hs_lower = b.K_hs_upper = b.K_voigt;
    b.G_hs_lower = b.G_hs_upper = b.G_voigt;
    return b;
  }

  // Hashin-Shtrikman (1963) lower/upper bounds for bulk and shear moduli.
  const Real K1 = std::min(Km, Kf);
  const Real K2 = std::max(Km, Kf);
  const Real G1 = std::min(Gm, Gf);
  const Real G2 = std::max(Gm, Gf);

  const Real v1_K = (Km <= Kf) ? vm : vf;
  const Real v2_K = 1.0 - v1_K;
  const Real v1_G = (Gm <= Gf) ? vm : vf;
  const Real v2_G = 1.0 - v1_G;

  if (std::abs(K2 - K1) > 1e-12 * K2) {
    b.K_hs_lower = K1 + v2_K / (1.0 / (K2 - K1) + 3.0 * v1_K / (3.0 * K1 + 4.0 * G1));
    b.K_hs_upper = K2 + v1_K / (1.0 / (K1 - K2) + 3.0 * v2_K / (3.0 * K2 + 4.0 * G2));
  } else {
    b.K_hs_lower = b.K_hs_upper = b.K_voigt;
  }

  if (std::abs(G2 - G1) > 1e-12 * G2) {
    b.G_hs_lower =
        G1 + v2_G / (1.0 / (G2 - G1) + 6.0 * v1_G * (K1 + 2.0 * G1) / (5.0 * G1 * (3.0 * K1 + 4.0 * G1)));
    b.G_hs_upper =
        G2 + v1_G / (1.0 / (G1 - G2) + 6.0 * v2_G * (K2 + 2.0 * G2) / (5.0 * G2 * (3.0 * K2 + 4.0 * G2)));
  } else {
    b.G_hs_lower = b.G_hs_upper = b.G_voigt;
  }

  return b;
}

}  // namespace openmold::fibers
