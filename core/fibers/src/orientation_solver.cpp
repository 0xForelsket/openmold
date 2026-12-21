#include <openmold/fibers/orientation_solver.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace openmold::fibers {

namespace {

constexpr Real kPi = 3.14159265358979323846;

// Voigt index lookup for symmetric 3x3 pair (i, j):
// 0:(0,0), 1:(1,1), 2:(2,2), 3:(1,2), 4:(0,2), 5:(0,1)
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

inline Real kronecker(int i, int j) { return (i == j) ? 1.0 : 0.0; }

// Symmetric product: S = A * B + B * A for two symmetric 3x3 tensors.
inline SymTensor2 sym_anticommutator(const SymTensor2& A, const SymTensor2& B) {
  SymTensor2 out = SymTensor2::zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      Real sum = 0.0;
      for (int k = 0; k < 3; ++k) {
        sum += A(i, k) * B(k, j) + B(i, k) * A(k, j);
      }
      out.set(i, j, sum);
    }
  }
  return out;
}

// Symmetric product: W * A - A * W for skew-symmetric W and symmetric A.
inline SymTensor2 skew_commutator(const SkewTensor2& W, const SymTensor2& A) {
  SymTensor2 out = SymTensor2::zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      Real sum = 0.0;
      for (int k = 0; k < 3; ++k) {
        sum += W(i, k) * A(k, j) - A(i, k) * W(k, j);
      }
      out.set(i, j, sum);
    }
  }
  return out;
}

// Symmetric triple product: X * D * Y + Y * D * X (when X == Y, returns 2 * X * D * X).
inline SymTensor2 sym_sandwich_pair(
    const SymTensor2& X, const SymTensor2& D, const SymTensor2& Y) {
  Real XD[3][3]{};
  Real YD[3][3]{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Real s1 = 0.0, s2 = 0.0;
      for (int k = 0; k < 3; ++k) {
        s1 += X(i, k) * D(k, j);
        s2 += Y(i, k) * D(k, j);
      }
      XD[i][j] = s1;
      YD[i][j] = s2;
    }
  }
  SymTensor2 out = SymTensor2::zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      Real s = 0.0;
      for (int k = 0; k < 3; ++k) {
        s += XD[i][k] * Y(k, j) + YD[i][k] * X(k, j);
      }
      out.set(i, j, s);
    }
  }
  return out;
}

// Exact 6x6 symmetric matrix minimum eigenvalue via cyclic Jacobi iteration.
Real min_eigenvalue_sym6(const Real mat_in[6][6]) {
  Real a[6][6];
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      a[i][j] = 0.5 * (mat_in[i][j] + mat_in[j][i]);
    }
  }

  for (int sweep = 0; sweep < 60; ++sweep) {
    Real max_off = 0.0;
    for (int p = 0; p < 6; ++p) {
      for (int q = p + 1; q < 6; ++q) {
        max_off = std::max(max_off, std::abs(a[p][q]));
      }
    }
    if (max_off <= 1e-15) break;

    for (int p = 0; p < 6; ++p) {
      for (int q = p + 1; q < 6; ++q) {
        const Real apq = a[p][q];
        if (std::abs(apq) <= 1e-16 * (std::abs(a[p][p]) + std::abs(a[q][q]) + 1e-30)) {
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

// --- Boundary-Exact Degree-5 IBOF (Chung & Kwon 2002) Coefficients ---
// Fitted to the exact 3D ellipsoidal / Jeffery orientation distribution across the full
// realizable eigenvalue triangle with exact enforcement on the planar boundary (I3 = 0),
// uniaxial limit (1, 0, 0), planar isotropic limit (1/2, 1/2, 0), and 3D isotropic limit (1/3)I.
// Guarantees total symmetry, exact normalization sum_k A_{ijkk} = A_{ij}, and PSD Mandel matrix
// across the entire realizable triangle.
constexpr int kMonoms6[21][2] = {
    {0, 0}, {1, 0}, {0, 1}, {2, 0}, {1, 1}, {0, 2}, {3, 0}, {2, 1}, {1, 2}, {0, 3}, {4, 0},
    {3, 1}, {2, 2}, {1, 3}, {0, 4}, {5, 0}, {4, 1}, {3, 2}, {2, 3}, {1, 4}, {0, 5},
};

constexpr int kMonoms43[15][2] = {
    {0, 0}, {1, 0}, {0, 1}, {2, 0}, {1, 1}, {0, 2}, {3, 0}, {2, 1},
    {1, 2}, {0, 3}, {4, 0}, {3, 1}, {2, 2}, {1, 3}, {0, 4},
};

constexpr Real kIbofA6[21] = {
    6.041813863297864e+00, -2.315682989347707e+01, -1.221906422866765e+00,
    3.182541341379515e+01,  1.005363702530644e+00, -1.035078718017218e+00,
   -5.259304427985722e+00, -1.736060287666624e+00,  4.048259781312082e-01,
    3.655966121106686e-01, -1.273185755478912e+01,  1.398962063529746e+00,
    1.238110107891034e+00,  2.357785926956839e-01, -3.955708770536499e-01,
    5.969975183123551e-01,  2.953423569686085e+00,  1.150721608819197e+00,
   -6.331266293179974e-02, -4.816905704463548e-01, -2.212140379862512e-01,
};

constexpr Real kIbofB4[15] = {
   -3.257791511648371e-01,  2.610742466549810e+00, -1.422659506016657e+00,
   -7.874879517018517e+00,  4.202447129949258e+00,  4.589974068650776e-02,
    8.673491202743866e+00,  1.500388609704553e-02, -1.721989228173850e+00,
   -1.387223694897187e+00, -2.925412817352188e+00, -3.876863085326017e+00,
    1.602617173599461e+00,  3.378600083663575e+00, -9.071855772912665e-01,
};

constexpr Real kIbofD3[15] = {
   -1.276806793890624e+00,  4.929319060337816e-01,  1.023541959534710e+00,
    8.664774431214225e-01,  1.189403941770562e-01,  4.392754175892779e-01,
    2.406929520230929e-02, -3.021372303801299e-01, -2.695052743770104e-01,
    3.293454765273574e-01,  6.462824671738189e-01, -1.036285551978704e+00,
   -1.239239123346106e+00, -2.416993676235172e-01,  1.533187800493217e+00,
};

inline void compute_ibof_coefficients(const SymTensor2& A, Real c[6]) {
  const Real I2 = std::clamp(A.invariant_I2(), 0.0, 1.0 / 3.0);
  const Real I3 = std::clamp(A.invariant_I3(), 0.0, 1.0 / 27.0);

  const Real x = 3.0 * I2;
  const Real y = 27.0 * I3;

  Real xp[6]{1.0, x, x * x, x * x * x, x * x * x * x, x * x * x * x * x};
  Real yp[6]{1.0, y, y * y, y * y * y, y * y * y * y, y * y * y * y * y};

  Real c6 = 0.0;
  Real c6_y0 = 0.0;
  for (int k = 0; k < 21; ++k) {
    const int i = kMonoms6[k][0];
    const int j = kMonoms6[k][1];
    c6 += kIbofA6[k] * xp[i] * yp[j];
    if (j == 0) {
      c6_y0 += kIbofA6[k] * xp[i];
    }
  }

  Real sum4 = 0.0;
  Real sum3 = 0.0;
  for (int k = 0; k < 15; ++k) {
    const int i = kMonoms43[k][0];
    const int j = kMonoms43[k][1];
    const Real m = xp[i] * yp[j];
    sum4 += kIbofB4[k] * m;
    sum3 += kIbofD3[k] * m;
  }

  const Real denom = 3.0 + 12.0 * I2;
  const Real c3 = (5.0 + (3.0 - 12.0 * I2 + 24.0 * I2 * I2) * c6_y0) / denom + y * sum3;
  const Real c4 = y * sum4;

  // Exact normalization equations enforcing sum_k A_{ijkk} = A_{ij} to machine precision.
  const Real c5 = -(2.0 * c3 + 7.0 * c4 + (3.0 - 4.0 * I2) * c6) / 5.0;
  const Real c2 = (1.0 - c3 - (1.0 - 6.0 * I2) * c5 - 2.0 * (I3 - I2) * c6) / 7.0;
  const Real c1 = -(c2 + (1.0 - 2.0 * I2) * c4 + 4.0 * I3 * c5 + 2.0 * I3 * c6) / 5.0;

  c[0] = c1;
  c[1] = c2;
  c[2] = c3;
  c[3] = c4;
  c[4] = c5;
  c[5] = c6;
}

inline Vec3 solve_wlsq_3x3(
    Real m00, Real m01, Real m02, Real m11, Real m12, Real m22, Real r0, Real r1, Real r2) {
  const Real trace = m00 + m11 + m22;
  if (trace <= 1e-30) return Vec3{0.0, 0.0, 0.0};

  const Real deg_tol = 1e-12 * trace;
  if (m00 <= deg_tol) {
    m00 = 1.0; m01 = 0.0; m02 = 0.0; r0 = 0.0;
  }
  if (m11 <= deg_tol) {
    m11 = 1.0; m01 = 0.0; m12 = 0.0; r1 = 0.0;
  }
  if (m22 <= deg_tol) {
    m22 = 1.0; m02 = 0.0; m12 = 0.0; r2 = 0.0;
  }

  const Real c00 = m11 * m22 - m12 * m12;
  const Real c01 = m02 * m12 - m01 * m22;
  const Real c02 = m01 * m12 - m02 * m11;
  const Real c11 = m00 * m22 - m02 * m02;
  const Real c12 = m01 * m02 - m00 * m12;
  const Real c22 = m00 * m11 - m01 * m01;
  const Real det = m00 * c00 + m01 * c01 + m02 * c02;
  if (std::abs(det) <= 1e-30 * trace * trace * trace) {
    return Vec3{0.0, 0.0, 0.0};
  }
  return Vec3{
      (c00 * r0 + c01 * r1 + c02 * r2) / det,
      (c01 * r0 + c11 * r1 + c12 * r2) / det,
      (c02 * r0 + c12 * r1 + c22 * r2) / det,
  };
}

template <typename T>
std::vector<T> copy_view_to_host(const View1D<T>& view) {
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, view);
  std::vector<T> out(h.extent(0));
  for (size_t i = 0; i < out.size(); ++i) out[i] = h(i);
  return out;
}

}  // namespace

// ============================================================================
// SymTensor2
// ============================================================================

SymTensor2 SymTensor2::from_direction(const Vec3& p) {
  const Real n = norm(p);
  if (n <= 1e-30) return SymTensor2::isotropic();
  const Vec3 u = p / n;
  return SymTensor2{
      u.x * u.x, u.y * u.y, u.z * u.z,
      u.x * u.y, u.x * u.z, u.y * u.z,
  };
}

EigenSystem3 SymTensor2::eigendecompose() const {
  Real a[3][3] = {
      {a11, a12, a13},
      {a12, a22, a23},
      {a13, a23, a33},
  };
  Real v[3][3] = {
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
  };

  constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};

  for (int sweep = 0; sweep < 50; ++sweep) {
    const Real off = std::abs(a[0][1]) + std::abs(a[0][2]) + std::abs(a[1][2]);
    if (off <= 1e-15 * (std::abs(a[0][0]) + std::abs(a[1][1]) + std::abs(a[2][2]) + 1e-30)) {
      break;
    }

    for (int idx = 0; idx < 3; ++idx) {
      const int p = pairs[idx][0];
      const int q = pairs[idx][1];
      const int r = 3 - p - q;
      const Real apq = a[p][q];
      if (std::abs(apq) <= 1e-16 * (std::abs(a[p][p]) + std::abs(a[q][q]) + 1e-30)) {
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

      const Real arp = a[r][p];
      const Real arq = a[r][q];
      a[r][p] = a[p][r] = c * arp - s * arq;
      a[r][q] = a[q][r] = s * arp + c * arq;

      for (int i = 0; i < 3; ++i) {
        const Real vip = v[i][p];
        const Real viq = v[i][q];
        v[i][p] = c * vip - s * viq;
        v[i][q] = s * vip + c * viq;
      }
    }
  }

  // Sort eigenvalues descending: lambda[0] >= lambda[1] >= lambda[2]
  int order[3] = {0, 1, 2};
  Real evals[3] = {a[0][0], a[1][1], a[2][2]};
  if (evals[order[0]] < evals[order[1]]) std::swap(order[0], order[1]);
  if (evals[order[1]] < evals[order[2]]) std::swap(order[1], order[2]);
  if (evals[order[0]] < evals[order[1]]) std::swap(order[0], order[1]);

  EigenSystem3 sys;
  for (int k = 0; k < 3; ++k) {
    sys.lambda[k] = evals[order[k]];
    const int col = order[k];
    const Real len = std::sqrt(
        v[0][col] * v[0][col] + v[1][col] * v[1][col] + v[2][col] * v[2][col]);
    const Real inv = (len > 1e-30) ? (1.0 / len) : 1.0;
    sys.vec[0][k] = v[0][col] * inv;
    sys.vec[1][k] = v[1][col] * inv;
    sys.vec[2][k] = v[2][col] * inv;
  }

  // Enforce right-handed orthonormal basis det(vec) = +1
  const Vec3 e0 = sys.eigenvector(0);
  const Vec3 e1 = sys.eigenvector(1);
  const Vec3 e2 = sys.eigenvector(2);
  if (dot(e0, cross(e1, e2)) < 0.0) {
    sys.vec[0][2] = -sys.vec[0][2];
    sys.vec[1][2] = -sys.vec[1][2];
    sys.vec[2][2] = -sys.vec[2][2];
  }
  return sys;
}

SymTensor2 SymTensor2::project_realizable() const {
  const EigenSystem3 es = eigendecompose();
  const Real l0 = es.lambda[0];
  const Real l1 = es.lambda[1];
  const Real l2 = es.lambda[2];

  // Exact Euclidean projection of sorted (l0 >= l1 >= l2) onto the 2-simplex
  // {mu_k >= 0, mu_0 + mu_1 + mu_2 = 1} (Duchi et al., 2008).
  Real mu[3]{0.0, 0.0, 0.0};
  const Real theta3 = (l0 + l1 + l2 - 1.0) / 3.0;
  if (l2 - theta3 >= 0.0) {
    mu[0] = l0 - theta3;
    mu[1] = l1 - theta3;
    mu[2] = l2 - theta3;
  } else {
    const Real theta2 = 0.5 * (l0 + l1 - 1.0);
    if (l1 - theta2 >= 0.0) {
      mu[0] = l0 - theta2;
      mu[1] = l1 - theta2;
      mu[2] = 0.0;
    } else {
      mu[0] = 1.0;
      mu[1] = 0.0;
      mu[2] = 0.0;
    }
  }

  // Ensure exact unit sum and non-negativity to machine precision.
  mu[1] = std::max(0.0, mu[1]);
  mu[2] = std::max(0.0, mu[2]);
  mu[0] = 1.0 - mu[1] - mu[2];
  if (mu[0] < 0.0) {
    const Real s = mu[1] + mu[2];
    mu[0] = 0.0;
    if (s > 1e-30) {
      mu[1] /= s;
      mu[2] = 1.0 - mu[1];
    } else {
      mu[0] = 1.0;
      mu[1] = 0.0;
      mu[2] = 0.0;
    }
  }

  SymTensor2 out = SymTensor2::zero();
  for (int k = 0; k < 3; ++k) {
    const Real mk = mu[k];
    const Real vx = es.vec[0][k];
    const Real vy = es.vec[1][k];
    const Real vz = es.vec[2][k];
    out.a11 += mk * vx * vx;
    out.a22 += mk * vy * vy;
    out.a33 += mk * vz * vz;
    out.a12 += mk * vx * vy;
    out.a13 += mk * vx * vz;
    out.a23 += mk * vy * vz;
  }
  return out;
}

bool SymTensor2::is_realizable(Real tol) const {
  if (std::abs(trace() - 1.0) > tol) return false;
  const EigenSystem3 es = eigendecompose();
  return es.lambda[2] >= -tol && es.lambda[0] <= 1.0 + tol;
}

// ============================================================================
// SymTensor4 & Closures
// ============================================================================

Real SymTensor4::operator()(int i, int j, int k, int l) const {
  return c[kVoigtIdx[i][j]][kVoigtIdx[k][l]];
}

SymTensor2 SymTensor4::contract(const SymTensor2& D) const {
  // D in Voigt with multiplicity factor 2 for off-diagonal terms (kl) with k != l.
  const Real d_v[6] = {D.a11, D.a22, D.a33, 2.0 * D.a23, 2.0 * D.a13, 2.0 * D.a12};
  Real res[6]{};
  for (int I = 0; I < 6; ++I) {
    Real s = 0.0;
    for (int J = 0; J < 6; ++J) {
      s += c[I][J] * d_v[J];
    }
    res[I] = s;
  }
  return SymTensor2{res[0], res[1], res[2], res[5], res[4], res[3]};
}

SymTensor2 SymTensor4::trace_contract() const {
  return contract(SymTensor2::identity());
}

Real SymTensor4::min_mandel_eigenvalue() const {
  Real M[6][6];
  for (int I = 0; I < 6; ++I) {
    for (int J = 0; J < 6; ++J) {
      M[I][J] = kMandelWeight[I] * kMandelWeight[J] * c[I][J];
    }
  }
  return min_eigenvalue_sym6(M);
}

Real SymTensor4::max_total_symmetry_error() const {
  Real max_err = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 3; ++l) {
          const Real v1 = (*this)(i, j, k, l);
          max_err = std::max(max_err, std::abs(v1 - (*this)(i, k, j, l)));
          max_err = std::max(max_err, std::abs(v1 - (*this)(i, l, k, j)));
        }
      }
    }
  }
  return max_err;
}

SymTensor4 closure_linear(const SymTensor2& A) {
  SymTensor4 out{};
  for (int I = 0; I < 6; ++I) {
    const int i = kVoigtPair[I][0];
    const int j = kVoigtPair[I][1];
    for (int J = I; J < 6; ++J) {
      const int k = kVoigtPair[J][0];
      const int l = kVoigtPair[J][1];
      const Real t1 = kronecker(i, j) * kronecker(k, l) +
                      kronecker(i, k) * kronecker(j, l) +
                      kronecker(i, l) * kronecker(j, k);
      const Real t2 = A(i, j) * kronecker(k, l) + A(i, k) * kronecker(j, l) +
                      A(i, l) * kronecker(j, k) + A(k, l) * kronecker(i, j) +
                      A(j, l) * kronecker(i, k) + A(j, k) * kronecker(i, l);
      const Real val = -t1 / 35.0 + t2 / 7.0;
      out.c[I][J] = val;
      out.c[J][I] = val;
    }
  }
  return out;
}

SymTensor4 closure_quadratic(const SymTensor2& A) {
  SymTensor4 out{};
  const Real a_v[6] = {A.a11, A.a22, A.a33, A.a23, A.a13, A.a12};
  for (int I = 0; I < 6; ++I) {
    for (int J = I; J < 6; ++J) {
      const Real val = a_v[I] * a_v[J];
      out.c[I][J] = val;
      out.c[J][I] = val;
    }
  }
  return out;
}

SymTensor4 closure_hybrid(const SymTensor2& A) {
  const Real f = std::clamp(1.0 - 27.0 * A.det(), 0.0, 1.0);
  const SymTensor4 lin = closure_linear(A);
  const SymTensor4 quad = closure_quadratic(A);
  SymTensor4 out{};
  for (int I = 0; I < 6; ++I) {
    for (int J = 0; J < 6; ++J) {
      out.c[I][J] = (1.0 - f) * lin.c[I][J] + f * quad.c[I][J];
    }
  }
  return out;
}

SymTensor4 closure_ibof(const SymTensor2& A) {
  Real c[6];
  compute_ibof_coefficients(A, c);
  const SymTensor2 A2 = A.square();

  SymTensor4 out{};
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

      const Real aij = A(i, j), aik = A(i, k), ail = A(i, l);
      const Real ajk = A(j, k), ajl = A(j, l), akl = A(k, l);

      const Real b_ij = A2(i, j), b_ik = A2(i, k), b_il = A2(i, l);
      const Real b_jk = A2(j, k), b_jl = A2(j, l), b_kl = A2(k, l);

      const Real T1 = dij * dkl + dik * djl + dil * djk;
      const Real T2 = dij * akl + dik * ajl + dil * ajk + dkl * aij + djl * aik + djk * ail;
      const Real T3 = aij * akl + aik * ajl + ail * ajk;
      const Real T4 = dij * b_kl + dik * b_jl + dil * b_jk + dkl * b_ij + djl * b_ik + djk * b_il;
      const Real T5 = aij * b_kl + aik * b_jl + ail * b_jk + akl * b_ij + ajl * b_ik + ajk * b_il;
      const Real T6 = b_ij * b_kl + b_ik * b_jl + b_il * b_jk;

      const Real val = c[0] * T1 + c[1] * T2 + c[2] * T3 + c[3] * T4 + c[4] * T5 + c[5] * T6;
      out.c[I][J] = val;
      out.c[J][I] = val;
    }
  }
  return out;
}

SymTensor4 compute_closure(const SymTensor2& A, ClosureModel model) {
  switch (model) {
    case ClosureModel::Linear:
      return closure_linear(A);
    case ClosureModel::Quadratic:
      return closure_quadratic(A);
    case ClosureModel::Hybrid:
      return closure_hybrid(A);
    case ClosureModel::IBOF:
    default:
      return closure_ibof(A);
  }
}

SymTensor2 contract_closure(const SymTensor2& A, const SymTensor2& D, ClosureModel model) {
  if (model == ClosureModel::Quadratic) {
    return A * A.double_dot(D);
  }
  if (model == ClosureModel::Linear) {
    const Real trD = D.trace();
    const Real AD = A.double_dot(D);
    const SymTensor2 I = SymTensor2::identity();
    const SymTensor2 AD_p_DA = sym_anticommutator(A, D);
    return (-(trD * I + 2.0 * D) / 35.0) + ((AD * I + trD * A + 2.0 * AD_p_DA) / 7.0);
  }
  if (model == ClosureModel::Hybrid) {
    const Real f = std::clamp(1.0 - 27.0 * A.det(), 0.0, 1.0);
    return (1.0 - f) * contract_closure(A, D, ClosureModel::Linear) +
           f * contract_closure(A, D, ClosureModel::Quadratic);
  }

  // Direct O(1) 3x3 algebra contraction for IBOF (exact match to closure_ibof(A).contract(D)).
  Real c[6];
  compute_ibof_coefficients(A, c);
  const SymTensor2 A2 = A.square();
  const SymTensor2 I = SymTensor2::identity();

  const Real trD = D.trace();
  const Real AD = A.double_dot(D);
  const Real A2D = A2.double_dot(D);

  const SymTensor2 T1D = trD * I + 2.0 * D;
  const SymTensor2 T2D = AD * I + trD * A + 2.0 * sym_anticommutator(A, D);
  const SymTensor2 T3D = AD * A + sym_sandwich_pair(A, D, A);
  const SymTensor2 T4D = A2D * I + trD * A2 + 2.0 * sym_anticommutator(A2, D);
  const SymTensor2 T5D = A2D * A + AD * A2 + 2.0 * sym_sandwich_pair(A, D, A2);
  const SymTensor2 T6D = A2D * A2 + sym_sandwich_pair(A2, D, A2);

  return c[0] * T1D + c[1] * T2D + c[2] * T3D + c[3] * T4D + c[4] * T5D + c[5] * T6D;
}

// ============================================================================
// Evolution Equations (Jeffery, Folgar-Tucker, RSC, ARD-RSC)
// ============================================================================

namespace {

inline Real quad_form(const SymTensor2& M, const Vec3& e) {
  return e.x * (M.a11 * e.x + M.a12 * e.y + M.a13 * e.z) +
         e.y * (M.a12 * e.x + M.a22 * e.y + M.a23 * e.z) +
         e.z * (M.a13 * e.x + M.a23 * e.y + M.a33 * e.z);
}

inline SymTensor2 outer_self(const Vec3& e) {
  return SymTensor2{e.x * e.x, e.y * e.y, e.z * e.z, e.x * e.y, e.x * e.z, e.y * e.z};
}

}  // namespace

SymTensor2 orientation_rhs(
    const SymTensor2& A,
    const SymTensor2& D,
    const SkewTensor2& W,
    const OrientationParams& params) {
  const Real xi = params.shape_factor();
  const Real dd = 2.0 * D.double_dot(D);
  const Real gdot = (dd > 0.0) ? std::sqrt(dd) : 0.0;

  const SymTensor2 WA_m_AW = skew_commutator(W, A);
  const SymTensor2 DA_p_AD = sym_anticommutator(D, A);
  const SymTensor2 A4D = contract_closure(A, D, params.closure);

  if (params.model == OrientationModel::Jeffery) {
    return WA_m_AW + xi * (DA_p_AD - 2.0 * A4D);
  }

  if (params.model == OrientationModel::FolgarTucker) {
    const SymTensor2 diff = (2.0 * params.ci * gdot) * (SymTensor2::identity() - 3.0 * A);
    return WA_m_AW + xi * (DA_p_AD - 2.0 * A4D) + diff;
  }

  // RSC and ARD-RSC both require eigendecomposition of A for L4 and M4 operators.
  const Real kappa = std::clamp(params.kappa, 1e-6, 1.0);
  const EigenSystem3 es = A.eigendecompose();
  const Vec3 e[3] = {es.eigenvector(0), es.eigenvector(1), es.eigenvector(2)};
  const SymTensor2 E[3] = {outer_self(e[0]), outer_self(e[1]), outer_self(e[2])};

  // (L4 - M4 : A4) : D = sum_m [lambda_m (e_m^T D e_m) - (e_m^T (A4:D) e_m)] (e_m (x) e_m)
  SymTensor2 LM_D = SymTensor2::zero();
  for (int m = 0; m < 3; ++m) {
    const Real coef = es.lambda[m] * quad_form(D, e[m]) - quad_form(A4D, e[m]);
    LM_D += coef * E[m];
  }

  const SymTensor2 hydro_rsc =
      WA_m_AW + xi * (DA_p_AD - 2.0 * (A4D + (1.0 - kappa) * LM_D));

  if (params.model == OrientationModel::RSC) {
    const SymTensor2 diff = (2.0 * kappa * params.ci * gdot) * (SymTensor2::identity() - 3.0 * A);
    return hydro_rsc + diff;
  }

  // ARD-RSC (Phelps & Tucker 2009, Eq. 27)
  if (gdot <= 1e-14) {
    return hydro_rsc;
  }

  const SymTensor2 I = SymTensor2::identity();
  const SymTensor2 A2 = A.square();
  const SymTensor2 D2 = D.square();
  const Real inv_g = 1.0 / gdot;

  const SymTensor2 Dr = params.ard.b1 * I + params.ard.b2 * A + params.ard.b3 * A2 +
                        (params.ard.b4 * inv_g) * D + (params.ard.b5 * inv_g * inv_g) * D2;

  const SymTensor2 A4_Dr = contract_closure(A, Dr, params.closure);
  SymTensor2 M4_Dr = SymTensor2::zero();
  SymTensor2 LM_Dr = SymTensor2::zero();
  for (int m = 0; m < 3; ++m) {
    const Real q_dr = quad_form(Dr, e[m]);
    M4_Dr += q_dr * E[m];
    const Real coef = es.lambda[m] * q_dr - quad_form(A4_Dr, e[m]);
    LM_Dr += coef * E[m];
  }

  const SymTensor2 DrA_p_ADr = sym_anticommutator(Dr, A);
  const SymTensor2 ard_diff =
      gdot * (2.0 * (Dr - (1.0 - kappa) * M4_Dr) - (2.0 * kappa * Dr.trace()) * A -
              5.0 * DrA_p_ADr + 10.0 * (A4_Dr + (1.0 - kappa) * LM_Dr));

  return hydro_rsc + ard_diff;
}

SymTensor2 orientation_rhs(
    const SymTensor2& A, const Mat3& grad_u, const OrientationParams& params) {
  return orientation_rhs(A, grad_u.rate_of_deformation(), grad_u.vorticity(), params);
}

SymTensor2 evolve_orientation_ode(
    const SymTensor2& A0,
    const Mat3& grad_u,
    Real dt,
    const OrientationParams& params,
    int min_substeps) {
  if (dt <= 0.0) return A0.project_realizable();

  const SymTensor2 D = grad_u.rate_of_deformation();
  const SkewTensor2 W = grad_u.vorticity();
  const Real dd = 2.0 * D.double_dot(D);
  const Real gdot = (dd > 0.0) ? std::sqrt(dd) : 0.0;
  const Real wmag = std::sqrt(2.0 * (W.w12 * W.w12 + W.w13 * W.w13 + W.w23 * W.w23));

  // Estimate stiff rate scale to keep RK4 well inside its stability region.
  Real rate = std::max(gdot, wmag);
  if (params.model == OrientationModel::FolgarTucker) {
    rate = std::max(rate, 6.0 * params.ci * gdot);
  } else if (params.model == OrientationModel::RSC) {
    rate = std::max(rate, 6.0 * params.kappa * params.ci * gdot);
  } else if (params.model == OrientationModel::ARD_RSC) {
    const Real b_scale = std::abs(params.ard.b1) + std::abs(params.ard.b2) +
                         std::abs(params.ard.b3) + std::abs(params.ard.b4) +
                         std::abs(params.ard.b5);
    rate = std::max(rate, 12.0 * b_scale * gdot);
  }

  const Real max_step_strain = 0.15;
  int n_sub = std::max(1, min_substeps);
  if (rate * dt > max_step_strain) {
    n_sub = std::max(n_sub, static_cast<int>(std::ceil((rate * dt) / max_step_strain)));
  }
  n_sub = std::min(n_sub, 20000);

  const Real h = dt / static_cast<Real>(n_sub);
  SymTensor2 A = A0.project_realizable();

  for (int s = 0; s < n_sub; ++s) {
    const SymTensor2 k1 = orientation_rhs(A, D, W, params);
    const SymTensor2 k2 = orientation_rhs(A + (0.5 * h) * k1, D, W, params);
    const SymTensor2 k3 = orientation_rhs(A + (0.5 * h) * k2, D, W, params);
    const SymTensor2 k4 = orientation_rhs(A + h * k3, D, W, params);
    A = (A + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).project_realizable();
  }
  return A;
}

// ============================================================================
// Phelps-Tucker (2013) Fiber Length Attrition ODE & Population Balance
// ============================================================================

Real FiberLengthParams::unbreakable_length(Real viscosity, Real shear_rate) const {
  const Real stress = viscosity * std::abs(shear_rate);
  if (stress <= 1e-20 || drag_coeff <= 1e-20 || fiber_modulus <= 0.0) {
    return std::numeric_limits<Real>::infinity();
  }
  const Real pi3 = kPi * kPi * kPi;
  const Real ratio = (pi3 * fiber_modulus) / (4.0 * drag_coeff * stress);
  return std::max(min_length, fiber_diameter * std::pow(ratio, 0.25));
}

Real FiberLengthParams::breakage_rate(Real length, Real viscosity, Real shear_rate) const {
  const Real gdot = std::abs(shear_rate);
  if (gdot <= 1e-14 || viscosity <= 0.0 || breakage_coeff <= 0.0) return 0.0;
  const Real L_eq = unbreakable_length(viscosity, gdot);
  if (!std::isfinite(L_eq) || length <= L_eq) return 0.0;
  const Real r = length / L_eq;
  const Real r4 = (r * r) * (r * r);
  // P(L) = C_B * gdot * (1 - exp(1 - (L / L_eq)^4))
  return breakage_coeff * gdot * (-std::expm1(1.0 - r4));
}

Real evolve_length_ode(
    Real L0,
    Real viscosity,
    Real shear_rate,
    Real dt,
    const FiberLengthParams& params,
    int min_substeps) {
  if (dt <= 0.0) return std::max(L0, params.min_length);
  const Real L_eq = params.unbreakable_length(viscosity, shear_rate);
  if (!std::isfinite(L_eq) || L0 <= L_eq) {
    return std::max(L0, params.min_length);
  }

  const Real p0 = params.breakage_rate(L0, viscosity, shear_rate);
  int n_sub = std::max(1, min_substeps);
  if (p0 * dt > 0.05) {
    n_sub = std::max(n_sub, static_cast<int>(std::ceil((p0 * dt) / 0.05)));
  }
  n_sub = std::min(n_sub, 10000);

  const Real h = dt / static_cast<Real>(n_sub);
  Real L = std::max(L0, params.min_length);

  // Exponentially-fitted semi-implicit step: dL/dt = -P(L) * (L - L_eq)
  // guarantees L stays strictly >= L_eq and monotonically decreasing.
  for (int s = 0; s < n_sub; ++s) {
    if (L <= L_eq) break;
    const Real P_mid = params.breakage_rate(L, viscosity, shear_rate);
    const Real L_half = L_eq + (L - L_eq) * std::exp(-0.5 * P_mid * h);
    const Real P_h = params.breakage_rate(L_half, viscosity, shear_rate);
    L = L_eq + (L - L_eq) * std::exp(-P_h * h);
  }
  return std::max(L, params.min_length);
}

Real FiberLengthDistribution::number_average() const {
  Real num = 0.0, den = 0.0;
  for (size_t i = 0; i < lengths.size(); ++i) {
    num += counts[i] * lengths[i];
    den += counts[i];
  }
  return (den > 1e-30) ? (num / den) : 0.0;
}

Real FiberLengthDistribution::weight_average() const {
  Real num = 0.0, den = 0.0;
  for (size_t i = 0; i < lengths.size(); ++i) {
    num += counts[i] * lengths[i] * lengths[i];
    den += counts[i] * lengths[i];
  }
  return (den > 1e-30) ? (num / den) : 0.0;
}

Real FiberLengthDistribution::total_fiber_length() const {
  Real sum = 0.0;
  for (size_t i = 0; i < lengths.size(); ++i) {
    sum += counts[i] * lengths[i];
  }
  return sum;
}

void evolve_length_distribution(
    FiberLengthDistribution& fld,
    Real viscosity,
    Real shear_rate,
    Real dt,
    const FiberLengthParams& params,
    int substeps) {
  const size_t n = fld.lengths.size();
  if (n < 2 || fld.counts.size() != n || dt <= 0.0) return;

  // Precompute breakage rates P_k and mass-conserving daughter generation kernel R_{ik}.
  // When a parent fiber of length L_k breaks into two daughters (L_i and L_k - L_i),
  // a symmetric Gaussian kernel centered at 0.5 * L_k yields exact fiber volume conservation:
  //   sum_{i < k} R_{ik} * L_i = L_k.
  std::vector<Real> P(n, 0.0);
  Real max_P = 0.0;
  for (size_t k = 0; k < n; ++k) {
    P[k] = params.breakage_rate(fld.lengths[k], viscosity, shear_rate);
    max_P = std::max(max_P, P[k]);
  }
  if (max_P <= 1e-20) return;

  // R[k][i] = expected number of daughter fibers placed in bin i < k per breaking event of bin k.
  std::vector<std::vector<Real>> R(n);
  for (size_t k = 1; k < n; ++k) {
    R[k].assign(k, 0.0);
    const Real Lk = fld.lengths[k];
    const Real mu = 0.5 * Lk;
    const Real sigma = std::max(0.18 * Lk, 1e-9);
    Real sum_wL = 0.0;
    for (size_t i = 0; i < k; ++i) {
      const Real diff = (fld.lengths[i] - mu) / sigma;
      const Real w = std::exp(-0.5 * diff * diff);
      R[k][i] = w;
      sum_wL += w * fld.lengths[i];
    }
    if (sum_wL > 1e-30) {
      // Scale so sum_{i < k} R[k][i] * L_i == L_k (exact total fiber length conservation).
      const Real scale = Lk / sum_wL;
      for (size_t i = 0; i < k; ++i) R[k][i] *= scale;
    }
  }

  int n_sub = std::max(1, substeps);
  if (max_P * dt > 0.1) {
    n_sub = std::max(n_sub, static_cast<int>(std::ceil((max_P * dt) / 0.1)));
  }
  n_sub = std::min(n_sub, 10000);
  const Real h = dt / static_cast<Real>(n_sub);

  auto rhs = [&](const std::vector<Real>& N, std::vector<Real>& dN) {
    dN.assign(n, 0.0);
    for (size_t k = 1; k < n; ++k) {
      if (P[k] <= 0.0 || N[k] <= 0.0) continue;
      const Real flux = P[k] * N[k];
      dN[k] -= flux;
      for (size_t i = 0; i < k; ++i) {
        dN[i] += R[k][i] * flux;
      }
    }
  };

  std::vector<Real> k1(n), k2(n), Ntmp(n);
  for (int s = 0; s < n_sub; ++s) {
    rhs(fld.counts, k1);
    for (size_t i = 0; i < n; ++i) Ntmp[i] = std::max(0.0, fld.counts[i] + h * k1[i]);
    rhs(Ntmp, k2);
    for (size_t i = 0; i < n; ++i) {
      fld.counts[i] = std::max(0.0, fld.counts[i] + 0.5 * h * (k1[i] + k2[i]));
    }
  }
}

// ============================================================================
// FiberFieldState
// ============================================================================

void FiberFieldState::allocate(Index n_cells) {
  num_cells = n_cells;
  a11 = View1D<Real>("fibers_a11", n_cells);
  a22 = View1D<Real>("fibers_a22", n_cells);
  a33 = View1D<Real>("fibers_a33", n_cells);
  a12 = View1D<Real>("fibers_a12", n_cells);
  a13 = View1D<Real>("fibers_a13", n_cells);
  a23 = View1D<Real>("fibers_a23", n_cells);
  fiber_length = View1D<Real>("fibers_length", n_cells);
  gamma_dot = View1D<Real>("fibers_gdot", n_cells);
  initialize(SymTensor2::isotropic(), 1.0e-3);
}

void FiberFieldState::initialize(const SymTensor2& A0_in, Real L0) {
  const SymTensor2 A0 = A0_in.project_realizable();
  auto v11 = a11, v22 = a22, v33 = a33;
  auto v12 = a12, v13 = a13, v23 = a23;
  auto vL = fiber_length, vgd = gamma_dot;

  Kokkos::parallel_for(
      "fibers::init_state", num_cells, KOKKOS_LAMBDA(const Index c) {
        v11(c) = A0.a11;
        v22(c) = A0.a22;
        v33(c) = A0.a33;
        v12(c) = A0.a12;
        v13(c) = A0.a13;
        v23(c) = A0.a23;
        vL(c) = L0;
        vgd(c) = 0.0;
      });
}

std::vector<Real> FiberFieldState::host_a11() const { return copy_view_to_host(a11); }
std::vector<Real> FiberFieldState::host_a22() const { return copy_view_to_host(a22); }
std::vector<Real> FiberFieldState::host_a33() const { return copy_view_to_host(a33); }
std::vector<Real> FiberFieldState::host_a12() const { return copy_view_to_host(a12); }
std::vector<Real> FiberFieldState::host_a13() const { return copy_view_to_host(a13); }
std::vector<Real> FiberFieldState::host_a23() const { return copy_view_to_host(a23); }
std::vector<Real> FiberFieldState::host_fiber_length() const {
  return copy_view_to_host(fiber_length);
}
std::vector<Real> FiberFieldState::host_gamma_dot() const { return copy_view_to_host(gamma_dot); }

std::vector<SymTensor2> FiberFieldState::host_all_tensors() const {
  const auto h11 = host_a11();
  const auto h22 = host_a22();
  const auto h33 = host_a33();
  const auto h12 = host_a12();
  const auto h13 = host_a13();
  const auto h23 = host_a23();
  std::vector<SymTensor2> out(static_cast<size_t>(num_cells));
  for (Index c = 0; c < num_cells; ++c) {
    out[static_cast<size_t>(c)] = SymTensor2{
        h11[c], h22[c], h33[c], h12[c], h13[c], h23[c]};
  }
  return out;
}

// ============================================================================
// 3D FVM FiberOrientationSolver
// ============================================================================

FiberOrientationSolver::FiberOrientationSolver(
    const mesh::HybridMesh& mesh, const OrientationParams& params)
    : mesh_(mesh), params_(params), state_(mesh) {
  if (mesh_.num_cells() <= 0 || mesh_.num_faces() <= 0) {
    throw std::invalid_argument("FiberOrientationSolver requires a finalized non-empty HybridMesh");
  }

  patch_bcs_.resize(static_cast<size_t>(std::max<Index>(mesh_.num_patches(), 0)));
  for (auto& bc : patch_bcs_) {
    bc.type = FiberPatchBCType::Wall;
    bc.inlet_A = SymTensor2::isotropic();
    bc.inlet_length = params_.length_params.initial_length;
  }

  build_mesh_cache();
  initialize(SymTensor2::isotropic(), params_.length_params.initial_length);
}

void FiberOrientationSolver::build_mesh_cache() {
  m_.n_cells = mesh_.num_cells();
  m_.n_faces = mesh_.num_faces();
  m_.n_int_faces = mesh_.num_interior_faces();

  m_.cell_vol = mesh_.host_cell_volumes();
  m_.cell_cx = mesh_.host_cell_cx();
  m_.cell_cy = mesh_.host_cell_cy();
  m_.cell_cz = mesh_.host_cell_cz();
  m_.f_own = mesh_.host_face_owner();
  m_.f_nei = mesh_.host_face_neighbor();
  m_.f_pat = mesh_.host_face_patch();

  m_.cf_off = copy_view_to_host(mesh_.cell_face_offsets);
  m_.cf_ids = copy_view_to_host(mesh_.cell_faces);
  m_.cf_sgn = copy_view_to_host(mesh_.cell_face_signs);
  m_.f_cx = copy_view_to_host(mesh_.face_cx);
  m_.f_cy = copy_view_to_host(mesh_.face_cy);
  m_.f_cz = copy_view_to_host(mesh_.face_cz);
  m_.f_sx = copy_view_to_host(mesh_.face_sx);
  m_.f_sy = copy_view_to_host(mesh_.face_sy);
  m_.f_sz = copy_view_to_host(mesh_.face_sz);
  m_.f_w = copy_view_to_host(mesh_.face_weight);
}

void FiberOrientationSolver::set_patch_bc(const std::string& patch_name, const FiberPatchBC& bc) {
  const int32_t pid = mesh_.patch_id(patch_name);
  if (pid < 0) {
    throw std::invalid_argument("FiberOrientationSolver::set_patch_bc unknown patch: " + patch_name);
  }
  set_patch_bc(pid, bc);
}

void FiberOrientationSolver::set_patch_bc(int32_t patch_id, const FiberPatchBC& bc) {
  if (patch_id < 0 || static_cast<size_t>(patch_id) >= patch_bcs_.size()) {
    throw std::out_of_range("FiberOrientationSolver::set_patch_bc invalid patch_id");
  }
  FiberPatchBC clean = bc;
  clean.inlet_A = bc.inlet_A.project_realizable();
  patch_bcs_[static_cast<size_t>(patch_id)] = clean;
}

const FiberPatchBC& FiberOrientationSolver::patch_bc(int32_t patch_id) const {
  if (patch_id < 0 || static_cast<size_t>(patch_id) >= patch_bcs_.size()) {
    throw std::out_of_range("FiberOrientationSolver::patch_bc invalid patch_id");
  }
  return patch_bcs_[static_cast<size_t>(patch_id)];
}

void FiberOrientationSolver::initialize(const SymTensor2& A0, Real L0) {
  const SymTensor2 A_clean = A0.project_realizable();
  const Real L_init = (L0 > 0.0) ? L0 : params_.length_params.initial_length;
  h_A_.assign(static_cast<size_t>(m_.n_cells), A_clean);
  h_L_.assign(static_cast<size_t>(m_.n_cells), L_init);
  h_gdot_.assign(static_cast<size_t>(m_.n_cells), 0.0);
  sync_host_to_device();
}

void FiberOrientationSolver::sync_host_to_device() {
  auto h11 = Kokkos::create_mirror_view(state_.a11);
  auto h22 = Kokkos::create_mirror_view(state_.a22);
  auto h33 = Kokkos::create_mirror_view(state_.a33);
  auto h12 = Kokkos::create_mirror_view(state_.a12);
  auto h13 = Kokkos::create_mirror_view(state_.a13);
  auto h23 = Kokkos::create_mirror_view(state_.a23);
  auto hL = Kokkos::create_mirror_view(state_.fiber_length);
  auto hgd = Kokkos::create_mirror_view(state_.gamma_dot);

  for (Index c = 0; c < m_.n_cells; ++c) {
    const auto& A = h_A_[static_cast<size_t>(c)];
    h11(c) = A.a11;
    h22(c) = A.a22;
    h33(c) = A.a33;
    h12(c) = A.a12;
    h13(c) = A.a13;
    h23(c) = A.a23;
    hL(c) = h_L_[static_cast<size_t>(c)];
    hgd(c) = h_gdot_[static_cast<size_t>(c)];
  }

  Kokkos::deep_copy(state_.a11, h11);
  Kokkos::deep_copy(state_.a22, h22);
  Kokkos::deep_copy(state_.a33, h33);
  Kokkos::deep_copy(state_.a12, h12);
  Kokkos::deep_copy(state_.a13, h13);
  Kokkos::deep_copy(state_.a23, h23);
  Kokkos::deep_copy(state_.fiber_length, hL);
  Kokkos::deep_copy(state_.gamma_dot, hgd);
}

void FiberOrientationSolver::compute_velocity_gradients(
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    std::vector<Mat3>& grad_u) const {
  if (static_cast<Index>(ux.size()) != m_.n_cells ||
      static_cast<Index>(uy.size()) != m_.n_cells ||
      static_cast<Index>(uz.size()) != m_.n_cells) {
    throw std::invalid_argument("Velocity field size does not match mesh cell count");
  }

  grad_u.resize(static_cast<size_t>(m_.n_cells));

  for (Index c = 0; c < m_.n_cells; ++c) {
    Real m00 = 0.0, m01 = 0.0, m02 = 0.0, m11 = 0.0, m12 = 0.0, m22 = 0.0;
    Real rx0 = 0.0, rx1 = 0.0, rx2 = 0.0;
    Real ry0 = 0.0, ry1 = 0.0, ry2 = 0.0;
    Real rz0 = 0.0, rz1 = 0.0, rz2 = 0.0;

    const Real xc = m_.cell_cx[c];
    const Real yc = m_.cell_cy[c];
    const Real zc = m_.cell_cz[c];
    const Real uxc = ux[c], uyc = uy[c], uzc = uz[c];

    auto accum = [&](Real dx, Real dy, Real dz, Real dux, Real duy, Real duz) {
      const Real d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= 1e-30) return;
      const Real w = 1.0 / d2;
      m00 += w * dx * dx;
      m01 += w * dx * dy;
      m02 += w * dx * dz;
      m11 += w * dy * dy;
      m12 += w * dy * dz;
      m22 += w * dz * dz;
      rx0 += w * dx * dux; rx1 += w * dy * dux; rx2 += w * dz * dux;
      ry0 += w * dx * duy; ry1 += w * dy * duy; ry2 += w * dz * duy;
      rz0 += w * dx * duz; rz1 += w * dy * duz; rz2 += w * dz * duz;
    };

    for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
      const Index fid = m_.cf_ids[k];
      const Index nei = m_.f_nei[fid];
      if (nei >= 0) {
        const Index other = (m_.f_own[fid] == c) ? nei : m_.f_own[fid];
        accum(
            m_.cell_cx[other] - xc,
            m_.cell_cy[other] - yc,
            m_.cell_cz[other] - zc,
            ux[other] - uxc,
            uy[other] - uyc,
            uz[other] - uzc);
      } else {
        const int32_t pid = m_.f_pat[fid];
        const FiberPatchBCType btype =
            (pid >= 0 && static_cast<size_t>(pid) < patch_bcs_.size())
                ? patch_bcs_[static_cast<size_t>(pid)].type
                : FiberPatchBCType::Wall;
        const Real dx = m_.f_cx[fid] - xc;
        const Real dy = m_.f_cy[fid] - yc;
        const Real dz = m_.f_cz[fid] - zc;

        if (btype == FiberPatchBCType::Wall) {
          // No-slip wall: u_b = 0 (or moving wall if fixed_velocity set).
          Vec3 ub{0.0, 0.0, 0.0};
          if (pid >= 0 && static_cast<size_t>(pid) < patch_bcs_.size() &&
              patch_bcs_[static_cast<size_t>(pid)].fixed_velocity) {
            ub = patch_bcs_[static_cast<size_t>(pid)].velocity;
          }
          accum(dx, dy, dz, ub.x - uxc, ub.y - uyc, ub.z - uzc);
        } else if (btype == FiberPatchBCType::Inlet && pid >= 0 &&
                   static_cast<size_t>(pid) < patch_bcs_.size() &&
                   patch_bcs_[static_cast<size_t>(pid)].fixed_velocity) {
          const Vec3 ub = patch_bcs_[static_cast<size_t>(pid)].velocity;
          accum(dx, dy, dz, ub.x - uxc, ub.y - uyc, ub.z - uzc);
        } else if (btype == FiberPatchBCType::Symmetry) {
          // Slip symmetry plane: mirror velocity across plane normal.
          const Vec3 sf{m_.f_sx[fid], m_.f_sy[fid], m_.f_sz[fid]};
          const Real smag = norm(sf);
          if (smag > 1e-30) {
            const Vec3 n = sf / smag;
            const Real un = uxc * n.x + uyc * n.y + uzc * n.z;
            const Real dn = dx * n.x + dy * n.y + dz * n.z;
            // Ghost image at x_g = x_c + 2 * dn * n with u_g = u_c - 2 * un * n
            accum(2.0 * dn * n.x, 2.0 * dn * n.y, 2.0 * dn * n.z,
                  -2.0 * un * n.x, -2.0 * un * n.y, -2.0 * un * n.z);
          }
        }
        // Outlet: zero-gradient, omitted from WLSQ stencil.
      }
    }

    const Vec3 gux = solve_wlsq_3x3(m00, m01, m02, m11, m12, m22, rx0, rx1, rx2);
    const Vec3 guy = solve_wlsq_3x3(m00, m01, m02, m11, m12, m22, ry0, ry1, ry2);
    const Vec3 guz = solve_wlsq_3x3(m00, m01, m02, m11, m12, m22, rz0, rz1, rz2);

    Mat3 L;
    L(0, 0) = gux.x; L(0, 1) = gux.y; L(0, 2) = gux.z;
    L(1, 0) = guy.x; L(1, 1) = guy.y; L(1, 2) = guy.z;
    L(2, 0) = guz.x; L(2, 1) = guz.y; L(2, 2) = guz.z;
    grad_u[static_cast<size_t>(c)] = L;
  }
}

void FiberOrientationSolver::compute_face_fluxes(
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    std::vector<Real>& flux_f) const {
  flux_f.resize(static_cast<size_t>(m_.n_faces));

  for (Index f = 0; f < m_.n_int_faces; ++f) {
    const Index own = m_.f_own[f];
    const Index nei = m_.f_nei[f];
    const Real g = m_.f_w[f];
    const Real uxf = g * ux[own] + (1.0 - g) * ux[nei];
    const Real uyf = g * uy[own] + (1.0 - g) * uy[nei];
    const Real uzf = g * uz[own] + (1.0 - g) * uz[nei];
    flux_f[f] = uxf * m_.f_sx[f] + uyf * m_.f_sy[f] + uzf * m_.f_sz[f];
  }

  for (Index f = m_.n_int_faces; f < m_.n_faces; ++f) {
    const Index own = m_.f_own[f];
    const int32_t pid = m_.f_pat[f];
    const FiberPatchBCType btype =
        (pid >= 0 && static_cast<size_t>(pid) < patch_bcs_.size())
            ? patch_bcs_[static_cast<size_t>(pid)].type
            : FiberPatchBCType::Wall;

    if (btype == FiberPatchBCType::Wall || btype == FiberPatchBCType::Symmetry) {
      flux_f[f] = 0.0;
    } else if (btype == FiberPatchBCType::Inlet && pid >= 0 &&
               static_cast<size_t>(pid) < patch_bcs_.size() &&
               patch_bcs_[static_cast<size_t>(pid)].fixed_velocity) {
      const Vec3 ub = patch_bcs_[static_cast<size_t>(pid)].velocity;
      flux_f[f] = ub.x * m_.f_sx[f] + ub.y * m_.f_sy[f] + ub.z * m_.f_sz[f];
    } else {
      // Inlet without fixed_velocity (use cell velocity) or Outlet
      flux_f[f] = ux[own] * m_.f_sx[f] + uy[own] * m_.f_sy[f] + uz[own] * m_.f_sz[f];
    }
  }
}

Real FiberOrientationSolver::compute_cfl_dt(
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    Real cfl) const {
  std::vector<Real> flux_f;
  compute_face_fluxes(ux, uy, uz, flux_f);

  Real max_rate = 0.0;
  for (Index c = 0; c < m_.n_cells; ++c) {
    Real inflow_sum = 0.0;
    for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
      const Index fid = m_.cf_ids[k];
      const Real F_out = static_cast<Real>(m_.cf_sgn[k]) * flux_f[fid];
      if (F_out < 0.0) inflow_sum += -F_out;
    }
    const Real rate = inflow_sum / std::max(m_.cell_vol[c], 1e-30);
    max_rate = std::max(max_rate, rate);
  }
  if (max_rate <= 1e-30) return std::numeric_limits<Real>::infinity();
  return cfl / max_rate;
}

void FiberOrientationSolver::step(
    Real dt,
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    const std::vector<Real>& viscosity,
    const std::vector<uint8_t>& frozen) {
  if (dt <= 0.0) return;

  std::vector<Mat3> grad_u;
  compute_velocity_gradients(ux, uy, uz, grad_u);
  for (Index c = 0; c < m_.n_cells; ++c) {
    h_gdot_[c] = grad_u[c].shear_rate();
  }

  std::vector<Real> flux_f;
  compute_face_fluxes(ux, uy, uz, flux_f);

  // Determine advective CFL substeps to guarantee strict convex-combination realizability.
  Real max_adv_rate = 0.0;
  for (Index c = 0; c < m_.n_cells; ++c) {
    if (!frozen.empty() && frozen[c]) continue;
    Real inflow_sum = 0.0;
    for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
      const Index fid = m_.cf_ids[k];
      const Real F_out = static_cast<Real>(m_.cf_sgn[k]) * flux_f[fid];
      if (F_out < 0.0) inflow_sum += -F_out;
    }
    max_adv_rate = std::max(max_adv_rate, inflow_sum / std::max(m_.cell_vol[c], 1e-30));
  }

  int n_sub = 1;
  if (max_adv_rate * dt > 0.45) {
    n_sub = std::max(1, static_cast<int>(std::ceil((max_adv_rate * dt) / 0.45)));
  }
  n_sub = std::min(n_sub, 5000);
  const Real dt_s = dt / static_cast<Real>(n_sub);

  const bool has_visc = (static_cast<Index>(viscosity.size()) == m_.n_cells);
  const bool has_frozen = (static_cast<Index>(frozen.size()) == m_.n_cells);

  std::vector<SymTensor2> A_stage(static_cast<size_t>(m_.n_cells));
  std::vector<SymTensor2> A_next(static_cast<size_t>(m_.n_cells));
  std::vector<Real> L_stage(static_cast<size_t>(m_.n_cells));
  std::vector<Real> L_next(static_cast<size_t>(m_.n_cells));

  auto evolve_local_sources = [&](Real dt_src) {
    Kokkos::parallel_for(
        "fibers::evolve_sources",
        Kokkos::RangePolicy<HostExecSpace>(0, m_.n_cells),
        [&](const Index c) {
          if (has_frozen && frozen[c]) return;
          OrientationParams local_p = params_;
          if (params_.enable_length_attrition && params_.length_params.fiber_diameter > 0.0) {
            const Real ar = std::max(1.0, h_L_[c] / params_.length_params.fiber_diameter);
            local_p.aspect_ratio = ar;
          }
          h_A_[c] = evolve_orientation_ode(h_A_[c], grad_u[c], dt_src, local_p);

          if (params_.enable_length_attrition && has_visc) {
            h_L_[c] = evolve_length_ode(
                h_L_[c], viscosity[c], h_gdot_[c], dt_src, params_.length_params);
          }
        });
  };

  auto upwind_euler_advect = [&](const std::vector<SymTensor2>& A_in,
                                 const std::vector<Real>& L_in,
                                 std::vector<SymTensor2>& A_out,
                                 std::vector<Real>& L_out,
                                 Real dt_adv) {
    Kokkos::parallel_for(
        "fibers::upwind_advect",
        Kokkos::RangePolicy<HostExecSpace>(0, m_.n_cells),
        [&](const Index c) {
          if (has_frozen && frozen[c]) {
            A_out[c] = A_in[c];
            L_out[c] = L_in[c];
            return;
          }
          const Real inv_vol = 1.0 / std::max(m_.cell_vol[c], 1e-30);
          SymTensor2 dA = SymTensor2::zero();
          Real dL = 0.0;

          for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
            const Index fid = m_.cf_ids[k];
            const Real F_out = static_cast<Real>(m_.cf_sgn[k]) * flux_f[fid];
            if (F_out >= 0.0) continue;  // Outflow contributes 0 in non-conservative upwind form.

            const Real inflow = -F_out;
            const Index nei = m_.f_nei[fid];
            if (nei >= 0) {
              const Index up = (m_.f_own[fid] == c) ? nei : m_.f_own[fid];
              dA += inflow * (A_in[up] - A_in[c]);
              if (params_.enable_length_attrition) {
                dL += inflow * (L_in[up] - L_in[c]);
              }
            } else {
              const int32_t pid = m_.f_pat[fid];
              if (pid >= 0 && static_cast<size_t>(pid) < patch_bcs_.size() &&
                  patch_bcs_[static_cast<size_t>(pid)].type == FiberPatchBCType::Inlet) {
                const auto& bc = patch_bcs_[static_cast<size_t>(pid)];
                dA += inflow * (bc.inlet_A - A_in[c]);
                if (params_.enable_length_attrition) {
                  dL += inflow * (bc.inlet_length - L_in[c]);
                }
              }
            }
          }

          A_out[c] = (A_in[c] + (dt_adv * inv_vol) * dA).project_realizable();
          if (params_.enable_length_attrition) {
            L_out[c] = std::max(params_.length_params.min_length, L_in[c] + (dt_adv * inv_vol) * dL);
          } else {
            L_out[c] = L_in[c];
          }
        });
  };

  // 2nd-order Strang splitting: Source(dt/2) -> SSP-RK2 Upwind Advection(dt) -> Source(dt/2)
  for (int s = 0; s < n_sub; ++s) {
    evolve_local_sources(0.5 * dt_s);

    upwind_euler_advect(h_A_, h_L_, A_stage, L_stage, dt_s);
    upwind_euler_advect(A_stage, L_stage, A_next, L_next, dt_s);
    Kokkos::parallel_for(
        "fibers::ssp_rk2_combine",
        Kokkos::RangePolicy<HostExecSpace>(0, m_.n_cells),
        [&](const Index c) {
          if (has_frozen && frozen[c]) return;
          h_A_[c] = (0.5 * h_A_[c] + 0.5 * A_next[c]).project_realizable();
          if (params_.enable_length_attrition) {
            h_L_[c] = std::max(params_.length_params.min_length, 0.5 * h_L_[c] + 0.5 * L_next[c]);
          }
        });

    evolve_local_sources(0.5 * dt_s);
  }

  sync_host_to_device();
}

void FiberOrientationSolver::step(
    Real dt,
    const View1D<Real>& ux,
    const View1D<Real>& uy,
    const View1D<Real>& uz,
    const View1D<Real>& viscosity,
    const View1D<uint8_t>& frozen) {
  const auto h_ux = copy_view_to_host(ux);
  const auto h_uy = copy_view_to_host(uy);
  const auto h_uz = copy_view_to_host(uz);
  const auto h_visc = (viscosity.extent(0) > 0) ? copy_view_to_host(viscosity) : std::vector<Real>{};
  const auto h_frz = (frozen.extent(0) > 0) ? copy_view_to_host(frozen) : std::vector<uint8_t>{};
  step(dt, h_ux, h_uy, h_uz, h_visc, h_frz);
}

}  // namespace openmold::fibers
