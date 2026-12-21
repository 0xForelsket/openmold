#include <openmold/fem/elements.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace openmold::fem {

namespace {

// ============================================================================
// Small Dense Linear Algebra Helpers (3x3, 4x4, 9x9)
// ============================================================================

inline Real det3x3(const Mat33& A) noexcept {
  return A[0] * (A[4] * A[8] - A[5] * A[7]) -
         A[1] * (A[3] * A[8] - A[5] * A[6]) +
         A[2] * (A[3] * A[7] - A[4] * A[6]);
}

inline Real inv3x3(const Mat33& A, Mat33& invA) noexcept {
  const Real c00 = A[4] * A[8] - A[5] * A[7];
  const Real c01 = A[5] * A[6] - A[3] * A[8];
  const Real c02 = A[3] * A[7] - A[4] * A[6];
  const Real det = A[0] * c00 + A[1] * c01 + A[2] * c02;
  if (std::abs(det) <= 1e-30) {
    invA.fill(0.0);
    return det;
  }
  const Real id = 1.0 / det;
  invA[0] = c00 * id;
  invA[1] = (A[2] * A[7] - A[1] * A[8]) * id;
  invA[2] = (A[1] * A[5] - A[2] * A[4]) * id;
  invA[3] = c01 * id;
  invA[4] = (A[0] * A[8] - A[2] * A[6]) * id;
  invA[5] = (A[2] * A[3] - A[0] * A[5]) * id;
  invA[6] = c02 * id;
  invA[7] = (A[1] * A[6] - A[0] * A[7]) * id;
  invA[8] = (A[0] * A[4] - A[1] * A[3]) * id;
  return det;
}

// Solve small dense linear system A * X = B (n x n matrix A, n x nrhs matrix B, in-place).
// Uses Gaussian elimination with partial pivoting.
void solve_small_dense(int n, std::vector<Real>& A, int nrhs, std::vector<Real>& B) {
  for (int k = 0; k < n; ++k) {
    int piv = k;
    Real max_v = std::abs(A[k * n + k]);
    for (int i = k + 1; i < n; ++i) {
      const Real v = std::abs(A[i * n + k]);
      if (v > max_v) {
        max_v = v;
        piv = i;
      }
    }
    if (max_v <= 1e-30) {
      continue;
    }
    if (piv != k) {
      for (int j = k; j < n; ++j) std::swap(A[k * n + j], A[piv * n + j]);
      for (int j = 0; j < nrhs; ++j) std::swap(B[k * nrhs + j], B[piv * nrhs + j]);
    }
    const Real inv_akk = 1.0 / A[k * n + k];
    for (int i = k + 1; i < n; ++i) {
      const Real f = A[i * n + k] * inv_akk;
      if (f == 0.0) continue;
      A[i * n + k] = 0.0;
      for (int j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
      for (int j = 0; j < nrhs; ++j) B[i * nrhs + j] -= f * B[k * nrhs + j];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    const Real aii = A[i * n + i];
    if (std::abs(aii) <= 1e-30) {
      for (int j = 0; j < nrhs; ++j) B[i * nrhs + j] = 0.0;
      continue;
    }
    const Real inv_aii = 1.0 / aii;
    for (int j = 0; j < nrhs; ++j) {
      Real sum = B[i * nrhs + j];
      for (int k = i + 1; k < n; ++k) sum -= A[i * n + k] * B[k * nrhs + j];
      B[i * nrhs + j] = sum * inv_aii;
    }
  }
}

// Voigt representation of symmetric tensor (a otimes b + b otimes a) / 2 in engineering
// strain convention [xx, yy, zz, 2*yz, 2*xz, 2*xy].
inline Vec6 sym_outer_voigt_eng(const Vec3& a, const Vec3& b) noexcept {
  return {
      a.x * b.x,
      a.y * b.y,
      a.z * b.z,
      a.y * b.z + a.z * b.y,
      a.x * b.z + a.z * b.x,
      a.x * b.y + a.y * b.x,
  };
}

// Fill 6 x (3*nn) linear strain-displacement matrix B from Cartesian shape derivatives.
inline void build_linear_B(int nn, const Vec3* dN, Real* B) noexcept {
  const int nd = 3 * nn;
  std::fill(B, B + 6 * nd, 0.0);
  for (int a = 0; a < nn; ++a) {
    const int c = 3 * a;
    const Real nx = dN[a].x;
    const Real ny = dN[a].y;
    const Real nz = dN[a].z;
    B[0 * nd + c + 0] = nx;
    B[1 * nd + c + 1] = ny;
    B[2 * nd + c + 2] = nz;
    B[3 * nd + c + 1] = nz;
    B[3 * nd + c + 2] = ny;
    B[4 * nd + c + 0] = nz;
    B[4 * nd + c + 2] = nx;
    B[5 * nd + c + 0] = ny;
    B[5 * nd + c + 1] = nx;
  }
}

// Fill 6 x (3*nn) Total Lagrangian strain-displacement matrix B_TL from F = I + H and dN/dX.
inline void build_tl_B(int nn, const Vec3* dN, const Mat33& F, Real* B) noexcept {
  const int nd = 3 * nn;
  for (int a = 0; a < nn; ++a) {
    const int c = 3 * a;
    const Real nx = dN[a].x;
    const Real ny = dN[a].y;
    const Real nz = dN[a].z;
    for (int i = 0; i < 3; ++i) {
      const Real fi0 = F[i * 3 + 0];
      const Real fi1 = F[i * 3 + 1];
      const Real fi2 = F[i * 3 + 2];
      B[0 * nd + c + i] = fi0 * nx;
      B[1 * nd + c + i] = fi1 * ny;
      B[2 * nd + c + i] = fi2 * nz;
      B[3 * nd + c + i] = fi1 * nz + fi2 * ny;
      B[4 * nd + c + i] = fi0 * nz + fi2 * nx;
      B[5 * nd + c + i] = fi0 * ny + fi1 * nx;
    }
  }
}

// Compute deformation gradient F = I + H and Green-Lagrange strain E (engineering Voigt).
inline void compute_F_and_E(
    int nn, const Vec3* dN, const Real* u_elem, Mat33& F, Vec6& E_voigt) noexcept {
  Mat33 H{};
  H.fill(0.0);
  for (int a = 0; a < nn; ++a) {
    const Real ux = u_elem[3 * a + 0];
    const Real uy = u_elem[3 * a + 1];
    const Real uz = u_elem[3 * a + 2];
    const Real nx = dN[a].x;
    const Real ny = dN[a].y;
    const Real nz = dN[a].z;
    H[0] += ux * nx; H[1] += ux * ny; H[2] += ux * nz;
    H[3] += uy * nx; H[4] += uy * ny; H[5] += uy * nz;
    H[6] += uz * nx; H[7] += uz * ny; H[8] += uz * nz;
  }
  F = H;
  F[0] += 1.0; F[4] += 1.0; F[8] += 1.0;

  // E = 0.5 * (H + H^T + H^T * H)
  E_voigt[0] = H[0] + 0.5 * (H[0] * H[0] + H[3] * H[3] + H[6] * H[6]);
  E_voigt[1] = H[4] + 0.5 * (H[1] * H[1] + H[4] * H[4] + H[7] * H[7]);
  E_voigt[2] = H[8] + 0.5 * (H[2] * H[2] + H[5] * H[5] + H[8] * H[8]);
  E_voigt[3] = H[5] + H[7] + (H[1] * H[2] + H[4] * H[5] + H[7] * H[8]);  // 2*E_yz
  E_voigt[4] = H[2] + H[6] + (H[0] * H[2] + H[3] * H[5] + H[6] * H[8]);  // 2*E_xz
  E_voigt[5] = H[1] + H[3] + (H[0] * H[1] + H[3] * H[4] + H[6] * H[7]);  // 2*E_xy
}

// Accumulate wJ * B^T * C * B into symmetric K (nd x nd).
inline void accum_BtCB(int nd, Real wJ, const Real* B, const Mat66& C, Real* K) noexcept {
  // CB = C * B (6 x nd)
  Real CB[6 * 30];
  for (int r = 0; r < 6; ++r) {
    const int cr = r * 6;
    for (int j = 0; j < nd; ++j) {
      Real s = 0.0;
      for (int k = 0; k < 6; ++k) s += C[cr + k] * B[k * nd + j];
      CB[r * nd + j] = s * wJ;
    }
  }
  for (int i = 0; i < nd; ++i) {
    for (int j = i; j < nd; ++j) {
      Real s = 0.0;
      for (int r = 0; r < 6; ++r) s += B[r * nd + i] * CB[r * nd + j];
      K[i * nd + j] += s;
      if (j != i) K[j * nd + i] += s;
    }
  }
}

// Accumulate wJ * B^T * v6 into f (nd).
inline void accum_Btv(int nd, Real wJ, const Real* B, const Vec6& v6, Real* f) noexcept {
  for (int i = 0; i < nd; ++i) {
    Real s = 0.0;
    for (int r = 0; r < 6; ++r) s += B[r * nd + i] * v6[r];
    f[i] += wJ * s;
  }
}

// Accumulate standard Total Lagrangian geometric stiffness K_G += wJ * (dN_a^T * S * dN_b) * I_3.
inline void accum_KG(int nn, Real wJ, const Vec3* dN, const Vec6& S, Real* K_G) noexcept {
  const int nd = 3 * nn;
  const Real sxx = S[0], syy = S[1], szz = S[2];
  const Real syz = S[3], sxz = S[4], sxy = S[5];
  for (int a = 0; a < nn; ++a) {
    const Vec3 ga = dN[a];
    const Vec3 Sga{
        sxx * ga.x + sxy * ga.y + sxz * ga.z,
        sxy * ga.x + syy * ga.y + syz * ga.z,
        sxz * ga.x + syz * ga.y + szz * ga.z,
    };
    for (int b = a; b < nn; ++b) {
      const Real val = wJ * dot(Sga, dN[b]);
      for (int d = 0; d < 3; ++d) {
        const int r = 3 * a + d;
        const int c = 3 * b + d;
        K_G[r * nd + c] += val;
        if (b != a) K_G[c * nd + r] += val;
      }
    }
  }
}

// Build 6x6 stress transformation matrix T_sigma: sigma_global = T_sigma * sigma_local
// where sigma_global_3x3 = Q * sigma_local_3x3 * Q^T.
Mat66 build_stress_transform(const Mat33& Q) noexcept {
  Mat66 T{};
  T.fill(0.0);
  // Basis local symmetric matrices for Voigt components [xx, yy, zz, yz, xz, xy]
  const int idx_a[6] = {0, 1, 2, 1, 0, 0};
  const int idx_b[6] = {0, 1, 2, 2, 2, 1};
  for (int j = 0; j < 6; ++j) {
    Mat33 E{};
    E.fill(0.0);
    E[idx_a[j] * 3 + idx_b[j]] = 1.0;
    E[idx_b[j] * 3 + idx_a[j]] = 1.0;
    // S = Q * E * Q^T
    Mat33 QE{};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        Real s = 0.0;
        for (int k = 0; k < 3; ++k) s += Q[r * 3 + k] * E[k * 3 + c];
        QE[r * 3 + c] = s;
      }
    }
    Mat33 S{};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        Real s = 0.0;
        for (int k = 0; k < 3; ++k) s += QE[r * 3 + k] * Q[c * 3 + k];
        S[r * 3 + c] = s;
      }
    }
    T[0 * 6 + j] = S[0 * 3 + 0];
    T[1 * 6 + j] = S[1 * 3 + 1];
    T[2 * 6 + j] = S[2 * 3 + 2];
    T[3 * 6 + j] = S[1 * 3 + 2];
    T[4 * 6 + j] = S[0 * 3 + 2];
    T[5 * 6 + j] = S[0 * 3 + 1];
  }
  return T;
}

// ============================================================================
// Shape Function Evaluators (Prism6, Hex8, Tet4, Pyramid5, Tet10)
// ============================================================================

inline void prism6_shape_derivs(
    Real xi, Real eta, Real zeta, Real dN_dxi[6], Real dN_deta[6], Real dN_dzeta[6]) noexcept {
  const Real omz = 0.5 * (1.0 - zeta);
  const Real opz = 0.5 * (1.0 + zeta);
  const Real l0 = 1.0 - xi - eta;

  dN_dxi[0] = -omz;  dN_dxi[1] = omz;   dN_dxi[2] = 0.0;
  dN_dxi[3] = -opz;  dN_dxi[4] = opz;   dN_dxi[5] = 0.0;

  dN_deta[0] = -omz; dN_deta[1] = 0.0;  dN_deta[2] = omz;
  dN_deta[3] = -opz; dN_deta[4] = 0.0;  dN_deta[5] = opz;

  dN_dzeta[0] = -0.5 * l0;  dN_dzeta[1] = -0.5 * xi; dN_dzeta[2] = -0.5 * eta;
  dN_dzeta[3] = 0.5 * l0;   dN_dzeta[4] = 0.5 * xi;  dN_dzeta[5] = 0.5 * eta;
}

// Compute Jacobian J (cols g1, g2, g3), inverse J_inv (rows h1, h2, h3), detJ, and Cartesian dN.
inline Real prism6_jacobian(
    const Vec3 coords[6],
    Real xi,
    Real eta,
    Real zeta,
    Mat33& J,
    Mat33& J_inv,
    Vec3 dN_dx[6],
    Real dN_dxi_out[6],
    Real dN_deta_out[6],
    Real dN_dzeta_out[6]) noexcept {
  prism6_shape_derivs(xi, eta, zeta, dN_dxi_out, dN_deta_out, dN_dzeta_out);
  Vec3 g1{0, 0, 0}, g2{0, 0, 0}, g3{0, 0, 0};
  for (int i = 0; i < 6; ++i) {
    g1 += coords[i] * dN_dxi_out[i];
    g2 += coords[i] * dN_deta_out[i];
    g3 += coords[i] * dN_dzeta_out[i];
  }
  J = {g1.x, g2.x, g3.x, g1.y, g2.y, g3.y, g1.z, g2.z, g3.z};
  const Real det = inv3x3(J, J_inv);
  for (int i = 0; i < 6; ++i) {
    // dN/dx_a = sum_alpha J_inv[alpha, a] * dN/dxi_alpha
    dN_dx[i].x = J_inv[0] * dN_dxi_out[i] + J_inv[3] * dN_deta_out[i] + J_inv[6] * dN_dzeta_out[i];
    dN_dx[i].y = J_inv[1] * dN_dxi_out[i] + J_inv[4] * dN_deta_out[i] + J_inv[7] * dN_dzeta_out[i];
    dN_dx[i].z = J_inv[2] * dN_dxi_out[i] + J_inv[5] * dN_deta_out[i] + J_inv[8] * dN_dzeta_out[i];
  }
  return det;
}

// Compute covariant linear transverse shear rows (1x18) for Prism6 at (xi, eta, zeta).
inline void prism6_covariant_shear_rows(
    const Vec3 coords[6], Real xi, Real eta, Real zeta, Real b13[18], Real b23[18]) noexcept {
  Real dxi[6], deta[6], dzeta[6];
  prism6_shape_derivs(xi, eta, zeta, dxi, deta, dzeta);
  Vec3 g1{0, 0, 0}, g2{0, 0, 0}, g3{0, 0, 0};
  for (int i = 0; i < 6; ++i) {
    g1 += coords[i] * dxi[i];
    g2 += coords[i] * deta[i];
    g3 += coords[i] * dzeta[i];
  }
  for (int i = 0; i < 6; ++i) {
    const Vec3 v13 = g1 * dzeta[i] + g3 * dxi[i];
    const Vec3 v23 = g2 * dzeta[i] + g3 * deta[i];
    b13[3 * i + 0] = v13.x; b13[3 * i + 1] = v13.y; b13[3 * i + 2] = v13.z;
    b23[3 * i + 0] = v23.x; b23[3 * i + 1] = v23.y; b23[3 * i + 2] = v23.z;
  }
}

// Build complete 6-Gauss-point kinematics (B_mod[6][6*18], G_eas[6][6], wJ[6]) for linear Prism6.
struct Prism6Kinematics {
  Real B[6][6 * 18];
  Vec6 G_eas[6];
  Real wJ[6];
  Real volume{0.0};
};

Prism6Kinematics build_prism6_kinematics(const Vec3 coords[6], const ElementOptions& opts) {
  static constexpr Real tri_xi[3] = {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0};
  static constexpr Real tri_eta[3] = {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0};
  static constexpr Real tri_w = 1.0 / 6.0;
  static constexpr Real gp_zeta[2] = {-0.57735026918962576451, 0.57735026918962576451};

  Prism6Kinematics kin{};

  // Center Jacobian J0 at (1/3, 1/3, 0) for exact patch-test EAS mode.
  Mat33 J0{}, J0_inv{};
  Vec3 dN0[6];
  Real dxi0[6], deta0[6], dzeta0[6];
  const Real detJ0 =
      prism6_jacobian(coords, 1.0 / 3.0, 1.0 / 3.0, 0.0, J0, J0_inv, dN0, dxi0, deta0, dzeta0);
  const Vec3 h3_0{J0_inv[6], J0_inv[7], J0_inv[8]};
  const Vec6 g3_voigt = sym_outer_voigt_eng(h3_0, h3_0);

  for (int iz = 0; iz < 2; ++iz) {
    const Real zeta = gp_zeta[iz];

    // MITC3 ANS edge-midpoint tying rows at current zeta plane.
    Real a_row[18], b_row[18], c_row[18], d_row[18], tmp1[18], tmp2[18];
    if (opts.prism_ans_shear) {
      prism6_covariant_shear_rows(coords, 0.5, 0.0, zeta, a_row, tmp1);
      prism6_covariant_shear_rows(coords, 0.0, 0.5, zeta, tmp1, b_row);
      prism6_covariant_shear_rows(coords, 0.5, 0.5, zeta, tmp1, tmp2);
      for (int j = 0; j < 18; ++j) {
        c_row[j] = tmp2[j] - tmp1[j];
        d_row[j] = b_row[j] - a_row[j] - c_row[j];
      }
    }

    Real plane_vol = 0.0;
    Real bv_avg[18];
    std::fill(bv_avg, bv_avg + 18, 0.0);

    for (int it = 0; it < 3; ++it) {
      const int q = iz * 3 + it;
      const Real xi = tri_xi[it];
      const Real eta = tri_eta[it];

      Mat33 J{}, J_inv{};
      Vec3 dN_dx[6];
      Real dxi[6], deta[6], dzeta[6];
      const Real detJ = prism6_jacobian(coords, xi, eta, zeta, J, J_inv, dN_dx, dxi, deta, dzeta);
      const Real wJ = tri_w * std::abs(detJ);
      kin.wJ[q] = wJ;
      kin.volume += wJ;
      plane_vol += wJ;

      build_linear_B(6, dN_dx, kin.B[q]);

      // Apply MITC3 Assumed Natural Strain transverse shear replacement.
      if (opts.prism_ans_shear) {
        Real b13_q[18], b23_q[18];
        prism6_covariant_shear_rows(coords, xi, eta, zeta, b13_q, b23_q);
        const Vec3 h1{J_inv[0], J_inv[1], J_inv[2]};
        const Vec3 h2{J_inv[3], J_inv[4], J_inv[5]};
        const Vec3 h3{J_inv[6], J_inv[7], J_inv[8]};
        const Vec6 t13 = sym_outer_voigt_eng(h1, h3);
        const Vec6 t23 = sym_outer_voigt_eng(h2, h3);

        for (int j = 0; j < 18; ++j) {
          const Real dg13 = (a_row[j] + eta * d_row[j]) - b13_q[j];
          const Real dg23 = (b_row[j] - xi * d_row[j]) - b23_q[j];
          for (int r = 0; r < 6; ++r) {
            kin.B[q][r * 18 + j] += t13[r] * dg13 + t23[r] * dg23;
          }
        }
      }

      // Accumulate in-plane volumetric row average for this zeta level.
      if (opts.prism_bbar_eas) {
        for (int j = 0; j < 18; ++j) {
          const Real bv_j = kin.B[q][0 * 18 + j] + kin.B[q][1 * 18 + j] + kin.B[q][2 * 18 + j];
          bv_avg[j] += wJ * bv_j;
        }
        const Real j_ratio = (std::abs(detJ) > 1e-30) ? (detJ0 / detJ) : 1.0;
        kin.G_eas[q] = scale6(j_ratio * zeta, g3_voigt);
      } else {
        kin.G_eas[q] = zero_vec6();
      }
    }

    // Apply in-plane B-bar volumetric averaging at this zeta level.
    if (opts.prism_bbar_eas && plane_vol > 1e-30) {
      const Real inv_pv = 1.0 / plane_vol;
      for (int j = 0; j < 18; ++j) bv_avg[j] *= inv_pv;
      for (int it = 0; it < 3; ++it) {
        const int q = iz * 3 + it;
        for (int j = 0; j < 18; ++j) {
          const Real bv_q = kin.B[q][0 * 18 + j] + kin.B[q][1 * 18 + j] + kin.B[q][2 * 18 + j];
          const Real corr = (1.0 / 3.0) * (bv_avg[j] - bv_q);
          kin.B[q][0 * 18 + j] += corr;
          kin.B[q][1 * 18 + j] += corr;
          kin.B[q][2 * 18 + j] += corr;
        }
      }
    }
  }

  return kin;
}

// Hex8 shape derivatives at (xi, eta, zeta) in [-1, 1]^3 (VTK_HEXAHEDRON node order).
inline void hex8_shape_derivs(
    Real xi, Real eta, Real zeta, Real dxi[8], Real deta[8], Real dzeta[8]) noexcept {
  static constexpr Real sx[8] = {-1, 1, 1, -1, -1, 1, 1, -1};
  static constexpr Real sy[8] = {-1, -1, 1, 1, -1, -1, 1, 1};
  static constexpr Real sz[8] = {-1, -1, -1, -1, 1, 1, 1, 1};
  for (int i = 0; i < 8; ++i) {
    const Real px = 1.0 + sx[i] * xi;
    const Real py = 1.0 + sy[i] * eta;
    const Real pz = 1.0 + sz[i] * zeta;
    dxi[i] = 0.125 * sx[i] * py * pz;
    deta[i] = 0.125 * px * sy[i] * pz;
    dzeta[i] = 0.125 * px * py * sz[i];
  }
}

inline Real hex8_jacobian(
    const Vec3 coords[8],
    Real xi,
    Real eta,
    Real zeta,
    Mat33& J,
    Mat33& J_inv,
    Vec3 dN_dx[8]) noexcept {
  Real dxi[8], deta[8], dzeta[8];
  hex8_shape_derivs(xi, eta, zeta, dxi, deta, dzeta);
  Vec3 g1{0, 0, 0}, g2{0, 0, 0}, g3{0, 0, 0};
  for (int i = 0; i < 8; ++i) {
    g1 += coords[i] * dxi[i];
    g2 += coords[i] * deta[i];
    g3 += coords[i] * dzeta[i];
  }
  J = {g1.x, g2.x, g3.x, g1.y, g2.y, g3.y, g1.z, g2.z, g3.z};
  const Real det = inv3x3(J, J_inv);
  for (int i = 0; i < 8; ++i) {
    dN_dx[i].x = J_inv[0] * dxi[i] + J_inv[3] * deta[i] + J_inv[6] * dzeta[i];
    dN_dx[i].y = J_inv[1] * dxi[i] + J_inv[4] * deta[i] + J_inv[7] * dzeta[i];
    dN_dx[i].z = J_inv[2] * dxi[i] + J_inv[5] * deta[i] + J_inv[8] * dzeta[i];
  }
  return det;
}

// Build complete 8-Gauss-point kinematics for Hex8 (linear-projected B-bar + 9 incompatible modes).
struct Hex8Kinematics {
  Real B[8][6 * 24];
  Real G[8][6 * 9];
  Real wJ[8];
  Real volume{0.0};
};

Hex8Kinematics build_hex8_kinematics(const Vec3 coords[8], const ElementOptions& opts) {
  static constexpr Real gp[2] = {-0.57735026918962576451, 0.57735026918962576451};

  Hex8Kinematics kin{};
  Real xi_arr[8], eta_arr[8], zeta_arr[8];

  // Center Jacobian J0 at (0,0,0) for Wilson-Taylor patch-test-exact incompatible modes.
  Mat33 J0{}, J0_inv{};
  Vec3 dN0[8];
  const Real detJ0 = hex8_jacobian(coords, 0.0, 0.0, 0.0, J0, J0_inv, dN0);
  const Vec3 h1_0{J0_inv[0], J0_inv[1], J0_inv[2]};
  const Vec3 h2_0{J0_inv[3], J0_inv[4], J0_inv[5]};
  const Vec3 h3_0{J0_inv[6], J0_inv[7], J0_inv[8]};

  int q = 0;
  for (int k = 0; k < 2; ++k) {
    for (int j = 0; j < 2; ++j) {
      for (int i = 0; i < 2; ++i, ++q) {
        const Real xi = gp[i], eta = gp[j], zeta = gp[k];
        xi_arr[q] = xi; eta_arr[q] = eta; zeta_arr[q] = zeta;

        Mat33 J{}, J_inv{};
        Vec3 dN_dx[8];
        const Real detJ = hex8_jacobian(coords, xi, eta, zeta, J, J_inv, dN_dx);
        const Real wJ = std::abs(detJ);
        kin.wJ[q] = wJ;
        kin.volume += wJ;

        build_linear_B(8, dN_dx, kin.B[q]);

        // 9 incompatible bubble modes: M_1 = 1-xi^2, M_2 = 1-eta^2, M_3 = 1-zeta^2
        // with modified Cartesian gradient (detJ0 / detJ) * J0^{-T} * grad_xi(M_m).
        std::fill(kin.G[q], kin.G[q] + 6 * 9, 0.0);
        if (opts.hex_incompatible_modes) {
          const Real jr = (std::abs(detJ) > 1e-30) ? (detJ0 / detJ) : 1.0;
          const Vec3 dM[3] = {
              h1_0 * (-2.0 * xi * jr),
              h2_0 * (-2.0 * eta * jr),
              h3_0 * (-2.0 * zeta * jr),
          };
          build_linear_B(3, dM, kin.G[q]);
        }
      }
    }
  }

  // B-bar volumetric projection:
  // - If incompatible modes are active, project m^T B onto linear span {1, xi, eta, zeta}.
  //   The 3 incompatible normal modes absorb {xi, eta, zeta}, leaving exact 1 constant
  //   volumetric constraint per hex AND exact Poisson bending contraction for all nu -> 0.5!
  // - If incompatible modes are disabled, project m^T B onto constant span {1} (classic Hughes B-bar).
  if (opts.hex_bbar && kin.volume > 1e-30) {
    if (opts.hex_incompatible_modes) {
      std::vector<Real> M(16, 0.0);
      std::vector<Real> R(4 * 24, 0.0);
      for (int p = 0; p < 8; ++p) {
        const Real psi[4] = {1.0, xi_arr[p], eta_arr[p], zeta_arr[p]};
        const Real wJ = kin.wJ[p];
        for (int a = 0; a < 4; ++a) {
          for (int b = 0; b < 4; ++b) {
            M[a * 4 + b] += wJ * psi[a] * psi[b];
          }
        }
        for (int col = 0; col < 24; ++col) {
          const Real bv = kin.B[p][0 * 24 + col] + kin.B[p][1 * 24 + col] + kin.B[p][2 * 24 + col];
          for (int a = 0; a < 4; ++a) {
            R[a * 24 + col] += wJ * psi[a] * bv;
          }
        }
      }
      solve_small_dense(4, M, 24, R);
      for (int p = 0; p < 8; ++p) {
        const Real psi[4] = {1.0, xi_arr[p], eta_arr[p], zeta_arr[p]};
        for (int col = 0; col < 24; ++col) {
          const Real bv_orig =
              kin.B[p][0 * 24 + col] + kin.B[p][1 * 24 + col] + kin.B[p][2 * 24 + col];
          const Real bv_proj = psi[0] * R[0 * 24 + col] + psi[1] * R[1 * 24 + col] +
                               psi[2] * R[2 * 24 + col] + psi[3] * R[3 * 24 + col];
          const Real corr = (1.0 / 3.0) * (bv_proj - bv_orig);
          kin.B[p][0 * 24 + col] += corr;
          kin.B[p][1 * 24 + col] += corr;
          kin.B[p][2 * 24 + col] += corr;
        }
      }
    } else {
      Real bv_avg[24];
      std::fill(bv_avg, bv_avg + 24, 0.0);
      for (int p = 0; p < 8; ++p) {
        for (int col = 0; col < 24; ++col) {
          bv_avg[col] +=
              kin.wJ[p] * (kin.B[p][0 * 24 + col] + kin.B[p][1 * 24 + col] + kin.B[p][2 * 24 + col]);
        }
      }
      const Real inv_v = 1.0 / kin.volume;
      for (int col = 0; col < 24; ++col) bv_avg[col] *= inv_v;
      for (int p = 0; p < 8; ++p) {
        for (int col = 0; col < 24; ++col) {
          const Real bv_orig =
              kin.B[p][0 * 24 + col] + kin.B[p][1 * 24 + col] + kin.B[p][2 * 24 + col];
          const Real corr = (1.0 / 3.0) * (bv_avg[col] - bv_orig);
          kin.B[p][0 * 24 + col] += corr;
          kin.B[p][1 * 24 + col] += corr;
          kin.B[p][2 * 24 + col] += corr;
        }
      }
    }
  }

  return kin;
}

// Tet4 Cartesian shape derivatives (constant across element) and volume.
inline Real tet4_shape_derivs(const Vec3 coords[4], Vec3 dN_dx[4]) noexcept {
  const Vec3 e1 = coords[1] - coords[0];
  const Vec3 e2 = coords[2] - coords[0];
  const Vec3 e3 = coords[3] - coords[0];
  Mat33 J = {e1.x, e2.x, e3.x, e1.y, e2.y, e3.y, e1.z, e2.z, e3.z};
  Mat33 J_inv{};
  const Real det = inv3x3(J, J_inv);
  dN_dx[1] = {J_inv[0], J_inv[1], J_inv[2]};
  dN_dx[2] = {J_inv[3], J_inv[4], J_inv[5]};
  dN_dx[3] = {J_inv[6], J_inv[7], J_inv[8]};
  dN_dx[0] = -(dN_dx[1] + dN_dx[2] + dN_dx[3]);
  return std::abs(det) / 6.0;
}

// Pyramid5 shape derivatives on (r, s) in [-1, 1]^2, t in [0, 1].
inline Real pyramid5_jacobian(
    const Vec3 coords[5], Real r, Real s, Real t, Vec3 dN_dx[5]) noexcept {
  const Real omt = 1.0 - t;
  const Real dr[5] = {
      -0.25 * (1.0 - s) * omt,
      0.25 * (1.0 - s) * omt,
      0.25 * (1.0 + s) * omt,
      -0.25 * (1.0 + s) * omt,
      0.0,
  };
  const Real ds[5] = {
      -0.25 * (1.0 - r) * omt,
      -0.25 * (1.0 + r) * omt,
      0.25 * (1.0 + r) * omt,
      0.25 * (1.0 - r) * omt,
      0.0,
  };
  const Real dt[5] = {
      -0.25 * (1.0 - r) * (1.0 - s),
      -0.25 * (1.0 + r) * (1.0 - s),
      -0.25 * (1.0 + r) * (1.0 + s),
      -0.25 * (1.0 - r) * (1.0 + s),
      1.0,
  };
  Vec3 g1{0, 0, 0}, g2{0, 0, 0}, g3{0, 0, 0};
  for (int i = 0; i < 5; ++i) {
    g1 += coords[i] * dr[i];
    g2 += coords[i] * ds[i];
    g3 += coords[i] * dt[i];
  }
  Mat33 J = {g1.x, g2.x, g3.x, g1.y, g2.y, g3.y, g1.z, g2.z, g3.z};
  Mat33 J_inv{};
  const Real det = inv3x3(J, J_inv);
  for (int i = 0; i < 5; ++i) {
    dN_dx[i].x = J_inv[0] * dr[i] + J_inv[3] * ds[i] + J_inv[6] * dt[i];
    dN_dx[i].y = J_inv[1] * dr[i] + J_inv[4] * ds[i] + J_inv[7] * dt[i];
    dN_dx[i].z = J_inv[2] * dr[i] + J_inv[5] * ds[i] + J_inv[8] * dt[i];
  }
  return det;
}

// Tet10 (VTK_QUADRATIC_TETRA) shape derivatives at natural coords (xi, eta, zeta).
inline Real tet10_jacobian(
    const Vec3 coords[10], Real xi, Real eta, Real zeta, Vec3 dN_dx[10]) noexcept {
  const Real L0 = 1.0 - xi - eta - zeta;
  const Real L1 = xi;
  const Real L2 = eta;
  const Real L3 = zeta;

  // dN / dL_k, then chain rule d/dxi = d/dL1 - d/dL0, etc.
  const Real dxi[10] = {
      -(4.0 * L0 - 1.0),
      4.0 * L1 - 1.0,
      0.0,
      0.0,
      4.0 * (L0 - L1),
      4.0 * L2,
      -4.0 * L2,
      -4.0 * L3,
      4.0 * L3,
      0.0,
  };
  const Real deta[10] = {
      -(4.0 * L0 - 1.0),
      0.0,
      4.0 * L2 - 1.0,
      0.0,
      -4.0 * L1,
      4.0 * L1,
      4.0 * (L0 - L2),
      -4.0 * L3,
      0.0,
      4.0 * L3,
  };
  const Real dzeta[10] = {
      -(4.0 * L0 - 1.0),
      0.0,
      0.0,
      4.0 * L3 - 1.0,
      -4.0 * L1,
      0.0,
      -4.0 * L2,
      4.0 * (L0 - L3),
      4.0 * L1,
      4.0 * L2,
  };

  Vec3 g1{0, 0, 0}, g2{0, 0, 0}, g3{0, 0, 0};
  for (int i = 0; i < 10; ++i) {
    g1 += coords[i] * dxi[i];
    g2 += coords[i] * deta[i];
    g3 += coords[i] * dzeta[i];
  }
  Mat33 J = {g1.x, g2.x, g3.x, g1.y, g2.y, g3.y, g1.z, g2.z, g3.z};
  Mat33 J_inv{};
  const Real det = inv3x3(J, J_inv);
  for (int i = 0; i < 10; ++i) {
    dN_dx[i].x = J_inv[0] * dxi[i] + J_inv[3] * deta[i] + J_inv[6] * dzeta[i];
    dN_dx[i].y = J_inv[1] * dxi[i] + J_inv[4] * deta[i] + J_inv[7] * dzeta[i];
    dN_dx[i].z = J_inv[2] * dxi[i] + J_inv[5] * deta[i] + J_inv[8] * dzeta[i];
  }
  return det;
}

}  // namespace

// ============================================================================
// Constitutive Tensor & Rotation Utilities
// ============================================================================

Mat66 make_isotropic_stiffness(Real E, Real nu) {
  if (E <= 0.0 || nu <= -1.0 || nu >= 0.5) {
    throw std::invalid_argument("Invalid isotropic elastic constants (E, nu)");
  }
  const Real lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
  const Real mu = E / (2.0 * (1.0 + nu));
  const Real c11 = lam + 2.0 * mu;
  Mat66 C = zero_mat66();
  C[0 * 6 + 0] = c11; C[0 * 6 + 1] = lam; C[0 * 6 + 2] = lam;
  C[1 * 6 + 0] = lam; C[1 * 6 + 1] = c11; C[1 * 6 + 2] = lam;
  C[2 * 6 + 0] = lam; C[2 * 6 + 1] = lam; C[2 * 6 + 2] = c11;
  C[3 * 6 + 3] = mu;
  C[4 * 6 + 4] = mu;
  C[5 * 6 + 5] = mu;
  return C;
}

Mat66 make_isotropic_stiffness_KG(Real K, Real G) {
  const Real lam = K - (2.0 / 3.0) * G;
  const Real c11 = lam + 2.0 * G;
  Mat66 C = zero_mat66();
  C[0 * 6 + 0] = c11; C[0 * 6 + 1] = lam; C[0 * 6 + 2] = lam;
  C[1 * 6 + 0] = lam; C[1 * 6 + 1] = c11; C[1 * 6 + 2] = lam;
  C[2 * 6 + 0] = lam; C[2 * 6 + 1] = lam; C[2 * 6 + 2] = c11;
  C[3 * 6 + 3] = G;
  C[4 * 6 + 4] = G;
  C[5 * 6 + 5] = G;
  return C;
}

Mat66 make_orthotropic_stiffness(
    Real E1,
    Real E2,
    Real E3,
    Real nu12,
    Real nu23,
    Real nu13,
    Real G12,
    Real G23,
    Real G13) {
  const Real nu21 = nu12 * (E2 / E1);
  const Real nu32 = nu23 * (E3 / E2);
  const Real nu31 = nu13 * (E3 / E1);
  const Real delta =
      1.0 - nu12 * nu21 - nu23 * nu32 - nu31 * nu13 - 2.0 * nu21 * nu32 * nu13;
  if (delta <= 0.0) {
    throw std::invalid_argument("Orthotropic elastic constants violate positive definiteness");
  }
  const Real inv_d = 1.0 / delta;
  Mat66 C = zero_mat66();
  C[0 * 6 + 0] = E1 * (1.0 - nu23 * nu32) * inv_d;
  C[1 * 6 + 1] = E2 * (1.0 - nu13 * nu31) * inv_d;
  C[2 * 6 + 2] = E3 * (1.0 - nu12 * nu21) * inv_d;

  C[0 * 6 + 1] = C[1 * 6 + 0] = E1 * (nu21 + nu31 * nu23) * inv_d;
  C[0 * 6 + 2] = C[2 * 6 + 0] = E1 * (nu31 + nu21 * nu32) * inv_d;
  C[1 * 6 + 2] = C[2 * 6 + 1] = E2 * (nu32 + nu12 * nu31) * inv_d;

  C[3 * 6 + 3] = G23;
  C[4 * 6 + 4] = G13;
  C[5 * 6 + 5] = G12;
  return C;
}

Mat66 make_transversely_isotropic_stiffness(
    Real E_L, Real E_T, Real nu_LT, Real nu_TT, Real G_LT) {
  const Real G_TT = E_T / (2.0 * (1.0 + nu_TT));
  return make_orthotropic_stiffness(E_L, E_T, E_T, nu_LT, nu_TT, nu_LT, G_LT, G_TT, G_LT);
}

Mat66 rotate_stiffness(const Mat66& C_local, const Mat33& Q) {
  const Mat66 T = build_stress_transform(Q);
  Mat66 TC = zero_mat66();
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      Real s = 0.0;
      for (int k = 0; k < 6; ++k) s += T[i * 6 + k] * C_local[k * 6 + j];
      TC[i * 6 + j] = s;
    }
  }
  Mat66 C_glob = zero_mat66();
  for (int i = 0; i < 6; ++i) {
    for (int j = i; j < 6; ++j) {
      Real s = 0.0;
      for (int k = 0; k < 6; ++k) s += TC[i * 6 + k] * T[j * 6 + k];
      C_glob[i * 6 + j] = s;
      C_glob[j * 6 + i] = s;
    }
  }
  return C_glob;
}

Vec6 rotate_stress(const Vec6& sig_local, const Mat33& Q) {
  const Mat66 T = build_stress_transform(Q);
  return mat66_vec6(T, sig_local);
}

Vec6 rotate_strain(const Vec6& eps_local, const Mat33& Q) {
  // Transpose of Q rotates global -> local, so T_sigma(Q^T)^T maps local -> global eng strain.
  const Mat33 Qt = {Q[0], Q[3], Q[6], Q[1], Q[4], Q[7], Q[2], Q[5], Q[8]};
  const Mat66 T_inv = build_stress_transform(Qt);
  Vec6 out{};
  for (int i = 0; i < 6; ++i) {
    Real s = 0.0;
    for (int j = 0; j < 6; ++j) s += T_inv[j * 6 + i] * eps_local[j];
    out[i] = s;
  }
  return out;
}

Mat33 rotation_z(Real theta) {
  const Real c = std::cos(theta);
  const Real s = std::sin(theta);
  return {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
}

Mat33 rotation_y(Real theta) {
  const Real c = std::cos(theta);
  const Real s = std::sin(theta);
  return {c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c};
}

// ============================================================================
// Linear Locking-Free Element Evaluators
// ============================================================================

LinearElementResult compute_prism6_linear(
    const Vec3 coords[6],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts) {
  const Prism6Kinematics kin = build_prism6_kinematics(coords, opts);
  const Vec6 rhs_stress = sub6(mat66_vec6(C_eff, eps_0), sigma_0);

  LinearElementResult res;
  res.num_nodes = 6;
  res.num_dofs = 18;
  res.volume = kin.volume;
  res.K.assign(18 * 18, 0.0);
  res.f_load.assign(18, 0.0);

  Real K_ua[18];
  std::fill(K_ua, K_ua + 18, 0.0);
  Real K_aa = 0.0;
  Real f_a = 0.0;

  for (int q = 0; q < 6; ++q) {
    const Real wJ = kin.wJ[q];
    accum_BtCB(18, wJ, kin.B[q], C_eff, res.K.data());
    accum_Btv(18, wJ, kin.B[q], rhs_stress, res.f_load.data());

    if (opts.prism_bbar_eas) {
      const Vec6 CG = mat66_vec6(C_eff, kin.G_eas[q]);
      K_aa += wJ * dot6(kin.G_eas[q], CG);
      f_a += wJ * dot6(kin.G_eas[q], rhs_stress);
      for (int i = 0; i < 18; ++i) {
        Real s = 0.0;
        for (int r = 0; r < 6; ++r) s += kin.B[q][r * 18 + i] * CG[r];
        K_ua[i] += wJ * s;
      }
    }
  }

  // Exact static condensation of the 1-parameter EAS through-thickness stretch mode.
  if (opts.prism_bbar_eas && K_aa > 1e-30) {
    const Real inv_Kaa = 1.0 / K_aa;
    for (int i = 0; i < 18; ++i) {
      res.f_load[i] -= K_ua[i] * inv_Kaa * f_a;
      for (int j = i; j < 18; ++j) {
        const Real sub = K_ua[i] * inv_Kaa * K_ua[j];
        res.K[i * 18 + j] -= sub;
        if (j != i) res.K[j * 18 + i] -= sub;
      }
    }
  }

  return res;
}

LinearElementResult compute_hex8_linear(
    const Vec3 coords[8],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts) {
  const Hex8Kinematics kin = build_hex8_kinematics(coords, opts);
  const Vec6 rhs_stress = sub6(mat66_vec6(C_eff, eps_0), sigma_0);

  LinearElementResult res;
  res.num_nodes = 8;
  res.num_dofs = 24;
  res.volume = kin.volume;
  res.K.assign(24 * 24, 0.0);
  res.f_load.assign(24, 0.0);

  std::vector<Real> K_ua(24 * 9, 0.0);
  std::vector<Real> K_aa(9 * 9, 0.0);
  std::vector<Real> f_a(9, 0.0);

  for (int q = 0; q < 8; ++q) {
    const Real wJ = kin.wJ[q];
    accum_BtCB(24, wJ, kin.B[q], C_eff, res.K.data());
    accum_Btv(24, wJ, kin.B[q], rhs_stress, res.f_load.data());

    if (opts.hex_incompatible_modes) {
      // CG = C * G (6 x 9)
      Real CG[6 * 9];
      for (int r = 0; r < 6; ++r) {
        const int cr = r * 6;
        for (int m = 0; m < 9; ++m) {
          Real s = 0.0;
          for (int k = 0; k < 6; ++k) s += C_eff[cr + k] * kin.G[q][k * 9 + m];
          CG[r * 9 + m] = s * wJ;
        }
      }
      // K_aa += G^T * CG (9 x 9)
      for (int a = 0; a < 9; ++a) {
        for (int b = a; b < 9; ++b) {
          Real s = 0.0;
          for (int r = 0; r < 6; ++r) s += kin.G[q][r * 9 + a] * CG[r * 9 + b];
          K_aa[a * 9 + b] += s;
          if (b != a) K_aa[b * 9 + a] += s;
        }
        Real fs = 0.0;
        for (int r = 0; r < 6; ++r) fs += kin.G[q][r * 9 + a] * rhs_stress[r];
        f_a[a] += wJ * fs;
      }
      // K_ua += B^T * CG (24 x 9)
      for (int i = 0; i < 24; ++i) {
        for (int m = 0; m < 9; ++m) {
          Real s = 0.0;
          for (int r = 0; r < 6; ++r) s += kin.B[q][r * 24 + i] * CG[r * 9 + m];
          K_ua[i * 9 + m] += s;
        }
      }
    }
  }

  // Static condensation of the 9 incompatible modes:
  //   K_cond = K_uu - K_ua * K_aa^{-1} * K_au
  //   f_cond = f_u  - K_ua * K_aa^{-1} * f_a
  if (opts.hex_incompatible_modes) {
    // Solve K_aa * [X_au | x_fa] = [K_au | f_a] (9 x 25 RHS)
    std::vector<Real> rhs(9 * 25, 0.0);
    for (int a = 0; a < 9; ++a) {
      for (int j = 0; j < 24; ++j) rhs[a * 25 + j] = K_ua[j * 9 + a];
      rhs[a * 25 + 24] = f_a[a];
    }
    solve_small_dense(9, K_aa, 25, rhs);
    for (int i = 0; i < 24; ++i) {
      Real df = 0.0;
      for (int a = 0; a < 9; ++a) df += K_ua[i * 9 + a] * rhs[a * 25 + 24];
      res.f_load[i] -= df;
      for (int j = i; j < 24; ++j) {
        Real dk = 0.0;
        for (int a = 0; a < 9; ++a) dk += K_ua[i * 9 + a] * rhs[a * 25 + j];
        res.K[i * 24 + j] -= dk;
        if (j != i) res.K[j * 24 + i] -= dk;
      }
    }
  }

  return res;
}

LinearElementResult compute_tet4_linear(
    const Vec3 coords[4],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    bool deviatoric_only) {
  Vec3 dN[4];
  const Real vol = tet4_shape_derivs(coords, dN);
  Real B[6 * 12];
  build_linear_B(4, dN, B);

  LinearElementResult res;
  res.num_nodes = 4;
  res.num_dofs = 12;
  res.volume = vol;
  res.K.assign(12 * 12, 0.0);
  res.f_load.assign(12, 0.0);

  if (!deviatoric_only) {
    const Vec6 rhs_stress = sub6(mat66_vec6(C_eff, eps_0), sigma_0);
    accum_BtCB(12, vol, B, C_eff, res.K.data());
    accum_Btv(12, vol, B, rhs_stress, res.f_load.data());
  } else {
    // Split C_eff = C_dev + K_eff * (m * m^T) where K_eff = (1/9) m^T C m,
    // keeping deviatoric stiffness + anisotropic vol-dev cross-coupling locally
    // while removing the locking pure volumetric term K_eff * b_v^T * b_v
    // (which is replaced by nodal-averaged F-bar volumetric assembly in WarpageSolver).
    const Real K_eff = (C_eff[0] + C_eff[1] + C_eff[2] +
                        C_eff[6] + C_eff[7] + C_eff[8] +
                        C_eff[12] + C_eff[13] + C_eff[14]) /
                       9.0;
    Mat66 C_mod = C_eff;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        C_mod[i * 6 + j] -= K_eff;
      }
    }
    const Vec6 rhs_stress = sub6(mat66_vec6(C_mod, eps_0), sigma_0);
    accum_BtCB(12, vol, B, C_mod, res.K.data());
    accum_Btv(12, vol, B, rhs_stress, res.f_load.data());
  }

  return res;
}

void compute_tet4_volumetric_gradient(
    const Vec3 coords[4], Real& volume, std::array<Real, 12>& bv_row) {
  Vec3 dN[4];
  volume = tet4_shape_derivs(coords, dN);
  for (int a = 0; a < 4; ++a) {
    bv_row[3 * a + 0] = dN[a].x;
    bv_row[3 * a + 1] = dN[a].y;
    bv_row[3 * a + 2] = dN[a].z;
  }
}

LinearElementResult compute_pyramid5_linear(
    const Vec3 coords[5],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts) {
  static constexpr Real gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
  Real B[8][6 * 15];
  Real wJ[8];
  Real vol = 0.0;

  int q = 0;
  for (int kt = 0; kt < 2; ++kt) {
    const Real t = 0.5 * (1.0 + gp[kt]);
    const Real wt = 0.5;
    for (int ks = 0; ks < 2; ++ks) {
      for (int kr = 0; kr < 2; ++kr, ++q) {
        Vec3 dN[5];
        const Real detJ = pyramid5_jacobian(coords, gp[kr], gp[ks], t, dN);
        wJ[q] = wt * std::abs(detJ);
        vol += wJ[q];
        build_linear_B(5, dN, B[q]);
      }
    }
  }

  if (opts.hex_bbar && vol > 1e-30) {
    Real bv_avg[15];
    std::fill(bv_avg, bv_avg + 15, 0.0);
    for (int p = 0; p < 8; ++p) {
      for (int j = 0; j < 15; ++j) {
        bv_avg[j] += wJ[p] * (B[p][0 * 15 + j] + B[p][1 * 15 + j] + B[p][2 * 15 + j]);
      }
    }
    const Real inv_v = 1.0 / vol;
    for (int j = 0; j < 15; ++j) bv_avg[j] *= inv_v;
    for (int p = 0; p < 8; ++p) {
      for (int j = 0; j < 15; ++j) {
        const Real bv_p = B[p][0 * 15 + j] + B[p][1 * 15 + j] + B[p][2 * 15 + j];
        const Real corr = (1.0 / 3.0) * (bv_avg[j] - bv_p);
        B[p][0 * 15 + j] += corr;
        B[p][1 * 15 + j] += corr;
        B[p][2 * 15 + j] += corr;
      }
    }
  }

  const Vec6 rhs_stress = sub6(mat66_vec6(C_eff, eps_0), sigma_0);
  LinearElementResult res;
  res.num_nodes = 5;
  res.num_dofs = 15;
  res.volume = vol;
  res.K.assign(15 * 15, 0.0);
  res.f_load.assign(15, 0.0);
  for (int p = 0; p < 8; ++p) {
    accum_BtCB(15, wJ[p], B[p], C_eff, res.K.data());
    accum_Btv(15, wJ[p], B[p], rhs_stress, res.f_load.data());
  }
  return res;
}

LinearElementResult compute_tet10_linear(
    const Vec3 coords[10],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    bool use_bbar) {
  static constexpr Real a_q = 0.58541019662496845446;  // (5 + 3*sqrt(5)) / 20
  static constexpr Real b_q = 0.13819660112501051518;  // (5 - sqrt(5)) / 20
  static constexpr Real qpts[4][3] = {
      {b_q, b_q, b_q},
      {a_q, b_q, b_q},
      {b_q, a_q, b_q},
      {b_q, b_q, a_q},
  };
  static constexpr Real qw = 1.0 / 24.0;

  Real B[4][6 * 30];
  Real wJ[4];
  Real vol = 0.0;
  for (int p = 0; p < 4; ++p) {
    Vec3 dN[10];
    const Real detJ = tet10_jacobian(coords, qpts[p][0], qpts[p][1], qpts[p][2], dN);
    wJ[p] = qw * std::abs(detJ);
    vol += wJ[p];
    build_linear_B(10, dN, B[p]);
  }

  if (use_bbar && vol > 1e-30) {
    Real bv_avg[30];
    std::fill(bv_avg, bv_avg + 30, 0.0);
    for (int p = 0; p < 4; ++p) {
      for (int j = 0; j < 30; ++j) {
        bv_avg[j] += wJ[p] * (B[p][0 * 30 + j] + B[p][1 * 30 + j] + B[p][2 * 30 + j]);
      }
    }
    const Real inv_v = 1.0 / vol;
    for (int j = 0; j < 30; ++j) bv_avg[j] *= inv_v;
    for (int p = 0; p < 4; ++p) {
      for (int j = 0; j < 30; ++j) {
        const Real bv_p = B[p][0 * 30 + j] + B[p][1 * 30 + j] + B[p][2 * 30 + j];
        const Real corr = (1.0 / 3.0) * (bv_avg[j] - bv_p);
        B[p][0 * 30 + j] += corr;
        B[p][1 * 30 + j] += corr;
        B[p][2 * 30 + j] += corr;
      }
    }
  }

  const Vec6 rhs_stress = sub6(mat66_vec6(C_eff, eps_0), sigma_0);
  LinearElementResult res;
  res.num_nodes = 10;
  res.num_dofs = 30;
  res.volume = vol;
  res.K.assign(30 * 30, 0.0);
  res.f_load.assign(30, 0.0);
  for (int p = 0; p < 4; ++p) {
    accum_BtCB(30, wJ[p], B[p], C_eff, res.K.data());
    accum_Btv(30, wJ[p], B[p], rhs_stress, res.f_load.data());
  }
  return res;
}

// ============================================================================
// Linear Element Stress/Strain Post-Processing
// ============================================================================

void evaluate_element_stress_linear(
    mesh::CellType type,
    const Vec3* coords,
    const Real* u_elem,
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts,
    Vec6& avg_strain,
    Vec6& avg_stress) {
  avg_strain = zero_vec6();
  avg_stress = zero_vec6();

  if (type == mesh::CellType::Prism) {
    const Prism6Kinematics kin = build_prism6_kinematics(coords, opts);
    const Vec6 rhs_stress = sub6(mat66_vec6(C_eff, eps_0), sigma_0);
    Real alpha_z = 0.0;
    if (opts.prism_bbar_eas) {
      Real K_aa = 0.0;
      Real rhs_a = 0.0;
      for (int q = 0; q < 6; ++q) {
        Vec6 eps_u = zero_vec6();
        for (int r = 0; r < 6; ++r) {
          for (int j = 0; j < 18; ++j) eps_u[r] += kin.B[q][r * 18 + j] * u_elem[j];
        }
        const Vec6 CG = mat66_vec6(C_eff, kin.G_eas[q]);
        K_aa += kin.wJ[q] * dot6(kin.G_eas[q], CG);
        rhs_a += kin.wJ[q] * dot6(kin.G_eas[q], sub6(rhs_stress, mat66_vec6(C_eff, eps_u)));
      }
      if (K_aa > 1e-30) alpha_z = rhs_a / K_aa;
    }
    for (int q = 0; q < 6; ++q) {
      Vec6 eps_q = zero_vec6();
      for (int r = 0; r < 6; ++r) {
        for (int j = 0; j < 18; ++j) eps_q[r] += kin.B[q][r * 18 + j] * u_elem[j];
      }
      if (opts.prism_bbar_eas) eps_q = add6(eps_q, scale6(alpha_z, kin.G_eas[q]));
      const Vec6 sig_q = add6(mat66_vec6(C_eff, sub6(eps_q, eps_0)), sigma_0);
      avg_strain = add6(avg_strain, scale6(kin.wJ[q], eps_q));
      avg_stress = add6(avg_stress, scale6(kin.wJ[q], sig_q));
    }
    if (kin.volume > 1e-30) {
      avg_strain = scale6(1.0 / kin.volume, avg_strain);
      avg_stress = scale6(1.0 / kin.volume, avg_stress);
    }
  } else if (type == mesh::CellType::Hex) {
    const Hex8Kinematics kin = build_hex8_kinematics(coords, opts);
    std::vector<Real> alpha(9, 0.0);
    if (opts.hex_incompatible_modes) {
      const Vec6 rhs_stress = sub6(mat66_vec6(C_eff, eps_0), sigma_0);
      std::vector<Real> K_aa(9 * 9, 0.0);
      std::vector<Real> rhs_a(9, 0.0);
      for (int q = 0; q < 8; ++q) {
        Vec6 eps_u = zero_vec6();
        for (int r = 0; r < 6; ++r) {
          for (int j = 0; j < 24; ++j) eps_u[r] += kin.B[q][r * 24 + j] * u_elem[j];
        }
        const Vec6 s_rem = sub6(rhs_stress, mat66_vec6(C_eff, eps_u));
        Real CG[6 * 9];
        for (int r = 0; r < 6; ++r) {
          for (int m = 0; m < 9; ++m) {
            Real s = 0.0;
            for (int k = 0; k < 6; ++k) s += C_eff[r * 6 + k] * kin.G[q][k * 9 + m];
            CG[r * 9 + m] = s * kin.wJ[q];
          }
        }
        for (int a = 0; a < 9; ++a) {
          for (int b = a; b < 9; ++b) {
            Real s = 0.0;
            for (int r = 0; r < 6; ++r) s += kin.G[q][r * 9 + a] * CG[r * 9 + b];
            K_aa[a * 9 + b] += s;
            if (b != a) K_aa[b * 9 + a] += s;
          }
          Real fs = 0.0;
          for (int r = 0; r < 6; ++r) fs += kin.G[q][r * 9 + a] * s_rem[r];
          rhs_a[a] += kin.wJ[q] * fs;
        }
      }
      solve_small_dense(9, K_aa, 1, rhs_a);
      alpha = std::move(rhs_a);
    }
    for (int q = 0; q < 8; ++q) {
      Vec6 eps_q = zero_vec6();
      for (int r = 0; r < 6; ++r) {
        for (int j = 0; j < 24; ++j) eps_q[r] += kin.B[q][r * 24 + j] * u_elem[j];
        if (opts.hex_incompatible_modes) {
          for (int m = 0; m < 9; ++m) eps_q[r] += kin.G[q][r * 9 + m] * alpha[m];
        }
      }
      const Vec6 sig_q = add6(mat66_vec6(C_eff, sub6(eps_q, eps_0)), sigma_0);
      avg_strain = add6(avg_strain, scale6(kin.wJ[q], eps_q));
      avg_stress = add6(avg_stress, scale6(kin.wJ[q], sig_q));
    }
    if (kin.volume > 1e-30) {
      avg_strain = scale6(1.0 / kin.volume, avg_strain);
      avg_stress = scale6(1.0 / kin.volume, avg_stress);
    }
  } else if (type == mesh::CellType::Tet) {
    Vec3 dN[4];
    tet4_shape_derivs(coords, dN);
    Real B[6 * 12];
    build_linear_B(4, dN, B);
    for (int r = 0; r < 6; ++r) {
      for (int j = 0; j < 12; ++j) avg_strain[r] += B[r * 12 + j] * u_elem[j];
    }
    avg_stress = add6(mat66_vec6(C_eff, sub6(avg_strain, eps_0)), sigma_0);
  } else if (type == mesh::CellType::Pyramid) {
    static constexpr Real gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    Real vol = 0.0;
    for (int kt = 0; kt < 2; ++kt) {
      const Real t = 0.5 * (1.0 + gp[kt]);
      for (int ks = 0; ks < 2; ++ks) {
        for (int kr = 0; kr < 2; ++kr) {
          Vec3 dN[5];
          const Real detJ = pyramid5_jacobian(coords, gp[kr], gp[ks], t, dN);
          const Real wJ = 0.5 * std::abs(detJ);
          vol += wJ;
          Real B[6 * 15];
          build_linear_B(5, dN, B);
          Vec6 eps_q = zero_vec6();
          for (int r = 0; r < 6; ++r) {
            for (int j = 0; j < 15; ++j) eps_q[r] += B[r * 15 + j] * u_elem[j];
          }
          avg_strain = add6(avg_strain, scale6(wJ, eps_q));
        }
      }
    }
    if (vol > 1e-30) avg_strain = scale6(1.0 / vol, avg_strain);
    avg_stress = add6(mat66_vec6(C_eff, sub6(avg_strain, eps_0)), sigma_0);
  }
}

void evaluate_tet10_stress_linear(
    const Vec3 coords[10],
    const Real u_elem[30],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    bool /*use_bbar*/,
    Vec6& avg_strain,
    Vec6& avg_stress) {
  static constexpr Real a_q = 0.58541019662496845446;
  static constexpr Real b_q = 0.13819660112501051518;
  static constexpr Real qpts[4][3] = {
      {b_q, b_q, b_q}, {a_q, b_q, b_q}, {b_q, a_q, b_q}, {b_q, b_q, a_q}};
  avg_strain = zero_vec6();
  Real vol = 0.0;
  for (int p = 0; p < 4; ++p) {
    Vec3 dN[10];
    const Real detJ = tet10_jacobian(coords, qpts[p][0], qpts[p][1], qpts[p][2], dN);
    const Real wJ = (1.0 / 24.0) * std::abs(detJ);
    vol += wJ;
    Real B[6 * 30];
    build_linear_B(10, dN, B);
    Vec6 eps_q = zero_vec6();
    for (int r = 0; r < 6; ++r) {
      for (int j = 0; j < 30; ++j) eps_q[r] += B[r * 30 + j] * u_elem[j];
    }
    avg_strain = add6(avg_strain, scale6(wJ, eps_q));
  }
  if (vol > 1e-30) avg_strain = scale6(1.0 / vol, avg_strain);
  avg_stress = add6(mat66_vec6(C_eff, sub6(avg_strain, eps_0)), sigma_0);
}

// ============================================================================
// Total Lagrangian Geometric Nonlinear Evaluators (f_int, K_M, K_G)
// ============================================================================

namespace {

// Nonlinear covariant transverse shear value, first variation (1x18), and shape derivs
// at point (xi, eta, zeta) for a 6-node Prism.
struct Prism6NLShearPoint {
  Real g13{0.0};
  Real g23{0.0};
  Real dg13[18];
  Real dg23[18];
  Real dxi[6];
  Real deta[6];
  Real dzeta[6];
};

Prism6NLShearPoint eval_prism6_nl_shear(
    const Vec3 coords[6], const Real u_elem[18], Real xi, Real eta, Real zeta) noexcept {
  Prism6NLShearPoint pt{};
  prism6_shape_derivs(xi, eta, zeta, pt.dxi, pt.deta, pt.dzeta);
  Vec3 g1{0, 0, 0}, g2{0, 0, 0}, g3{0, 0, 0};
  Vec3 G1{0, 0, 0}, G2{0, 0, 0}, G3{0, 0, 0};
  for (int i = 0; i < 6; ++i) {
    const Vec3 ui{u_elem[3 * i + 0], u_elem[3 * i + 1], u_elem[3 * i + 2]};
    const Vec3 xi_def = coords[i] + ui;
    g1 += coords[i] * pt.dxi[i];
    g2 += coords[i] * pt.deta[i];
    g3 += coords[i] * pt.dzeta[i];
    G1 += xi_def * pt.dxi[i];
    G2 += xi_def * pt.deta[i];
    G3 += xi_def * pt.dzeta[i];
  }
  pt.g13 = dot(G1, G3) - dot(g1, g3);
  pt.g23 = dot(G2, G3) - dot(g2, g3);
  for (int i = 0; i < 6; ++i) {
    const Vec3 v13 = G1 * pt.dzeta[i] + G3 * pt.dxi[i];
    const Vec3 v23 = G2 * pt.dzeta[i] + G3 * pt.deta[i];
    pt.dg13[3 * i + 0] = v13.x; pt.dg13[3 * i + 1] = v13.y; pt.dg13[3 * i + 2] = v13.z;
    pt.dg23[3 * i + 0] = v23.x; pt.dg23[3 * i + 1] = v23.y; pt.dg23[3 * i + 2] = v23.z;
  }
  return pt;
}

// Add scalar * (d_alpha_i * d_beta_j + d_beta_i * d_alpha_j) * I_3 to 18x18 K_G.
inline void accum_nl_cov_hessian(
    Real coef, const Real da[6], const Real db[6], Real K_G[18 * 18]) noexcept {
  if (coef == 0.0) return;
  for (int i = 0; i < 6; ++i) {
    for (int j = i; j < 6; ++j) {
      const Real val = coef * (da[i] * db[j] + db[i] * da[j]);
      for (int d = 0; d < 3; ++d) {
        const int r = 3 * i + d;
        const int c = 3 * j + d;
        K_G[r * 18 + c] += val;
        if (j != i) K_G[c * 18 + r] += val;
      }
    }
  }
}

}  // namespace

NonlinearElementResult compute_prism6_nonlinear(
    const Vec3 coords[6],
    const Real u_elem[18],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts) {
  static constexpr Real tri_xi[3] = {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0};
  static constexpr Real tri_eta[3] = {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0};
  static constexpr Real tri_w = 1.0 / 6.0;
  static constexpr Real gp_zeta[2] = {-0.57735026918962576451, 0.57735026918962576451};

  NonlinearElementResult res;
  res.num_nodes = 6;
  res.num_dofs = 18;
  res.f_int.assign(18, 0.0);
  res.K_M.assign(18 * 18, 0.0);
  res.K_G.assign(18 * 18, 0.0);

  // Center Jacobian J0 for 1-mode EAS thickness stretch.
  Mat33 J0{}, J0_inv{};
  Vec3 dN0[6];
  Real dxi0[6], deta0[6], dzeta0[6];
  const Real detJ0 =
      prism6_jacobian(coords, 1.0 / 3.0, 1.0 / 3.0, 0.0, J0, J0_inv, dN0, dxi0, deta0, dzeta0);
  const Vec3 h3_0{J0_inv[6], J0_inv[7], J0_inv[8]};
  const Vec6 g3_voigt = sym_outer_voigt_eng(h3_0, h3_0);

  // Pass 1: Evaluate frame-indifferent Green-Lagrange strain E_q (with nonlinear MITC3 ANS)
  // and consistent B_TL_q at all 6 Gauss points, then solve scalar EAS alpha_z analytically.
  Vec6 E_base[6];
  Real B_tl[6][6 * 18];
  Vec6 G_eas[6];
  Vec3 dN_store[6][6];
  Real wJ_store[6];
  Vec6 t13_store[6], t23_store[6];
  Prism6NLShearPoint M1_s[2], M2_s[2], M3_s[2], Q_s[6];

  for (int iz = 0; iz < 2; ++iz) {
    const Real zeta = gp_zeta[iz];
    if (opts.prism_ans_shear) {
      M1_s[iz] = eval_prism6_nl_shear(coords, u_elem, 0.5, 0.0, zeta);
      M2_s[iz] = eval_prism6_nl_shear(coords, u_elem, 0.0, 0.5, zeta);
      M3_s[iz] = eval_prism6_nl_shear(coords, u_elem, 0.5, 0.5, zeta);
    }
    for (int it = 0; it < 3; ++it) {
      const int q = iz * 3 + it;
      const Real xi = tri_xi[it], eta = tri_eta[it];
      Mat33 J{}, J_inv{};
      Real dxi[6], deta[6], dzeta[6];
      const Real detJ =
          prism6_jacobian(coords, xi, eta, zeta, J, J_inv, dN_store[q], dxi, deta, dzeta);
      const Real wJ = tri_w * std::abs(detJ);
      wJ_store[q] = wJ;
      res.volume += wJ;

      Mat33 F{};
      compute_F_and_E(6, dN_store[q], u_elem, F, E_base[q]);
      build_tl_B(6, dN_store[q], F, B_tl[q]);

      if (opts.prism_ans_shear) {
        Q_s[q] = eval_prism6_nl_shear(coords, u_elem, xi, eta, zeta);
        const Vec3 h1{J_inv[0], J_inv[1], J_inv[2]};
        const Vec3 h2{J_inv[3], J_inv[4], J_inv[5]};
        const Vec3 h3{J_inv[6], J_inv[7], J_inv[8]};
        t13_store[q] = sym_outer_voigt_eng(h1, h3);
        t23_store[q] = sym_outer_voigt_eng(h2, h3);

        const Real a_v = M1_s[iz].g13;
        const Real b_v = M2_s[iz].g23;
        const Real c_v = M3_s[iz].g23 - M3_s[iz].g13;
        const Real d_v = b_v - a_v - c_v;
        const Real dg13 = (a_v + eta * d_v) - Q_s[q].g13;
        const Real dg23 = (b_v - xi * d_v) - Q_s[q].g23;

        E_base[q] = add6(E_base[q], add6(scale6(dg13, t13_store[q]), scale6(dg23, t23_store[q])));

        for (int j = 0; j < 18; ++j) {
          const Real aj = M1_s[iz].dg13[j];
          const Real bj = M2_s[iz].dg23[j];
          const Real cj = M3_s[iz].dg23[j] - M3_s[iz].dg13[j];
          const Real dj = bj - aj - cj;
          const Real db13 = (aj + eta * dj) - Q_s[q].dg13[j];
          const Real db23 = (bj - xi * dj) - Q_s[q].dg23[j];
          for (int r = 0; r < 6; ++r) {
            B_tl[q][r * 18 + j] += t13_store[q][r] * db13 + t23_store[q][r] * db23;
          }
        }
      }

      if (opts.prism_bbar_eas) {
        const Real jr = (std::abs(detJ) > 1e-30) ? (detJ0 / detJ) : 1.0;
        G_eas[q] = scale6(jr * zeta, g3_voigt);
      } else {
        G_eas[q] = zero_vec6();
      }
    }
  }

  // Exact analytical solve for scalar EAS parameter alpha_z (linear in S!).
  Real alpha_z = 0.0;
  Real K_aa = 0.0;
  if (opts.prism_bbar_eas) {
    Real rhs_a = 0.0;
    for (int q = 0; q < 6; ++q) {
      const Vec6 CG = mat66_vec6(C_eff, G_eas[q]);
      const Vec6 S_base = add6(mat66_vec6(C_eff, sub6(E_base[q], eps_0)), sigma_0);
      K_aa += wJ_store[q] * dot6(G_eas[q], CG);
      rhs_a -= wJ_store[q] * dot6(G_eas[q], S_base);
    }
    if (K_aa > 1e-30) alpha_z = rhs_a / K_aa;
  }

  // Pass 2: Assemble f_int, K_M, K_G (including exact ANS geometric Hessian) and condense EAS.
  Real K_ua[18];
  std::fill(K_ua, K_ua + 18, 0.0);

  for (int iz = 0; iz < 2; ++iz) {
    for (int it = 0; it < 3; ++it) {
      const int q = iz * 3 + it;
      const Real xi = tri_xi[it], eta = tri_eta[it];
      const Real wJ = wJ_store[q];
      const Vec6 E_q = opts.prism_bbar_eas ? add6(E_base[q], scale6(alpha_z, G_eas[q])) : E_base[q];
      const Vec6 S_q = add6(mat66_vec6(C_eff, sub6(E_q, eps_0)), sigma_0);

      res.avg_strain = add6(res.avg_strain, scale6(wJ, E_q));
      res.avg_stress = add6(res.avg_stress, scale6(wJ, S_q));

      accum_Btv(18, wJ, B_tl[q], S_q, res.f_int.data());
      accum_BtCB(18, wJ, B_tl[q], C_eff, res.K_M.data());
      accum_KG(6, wJ, dN_store[q], S_q, res.K_G.data());

      // Exact second-variation geometric stiffness correction for nonlinear MITC3 ANS shear.
      if (opts.prism_ans_shear) {
        const Real s13 = wJ * dot6(S_q, t13_store[q]);
        const Real s23 = wJ * dot6(S_q, t23_store[q]);
        // Coeffs of a (M1 g13), b (M2 g23), c (M3 g23 - M3 g13), and -Q_s:
        // dg13 = (1 - eta)*a + eta*b - eta*c - Q.g13
        // dg23 = xi*a + (1 - xi)*b + xi*c - Q.g23
        const Real c_a = s13 * (1.0 - eta) + s23 * xi;
        const Real c_b = s13 * eta + s23 * (1.0 - xi);
        const Real c_c = -s13 * eta + s23 * xi;
        accum_nl_cov_hessian(c_a, M1_s[iz].dxi, M1_s[iz].dzeta, res.K_G.data());
        accum_nl_cov_hessian(c_b, M2_s[iz].deta, M2_s[iz].dzeta, res.K_G.data());
        accum_nl_cov_hessian(c_c, M3_s[iz].deta, M3_s[iz].dzeta, res.K_G.data());
        accum_nl_cov_hessian(-c_c, M3_s[iz].dxi, M3_s[iz].dzeta, res.K_G.data());
        accum_nl_cov_hessian(-s13, Q_s[q].dxi, Q_s[q].dzeta, res.K_G.data());
        accum_nl_cov_hessian(-s23, Q_s[q].deta, Q_s[q].dzeta, res.K_G.data());
      }

      if (opts.prism_bbar_eas) {
        const Vec6 CG = mat66_vec6(C_eff, G_eas[q]);
        for (int i = 0; i < 18; ++i) {
          Real s = 0.0;
          for (int r = 0; r < 6; ++r) s += B_tl[q][r * 18 + i] * CG[r];
          K_ua[i] += wJ * s;
        }
      }
    }
  }

  if (opts.prism_bbar_eas && K_aa > 1e-30) {
    const Real inv_Kaa = 1.0 / K_aa;
    for (int i = 0; i < 18; ++i) {
      for (int j = i; j < 18; ++j) {
        const Real sub = K_ua[i] * inv_Kaa * K_ua[j];
        res.K_M[i * 18 + j] -= sub;
        if (j != i) res.K_M[j * 18 + i] -= sub;
      }
    }
  }

  if (res.volume > 1e-30) {
    res.avg_strain = scale6(1.0 / res.volume, res.avg_strain);
    res.avg_stress = scale6(1.0 / res.volume, res.avg_stress);
  }
  return res;
}

NonlinearElementResult compute_hex8_nonlinear(
    const Vec3 coords[8],
    const Real u_elem[24],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0,
    const ElementOptions& opts) {
  static constexpr Real gp[2] = {-0.57735026918962576451, 0.57735026918962576451};

  NonlinearElementResult res;
  res.num_nodes = 8;
  res.num_dofs = 24;
  res.f_int.assign(24, 0.0);
  res.K_M.assign(24 * 24, 0.0);
  res.K_G.assign(24 * 24, 0.0);

  Mat33 J0{}, J0_inv{};
  Vec3 dN0[8];
  const Real detJ0 = hex8_jacobian(coords, 0.0, 0.0, 0.0, J0, J0_inv, dN0);
  const Vec3 h1_0{J0_inv[0], J0_inv[1], J0_inv[2]};
  const Vec3 h2_0{J0_inv[3], J0_inv[4], J0_inv[5]};
  const Vec3 h3_0{J0_inv[6], J0_inv[7], J0_inv[8]};

  Vec6 E_base[8];
  Real B_tl[8][6 * 24];
  Real G[8][6 * 9];
  Vec3 dN_store[8][8];
  Real wJ_store[8];

  int q = 0;
  for (int k = 0; k < 2; ++k) {
    for (int j = 0; j < 2; ++j) {
      for (int i = 0; i < 2; ++i, ++q) {
        const Real xi = gp[i], eta = gp[j], zeta = gp[k];
        Mat33 J{}, J_inv{};
        const Real detJ = hex8_jacobian(coords, xi, eta, zeta, J, J_inv, dN_store[q]);
        wJ_store[q] = std::abs(detJ);
        res.volume += wJ_store[q];

        Mat33 F{};
        compute_F_and_E(8, dN_store[q], u_elem, F, E_base[q]);
        build_tl_B(8, dN_store[q], F, B_tl[q]);

        std::fill(G[q], G[q] + 6 * 9, 0.0);
        if (opts.hex_incompatible_modes) {
          const Real jr = (std::abs(detJ) > 1e-30) ? (detJ0 / detJ) : 1.0;
          const Vec3 dM[3] = {
              h1_0 * (-2.0 * xi * jr),
              h2_0 * (-2.0 * eta * jr),
              h3_0 * (-2.0 * zeta * jr),
          };
          build_linear_B(3, dM, G[q]);
        }
      }
    }
  }

  // Exact analytical solve for 9 Lagrangian EAS parameters alpha:
  //   K_aa * alpha = -int G^T * S_base dOmega  (strictly objective, zero local iterations!).
  std::vector<Real> alpha(9, 0.0);
  std::vector<Real> K_aa(9 * 9, 0.0);
  if (opts.hex_incompatible_modes) {
    std::vector<Real> rhs_a(9, 0.0);
    for (int p = 0; p < 8; ++p) {
      const Vec6 S_base = add6(mat66_vec6(C_eff, sub6(E_base[p], eps_0)), sigma_0);
      Real CG[6 * 9];
      for (int r = 0; r < 6; ++r) {
        for (int m = 0; m < 9; ++m) {
          Real s = 0.0;
          for (int k = 0; k < 6; ++k) s += C_eff[r * 6 + k] * G[p][k * 9 + m];
          CG[r * 9 + m] = s * wJ_store[p];
        }
      }
      for (int a = 0; a < 9; ++a) {
        for (int b = a; b < 9; ++b) {
          Real s = 0.0;
          for (int r = 0; r < 6; ++r) s += G[p][r * 9 + a] * CG[r * 9 + b];
          K_aa[a * 9 + b] += s;
          if (b != a) K_aa[b * 9 + a] += s;
        }
        Real fs = 0.0;
        for (int r = 0; r < 6; ++r) fs += G[p][r * 9 + a] * S_base[r];
        rhs_a[a] -= wJ_store[p] * fs;
      }
    }
    std::vector<Real> K_aa_copy = K_aa;
    solve_small_dense(9, K_aa_copy, 1, rhs_a);
    alpha = std::move(rhs_a);
  }

  std::vector<Real> K_ua(24 * 9, 0.0);
  for (int p = 0; p < 8; ++p) {
    const Real wJ = wJ_store[p];
    Vec6 E_p = E_base[p];
    if (opts.hex_incompatible_modes) {
      for (int r = 0; r < 6; ++r) {
        for (int m = 0; m < 9; ++m) E_p[r] += G[p][r * 9 + m] * alpha[m];
      }
    }
    const Vec6 S_p = add6(mat66_vec6(C_eff, sub6(E_p, eps_0)), sigma_0);

    res.avg_strain = add6(res.avg_strain, scale6(wJ, E_p));
    res.avg_stress = add6(res.avg_stress, scale6(wJ, S_p));

    accum_Btv(24, wJ, B_tl[p], S_p, res.f_int.data());
    accum_BtCB(24, wJ, B_tl[p], C_eff, res.K_M.data());
    accum_KG(8, wJ, dN_store[p], S_p, res.K_G.data());

    if (opts.hex_incompatible_modes) {
      Real CG[6 * 9];
      for (int r = 0; r < 6; ++r) {
        for (int m = 0; m < 9; ++m) {
          Real s = 0.0;
          for (int k = 0; k < 6; ++k) s += C_eff[r * 6 + k] * G[p][k * 9 + m];
          CG[r * 9 + m] = s * wJ;
        }
      }
      for (int i = 0; i < 24; ++i) {
        for (int m = 0; m < 9; ++m) {
          Real s = 0.0;
          for (int r = 0; r < 6; ++r) s += B_tl[p][r * 24 + i] * CG[r * 9 + m];
          K_ua[i * 9 + m] += s;
        }
      }
    }
  }

  // Exact tangent condensation of incompatible modes: K_M -= K_ua * K_aa^{-1} * K_au.
  if (opts.hex_incompatible_modes) {
    std::vector<Real> rhs(9 * 24, 0.0);
    for (int a = 0; a < 9; ++a) {
      for (int j = 0; j < 24; ++j) rhs[a * 24 + j] = K_ua[j * 9 + a];
    }
    solve_small_dense(9, K_aa, 24, rhs);
    for (int i = 0; i < 24; ++i) {
      for (int j = i; j < 24; ++j) {
        Real dk = 0.0;
        for (int a = 0; a < 9; ++a) dk += K_ua[i * 9 + a] * rhs[a * 24 + j];
        res.K_M[i * 24 + j] -= dk;
        if (j != i) res.K_M[j * 24 + i] -= dk;
      }
    }
  }

  if (res.volume > 1e-30) {
    res.avg_strain = scale6(1.0 / res.volume, res.avg_strain);
    res.avg_stress = scale6(1.0 / res.volume, res.avg_stress);
  }
  return res;
}

NonlinearElementResult compute_tet4_nonlinear(
    const Vec3 coords[4],
    const Real u_elem[12],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0) {
  Vec3 dN[4];
  const Real vol = tet4_shape_derivs(coords, dN);
  Mat33 F{};
  Vec6 E{};
  compute_F_and_E(4, dN, u_elem, F, E);
  const Vec6 S = add6(mat66_vec6(C_eff, sub6(E, eps_0)), sigma_0);

  Real B_tl[6 * 12];
  build_tl_B(4, dN, F, B_tl);

  NonlinearElementResult res;
  res.num_nodes = 4;
  res.num_dofs = 12;
  res.volume = vol;
  res.f_int.assign(12, 0.0);
  res.K_M.assign(12 * 12, 0.0);
  res.K_G.assign(12 * 12, 0.0);
  res.avg_strain = E;
  res.avg_stress = S;

  accum_Btv(12, vol, B_tl, S, res.f_int.data());
  accum_BtCB(12, vol, B_tl, C_eff, res.K_M.data());
  accum_KG(4, vol, dN, S, res.K_G.data());
  return res;
}

NonlinearElementResult compute_pyramid5_nonlinear(
    const Vec3 coords[5],
    const Real u_elem[15],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0) {
  static constexpr Real gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
  NonlinearElementResult res;
  res.num_nodes = 5;
  res.num_dofs = 15;
  res.f_int.assign(15, 0.0);
  res.K_M.assign(15 * 15, 0.0);
  res.K_G.assign(15 * 15, 0.0);

  for (int kt = 0; kt < 2; ++kt) {
    const Real t = 0.5 * (1.0 + gp[kt]);
    for (int ks = 0; ks < 2; ++ks) {
      for (int kr = 0; kr < 2; ++kr) {
        Vec3 dN[5];
        const Real detJ = pyramid5_jacobian(coords, gp[kr], gp[ks], t, dN);
        const Real wJ = 0.5 * std::abs(detJ);
        res.volume += wJ;

        Mat33 F{};
        Vec6 E{};
        compute_F_and_E(5, dN, u_elem, F, E);
        const Vec6 S = add6(mat66_vec6(C_eff, sub6(E, eps_0)), sigma_0);
        Real B_tl[6 * 15];
        build_tl_B(5, dN, F, B_tl);

        res.avg_strain = add6(res.avg_strain, scale6(wJ, E));
        res.avg_stress = add6(res.avg_stress, scale6(wJ, S));
        accum_Btv(15, wJ, B_tl, S, res.f_int.data());
        accum_BtCB(15, wJ, B_tl, C_eff, res.K_M.data());
        accum_KG(5, wJ, dN, S, res.K_G.data());
      }
    }
  }
  if (res.volume > 1e-30) {
    res.avg_strain = scale6(1.0 / res.volume, res.avg_strain);
    res.avg_stress = scale6(1.0 / res.volume, res.avg_stress);
  }
  return res;
}

NonlinearElementResult compute_tet10_nonlinear(
    const Vec3 coords[10],
    const Real u_elem[30],
    const Mat66& C_eff,
    const Vec6& eps_0,
    const Vec6& sigma_0) {
  static constexpr Real a_q = 0.58541019662496845446;
  static constexpr Real b_q = 0.13819660112501051518;
  static constexpr Real qpts[4][3] = {
      {b_q, b_q, b_q}, {a_q, b_q, b_q}, {b_q, a_q, b_q}, {b_q, b_q, a_q}};

  NonlinearElementResult res;
  res.num_nodes = 10;
  res.num_dofs = 30;
  res.f_int.assign(30, 0.0);
  res.K_M.assign(30 * 30, 0.0);
  res.K_G.assign(30 * 30, 0.0);

  for (int p = 0; p < 4; ++p) {
    Vec3 dN[10];
    const Real detJ = tet10_jacobian(coords, qpts[p][0], qpts[p][1], qpts[p][2], dN);
    const Real wJ = (1.0 / 24.0) * std::abs(detJ);
    res.volume += wJ;

    Mat33 F{};
    Vec6 E{};
    compute_F_and_E(10, dN, u_elem, F, E);
    const Vec6 S = add6(mat66_vec6(C_eff, sub6(E, eps_0)), sigma_0);
    Real B_tl[6 * 30];
    build_tl_B(10, dN, F, B_tl);

    res.avg_strain = add6(res.avg_strain, scale6(wJ, E));
    res.avg_stress = add6(res.avg_stress, scale6(wJ, S));
    accum_Btv(30, wJ, B_tl, S, res.f_int.data());
    accum_BtCB(30, wJ, B_tl, C_eff, res.K_M.data());
    accum_KG(10, wJ, dN, S, res.K_G.data());
  }
  if (res.volume > 1e-30) {
    res.avg_strain = scale6(1.0 / res.volume, res.avg_strain);
    res.avg_stress = scale6(1.0 / res.volume, res.avg_stress);
  }
  return res;
}

// ============================================================================
// Linearized Geometric Stiffness K_G for Eigenvalue Buckling
// ============================================================================

void compute_element_geometric_stiffness(
    mesh::CellType type,
    const Vec3* coords,
    const Vec6& sigma_ref,
    std::vector<Real>& K_G) {
  if (type == mesh::CellType::Prism) {
    static constexpr Real tri_xi[3] = {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0};
    static constexpr Real tri_eta[3] = {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0};
    static constexpr Real gp_zeta[2] = {-0.57735026918962576451, 0.57735026918962576451};
    K_G.assign(18 * 18, 0.0);
    for (int iz = 0; iz < 2; ++iz) {
      for (int it = 0; it < 3; ++it) {
        Mat33 J{}, J_inv{};
        Vec3 dN[6];
        Real dxi[6], deta[6], dzeta[6];
        const Real detJ = prism6_jacobian(
            coords, tri_xi[it], tri_eta[it], gp_zeta[iz], J, J_inv, dN, dxi, deta, dzeta);
        accum_KG(6, (1.0 / 6.0) * std::abs(detJ), dN, sigma_ref, K_G.data());
      }
    }
  } else if (type == mesh::CellType::Hex) {
    static constexpr Real gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    K_G.assign(24 * 24, 0.0);
    for (int k = 0; k < 2; ++k) {
      for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
          Mat33 J{}, J_inv{};
          Vec3 dN[8];
          const Real detJ = hex8_jacobian(coords, gp[i], gp[j], gp[k], J, J_inv, dN);
          accum_KG(8, std::abs(detJ), dN, sigma_ref, K_G.data());
        }
      }
    }
  } else if (type == mesh::CellType::Tet) {
    Vec3 dN[4];
    const Real vol = tet4_shape_derivs(coords, dN);
    K_G.assign(12 * 12, 0.0);
    accum_KG(4, vol, dN, sigma_ref, K_G.data());
  } else if (type == mesh::CellType::Pyramid) {
    static constexpr Real gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    K_G.assign(15 * 15, 0.0);
    for (int kt = 0; kt < 2; ++kt) {
      const Real t = 0.5 * (1.0 + gp[kt]);
      for (int ks = 0; ks < 2; ++ks) {
        for (int kr = 0; kr < 2; ++kr) {
          Vec3 dN[5];
          const Real detJ = pyramid5_jacobian(coords, gp[kr], gp[ks], t, dN);
          accum_KG(5, 0.5 * std::abs(detJ), dN, sigma_ref, K_G.data());
        }
      }
    }
  }
}

void compute_tet10_geometric_stiffness(
    const Vec3 coords[10], const Vec6& sigma_ref, std::vector<Real>& K_G) {
  static constexpr Real a_q = 0.58541019662496845446;
  static constexpr Real b_q = 0.13819660112501051518;
  static constexpr Real qpts[4][3] = {
      {b_q, b_q, b_q}, {a_q, b_q, b_q}, {b_q, a_q, b_q}, {b_q, b_q, a_q}};
  K_G.assign(30 * 30, 0.0);
  for (int p = 0; p < 4; ++p) {
    Vec3 dN[10];
    const Real detJ = tet10_jacobian(coords, qpts[p][0], qpts[p][1], qpts[p][2], dN);
    accum_KG(10, (1.0 / 24.0) * std::abs(detJ), dN, sigma_ref, K_G.data());
  }
}

// ============================================================================
// Automatic P1 -> P2 (10-Node Quadratic Tet) Mesh Upgrade Helper
// ============================================================================

int32_t QuadraticTetMesh::patch_id(const std::string& name) const {
  for (size_t i = 0; i < patch_names.size(); ++i) {
    if (patch_names[i] == name) return static_cast<int32_t>(i);
  }
  return -1;
}

QuadraticTetMesh upgrade_tet_mesh_to_p2(const mesh::HybridMesh& p1_mesh) {
  QuadraticTetMesh p2;
  p2.num_corner_nodes = p1_mesh.num_nodes();
  p2.num_cells = p1_mesh.num_cells();
  p2.node_x = p1_mesh.host_node_x();
  p2.node_y = p1_mesh.host_node_y();
  p2.node_z = p1_mesh.host_node_z();
  p2.cell_nodes.resize(static_cast<size_t>(p2.num_cells) * 10);

  const auto& ctypes = p1_mesh.host_cell_types();
  const auto& coff = p1_mesh.host_cell_node_offsets();
  const auto& cnodes = p1_mesh.host_cell_nodes();

  // Map undirected edge (min_v, max_v) -> mid-node ID.
  std::unordered_map<uint64_t, Index> edge_mid;
  edge_mid.reserve(static_cast<size_t>(p2.num_cells) * 3);

  auto edge_key = [](Index a, Index b) -> uint64_t {
    const uint32_t u = static_cast<uint32_t>(std::min(a, b));
    const uint32_t v = static_cast<uint32_t>(std::max(a, b));
    return (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
  };

  auto get_or_create_mid = [&](Index a, Index b) -> Index {
    const uint64_t key = edge_key(a, b);
    auto it = edge_mid.find(key);
    if (it != edge_mid.end()) return it->second;
    const Index mid_id = static_cast<Index>(p2.node_x.size());
    p2.node_x.push_back(0.5 * (p2.node_x[a] + p2.node_x[b]));
    p2.node_y.push_back(0.5 * (p2.node_y[a] + p2.node_y[b]));
    p2.node_z.push_back(0.5 * (p2.node_z[a] + p2.node_z[b]));
    edge_mid.emplace(key, mid_id);
    return mid_id;
  };

  // VTK_QUADRATIC_TETRA edge ordering: (0,1), (1,2), (2,0), (0,3), (1,3), (2,3)
  static constexpr int tet_edges[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};

  for (Index c = 0; c < p2.num_cells; ++c) {
    if (static_cast<mesh::CellType>(ctypes[c]) != mesh::CellType::Tet) {
      throw std::invalid_argument("upgrade_tet_mesh_to_p2 requires a pure-tetrahedral HybridMesh");
    }
    const Offset base = coff[c];
    const Index v[4] = {cnodes[base], cnodes[base + 1], cnodes[base + 2], cnodes[base + 3]};
    Index* dst = &p2.cell_nodes[static_cast<size_t>(c) * 10];
    for (int i = 0; i < 4; ++i) dst[i] = v[i];
    for (int e = 0; e < 6; ++e) {
      dst[4 + e] = get_or_create_mid(v[tet_edges[e][0]], v[tet_edges[e][1]]);
    }
  }
  p2.num_nodes = static_cast<Index>(p2.node_x.size());

  // Propagate boundary patch node sets to include both corner nodes AND mid-edge nodes
  // on boundary faces belonging to each named patch.
  const auto& f_owner = p1_mesh.host_face_owner();
  const auto& f_patch = p1_mesh.host_face_patch();
  auto fc_x = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, p1_mesh.face_cx);
  auto fc_y = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, p1_mesh.face_cy);
  auto fc_z = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, p1_mesh.face_cz);

  const int32_t np = p1_mesh.num_patches();
  p2.patch_names.resize(np);
  p2.patch_nodes.resize(np);
  for (int32_t pid = 0; pid < np; ++pid) {
    p2.patch_names[pid] = p1_mesh.patches()[pid].name;
  }

  static constexpr int local_tet_faces[4][3] = {
      {0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};

  for (Index f = p1_mesh.num_interior_faces(); f < p1_mesh.num_faces(); ++f) {
    const int32_t pid = f_patch[f];
    if (pid < 0 || pid >= np) continue;
    const Index owner = f_owner[f];
    const Offset base = coff[owner];
    const Index v[4] = {cnodes[base], cnodes[base + 1], cnodes[base + 2], cnodes[base + 3]};
    const Vec3 target_fc{fc_x(f), fc_y(f), fc_z(f)};

    // Identify which of the 4 faces of the owner tet matches face f by centroid proximity.
    int best_lf = 0;
    Real best_d2 = 1e30;
    for (int lf = 0; lf < 4; ++lf) {
      const Index a = v[local_tet_faces[lf][0]];
      const Index b = v[local_tet_faces[lf][1]];
      const Index c_n = v[local_tet_faces[lf][2]];
      const Vec3 fc{
          (p2.node_x[a] + p2.node_x[b] + p2.node_x[c_n]) / 3.0,
          (p2.node_y[a] + p2.node_y[b] + p2.node_y[c_n]) / 3.0,
          (p2.node_z[a] + p2.node_z[b] + p2.node_z[c_n]) / 3.0,
      };
      const Real d2 = norm2(fc - target_fc);
      if (d2 < best_d2) {
        best_d2 = d2;
        best_lf = lf;
      }
    }

    const Index a = v[local_tet_faces[best_lf][0]];
    const Index b = v[local_tet_faces[best_lf][1]];
    const Index c_n = v[local_tet_faces[best_lf][2]];
    auto& pn = p2.patch_nodes[pid];
    pn.push_back(a);
    pn.push_back(b);
    pn.push_back(c_n);
    pn.push_back(edge_mid.at(edge_key(a, b)));
    pn.push_back(edge_mid.at(edge_key(b, c_n)));
    pn.push_back(edge_mid.at(edge_key(c_n, a)));
  }

  for (int32_t pid = 0; pid < np; ++pid) {
    auto& pn = p2.patch_nodes[pid];
    std::sort(pn.begin(), pn.end());
    pn.erase(std::unique(pn.begin(), pn.end()), pn.end());
  }

  return p2;
}

}  // namespace openmold::fem
