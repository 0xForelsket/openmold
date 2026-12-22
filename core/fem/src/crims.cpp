#include <openmold/fem/crims.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace openmold::fem {

namespace {

// Small dense symmetric Jacobi eigensolver (N x N row-major, N <= 6).
void jacobi_sym_eigen_small(
    int n, std::vector<Real>& A, std::vector<Real>& eigvals, std::vector<Real>& V) {
  V.assign(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < n; ++i) V[static_cast<size_t>(i * n + i)] = 1.0;

  for (int sweep = 0; sweep < 80; ++sweep) {
    Real max_off = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        max_off = std::max(max_off, std::abs(A[static_cast<size_t>(i * n + j)]));
      }
    }
    if (max_off <= 1e-15) break;

    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const Real apq = A[static_cast<size_t>(p * n + q)];
        if (std::abs(apq) <= 1e-18) continue;
        const Real app = A[static_cast<size_t>(p * n + p)];
        const Real aqq = A[static_cast<size_t>(q * n + q)];
        const Real tau = (aqq - app) / (2.0 * apq);
        const Real t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                    : (-1.0 / (-tau + std::hypot(1.0, tau)));
        const Real c = 1.0 / std::hypot(1.0, t);
        const Real s = t * c;

        A[static_cast<size_t>(p * n + p)] = app - t * apq;
        A[static_cast<size_t>(q * n + q)] = aqq + t * apq;
        A[static_cast<size_t>(p * n + q)] = 0.0;
        A[static_cast<size_t>(q * n + p)] = 0.0;

        for (int k = 0; k < n; ++k) {
          if (k == p || k == q) continue;
          const Real akp = A[static_cast<size_t>(k * n + p)];
          const Real akq = A[static_cast<size_t>(k * n + q)];
          const Real nkp = c * akp - s * akq;
          const Real nkq = s * akp + c * akq;
          A[static_cast<size_t>(k * n + p)] = nkp;
          A[static_cast<size_t>(p * n + k)] = nkp;
          A[static_cast<size_t>(k * n + q)] = nkq;
          A[static_cast<size_t>(q * n + k)] = nkq;
        }
        for (int k = 0; k < n; ++k) {
          const Real vkp = V[static_cast<size_t>(k * n + p)];
          const Real vkq = V[static_cast<size_t>(k * n + q)];
          V[static_cast<size_t>(k * n + p)] = c * vkp - s * vkq;
          V[static_cast<size_t>(k * n + q)] = s * vkp + c * vkq;
        }
      }
    }
  }

  eigvals.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) eigvals[static_cast<size_t>(i)] = A[static_cast<size_t>(i * n + i)];
}

inline Real det3(const Mat33& M) noexcept {
  return M[0] * (M[4] * M[8] - M[5] * M[7]) -
         M[1] * (M[3] * M[8] - M[5] * M[6]) +
         M[2] * (M[3] * M[7] - M[4] * M[6]);
}

}  // namespace

OrientationTensor3D OrientationTensor3D::from_direction(const Vec3& p) noexcept {
  const Real n = norm(p);
  if (n <= 1e-30) return isotropic();
  const Vec3 u = p / n;
  return {
      u.x * u.x,
      u.y * u.y,
      u.z * u.z,
      u.x * u.y,
      u.x * u.z,
      u.y * u.z,
  };
}

PrincipalFrame eigendecompose_orientation(const OrientationTensor3D& A) {
  std::vector<Real> M = {
      A.a11, A.a12, A.a13,
      A.a12, A.a22, A.a23,
      A.a13, A.a23, A.a33,
  };
  std::vector<Real> evals;
  std::vector<Real> evecs;
  jacobi_sym_eigen_small(3, M, evals, evecs);

  // Sort eigenvalues descending: lambda[0] >= lambda[1] >= lambda[2].
  std::array<int, 3> order{0, 1, 2};
  std::sort(order.begin(), order.end(), [&](int i, int j) {
    return evals[static_cast<size_t>(i)] > evals[static_cast<size_t>(j)];
  });

  PrincipalFrame frame{};
  Real lam_sum = 0.0;
  for (int col = 0; col < 3; ++col) {
    const int src = order[col];
    const Real clamped = std::max<Real>(0.0, evals[static_cast<size_t>(src)]);
    frame.lambda[col] = clamped;
    lam_sum += clamped;
    for (int row = 0; row < 3; ++row) {
      frame.Q[row * 3 + col] = evecs[static_cast<size_t>(row * 3 + src)];
    }
  }

  // Project onto unit-trace probability simplex (sum_k lambda_k = 1).
  if (lam_sum > 1e-30) {
    for (int col = 0; col < 3; ++col) frame.lambda[col] /= lam_sum;
  } else {
    frame.lambda = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
  }

  // Enforce right-handed orthonormal frame (det(Q) = +1) by flipping column 2 if needed.
  if (det3(frame.Q) < 0.0) {
    frame.Q[0 * 3 + 2] = -frame.Q[0 * 3 + 2];
    frame.Q[1 * 3 + 2] = -frame.Q[1 * 3 + 2];
    frame.Q[2 * 3 + 2] = -frame.Q[2 * 3 + 2];
  }

  return frame;
}

Mat66 bond_stress_matrix(const Mat33& Q) noexcept {
  auto q = [&](int r, int c) noexcept -> Real { return Q[r * 3 + c]; };
  // Voigt pairs: 0:(0,0), 1:(1,1), 2:(2,2), 3:(1,2), 4:(0,2), 5:(0,1)
  static constexpr int row_a[6] = {0, 1, 2, 1, 0, 0};
  static constexpr int row_b[6] = {0, 1, 2, 2, 2, 1};

  Mat66 M{};
  for (int I = 0; I < 6; ++I) {
    const int p = row_a[I];
    const int r = row_b[I];
    for (int J = 0; J < 6; ++J) {
      const int a = row_a[J];
      const int b = row_b[J];
      if (I < 3 && J < 3) {
        M[I * 6 + J] = q(p, a) * q(p, a);
      } else if (I < 3 && J >= 3) {
        M[I * 6 + J] = 2.0 * q(p, a) * q(p, b);
      } else if (I >= 3 && J < 3) {
        M[I * 6 + J] = q(p, a) * q(r, a);
      } else {
        M[I * 6 + J] = q(p, a) * q(r, b) + q(p, b) * q(r, a);
      }
    }
  }
  return M;
}

Mat66 bond_strain_matrix(const Mat33& Q) noexcept {
  auto q = [&](int r, int c) noexcept -> Real { return Q[r * 3 + c]; };
  static constexpr int row_a[6] = {0, 1, 2, 1, 0, 0};
  static constexpr int row_b[6] = {0, 1, 2, 2, 2, 1};

  Mat66 M{};
  for (int I = 0; I < 6; ++I) {
    const int p = row_a[I];
    const int r = row_b[I];
    for (int J = 0; J < 6; ++J) {
      const int a = row_a[J];
      const int b = row_b[J];
      if (I < 3 && J < 3) {
        M[I * 6 + J] = q(p, a) * q(p, a);
      } else if (I < 3 && J >= 3) {
        M[I * 6 + J] = q(p, a) * q(p, b);
      } else if (I >= 3 && J < 3) {
        M[I * 6 + J] = 2.0 * q(p, a) * q(r, a);
      } else {
        M[I * 6 + J] = q(p, a) * q(r, b) + q(p, b) * q(r, a);
      }
    }
  }
  return M;
}

CRIMSCoefficients CRIMSCoefficients::pa66_gf30() noexcept {
  CRIMSCoefficients c;
  c.A1 = 0.65;
  c.A2 = 0.008;
  c.A3 = -0.0022;
  c.A4 = -0.004;
  c.A5 = -0.25;
  c.A6 = -0.002;
  c.P_ref = 50.0e6;
  c.Tdot_ref = 10.0;
  c.cool_rate_weight = 0.1;
  return c;
}

CRIMSCoefficients CRIMSCoefficients::unfilled_abs() noexcept {
  CRIMSCoefficients c;
  c.A1 = 0.55;
  c.A2 = 0.0015;
  c.A3 = -0.0015;
  c.A4 = -0.0020;
  c.A5 = 0.0;
  c.A6 = 0.0015;
  c.P_ref = 50.0e6;
  c.Tdot_ref = 10.0;
  c.cool_rate_weight = 0.1;
  return c;
}

CRIMSCoefficients CRIMSCoefficients::pp_homopolymer() noexcept {
  CRIMSCoefficients c;
  c.A1 = 0.72;
  c.A2 = 0.015;
  c.A3 = -0.0038;
  c.A4 = -0.0030;
  c.A5 = 0.0;
  c.A6 = 0.0018;
  c.P_ref = 50.0e6;
  c.Tdot_ref = 10.0;
  c.cool_rate_weight = 0.1;
  return c;
}

std::array<Real, 6> crims_basis_vector(
    const CRIMSLocalState& state,
    Real lambda_k,
    Real P_ref,
    Real Tdot_ref,
    Real cool_rate_weight) noexcept {
  const Real tdot = std::max<Real>(state.cooling_rate, 1e-3);
  const Real phi_cool = std::log(1.0 + std::max<Real>(Tdot_ref, 1e-6) / tdot);
  const Real phi_cryst = state.crystallinity + cool_rate_weight * phi_cool;
  const Real p_norm = state.packing_pressure / std::max<Real>(P_ref, 1.0);
  const Real dev_lam = lambda_k - (1.0 / 3.0);

  return {
      state.volumetric_shrinkage / 3.0,
      phi_cryst,
      p_norm,
      state.frozen_layer_fraction,
      state.volumetric_shrinkage * dev_lam,
      state.frozen_layer_fraction * dev_lam,
  };
}

CRIMSEvalResult evaluate_crims(
    const CRIMSCoefficients& coeffs,
    const CRIMSLocalState& state,
    const Mat66* C_global) {
  CRIMSEvalResult out{};
  out.frame = eigendecompose_orientation(state.orientation);

  const std::array<Real, 6> a = coeffs.as_array();
  std::array<Real, 3> S{0.0, 0.0, 0.0};
  for (int k = 0; k < 3; ++k) {
    const auto phi = crims_basis_vector(
        state, out.frame.lambda[k], coeffs.P_ref, coeffs.Tdot_ref, coeffs.cool_rate_weight);
    Real sk = 0.0;
    for (int j = 0; j < 6; ++j) sk += a[j] * phi[j];
    S[k] = sk;
  }

  out.shrinkage_parallel = S[0];
  out.shrinkage_perpendicular = S[1];
  out.shrinkage_thickness = S[2];

  // Positive shrinkage S_k corresponds to negative incompatible thermal/shrinkage strain.
  out.eps_local = {-S[0], -S[1], -S[2], 0.0, 0.0, 0.0};

  const Mat66 M_eps = bond_strain_matrix(out.frame.Q);
  out.eps_global = mat66_vec6(M_eps, out.eps_local);

  if (C_global != nullptr) {
    // Equivalent constrained in-mold residual stress before ejection: sigma = -C * eps_0.
    const Vec6 C_eps = mat66_vec6(*C_global, out.eps_global);
    out.sigma_residual_global = scale6(-1.0, C_eps);
  }
  return out;
}

void evaluate_crims_field(
    const CRIMSCoefficients& coeffs,
    const std::vector<CRIMSLocalState>& states,
    std::vector<Vec6>& cell_eps0_out,
    const std::vector<Mat66>* cell_C_global,
    std::vector<Vec6>* cell_sigma0_out) {
  const Index n = static_cast<Index>(states.size());
  cell_eps0_out.resize(static_cast<size_t>(n));
  const bool do_sigma =
      (cell_C_global != nullptr && cell_sigma0_out != nullptr &&
       static_cast<Index>(cell_C_global->size()) == n);
  if (do_sigma) {
    cell_sigma0_out->resize(static_cast<size_t>(n));
  }

  Kokkos::parallel_for(
      "fem_evaluate_crims_field",
      Kokkos::RangePolicy<HostExecSpace>(0, n),
      [&](const Index c) {
        const Mat66* C_ptr = do_sigma ? &(*cell_C_global)[static_cast<size_t>(c)] : nullptr;
        const CRIMSEvalResult r = evaluate_crims(coeffs, states[static_cast<size_t>(c)], C_ptr);
        cell_eps0_out[static_cast<size_t>(c)] = r.eps_global;
        if (do_sigma) {
          (*cell_sigma0_out)[static_cast<size_t>(c)] = r.sigma_residual_global;
        }
      });
  Kokkos::fence();
}

CRIMSFitResult fit_crims_coefficients(
    const std::vector<CRIMSCouponRun>& runs, const CRIMSFitOptions& opts) {
  CRIMSFitResult res{};
  res.coeffs.P_ref = opts.P_ref;
  res.coeffs.Tdot_ref = opts.Tdot_ref;
  res.coeffs.cool_rate_weight = opts.cool_rate_weight;

  constexpr int kCols = 6;
  if (runs.empty()) return res;

  // Assemble weighted design matrix Phi (m x 6) and observation vector y (m).
  std::vector<std::array<Real, kCols>> phi_rows;
  std::vector<Real> y_vals;
  std::vector<Real> sqrt_w;
  std::vector<int> row_kind;  // 0 = parallel, 1 = perpendicular, 2 = thickness
  phi_rows.reserve(runs.size() * 3);
  y_vals.reserve(runs.size() * 3);
  sqrt_w.reserve(runs.size() * 3);
  row_kind.reserve(runs.size() * 3);

  for (const auto& run : runs) {
    const Real w = std::max<Real>(run.weight, 1e-12);
    const Real sw = std::sqrt(w);
    const PrincipalFrame frame = eigendecompose_orientation(run.state.orientation);

    phi_rows.push_back(crims_basis_vector(
        run.state, frame.lambda[0], opts.P_ref, opts.Tdot_ref, opts.cool_rate_weight));
    y_vals.push_back(run.measured_parallel_shrinkage);
    sqrt_w.push_back(sw);
    row_kind.push_back(0);

    phi_rows.push_back(crims_basis_vector(
        run.state, frame.lambda[1], opts.P_ref, opts.Tdot_ref, opts.cool_rate_weight));
    y_vals.push_back(run.measured_perpendicular_shrinkage);
    sqrt_w.push_back(sw);
    row_kind.push_back(1);

    if (run.has_thickness_measurement) {
      phi_rows.push_back(crims_basis_vector(
          run.state, frame.lambda[2], opts.P_ref, opts.Tdot_ref, opts.cool_rate_weight));
      y_vals.push_back(run.measured_thickness_shrinkage);
      sqrt_w.push_back(sw);
      row_kind.push_back(2);
    }
  }

  const int m_obs = static_cast<int>(y_vals.size());
  const bool use_ridge = (opts.ridge_lambda > 0.0);
  const int m_tot = m_obs + (use_ridge ? kCols : 0);
  res.num_equations = m_obs;

  if (m_tot < kCols) {
    return res;
  }

  // Build stacked matrix A_qr (m_tot x 6, row-major) and RHS b_qr (m_tot).
  std::vector<Real> A_qr(static_cast<size_t>(m_tot * kCols), 0.0);
  std::vector<Real> b_qr(static_cast<size_t>(m_tot), 0.0);
  for (int i = 0; i < m_obs; ++i) {
    const Real sw = sqrt_w[static_cast<size_t>(i)];
    for (int j = 0; j < kCols; ++j) {
      A_qr[static_cast<size_t>(i * kCols + j)] = sw * phi_rows[static_cast<size_t>(i)][j];
    }
    b_qr[static_cast<size_t>(i)] = sw * y_vals[static_cast<size_t>(i)];
  }
  if (use_ridge) {
    const Real sr = std::sqrt(opts.ridge_lambda);
    for (int j = 0; j < kCols; ++j) {
      A_qr[static_cast<size_t>((m_obs + j) * kCols + j)] = sr;
    }
  }

  // In-place Householder QR factorization of A_qr (m_tot x 6) and Q^T * b_qr.
  for (int k = 0; k < kCols; ++k) {
    Real norm2_col = 0.0;
    for (int i = k; i < m_tot; ++i) {
      const Real v = A_qr[static_cast<size_t>(i * kCols + k)];
      norm2_col += v * v;
    }
    const Real norm_col = std::sqrt(norm2_col);
    if (norm_col <= 1e-30) continue;

    const Real x0 = A_qr[static_cast<size_t>(k * kCols + k)];
    const Real sign = (x0 >= 0.0) ? 1.0 : -1.0;
    const Real u0 = x0 + sign * norm_col;

    // Householder vector v stored with v[k] = 1, v[i>k] = A_qr[i, k] / u0.
    std::vector<Real> v(static_cast<size_t>(m_tot - k), 0.0);
    v[0] = 1.0;
    Real v_norm2 = 1.0;
    for (int i = k + 1; i < m_tot; ++i) {
      const Real vi = A_qr[static_cast<size_t>(i * kCols + k)] / u0;
      v[static_cast<size_t>(i - k)] = vi;
      v_norm2 += vi * vi;
    }
    const Real beta = 2.0 / v_norm2;

    // Apply reflector H = I - beta * v * v^T to columns j = k..5 of A_qr.
    for (int j = k; j < kCols; ++j) {
      Real dot_vj = 0.0;
      for (int i = k; i < m_tot; ++i) {
        dot_vj += v[static_cast<size_t>(i - k)] * A_qr[static_cast<size_t>(i * kCols + j)];
      }
      const Real scale = beta * dot_vj;
      for (int i = k; i < m_tot; ++i) {
        A_qr[static_cast<size_t>(i * kCols + j)] -= scale * v[static_cast<size_t>(i - k)];
      }
    }

    // Apply reflector H to b_qr.
    Real dot_vb = 0.0;
    for (int i = k; i < m_tot; ++i) {
      dot_vb += v[static_cast<size_t>(i - k)] * b_qr[static_cast<size_t>(i)];
    }
    const Real scale_b = beta * dot_vb;
    for (int i = k; i < m_tot; ++i) {
      b_qr[static_cast<size_t>(i)] -= scale_b * v[static_cast<size_t>(i - k)];
    }
  }

  // Compute condition number of upper-triangular 6x6 R via eigenvalues of R^T R.
  std::vector<Real> RtR(kCols * kCols, 0.0);
  for (int i = 0; i < kCols; ++i) {
    for (int j = i; j < kCols; ++j) {
      Real s = 0.0;
      const int r_max = std::min(i, j);
      for (int r = 0; r <= r_max; ++r) {
        s += A_qr[static_cast<size_t>(r * kCols + i)] * A_qr[static_cast<size_t>(r * kCols + j)];
      }
      RtR[static_cast<size_t>(i * kCols + j)] = s;
      RtR[static_cast<size_t>(j * kCols + i)] = s;
    }
  }
  std::vector<Real> sv2, rtr_vecs;
  jacobi_sym_eigen_small(kCols, RtR, sv2, rtr_vecs);
  Real max_sv2 = 0.0;
  Real min_sv2 = std::numeric_limits<Real>::max();
  for (int i = 0; i < kCols; ++i) {
    max_sv2 = std::max(max_sv2, sv2[static_cast<size_t>(i)]);
    min_sv2 = std::min(min_sv2, sv2[static_cast<size_t>(i)]);
  }
  if (min_sv2 > 1e-30 && max_sv2 > 0.0) {
    res.condition_number = std::sqrt(max_sv2 / min_sv2);
  } else {
    res.condition_number = std::numeric_limits<Real>::infinity();
  }

  // Back-substitution on R * a = (Q^T b)[0..5].
  std::array<Real, kCols> a{};
  bool rank_ok = true;
  for (int i = kCols - 1; i >= 0; --i) {
    const Real rii = A_qr[static_cast<size_t>(i * kCols + i)];
    if (std::abs(rii) <= 1e-14 * std::sqrt(std::max<Real>(max_sv2, 1.0))) {
      rank_ok = false;
      a[i] = 0.0;
      continue;
    }
    Real sum = b_qr[static_cast<size_t>(i)];
    for (int j = i + 1; j < kCols; ++j) {
      sum -= A_qr[static_cast<size_t>(i * kCols + j)] * a[j];
    }
    a[i] = sum / rii;
    if (!std::isfinite(a[i])) rank_ok = false;
  }

  res.coeffs = CRIMSCoefficients::from_array(a, opts.P_ref, opts.Tdot_ref, opts.cool_rate_weight);
  res.converged = rank_ok;

  // Evaluate goodness-of-fit diagnostics on unweighted physical measurements.
  Real sse_par = 0.0, sse_perp = 0.0, sse_tot = 0.0;
  int n_par = 0, n_perp = 0;
  Real y_mean = 0.0;
  for (int i = 0; i < m_obs; ++i) y_mean += y_vals[static_cast<size_t>(i)];
  y_mean /= static_cast<Real>(m_obs);

  Real sst = 0.0;
  Real max_err = 0.0;
  for (int i = 0; i < m_obs; ++i) {
    Real pred = 0.0;
    for (int j = 0; j < kCols; ++j) pred += phi_rows[static_cast<size_t>(i)][j] * a[j];
    const Real err = pred - y_vals[static_cast<size_t>(i)];
    const Real e2 = err * err;
    sse_tot += e2;
    max_err = std::max(max_err, std::abs(err));
    const Real dy = y_vals[static_cast<size_t>(i)] - y_mean;
    sst += dy * dy;
    if (row_kind[static_cast<size_t>(i)] == 0) {
      sse_par += e2;
      ++n_par;
    } else if (row_kind[static_cast<size_t>(i)] == 1) {
      sse_perp += e2;
      ++n_perp;
    }
  }

  res.rmse_parallel = (n_par > 0) ? std::sqrt(sse_par / static_cast<Real>(n_par)) : 0.0;
  res.rmse_perpendicular = (n_perp > 0) ? std::sqrt(sse_perp / static_cast<Real>(n_perp)) : 0.0;
  res.rmse_total = std::sqrt(sse_tot / static_cast<Real>(m_obs));
  res.max_abs_error = max_err;
  res.r_squared = (sst > 1e-30) ? (1.0 - sse_tot / sst) : 1.0;

  return res;
}

}  // namespace openmold::fem
