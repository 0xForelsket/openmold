#include <openmold/cooling/multi_cycle.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace openmold::cooling {

namespace {

Real vec_dot(const std::vector<Real>& a, const std::vector<Real>& b) {
  Real s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

Real vec_l2(const std::vector<Real>& a) {
  return std::sqrt(std::max(0.0, vec_dot(a, a)));
}

Real vec_linf(const std::vector<Real>& a) {
  Real m = 0.0;
  for (Real v : a) m = std::max(m, std::abs(v));
  return m;
}

/// Thin Modified Gram-Schmidt QR factorization of columns dF[0..mk-1] (each length n).
/// Returns false if any column fails the Pollock-Rebholz angle/condition safeguard.
bool thin_qr_factor(const std::vector<std::vector<Real>>& dF,
                    Real max_cond,
                    Real min_angle_sin,
                    std::vector<std::vector<Real>>& Q,
                    std::vector<Real>& R) {
  const int mk = static_cast<int>(dF.size());
  if (mk == 0) return true;
  const size_t n = dF[0].size();
  Q.assign(mk, std::vector<Real>(n, 0.0));
  R.assign(static_cast<size_t>(mk) * mk, 0.0);

  Real max_r_diag = 0.0;
  Real min_r_diag = 1e300;

  for (int j = 0; j < mk; ++j) {
    std::vector<Real> v = dF[j];
    const Real orig_norm = vec_l2(v);
    if (orig_norm <= 1e-30) return false;

    // Two-pass Modified Gram-Schmidt for full numerical orthogonality.
    for (int pass = 0; pass < 2; ++pass) {
      for (int i = 0; i < j; ++i) {
        const Real rij = vec_dot(Q[i], v);
        R[static_cast<size_t>(i) * mk + j] += rij;
        for (size_t k = 0; k < n; ++k) v[k] -= rij * Q[i][k];
      }
    }
    const Real rjj = vec_l2(v);
    if (rjj <= min_angle_sin * orig_norm) {
      return false;
    }
    R[static_cast<size_t>(j) * mk + j] = rjj;
    max_r_diag = std::max(max_r_diag, rjj);
    min_r_diag = std::min(min_r_diag, rjj);

    const Real inv_rjj = 1.0 / rjj;
    for (size_t k = 0; k < n; ++k) Q[j][k] = v[k] * inv_rjj;
  }

  if (min_r_diag <= 1e-30 || (max_r_diag / min_r_diag) > max_cond) {
    return false;
  }
  return true;
}

}  // namespace

MultiCycleController::MultiCycleController(MultiCycleOptions opts) : opts_(opts) {
  reset();
}

void MultiCycleController::reset() {
  step_count_ = 0;
  aitken_omega_ = opts_.damping;
  prev_residual_.clear();
  g_hist_.clear();
  f_hist_.clear();
}

std::vector<Real> MultiCycleController::next_iterate(const std::vector<Real>& x_k,
                                                     const std::vector<Real>& g_k,
                                                     CycleDiagnostics* diag_out) {
  if (x_k.size() != g_k.size() || x_k.empty()) {
    throw std::invalid_argument("MultiCycleController::next_iterate invalid vector dimensions");
  }
  const size_t n = x_k.size();
  ++step_count_;

  std::vector<Real> f_k(n);
  for (size_t i = 0; i < n; ++i) f_k[i] = g_k[i] - x_k[i];

  const Real res_linf = vec_linf(f_k);
  const Real res_l2 = vec_l2(f_k) / std::sqrt(static_cast<Real>(n));

  CycleDiagnostics diag;
  diag.cycle = step_count_;
  diag.residual_linf_K = res_linf;
  diag.residual_l2_K = res_l2;
  diag.gain_factor = 1.0;
  diag.active_depth = 0;

  std::vector<Real> x_next(n);

  if (opts_.method == CycleAccelerationMethod::Picard) {
    const Real beta = opts_.damping;
    for (size_t i = 0; i < n; ++i) {
      x_next[i] = std::clamp(x_k[i] + beta * f_k[i], opts_.min_temp_K, opts_.max_temp_K);
    }
    diag.gain_factor = beta;
  } else if (opts_.method == CycleAccelerationMethod::Aitken) {
    if (prev_residual_.empty()) {
      aitken_omega_ = opts_.damping;
    } else {
      Real num = 0.0;
      Real den = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const Real df = f_k[i] - prev_residual_[i];
        num += prev_residual_[i] * df;
        den += df * df;
      }
      if (den > 1e-30) {
        aitken_omega_ = -aitken_omega_ * (num / den);
        aitken_omega_ = std::clamp(aitken_omega_, opts_.aitken_omega_min, opts_.aitken_omega_max);
      } else {
        aitken_omega_ = opts_.damping;
      }
    }
    for (size_t i = 0; i < n; ++i) {
      x_next[i] = std::clamp(x_k[i] + aitken_omega_ * f_k[i], opts_.min_temp_K, opts_.max_temp_K);
    }
    prev_residual_ = f_k;
    diag.gain_factor = aitken_omega_;
    diag.active_depth = (step_count_ > 1) ? 1 : 0;
  } else {
    // Filtered Anderson Acceleration AA(m) with Pollock-Rebholz QR angle/condition filtering.
    const int m = std::max(0, opts_.anderson_depth);
    if (m == 0 || f_hist_.empty()) {
      for (size_t i = 0; i < n; ++i) {
        x_next[i] = std::clamp(x_k[i] + opts_.damping * f_k[i], opts_.min_temp_K, opts_.max_temp_K);
      }
    } else {
      // Build candidate difference matrices dF_j = f_k - f_hist[j], dG_j = g_k - g_hist[j].
      // Order columns from NEWEST to OLDEST so that if QR filtering drops ill-conditioned
      // columns, the oldest history is dropped first while preserving recent curvature!
      int mk = static_cast<int>(f_hist_.size());
      std::vector<std::vector<Real>> dF;
      std::vector<std::vector<Real>> dG;
      std::vector<std::vector<Real>> Q;
      std::vector<Real> R;

      bool qr_ok = false;
      while (mk > 0) {
        dF.assign(mk, std::vector<Real>(n));
        dG.assign(mk, std::vector<Real>(n));
        const int start_idx = static_cast<int>(f_hist_.size()) - mk;
        for (int col = 0; col < mk; ++col) {
          // Newest first: index = f_hist_.size() - 1 - col
          const int h_idx = static_cast<int>(f_hist_.size()) - 1 - col;
          for (size_t i = 0; i < n; ++i) {
            dF[col][i] = f_k[i] - f_hist_[h_idx][i];
            dG[col][i] = g_k[i] - g_hist_[h_idx][i];
          }
          (void)start_idx;
        }
        if (thin_qr_factor(dF, opts_.max_cond, opts_.min_angle_sin, Q, R)) {
          qr_ok = true;
          break;
        }
        // Drop oldest column (reduce mk by 1) and retry QR.
        --mk;
      }

      if (qr_ok && mk > 0) {
        // Solve R * gamma = Q^T * f_k via back-substitution.
        std::vector<Real> qtf(mk, 0.0);
        for (int j = 0; j < mk; ++j) qtf[j] = vec_dot(Q[j], f_k);

        std::vector<Real> gamma(mk, 0.0);
        for (int i = mk - 1; i >= 0; --i) {
          Real s = qtf[i];
          for (int j = i + 1; j < mk; ++j) s -= R[static_cast<size_t>(i) * mk + j] * gamma[j];
          gamma[i] = s / R[static_cast<size_t>(i) * mk + i];
        }

        const Real fk_norm = std::max(vec_l2(f_k), 1e-30);
        Real opt_res_sq = 0.0;
        for (size_t i = 0; i < n; ++i) {
          Real gb = g_k[i];
          Real fb = f_k[i];
          for (int j = 0; j < mk; ++j) {
            gb -= gamma[j] * dG[j][i];
            fb -= gamma[j] * dF[j][i];
          }
          opt_res_sq += fb * fb;
          const Real val = gb - (1.0 - opts_.damping) * fb;
          x_next[i] = std::clamp(val, opts_.min_temp_K, opts_.max_temp_K);
        }
        diag.gain_factor = std::sqrt(std::max(0.0, opt_res_sq)) / fk_norm;
        diag.active_depth = mk;
      } else {
        for (size_t i = 0; i < n; ++i) {
          x_next[i] = std::clamp(x_k[i] + opts_.damping * f_k[i], opts_.min_temp_K, opts_.max_temp_K);
        }
      }
    }

    // Push (g_k, f_k) into rolling history of max size m.
    if (m > 0) {
      if (static_cast<int>(f_hist_.size()) >= m) {
        g_hist_.erase(g_hist_.begin());
        f_hist_.erase(f_hist_.begin());
      }
      g_hist_.push_back(g_k);
      f_hist_.push_back(f_k);
    }
  }

  if (diag_out) *diag_out = diag;
  return x_next;
}

MultiCycleResult MultiCycleController::solve(
    const std::vector<Real>& initial_temp_K,
    const std::function<std::vector<Real>(const std::vector<Real>&)>& cycle_map) {
  if (initial_temp_K.empty()) {
    throw std::invalid_argument("MultiCycleController::solve called with empty initial vector");
  }
  reset();

  MultiCycleResult res;
  std::vector<Real> T = initial_temp_K;

  for (int cyc = 1; cyc <= opts_.max_cycles; ++cyc) {
    std::vector<Real> T_after = cycle_map(T);
    CycleDiagnostics diag;
    std::vector<Real> T_next = next_iterate(T, T_after, &diag);

    res.history.push_back(diag);
    res.cycles_run = cyc;
    res.final_residual_linf_K = diag.residual_linf_K;
    res.final_residual_l2_K = diag.residual_l2_K;

    const bool linf_ok = (diag.residual_linf_K < opts_.tol_linf_K);
    const bool l2_ok = (opts_.tol_l2_K <= 0.0) || (diag.residual_l2_K < opts_.tol_l2_K);
    if (linf_ok && l2_ok) {
      res.converged = true;
      res.converged_temp_K = std::move(T_after);
      return res;
    }

    T = std::move(T_next);
  }

  res.converged = false;
  res.converged_temp_K = std::move(T);
  return res;
}

MultiCycleResult MultiCycleController::solve(
    const View1D<Real>& initial_temp_K,
    const std::function<std::vector<Real>(const std::vector<Real>&)>& cycle_map) {
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, initial_temp_K);
  std::vector<Real> init_vec(h.extent(0));
  for (size_t i = 0; i < init_vec.size(); ++i) init_vec[i] = h(i);
  return solve(init_vec, cycle_map);
}

}  // namespace openmold::cooling
