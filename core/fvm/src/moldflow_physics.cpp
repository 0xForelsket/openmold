#include <openmold/fvm/moldflow_physics.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace openmold::fvm {

namespace {

constexpr Real kPi = 3.14159265358979323846;

Real compute_local_power_law_index(
    const materials::PolymerMaterial& mat, Real gamma_dot, Real T, Real p) {
  if (mat.use_power_law) {
    return std::clamp(mat.pl_n, 0.05, 1.5);
  }
  const Real gd = std::max(gamma_dot, 1e-3);
  const Real gd_lo = gd * 0.95;
  const Real gd_hi = gd * 1.05;
  const Real tau_lo = mat.viscosity(gd_lo, T, p) * gd_lo;
  const Real tau_hi = mat.viscosity(gd_hi, T, p) * gd_hi;
  if (tau_lo <= 1e-30 || tau_hi <= 1e-30) {
    return 1.0;
  }
  const Real n_loc = std::log(tau_hi / tau_lo) / std::log(gd_hi / gd_lo);
  return std::clamp(n_loc, 0.05, 1.2);
}

// Solve small dense linear system A * x = b via Gaussian elimination with partial pivoting.
// Used for the 1D 3D-core Timoshenko/Euler-Bernoulli beam system (typically ~82 DOFs).
void solve_dense_linear_system(
    int n, std::vector<Real>& A, std::vector<Real>& b, std::vector<Real>& x) {
  x.assign(static_cast<size_t>(n), 0.0);
  if (n <= 0) return;

  for (int k = 0; k < n; ++k) {
    int piv = k;
    Real max_val = std::abs(A[static_cast<size_t>(k) * n + k]);
    for (int i = k + 1; i < n; ++i) {
      const Real v = std::abs(A[static_cast<size_t>(i) * n + k]);
      if (v > max_val) {
        max_val = v;
        piv = i;
      }
    }
    if (max_val <= 1e-30) continue;

    if (piv != k) {
      for (int j = k; j < n; ++j) {
        std::swap(
            A[static_cast<size_t>(k) * n + j],
            A[static_cast<size_t>(piv) * n + j]);
      }
      std::swap(b[static_cast<size_t>(k)], b[static_cast<size_t>(piv)]);
    }

    const Real diag = A[static_cast<size_t>(k) * n + k];
    for (int i = k + 1; i < n; ++i) {
      const Real factor = A[static_cast<size_t>(i) * n + k] / diag;
      if (std::abs(factor) <= 1e-30) continue;
      A[static_cast<size_t>(i) * n + k] = 0.0;
      for (int j = k + 1; j < n; ++j) {
        A[static_cast<size_t>(i) * n + j] -= factor * A[static_cast<size_t>(k) * n + j];
      }
      b[static_cast<size_t>(i)] -= factor * b[static_cast<size_t>(k)];
    }
  }

  for (int i = n - 1; i >= 0; --i) {
    Real sum = b[static_cast<size_t>(i)];
    for (int j = i + 1; j < n; ++j) {
      sum -= A[static_cast<size_t>(i) * n + j] * x[static_cast<size_t>(j)];
    }
    const Real diag = A[static_cast<size_t>(i) * n + i];
    x[static_cast<size_t>(i)] = (std::abs(diag) > 1e-30) ? (sum / diag) : 0.0;
  }
}

Real cowper_circular_shear_coeff(Real nu, Real d_inner, Real d_outer) {
  const Real m = (d_outer > 1e-30 && d_inner > 0.0 && d_inner < d_outer)
                     ? (d_inner / d_outer)
                     : 0.0;
  const Real m2 = m * m;
  const Real opm2 = 1.0 + m2;
  const Real opm2_sq = opm2 * opm2;
  const Real num = 6.0 * (1.0 + nu) * opm2_sq;
  const Real den = (7.0 + 6.0 * nu) * opm2_sq + (20.0 + 12.0 * nu) * m2;
  return num / std::max(den, 1e-30);
}

// Compute an orthonormal right-handed frame (e1, e2, e3) with e3 = unit(axis).
// For axis = (0, 0, 1), yields standard (e1 = (1,0,0), e2 = (0,1,0), e3 = (0,0,1)).
void build_orthonormal_frame(const Vec3& axis, Vec3& e1, Vec3& e2, Vec3& e3) {
  const Real len = norm(axis);
  e3 = (len > 1e-30) ? (axis / len) : Vec3{0.0, 0.0, 1.0};
  const Vec3 ref = (std::abs(e3.y) < 0.9) ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
  e1 = cross(ref, e3);
  e1 = e1 / std::max(norm(e1), 1e-30);
  e2 = cross(e3, e1);
  e2 = e2 / std::max(norm(e2), 1e-30);
}

// Invert monotonic constitutive relation eta(gamma_dot, T, p) * gamma_dot = tau for gamma_dot >= 0.
Real solve_constitutive_shear_rate(
    const materials::PolymerMaterial& mat, Real tau, Real T, Real p) {
  if (tau <= 1e-30) return 0.0;
  if (mat.use_power_law) {
    const Real K = std::max(mat.pl_K, 1e-9);
    const Real gd = (std::abs(mat.pl_n - 1.0) <= 1e-12)
                        ? (tau / K)
                        : std::pow(tau / K, 1.0 / mat.pl_n);
    const Real gd_cap = tau / std::max(mat.cross_wlf.eta_max, 1e-9);
    return std::max(gd, gd_cap);
  }
  Real lo = 0.0;
  Real hi = std::max(1.0, tau / std::max(mat.viscosity(100.0, T, p), 1e-9));
  while (mat.viscosity(hi, T, p) * hi < tau && hi < 1e9) {
    hi *= 2.0;
  }
  for (int it = 0; it < 64; ++it) {
    const Real mid = 0.5 * (lo + hi);
    if (mat.viscosity(mid, T, p) * mid < tau) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

}  // namespace

// ============================================================================
// 1. Bagley / Cogswell Viscoelastic Gate Entrance Pressure Loss
// ============================================================================

BagleyJunctionModel::BagleyJunctionModel(BagleyJunctionConfig config)
    : config_(std::move(config)) {}

Real BagleyJunctionModel::eval_bagley_power_law(
    Real tau_w, Real c1, Real c2, Real contraction_ratio, bool apply_finite_factor) {
  if (tau_w <= 0.0 || c1 <= 0.0) return 0.0;
  Real geom_factor = 1.0;
  if (apply_finite_factor) {
    if (contraction_ratio <= 1.0) return 0.0;
    if (contraction_ratio < 1e8) {
      const Real inv_beta = 1.0 / contraction_ratio;
      geom_factor = std::max(0.0, 1.0 - inv_beta * inv_beta * inv_beta);
    }
  }
  return c1 * std::pow(tau_w, c2) * geom_factor;
}

Real BagleyJunctionModel::eval_cogswell_analytical(
    Real gamma_a, Real eta_s, Real eta_e, Real n, Real contraction_ratio) {
  if (gamma_a <= 0.0 || eta_s <= 0.0 || eta_e <= 0.0) return 0.0;
  if (contraction_ratio <= 1.0) return 0.0;
  Real geom_factor = 1.0;
  if (contraction_ratio < 1e8) {
    const Real inv_beta = 1.0 / contraction_ratio;
    const Real f_shear = std::max(0.0, 1.0 - std::pow(inv_beta, 3.0 * n));
    const Real f_ext = std::max(0.0, 1.0 - inv_beta * inv_beta * inv_beta);
    geom_factor = std::sqrt(f_shear * f_ext);
  }
  const Real coeff = (4.0 * std::sqrt(2.0)) / (3.0 * (n + 1.0));
  return coeff * gamma_a * std::sqrt(eta_s * eta_e) * geom_factor;
}

BagleyJunctionResult BagleyJunctionModel::evaluate_circular(
    const materials::PolymerMaterial& mat,
    Real Q,
    Real D0,
    Real D1,
    Real T,
    Real p) const {
  BagleyJunctionResult res{};
  const Real Q_abs = std::abs(Q);
  if (Q_abs <= 1e-30 || D1 <= 1e-12) {
    return res;
  }

  const Real beta_c = (D0 > D1) ? (D0 / D1) : 1.0;
  res.contraction_ratio = beta_c;

  const Real gamma_a = (32.0 * Q_abs) / (kPi * D1 * D1 * D1);
  const Real n_loc = compute_local_power_law_index(mat, gamma_a, T, p);
  const Real rabinowitsch = (3.0 * n_loc + 1.0) / (4.0 * n_loc);
  const Real gamma_w = rabinowitsch * gamma_a;
  const Real eta_w = mat.viscosity(gamma_w, T, p);
  const Real tau_w = eta_w * gamma_w;
  const Real eta_s = tau_w / std::max(gamma_a, 1e-30);

  const Real eta_e = (config_.extensional_viscosity > 0.0)
                         ? config_.extensional_viscosity
                         : (std::max(config_.trouton_ratio, 3.0) * eta_s);

  const Real beta_eval = config_.apply_finite_contraction_factor ? beta_c : 1e9;
  const Real dp_bagley = eval_bagley_power_law(
      tau_w, config_.c1, config_.c2, beta_c, config_.apply_finite_contraction_factor);
  const Real dp_cogswell = eval_cogswell_analytical(gamma_a, eta_s, eta_e, n_loc, beta_eval);

  Real dp_selected = dp_cogswell;
  if (config_.model == BagleyModelType::BagleyPowerLaw) {
    dp_selected = dp_bagley;
  } else if (config_.model == BagleyModelType::EnvelopeMax) {
    dp_selected = std::max(dp_bagley, dp_cogswell);
  }

  // Optimal Cogswell convergence half-angle tan(theta*) = sqrt(2*eta_s*(1-b^-3n)/(eta_e*(1-b^-3)))
  Real theta_deg = 45.0;
  if (beta_c > 1.0 && eta_e > 1e-30) {
    const Real inv_b = 1.0 / beta_eval;
    const Real fs = std::max(1e-30, 1.0 - std::pow(inv_b, 3.0 * n_loc));
    const Real fe = std::max(1e-30, 1.0 - inv_b * inv_b * inv_b);
    const Real tan_theta = std::sqrt((2.0 * eta_s * fs) / (eta_e * fe));
    theta_deg = std::atan(tan_theta) * (180.0 / kPi);
  }

  res.dp_entrance = dp_selected;
  res.dp_bagley = dp_bagley;
  res.dp_cogswell = dp_cogswell;
  res.dp_shear_entry = 0.5 * dp_cogswell;
  res.dp_extensional_entry = 0.5 * dp_cogswell;
  res.apparent_shear_rate = gamma_a;
  res.wall_shear_rate = gamma_w;
  res.wall_shear_stress = tau_w;
  res.shear_viscosity = eta_s;
  res.extensional_viscosity = eta_e;
  res.extensional_stress = 0.375 * (n_loc + 1.0) * dp_cogswell;
  res.extensional_rate = (eta_e > 1e-30) ? (res.extensional_stress / eta_e) : 0.0;
  res.local_power_law_index = n_loc;
  res.convergence_half_angle_deg = theta_deg;
  res.bagley_end_correction = (tau_w > 1e-30) ? (dp_selected / (2.0 * tau_w)) : 0.0;
  return res;
}

BagleyJunctionResult BagleyJunctionModel::evaluate_slit(
    const materials::PolymerMaterial& mat,
    Real Q,
    Real W,
    Real H0,
    Real H1,
    Real T,
    Real p) const {
  BagleyJunctionResult res{};
  const Real Q_abs = std::abs(Q);
  if (Q_abs <= 1e-30 || W <= 1e-12 || H1 <= 1e-12) {
    return res;
  }

  const Real beta_c = (H0 > H1) ? (H0 / H1) : 1.0;
  res.contraction_ratio = beta_c;

  const Real gamma_a = (6.0 * Q_abs) / (W * H1 * H1);
  const Real n_loc = compute_local_power_law_index(mat, gamma_a, T, p);
  const Real rabinowitsch = (2.0 * n_loc + 1.0) / (3.0 * n_loc);
  const Real gamma_w = rabinowitsch * gamma_a;
  const Real eta_w = mat.viscosity(gamma_w, T, p);
  const Real tau_w = eta_w * gamma_w;
  const Real eta_s = tau_w / std::max(gamma_a, 1e-30);
  const Real eta_e = (config_.extensional_viscosity > 0.0)
                         ? config_.extensional_viscosity
                         : (std::max(config_.trouton_ratio, 4.0) * eta_s);

  const Real beta_eval = config_.apply_finite_contraction_factor ? beta_c : 1e9;
  const Real dp_bagley = eval_bagley_power_law(
      tau_w, config_.c1, config_.c2, beta_c, config_.apply_finite_contraction_factor);
  // Planar Cogswell contraction factor: (sqrt(2) / (n+1)) * gamma_a * sqrt(eta_s * eta_e)
  // scaled by finite planar contraction sqrt((1 - b^(-2n)) * (1 - b^(-2))).
  Real dp_cogswell = 0.0;
  if (beta_eval > 1.0 && eta_s > 0.0 && eta_e > 0.0) {
    const Real inv_b = 1.0 / beta_eval;
    const Real fs = std::max(0.0, 1.0 - std::pow(inv_b, 2.0 * n_loc));
    const Real fe = std::max(0.0, 1.0 - inv_b * inv_b);
    dp_cogswell = (std::sqrt(2.0) / (n_loc + 1.0)) * gamma_a * std::sqrt(eta_s * eta_e) *
                  std::sqrt(fs * fe);
  }

  Real dp_selected = dp_cogswell;
  if (config_.model == BagleyModelType::BagleyPowerLaw) {
    dp_selected = dp_bagley;
  } else if (config_.model == BagleyModelType::EnvelopeMax) {
    dp_selected = std::max(dp_bagley, dp_cogswell);
  }

  res.dp_entrance = dp_selected;
  res.dp_bagley = dp_bagley;
  res.dp_cogswell = dp_cogswell;
  res.dp_shear_entry = 0.5 * dp_cogswell;
  res.dp_extensional_entry = 0.5 * dp_cogswell;
  res.apparent_shear_rate = gamma_a;
  res.wall_shear_rate = gamma_w;
  res.wall_shear_stress = tau_w;
  res.shear_viscosity = eta_s;
  res.extensional_viscosity = eta_e;
  res.extensional_stress = 0.5 * (n_loc + 1.0) * dp_cogswell;
  res.extensional_rate = (eta_e > 1e-30) ? (res.extensional_stress / eta_e) : 0.0;
  res.local_power_law_index = n_loc;
  res.convergence_half_angle_deg =
      (eta_e > 1e-30) ? (std::atan(std::sqrt(2.0 * eta_s / eta_e)) * (180.0 / kPi)) : 45.0;
  res.bagley_end_correction = (tau_w > 1e-30) ? (dp_selected / (2.0 * tau_w)) : 0.0;
  return res;
}

BagleyJunctionResult BagleyJunctionModel::evaluate_gate(
    const materials::PolymerMaterial& mat, Real Q, Real T, Real p) const {
  if (config_.is_slit) {
    return evaluate_slit(
        mat, Q, config_.slit_width, config_.upstream_diameter, config_.downstream_diameter, T, p);
  }
  return evaluate_circular(
      mat, Q, config_.upstream_diameter, config_.downstream_diameter, T, p);
}

Real BagleyJunctionModel::upstream_gate_pressure(
    const materials::PolymerMaterial& mat, Real Q, Real T, Real p_cavity_gate) const {
  const auto eval = evaluate_gate(mat, Q, T, p_cavity_gate);
  return p_cavity_gate + eval.dp_entrance;
}

Real BagleyJunctionModel::cavity_effective_gate_pressure(
    const materials::PolymerMaterial& mat,
    Real Q,
    Real T,
    Real p_upstream,
    Real p_ambient) const {
  const auto eval = evaluate_gate(mat, Q, T, p_upstream);
  return std::max(p_ambient, p_upstream - eval.dp_entrance);
}

Real BagleyJunctionModel::gate_pressure_drop_and_tangent(
    const materials::PolymerMaterial& mat,
    Real Q,
    Real T,
    Real p,
    Real& out_ddp_dQ) const {
  const Real Q_abs = std::abs(Q);
  const auto base = evaluate_gate(mat, Q_abs, T, p);
  if (Q_abs <= 1e-20) {
    out_ddp_dQ = 0.0;
    return 0.0;
  }
  const Real dQ = std::max(1e-6 * Q_abs, 1e-14);
  const auto hi = evaluate_gate(mat, Q_abs + dQ, T, p);
  const auto lo = evaluate_gate(mat, std::max(0.0, Q_abs - dQ), T, p);
  const Real span = (Q_abs + dQ) - std::max(0.0, Q_abs - dQ);
  out_ddp_dQ = (span > 1e-30) ? ((hi.dp_entrance - lo.dp_entrance) / span) : 0.0;
  return (Q >= 0.0) ? base.dp_entrance : -base.dp_entrance;
}

// ============================================================================
// 2. Navier-Mooney Wall Slip Model
// ============================================================================

WallSlipModel::WallSlipModel(WallSlipConfig config) : config_(std::move(config)) {}

Real WallSlipModel::slip_velocity(Real tau_w) const {
  return eval_slip_velocity(
      tau_w, config_.beta_s, config_.tau_c, config_.m, config_.max_slip_velocity);
}

WallSlipFaceState WallSlipModel::solve_wall_face(
    Real u_tan_mag, Real eta_f, Real d_wall, Real delta_mag) const {
  WallSlipFaceState st{};
  const Real d_safe = std::max(d_wall, 1e-30);
  const Real eta_safe = std::max(eta_f, 1e-30);
  const Real D_noslip = eta_safe * delta_mag / d_safe;

  if (u_tan_mag <= 1e-18 || config_.beta_s <= 0.0) {
    st.tau_w = eta_safe * u_tan_mag / d_safe;
    st.u_slip = 0.0;
    st.gamma_dot_wall = u_tan_mag / d_safe;
    st.slip_length_eff = 0.0;
    st.tangential_conductance = D_noslip;
    st.is_slipping = false;
    return st;
  }

  const Real tau_noslip = eta_safe * u_tan_mag / d_safe;
  if (tau_noslip <= config_.tau_c) {
    st.tau_w = tau_noslip;
    st.u_slip = 0.0;
    st.gamma_dot_wall = u_tan_mag / d_safe;
    st.slip_length_eff = 0.0;
    st.tangential_conductance = D_noslip;
    st.is_slipping = false;
    return st;
  }

  // Exact closed form for linear Navier slip (m == 1, tau_c == 0) below velocity cap.
  const Real c_visc = d_safe / eta_safe;
  if (config_.tau_c <= 0.0 && std::abs(config_.m - 1.0) <= 1e-12) {
    Real tau = u_tan_mag / (c_visc + config_.beta_s);
    Real us = config_.beta_s * tau;
    if (us > config_.max_slip_velocity) {
      us = config_.max_slip_velocity;
      tau = std::max(0.0, (u_tan_mag - us) / c_visc);
    }
    st.tau_w = tau;
    st.u_slip = us;
    st.gamma_dot_wall = tau / eta_safe;
    st.slip_length_eff = (tau > 1e-30) ? (eta_safe * us / tau) : 0.0;
    st.tangential_conductance = (tau / u_tan_mag) * delta_mag;
    st.is_slipping = (us > 0.0);
    return st;
  }

  // Safeguarded Newton-bisection on strictly monotone g(tau) = c_visc*tau + u_s(tau) - u_tan_mag = 0.
  Real lo = std::max(0.0, config_.tau_c);
  Real hi = tau_noslip;
  Real tau = 0.5 * (lo + hi);

  for (int it = 0; it < 60; ++it) {
    const Real excess = std::max(0.0, tau - config_.tau_c);
    const Real raw_us = (excess > 0.0) ? (config_.beta_s * std::pow(excess, config_.m)) : 0.0;
    const bool capped = (raw_us >= config_.max_slip_velocity);
    const Real us = capped ? config_.max_slip_velocity : raw_us;
    const Real g = c_visc * tau + us - u_tan_mag;

    if (std::abs(g) <= 1e-14 * std::max(u_tan_mag, 1.0) || (hi - lo) <= 1e-14 * std::max(hi, 1.0)) {
      break;
    }

    if (g < 0.0) {
      lo = tau;
    } else {
      hi = tau;
    }

    Real dg = c_visc;
    if (!capped && excess > 1e-30) {
      dg += config_.beta_s * config_.m * std::pow(excess, config_.m - 1.0);
    }
    const Real cand = tau - g / std::max(dg, 1e-30);
    if (cand > lo && cand < hi) {
      tau = cand;
    } else {
      tau = 0.5 * (lo + hi);
    }
  }

  const Real us = slip_velocity(tau);
  st.tau_w = tau;
  st.u_slip = us;
  st.gamma_dot_wall = tau / eta_safe;
  st.slip_length_eff = (tau > 1e-30) ? (eta_safe * us / tau) : 0.0;
  st.tangential_conductance = (tau / u_tan_mag) * delta_mag;
  st.is_slipping = (us > 0.0);
  return st;
}

WallSlipFaceState WallSlipModel::solve_wall_face_coupled(
    const materials::PolymerMaterial& mat,
    Real u_tan_mag,
    Real T_f,
    Real p_f,
    Real d_wall,
    Real delta_mag) const {
  WallSlipFaceState st{};
  const Real d_safe = std::max(d_wall, 1e-30);
  if (u_tan_mag <= 1e-18) {
    const Real eta0 = std::max(mat.viscosity(100.0, T_f, p_f), 1e-30);
    st.tangential_conductance = eta0 * delta_mag / d_safe;
    return st;
  }

  const Real gd_ns = u_tan_mag / d_safe;
  const Real eta_ns = std::max(mat.viscosity(gd_ns, T_f, p_f), 1e-30);
  const Real tau_ns = eta_ns * gd_ns;

  if (config_.beta_s <= 0.0 || tau_ns <= config_.tau_c) {
    st.tau_w = tau_ns;
    st.u_slip = 0.0;
    st.gamma_dot_wall = gd_ns;
    st.slip_length_eff = 0.0;
    st.tangential_conductance = (tau_ns / u_tan_mag) * delta_mag;
    st.is_slipping = false;
    return st;
  }

  // Solve strictly increasing scalar equation:
  //   F(tau) = d_safe * gamma_dot(tau, T_f, p_f) + u_s(tau) - u_tan_mag = 0
  // on [tau_c, tau_ns], where F(tau_c) < 0 and F(tau_ns) > 0.
  Real lo = std::max(0.0, config_.tau_c);
  Real hi = tau_ns;
  for (int it = 0; it < 64; ++it) {
    const Real mid = 0.5 * (lo + hi);
    const Real gd_m = solve_constitutive_shear_rate(mat, mid, T_f, p_f);
    const Real us_m = slip_velocity(mid);
    const Real f_m = d_safe * gd_m + us_m - u_tan_mag;
    if (std::abs(f_m) <= 1e-14 * std::max(u_tan_mag, 1.0) ||
        (hi - lo) <= 1e-14 * std::max(hi, 1.0)) {
      lo = hi = mid;
      break;
    }
    if (f_m < 0.0) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const Real tau = 0.5 * (lo + hi);
  const Real gd = solve_constitutive_shear_rate(mat, tau, T_f, p_f);
  const Real us = slip_velocity(tau);
  const Real eta_eff = (gd > 1e-30) ? (tau / gd) : eta_ns;

  st.tau_w = tau;
  st.u_slip = us;
  st.gamma_dot_wall = gd;
  st.slip_length_eff = (tau > 1e-30) ? (eta_eff * us / tau) : 0.0;
  st.tangential_conductance = (tau / u_tan_mag) * delta_mag;
  st.is_slipping = (us > 0.0);
  return st;
}

Real WallSlipModel::analytical_slit_velocity(Real z, Real H, Real G, Real K, Real n) const {
  const Real half_H = 0.5 * H;
  const Real tau_w = G * half_H;
  const Real u_s = slip_velocity(tau_w);
  const Real inv_n = 1.0 / n;
  const Real pref = (n / (n + 1.0)) * std::pow(G / K, inv_n);
  const Real dist = std::min(std::abs(half_H - z), half_H);
  return u_s + pref * (std::pow(half_H, 1.0 + inv_n) - std::pow(dist, 1.0 + inv_n));
}

SlipPoiseuilleReference WallSlipModel::analytical_slit_poiseuille(
    Real H, Real G, Real K, Real n, int num_points) const {
  SlipPoiseuilleReference ref{};
  const Real half_H = 0.5 * H;
  const Real inv_n = 1.0 / n;
  ref.tau_w = G * half_H;
  ref.u_slip = slip_velocity(ref.tau_w);
  ref.u_avg_noslip =
      (n / (2.0 * n + 1.0)) * std::pow(G / K, inv_n) * std::pow(half_H, 1.0 + inv_n);
  ref.u_avg_slip = ref.u_slip + ref.u_avg_noslip;
  ref.u_max = ref.u_slip + (n / (n + 1.0)) * std::pow(G / K, inv_n) * std::pow(half_H, 1.0 + inv_n);
  ref.flow_rate_boost_ratio =
      (ref.u_avg_noslip > 1e-30) ? (ref.u_avg_slip / ref.u_avg_noslip) : 1.0;

  const int pts = std::max(num_points, 2);
  ref.z.resize(static_cast<size_t>(pts));
  ref.u.resize(static_cast<size_t>(pts));
  for (int i = 0; i < pts; ++i) {
    const Real z = H * static_cast<Real>(i) / static_cast<Real>(pts - 1);
    ref.z[static_cast<size_t>(i)] = z;
    ref.u[static_cast<size_t>(i)] = analytical_slit_velocity(z, H, G, K, n);
  }
  return ref;
}

// ============================================================================
// 3. Sink Mark Depth Predictor
// ============================================================================

SinkMarkPredictor::SinkMarkPredictor(SinkMarkConfig config) : config_(std::move(config)) {}

Real SinkMarkPredictor::inscribed_hot_spot_diameter(
    Real wall_thickness, Real rib_thickness, Real fillet_radius, SinkFeatureType type) {
  const Real H = std::max(wall_thickness, 1e-9);
  if (rib_thickness <= 0.0) return H;
  const Real rf = std::max(0.0, fillet_radius);
  // 3D cylindrical boss traps more radial heat than a 2D planar rib of identical wall thickness.
  const Real t_eff = (type == SinkFeatureType::Boss) ? (1.12 * rib_thickness) : rib_thickness;
  const Real half_t_plus_rf = 0.5 * t_eff + rf;
  return (H * H + 2.0 * H * rf + half_t_plus_rf * half_t_plus_rf) / (H + 2.0 * rf);
}

SinkMarkResult SinkMarkPredictor::predict(
    const materials::PolymerMaterial& mat, const SinkMarkFeature& feature) const {
  SinkMarkResult res{};
  const Real H = std::max(feature.wall_thickness, 1e-9);
  const Real tr = std::max(0.0, feature.rib_thickness);
  const Real rf = std::max(0.0, feature.root_fillet_radius);

  // 1. Inscribed hot-spot circle diameter at rib/boss junction.
  const Real D_hot = inscribed_hot_spot_diameter(H, tr, rf, feature.type);
  res.hot_spot_diameter_m = D_hot;

  // 2. Effective local packing pressure (with optional flow-length attenuation from gate).
  Real p_eff = std::max(feature.local_pressure_Pa, config_.p_ambient_Pa);
  if (feature.apply_gate_distance_loss && feature.gate_distance > 0.0) {
    const Real decay_len = std::max(feature.pressure_decay_l_over_h, 1.0) * H;
    const Real atten = std::exp(-feature.gate_distance / decay_len);
    p_eff = config_.p_ambient_Pa + (p_eff - config_.p_ambient_Pa) * atten;
  }
  res.effective_packing_pressure_Pa = p_eff;

  // 3. Frozen skin thickness at end of packing and remaining molten core diameter.
  Real delta_f = feature.frozen_layer_thickness;
  if (delta_f < 0.0) {
    delta_f = 0.5 * std::clamp(feature.frozen_layer_fraction, 0.0, 0.98) * H;
  }
  delta_f = std::clamp(delta_f, 0.0, 0.49 * D_hot);

  const Real D_core = std::max(0.0, D_hot - 2.0 * delta_f);
  const Real H_core = std::max(0.0, H - 2.0 * delta_f);
  res.molten_core_diameter_m = D_core;

  // 4. Local residual volumetric shrinkage from exact 2-domain Modified Tait pvT.
  const Real v_pack = mat.specific_volume(feature.core_temperature_K, p_eff);
  const Real v_amb = mat.specific_volume(config_.T_ambient_K, config_.p_ambient_Pa);
  const Real Sv = std::max(0.0, (v_pack - v_amb) / std::max(v_pack, 1e-12));
  res.volumetric_shrinkage = Sv;

  if (tr <= 0.0 || D_core <= 0.0 || Sv <= 0.0) {
    return res;
  }

  // 5. Volumetric contraction balance across excess molten hot-spot & rib root,
  //    modulated by solidified show-surface skin bending stiffness ~ (2*delta_f / H)^3.
  const Real excess_junction_area = 0.25 * kPi * std::max(0.0, D_core * D_core - H_core * H_core);
  const Real rib_root_core_area = 0.5 * tr * std::max(0.0, tr - 2.0 * delta_f);
  const Real total_excess_area = excess_junction_area + rib_root_core_area;

  const Real frz_ratio = std::clamp((2.0 * delta_f) / H, 0.0, 1.0);
  const Real skin_compliance = 1.0 / (1.0 + config_.skin_stiffness_coeff *
                                                frz_ratio * frz_ratio * frz_ratio);

  const Real sink_depth_m = (Sv * total_excess_area / std::max(D_hot, 1e-9)) * skin_compliance;
  res.sink_depth_m = sink_depth_m;
  res.sink_depth_um = sink_depth_m * 1e6;
  res.sink_index_pct = 100.0 * (sink_depth_m / H);
  res.visible_on_glossy_surface = (res.sink_depth_um >= 15.0 || res.sink_index_pct >= 0.75);
  res.severe_defect = (res.sink_depth_um >= 50.0 || res.sink_index_pct >= 2.5);
  return res;
}

CavitySinkSummary SinkMarkPredictor::analyze_cavity_state(
    const mesh::HybridMesh& mesh,
    const FVMState& state,
    const materials::PolymerMaterial& mat) const {
  CavitySinkSummary summary{};
  const Index n = mesh.num_cells();
  if (n <= 0) return summary;

  const auto p_h = state.host_p();
  const auto T_h = state.host_T();
  const auto phi_h = state.host_phi();
  const auto frz_h = state.host_frozen();
  const auto& vol = mesh.host_cell_volumes();
  const auto& nz = mesh.host_node_z();

  Real H_nom = config_.nominal_wall_thickness;
  if (H_nom <= 0.0 && !nz.empty()) {
    auto [zmin, zmax] = std::minmax_element(nz.begin(), nz.end());
    H_nom = std::max(*zmax - *zmin, 5e-4);
  }
  if (H_nom <= 0.0) H_nom = 0.0025;

  // Compute volume-weighted post-packing core temperature, pressure, and frozen fraction.
  Real total_filled_vol = 0.0;
  Real molten_vol = 0.0;
  Real frz_vol = 0.0;
  Real p_weighted = 0.0;
  Real T_core_weighted = 0.0;
  Real T_all_weighted = 0.0;
  for (Index c = 0; c < n; ++c) {
    if (phi_h[c] < 0.5) continue;
    const Real Vc = vol[c];
    total_filled_vol += Vc;
    p_weighted += p_h[c] * Vc;
    T_all_weighted += T_h[c] * Vc;
    if (frz_h[c] != 0) {
      frz_vol += Vc;
    } else {
      molten_vol += Vc;
      T_core_weighted += T_h[c] * Vc;
    }
  }

  if (total_filled_vol <= 1e-30) return summary;
  const Real p_avg = p_weighted / total_filled_vol;
  const Real T_core = (molten_vol > 1e-30) ? (T_core_weighted / molten_vol)
                                           : (T_all_weighted / total_filled_vol);
  const Real frz_frac = std::clamp(frz_vol / total_filled_vol, 0.0, 0.95);

  if (!config_.features.empty()) {
    summary.feature_results.reserve(config_.features.size());
    Real sum_um = 0.0;
    for (const auto& base_feat : config_.features) {
      SinkMarkFeature f = base_feat;
      if (f.wall_thickness <= 0.0) f.wall_thickness = H_nom;
      if (f.local_pressure_Pa <= 0.0) f.local_pressure_Pa = p_avg;
      if (f.core_temperature_K <= 0.0) f.core_temperature_K = T_core;
      if (f.frozen_layer_thickness < 0.0 && f.frozen_layer_fraction <= 0.0) {
        f.frozen_layer_fraction = frz_frac;
      }
      const auto r = predict(mat, f);
      summary.max_sink_depth_um = std::max(summary.max_sink_depth_um, r.sink_depth_um);
      summary.max_sink_index_pct = std::max(summary.max_sink_index_pct, r.sink_index_pct);
      sum_um += r.sink_depth_um;
      summary.feature_results.push_back(r);
    }
    summary.mean_sink_depth_um = sum_um / static_cast<Real>(summary.feature_results.size());
  } else {
    SinkMarkFeature f{};
    f.type = SinkFeatureType::Rib;
    f.wall_thickness = H_nom;
    f.rib_thickness = config_.default_rib_ratio * H_nom;
    f.root_fillet_radius = config_.default_fillet_ratio * H_nom;
    f.local_pressure_Pa = p_avg;
    f.core_temperature_K = T_core;
    f.frozen_layer_thickness = -1.0;
    f.frozen_layer_fraction = std::max(frz_frac, 0.25);
    const auto r = predict(mat, f);
    summary.max_sink_depth_um = r.sink_depth_um;
    summary.max_sink_index_pct = r.sink_index_pct;
    summary.mean_sink_depth_um = r.sink_depth_um;
    summary.feature_results.push_back(r);
  }

  return summary;
}

// ============================================================================
// 4. Inertial Jetting Risk & Momentum Inertia Analyzer
// ============================================================================

JettingResult JettingAnalyzer::analyze(
    const materials::PolymerMaterial& mat, const JettingInput& input) {
  JettingResult res{};
  const Real Q = std::abs(input.volume_flow_rate);
  const Real Dg = std::max(input.gate_diameter, 1e-6);
  const Real Wg = std::max(input.gate_width, Dg);
  const Real Hcav = std::max(input.cavity_thickness, 1e-6);
  const Real Lland = std::max(input.gate_land_length, 1e-5);
  const Real Limp = std::max(input.wall_impingement_distance, 0.0);

  const bool is_circular =
      (input.gate_type == GateGeometryType::PinGate ||
       input.gate_type == GateGeometryType::SubmarineGate);

  Real A_gate = 0.0;
  Real D_h = Dg;
  Real gamma_a = 0.0;
  if (is_circular) {
    A_gate = 0.25 * kPi * Dg * Dg;
    D_h = Dg;
    gamma_a = (32.0 * Q) / (kPi * Dg * Dg * Dg);
  } else {
    // Edge / Fan / Tab rectangular slit gate of thickness Dg and width Wg.
    A_gate = Dg * Wg;
    D_h = (2.0 * Dg * Wg) / (Dg + Wg);
    gamma_a = (6.0 * Q) / (Wg * Dg * Dg);
  }

  const Real v_g = Q / std::max(A_gate, 1e-18);
  const Real n_loc = compute_local_power_law_index(mat, gamma_a, input.melt_temp_K, input.pressure_Pa);
  const Real rabinowitsch =
      is_circular ? ((3.0 * n_loc + 1.0) / (4.0 * n_loc)) : ((2.0 * n_loc + 1.0) / (3.0 * n_loc));
  const Real gamma_w = rabinowitsch * gamma_a;
  const Real eta_g = mat.viscosity(gamma_w, input.melt_temp_K, input.pressure_Pa);
  const Real rho = mat.density(input.melt_temp_K, input.pressure_Pa);

  const Real Re_g = (rho * v_g * D_h) / std::max(eta_g, 1e-12);

  // Polymer melt relaxation time lambda: explicit or Cross-WLF zero-shear characteristic time.
  Real lambda = input.relaxation_time_s;
  if (lambda <= 0.0) {
    if (!mat.use_power_law && !mat.use_castro_macosko && mat.cross_wlf.tau_star > 0.0) {
      const Real eta0 = mat.viscosity(0.0, input.melt_temp_K, input.pressure_Pa);
      lambda = std::clamp(eta0 / mat.cross_wlf.tau_star, 1e-4, 2.0);
    } else {
      lambda = 0.05;
    }
  }

  const Real Wi_g = lambda * gamma_w;
  const Real De_g = (lambda * v_g) / Lland;

  // Tanner (1970) viscoelastic extrudate die-swell ratio B = D_swell / D_gate
  // with gate-land stress relaxation attenuation.
  const Real land_relax = std::exp(-Lland / std::max(v_g * lambda * 20.0, 1e-9));
  const Real recoverable_strain = std::min(12.0, std::pow(std::max(Wi_g, 0.0), 0.35) * (0.5 + 0.5 * land_relax));
  const Real B_tanner =
      std::clamp(0.13 + std::pow(1.0 + 0.5 * recoverable_strain * recoverable_strain, 1.0 / 6.0), 1.13, 2.20);

  // Characteristic expanded thickness against cavity thickness H_cav.
  const Real swelled_dim = B_tanner * Dg;
  const Real clearance_ratio = Hcav / std::max(swelled_dim, 1e-9);
  const Real impingement_ratio = Limp / std::max(Dg, 1e-9);

  // Sub-scores in [0, 1]:
  // 1. Expansion gap score: 0 when swelled stream fills cavity (clearance <= 1.0), rises above 1.0.
  const Real gap_score = std::clamp((clearance_ratio - 1.0) / 1.0, 0.0, 1.0);
  // 2. Wall impingement score: 0 when opposing wall/core pin is within 2.5*Dg (breaks jet into fountain).
  const Real imp_score = std::clamp((impingement_ratio - 2.5) / 6.0, 0.0, 1.0);
  // 3. Inertial momentum / gate speed score: combines gate Reynolds number and gate exit speed.
  //    In polymer melts, Re_g >= 0.05..0.5 with v_g >= 2..5 m/s carries enough momentum to jet.
  const Real re_term = std::clamp(std::log10(std::max(Re_g, 1e-6) / 1e-3) / 3.0, 0.0, 1.0);
  const Real vel_term = std::clamp((v_g - 0.5) / 8.0, 0.0, 1.0);
  const Real inertia_index = 0.5 * re_term + 0.5 * vel_term;
  // 4. Viscoelastic jet persistence factor (high De_g -> short land, elastic memory).
  const Real elastic_term = std::clamp(std::log10(std::max(De_g, 1e-3) + 1.0) / 3.0, 0.0, 1.0);

  // Geometric suppression: Fan gates & Tab gates are specifically engineered to decelerate/impinge flow.
  Real gate_shape_factor = 1.0;
  if (input.gate_type == GateGeometryType::FanGate) {
    gate_shape_factor = 0.55;
  } else if (input.gate_type == GateGeometryType::TabGate) {
    gate_shape_factor = 0.50;
  }

  // Jetting requires BOTH unrestrained thickness clearance AND unblocked free-flight AND high inertia.
  const Real geom_gate = gap_score * imp_score;
  const Real raw_risk = geom_gate * (0.75 * inertia_index + 0.25 * elastic_term) * gate_shape_factor;
  const Real risk_index = std::clamp(raw_risk, 0.0, 1.0);

  JettingRiskLevel level = JettingRiskLevel::Low;
  if (risk_index >= 0.65) {
    level = JettingRiskLevel::Severe;
  } else if (risk_index >= 0.40) {
    level = JettingRiskLevel::High;
  } else if (risk_index >= 0.18) {
    level = JettingRiskLevel::Moderate;
  }

  res.gate_velocity = v_g;
  res.gate_hydraulic_diameter = D_h;
  res.gate_shear_rate = gamma_w;
  res.gate_viscosity = eta_g;
  res.gate_reynolds_number = Re_g;
  res.weissenberg_number = Wi_g;
  res.deborah_number = De_g;
  res.die_swell_ratio = B_tanner;
  res.swelled_stream_diameter = swelled_dim;
  res.clearance_ratio = clearance_ratio;
  res.impingement_ratio = impingement_ratio;
  res.momentum_inertia_index = inertia_index;
  res.jetting_risk_index = risk_index;
  res.risk_level = level;
  res.is_jetting_prone = (level == JettingRiskLevel::High || level == JettingRiskLevel::Severe);

  if (res.is_jetting_prone) {
    res.recommendation =
        "Jetting predicted: enlarge gate thickness toward cavity wall (B*D_g >= H_cav), "
        "relocate gate to impinge on an opposing wall/core pin, switch to a fan/tab gate, "
        "or stage a slower initial injection velocity profile across the gate.";
  } else if (level == JettingRiskLevel::Moderate) {
    res.recommendation =
        "Borderline jetting risk: verify initial fill-speed ramp across gate and consider "
        "increasing gate thickness or adding a small flow-deflection tab.";
  } else {
    res.recommendation =
        "Smooth fountain flow expected: swelled melt stream contacts cavity walls or impinges "
        "immediately downstream of the gate.";
  }

  return res;
}

// ============================================================================
// 5. Mold Core Shift Fluid-Structure Interaction (FSI) Solver
// ============================================================================

CoreShiftSolver::CoreShiftSolver(CorePinSpec core) : core_(std::move(core)) {
  if (core_.length <= 0.0 || core_.outer_diameter_base <= 0.0 || core_.outer_diameter_tip <= 0.0 ||
      core_.youngs_modulus <= 0.0 || core_.num_elements < 1) {
    throw std::invalid_argument("CoreShiftSolver requires positive core geometry, modulus, and num_elements >= 1");
  }
}

std::vector<Real> CoreShiftSolver::axial_nodes() const {
  const int n_nodes = core_.num_elements + 1;
  std::vector<Real> s(static_cast<size_t>(n_nodes));
  for (int i = 0; i < n_nodes; ++i) {
    s[static_cast<size_t>(i)] =
        core_.length * static_cast<Real>(i) / static_cast<Real>(core_.num_elements);
  }
  return s;
}

Real CoreShiftSolver::diameter_at(Real s) const {
  const Real xi = std::clamp(s / core_.length, 0.0, 1.0);
  return (1.0 - xi) * core_.outer_diameter_base + xi * core_.outer_diameter_tip;
}

void CoreShiftSolver::section_properties_at(Real s, Real& out_area, Real& out_inertia) const {
  const Real D = diameter_at(s);
  const Real Di = std::clamp(core_.inner_diameter, 0.0, 0.95 * D);
  out_area = 0.25 * kPi * (D * D - Di * Di);
  out_inertia = (kPi / 64.0) * (D * D * D * D - Di * Di * Di * Di);
}

Real CoreShiftSolver::analytical_uniform_load_max_deflection(Real q_uniform) const {
  const Real L = core_.length;
  const Real E = core_.youngs_modulus;
  const Real G = E / (2.0 * (1.0 + core_.poissons_ratio));
  Real A = 0.0, I = 0.0;
  section_properties_at(0.5 * L, A, I);
  const Real D = diameter_at(0.5 * L);
  const Real kappa = cowper_circular_shear_coeff(core_.poissons_ratio, core_.inner_diameter, D);
  const Real q = std::abs(q_uniform);

  Real w_eb = 0.0;
  Real w_shear = 0.0;
  switch (core_.support) {
    case CoreSupportType::Cantilever:
      w_eb = (q * std::pow(L, 4)) / (8.0 * E * I);
      w_shear = (q * L * L) / (2.0 * kappa * G * A);
      break;
    case CoreSupportType::ClampedClamped:
      w_eb = (q * std::pow(L, 4)) / (384.0 * E * I);
      w_shear = (q * L * L) / (8.0 * kappa * G * A);
      break;
    case CoreSupportType::PinnedPinned:
      w_eb = (5.0 * q * std::pow(L, 4)) / (384.0 * E * I);
      w_shear = (q * L * L) / (8.0 * kappa * G * A);
      break;
    case CoreSupportType::ClampedPinned: {
      // Exact Castigliano Timoshenko reaction at pinned end:
      //   R_B = q * L * (3 + Phi_L) / (8 + 2 * Phi_L),  Phi_L = 12 * E * I / (kappa * G * A * L^2)
      const Real phi_L =
          core_.use_timoshenko_shear ? ((12.0 * E * I) / (kappa * G * A * L * L)) : 0.0;
      const Real RB = q * L * (3.0 + phi_L) / (8.0 + 2.0 * phi_L);
      const Real RA = q * L - RB;
      const Real M0 = 0.5 * q * L * L - RB * L;
      auto eval_w = [&](Real x) {
        const Real wb = (0.5 * M0 * x * x - (1.0 / 6.0) * RA * x * x * x +
                         (1.0 / 24.0) * q * x * x * x * x) /
                        (E * I);
        const Real ws = core_.use_timoshenko_shear
                            ? ((RA * x - 0.5 * q * x * x) / (kappa * G * A))
                            : 0.0;
        return wb + ws;
      };
      // Golden-section search on [0, L] for exact unimodal maximum deflection.
      Real a = 0.0, b = L;
      const Real inv_phi = 0.5 * (std::sqrt(5.0) - 1.0);
      for (int it = 0; it < 64; ++it) {
        const Real c = b - inv_phi * (b - a);
        const Real d = a + inv_phi * (b - a);
        if (eval_w(c) < eval_w(d)) {
          a = c;
        } else {
          b = d;
        }
      }
      return eval_w(0.5 * (a + b));
    }
  }
  return w_eb + (core_.use_timoshenko_shear ? w_shear : 0.0);
}

void CoreShiftSolver::solve_beam_plane(
    const std::vector<Real>& q_nodal,
    std::vector<Real>& out_w,
    std::vector<Real>& out_theta,
    Real& out_max_moment) const {
  const int ne = core_.num_elements;
  const int nn = ne + 1;
  const int ndof = 2 * nn;
  const Real Le = core_.length / static_cast<Real>(ne);
  const Real E = core_.youngs_modulus;
  const Real G = E / (2.0 * (1.0 + core_.poissons_ratio));

  std::vector<Real> K(static_cast<size_t>(ndof) * ndof, 0.0);
  std::vector<Real> F(static_cast<size_t>(ndof), 0.0);

  for (int e = 0; e < ne; ++e) {
    const Real sm = (static_cast<Real>(e) + 0.5) * Le;
    Real Ae = 0.0, Ie = 0.0;
    section_properties_at(sm, Ae, Ie);
    const Real De = diameter_at(sm);
    const Real kappa = cowper_circular_shear_coeff(core_.poissons_ratio, core_.inner_diameter, De);

    const Real phi =
        core_.use_timoshenko_shear ? ((12.0 * E * Ie) / (kappa * G * Ae * Le * Le)) : 0.0;
    const Real c = (E * Ie) / ((1.0 + phi) * Le * Le * Le);
    const Real Le2 = Le * Le;

    const Real ke[4][4] = {
        {12.0 * c, 6.0 * Le * c, -12.0 * c, 6.0 * Le * c},
        {6.0 * Le * c, (4.0 + phi) * Le2 * c, -6.0 * Le * c, (2.0 - phi) * Le2 * c},
        {-12.0 * c, -6.0 * Le * c, 12.0 * c, -6.0 * Le * c},
        {6.0 * Le * c, (2.0 - phi) * Le2 * c, -6.0 * Le * c, (4.0 + phi) * Le2 * c},
    };

    const Real q0 = q_nodal[static_cast<size_t>(e)];
    const Real q1 = q_nodal[static_cast<size_t>(e + 1)];
    // Exact Timoshenko/Hermite consistent nodal loads for linear distributed load q(s).
    const Real fe[4] = {
        Le * (7.0 * q0 + 3.0 * q1) / 20.0,
        Le2 * (3.0 * q0 + 2.0 * q1) / 60.0,
        Le * (3.0 * q0 + 7.0 * q1) / 20.0,
        -Le2 * (2.0 * q0 + 3.0 * q1) / 60.0,
    };

    const int dofs[4] = {2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1};
    for (int a = 0; a < 4; ++a) {
      F[static_cast<size_t>(dofs[a])] += fe[a];
      for (int b = 0; b < 4; ++b) {
        K[static_cast<size_t>(dofs[a]) * ndof + dofs[b]] += ke[a][b];
      }
    }
  }

  // Apply exact Dirichlet end-support boundary conditions.
  auto apply_zero_dirichlet = [&](int dof) {
    for (int j = 0; j < ndof; ++j) {
      K[static_cast<size_t>(dof) * ndof + j] = 0.0;
      K[static_cast<size_t>(j) * ndof + dof] = 0.0;
    }
    K[static_cast<size_t>(dof) * ndof + dof] = 1.0;
    F[static_cast<size_t>(dof)] = 0.0;
  };

  switch (core_.support) {
    case CoreSupportType::Cantilever:
      apply_zero_dirichlet(0);  // w(0) = 0
      apply_zero_dirichlet(1);  // theta(0) = 0
      break;
    case CoreSupportType::ClampedPinned:
      apply_zero_dirichlet(0);
      apply_zero_dirichlet(1);
      apply_zero_dirichlet(2 * (nn - 1));  // w(L) = 0
      break;
    case CoreSupportType::ClampedClamped:
      apply_zero_dirichlet(0);
      apply_zero_dirichlet(1);
      apply_zero_dirichlet(2 * (nn - 1));
      apply_zero_dirichlet(2 * (nn - 1) + 1);
      break;
    case CoreSupportType::PinnedPinned:
      apply_zero_dirichlet(0);
      apply_zero_dirichlet(2 * (nn - 1));
      break;
  }

  std::vector<Real> sol;
  solve_dense_linear_system(ndof, K, F, sol);

  out_w.resize(static_cast<size_t>(nn));
  out_theta.resize(static_cast<size_t>(nn));
  for (int i = 0; i < nn; ++i) {
    out_w[static_cast<size_t>(i)] = sol[static_cast<size_t>(2 * i)];
    out_theta[static_cast<size_t>(i)] = sol[static_cast<size_t>(2 * i + 1)];
  }

  // Compute maximum bending moment along core pin from element curvatures & root equilibrium.
  out_max_moment = 0.0;
  for (int e = 0; e < ne; ++e) {
    const Real sm = (static_cast<Real>(e) + 0.5) * Le;
    Real Ae = 0.0, Ie = 0.0;
    section_properties_at(sm, Ae, Ie);
    const Real M_mid = E * Ie * (out_theta[static_cast<size_t>(e + 1)] - out_theta[static_cast<size_t>(e)]) / Le;
    out_max_moment = std::max(out_max_moment, std::abs(M_mid));
  }
  if (core_.support == CoreSupportType::Cantilever) {
    // Exact root bending moment M(0) = integral_0^L s * q(s) ds.
    Real M_root = 0.0;
    for (int e = 0; e < ne; ++e) {
      const Real s0 = static_cast<Real>(e) * Le;
      const Real s1 = s0 + Le;
      const Real q0 = q_nodal[static_cast<size_t>(e)];
      const Real q1 = q_nodal[static_cast<size_t>(e + 1)];
      M_root += (Le / 6.0) * (q0 * (2.0 * s0 + s1) + q1 * (s0 + 2.0 * s1));
    }
    out_max_moment = std::max(out_max_moment, std::abs(M_root));
  }
}

CoreShiftResult CoreShiftSolver::solve_beam(
    const std::vector<Real>& q_x, const std::vector<Real>& q_y) const {
  const int nn = core_.num_elements + 1;
  if (static_cast<int>(q_x.size()) != nn || static_cast<int>(q_y.size()) != nn) {
    throw std::invalid_argument("CoreShiftSolver::solve_beam expects q_x, q_y of size num_elements + 1");
  }

  CoreShiftResult res{};
  res.s = axial_nodes();
  res.q_x = q_x;
  res.q_y = q_y;

  std::vector<Real> theta_x, theta_y;
  Real max_Mx = 0.0, max_My = 0.0;
  solve_beam_plane(q_x, res.delta_x, theta_x, max_Mx);
  solve_beam_plane(q_y, res.delta_y, theta_y, max_My);

  res.wall_plus_x.resize(static_cast<size_t>(nn));
  res.wall_minus_x.resize(static_cast<size_t>(nn));
  res.min_wall_thickness_m = core_.nominal_wall_thickness;
  res.max_wall_thickness_m = core_.nominal_wall_thickness;

  for (int i = 0; i < nn; ++i) {
    const size_t idx = static_cast<size_t>(i);
    const Real dmag = std::hypot(res.delta_x[idx], res.delta_y[idx]);
    res.max_deflection_m = std::max(res.max_deflection_m, dmag);
    res.wall_plus_x[idx] = std::max(0.0, core_.nominal_wall_thickness - res.delta_x[idx]);
    res.wall_minus_x[idx] = core_.nominal_wall_thickness + res.delta_x[idx];
    res.min_wall_thickness_m = std::min(res.min_wall_thickness_m, std::max(0.0, core_.nominal_wall_thickness - dmag));
    res.max_wall_thickness_m = std::max(res.max_wall_thickness_m, core_.nominal_wall_thickness + dmag);
  }

  res.tip_deflection_x_m = res.delta_x.back();
  res.tip_deflection_y_m = res.delta_y.back();
  res.tip_deflection_mag_m = std::hypot(res.tip_deflection_x_m, res.tip_deflection_y_m);
  res.one_way_tip_deflection_m = res.tip_deflection_mag_m;
  res.fsi_amplification_factor = 1.0;

  Real A0 = 0.0, I0 = 0.0;
  section_properties_at(0.0, A0, I0);
  const Real M_res = std::hypot(max_Mx, max_My);
  res.max_bending_stress_Pa = (I0 > 1e-30) ? (M_res * 0.5 * core_.outer_diameter_base / I0) : 0.0;
  res.wall_thickness_variation_pct =
      (core_.nominal_wall_thickness > 1e-30)
          ? (100.0 * res.max_deflection_m / core_.nominal_wall_thickness)
          : 0.0;
  res.converged = true;
  res.fsi_iterations = 1;
  res.fsi_residual = 0.0;
  return res;
}

void CoreShiftSolver::project_fvm_pressure_load(
    const mesh::HybridMesh& mesh,
    const FVMState& state,
    std::vector<Real>& out_q_x,
    std::vector<Real>& out_q_y) const {
  const int nn = core_.num_elements + 1;
  out_q_x.assign(static_cast<size_t>(nn), 0.0);
  out_q_y.assign(static_cast<size_t>(nn), 0.0);

  const Index n_cells = mesh.num_cells();
  if (n_cells <= 0) return;

  Vec3 e1{}, e2{}, e3{};
  build_orthonormal_frame(core_.axis_dir, e1, e2, e3);

  const auto p_h = state.host_p();
  const auto& cx = mesh.host_cell_cx();
  const auto& cy = mesh.host_cell_cy();
  const auto& cz = mesh.host_cell_cz();
  const auto& vol = mesh.host_cell_volumes();

  // Bin cells into axial stations and 4 angular quadrants (+/- e1, +/- e2) around the core pin
  // to integrate circumferential pressure asymmetry q_x = (p_-x - p_+x)*D, q_y = (p_-y - p_+y)*D.
  std::vector<Real> p_px(static_cast<size_t>(nn), 0.0), w_px(static_cast<size_t>(nn), 0.0);
  std::vector<Real> p_mx(static_cast<size_t>(nn), 0.0), w_mx(static_cast<size_t>(nn), 0.0);
  std::vector<Real> p_py(static_cast<size_t>(nn), 0.0), w_py(static_cast<size_t>(nn), 0.0);
  std::vector<Real> p_my(static_cast<size_t>(nn), 0.0), w_my(static_cast<size_t>(nn), 0.0);

  const Real ds = core_.length / static_cast<Real>(core_.num_elements);
  for (Index c = 0; c < n_cells; ++c) {
    const Vec3 r = Vec3{cx[c], cy[c], cz[c]} - core_.base_origin;
    const Real s_coord = dot(r, e3);
    if (s_coord < -0.5 * ds || s_coord > core_.length + 0.5 * ds) continue;

    const Real lx = dot(r, e1);
    const Real ly = dot(r, e2);
    const Real rad = std::hypot(lx, ly);
    const Real R_core = 0.5 * diameter_at(s_coord);
    const Real R_max = R_core + 3.0 * std::max(core_.nominal_wall_thickness, 1e-4);
    if (rad <= 1e-12 || rad > R_max) continue;

    const Real u_s = std::clamp(s_coord / ds, 0.0, static_cast<Real>(core_.num_elements));
    const int i0 = std::min(static_cast<int>(std::floor(u_s)), core_.num_elements - 1);
    const int i1 = i0 + 1;
    const Real frac = std::clamp(u_s - static_cast<Real>(i0), 0.0, 1.0);
    const Real w0 = 1.0 - frac;
    const Real w1 = frac;
    const Real cos_t = lx / rad;
    const Real sin_t = ly / rad;
    const Real vc = vol[c];

    auto add_to_station = [&](int st_idx, Real axial_w) {
      if (axial_w <= 0.0) return;
      const size_t idx = static_cast<size_t>(st_idx);
      const Real wv = axial_w * vc;
      if (cos_t >= 0.0) {
        p_px[idx] += p_h[c] * cos_t * wv;
        w_px[idx] += cos_t * wv;
      } else {
        p_mx[idx] += p_h[c] * (-cos_t) * wv;
        w_mx[idx] += (-cos_t) * wv;
      }
      if (sin_t >= 0.0) {
        p_py[idx] += p_h[c] * sin_t * wv;
        w_py[idx] += sin_t * wv;
      } else {
        p_my[idx] += p_h[c] * (-sin_t) * wv;
        w_my[idx] += (-sin_t) * wv;
      }
    };
    add_to_station(i0, w0);
    add_to_station(i1, w1);
  }

  const auto s_nodes = axial_nodes();
  for (int i = 0; i < nn; ++i) {
    const size_t idx = static_cast<size_t>(i);
    const Real D = diameter_at(s_nodes[idx]);
    if (w_px[idx] > 1e-30 && w_mx[idx] > 1e-30) {
      const Real p_plus = p_px[idx] / w_px[idx];
      const Real p_minus = p_mx[idx] / w_mx[idx];
      // Pressure on -x side pushes core in +x; pressure on +x side pushes core in -x.
      out_q_x[idx] = (p_minus - p_plus) * D;
    }
    if (w_py[idx] > 1e-30 && w_my[idx] > 1e-30) {
      const Real p_plus = p_py[idx] / w_py[idx];
      const Real p_minus = p_my[idx] / w_my[idx];
      out_q_y[idx] = (p_minus - p_plus) * D;
    }
  }
}

CoreShiftResult CoreShiftSolver::solve_fsi_coupled(
    const CoreShiftFSIConfig& fsi_cfg, const LoadCallback& eval_load) const {
  const int nn = core_.num_elements + 1;
  const auto s_nodes = axial_nodes();

  std::vector<Real> dx(static_cast<size_t>(nn), 0.0);
  std::vector<Real> dy(static_cast<size_t>(nn), 0.0);
  std::vector<Real> qx(static_cast<size_t>(nn), 0.0);
  std::vector<Real> qy(static_cast<size_t>(nn), 0.0);

  // Aitken dynamic under-relaxation state for fast, unconditionally stable FSI fixed-point.
  std::vector<Real> prev_rx(static_cast<size_t>(nn), 0.0);
  std::vector<Real> prev_ry(static_cast<size_t>(nn), 0.0);
  Real omega = std::clamp(fsi_cfg.initial_relaxation, 0.05, 1.0);
  bool has_prev_res = false;

  CoreShiftResult result{};
  Real one_way_tip = 0.0;
  Real rel_res = std::numeric_limits<Real>::max();
  bool converged = false;
  int it_done = 0;

  for (int it = 0; it < fsi_cfg.max_fsi_iters; ++it) {
    it_done = it + 1;
    eval_load(s_nodes, dx, dy, qx, qy);
    const auto beam_res = solve_beam(qx, qy);

    if (it == 0) {
      one_way_tip = beam_res.tip_deflection_mag_m;
    }

    std::vector<Real> rx(static_cast<size_t>(nn), 0.0);
    std::vector<Real> ry(static_cast<size_t>(nn), 0.0);
    Real res_sq = 0.0;
    Real norm_sq = 0.0;
    for (int i = 0; i < nn; ++i) {
      const size_t idx = static_cast<size_t>(i);
      rx[idx] = beam_res.delta_x[idx] - dx[idx];
      ry[idx] = beam_res.delta_y[idx] - dy[idx];
      res_sq += rx[idx] * rx[idx] + ry[idx] * ry[idx];
      norm_sq += beam_res.delta_x[idx] * beam_res.delta_x[idx] +
                 beam_res.delta_y[idx] * beam_res.delta_y[idx];
    }

    rel_res = std::sqrt(res_sq) / std::max(std::sqrt(norm_sq), 1e-12);
    if (it >= 1 && rel_res < fsi_cfg.fsi_rel_tol) {
      result = beam_res;
      converged = true;
      break;
    }

    if (fsi_cfg.use_aitken_relaxation && has_prev_res) {
      Real num = 0.0;
      Real den = 0.0;
      for (int i = 0; i < nn; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const Real drx = rx[idx] - prev_rx[idx];
        const Real dry = ry[idx] - prev_ry[idx];
        num += prev_rx[idx] * drx + prev_ry[idx] * dry;
        den += drx * drx + dry * dry;
      }
      if (den > 1e-30) {
        omega = -omega * (num / den);
        omega = std::clamp(omega, 0.05, 1.0);
      }
    }

    const Real max_allowed =
        (1.0 - std::clamp(fsi_cfg.min_wall_gap_ratio, 0.01, 0.5)) * core_.nominal_wall_thickness;
    for (int i = 0; i < nn; ++i) {
      const size_t idx = static_cast<size_t>(i);
      Real nx = dx[idx] + omega * rx[idx];
      Real ny = dy[idx] + omega * ry[idx];
      const Real nmag = std::hypot(nx, ny);
      if (nmag > max_allowed && max_allowed > 0.0) {
        const Real sc = max_allowed / nmag;
        nx *= sc;
        ny *= sc;
      }
      dx[idx] = nx;
      dy[idx] = ny;
    }
    prev_rx = std::move(rx);
    prev_ry = std::move(ry);
    has_prev_res = true;
    result = beam_res;
  }

  result.converged = converged;
  result.fsi_iterations = it_done;
  result.fsi_residual = rel_res;
  result.one_way_tip_deflection_m = one_way_tip;
  result.fsi_amplification_factor =
      (one_way_tip > 1e-15) ? (result.tip_deflection_mag_m / one_way_tip) : 1.0;
  return result;
}

CoreShiftResult CoreShiftSolver::solve_fsi(
    const CoreShiftFSIConfig& fsi_cfg,
    const std::vector<Real>& base_dp_x,
    const std::vector<Real>& base_dp_y) const {
  const int nn = core_.num_elements + 1;
  const Real H0 = std::max(core_.nominal_wall_thickness, 1e-6);
  const Real H_min = std::clamp(fsi_cfg.min_wall_gap_ratio, 0.01, 0.5) * H0;
  const Real p_in = fsi_cfg.inlet_pressure_Pa;
  const Real p_out = fsi_cfg.outlet_pressure_Pa;
  const Real dp_axial = std::max(0.0, p_in - p_out);
  const Real power_exp = 2.0 * std::clamp(fsi_cfg.power_law_index, 0.1, 1.0) + 1.0;

  // Coupled annular Hele-Shaw pressure redistribution along opposite sides (+/- X, +/- Y)
  // of the deflected core pin, combined with any external asymmetric cavity pressure base_dp.
  auto eval_channel_dp = [&](const std::vector<Real>& s,
                             const std::vector<Real>& disp,
                             Real e0,
                             std::vector<Real>& out_dp) {
    out_dp.assign(static_cast<size_t>(nn), 0.0);
    if (dp_axial <= 0.0) return;

    std::vector<Real> R_plus(static_cast<size_t>(nn), 0.0);
    std::vector<Real> R_minus(static_cast<size_t>(nn), 0.0);
    for (int i = 0; i < nn; ++i) {
      const size_t idx = static_cast<size_t>(i);
      const Real shift = disp[idx] + e0;
      const Real h_plus = std::max(H_min, H0 - shift);
      const Real h_minus = std::max(H_min, H0 + shift);
      R_plus[idx] = std::pow(H0 / h_plus, power_exp);
      R_minus[idx] = std::pow(H0 / h_minus, power_exp);
    }

    // Integrate axial hydraulic resistance from gate toward vent.
    std::vector<Real> cum_p(static_cast<size_t>(nn), 0.0);
    std::vector<Real> cum_m(static_cast<size_t>(nn), 0.0);
    if (fsi_cfg.gate_location == CoreGateLocation::TipGated) {
      // Flow from tip (s = L, index nn-1) toward base (s = 0, index 0).
      for (int i = nn - 2; i >= 0; --i) {
        const size_t iu = static_cast<size_t>(i);
        const Real ds = s[iu + 1] - s[iu];
        cum_p[iu] = cum_p[iu + 1] + 0.5 * (R_plus[iu] + R_plus[iu + 1]) * ds;
        cum_m[iu] = cum_m[iu + 1] + 0.5 * (R_minus[iu] + R_minus[iu + 1]) * ds;
      }
      const Real tot_p = std::max(cum_p[0], 1e-30);
      const Real tot_m = std::max(cum_m[0], 1e-30);
      for (int i = 0; i < nn; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const Real p_plus = p_in - dp_axial * (cum_p[idx] / tot_p);
        const Real p_minus = p_in - dp_axial * (cum_m[idx] / tot_m);
        // Net transverse pressure pushing core in +direction is (p_minus - p_plus).
        out_dp[idx] = p_minus - p_plus;
      }
    } else {
      // Flow from base (s = 0) toward tip (s = L).
      for (int i = 1; i < nn; ++i) {
        const size_t iu = static_cast<size_t>(i);
        const Real ds = s[iu] - s[iu - 1];
        cum_p[iu] = cum_p[iu - 1] + 0.5 * (R_plus[iu - 1] + R_plus[iu]) * ds;
        cum_m[iu] = cum_m[iu - 1] + 0.5 * (R_minus[iu - 1] + R_minus[iu]) * ds;
      }
      const Real tot_p = std::max(cum_p.back(), 1e-30);
      const Real tot_m = std::max(cum_m.back(), 1e-30);
      for (int i = 0; i < nn; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const Real p_plus = p_in - dp_axial * (cum_p[idx] / tot_p);
        const Real p_minus = p_in - dp_axial * (cum_m[idx] / tot_m);
        out_dp[idx] = p_minus - p_plus;
      }
    }
  };

  LoadCallback cb = [&](const std::vector<Real>& s,
                        const std::vector<Real>& dx,
                        const std::vector<Real>& dy,
                        std::vector<Real>& qx,
                        std::vector<Real>& qy) {
    std::vector<Real> fsi_dpx, fsi_dpy;
    eval_channel_dp(s, dx, fsi_cfg.initial_eccentricity_x, fsi_dpx);
    eval_channel_dp(s, dy, fsi_cfg.initial_eccentricity_y, fsi_dpy);

    qx.resize(static_cast<size_t>(nn));
    qy.resize(static_cast<size_t>(nn));
    for (int i = 0; i < nn; ++i) {
      const size_t idx = static_cast<size_t>(i);
      const Real D = diameter_at(s[idx]);
      const Real bpx = (idx < base_dp_x.size()) ? base_dp_x[idx] : 0.0;
      const Real bpy = (idx < base_dp_y.size()) ? base_dp_y[idx] : 0.0;
      qx[idx] = (bpx + fsi_dpx[idx]) * D;
      qy[idx] = (bpy + fsi_dpy[idx]) * D;
    }
  };

  return solve_fsi_coupled(fsi_cfg, cb);
}

}  // namespace openmold::fvm
