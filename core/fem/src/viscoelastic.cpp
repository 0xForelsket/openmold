#include <openmold/fem/viscoelastic.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace openmold::fem {

namespace {

// Decompose Voigt engineering strain into volumetric trace and deviatoric part.
inline Real strain_trace(const Vec6& e) noexcept { return e[0] + e[1] + e[2]; }

inline Vec6 strain_dev(const Vec6& e) noexcept {
  const Real m = (e[0] + e[1] + e[2]) / 3.0;
  return {e[0] - m, e[1] - m, e[2] - m, e[3], e[4], e[5]};
}

// 2*G * dev_strain in engineering Voigt notation (note shear components already have factor 2,
// so sigma_ij = G * gamma_ij for i != j and 2*G * e_ii_dev for i == j).
inline Vec6 dev_stress_from_strain(Real G, const Vec6& e_dev) noexcept {
  return {
      2.0 * G * e_dev[0],
      2.0 * G * e_dev[1],
      2.0 * G * e_dev[2],
      G * e_dev[3],
      G * e_dev[4],
      G * e_dev[5],
  };
}

}  // namespace

// ============================================================================
// PronyModel Construction & Evaluators
// ============================================================================

PronyModel PronyModel::make_proportional(
    const Mat66& C0,
    Real g_infinity,
    std::vector<PronyBranch> prony_branches,
    const WLFParams& wlf_params) {
  PronyModel m;
  m.C_0 = C0;
  m.g_inf = g_infinity;
  m.branches = std::move(prony_branches);
  m.wlf = wlf_params;
  m.deviatoric_only = false;
  return m;
}

PronyModel PronyModel::make_isotropic_shear_relaxing(
    Real K_elastic,
    Real G_inf,
    const std::vector<Real>& G_k,
    const std::vector<Real>& tau_k,
    const WLFParams& wlf_params) {
  if (G_k.size() != tau_k.size()) {
    throw std::invalid_argument("PronyModel: G_k and tau_k must have identical lengths");
  }
  Real G0 = G_inf;
  for (Real gk : G_k) G0 += gk;
  if (G0 <= 0.0 || K_elastic <= 0.0) {
    throw std::invalid_argument("PronyModel: moduli must be strictly positive");
  }

  PronyModel m;
  m.deviatoric_only = true;
  m.K_bulk = K_elastic;
  m.G_0 = G0;
  m.g_inf = G_inf / G0;
  m.C_0 = make_isotropic_stiffness_KG(K_elastic, G0);
  m.wlf = wlf_params;
  m.branches.resize(G_k.size());
  for (size_t k = 0; k < G_k.size(); ++k) {
    m.branches[k] = PronyBranch{G_k[k] / G0, tau_k[k]};
  }
  return m;
}

Real PronyModel::shift_factor(Real T) const noexcept {
  if (!wlf.enabled) return 1.0;
  const Real T_eff = std::max(T, wlf.T_freeze);
  const Real dT = T_eff - wlf.T_ref;
  const Real denom = wlf.C2 + dT;
  Real log10_aT = wlf.max_log10_aT;
  if (denom > 1e-6) {
    log10_aT = (-wlf.C1 * dT) / denom;
  }
  log10_aT = std::clamp(log10_aT, wlf.min_log10_aT, wlf.max_log10_aT);
  return std::pow(10.0, log10_aT);
}

Real PronyModel::reduced_time_increment(Real dt, Real T0, Real T1) const noexcept {
  if (dt <= 0.0) return 0.0;
  if (!wlf.enabled) return dt;
  // 2-point Gauss-Legendre quadrature over t in [0, dt] for linear T(s).
  static constexpr Real s1 = 0.5 * (1.0 - 0.57735026918962576451);
  static constexpr Real s2 = 0.5 * (1.0 + 0.57735026918962576451);
  const Real Ta = T0 + s1 * (T1 - T0);
  const Real Tb = T0 + s2 * (T1 - T0);
  const Real a1 = shift_factor(Ta);
  const Real a2 = shift_factor(Tb);
  return 0.5 * dt * (1.0 / a1 + 1.0 / a2);
}

Real PronyModel::relaxation_kernel(Real xi) const noexcept {
  const Real xi_pos = std::max(xi, 0.0);
  Real phi = g_inf;
  for (const auto& br : branches) {
    if (br.tau_k > 0.0) {
      phi += br.g_k * std::exp(-xi_pos / br.tau_k);
    }
  }
  return phi;
}

void PronyModel::exact_exp_factors(Real z, Real& alpha, Real& beta) noexcept {
  if (z <= 0.0) {
    alpha = 1.0;
    beta = 1.0;
    return;
  }
  alpha = std::exp(-z);
  if (z < 1e-4) {
    // Horner evaluation of 1 - z/2 + z^2/6 - z^3/24 + z^4/120 avoids cancellation.
    beta = 1.0 - z * (0.5 - z * ((1.0 / 6.0) - z * ((1.0 / 24.0) - z * (1.0 / 120.0))));
  } else {
    beta = -std::expm1(-z) / z;
  }
}

Mat66 PronyModel::algorithmic_tangent(Real dxi) const noexcept {
  Real sum_gb = 0.0;
  for (const auto& br : branches) {
    if (br.tau_k <= 0.0) continue;
    Real alpha = 1.0, beta = 1.0;
    exact_exp_factors(dxi / br.tau_k, alpha, beta);
    sum_gb += br.g_k * beta;
  }

  if (deviatoric_only) {
    const Real G_alg = G_0 * (g_inf + sum_gb);
    return make_isotropic_stiffness_KG(K_bulk, G_alg);
  }

  const Real factor = g_inf + sum_gb;
  Mat66 C_alg = zero_mat66();
  for (int i = 0; i < 36; ++i) {
    C_alg[i] = factor * C_0[i];
  }
  return C_alg;
}

// ============================================================================
// PronyState & Exact O(1)-Memory Exponential Integration
// ============================================================================

void PronyState::init(size_t num_branches) {
  sigma_inf = zero_vec6();
  q.assign(num_branches, zero_vec6());
  stress = zero_vec6();
  eps_eff = zero_vec6();
  reduced_time = 0.0;
  solidified = false;
  wall_detached = false;
}

void PronyState::reset() {
  sigma_inf = zero_vec6();
  for (auto& qk : q) qk = zero_vec6();
  stress = zero_vec6();
  eps_eff = zero_vec6();
  reduced_time = 0.0;
  solidified = false;
  wall_detached = false;
}

Vec6 prony_step_exact(
    const PronyModel& model,
    PronyState& state,
    Real dxi,
    const Vec6& d_eps_eff) {
  const size_t nb = model.branches.size();
  if (state.q.size() != nb) {
    state.q.assign(nb, zero_vec6());
  }

  const Real dxi_pos = std::max(dxi, 0.0);
  state.reduced_time += dxi_pos;
  state.eps_eff = add6(state.eps_eff, d_eps_eff);

  if (model.deviatoric_only) {
    const Real tr_de = strain_trace(d_eps_eff);
    const Vec6 de_dev = strain_dev(d_eps_eff);

    // Equilibrium stress increment: K_bulk * tr(d_eps) * I + 2 * G_inf * dev(d_eps)
    const Real d_p = model.K_bulk * tr_de;
    const Vec6 d_s_inf = dev_stress_from_strain(model.G_0 * model.g_inf, de_dev);
    state.sigma_inf[0] += d_p + d_s_inf[0];
    state.sigma_inf[1] += d_p + d_s_inf[1];
    state.sigma_inf[2] += d_p + d_s_inf[2];
    state.sigma_inf[3] += d_s_inf[3];
    state.sigma_inf[4] += d_s_inf[4];
    state.sigma_inf[5] += d_s_inf[5];

    // Instantaneous deviatoric stress increment s0_inc = 2 * G_0 * dev(d_eps)
    const Vec6 d_s0 = dev_stress_from_strain(model.G_0, de_dev);

    Vec6 total = state.sigma_inf;
    for (size_t k = 0; k < nb; ++k) {
      const auto& br = model.branches[k];
      Real alpha = 1.0, beta = 1.0;
      if (br.tau_k > 0.0) {
        PronyModel::exact_exp_factors(dxi_pos / br.tau_k, alpha, beta);
      } else {
        alpha = 0.0;
        beta = 0.0;
      }
      const Real coeff = br.g_k * beta;
      for (int c = 0; c < 6; ++c) {
        state.q[k][c] = alpha * state.q[k][c] + coeff * d_s0[c];
        total[c] += state.q[k][c];
      }
    }
    state.stress = total;
    return total;
  }

  // Proportional general anisotropic Prony update:
  //   sigma_inf^{n+1} = sigma_inf^n + g_inf * C_0 : d_eps_eff
  //   q_k^{n+1}       = alpha_k * q_k^n + g_k * beta_k * C_0 : d_eps_eff
  //   sigma^{n+1}     = sigma_inf^{n+1} + sum_k q_k^{n+1}
  const Vec6 d_sig0 = mat66_vec6(model.C_0, d_eps_eff);
  for (int c = 0; c < 6; ++c) {
    state.sigma_inf[c] += model.g_inf * d_sig0[c];
  }

  Vec6 total = state.sigma_inf;
  for (size_t k = 0; k < nb; ++k) {
    const auto& br = model.branches[k];
    Real alpha = 1.0, beta = 1.0;
    if (br.tau_k > 0.0) {
      PronyModel::exact_exp_factors(dxi_pos / br.tau_k, alpha, beta);
    } else {
      alpha = 0.0;
      beta = 0.0;
    }
    const Real coeff = br.g_k * beta;
    for (int c = 0; c < 6; ++c) {
      state.q[k][c] = alpha * state.q[k][c] + coeff * d_sig0[c];
      total[c] += state.q[k][c];
    }
  }

  state.stress = total;
  return total;
}

Vec6 prony_step_nonisothermal(
    const PronyModel& model,
    PronyState& state,
    Real dt,
    Real T0,
    Real T1,
    const Vec6& d_eps_eff) {
  const Real dxi = model.reduced_time_increment(dt, T0, T1);
  return prony_step_exact(model, state, dxi, d_eps_eff);
}

// ============================================================================
// In-Mold Residual Stress Accumulation with Unilateral Mold-Wall Constraints
// ============================================================================

Vec6 in_mold_viscoelastic_step(
    const PronyModel& model,
    PronyState& state,
    const ThermalPackingStep& step,
    const InMoldStressConfig& cfg) {
  const size_t nb = model.branches.size();
  if (state.q.size() != nb) {
    state.init(nb);
  }

  const Real T_mid = 0.5 * (step.T_start + step.T_end);
  const Real p_pack = std::max(step.pressure, 0.0);

  // Above solidification temperature: molten polymer carries purely hydrostatic packing pressure
  // and deviatoric viscoelastic history relaxes instantaneously.
  if (T_mid > cfg.T_solid && !state.solidified) {
    const Vec6 hydro = {-p_pack, -p_pack, -p_pack, 0.0, 0.0, 0.0};
    state.sigma_inf = hydro;
    for (auto& qk : state.q) qk = zero_vec6();
    state.stress = hydro;
    state.wall_detached = false;
    state.reduced_time += model.reduced_time_increment(step.dt, step.T_start, step.T_end);
    return state.stress;
  }

  // Transition into solid state: lock in hydrostatic packing pressure at solidification instant.
  if (!state.solidified) {
    state.solidified = true;
    const Vec6 hydro = {-p_pack, -p_pack, -p_pack, 0.0, 0.0, 0.0};
    state.sigma_inf = hydro;
    for (auto& qk : state.q) qk = zero_vec6();
    state.stress = hydro;
  }

  // Normalize wall-normal vector n and build Voigt normal projector p_n = Voigt(n otimes n).
  const Real n_mag = norm(cfg.wall_normal);
  const Vec3 n = (n_mag > 1e-12) ? (cfg.wall_normal / n_mag) : Vec3{0.0, 0.0, 1.0};
  const Vec6 p_n{
      n.x * n.x,
      n.y * n.y,
      n.z * n.z,
      2.0 * n.y * n.z,
      2.0 * n.x * n.z,
      2.0 * n.x * n.y,
  };

  const Real dxi = model.reduced_time_increment(step.dt, step.T_start, step.T_end);

  // Trial step: mold walls restrain in-plane deformation (d_eps_mech = 0 -> d_eps_eff = -c * d_eps_th).
  const Real c_ip = std::clamp(cfg.in_plane_constraint, 0.0, 1.0);
  const Vec6 d_eps_trial = scale6(-c_ip, step.d_eps_th_sh);

  PronyState trial_state = state;
  const Vec6 sig_trial = prony_step_exact(model, trial_state, dxi, d_eps_trial);

  if (!cfg.unilateral_wall_contact) {
    state = std::move(trial_state);
    return state.stress;
  }

  // Unilateral mold-wall constraint along wall_normal:
  //   - Wall can exert compressive normal reaction (sigma_nn <= -p_pack),
  //   - Wall cannot pull in tension: if sigma_nn_trial > -p_pack, part contracts freely
  //     in the thickness direction until sigma_nn == -p_pack (or 0 when p_pack == 0, detached).
  const Real sig_nn_trial = dot6(p_n, sig_trial);
  const Real sig_nn_target = -p_pack;

  if (sig_nn_trial <= sig_nn_target) {
    // Part remains compressed against the rigid steel mold wall.
    trial_state.wall_detached = false;
    state = std::move(trial_state);
    return state.stress;
  }

  // Exact single-step unilateral release using consistent algorithmic tangent C_alg(dxi).
  const Mat66 C_alg = model.algorithmic_tangent(dxi);
  const Real C_nn = dot6(p_n, mat66_vec6(C_alg, p_n));
  Real d_eps_n = 0.0;
  if (C_nn > 1e-30) {
    d_eps_n = (sig_nn_target - sig_nn_trial) / C_nn;
  }

  const Vec6 d_eps_final = add6(d_eps_trial, scale6(d_eps_n, p_n));
  prony_step_exact(model, state, dxi, d_eps_final);
  state.wall_detached = (p_pack <= 1e-6);
  return state.stress;
}

Vec6 compute_ejection_residual_stress(
    const PronyModel& model,
    const std::vector<ThermalPackingStep>& history,
    const InMoldStressConfig& cfg,
    PronyState* final_state) {
  PronyState state;
  state.init(model.branches.size());
  for (const auto& step : history) {
    in_mold_viscoelastic_step(model, state, step, cfg);
  }
  if (final_state != nullptr) {
    *final_state = state;
  }
  return state.stress;
}

}  // namespace openmold::fem
