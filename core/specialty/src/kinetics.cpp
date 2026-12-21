#include <openmold/specialty/kinetics.hpp>

#include <algorithm>
#include <cmath>

namespace openmold::specialty {

namespace {

template <typename TVal>
std::vector<TVal> copy_view_to_host(const View1D<TVal>& v) {
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
  std::vector<TVal> out(h.extent(0));
  for (size_t i = 0; i < out.size(); ++i) out[i] = h(i);
  return out;
}

/// Scalar phi_1(z) = (exp(z) - 1) / z, cancellation-free for small |z| and overflow-safe.
KOKKOS_INLINE_FUNCTION Real scalar_phi1(Real z) {
  if (Kokkos::abs(z) < 1e-4) {
    return 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)));
  }
  const Real zc = Kokkos::fmin(Kokkos::fmax(z, -80.0), 80.0);
  return Kokkos::expm1(zc) / zc;
}

/// Derivative phi_1'(z) = (exp(z) * (z - 1) + 1) / z^2, cancellation-free for small |z|.
KOKKOS_INLINE_FUNCTION Real scalar_phi1_deriv(Real z) {
  if (Kokkos::abs(z) < 1e-3) {
    return 0.5 + z * (1.0 / 3.0 + z * (0.125 + z * (1.0 / 30.0 + z / 144.0)));
  }
  const Real zc = Kokkos::fmin(Kokkos::fmax(z, -80.0), 80.0);
  return (Kokkos::exp(zc) * (zc - 1.0) + 1.0) / (zc * zc);
}

/// Exact 2x2 matrix action y = phi_1(M) * f for M = [[m00, m01], [m10, m11]].
KOKKOS_INLINE_FUNCTION void apply_phi1_2x2(
    Real m00, Real m01, Real m10, Real m11, Real f0, Real f1, Real& y0, Real& y1) {
  const Real tau = 0.5 * (m00 + m11);
  // Traceless part M0 = M - tau * I
  const Real d00 = 0.5 * (m00 - m11);
  const Real d01 = m01;
  const Real d10 = m10;
  const Real d11 = -d00;
  const Real disc = d00 * d00 + d01 * d10;

  Real c0 = 1.0;  // coefficient of I
  Real c1 = 0.5;  // coefficient of M0

  if (disc > 1e-20) {
    const Real w = Kokkos::sqrt(disc);
    const Real l1 = tau + w;
    const Real l2 = tau - w;
    const Real p1 = scalar_phi1(l1);
    const Real p2 = scalar_phi1(l2);
    c0 = 0.5 * (p1 + p2);
    c1 = 0.5 * (p1 - p2) / w;
  } else if (disc < -1e-20) {
    const Real w = Kokkos::sqrt(-disc);
    const Real r2 = tau * tau + w * w;
    if (r2 < 1e-8) {
      c0 = scalar_phi1(tau);
      c1 = scalar_phi1_deriv(tau);
    } else {
      const Real tc = Kokkos::fmin(Kokkos::fmax(tau, -80.0), 80.0);
      const Real et = Kokkos::exp(tc);
      const Real cw = Kokkos::cos(w);
      const Real sw = Kokkos::sin(w);
      const Real re_em1 = et * cw - 1.0;
      const Real im_em1 = et * sw;
      // phi1(tau + i*w) = (re_em1 + i*im_em1) / (tau + i*w)
      c0 = (tc * re_em1 + w * im_em1) / r2;
      c1 = (tc * im_em1 - w * re_em1) / (w * r2);
    }
  } else {
    c0 = scalar_phi1(tau);
    c1 = scalar_phi1_deriv(tau);
  }

  // (c0 * I + c1 * M0) * f
  y0 = (c0 + c1 * d00) * f0 + (c1 * d01) * f1;
  y1 = (c1 * d10) * f0 + (c0 + c1 * d11) * f1;
}

/// Solve 2x2 linear system (I - gamma*h*J) * k = r.
KOKKOS_INLINE_FUNCTION void solve_2x2_ros(
    Real gh,
    Real j00,
    Real j01,
    Real j10,
    Real j11,
    Real r0,
    Real r1,
    Real& k0,
    Real& k1) {
  const Real a00 = 1.0 - gh * j00;
  const Real a01 = -gh * j01;
  const Real a10 = -gh * j10;
  const Real a11 = 1.0 - gh * j11;
  const Real det = a00 * a11 - a01 * a10;
  if (Kokkos::abs(det) > 1e-30) {
    const Real inv_det = 1.0 / det;
    k0 = (a11 * r0 - a01 * r1) * inv_det;
    k1 = (-a10 * r0 + a00 * r1) * inv_det;
  } else {
    k0 = r0;
    k1 = r1;
  }
}

/// Single-cell device-portable Kamal-Sourour local integrator (ROS2 or Exprb2 with adaptive substepping).
KOKKOS_INLINE_FUNCTION CureLocalResult integrate_kamal_sourour_device(
    const KamalSourourParams& params,
    Real T0,
    Real alpha0,
    Real dt,
    Real rho,
    Real cp,
    Real q_ext_W_m3,
    const CureStepOptions& opts) {
  CureLocalResult res{};
  const Real rho_safe = Kokkos::fmax(rho, 1e-6);
  const Real cp_safe = Kokkos::fmax(cp, 1e-6);
  const Real inv_rho_cp = 1.0 / (rho_safe * cp_safe);
  const Real H_over_cp = opts.adiabatic_coupling ? (params.H_tot / cp_safe) : 0.0;
  const Real q_over_rhocp = opts.adiabatic_coupling ? (q_ext_W_m3 * inv_rho_cp) : 0.0;

  Real T = Kokkos::fmax(T0, 1.0);
  Real a = Kokkos::fmin(Kokkos::fmax(alpha0, 0.0), 1.0);
  const Real a_start = a;

  if (dt <= 0.0) {
    res.T = T;
    res.alpha = a;
    res.Q_cure = 0.0;
    res.dalpha_dt = 0.0;
    res.eps_v_cure = params.volumetric_shrinkage(a);
    res.substeps_used = 0;
    return res;
  }

  // Verwer ROS2 L-stable parameter gamma = 1 - 1/sqrt(2)
  const Real gamma = 1.0 - 0.70710678118654752440;
  const int max_sub = (opts.max_substeps > 0) ? opts.max_substeps : 1;
  const Real max_da = Kokkos::fmax(opts.max_dalpha_substep, 1e-5);
  const Real max_dT = Kokkos::fmax(opts.max_dT_substep, 1e-2);

  Real t_rem = dt;
  int steps = 0;
  while (t_rem > 1e-15 * dt && steps < max_sub) {
    const Real r0 = params.rate(T, a);
    const Real fT0 = H_over_cp * r0 + q_over_rhocp;
    const Real fa0 = r0;

    // Choose safe local substep h based on instantaneous rate & Jacobian scale
    Real h = t_rem;
    if (steps + 1 < max_sub) {
      const Real j10 = params.drate_dT(T, a);
      const Real j11 = params.drate_dalpha(T, a);
      const Real rate_scale = Kokkos::fmax(Kokkos::abs(fa0), 1e-15);
      const Real dT_scale = Kokkos::fmax(Kokkos::abs(fT0), 1e-15);
      Real h_est = t_rem;
      if (rate_scale > 0.0) {
        h_est = Kokkos::fmin(h_est, max_da / rate_scale);
      }
      if (opts.adiabatic_coupling && dT_scale > 0.0) {
        h_est = Kokkos::fmin(h_est, max_dT / dT_scale);
      }
      // Also resolve autocatalytic growth timescale when alpha is small
      const Real growth_rate = Kokkos::abs(H_over_cp * j10 + j11);
      if (growth_rate > 1e-12) {
        h_est = Kokkos::fmin(h_est, 0.25 / growth_rate);
      }
      const Real h_min = t_rem / static_cast<Real>(max_sub - steps);
      h = Kokkos::fmax(h_est, h_min);
      h = Kokkos::fmin(h, t_rem);
    }

    // Exact 2x2 analytical Jacobian of (fT, fa) wrt (T, alpha)
    const Real dR_dT = params.drate_dT(T, a);
    const Real dR_da = params.drate_dalpha(T, a);
    const Real j00 = H_over_cp * dR_dT;
    const Real j01 = H_over_cp * dR_da;
    const Real j10 = dR_dT;
    const Real j11 = dR_da;

    Real T_new = T;
    Real a_new = a;

    if (opts.integrator == CureIntegrator::Rosenbrock2) {
      // Stage 1: (I - gamma*h*J) * k1 = f(y_n)
      Real k1T = 0.0, k1a = 0.0;
      solve_2x2_ros(gamma * h, j00, j01, j10, j11, fT0, fa0, k1T, k1a);

      // Evaluate f(y_n + h*k1)
      const Real T_s = Kokkos::fmax(T + h * k1T, 1.0);
      const Real a_s = Kokkos::fmin(Kokkos::fmax(a + h * k1a, 0.0), 1.0);
      const Real r_s = params.rate(T_s, a_s);
      const Real fT_s = H_over_cp * r_s + q_over_rhocp;
      const Real fa_s = r_s;

      // Stage 2: (I - gamma*h*J) * k2 = f(y_n + h*k1) - 2*k1
      Real k2T = 0.0, k2a = 0.0;
      solve_2x2_ros(
          gamma * h, j00, j01, j10, j11, fT_s - 2.0 * k1T, fa_s - 2.0 * k1a, k2T, k2a);

      T_new = T + h * (1.5 * k1T + 0.5 * k2T);
      a_new = a + h * (1.5 * k1a + 0.5 * k2a);
    } else {
      // Closed-form 2x2 Exponential Rosenbrock-Euler: y_{n+1} = y_n + h * phi_1(h * J_n) * f(y_n)
      Real dT_step = 0.0, da_step = 0.0;
      apply_phi1_2x2(h * j00, h * j01, h * j10, h * j11, fT0, fa0, dT_step, da_step);
      T_new = T + h * dT_step;
      a_new = a + h * da_step;
    }

    // Clamp alpha strictly to [0, 1] and maintain exact adiabatic energy balance on clamp
    const Real a_clamped = Kokkos::fmin(Kokkos::fmax(a_new, 0.0), 1.0);
    if (opts.adiabatic_coupling && a_clamped != a_new) {
      T_new += H_over_cp * (a_clamped - a_new);
    }
    T = Kokkos::fmax(T_new, 1.0);
    a = a_clamped;
    t_rem -= h;
    ++steps;
  }

  const Real dalpha_dt = (a - a_start) / dt;
  res.T = T;
  res.alpha = a;
  res.dalpha_dt = dalpha_dt;
  res.Q_cure = rho_safe * params.H_tot * dalpha_dt;
  res.eps_v_cure = params.volumetric_shrinkage(a);
  res.substeps_used = steps;
  return res;
}

/// Single-cell device-portable Nakamura + FIC log-hazard integrator.
KOKKOS_INLINE_FUNCTION CrystallizationLocalResult integrate_nakamura_fic_device(
    const NakamuraFICParams& params,
    Real T0,
    Real u0,
    Real psi_fic0,
    Real gamma_dot,
    Real dt,
    Real rho,
    Real cp,
    Real q_ext_W_m3,
    const CrystallizationStepOptions& opts) {
  CrystallizationLocalResult res{};
  const Real rho_safe = Kokkos::fmax(rho, 1e-6);
  const Real cp_safe = Kokkos::fmax(cp, 1e-6);
  const Real u_start = Kokkos::fmax(u0, 0.0);
  const Real chi_r_start = params.u_to_chi_r(u_start);
  const Real chi_start = params.chi_inf * chi_r_start;
  const Real gd = Kokkos::fmax(gamma_dot, 0.0);

  if (dt <= 0.0) {
    res.u = u_start;
    res.chi_r = chi_r_start;
    res.chi = chi_start;
    res.psi_fic = Kokkos::fmax(psi_fic0, 0.0);
    res.T = T0;
    res.Q_cryst = 0.0;
    res.E_mod = params.modulus(chi_start, T0);
    res.eps_v_cryst = params.volumetric_shrinkage(chi_start);
    return res;
  }

  // Exact exponential integrator for viscoelastic FIC chain-stretch precursor:
  //   d(psi)/dt = S_fic - psi / lambda  =>  psi^{n+1} = exp(-z)*psi^n + lambda*S_fic*(1 - exp(-z))
  const Real lambda_0 = params.fic_relaxation_time(T0);
  const Real gd_norm = (params.gamma_dot_ref > 0.0) ? (gd / params.gamma_dot_ref) : 0.0;
  const Real S_fic = gd_norm * gd_norm;
  const Real z_fic = dt / lambda_0;
  const Real exp_neg_z = (z_fic < 80.0) ? Kokkos::exp(-z_fic) : 0.0;
  const Real one_minus_exp = (z_fic < 80.0) ? (-Kokkos::expm1(-z_fic)) : 1.0;
  const Real psi_new = Kokkos::fmax(exp_neg_z * Kokkos::fmax(psi_fic0, 0.0) + lambda_0 * S_fic * one_minus_exp, 0.0);
  const Real psi_mid = 0.5 * (Kokkos::fmax(psi_fic0, 0.0) + psi_new);

  const Real T_base = T0 + (opts.latent_heat_coupling ? (q_ext_W_m3 * dt / (rho_safe * cp_safe)) : 0.0);
  const Real L_over_cp = opts.latent_heat_coupling ? (params.delta_Hf * params.chi_inf / cp_safe) : 0.0;

  Real T_est = T_base;
  Real u_new = u_start;
  Real chi_r_new = chi_r_start;

  const int n_iters = (opts.latent_heat_coupling && opts.latent_heat_iters > 1) ? opts.latent_heat_iters : 1;
  for (int it = 0; it < n_iters; ++it) {
    const Real T_mid = 0.5 * (T0 + T_est);
    const Real K_mid = params.effective_rate(T_mid, gd, psi_mid);
    // Exact singularity-free log-hazard advance: u^{n+1} = u^n + dt * K_eff >= 0
    u_new = u_start + dt * K_mid;
    chi_r_new = params.u_to_chi_r(u_new);
    if (opts.latent_heat_coupling) {
      const Real dchi_r = chi_r_new - chi_r_start;
      const Real T_target = T_base + L_over_cp * dchi_r;
      // Under-relax slightly only if latent heat feedback is steep
      T_est = 0.7 * T_target + 0.3 * T_est;
    }
  }

  // Final exact conservative temperature update matching exact dchi
  if (opts.latent_heat_coupling) {
    T_est = T_base + L_over_cp * (chi_r_new - chi_r_start);
  } else {
    T_est = T0;
  }

  const Real chi_new = params.chi_inf * chi_r_new;
  const Real Q_cryst = rho_safe * params.delta_Hf * (chi_new - chi_start) / dt;

  res.u = u_new;
  res.chi_r = chi_r_new;
  res.chi = chi_new;
  res.psi_fic = psi_new;
  res.T = T_est;
  res.Q_cryst = Q_cryst;
  res.E_mod = params.modulus(chi_new, T_est);
  res.eps_v_cryst = params.volumetric_shrinkage(chi_new);
  return res;
}

/// Conservative bounded upwind scalar advection on HybridMesh with automatic outflow-CFL subcycling.
void advect_scalar_upwind(
    const mesh::HybridMesh& mesh,
    const View1D<Real>& face_vol_flux,
    Real dt,
    Real inflow_val,
    View1D<Real>& phi) {
  if (dt <= 0.0 || face_vol_flux.extent(0) == 0) return;
  const Index n_cells = mesh.num_cells();
  if (n_cells == 0) return;

  auto cf_off = mesh.cell_face_offsets;
  auto cf_ids = mesh.cell_faces;
  auto cf_sgn = mesh.cell_face_signs;
  auto f_own = mesh.face_owner;
  auto f_nei = mesh.face_neighbor;
  auto vol = mesh.cell_vol;

  // Compute max outflow CFL across all cells
  Real max_co = 0.0;
  Kokkos::parallel_reduce(
      "specialty::max_outflow_cfl",
      n_cells,
      KOKKOS_LAMBDA(const Index c, Real& lmax) {
        Real out_flux = 0.0;
        for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
          const Index fid = cf_ids(k);
          const Real gf = static_cast<Real>(cf_sgn(k)) * face_vol_flux(fid);
          if (gf > 0.0) out_flux += gf;
        }
        const Real co = (out_flux * dt) / Kokkos::fmax(vol(c), 1e-30);
        if (co > lmax) lmax = co;
      },
      Kokkos::Max<Real>(max_co));

  const int n_sub = std::max(1, static_cast<int>(std::ceil(max_co / 0.85)));
  const Real dt_sub = dt / static_cast<Real>(n_sub);

  View1D<Real> phi_tmp("specialty_adv_tmp", n_cells);
  for (int s = 0; s < n_sub; ++s) {
    auto src = phi;
    auto dst = phi_tmp;
    Kokkos::parallel_for(
        "specialty::upwind_advect", n_cells, KOKKOS_LAMBDA(const Index c) {
          const Real pc = src(c);
          Real net_flux = 0.0;
          Real div_u = 0.0;
          for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
            const Index fid = cf_ids(k);
            const Real gf = static_cast<Real>(cf_sgn(k)) * face_vol_flux(fid);
            div_u += gf;
            const Index own = f_own(fid);
            const Index nei = f_nei(fid);
            Real p_face = pc;
            if (nei >= 0) {
              const Index other = (own == c) ? nei : own;
              p_face = (gf >= 0.0) ? pc : src(other);
            } else {
              p_face = (gf >= 0.0) ? pc : inflow_val;
            }
            net_flux += gf * p_face;
          }
          // Bounded advective form (exact conservation when div_u == 0)
          dst(c) = pc - (dt_sub / Kokkos::fmax(vol(c), 1e-30)) * (net_flux - div_u * pc);
        });
    Kokkos::deep_copy(phi, phi_tmp);
  }
}

}  // namespace

// ============================================================================
// CureFieldState methods
// ============================================================================

void CureFieldState::allocate(Index n_cells) {
  num_cells = n_cells;
  alpha = View1D<Real>("cure_alpha", n_cells);
  T = View1D<Real>("cure_T", n_cells);
  Q_cure = View1D<Real>("cure_Q", n_cells);
  eta = View1D<Real>("cure_eta", n_cells);
  eps_v_cure = View1D<Real>("cure_eps_v", n_cells);
  gelled = View1D<uint8_t>("cure_gelled", n_cells);
  initialize(423.15, 0.0);
}

void CureFieldState::initialize(Real T0, Real alpha0) {
  const Real a0 = std::clamp(alpha0, 0.0, 1.0);
  auto a_v = alpha;
  auto T_v = T;
  auto Q_v = Q_cure;
  auto e_v = eta;
  auto ev_v = eps_v_cure;
  auto g_v = gelled;
  Kokkos::parallel_for(
      "cure::init", num_cells, KOKKOS_LAMBDA(const Index c) {
        a_v(c) = a0;
        T_v(c) = T0;
        Q_v(c) = 0.0;
        e_v(c) = 100.0;
        ev_v(c) = 0.0;
        g_v(c) = uint8_t{0};
      });
}

std::vector<Real> CureFieldState::host_alpha() const { return copy_view_to_host(alpha); }
std::vector<Real> CureFieldState::host_T() const { return copy_view_to_host(T); }
std::vector<Real> CureFieldState::host_Q_cure() const { return copy_view_to_host(Q_cure); }
std::vector<Real> CureFieldState::host_eta() const { return copy_view_to_host(eta); }
std::vector<Real> CureFieldState::host_eps_v_cure() const { return copy_view_to_host(eps_v_cure); }

CureLocalResult integrate_kamal_sourour_local(
    const KamalSourourParams& params,
    Real T0,
    Real alpha0,
    Real dt,
    Real rho,
    Real cp,
    Real q_ext_W_m3,
    const CureStepOptions& opts) {
  return integrate_kamal_sourour_device(params, T0, alpha0, dt, rho, cp, q_ext_W_m3, opts);
}

void advance_kamal_sourour_fvm(
    const mesh::HybridMesh& mesh,
    const KamalSourourParams& params,
    const materials::PolymerMaterial& mat,
    const View1D<Real>& face_vol_flux,
    const View1D<Real>& gamma_dot,
    Real dt,
    CureFieldState& state,
    const CureStepOptions& opts,
    bool advect_temperature) {
  const Index n_cells = mesh.num_cells();
  if (n_cells == 0 || dt <= 0.0) return;

  const bool has_flux = (face_vol_flux.extent(0) == static_cast<size_t>(mesh.num_faces()));
  const bool has_gd = (gamma_dot.extent(0) == static_cast<size_t>(n_cells));

  auto reaction_substep = [&](Real dt_r, bool accumulate_q) {
    auto a_v = state.alpha;
    auto T_v = state.T;
    auto Q_v = state.Q_cure;
    auto eta_v = state.eta;
    auto ev_v = state.eps_v_cure;
    auto g_v = state.gelled;
    Kokkos::parallel_for(
        "cure::reaction_substep", n_cells, KOKKOS_LAMBDA(const Index c) {
          const Real Tc = T_v(c);
          const Real ac = a_v(c);
          const Real rho_c = mat.density(Tc, 0.0);
          const Real cp_c = mat.cp(Tc);
          const Real gd_c = has_gd ? gamma_dot(c) : 0.0;
          const CureLocalResult r =
              integrate_kamal_sourour_device(params, Tc, ac, dt_r, rho_c, cp_c, 0.0, opts);
          T_v(c) = r.T;
          a_v(c) = r.alpha;
          Q_v(c) = accumulate_q ? (0.5 * (Q_v(c) + r.Q_cure)) : r.Q_cure;
          ev_v(c) = r.eps_v_cure;
          eta_v(c) = params.castro_macosko_viscosity(mat.castro_macosko, gd_c, r.T, r.alpha);
          g_v(c) = (r.alpha >= params.alpha_gel) ? uint8_t{1} : uint8_t{0};
        });
  };

  if (!has_flux) {
    reaction_substep(dt, false);
    return;
  }

  // Strang splitting: 0.5*dt reaction -> dt advection -> 0.5*dt reaction
  reaction_substep(0.5 * dt, false);
  advect_scalar_upwind(mesh, face_vol_flux, dt, opts.inflow_alpha, state.alpha);
  if (advect_temperature) {
    advect_scalar_upwind(mesh, face_vol_flux, dt, mat.T_melt_ref, state.T);
  }
  reaction_substep(0.5 * dt, true);
}

KamalSourourParams make_benchmark_epoxy_cure() {
  KamalSourourParams p;
  // Standard epoxy molding compound (EMC) parameters (SI units)
  p.A1 = 2.0e4;
  p.E1 = 5.6e4;
  p.A2 = 1.5e6;
  p.E2 = 5.8e4;
  p.m = 1.0;
  p.n = 1.5;
  p.H_tot = 3.2e5;     // 320 kJ/kg
  p.rho_ref = 1850.0;  // Filled EMC density
  p.cp_ref = 1200.0;   // J/(kg*K) -> adiabatic dT = 266.67 K
  p.alpha_gel = 0.35;
  p.vol_shrinkage_max = 0.035;
  return p;
}

// ============================================================================
// CrystallizationFieldState methods
// ============================================================================

void CrystallizationFieldState::allocate(Index n_cells) {
  num_cells = n_cells;
  u = View1D<Real>("cryst_u", n_cells);
  chi_r = View1D<Real>("cryst_chi_r", n_cells);
  chi = View1D<Real>("cryst_chi", n_cells);
  psi_fic = View1D<Real>("cryst_psi_fic", n_cells);
  T = View1D<Real>("cryst_T", n_cells);
  Q_cryst = View1D<Real>("cryst_Q", n_cells);
  E_mod = View1D<Real>("cryst_E", n_cells);
  eps_v_cryst = View1D<Real>("cryst_eps_v", n_cells);
  initialize(473.15, 0.0, 0.0);
}

void CrystallizationFieldState::initialize(Real T0, Real u0, Real psi_fic0) {
  const Real u_clamped = std::max(u0, 0.0);
  const Real psi_clamped = std::max(psi_fic0, 0.0);
  auto u_v = u;
  auto cr_v = chi_r;
  auto c_v = chi;
  auto p_v = psi_fic;
  auto T_v = T;
  auto Q_v = Q_cryst;
  auto E_v = E_mod;
  auto ev_v = eps_v_cryst;
  Kokkos::parallel_for(
      "cryst::init", num_cells, KOKKOS_LAMBDA(const Index c) {
        u_v(c) = u_clamped;
        cr_v(c) = 0.0;
        c_v(c) = 0.0;
        p_v(c) = psi_clamped;
        T_v(c) = T0;
        Q_v(c) = 0.0;
        E_v(c) = 1.0e9;
        ev_v(c) = 0.0;
      });
}

std::vector<Real> CrystallizationFieldState::host_u() const { return copy_view_to_host(u); }
std::vector<Real> CrystallizationFieldState::host_chi_r() const { return copy_view_to_host(chi_r); }
std::vector<Real> CrystallizationFieldState::host_chi() const { return copy_view_to_host(chi); }
std::vector<Real> CrystallizationFieldState::host_T() const { return copy_view_to_host(T); }
std::vector<Real> CrystallizationFieldState::host_Q_cryst() const { return copy_view_to_host(Q_cryst); }
std::vector<Real> CrystallizationFieldState::host_E_mod() const { return copy_view_to_host(E_mod); }
std::vector<Real> CrystallizationFieldState::host_eps_v_cryst() const {
  return copy_view_to_host(eps_v_cryst);
}

CrystallizationLocalResult integrate_nakamura_fic_local(
    const NakamuraFICParams& params,
    Real T0,
    Real u0,
    Real psi_fic0,
    Real gamma_dot,
    Real dt,
    Real rho,
    Real cp,
    Real q_ext_W_m3,
    const CrystallizationStepOptions& opts) {
  return integrate_nakamura_fic_device(
      params, T0, u0, psi_fic0, gamma_dot, dt, rho, cp, q_ext_W_m3, opts);
}

void advance_nakamura_fic_fvm(
    const mesh::HybridMesh& mesh,
    const NakamuraFICParams& params,
    const materials::PolymerMaterial& mat,
    const View1D<Real>& face_vol_flux,
    const View1D<Real>& gamma_dot,
    Real dt,
    CrystallizationFieldState& state,
    const CrystallizationStepOptions& opts,
    bool advect_temperature) {
  const Index n_cells = mesh.num_cells();
  if (n_cells == 0 || dt <= 0.0) return;

  const bool has_flux = (face_vol_flux.extent(0) == static_cast<size_t>(mesh.num_faces()));
  const bool has_gd = (gamma_dot.extent(0) == static_cast<size_t>(n_cells));

  auto reaction_substep = [&](Real dt_r, bool accumulate_q) {
    auto u_v = state.u;
    auto cr_v = state.chi_r;
    auto c_v = state.chi;
    auto p_v = state.psi_fic;
    auto T_v = state.T;
    auto Q_v = state.Q_cryst;
    auto E_v = state.E_mod;
    auto ev_v = state.eps_v_cryst;
    Kokkos::parallel_for(
        "cryst::reaction_substep", n_cells, KOKKOS_LAMBDA(const Index c) {
          const Real Tc = T_v(c);
          const Real uc = u_v(c);
          const Real psic = p_v(c);
          const Real rho_c = mat.density(Tc, 0.0);
          const Real cp_c = mat.cp(Tc);
          const Real gd_c = has_gd ? gamma_dot(c) : 0.0;
          const CrystallizationLocalResult r = integrate_nakamura_fic_device(
              params, Tc, uc, psic, gd_c, dt_r, rho_c, cp_c, 0.0, opts);
          u_v(c) = r.u;
          cr_v(c) = r.chi_r;
          c_v(c) = r.chi;
          p_v(c) = r.psi_fic;
          T_v(c) = r.T;
          Q_v(c) = accumulate_q ? (0.5 * (Q_v(c) + r.Q_cryst)) : r.Q_cryst;
          E_v(c) = r.E_mod;
          ev_v(c) = r.eps_v_cryst;
        });
  };

  if (!has_flux) {
    reaction_substep(dt, false);
    return;
  }

  reaction_substep(0.5 * dt, false);
  advect_scalar_upwind(mesh, face_vol_flux, dt, opts.inflow_u, state.u);
  advect_scalar_upwind(mesh, face_vol_flux, dt, opts.inflow_psi_fic, state.psi_fic);
  if (advect_temperature) {
    advect_scalar_upwind(mesh, face_vol_flux, dt, mat.T_melt_ref, state.T);
  }
  reaction_substep(0.5 * dt, true);
}

NakamuraFICParams make_benchmark_pa66_cryst() {
  NakamuraFICParams p;
  p.n_A = 3.0;
  p.chi_inf = 0.38;
  p.delta_Hf = 1.9e5;
  p.rho_ref = 1140.0;
  p.cp_ref = 2100.0;
  p.K0 = 2.0e5;
  p.U_star = 6270.0;
  p.Kg = 2.4e5;
  p.T_m0 = 553.15;      // 280 C
  p.T_g = 323.15;       // 50 C
  p.T_inf_offset = 30.0;
  p.beta_fic = 1.2;
  p.gamma_dot_ref = 100.0;
  p.p_fic = 1.0;
  p.alpha_fic = 0.35;
  p.lambda_fic_ref = 0.4;
  p.T_ref_fic = 493.15;
  p.E_fic_relax = 4.2e4;
  p.E_amorphous_glassy = 1.8e9;
  p.E_amorphous_rubbery = 3.0e7;
  p.dT_glass = 15.0;
  p.E_crystalline = 1.2e10;
  p.halpin_tsai_zeta = 2.0;
  p.delta_v_cryst = 9.0e-5;
  p.v_ref = 8.8e-4;
  return p;
}

NakamuraFICParams make_benchmark_pp_cryst() {
  NakamuraFICParams p;
  p.n_A = 3.0;
  p.chi_inf = 0.48;
  p.delta_Hf = 2.07e5;
  p.rho_ref = 905.0;
  p.cp_ref = 2200.0;
  p.K0 = 8.0e5;
  p.U_star = 6270.0;
  p.Kg = 2.1e5;
  p.T_m0 = 463.15;      // 190 C
  p.T_g = 263.15;       // -10 C
  p.T_inf_offset = 30.0;
  p.beta_fic = 1.5;
  p.gamma_dot_ref = 50.0;
  p.p_fic = 1.0;
  p.alpha_fic = 0.40;
  p.lambda_fic_ref = 0.6;
  p.T_ref_fic = 413.15;
  p.E_fic_relax = 3.8e4;
  p.E_amorphous_glassy = 1.1e9;
  p.E_amorphous_rubbery = 1.5e7;
  p.dT_glass = 12.0;
  p.E_crystalline = 8.5e9;
  p.halpin_tsai_zeta = 2.0;
  p.delta_v_cryst = 1.05e-4;
  p.v_ref = 1.1e-3;
  return p;
}

}  // namespace openmold::specialty
