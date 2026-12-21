#pragma once

#include <openmold/common/types.hpp>

#include <string>

namespace openmold::materials {

/// Cross-WLF viscosity constitutive parameters (SI units).
/// eta_0(T, p) = D1 * exp(-A1 * (T - T*(p)) / (A2(p) + (T - T*(p))))
/// T*(p) = D2 + D3 * p,  A2(p) = A2_tilde + D3 * p
/// eta(gamma_dot, T, p) = eta_0 / (1 + (eta_0 * gamma_dot / tau_star)^(1 - n))
struct CrossWLFParams {
  Real n{0.3};
  Real tau_star{5e4};
  Real D1{1e11};
  Real D2{373.15};
  Real D3{0.0};
  Real A1{25.0};
  Real A2_tilde{51.6};
  Real T_no_flow{413.15};
  Real eta_max{1e7};
};

/// Castro-Macosko reactive thermoset viscosity parameters (SI units).
/// eta_0(T) = B * exp(Tb / T)
/// eta(gamma_dot, T, alpha) =
///   (eta_0 / (1 + (eta_0 * gamma_dot / tau_star)^(1 - n))) * (alpha_g / (alpha_g - alpha))^(C1 + C2 * alpha)
struct CastroMacoskoParams {
  Real n{0.5};
  Real tau_star{1e4};
  Real B{1e-4};
  Real Tb{8000.0};
  Real alpha_g{0.35};
  Real C1{2.0};
  Real C2{1.0};
  Real eta_max{1e7};
};

/// 2-Domain Modified Tait pvT equation-of-state parameters (SI units).
/// v(T, p) = v0(T) * [1 - C * ln(1 + p / B(T))] + vt(T, p),  C = 0.0894
/// T_t(p) = b5 + b6 * p,  T_bar = T - b5
struct Tait2DomainParams {
  Real b5{373.15};
  Real b6{1.5e-7};
  Real b1m{9.5e-4};
  Real b2m{6.0e-7};
  Real b3m{1.5e8};
  Real b4m{4.0e-3};
  Real b1s{9.1e-4};
  Real b2s{3.0e-7};
  Real b3s{2.5e8};
  Real b4s{2.5e-3};
  Real b7{0.0};
  Real b8{0.0};
  Real b9{0.0};
};

/// Device-portable piecewise-linear tabulated thermal properties (SI units).
struct ThermalTable {
  static constexpr int MAX_PTS = 16;
  int n_cp{1};
  int n_k{1};
  Real cp_T[MAX_PTS]{300.0};
  Real cp_val[MAX_PTS]{2000.0};
  Real k_T[MAX_PTS]{300.0};
  Real k_val[MAX_PTS]{0.2};

  KOKKOS_INLINE_FUNCTION
  static Real eval_table(const Real* T_arr, const Real* val_arr, int n, Real T, Real fallback) {
    if (n <= 0) return fallback;
    if (n == 1 || T <= T_arr[0]) return val_arr[0];
    const int last = (n <= MAX_PTS) ? (n - 1) : (MAX_PTS - 1);
    if (T >= T_arr[last]) return val_arr[last];
    for (int i = 0; i < last; ++i) {
      if (T <= T_arr[i + 1]) {
        const Real dT = T_arr[i + 1] - T_arr[i];
        if (dT <= 0.0) return val_arr[i];
        const Real w = (T - T_arr[i]) / dT;
        return val_arr[i] + w * (val_arr[i + 1] - val_arr[i]);
      }
    }
    return val_arr[last];
  }

  KOKKOS_INLINE_FUNCTION Real eval_cp(Real T) const {
    return eval_table(cp_T, cp_val, n_cp, T, 2000.0);
  }

  KOKKOS_INLINE_FUNCTION Real eval_k(Real T) const {
    return eval_table(k_T, k_val, n_k, T, 0.2);
  }
};

/// Trivially copyable, GPU-portable Open Polymer Material Standard (OPMS) runtime model.
struct PolymerMaterial {
  static constexpr Real TAIT_C = 0.0894;

  CrossWLFParams cross_wlf;
  CastroMacoskoParams castro_macosko;
  Tait2DomainParams tait;
  ThermalTable thermal;
  Real T_melt_ref{513.15};
  Real T_mold_ref{333.15};
  Real T_eject{363.15};
  bool use_power_law{false};
  Real pl_K{1000.0};
  Real pl_n{1.0};
  bool use_castro_macosko{false};

  KOKKOS_INLINE_FUNCTION Real viscosity(Real shear_rate, Real T, Real p, Real cure_alpha = 0.0) const {
    const Real gd = Kokkos::fmax(shear_rate, 0.0);

    if (use_power_law) {
      if (pl_n == 1.0) {
        return Kokkos::fmax(pl_K, 1e-9);
      }
      const Real gd_eff = Kokkos::fmax(gd, 1e-12);
      const Real eta = pl_K * Kokkos::pow(gd_eff, pl_n - 1.0);
      return Kokkos::fmin(Kokkos::fmax(eta, 1e-9), cross_wlf.eta_max);
    }

    if (use_castro_macosko) {
      const Real alpha = Kokkos::fmax(cure_alpha, 0.0);
      if (alpha >= castro_macosko.alpha_g - 1e-6) {
        return castro_macosko.eta_max;
      }
      const Real T_eff = Kokkos::fmax(T, 1.0);
      const Real exp_arg = Kokkos::fmin(castro_macosko.Tb / T_eff, 100.0);
      const Real eta0 = castro_macosko.B * Kokkos::exp(exp_arg);

      Real denom = 1.0;
      if (gd > 0.0 && castro_macosko.tau_star > 0.0) {
        const Real ratio = (eta0 * gd) / castro_macosko.tau_star;
        denom = 1.0 + Kokkos::pow(ratio, 1.0 - castro_macosko.n);
      }
      const Real gel_ratio = castro_macosko.alpha_g / (castro_macosko.alpha_g - alpha);
      const Real gel_exp = castro_macosko.C1 + castro_macosko.C2 * alpha;
      const Real gel_factor = Kokkos::pow(gel_ratio, gel_exp);
      const Real eta = (eta0 / denom) * gel_factor;
      return Kokkos::fmin(Kokkos::fmax(eta, 1e-9), castro_macosko.eta_max);
    }

    // Default: Cross-WLF thermoplastic viscosity
    if (T <= cross_wlf.T_no_flow) {
      return cross_wlf.eta_max;
    }

    const Real p_eff = Kokkos::fmax(p, 0.0);
    const Real T_star = cross_wlf.D2 + cross_wlf.D3 * p_eff;
    const Real A2 = cross_wlf.A2_tilde + cross_wlf.D3 * p_eff;
    const Real dT = T - T_star;
    const Real wlf_denom = A2 + dT;
    if (wlf_denom <= 1e-6) {
      return cross_wlf.eta_max;
    }

    const Real wlf_arg = -cross_wlf.A1 * dT / wlf_denom;
    Real eta0 = cross_wlf.eta_max;
    if (wlf_arg < 100.0) {
      const Real clamped_arg = Kokkos::fmax(wlf_arg, -200.0);
      eta0 = cross_wlf.D1 * Kokkos::exp(clamped_arg);
    }

    Real eta = eta0;
    if (gd > 0.0 && cross_wlf.tau_star > 0.0) {
      const Real ratio = (eta0 * gd) / cross_wlf.tau_star;
      eta = eta0 / (1.0 + Kokkos::pow(ratio, 1.0 - cross_wlf.n));
    }
    return Kokkos::fmin(Kokkos::fmax(eta, 1e-9), cross_wlf.eta_max);
  }

  KOKKOS_INLINE_FUNCTION Real specific_volume(Real T, Real p) const {
    const Real p_eff = Kokkos::fmax(p, 0.0);
    const Real T_t = tait.b5 + tait.b6 * p_eff;
    const Real T_bar = T - tait.b5;

    Real v0 = 0.0;
    Real B = 1.0;
    Real vt = 0.0;

    if (T > T_t) {
      v0 = tait.b1m + tait.b2m * T_bar;
      const Real arg = Kokkos::fmax(Kokkos::fmin(-tait.b4m * T_bar, 50.0), -50.0);
      B = tait.b3m * Kokkos::exp(arg);
      vt = 0.0;
    } else {
      v0 = tait.b1s + tait.b2s * T_bar;
      const Real arg = Kokkos::fmax(Kokkos::fmin(-tait.b4s * T_bar, 50.0), -50.0);
      B = tait.b3s * Kokkos::exp(arg);
      if (tait.b7 != 0.0) {
        const Real vt_arg = Kokkos::fmax(Kokkos::fmin(tait.b8 * T_bar - tait.b9 * p_eff, 50.0), -100.0);
        vt = tait.b7 * Kokkos::exp(vt_arg);
      }
    }

    const Real B_safe = Kokkos::fmax(B, 1.0);
    const Real v = v0 * (1.0 - TAIT_C * Kokkos::log(1.0 + p_eff / B_safe)) + vt;
    return Kokkos::fmax(v, 1e-6);
  }

  KOKKOS_INLINE_FUNCTION Real density(Real T, Real p) const {
    return 1.0 / specific_volume(T, p);
  }

  /// Isothermal compressibility psi = (drho / dp)_T = -rho^2 * (dv / dp)_T [kg / (m^3 * Pa)]
  KOKKOS_INLINE_FUNCTION Real compressibility_drho_dp(Real T, Real p) const {
    const Real p_eff = Kokkos::fmax(p, 0.0);
    const Real T_t = tait.b5 + tait.b6 * p_eff;
    const Real T_bar = T - tait.b5;

    Real v0 = 0.0;
    Real B = 1.0;
    Real vt = 0.0;
    Real dvt_dp = 0.0;

    if (T > T_t) {
      v0 = tait.b1m + tait.b2m * T_bar;
      const Real arg = Kokkos::fmax(Kokkos::fmin(-tait.b4m * T_bar, 50.0), -50.0);
      B = tait.b3m * Kokkos::exp(arg);
    } else {
      v0 = tait.b1s + tait.b2s * T_bar;
      const Real arg = Kokkos::fmax(Kokkos::fmin(-tait.b4s * T_bar, 50.0), -50.0);
      B = tait.b3s * Kokkos::exp(arg);
      if (tait.b7 != 0.0) {
        const Real vt_arg = Kokkos::fmax(Kokkos::fmin(tait.b8 * T_bar - tait.b9 * p_eff, 50.0), -100.0);
        vt = tait.b7 * Kokkos::exp(vt_arg);
        dvt_dp = -tait.b9 * vt;
      }
    }

    const Real B_safe = Kokkos::fmax(B, 1.0);
    const Real v = Kokkos::fmax(v0 * (1.0 - TAIT_C * Kokkos::log(1.0 + p_eff / B_safe)) + vt, 1e-6);
    const Real rho = 1.0 / v;
    const Real dv_dp = -(v0 * TAIT_C) / (B_safe + p_eff) + dvt_dp;
    return -rho * rho * dv_dp;
  }

  /// Volumetric thermal expansion coefficient beta = -(1/rho)*(drho/dT)_p = (1/v)*(dv/dT)_p [1/K]
  KOKKOS_INLINE_FUNCTION Real thermal_expansion_beta(Real T, Real p) const {
    const Real p_eff = Kokkos::fmax(p, 0.0);
    const Real T_t = tait.b5 + tait.b6 * p_eff;
    const Real T_bar = T - tait.b5;

    Real v0 = 0.0;
    Real b2 = 0.0;
    Real b4 = 0.0;
    Real B = 1.0;
    Real vt = 0.0;
    Real dvt_dT = 0.0;

    if (T > T_t) {
      v0 = tait.b1m + tait.b2m * T_bar;
      b2 = tait.b2m;
      b4 = tait.b4m;
      const Real arg = Kokkos::fmax(Kokkos::fmin(-tait.b4m * T_bar, 50.0), -50.0);
      B = tait.b3m * Kokkos::exp(arg);
    } else {
      v0 = tait.b1s + tait.b2s * T_bar;
      b2 = tait.b2s;
      b4 = tait.b4s;
      const Real arg = Kokkos::fmax(Kokkos::fmin(-tait.b4s * T_bar, 50.0), -50.0);
      B = tait.b3s * Kokkos::exp(arg);
      if (tait.b7 != 0.0) {
        const Real vt_arg = Kokkos::fmax(Kokkos::fmin(tait.b8 * T_bar - tait.b9 * p_eff, 50.0), -100.0);
        vt = tait.b7 * Kokkos::exp(vt_arg);
        dvt_dT = tait.b8 * vt;
      }
    }

    const Real B_safe = Kokkos::fmax(B, 1.0);
    const Real factor = 1.0 - TAIT_C * Kokkos::log(1.0 + p_eff / B_safe);
    const Real v = Kokkos::fmax(v0 * factor + vt, 1e-6);
    const Real dv_dT = b2 * factor - (v0 * TAIT_C * b4 * p_eff) / (B_safe + p_eff) + dvt_dT;
    return dv_dT / v;
  }

  KOKKOS_INLINE_FUNCTION Real cp(Real T) const {
    return thermal.eval_cp(T);
  }

  KOKKOS_INLINE_FUNCTION Real thermal_conductivity(Real T) const {
    return thermal.eval_k(T);
  }
};

/// Load an Open Polymer Material Standard (opms.v1) JSON file from disk.
PolymerMaterial load_opms_json(const std::string& filepath);

/// Factory helpers for standard benchmark resins and analytical verification fluids.
PolymerMaterial make_generic_abs();
PolymerMaterial make_generic_pp();
PolymerMaterial make_power_law_fluid(Real K, Real n, Real rho, Real cp_val, Real k_val);

}  // namespace openmold::materials
