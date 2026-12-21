#pragma once

#include <openmold/common/types.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/mesh.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace openmold::specialty {

/// Universal gas constant R_u [J / (mol * K)].
inline constexpr Real R_GAS = 8.314462618;

// ============================================================================
// 1. Kamal-Sourour Thermoset Cure Kinetics
// ============================================================================

/// Kamal-Sourour autocatalytic thermoset cure parameters (SI units).
///   d(alpha)/dt + u . grad(alpha) = (K1(T) + K2(T) * alpha^m) * (1 - alpha)^n
///   K_i(T) = A_i * exp(-E_i / (R_u * T))
struct KamalSourourParams {
  Real A1{1.5e4};             ///< Pre-exponential factor for primary reaction [1/s]
  Real E1{5.5e4};             ///< Activation energy for K1 [J/mol]
  Real A2{2.0e6};             ///< Pre-exponential factor for autocatalytic reaction [1/s]
  Real E2{6.0e4};             ///< Activation energy for K2 [J/mol]
  Real m{1.0};                ///< Autocatalytic reaction order [-]
  Real n{1.5};                ///< Remaining-monomer reaction order [-]
  Real H_tot{3.5e5};          ///< Total exothermic heat of reaction [J/kg]
  Real rho_ref{1200.0};       ///< Reference density [kg/m^3] (fallback if Tait not used)
  Real cp_ref{1500.0};        ///< Reference specific heat [J/(kg*K)]
  Real alpha_gel{0.35};       ///< Gelation conversion threshold [-]
  Real vol_shrinkage_max{0.04};  ///< Total chemical volumetric cure shrinkage at alpha=1 [-]

  /// Evaluate Arrhenius rate constant K1(T) [1/s].
  KOKKOS_INLINE_FUNCTION Real K1(Real T) const {
    const Real T_safe = Kokkos::fmax(T, 1.0);
    const Real arg = Kokkos::fmax(-E1 / (R_GAS * T_safe), -200.0);
    return A1 * Kokkos::exp(arg);
  }

  /// Evaluate Arrhenius rate constant K2(T) [1/s].
  KOKKOS_INLINE_FUNCTION Real K2(Real T) const {
    const Real T_safe = Kokkos::fmax(T, 1.0);
    const Real arg = Kokkos::fmax(-E2 / (R_GAS * T_safe), -200.0);
    return A2 * Kokkos::exp(arg);
  }

  /// Evaluate Kamal-Sourour cure rate R_KS(T, alpha) = (K1 + K2 * alpha^m) * (1 - alpha)^n [1/s].
  KOKKOS_INLINE_FUNCTION Real rate(Real T, Real alpha) const {
    const Real a = Kokkos::fmin(Kokkos::fmax(alpha, 0.0), 1.0);
    if (a >= 1.0) return 0.0;
    const Real k1 = K1(T);
    const Real k2 = K2(T);
    const Real a_m = (a <= 0.0) ? ((m == 0.0) ? 1.0 : 0.0) : Kokkos::pow(a, m);
    const Real oma_n = Kokkos::pow(1.0 - a, n);
    return (k1 + k2 * a_m) * oma_n;
  }

  /// Exact partial derivative dR_KS / dT [1 / (s * K)].
  KOKKOS_INLINE_FUNCTION Real drate_dT(Real T, Real alpha) const {
    const Real a = Kokkos::fmin(Kokkos::fmax(alpha, 0.0), 1.0);
    if (a >= 1.0) return 0.0;
    const Real T_safe = Kokkos::fmax(T, 1.0);
    const Real inv_RT2 = 1.0 / (R_GAS * T_safe * T_safe);
    const Real dK1_dT = K1(T_safe) * E1 * inv_RT2;
    const Real dK2_dT = K2(T_safe) * E2 * inv_RT2;
    const Real a_m = (a <= 0.0) ? ((m == 0.0) ? 1.0 : 0.0) : Kokkos::pow(a, m);
    const Real oma_n = Kokkos::pow(1.0 - a, n);
    return (dK1_dT + dK2_dT * a_m) * oma_n;
  }

  /// Exact partial derivative dR_KS / d(alpha) [1/s] (smoothly guarded near alpha=0,1).
  KOKKOS_INLINE_FUNCTION Real drate_dalpha(Real T, Real alpha) const {
    const Real a = Kokkos::fmin(Kokkos::fmax(alpha, 0.0), 1.0);
    if (a >= 1.0 - 1e-15) return 0.0;
    const Real k1 = K1(T);
    const Real k2 = K2(T);
    const Real oma = Kokkos::fmax(1.0 - a, 1e-15);
    const Real oma_n = Kokkos::pow(oma, n);
    const Real oma_nm1 = Kokkos::pow(oma, n - 1.0);

    Real a_m = 0.0;
    Real d_am = 0.0;
    if (a > 0.0) {
      a_m = Kokkos::pow(a, m);
      d_am = m * Kokkos::pow(Kokkos::fmax(a, 1e-15), m - 1.0);
    } else if (m == 0.0) {
      a_m = 1.0;
      d_am = 0.0;
    } else if (m == 1.0) {
      a_m = 0.0;
      d_am = 1.0;
    } else if (m < 1.0) {
      a_m = 0.0;
      d_am = m * Kokkos::pow(1e-12, m - 1.0);
    }
    return k2 * d_am * oma_n - n * (k1 + k2 * a_m) * oma_nm1;
  }

  /// Total chemical volumetric cure shrinkage strain eps_v^cure(alpha) <= 0 [-].
  KOKKOS_INLINE_FUNCTION Real volumetric_shrinkage(Real alpha) const {
    const Real a = Kokkos::fmin(Kokkos::fmax(alpha, 0.0), 1.0);
    return -vol_shrinkage_max * a;
  }

  /// Post-gelation solid volumetric cure shrinkage strain (uncompensated by packing) [-].
  KOKKOS_INLINE_FUNCTION Real post_gel_volumetric_shrinkage(Real alpha) const {
    const Real a = Kokkos::fmin(Kokkos::fmax(alpha, 0.0), 1.0);
    if (a <= alpha_gel || alpha_gel >= 1.0) return 0.0;
    return -vol_shrinkage_max * (a - alpha_gel);
  }

  /// Specific volume coupled with cure shrinkage: v_eff = v_base * (1 + eps_v^cure).
  KOKKOS_INLINE_FUNCTION Real specific_volume_with_cure(
      const materials::PolymerMaterial& mat, Real T, Real p, Real alpha) const {
    const Real v_base = mat.specific_volume(T, p);
    return Kokkos::fmax(v_base * (1.0 + volumetric_shrinkage(alpha)), 1e-6);
  }

  /// Castro-Macosko thermoset viscosity coupled directly to conversion alpha [Pa*s].
  KOKKOS_INLINE_FUNCTION Real castro_macosko_viscosity(
      const materials::CastroMacoskoParams& cm, Real shear_rate, Real T, Real alpha) const {
    const Real gd = Kokkos::fmax(shear_rate, 0.0);
    const Real a = Kokkos::fmax(alpha, 0.0);
    if (a >= cm.alpha_g - 1e-6) {
      return cm.eta_max;
    }
    const Real T_eff = Kokkos::fmax(T, 1.0);
    const Real exp_arg = Kokkos::fmin(cm.Tb / T_eff, 100.0);
    const Real eta0 = cm.B * Kokkos::exp(exp_arg);
    Real denom = 1.0;
    if (gd > 0.0 && cm.tau_star > 0.0) {
      const Real ratio = (eta0 * gd) / cm.tau_star;
      denom = 1.0 + Kokkos::pow(ratio, 1.0 - cm.n);
    }
    const Real gel_ratio = cm.alpha_g / (cm.alpha_g - a);
    const Real gel_factor = Kokkos::pow(gel_ratio, cm.C1 + cm.C2 * a);
    const Real eta = (eta0 / denom) * gel_factor;
    return Kokkos::fmin(Kokkos::fmax(eta, 1e-9), cm.eta_max);
  }
};

/// Local stiff integrator selection for Kamal-Sourour (T, alpha) ODE.
enum class CureIntegrator {
  Rosenbrock2,           ///< L-stable Verwer 2-stage Rosenbrock (ROS2, exact linear invariant!)
  ExponentialRosenbrock2 ///< Exact 2x2 closed-form phi_1(dt * J) Exponential Rosenbrock (exprb2)
};

struct CureStepOptions {
  CureIntegrator integrator{CureIntegrator::Rosenbrock2};
  bool adiabatic_coupling{true};    ///< Couple exothermic dT/dt = (H_tot/cp)*dalpha/dt
  int max_substeps{64};             ///< Max adaptive local substeps per macro step
  Real max_dalpha_substep{0.01};    ///< Target conversion change per substep for <0.1% accuracy
  Real max_dT_substep{2.5};         ///< Target temperature rise [K] per substep
  Real inflow_alpha{0.0};           ///< Gate/inflow conversion boundary condition
};

struct CureLocalResult {
  Real T{300.0};
  Real alpha{0.0};
  Real Q_cure{0.0};          ///< Step-averaged exothermic heat rate rho * H_tot * dalpha/dt [W/m^3]
  Real dalpha_dt{0.0};       ///< Step-averaged conversion rate [1/s]
  Real eps_v_cure{0.0};      ///< Total chemical volumetric shrinkage strain [-]
  int substeps_used{1};
};

/// Cell-centered Kokkos state for 3D FVM thermoset curing.
struct CureFieldState {
  Index num_cells{0};
  View1D<Real> alpha;        ///< Degree of cure in [0, 1]
  View1D<Real> T;            ///< Temperature [K]
  View1D<Real> Q_cure;       ///< Exothermic heat generation rate [W/m^3]
  View1D<Real> eta;          ///< Castro-Macosko viscosity [Pa*s]
  View1D<Real> eps_v_cure;   ///< Chemical volumetric shrinkage strain [-]
  View1D<uint8_t> gelled;    ///< 1 if alpha >= alpha_gel, else 0

  CureFieldState() = default;
  explicit CureFieldState(Index n_cells) { allocate(n_cells); }

  void allocate(Index n_cells);
  void initialize(Real T0, Real alpha0 = 0.0);

  std::vector<Real> host_alpha() const;
  std::vector<Real> host_T() const;
  std::vector<Real> host_Q_cure() const;
  std::vector<Real> host_eta() const;
  std::vector<Real> host_eps_v_cure() const;
};

/// Stiff 0D/cell-local Kamal-Sourour ODE solver (isothermal or adiabatic/exothermic).
/// Uses Verwer L-stable 2-stage Rosenbrock (ROS2) or closed-form 2x2 Exponential Rosenbrock.
/// Guarantees exact adiabatic enthalpy conservation T - T0 = (H_tot / cp) * (alpha - alpha0)
/// when q_ext == 0 and cp is constant.
CureLocalResult integrate_kamal_sourour_local(
    const KamalSourourParams& params,
    Real T0,
    Real alpha0,
    Real dt,
    Real rho,
    Real cp,
    Real q_ext_W_m3 = 0.0,
    const CureStepOptions& opts = {});

/// Advance coupled 3D FVM thermoset cure PDE on HybridMesh by timestep dt using Strang splitting:
///   1. Half-step stiff local ROS2 / Exprb2 cure + exothermic heat release
///   2. Conservative bounded upwind advection of alpha (and T if advect_temperature)
///   3. Half-step stiff local ROS2 / Exprb2 cure + exothermic heat release
/// Updates Q_cure, Castro-Macosko viscosity eta, volumetric cure shrinkage, and gelation flag.
void advance_kamal_sourour_fvm(
    const mesh::HybridMesh& mesh,
    const KamalSourourParams& params,
    const materials::PolymerMaterial& mat,
    const View1D<Real>& face_vol_flux,  ///< Volumetric face flux G_f = u_f . S_f [m^3/s]
    const View1D<Real>& gamma_dot,      ///< Cell shear rate [1/s] (may be empty -> 0)
    Real dt,
    CureFieldState& state,
    const CureStepOptions& opts = {},
    bool advect_temperature = true);

/// Factory preset for a benchmark epoxy molding compound (EMC).
KamalSourourParams make_benchmark_epoxy_cure();

// ============================================================================
// 2. Semi-Crystalline Nakamura + Flow-Induced Crystallization (FIC) Kinetics
// ============================================================================

/// Semi-crystalline Nakamura + Hoffman-Lauritzen + FIC parameters (SI units).
/// Singularity-free Log-Hazard Transformation (FUNDAMENTAL_SPEEDUPS.md Section 3.2):
///   u = [-ln(1 - chi_r)]^(1/n_A)  <=>  chi_r = 1 - exp(-u^n_A)
///   du/dt + v . grad(u) = K_eff(T, gamma_dot, psi_fic) >= 0
struct NakamuraFICParams {
  Real n_A{3.0};              ///< Avrami exponent (typically 2.0 - 4.0) [-]
  Real chi_inf{0.42};         ///< Maximum ultimate equilibrium crystallinity [-]
  Real delta_Hf{1.9e5};       ///< Latent heat of fusion for 100% crystal [J/kg]
  Real rho_ref{1140.0};       ///< Reference density [kg/m^3]
  Real cp_ref{2100.0};        ///< Reference specific heat [J/(kg*K)]

  // Hoffman-Lauritzen quiescent rate K_q(T) = K0 * exp(-U_star / (R*(T - T_inf))) * exp(-Kg / (T * dT * f))
  Real K0{1.2e6};             ///< Pre-exponential growth/nucleation factor [1/s]
  Real U_star{6270.0};        ///< Activation energy for chain transport [J/mol]
  Real Kg{2.2e5};             ///< Secondary nucleation constant [K^2]
  Real T_m0{553.15};          ///< Equilibrium melting temperature [K]
  Real T_g{323.15};           ///< Glass transition temperature [K]
  Real T_inf_offset{30.0};    ///< Vogel temperature offset: T_inf = T_g - T_inf_offset [K]

  // Optional constant isothermal rate override (for exact analytical Avrami V&V)
  bool use_constant_K{false};
  Real K_const{0.0};

  // Flow-Induced Crystallization (FIC) enhancement:
  //   K_eff = K_q(T) * (1 + beta_fic * (gamma_dot / gamma_dot_ref)^p_fic + alpha_fic * psi_fic)
  //   d(psi_fic)/dt = (gamma_dot / gamma_dot_ref)^2 - psi_fic / lambda_fic(T)
  Real beta_fic{0.8};         ///< Instantaneous shear-rate FIC coefficient [-]
  Real gamma_dot_ref{100.0};  ///< Reference shear rate [1/s]
  Real p_fic{1.0};            ///< Shear-rate FIC exponent [-]
  Real alpha_fic{0.25};       ///< Precursor chain-stretch FIC weight [-]
  Real lambda_fic_ref{0.5};   ///< Chain-stretch relaxation time at T_ref_fic [s]
  Real T_ref_fic{480.0};      ///< Reference temperature for FIC relaxation [K]
  Real E_fic_relax{4.0e4};    ///< Arrhenius activation energy for relaxation time [J/mol]

  // Crystallinity-dependent mechanical modulus E(chi, T) (Halpin-Tsai 2-phase model)
  Real E_amorphous_glassy{1.6e9};  ///< Glassy amorphous modulus (T << T_g) [Pa]
  Real E_amorphous_rubbery{2.5e7}; ///< Rubbery amorphous modulus (T >> T_g) [Pa]
  Real dT_glass{15.0};             ///< Glass-transition smoothing half-width [K]
  Real E_crystalline{1.2e10};      ///< Pure crystalline lamellar modulus [Pa]
  Real halpin_tsai_zeta{2.0};      ///< Halpin-Tsai reinforcement geometry factor [-]

  // Solid specific-volume shift due to crystallization: v(T, p, chi) = v_base - chi * delta_v_cryst
  Real delta_v_cryst{9.5e-5};      ///< Specific-volume contraction per unit crystallinity [m^3/kg]
  Real v_ref{9.0e-4};              ///< Reference specific volume for volumetric strain [m^3/kg]

  // Crystallinity viscosity coupling f_chi(chi) = 1 + A_chi * (chi / chi_crit)^p_chi
  Real A_chi_visc{100.0};
  Real chi_crit_visc{0.15};
  Real p_chi_visc{3.0};
  Real eta_max{1e7};

  /// Exact forward log-hazard mapping: chi_r in [0, 1) -> u = [-ln(1 - chi_r)]^(1/n_A) >= 0.
  KOKKOS_INLINE_FUNCTION Real chi_r_to_u(Real chi_r) const {
    const Real cr = Kokkos::fmin(Kokkos::fmax(chi_r, 0.0), 1.0 - 1e-15);
    if (cr <= 0.0) return 0.0;
    const Real neg_ln = -Kokkos::log1p(-cr);
    return Kokkos::pow(neg_ln, 1.0 / n_A);
  }

  /// Exact inverse log-hazard mapping: u >= 0 -> chi_r = 1 - exp(-u^n_A) in [0, 1).
  KOKKOS_INLINE_FUNCTION Real u_to_chi_r(Real u) const {
    if (u <= 0.0) return 0.0;
    const Real u_n = Kokkos::pow(u, n_A);
    if (u_n >= 40.0) return 1.0 - 1e-16;
    return -Kokkos::expm1(-u_n);
  }

  /// Quiescent Hoffman-Lauritzen crystallization rate K_q(T) [1/s].
  KOKKOS_INLINE_FUNCTION Real quiescent_rate(Real T) const {
    if (use_constant_K) {
      return Kokkos::fmax(K_const, 0.0);
    }
    const Real T_inf = T_g - T_inf_offset;
    if (T <= T_inf + 1.0 || T >= T_m0 - 1e-3) {
      return 0.0;
    }
    const Real dT = T_m0 - T;
    const Real f = (2.0 * T) / (T_m0 + T);
    const Real term1 = -U_star / (R_GAS * (T - T_inf));
    const Real term2 = -Kg / (T * dT * f);
    const Real arg = term1 + term2;
    if (arg < -200.0) return 0.0;
    return K0 * Kokkos::exp(Kokkos::fmin(arg, 60.0));
  }

  /// Temperature-dependent FIC chain-stretch relaxation time lambda_fic(T) [s].
  KOKKOS_INLINE_FUNCTION Real fic_relaxation_time(Real T) const {
    const Real T_safe = Kokkos::fmax(T, 1.0);
    const Real arg = Kokkos::fmin(Kokkos::fmax((E_fic_relax / R_GAS) * (1.0 / T_safe - 1.0 / T_ref_fic), -40.0), 40.0);
    return Kokkos::fmax(lambda_fic_ref * Kokkos::exp(arg), 1e-6);
  }

  /// Total effective Nakamura rate K_eff(T, gamma_dot, psi_fic) [1/s] >= 0.
  KOKKOS_INLINE_FUNCTION Real effective_rate(Real T, Real gamma_dot, Real psi_fic = 0.0) const {
    const Real kq = quiescent_rate(T);
    if (kq <= 0.0) return 0.0;
    const Real gd = Kokkos::fmax(gamma_dot, 0.0);
    Real fic_factor = 1.0;
    if (gd > 0.0 && gamma_dot_ref > 0.0 && beta_fic > 0.0) {
      fic_factor += beta_fic * Kokkos::pow(gd / gamma_dot_ref, p_fic);
    }
    if (psi_fic > 0.0 && alpha_fic > 0.0) {
      fic_factor += alpha_fic * psi_fic;
    }
    return kq * fic_factor;
  }

  /// Crystallinity- and temperature-dependent Young's modulus E(chi, T) [Pa].
  KOKKOS_INLINE_FUNCTION Real modulus(Real chi, Real T) const {
    const Real c = Kokkos::fmin(Kokkos::fmax(chi, 0.0), 1.0);
    const Real s = 0.5 * (1.0 - Kokkos::tanh((T - T_g) / Kokkos::fmax(dT_glass, 1e-3)));
    const Real Ea = E_amorphous_rubbery + (E_amorphous_glassy - E_amorphous_rubbery) * s;
    const Real ratio = E_crystalline / Kokkos::fmax(Ea, 1.0);
    const Real eta_ht = (ratio - 1.0) / (ratio + halpin_tsai_zeta);
    const Real denom = Kokkos::fmax(1.0 - eta_ht * c, 1e-6);
    return Ea * (1.0 + halpin_tsai_zeta * eta_ht * c) / denom;
  }

  /// Solid specific-volume shift v(T, p, chi) = v_base(T, p) - chi * delta_v_cryst [m^3/kg].
  KOKKOS_INLINE_FUNCTION Real specific_volume_with_cryst(
      const materials::PolymerMaterial& mat, Real T, Real p, Real chi) const {
    const Real c = Kokkos::fmin(Kokkos::fmax(chi, 0.0), 1.0);
    return Kokkos::fmax(mat.specific_volume(T, p) - c * delta_v_cryst, 1e-6);
  }

  /// Volumetric crystallization shrinkage strain eps_v^cryst(chi) <= 0 [-].
  KOKKOS_INLINE_FUNCTION Real volumetric_shrinkage(Real chi) const {
    const Real c = Kokkos::fmin(Kokkos::fmax(chi, 0.0), 1.0);
    return -(c * delta_v_cryst) / Kokkos::fmax(v_ref, 1e-9);
  }

  /// Multiplicative viscosity solidification factor f_chi(chi) >= 1.
  KOKKOS_INLINE_FUNCTION Real viscosity_factor(Real chi) const {
    const Real c = Kokkos::fmax(chi, 0.0);
    if (c <= 0.0 || chi_crit_visc <= 0.0) return 1.0;
    const Real ratio = c / chi_crit_visc;
    return 1.0 + A_chi_visc * Kokkos::pow(ratio, p_chi_visc);
  }
};

struct CrystallizationStepOptions {
  bool latent_heat_coupling{true};  ///< Couple latent heat Q_cryst = rho * delta_Hf * Dchi/Dt to T
  int latent_heat_iters{4};         ///< Predictor-corrector iterations for conservative latent heat
  Real inflow_u{0.0};               ///< Gate/inflow log-hazard value
  Real inflow_psi_fic{0.0};         ///< Gate/inflow FIC precursor value
};

struct CrystallizationLocalResult {
  Real u{0.0};               ///< Singularity-free log-hazard variable u >= 0
  Real chi_r{0.0};           ///< Relative crystallinity in [0, 1)
  Real chi{0.0};             ///< Absolute crystallinity chi = chi_inf * chi_r
  Real psi_fic{0.0};         ///< Updated viscoelastic FIC precursor state
  Real T{300.0};             ///< Updated temperature (with latent heat if coupled) [K]
  Real Q_cryst{0.0};         ///< Step-averaged latent heat rate [W/m^3]
  Real E_mod{0.0};           ///< Crystallinity-dependent Young's modulus E(chi, T) [Pa]
  Real eps_v_cryst{0.0};     ///< Crystallization volumetric shrinkage strain [-]
};

/// Cell-centered Kokkos state for 3D FVM semi-crystalline Nakamura + FIC kinetics.
struct CrystallizationFieldState {
  Index num_cells{0};
  View1D<Real> u;            ///< Log-hazard variable u = [-ln(1 - chi_r)]^(1/n_A) >= 0
  View1D<Real> chi_r;        ///< Relative crystallinity in [0, 1)
  View1D<Real> chi;          ///< Absolute crystallinity chi = chi_inf * chi_r
  View1D<Real> psi_fic;      ///< Viscoelastic FIC chain-stretch precursor
  View1D<Real> T;            ///< Temperature [K]
  View1D<Real> Q_cryst;      ///< Latent heat generation rate [W/m^3]
  View1D<Real> E_mod;        ///< Crystallinity-dependent Young's modulus [Pa]
  View1D<Real> eps_v_cryst;  ///< Crystallization volumetric shrinkage strain [-]

  CrystallizationFieldState() = default;
  explicit CrystallizationFieldState(Index n_cells) { allocate(n_cells); }

  void allocate(Index n_cells);
  void initialize(Real T0, Real u0 = 0.0, Real psi_fic0 = 0.0);

  std::vector<Real> host_u() const;
  std::vector<Real> host_chi_r() const;
  std::vector<Real> host_chi() const;
  std::vector<Real> host_T() const;
  std::vector<Real> host_Q_cryst() const;
  std::vector<Real> host_E_mod() const;
  std::vector<Real> host_eps_v_cryst() const;
};

/// Exact singularity-free local step of Nakamura + FIC crystallization via Log-Hazard variable u.
/// For isothermal constant K(T), reproduces chi_r(t) = 1 - exp(-(K*t)^n_A) to machine precision (<1e-14).
CrystallizationLocalResult integrate_nakamura_fic_local(
    const NakamuraFICParams& params,
    Real T0,
    Real u0,
    Real psi_fic0,
    Real gamma_dot,
    Real dt,
    Real rho,
    Real cp,
    Real q_ext_W_m3 = 0.0,
    const CrystallizationStepOptions& opts = {});

/// Advance 3D FVM Nakamura + FIC PDE on HybridMesh by timestep dt using Strang splitting:
///   1. Half-step exact log-hazard update + FIC precursor relaxation + latent heat
///   2. Conservative bounded upwind advection of u, psi_fic (and T if advect_temperature)
///   3. Half-step exact log-hazard update + FIC precursor relaxation + latent heat
void advance_nakamura_fic_fvm(
    const mesh::HybridMesh& mesh,
    const NakamuraFICParams& params,
    const materials::PolymerMaterial& mat,
    const View1D<Real>& face_vol_flux,
    const View1D<Real>& gamma_dot,
    Real dt,
    CrystallizationFieldState& state,
    const CrystallizationStepOptions& opts = {},
    bool advect_temperature = true);

/// Factory preset for semi-crystalline PA66 (Nylon 6,6).
NakamuraFICParams make_benchmark_pa66_cryst();

/// Factory preset for isotactic Polypropylene (iPP).
NakamuraFICParams make_benchmark_pp_cryst();

}  // namespace openmold::specialty
