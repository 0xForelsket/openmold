#pragma once

#include <openmold/common/types.hpp>
#include <openmold/fem/elements.hpp>

#include <vector>

namespace openmold::fem {

// ============================================================================
// Generalized Maxwell Prony Viscoelasticity + WLF Time-Temperature Superposition
// ============================================================================

/// Williams-Landel-Ferry (WLF) shift factor parameters:
///   log10(a_T(T)) = -C1 * (T - T_ref) / (C2 + (T - T_ref))
///   a_T(T) = 10^(log10(a_T))
struct WLFParams {
  Real T_ref{373.15};   ///< Reference temperature [K] (typically T_g or T_g + 50 K)
  Real C1{17.44};       ///< WLF C1 constant [-]
  Real C2{51.6};        ///< WLF C2 constant [K]
  Real T_freeze{323.15};///< Glassy cutoff temperature below which a_T is clamped [K]
  Real max_log10_aT{12.0}; ///< Upper cap on log10(a_T) to prevent floating-point overflow
  Real min_log10_aT{-12.0}; ///< Lower cap on log10(a_T)
  bool enabled{true};   ///< If false, a_T(T) = 1.0 identically (isothermal)
};

/// Single Maxwell branch in a Generalized Maxwell Prony series:
///   G(xi) = G_inf + sum_k G_k * exp(-xi / tau_k)
/// Normalized weights satisfy g_inf + sum_k g_k = 1.0, where g_k = G_k / G_0.
struct PronyBranch {
  Real g_k{0.0};   ///< Dimensionless relaxation weight G_k / G_0 in (0, 1)
  Real tau_k{1.0}; ///< Relaxation time at T_ref [s] (> 0)
};

/// Full Generalized Maxwell Prony viscoelastic constitutive model.
/// Supports both:
///  - Proportional anisotropic viscoelasticity: C(xi) = (g_inf + sum_k g_k exp(-xi/tau_k)) * C_0
///  - Isotropic deviatoric/volumetric split: shear G(xi) relaxes via Prony series while bulk
///    modulus K remains elastic (or relaxes with optional bulk Prony weights).
struct PronyModel {
  /// Instantaneous (glassy, xi = 0) 6x6 stiffness matrix C_0 [Pa].
  Mat66 C_0{make_isotropic_stiffness(3.0e9, 0.38)};
  /// Long-term equilibrium (rubbery) weight g_inf = G_inf / G_0 in (0, 1].
  Real g_inf{0.05};
  /// Maxwell relaxation branches (sum_k g_k + g_inf = 1.0).
  std::vector<PronyBranch> branches;
  /// WLF time-temperature superposition parameters.
  WLFParams wlf;

  /// If true, only the deviatoric shear modulus relaxes via Prony while the bulk
  /// modulus K_0 stays purely elastic (standard polymer thermoviscoelasticity).
  /// If false, the full anisotropic tensor C_0 scales uniformly by the Prony kernel.
  bool deviatoric_only{false};
  /// Bulk modulus K_0 [Pa] used when deviatoric_only == true.
  Real K_bulk{4.0e9};
  /// Instantaneous shear modulus G_0 [Pa] used when deviatoric_only == true.
  Real G_0{1.1e9};

  /// Construct a proportional viscoelastic model from instantaneous stiffness C_0 and branches.
  static PronyModel make_proportional(
      const Mat66& C0,
      Real g_infinity,
      std::vector<PronyBranch> prony_branches,
      const WLFParams& wlf_params = {});

  /// Construct an isotropic polymer shear-relaxing viscoelastic model (elastic K, relaxing G(xi)).
  static PronyModel make_isotropic_shear_relaxing(
      Real K_elastic,
      Real G_inf,
      const std::vector<Real>& G_k,
      const std::vector<Real>& tau_k,
      const WLFParams& wlf_params = {});

  /// Evaluate WLF shift factor a_T(T) > 0.
  Real shift_factor(Real T) const noexcept;

  /// Integrate reduced time increment dxi = int_{t0}^{t1} dt / a_T(T(t)) using
  /// 2-point Gauss-Legendre quadrature over linear temperature ramp T0 -> T1.
  Real reduced_time_increment(Real dt, Real T0, Real T1) const noexcept;

  /// Exact dimensionless relaxation modulus kernel phi(xi) = g_inf + sum_k g_k exp(-xi/tau_k).
  Real relaxation_kernel(Real xi) const noexcept;

  /// Exact exponential integrator coefficients (FUNDAMENTAL_SPEEDUPS.md Section 4.2):
  ///   alpha_k = exp(-z_k)
  ///   beta_k  = -expm1(-z_k) / z_k   (4th-order Taylor for z_k < 1e-4)
  /// Exact for piecewise-constant effective strain rate at arbitrary z_k = dxi / tau_k > 0.
  static void exact_exp_factors(Real z, Real& alpha, Real& beta) noexcept;

  /// Consistent algorithmic tangent stiffness C_alg(dxi) for exact exponential update.
  Mat66 algorithmic_tangent(Real dxi) const noexcept;
};

/// O(1)-memory internal state per material point / element (one 6-component tensor per branch).
struct PronyState {
  /// Equilibrium elastic stress sigma_inf = C_inf : eps_eff.
  Vec6 sigma_inf{zero_vec6()};
  /// Viscoelastic branch stresses q_k (size == model.branches.size()).
  std::vector<Vec6> q;
  /// Total Cauchy stress sigma = sigma_inf + sum_k q_k.
  Vec6 stress{zero_vec6()};
  /// Cumulative effective (mechanical - thermal/shrinkage) strain eps_eff.
  Vec6 eps_eff{zero_vec6()};
  /// Cumulative reduced time xi [s].
  Real reduced_time{0.0};
  /// Flag tracking whether this point has solidified (T <= T_solid).
  bool solidified{false};
  /// Flag tracking whether part has detached from mold wall under unilateral contact.
  bool wall_detached{false};

  void init(size_t num_branches);
  void reset();
};

/// Advance a PronyState over reduced time increment dxi with effective strain increment
/// d_eps_eff = d_eps_mech - d_eps_th_sh using the exact O(1)-memory exponential integrator.
/// Returns the updated total stress tensor sigma^{n+1}.
Vec6 prony_step_exact(
    const PronyModel& model,
    PronyState& state,
    Real dxi,
    const Vec6& d_eps_eff);

/// Convenience overload taking physical timestep dt and temperature ramp T0 -> T1.
Vec6 prony_step_nonisothermal(
    const PronyModel& model,
    PronyState& state,
    Real dt,
    Real T0,
    Real T1,
    const Vec6& d_eps_eff);

// ============================================================================
// In-Mold Residual Stress Accumulation with Unilateral Mold-Wall Constraints
// ============================================================================

/// Configuration for in-mold thermoviscoelastic residual stress tracking across
/// packing and in-mold cooling up to ejection.
struct InMoldStressConfig {
  /// Solidification / no-flow temperature [K]: above T_solid, polymer is molten
  /// and sustains purely hydrostatic packing pressure sigma = -p * I.
  Real T_solid{403.15};
  /// Unit normal vector pointing through the thin-wall thickness (mold wall normal).
  Vec3 wall_normal{0.0, 0.0, 1.0};
  /// Enforce unilateral mold-wall contact along wall_normal:
  ///   - Compression (sigma_nn <= -p_pack): mold wall prevents outward expansion.
  ///   - Detachment (sigma_nn > 0): part detaches freely from wall -> sigma_nn = 0.
  bool unilateral_wall_contact{true};
  /// In-plane mold cavity constraint factor in [0, 1] (1.0 = fully constrained by mold walls).
  Real in_plane_constraint{1.0};
};

/// Single time-step snapshot of local cooling/packing history for a cell.
struct ThermalPackingStep {
  Real dt{0.1};                ///< Physical time step [s]
  Real T_start{450.0};         ///< Temperature at step start [K]
  Real T_end{440.0};           ///< Temperature at step end [K]
  Real pressure{0.0};          ///< Cavity packing pressure [Pa] (>= 0)
  Vec6 d_eps_th_sh{zero_vec6()}; ///< Incremental thermal + pvT/cryst/cure shrinkage strain
};

/// Advance in-mold residual stress for one material point across one cooling/packing step,
/// enforcing hydrostatic melt state above T_solid and unilateral mold-wall contact below T_solid.
Vec6 in_mold_viscoelastic_step(
    const PronyModel& model,
    PronyState& state,
    const ThermalPackingStep& step,
    const InMoldStressConfig& cfg = {});

/// Integrate a full cooling + packing history and return the frozen-in residual stress
/// tensor sigma_0 at ejection (ready to pass directly into WarpageSolver).
Vec6 compute_ejection_residual_stress(
    const PronyModel& model,
    const std::vector<ThermalPackingStep>& history,
    const InMoldStressConfig& cfg = {},
    PronyState* final_state = nullptr);

}  // namespace openmold::fem
