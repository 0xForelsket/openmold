#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/materials/opms.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/specialty/gas_assist.hpp>
#include <openmold/specialty/kinetics.hpp>
#include <openmold/specialty/multishot.hpp>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

using namespace openmold;
using namespace openmold::materials;
using namespace openmold::mesh;
using namespace openmold::specialty;

namespace {

/// High-order 4th-order Runge-Kutta reference integrator for Kamal-Sourour (isothermal or adiabatic).
std::pair<Real, Real> reference_rk4_kamal_sourour(
    const KamalSourourParams& p,
    Real T0,
    Real alpha0,
    Real t_end,
    Real cp,
    bool adiabatic,
    int n_steps = 20000) {
  const Real h = t_end / static_cast<Real>(n_steps);
  const Real H_cp = adiabatic ? (p.H_tot / cp) : 0.0;
  Real T = T0;
  Real a = alpha0;

  for (int i = 0; i < n_steps; ++i) {
    const Real r1 = p.rate(T, a);
    const Real k1T = H_cp * r1;
    const Real k1a = r1;

    const Real r2 = p.rate(T + 0.5 * h * k1T, std::clamp(a + 0.5 * h * k1a, 0.0, 1.0));
    const Real k2T = H_cp * r2;
    const Real k2a = r2;

    const Real r3 = p.rate(T + 0.5 * h * k2T, std::clamp(a + 0.5 * h * k2a, 0.0, 1.0));
    const Real k3T = H_cp * r3;
    const Real k3a = r3;

    const Real r4 = p.rate(T + h * k3T, std::clamp(a + h * k3a, 0.0, 1.0));
    const Real k4T = H_cp * r4;
    const Real k4a = r4;

    T += (h / 6.0) * (k1T + 2.0 * k2T + 2.0 * k3T + k4T);
    a = std::clamp(a + (h / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a), 0.0, 1.0);
  }
  return {T, a};
}

/// Build a simple constant-thermal PolymerMaterial without needing opms.cpp symbols.
PolymerMaterial make_test_polymer(Real rho, Real cp_val, Real k_val, Real T_melt) {
  PolymerMaterial m;
  m.T_melt_ref = T_melt;
  m.T_mold_ref = 333.15;
  m.T_eject = 363.15;
  m.thermal.n_cp = 1;
  m.thermal.cp_T[0] = 300.0;
  m.thermal.cp_val[0] = cp_val;
  m.thermal.n_k = 1;
  m.thermal.k_T[0] = 300.0;
  m.thermal.k_val[0] = k_val;
  // Constant specific volume v = 1 / rho
  const Real v0 = 1.0 / rho;
  m.tait.b5 = 373.15;
  m.tait.b6 = 0.0;
  m.tait.b1m = v0;
  m.tait.b2m = 0.0;
  m.tait.b3m = 1.5e8;
  m.tait.b4m = 0.0;
  m.tait.b1s = v0;
  m.tait.b2s = 0.0;
  m.tait.b3s = 2.5e8;
  m.tait.b4s = 0.0;
  m.tait.b7 = 0.0;
  m.tait.b8 = 0.0;
  m.tait.b9 = 0.0;
  return m;
}

}  // namespace

// ============================================================================
// TEST 1: Kamal-Sourour Isothermal & Adiabatic Thermoset Cure (Tier-1 V&V)
// ============================================================================
TEST_CASE("Phase 5 Specialty: Kamal-Sourour isothermal & adiabatic cure vs RK4",
          "[phase5][specialty][kinetics][cure]") {
  const KamalSourourParams params = make_benchmark_epoxy_cure();
  const Real rho = params.rho_ref;
  const Real cp = params.cp_ref;

  SECTION("Isothermal autocatalytic cure matches reference RK4 within < 0.5%") {
    const Real T_iso = 433.15;  // 160 C
    const std::vector<Real> sample_times = {2.0, 5.0, 10.0, 20.0, 40.0, 80.0};

    for (auto method : {CureIntegrator::Rosenbrock2, CureIntegrator::ExponentialRosenbrock2}) {
      CureStepOptions opts;
      opts.integrator = method;
      opts.adiabatic_coupling = false;
      opts.max_substeps = 64;
      opts.max_dalpha_substep = 0.01;

      Real alpha = 0.0;
      Real t_cur = 0.0;
      Real max_err = 0.0;

      for (Real t_target : sample_times) {
        const Real dt = t_target - t_cur;
        // Take coarse macro steps of 1.0 s
        const int n_macro = std::max(1, static_cast<int>(std::round(dt / 1.0)));
        const Real h = dt / static_cast<Real>(n_macro);
        for (int k = 0; k < n_macro; ++k) {
          const auto r = integrate_kamal_sourour_local(params, T_iso, alpha, h, rho, cp, 0.0, opts);
          REQUIRE(r.T == Catch::Approx(T_iso).margin(1e-12));
          REQUIRE(r.alpha >= alpha - 1e-15);
          REQUIRE(r.alpha <= 1.0);
          alpha = r.alpha;
        }
        t_cur = t_target;

        const auto [T_ref, alpha_ref] =
            reference_rk4_kamal_sourour(params, T_iso, 0.0, t_target, cp, false);
        const Real err = std::abs(alpha - alpha_ref);
        max_err = std::max(max_err, err);
        REQUIRE(err < 0.005);  // < 0.5% error
      }
      REQUIRE(alpha > 0.85);
      REQUIRE(max_err < 0.005);
    }
  }

  SECTION("Adiabatic exothermic cure matches RK4 (< 0.5%) & exact adiabatic dT = H_tot / cp") {
    const Real T0 = 423.15;  // 150 C
    const Real exact_dT_full = params.H_tot / cp;
    const Real t_end = 18.0;  // Strong thermal runaway to near-complete cure

    for (auto method : {CureIntegrator::Rosenbrock2, CureIntegrator::ExponentialRosenbrock2}) {
      CureStepOptions opts;
      opts.integrator = method;
      opts.adiabatic_coupling = true;
      opts.max_substeps = 128;
      opts.max_dalpha_substep = 0.005;
      opts.max_dT_substep = 1.5;

      Real T = T0;
      Real alpha = 0.0;
      const int n_macro = 36;
      const Real dt = t_end / static_cast<Real>(n_macro);
      Real Q_integral = 0.0;

      for (int k = 0; k < n_macro; ++k) {
        const auto r = integrate_kamal_sourour_local(params, T, alpha, dt, rho, cp, 0.0, opts);
        T = r.T;
        alpha = r.alpha;
        Q_integral += r.Q_cure * dt;

        // Exact adiabatic enthalpy conservation invariant at EVERY step!
        const Real expected_T = T0 + exact_dT_full * alpha;
        REQUIRE(std::abs(T - expected_T) < 1e-10);
      }

      const auto [T_ref, alpha_ref] =
          reference_rk4_kamal_sourour(params, T0, 0.0, t_end, cp, true, 40000);

      REQUIRE(alpha > 0.99);
      REQUIRE(std::abs(alpha - alpha_ref) < 0.005);
      REQUIRE(std::abs(T - T_ref) / exact_dT_full < 0.005);

      // Total integrated exothermic heat equals rho * H_tot * alpha
      REQUIRE(Q_integral == Catch::Approx(rho * params.H_tot * alpha).epsilon(1e-10));
      // Full adiabatic temperature rise equals H_tot / cp
      REQUIRE((T - T0) == Catch::Approx(exact_dT_full * alpha).epsilon(1e-10));
    }
  }

  SECTION("Castro-Macosko viscosity gelation coupling & cure volumetric shrinkage") {
    CastroMacoskoParams cm;
    cm.alpha_g = 0.35;
    cm.eta_max = 1e7;

    const Real eta0 = params.castro_macosko_viscosity(cm, 10.0, 433.15, 0.0);
    const Real eta1 = params.castro_macosko_viscosity(cm, 10.0, 433.15, 0.20);
    const Real eta2 = params.castro_macosko_viscosity(cm, 10.0, 433.15, 0.32);
    const Real eta_gel = params.castro_macosko_viscosity(cm, 10.0, 433.15, 0.35);

    REQUIRE(eta0 > 0.0);
    REQUIRE(eta1 > eta0);
    REQUIRE(eta2 > eta1 * 5.0);
    REQUIRE(eta_gel == Catch::Approx(cm.eta_max));

    // Volumetric cure shrinkage is negative and monotonic with alpha
    REQUIRE(params.volumetric_shrinkage(0.0) == Catch::Approx(0.0));
    REQUIRE(params.volumetric_shrinkage(0.5) == Catch::Approx(-0.5 * params.vol_shrinkage_max));
    REQUIRE(params.volumetric_shrinkage(1.0) == Catch::Approx(-params.vol_shrinkage_max));
    REQUIRE(params.post_gel_volumetric_shrinkage(0.2) == Catch::Approx(0.0));
    REQUIRE(params.post_gel_volumetric_shrinkage(0.85) < 0.0);
  }

  SECTION("3D FVM advection + cure reaction PDE on HybridMesh") {
    auto mesh = make_box_hex_mesh(10, 2, 2, 0.10, 0.01, 0.01);
    auto mat = make_test_polymer(params.rho_ref, params.cp_ref, 0.6, 423.15);
    mat.use_castro_macosko = true;

    CureFieldState state(mesh.num_cells());
    state.initialize(423.15, 0.0);

    // Uniform x-velocity u_x = 0.02 m/s -> divergence-free face fluxes G_f = u . S_f
    View1D<Real> Gf("cure_Gf", mesh.num_faces());
    auto h_Gf = Kokkos::create_mirror_view(Gf);
    auto f_sx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_sx);
    for (Index f = 0; f < mesh.num_faces(); ++f) h_Gf(f) = 0.02 * f_sx(f);
    Kokkos::deep_copy(Gf, h_Gf);

    View1D<Real> gd("cure_gd", mesh.num_cells());
    Kokkos::deep_copy(gd, 50.0);

    CureStepOptions opts;
    opts.adiabatic_coupling = true;
    opts.inflow_alpha = 0.0;
    for (int step = 0; step < 25; ++step) {
      advance_kamal_sourour_fvm(mesh, params, mat, Gf, gd, 0.2, state, opts, true);
    }

    const auto alpha_h = state.host_alpha();
    const auto T_h = state.host_T();
    const auto& cx = mesh.host_cell_cx();
    Real upstream_alpha = 0.0, downstream_alpha = 0.0;
    int up_cnt = 0, dn_cnt = 0;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      REQUIRE(alpha_h[c] >= 0.0);
      REQUIRE(alpha_h[c] <= 1.0);
      REQUIRE(T_h[c] >= 423.15 - 1e-9);
      if (cx[c] < 0.02) {
        upstream_alpha += alpha_h[c];
        ++up_cnt;
      } else if (cx[c] > 0.08) {
        downstream_alpha += alpha_h[c];
        ++dn_cnt;
      }
    }
    // Downstream cells have longer residence time => higher conversion than gate cells
    REQUIRE((downstream_alpha / dn_cnt) > (upstream_alpha / up_cnt));
  }
}

// ============================================================================
// TEST 2: Nakamura Log-Hazard Crystallization + FIC (Tier-1 V&V)
// ============================================================================
TEST_CASE("Phase 5 Specialty: Nakamura log-hazard exact Avrami & FIC enhancement",
          "[phase5][specialty][kinetics][crystallization]") {
  SECTION("Isothermal Avrami matches analytical chi_r(t) = 1 - exp(-(K*t)^n_A) to < 1e-10") {
    const std::vector<Real> exponents = {2.0, 2.5, 3.0, 4.0};
    const Real K_val = 0.35;

    for (Real n_A : exponents) {
      NakamuraFICParams p = make_benchmark_pa66_cryst();
      p.n_A = n_A;
      p.use_constant_K = true;
      p.K_const = K_val;
      p.beta_fic = 0.0;
      p.alpha_fic = 0.0;

      CrystallizationStepOptions opts;
      opts.latent_heat_coupling = false;

      // Start from exact chi_r = 0 (u = 0): zero singularity!
      Real u = 0.0;
      Real psi = 0.0;
      Real t = 0.0;
      const std::vector<Real> dts = {0.01, 0.1, 0.5, 1.0, 2.5, 5.0};

      for (Real dt : dts) {
        const auto r = integrate_nakamura_fic_local(
            p, 460.0, u, psi, 0.0, dt, p.rho_ref, p.cp_ref, 0.0, opts);
        t += dt;
        u = r.u;
        psi = r.psi_fic;

        const Real chi_exact = 1.0 - std::exp(-std::pow(K_val * t, n_A));
        REQUIRE(std::abs(r.chi_r - chi_exact) < 1e-12);
        REQUIRE(r.chi_r >= 0.0);
        REQUIRE(r.chi_r < 1.0);
      }

      // Extreme large timestep still remains unconditionally bounded in [0, 1)
      const auto r_huge = integrate_nakamura_fic_local(
          p, 460.0, 0.0, 0.0, 0.0, 1e4, p.rho_ref, p.cp_ref, 0.0, opts);
      REQUIRE(r_huge.chi_r >= 0.0);
      REQUIRE(r_huge.chi_r < 1.0);
    }
  }

  SECTION("Non-isothermal Flow-Induced Crystallization (FIC), latent heat, modulus & pvT shift") {
    const NakamuraFICParams p = make_benchmark_pp_cryst();
    const auto mat = make_test_polymer(p.rho_ref, p.cp_ref, 0.22, 463.15);

    CrystallizationStepOptions opts;
    opts.latent_heat_coupling = true;
    opts.latent_heat_iters = 5;

    // Cool two parcels from T = 445 K via identical external cooling heat sink q_ext < 0:
    // Parcel A: quiescent (gamma_dot = 0), Parcel B: sheared (gamma_dot = 250 1/s)
    Real T_q = 445.0, u_q = 0.0, psi_q = 0.0;
    Real T_f = 445.0, u_f = 0.0, psi_f = 0.0;
    const Real q_cool = -p.rho_ref * p.cp_ref * 10.0;  // -10 K/s nominal cooling rate
    const Real dt = 0.05;
    Real Q_int_q = 0.0, Q_int_f = 0.0;
    Real chi_q_mid = 0.0, chi_f_mid = 0.0;
    Real T_onset_q = 0.0, T_onset_f = 0.0;

    for (int step = 0; step < 240; ++step) {
      const auto rq = integrate_nakamura_fic_local(
          p, T_q, u_q, psi_q, 0.0, dt, p.rho_ref, p.cp_ref, q_cool, opts);
      const auto rf = integrate_nakamura_fic_local(
          p, T_f, u_f, psi_f, 250.0, dt, p.rho_ref, p.cp_ref, q_cool, opts);

      T_q = rq.T;
      u_q = rq.u;
      psi_q = rq.psi_fic;
      Q_int_q += rq.Q_cryst * dt;

      T_f = rf.T;
      u_f = rf.u;
      psi_f = rf.psi_fic;
      Q_int_f += rf.Q_cryst * dt;

      if (T_onset_q == 0.0 && rq.chi_r >= 0.05) T_onset_q = T_q;
      if (T_onset_f == 0.0 && rf.chi_r >= 0.05) T_onset_f = T_f;
      if (step == 80) {
        chi_q_mid = rq.chi_r;
        chi_f_mid = rf.chi_r;
      }
    }

    const Real chi_q_final = p.chi_inf * p.u_to_chi_r(u_q);
    const Real chi_f_final = p.chi_inf * p.u_to_chi_r(u_f);

    // FIC accelerates crystallization: higher onset temperature & higher crystallinity!
    REQUIRE(T_onset_f > T_onset_q);
    REQUIRE(chi_f_mid > chi_q_mid);
    REQUIRE(chi_f_final >= chi_q_final);
    REQUIRE(chi_f_final > 0.1 * p.chi_inf);

    // Exact latent heat conservation: integral(Q_cryst dt) == rho * delta_Hf * chi_final
    REQUIRE(Q_int_q == Catch::Approx(p.rho_ref * p.delta_Hf * chi_q_final).epsilon(1e-10));
    REQUIRE(Q_int_f == Catch::Approx(p.rho_ref * p.delta_Hf * chi_f_final).epsilon(1e-10));

    // Crystallinity-dependent modulus E(chi, T) and solid specific-volume shift
    const Real E_amorph = p.modulus(0.0, 310.0);
    const Real E_semi = p.modulus(p.chi_inf, 310.0);
    REQUIRE(E_semi > E_amorph * 2.0);
    REQUIRE(p.modulus(p.chi_inf, 240.0) > p.modulus(p.chi_inf, 310.0));

    const Real v_amorph = p.specific_volume_with_cryst(mat, 310.0, 0.0, 0.0);
    const Real v_semi = p.specific_volume_with_cryst(mat, 310.0, 0.0, p.chi_inf);
    REQUIRE(v_semi < v_amorph);
    REQUIRE(p.volumetric_shrinkage(p.chi_inf) < -0.02);
  }
}

// ============================================================================
// TEST 3: Multi-Shot Overmolding Thermal Remelt & Residual Stress Inheritance
// ============================================================================
TEST_CASE("Phase 5 Specialty: 2-shot overmolding remelt depth & residual stress inheritance",
          "[phase5][specialty][multishot]") {
  // 2-shot bonded bar: Shot 1 (substrate) in x in [0, 0.006], Shot 2 (overmold) in x in [0.006, 0.012]
  const Index nx = 24, ny = 2, nz = 2;
  const Real Lx = 0.012, Ly = 0.004, Lz = 0.004;
  auto mesh = make_box_hex_mesh(nx, ny, nz, Lx, Ly, Lz);

  std::vector<int32_t> cell_domains(mesh.num_cells(), 1);
  const auto& cx = mesh.host_cell_cx();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    cell_domains[c] = (cx[c] < 0.006) ? 1 : 2;
  }

  auto make_two_shot_specs = [](Real T_melt_shot2, Real t_transfer) {
    ShotDomainSpec shot1;
    shot1.domain_id = 1;
    shot1.name = "substrate_shot1";
    shot1.role = DomainRole::PolymerShot;
    shot1.injection_order = 1;
    shot1.material = make_test_polymer(1050.0, 2000.0, 0.22, 483.15);
    shot1.mechanics.E = 2.4e9;
    shot1.mechanics.nu = 0.38;
    shot1.mechanics.cte = 8.0e-5;
    shot1.T_init = 483.15;         // 210 C
    shot1.T_melt_remelt = 438.15;  // 165 C remelt threshold
    shot1.T_no_flow = 413.15;      // 140 C freeze-off
    shot1.T_mold_wall = 333.15;    // 60 C
    shot1.h_mold_wall = 1500.0;
    shot1.t_fill_pack = 3.0;
    shot1.t_transfer_after = t_transfer;
    shot1.h_transfer_ambient = 15.0;
    shot1.T_ambient = 298.15;
    shot1.tau_reptation_ref = 0.4;

    ShotDomainSpec shot2;
    shot2.domain_id = 2;
    shot2.name = "overmold_shot2";
    shot2.role = DomainRole::PolymerShot;
    shot2.injection_order = 2;
    shot2.material = make_test_polymer(1180.0, 1800.0, 0.28, T_melt_shot2);
    shot2.mechanics.E = 5.5e9;  // Stiffer glass-filled overmold
    shot2.mechanics.nu = 0.35;
    shot2.mechanics.cte = 4.5e-5;
    shot2.T_init = T_melt_shot2;
    shot2.T_melt_remelt = 493.15;
    shot2.T_no_flow = 453.15;
    shot2.T_mold_wall = 343.15;
    shot2.h_mold_wall = 1500.0;
    shot2.t_fill_pack = 4.0;
    shot2.t_transfer_after = 0.0;
    shot2.T_ambient = 298.15;

    return std::vector<ShotDomainSpec>{shot1, shot2};
  };

  MultiShotSolverOptions opts;
  opts.dt_fill_pack = 0.1;
  opts.dt_transfer = 0.25;
  opts.T_final_ambient = 298.15;

  // Case A: Hot overmold (573.15 K = 300 C), moderate transfer (2.0 s) -> strong remelting
  MultiShotOrchestrator orch_hot(mesh, cell_domains, make_two_shot_specs(573.15, 2.0));
  REQUIRE(orch_hot.interface_faces().size() == static_cast<size_t>(ny * nz));

  const auto res_hot = orch_hot.run(opts);
  REQUIRE(res_hot.converged);
  REQUIRE(res_hot.stages.size() == 3);  // Shot1 fill/pack, Shot1 transfer, Shot2 fill/pack
  // Verify Shot 1 cooled down during transfer time
  REQUIRE(res_hot.stages[1].mean_active_T_K < res_hot.stages[0].mean_active_T_K);

  REQUIRE(res_hot.interface_metrics.size() == 1);
  const auto& im_hot = res_hot.interface_metrics[0];
  REQUIRE(im_hot.substrate_domain_id == 1);
  REQUIRE(im_hot.overmold_domain_id == 2);
  REQUIRE(im_hot.interface_area_m2 == Catch::Approx(Ly * Lz).epsilon(1e-10));
  REQUIRE(im_hot.peak_interface_T_K > 438.15);
  REQUIRE(im_hot.remelted_cell_count > 0);
  REQUIRE(im_hot.isotherm_remelt_depth_m > 1e-4);  // > 0.1 mm physical remelt layer
  REQUIRE(im_hot.remelted_interface_fraction == Catch::Approx(1.0));
  REQUIRE(im_hot.bonding_index > 0.2);
  REQUIRE(im_hot.bonding_index <= 1.0);

  // Case B: Colder overmold (493.15 K = 220 C), longer transfer (6.0 s) -> shallower remelt
  MultiShotOrchestrator orch_cold(mesh, cell_domains, make_two_shot_specs(493.15, 6.0));
  const auto res_cold = orch_cold.run(opts);
  REQUIRE(res_cold.converged);
  const auto& im_cold = res_cold.interface_metrics[0];
  REQUIRE(im_hot.peak_interface_T_K > im_cold.peak_interface_T_K);
  REQUIRE(im_hot.isotherm_remelt_depth_m > im_cold.isotherm_remelt_depth_m);
  REQUIRE(im_hot.bonding_index >= im_cold.bonding_index);

  // Verify combined multi-material stiffness & residual-stress inheritance for core/fem warpage
  const auto& wp = res_hot.warpage_input;
  REQUIRE(static_cast<Index>(wp.cell_C.size()) == mesh.num_cells());
  REQUIRE(static_cast<Index>(wp.cell_eps0.size()) == mesh.num_cells());
  REQUIRE(static_cast<Index>(wp.cell_sigma0.size()) == mesh.num_cells());

  const VoigtMat66 C1_expected = make_isotropic_stiffness_voigt(2.4e9, 0.38);
  const VoigtMat66 C2_expected = make_isotropic_stiffness_voigt(5.5e9, 0.35);

  int non_remelted_s1_with_stress = 0;
  int remelted_s1_count = 0;
  Real avg_sigma_nonremelt = 0.0;
  Real avg_sigma_remelt = 0.0;

  for (Index c = 0; c < mesh.num_cells(); ++c) {
    if (cell_domains[c] == 1) {
      REQUIRE(wp.cell_C[c][0] == Catch::Approx(C1_expected[0]).epsilon(1e-12));
      REQUIRE(wp.cell_eps0[c][0] < 0.0);  // Cooling shrinkage strain
      if (wp.cell_remelted[c]) {
        ++remelted_s1_count;
        avg_sigma_remelt += wp.cell_sigma0[c][0];
      } else {
        if (wp.cell_sigma0[c][0] > 1e5) ++non_remelted_s1_with_stress;
        avg_sigma_nonremelt += wp.cell_sigma0[c][0];
      }
    } else {
      REQUIRE(wp.cell_C[c][0] == Catch::Approx(C2_expected[0]).epsilon(1e-12));
      REQUIRE(wp.cell_eps0[c][0] < 0.0);
    }
  }

  REQUIRE(remelted_s1_count > 0);
  REQUIRE(non_remelted_s1_with_stress > 0);
  // Remelted cells relaxed prior Shot 1 residual stress, so non-remelted core retains higher sigma0
  REQUIRE((avg_sigma_nonremelt / non_remelted_s1_with_stress) >
          (avg_sigma_remelt / remelted_s1_count));
}

TEST_CASE("Phase 5 Specialty: 3-domain insert molding + 2-shot inheritance",
          "[phase5][specialty][multishot][insert]") {
  auto mesh = make_box_hex_mesh(12, 2, 2, 0.012, 0.004, 0.004);
  std::vector<int32_t> dom_ids(mesh.num_cells(), 0);
  const auto& cx = mesh.host_cell_cx();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    if (cx[c] < 0.004) dom_ids[c] = 0;       // Steel insert
    else if (cx[c] < 0.008) dom_ids[c] = 1;  // Shot 1
    else dom_ids[c] = 2;                     // Shot 2
  }

  ShotDomainSpec ins;
  ins.domain_id = 0;
  ins.name = "h13_steel_insert";
  ins.role = DomainRole::Insert;
  ins.injection_order = 0;
  ins.rho_const = 7800.0;
  ins.cp_const = 460.0;
  ins.k_const = 28.0;
  ins.mechanics.E = 210e9;
  ins.mechanics.nu = 0.30;
  ins.mechanics.cte = 1.2e-5;
  ins.T_init = 353.15;

  ShotDomainSpec s1;
  s1.domain_id = 1;
  s1.role = DomainRole::PolymerShot;
  s1.injection_order = 1;
  s1.material = make_test_polymer(1050.0, 2000.0, 0.22, 503.15);
  s1.mechanics.E = 2.5e9;
  s1.mechanics.nu = 0.38;
  s1.mechanics.cte = 7.5e-5;
  s1.T_init = 503.15;
  s1.T_melt_remelt = 448.15;
  s1.T_no_flow = 413.15;
  s1.t_fill_pack = 2.0;
  s1.t_transfer_after = 2.0;

  ShotDomainSpec s2;
  s2.domain_id = 2;
  s2.role = DomainRole::PolymerShot;
  s2.injection_order = 2;
  s2.material = make_test_polymer(1100.0, 1900.0, 0.24, 553.15);
  s2.mechanics.E = 3.8e9;
  s2.mechanics.nu = 0.36;
  s2.mechanics.cte = 5.5e-5;
  s2.T_init = 553.15;
  s2.T_no_flow = 433.15;
  s2.t_fill_pack = 2.0;
  s2.t_transfer_after = 0.0;

  MultiShotOrchestrator orch(mesh, dom_ids, {ins, s1, s2});
  const auto res = orch.run();
  REQUIRE(res.converged);
  // Steel insert has ~80x stiffness of Shot 1 polymer and zero polymer remelt
  const auto& wp = res.warpage_input;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    if (dom_ids[c] == 0) {
      REQUIRE(wp.cell_C[c][0] > 200e9);
      REQUIRE(wp.cell_remelted[c] == 0);
      REQUIRE(wp.cell_sigma0[c][0] == Catch::Approx(0.0));
    }
  }
}

// ============================================================================
// TEST 4: 3-Phase Gas-Assist CLSVOF Curvature & Hollow Core-Out (Tier-1/2 V&V)
// ============================================================================
TEST_CASE("Phase 5 Specialty: CLSVOF level-set redistancing & analytical sphere curvature",
          "[phase5][specialty][gas_assist][clsvof]") {
  // 3D cube [0, 0.02]^3 with spherical gas bubble of radius R = 0.005 m at center
  auto mesh = make_box_hex_mesh(16, 16, 16, 0.02, 0.02, 0.02);
  GasAssistSolver solver(mesh);
  ThreePhaseCLSVOFState state(mesh);

  const Real R = 0.005;
  const Vec3 center{0.01, 0.01, 0.01};
  const Real h = 0.02 / 16.0;

  auto h_pp = Kokkos::create_mirror_view(state.phi_p);
  auto h_pg = Kokkos::create_mirror_view(state.phi_g);
  auto h_pa = Kokkos::create_mirror_view(state.phi_a);
  const auto& cx = mesh.host_cell_cx();
  const auto& cy = mesh.host_cell_cy();
  const auto& cz = mesh.host_cell_cz();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Real r = norm(Vec3{cx[c], cy[c], cz[c]} - center);
    // Smooth VOF volume fraction transition over ~1 cell width around r = R
    const Real phi_g_val = 0.5 * (1.0 - std::tanh((r - R) / (0.6 * h)));
    h_pg(c) = phi_g_val;
    h_pp(c) = 1.0 - phi_g_val;
    h_pa(c) = 0.0;
  }
  Kokkos::deep_copy(state.phi_p, h_pp);
  Kokkos::deep_copy(state.phi_g, h_pg);
  Kokkos::deep_copy(state.phi_a, h_pa);

  solver.redistance_level_set(state, 5);
  solver.compute_curvature_and_csf(state, 0.032);

  const auto psi = state.host_psi_ls();
  const auto kappa = state.host_kappa();
  const auto fx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.f_sig_x);
  const auto fy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.f_sig_y);
  const auto fz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.f_sig_z);

  const Real kappa_exact = 2.0 / R;  // 400 1/m
  Real kappa_sum = 0.0;
  int iface_cnt = 0;
  int inward_csf_cnt = 0;

  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Vec3 dr = Vec3{cx[c], cy[c], cz[c]} - center;
    const Real r = norm(dr);
    if (std::abs(r - R) < 1.2 * h) {
      kappa_sum += kappa[c];
      ++iface_cnt;
      // Check CSF points inward toward bubble center (f_sigma . dr < 0)
      const Real proj = fx(c) * dr.x + fy(c) * dr.y + fz(c) * dr.z;
      if (proj < 0.0) ++inward_csf_cnt;
    }
    // Check signed distance sign consistency
    if (r < R - h) REQUIRE(psi[c] > 0.0);
    if (r > R + h) REQUIRE(psi[c] < 0.0);
  }

  REQUIRE(iface_cnt > 20);
  const Real kappa_mean = kappa_sum / static_cast<Real>(iface_cnt);
  // Mean curvature on 16^3 grid matches 2/R = 400 1/m within 15%
  REQUIRE(std::abs(kappa_mean - kappa_exact) / kappa_exact < 0.15);
  // Overwhelming majority of interface cells have inward-pointing CSF surface tension force
  REQUIRE(inward_csf_cnt > static_cast<int>(0.9 * iface_cnt));
}

TEST_CASE("Phase 5 Specialty: 3-phase gas-assist core-out conservation, boundedness & RWT",
          "[phase5][specialty][gas_assist][core_out]") {
  // Thick rib/tube channel: Lx = 60 mm, Ly = 10 mm, Lz = 10 mm (6x6 cross-section, 12 axial)
  auto mesh = make_box_hex_mesh(12, 6, 6, 0.060, 0.010, 0.010);
  auto mat = make_test_polymer(1050.0, 2000.0, 0.22, 513.15);

  GasAssistSolver solver(mesh);
  ThreePhaseCLSVOFState state(mesh);
  state.initialize(0.0, 0.0, 1.0, 323.15, 0.0);  // Initially cavity filled with air

  GasAssistConfig cfg;
  cfg.assist_type = AssistFluidType::NitrogenGas;
  cfg.polymer_gate_patch = "x_min";
  cfg.assist_pin_patch = "x_min";
  cfg.vent_patch = "x_max";
  cfg.pin_radius_fraction = 0.55;
  cfg.T_melt = 513.15;
  cfg.T_assist = 323.15;
  cfg.T_mold_wall = 323.15;
  cfg.T_no_flow = 413.15;
  cfg.h_mold_wall = 2500.0;
  cfg.short_shot_fill_fraction = 0.72;
  cfg.P_polymer_inj = 2.0e6;
  cfg.t_short_shot_delay = 1.8;
  cfg.P_assist_pin = 1.4e6;
  cfg.P_vent = 0.0;
  cfg.t_assist_duration = 1.5;
  cfg.target_assist_fill_fraction = 0.30;
  cfg.dt = 0.01;
  cfg.cfl_max = 0.45;
  cfg.compression_c_alpha = 1.0;
  cfg.simple_correctors = 2;
  cfg.pcg_rel_tol = 1e-11;
  cfg.channel_axis = 0;
  cfg.rwt_num_stations = 12;

  const GasAssistResult res = solver.run_core_out(mat, cfg, state);

  REQUIRE(res.converged);
  REQUIRE(res.total_steps > 5);

  // Strict Tier-2 partition of unity, boundedness, and 3-phase mass conservation!
  REQUIRE(res.max_partition_unity_error < 1e-12);
  REQUIRE(res.min_phi_observed >= -1e-14);
  REQUIRE(res.max_phi_observed <= 1.0 + 1e-14);
  REQUIRE(res.polymer_mass_error < 1e-6);
  REQUIRE(res.assist_mass_error < 1e-6);
  REQUIRE(res.air_mass_error < 1e-6);
  REQUIRE(res.max_mass_error < 1e-6);

  // Physical hollow core-out & Residual Wall Thickness Ratio (RWT) in [0.15, 0.55]
  REQUIRE(res.final_assist_volume_fraction > 0.12);
  REQUIRE(res.gas_penetration_fraction > 0.25);
  REQUIRE(res.mean_rwt_radial >= 0.15);
  REQUIRE(res.mean_rwt_radial <= 0.55);

  // Verify gas core is concentrated in the hot center while polymer coats the cold mold walls
  const auto pp = state.host_phi_p();
  const auto pg = state.host_phi_g();
  const auto& cx = mesh.host_cell_cx();
  const auto& cy = mesh.host_cell_cy();
  const auto& cz = mesh.host_cell_cz();
  Real center_gas = 0.0, wall_polymer = 0.0;
  int center_cnt = 0, wall_cnt = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    if (cx[c] > 0.005 && cx[c] < 0.030) {
      const Real dy = std::abs(cy[c] - 0.005);
      const Real dz = std::abs(cz[c] - 0.005);
      if (dy < 0.002 && dz < 0.002) {
        center_gas += pg[c];
        ++center_cnt;
      } else if (dy > 0.0033 || dz > 0.0033) {
        wall_polymer += pp[c];
        ++wall_cnt;
      }
    }
  }
  REQUIRE(center_cnt > 0);
  REQUIRE(wall_cnt > 0);
  REQUIRE((center_gas / center_cnt) > 0.5);    // Hollow gas core along centerline
  REQUIRE((wall_polymer / wall_cnt) > 0.7);    // Residual polymer wall along mold walls
}
