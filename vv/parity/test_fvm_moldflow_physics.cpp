#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/fvm/fields.hpp>
#include <openmold/fvm/fill_pack_solver.hpp>
#include <openmold/fvm/moldflow_physics.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/process/controller.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace openmold;
using namespace openmold::mesh;
using namespace openmold::materials;
using namespace openmold::process;
using namespace openmold::fvm;

namespace {

constexpr Real kPi = 3.14159265358979323846;

void configure_slit_channel_bcs(FillPackSolver& solver, Real p_in, Real p_out, Real T_wall) {
  PatchBC wall{};
  wall.type = PatchBCType::Wall;
  wall.fixed_temp = true;
  wall.temperature = T_wall;
  solver.set_patch_bc("z_min", wall);
  solver.set_patch_bc("z_max", wall);

  PatchBC sym{};
  sym.type = PatchBCType::Symmetry;
  sym.fixed_temp = false;
  solver.set_patch_bc("y_min", sym);
  solver.set_patch_bc("y_max", sym);

  PatchBC inlet{};
  inlet.type = PatchBCType::Inlet;
  inlet.fixed_pressure = true;
  inlet.pressure = p_in;
  inlet.fixed_temp = false;
  inlet.temperature = T_wall;
  solver.set_patch_bc("x_min", inlet);

  PatchBC outlet{};
  outlet.type = PatchBCType::Outlet;
  outlet.fixed_pressure = true;
  outlet.pressure = p_out;
  outlet.fixed_temp = false;
  solver.set_patch_bc("x_max", outlet);
}

}  // namespace

// ============================================================================
// 1. Bagley / Cogswell Viscoelastic Gate Entrance Pressure Loss V&V
// ============================================================================
TEST_CASE("Moldflow Parity V&V: Bagley / Cogswell viscoelastic gate entrance pressure loss",
          "[parity][fvm][bagley][cogswell]") {
  SECTION("Exact analytical Cogswell power-law contraction formula (< 0.1%)") {
    const Real K = 8000.0;
    const Real n = 0.35;
    const Real eta_e = 4500.0;  // Explicit extensional viscosity [Pa*s]
    const Real D0 = 0.006;      // 6 mm runner
    const Real D1 = 0.0012;     // 1.2 mm pin gate (contraction ratio = 5.0)
    const Real Q = 4.0e-6;      // 4 cm^3/s
    const Real T = 513.15;
    const Real p = 2.0e7;

    auto mat = make_power_law_fluid(K, n, 1050.0, 2000.0, 0.19);

    BagleyJunctionConfig cfg{};
    cfg.model = BagleyModelType::Cogswell;
    cfg.upstream_diameter = D0;
    cfg.downstream_diameter = D1;
    cfg.extensional_viscosity = eta_e;
    cfg.apply_finite_contraction_factor = true;

    BagleyJunctionModel model(cfg);
    const auto res = model.evaluate_circular(mat, Q, D0, D1, T, p);

    // Independent exact analytical Cogswell (1972) derivation:
    const Real gamma_a = (32.0 * Q) / (kPi * D1 * D1 * D1);
    const Real gamma_w = ((3.0 * n + 1.0) / (4.0 * n)) * gamma_a;
    const Real tau_w = K * std::pow(gamma_w, n);
    const Real eta_s = tau_w / gamma_a;
    const Real beta = D0 / D1;
    const Real geom = std::sqrt((1.0 - std::pow(1.0 / beta, 3.0 * n)) *
                                (1.0 - std::pow(1.0 / beta, 3.0)));
    const Real dp_exact = (4.0 * std::sqrt(2.0) / (3.0 * (n + 1.0))) * gamma_a *
                          std::sqrt(eta_s * eta_e) * geom;

    const Real rel_err = std::abs(res.dp_cogswell - dp_exact) / dp_exact;

    // Also verify infinite-contraction inverse Cogswell identity:
    //   eta_e == 9*(n+1)^2 * dp^2 / (32 * eta_s * gamma_a^2)
    BagleyJunctionConfig inf_cfg = cfg;
    inf_cfg.apply_finite_contraction_factor = false;
    BagleyJunctionModel inf_model(inf_cfg);
    const auto inf_res = inf_model.evaluate_circular(mat, Q, D0, D1, T, p);
    const Real eta_e_recovered =
        (9.0 * (n + 1.0) * (n + 1.0) * inf_res.dp_cogswell * inf_res.dp_cogswell) /
        (32.0 * eta_s * gamma_a * gamma_a);
    const Real inv_err = std::abs(eta_e_recovered - eta_e) / eta_e;

    // Verify Moldflow Bagley junction-loss law dp_ent = c1 * tau_w^c2.
    BagleyJunctionConfig bag_cfg = cfg;
    bag_cfg.model = BagleyModelType::BagleyPowerLaw;
    bag_cfg.c1 = 0.025;
    bag_cfg.c2 = 1.32;
    bag_cfg.apply_finite_contraction_factor = false;
    BagleyJunctionModel bag_model(bag_cfg);
    const auto bag_res = bag_model.evaluate_gate(mat, Q, T, p);
    const Real dp_bag_exact = bag_cfg.c1 * std::pow(tau_w, bag_cfg.c2);
    const Real bag_err = std::abs(bag_res.dp_entrance - dp_bag_exact) / dp_bag_exact;

    // Verify tangent d(dp)/dQ > 0 and gate-pressure coupling hooks.
    Real ddp_dQ = 0.0;
    const Real dp_hook = model.gate_pressure_drop_and_tangent(mat, Q, T, p, ddp_dQ);
    REQUIRE(dp_hook == Catch::Approx(res.dp_entrance).epsilon(1e-12));
    REQUIRE(ddp_dQ > 0.0);
    REQUIRE(model.upstream_gate_pressure(mat, Q, T, p) ==
            Catch::Approx(p + res.dp_entrance).epsilon(1e-12));
    REQUIRE(model.cavity_effective_gate_pressure(mat, Q, T, p + res.dp_entrance) ==
            Catch::Approx(p).epsilon(1e-12));

    std::cout << "[Parity Bagley/Cogswell Analytical] dp_cogswell=" << (res.dp_cogswell / 1e6)
              << "MPa rel_err=" << (100.0 * rel_err) << "% inv_eta_e_err=" << (100.0 * inv_err)
              << "% bagley_err=" << (100.0 * bag_err) << "%\n";

    REQUIRE(rel_err < 1e-3);  // < 0.1%
    REQUIRE(inv_err < 1e-10);
    REQUIRE(bag_err < 1e-12);
    REQUIRE(res.dp_shear_entry == Catch::Approx(res.dp_extensional_entry).epsilon(1e-12));
  }

  SECTION("Realistic 15-30% gate pressure boost on pin-gated ABS part via FillPackSolver") {
    auto mat = make_generic_abs();
    const Real L = 0.14;    // 140 mm flow length
    const Real W = 0.02;
    const Real H = 0.0018;  // 1.8 mm thin-wall ABS housing
    auto plate = make_thin_wall_blm_prism_mesh(6, 2, 3, 4, L, W, H, 1.2);

    // Pin-gated ABS cavity: 6 mm runner -> 1.1 mm pin gate into 1.8 mm thin-wall plate.
    FillPackConfig cfg;
    cfg.p_ambient = 101325.0;
    cfg.alpha_p = 0.8;
    cfg.enable_bagley_loss = true;
    cfg.bagley_config.model = BagleyModelType::Cogswell;
    cfg.bagley_config.upstream_diameter = 0.006;    // 6.0 mm cold runner
    cfg.bagley_config.downstream_diameter = 0.0011; // 1.1 mm pin gate
    cfg.bagley_config.trouton_ratio = 28.0;         // Realistic viscoelastic ABS Trouton ratio
    cfg.bagley_config.apply_finite_contraction_factor = true;

    FillPackSolver solver(plate, mat, cfg);

    // Velocity-controlled filling flow across plate at 0.25 m/s -> Q = 9 cm^3/s
    PatchBC wall{};
    wall.type = PatchBCType::Wall;
    wall.fixed_temp = true;
    wall.temperature = 513.15;
    solver.set_patch_bc("z_min", wall);
    solver.set_patch_bc("z_max", wall);

    PatchBC sym{};
    sym.type = PatchBCType::Symmetry;
    sym.fixed_temp = false;
    solver.set_patch_bc("y_min", sym);
    solver.set_patch_bc("y_max", sym);

    PatchBC gate{};
    gate.type = PatchBCType::Inlet;
    gate.fixed_pressure = false;
    gate.velocity = Vec3{0.25, 0.0, 0.0};
    gate.fixed_temp = true;
    gate.temperature = 513.15;
    solver.set_patch_bc("x_min", gate);

    PatchBC outlet{};
    outlet.type = PatchBCType::Outlet;
    outlet.fixed_pressure = true;
    outlet.pressure = cfg.p_ambient;
    solver.set_patch_bc("x_max", outlet);

    SteadySlitOptions opts;
    opts.T_init = 513.15;
    opts.p_init = 1.0e7;
    opts.tol = 1e-7;
    opts.solve_energy = false;

    const auto res = solver.solve_steady_slit_flow(opts);
    REQUIRE(res.converged);

    const Real cavity_dp = res.max_pressure - cfg.p_ambient;
    const Real boost_pct = 100.0 * res.bagley_entrance_pressure_loss / cavity_dp;

    std::cout << "[Parity Pin-Gated ABS Bagley Boost] cavity_dP=" << (cavity_dp / 1e6)
              << "MPa bagley_dP=" << (res.bagley_entrance_pressure_loss / 1e6)
              << "MPa nozzle_P=" << (res.nozzle_pressure_with_bagley / 1e6)
              << "MPa boost=" << boost_pct << "%\n";

    REQUIRE(res.bagley_entrance_pressure_loss > 0.0);
    REQUIRE(res.nozzle_pressure_with_bagley ==
            Catch::Approx(res.max_pressure + res.bagley_entrance_pressure_loss).epsilon(1e-12));
    REQUIRE(boost_pct >= 15.0);
    REQUIRE(boost_pct <= 30.0);
  }
}

// ============================================================================
// 2. Navier-Mooney Wall Slip in 3D Slit Flow vs Exact Analytical Slip-Poiseuille
// ============================================================================
TEST_CASE("Moldflow Parity V&V: Navier-Mooney wall slip in 3D FVM slit flow",
          "[parity][fvm][wall_slip]") {
  const Real L = 0.04;
  const Real W = 0.01;
  const Real H = 0.002;
  auto blm = make_thin_wall_blm_prism_mesh(3, 1, 12, 8, L, W, H, 1.18);

  SECTION("Power-Law (n = 0.5) + nonlinear Mooney slip (tau_c > 0, m = 1.5) vs exact analytical (< 0.5%)") {
    const Real K = 4000.0;
    const Real n = 0.5;
    const Real G = 4.0e7;  // tau_w = G * H / 2 = 40 kPa
    const Real dp = G * L;

    auto mat = make_power_law_fluid(K, n, 1000.0, 2000.0, 0.2);

    WallSlipConfig slip_cfg{};
    slip_cfg.tau_c = 1.5e4;   // 15 kPa critical slip stress (< 40 kPa wall stress)
    slip_cfg.m = 1.5;         // Nonlinear Mooney exponent
    slip_cfg.beta_s = 3.0e-9; // Yields realistic +47.4% flow-rate boost (u_s = 0.0119 m/s)

    WallSlipModel slip_model(slip_cfg);
    const auto ref = slip_model.analytical_slit_poiseuille(H, G, K, n);
    REQUIRE(ref.u_slip > 0.01);
    REQUIRE(ref.flow_rate_boost_ratio > 1.2);

    // 1. Baseline no-slip solve
    FillPackConfig cfg_ns;
    cfg_ns.alpha_u = 1.0;
    cfg_ns.alpha_p = 0.8;
    cfg_ns.p_ambient = 0.0;
    cfg_ns.enable_wall_slip = false;
    FillPackSolver solver_ns(blm, mat, cfg_ns);
    configure_slit_channel_bcs(solver_ns, dp, 0.0, 500.0);

    SteadySlitOptions opts;
    opts.max_outer_iters = 250;
    opts.tol = 1e-8;
    opts.T_init = 500.0;
    opts.p_init = 0.5 * dp;
    opts.solve_energy = false;

    const auto res_ns = solver_ns.solve_steady_slit_flow(opts);
    REQUIRE(res_ns.converged);

    // 2. Navier-Mooney wall slip solve
    FillPackConfig cfg_slip = cfg_ns;
    cfg_slip.enable_wall_slip = true;
    cfg_slip.wall_slip_config = slip_cfg;
    FillPackSolver solver_slip(blm, mat, cfg_slip);
    configure_slit_channel_bcs(solver_slip, dp, 0.0, 500.0);

    const auto res_slip = solver_slip.solve_steady_slit_flow(opts);
    REQUIRE(res_slip.converged);

    const auto ux_ns = solver_ns.state().host_ux();
    const auto ux_slip = solver_slip.state().host_ux();
    const auto& cz = blm.host_cell_cz();
    const auto& vol = blm.host_cell_volumes();

    Real err_sq = 0.0, ref_sq = 0.0;
    Real q_ns = 0.0, q_slip = 0.0, v_tot = 0.0;
    for (Index c = 0; c < blm.num_cells(); ++c) {
      const Real u_ex = slip_model.analytical_slit_velocity(cz[c], H, G, K, n);
      const Real du = ux_slip[c] - u_ex;
      err_sq += du * du * vol[c];
      ref_sq += u_ex * u_ex * vol[c];
      q_ns += ux_ns[c] * vol[c];
      q_slip += ux_slip[c] * vol[c];
      v_tot += vol[c];
    }

    const Real rel_u_l2 = std::sqrt(err_sq / ref_sq);
    const Real u_avg_slip_num = q_slip / v_tot;
    const Real boost_num = q_slip / q_ns;
    const Real rel_q_err = std::abs(u_avg_slip_num - ref.u_avg_slip) / ref.u_avg_slip;
    const Real rel_boost_err =
        std::abs(boost_num - ref.flow_rate_boost_ratio) / ref.flow_rate_boost_ratio;
    const Real rel_us_err = std::abs(res_slip.max_wall_slip_velocity - ref.u_slip) / ref.u_slip;

    std::cout << "[Parity Navier-Mooney Wall Slip] vel_L2=" << (100.0 * rel_u_l2)
              << "% flow_err=" << (100.0 * rel_q_err) << "% boost=" << boost_num
              << " (exact=" << ref.flow_rate_boost_ratio << ", err=" << (100.0 * rel_boost_err)
              << "%) u_s=" << res_slip.max_wall_slip_velocity << " (exact=" << ref.u_slip
              << ", err=" << (100.0 * rel_us_err) << "%)\n";

    REQUIRE(rel_u_l2 < 0.005);      // < 0.5%
    REQUIRE(rel_q_err < 0.005);     // < 0.5%
    REQUIRE(rel_boost_err < 0.005); // < 0.5%
    REQUIRE(rel_us_err < 0.005);    // < 0.5%
  }

  SECTION("Sub-critical shear stress (tau_w < tau_c) enforces exact no-slip") {
    WallSlipConfig slip_cfg{};
    slip_cfg.tau_c = 1.0e5;  // 100 kPa threshold
    slip_cfg.m = 2.0;
    slip_cfg.beta_s = 1e-8;
    WallSlipModel model(slip_cfg);

    REQUIRE(model.slip_velocity(5.0e4) == 0.0);
    const auto st = model.solve_wall_face(0.1, 200.0, 5e-4, 1e-4);  // tau_ns = 40 kPa < 100 kPa
    REQUIRE(!st.is_slipping);
    REQUIRE(st.u_slip == 0.0);
    REQUIRE(st.tau_w == Catch::Approx(4.0e4).epsilon(1e-12));
  }
}

// ============================================================================
// 3. Sink Mark Depth Predictor V&V
// ============================================================================
TEST_CASE("Moldflow Parity V&V: Post-packing Sink Mark Depth Predictor",
          "[parity][fvm][sink_mark]") {
  auto abs_mat = make_generic_abs();
  auto pp_mat = make_generic_pp();
  SinkMarkPredictor predictor;

  SECTION("Monotonic sensitivity to t_r / H (0.4 -> 0.6 -> 0.8 -> 1.0) in realistic 5-80 um range") {
    const Real H = 0.0025;  // 2.5 mm nominal show-surface wall
    const std::vector<Real> ratios = {0.4, 0.6, 0.8, 1.0};
    std::vector<Real> depths_um;

    for (Real r : ratios) {
      SinkMarkFeature feat{};
      feat.type = SinkFeatureType::Rib;
      feat.wall_thickness = H;
      feat.rib_thickness = r * H;
      feat.root_fillet_radius = 0.1 * H;
      feat.local_pressure_Pa = 5.0e7;  // 50 MPa packing
      feat.core_temperature_K = 480.0;
      feat.frozen_layer_thickness = -1.0;
      feat.frozen_layer_fraction = 0.32;

      const auto res = predictor.predict(abs_mat, feat);
      depths_um.push_back(res.sink_depth_um);

      std::cout << "[Parity Sink Mark t_r/H=" << r << "] depth=" << res.sink_depth_um
                << " um index=" << res.sink_index_pct << "% D_hot=" << (res.hot_spot_diameter_m * 1e3)
                << " mm Sv=" << (100.0 * res.volumetric_shrinkage) << "%\n";

      REQUIRE(res.sink_depth_um >= 5.0);
      REQUIRE(res.sink_depth_um <= 80.0);
      REQUIRE(res.sink_index_pct == Catch::Approx(100.0 * res.sink_depth_m / H).epsilon(1e-12));
    }

    for (size_t i = 1; i < depths_um.size(); ++i) {
      REQUIRE(depths_um[i] > depths_um[i - 1]);
    }
  }

  SECTION("Monotonic reduction with packing pressure (30 -> 60 -> 90 MPa) & gate distance sensitivity") {
    const Real H = 0.0025;
    SinkMarkFeature feat{};
    feat.type = SinkFeatureType::Rib;
    feat.wall_thickness = H;
    feat.rib_thickness = 0.7 * H;
    feat.root_fillet_radius = 0.1 * H;
    feat.core_temperature_K = 480.0;
    feat.frozen_layer_thickness = -1.0;
    feat.frozen_layer_fraction = 0.32;

    feat.local_pressure_Pa = 3.0e7;
    const auto r30 = predictor.predict(abs_mat, feat);
    feat.local_pressure_Pa = 6.0e7;
    const auto r60 = predictor.predict(abs_mat, feat);
    feat.local_pressure_Pa = 9.0e7;
    const auto r90 = predictor.predict(abs_mat, feat);

    std::cout << "[Parity Sink Mark Pressure] 30MPa=" << r30.sink_depth_um
              << " um | 60MPa=" << r60.sink_depth_um
              << " um | 90MPa=" << r90.sink_depth_um << " um\n";

    REQUIRE(r30.sink_depth_um > r60.sink_depth_um);
    REQUIRE(r60.sink_depth_um > r90.sink_depth_um);
    REQUIRE(r90.sink_depth_um >= 5.0);
    REQUIRE(r30.sink_depth_um <= 80.0);

    // Gate distance attenuation increases sink mark depth away from gate.
    feat.local_pressure_Pa = 6.0e7;
    feat.apply_gate_distance_loss = true;
    feat.gate_distance = 0.01;
    const auto near_gate = predictor.predict(abs_mat, feat);
    feat.gate_distance = 0.15;
    const auto far_gate = predictor.predict(abs_mat, feat);
    REQUIRE(far_gate.sink_depth_um > near_gate.sink_depth_um);

    // Semi-crystalline PP has larger Tait shrinkage than amorphous ABS -> deeper sink mark.
    feat.apply_gate_distance_loss = false;
    const auto abs_res = predictor.predict(abs_mat, feat);
    const auto pp_res = predictor.predict(pp_mat, feat);
    REQUIRE(pp_res.sink_depth_um > abs_res.sink_depth_um);
  }

  SECTION("Integrated post-packing FillPackSolver cavity sink mark prediction") {
    auto mesh = make_box_hex_mesh(4, 2, 4, 0.03, 0.01, 0.0025);

    auto run_pack = [&](Real p_pack) {
      FillPackConfig cfg;
      cfg.p_ambient = 101325.0;
      cfg.compressible_packing = true;
      cfg.enable_sink_mark_prediction = true;
      cfg.sink_mark_config.default_rib_ratio = 0.65;

      FillPackSolver solver(mesh, abs_mat, cfg);
      PatchBC wall{};
      wall.type = PatchBCType::Wall;
      wall.fixed_temp = false;
      wall.h_conv = 0.0;
      solver.set_patch_bc("x_max", wall);
      solver.set_patch_bc("y_min", wall);
      solver.set_patch_bc("y_max", wall);
      solver.set_patch_bc("z_min", wall);
      solver.set_patch_bc("z_max", wall);

      PatchBC gate{};
      gate.type = PatchBCType::Inlet;
      gate.fixed_pressure = true;
      gate.pressure = p_pack;
      gate.fixed_temp = true;
      gate.temperature = 490.0;
      solver.set_patch_bc("x_min", gate);

      TaitPackingOptions opts;
      opts.T_init = 490.0;
      opts.p_init = 101325.0;
      opts.total_time = 0.25;
      opts.dt = 0.025;
      opts.solve_energy = false;
      return solver.solve_tait_cavity_packing(opts);
    };

    const auto low_p = run_pack(3.0e7);
    const auto high_p = run_pack(8.0e7);
    REQUIRE(low_p.max_sink_mark_depth_um > high_p.max_sink_mark_depth_um);
    REQUIRE(high_p.max_sink_mark_depth_um > 5.0);
    REQUIRE(low_p.max_sink_mark_depth_um < 80.0);
  }
}

// ============================================================================
// 4. Inertial Jetting Risk & Momentum Inertia Analyzer V&V
// ============================================================================
TEST_CASE("Moldflow Parity V&V: Inertial Jetting Risk Analyzer",
          "[parity][fvm][jetting]") {
  auto abs_mat = make_generic_abs();

  // Case A: High-speed small pin gate shooting straight into an open thick cavity -> JETTING!
  JettingInput pin_open{};
  pin_open.gate_type = GateGeometryType::PinGate;
  pin_open.volume_flow_rate = 1.2e-5;       // 12 cm^3/s -> v_g ~ 15.3 m/s through 1.0 mm pin gate
  pin_open.gate_diameter = 0.0010;          // 1.0 mm pin gate
  pin_open.gate_land_length = 0.0008;       // 0.8 mm short land
  pin_open.cavity_thickness = 0.0040;       // 4.0 mm thick open cavity (H_cav >> B * D_g)
  pin_open.wall_impingement_distance = 0.05; // 50 mm open space (50 * D_g)
  pin_open.melt_temp_K = 523.15;

  // Case B: Fan gate spanning cavity thickness -> SMOOTH FOUNTAIN FILL!
  JettingInput fan_gate{};
  fan_gate.gate_type = GateGeometryType::FanGate;
  fan_gate.volume_flow_rate = 1.2e-5;
  fan_gate.gate_diameter = 0.0022;          // 2.2 mm gate thickness -> B * D_g > H_cav
  fan_gate.gate_width = 0.015;              // 15 mm wide fan
  fan_gate.gate_land_length = 0.002;
  fan_gate.cavity_thickness = 0.0025;
  fan_gate.wall_impingement_distance = 0.05;
  fan_gate.melt_temp_K = 523.15;

  // Case C: Pin gate aimed directly into an opposing core/impingement wall at 1.5*D_g -> SMOOTH!
  JettingInput pin_impinging = pin_open;
  pin_impinging.wall_impingement_distance = 0.0015;  // 1.5 mm impingement breaks jet immediately

  const auto r_jet = JettingAnalyzer::analyze(abs_mat, pin_open);
  const auto r_fan = JettingAnalyzer::analyze(abs_mat, fan_gate);
  const auto r_imp = JettingAnalyzer::analyze(abs_mat, pin_impinging);

  std::cout << "[Parity Jetting Pin-Open] v_g=" << r_jet.gate_velocity << "m/s Re_g="
            << r_jet.gate_reynolds_number << " Wi=" << r_jet.weissenberg_number
            << " De=" << r_jet.deborah_number << " B=" << r_jet.die_swell_ratio
            << " clear=" << r_jet.clearance_ratio << " risk=" << r_jet.jetting_risk_index << "\n";
  std::cout << "[Parity Jetting Fan-Gate] v_g=" << r_fan.gate_velocity << "m/s clear="
            << r_fan.clearance_ratio << " risk=" << r_fan.jetting_risk_index << "\n";
  std::cout << "[Parity Jetting Impinging] imp_ratio=" << r_imp.impingement_ratio
            << " risk=" << r_imp.jetting_risk_index << "\n";

  REQUIRE(r_jet.is_jetting_prone);
  REQUIRE(r_jet.risk_level >= JettingRiskLevel::High);
  REQUIRE(r_jet.clearance_ratio > 1.2);
  REQUIRE(r_jet.gate_reynolds_number > 0.05);
  REQUIRE(r_jet.weissenberg_number > 1.0);
  REQUIRE(r_jet.deborah_number > 1.0);

  REQUIRE(!r_fan.is_jetting_prone);
  REQUIRE(r_fan.risk_level == JettingRiskLevel::Low);
  REQUIRE(r_fan.jetting_risk_index < 0.15);

  REQUIRE(!r_imp.is_jetting_prone);
  REQUIRE(r_imp.risk_level == JettingRiskLevel::Low);
  REQUIRE(r_imp.jetting_risk_index < 0.05);
}

// ============================================================================
// 5. Mold Core Shift Fluid-Structure Interaction (FSI) V&V
// ============================================================================
TEST_CASE("Moldflow Parity V&V: 3D Mold Core Shift FSI on 50 mm H13 syringe core pin",
          "[parity][fvm][core_shift][fsi]") {
  // Slender 50 mm H13 tool-steel syringe core pin (D = 6 mm, H0 = 1.0 mm annular barrel wall).
  CorePinSpec core{};
  core.length = 0.050;
  core.outer_diameter_base = 0.006;
  core.outer_diameter_tip = 0.006;
  core.inner_diameter = 0.0;
  core.youngs_modulus = 210.0e9;
  core.poissons_ratio = 0.30;
  core.nominal_wall_thickness = 0.001;
  core.support = CoreSupportType::Cantilever;
  core.use_timoshenko_shear = true;
  core.num_elements = 40;

  SECTION("Exact Euler-Bernoulli & Timoshenko beam deflection vs analytical (< 1%) across supports") {
    const Real dp_asym = 1.0e6;  // 1.0 MPa asymmetric pressure across core
    const Real q_unif = dp_asym * core.outer_diameter_base;
    const std::vector<Real> qx(static_cast<size_t>(core.num_elements + 1), q_unif);
    const std::vector<Real> qy(static_cast<size_t>(core.num_elements + 1), 0.0);

    for (bool timo : {false, true}) {
      for (CoreSupportType sup : {CoreSupportType::Cantilever, CoreSupportType::ClampedClamped,
                                  CoreSupportType::PinnedPinned, CoreSupportType::ClampedPinned}) {
        CorePinSpec spec = core;
        spec.use_timoshenko_shear = timo;
        spec.support = sup;
        CoreShiftSolver solver(spec);

        const auto res = solver.solve_beam(qx, qy);
        const Real w_exact = solver.analytical_uniform_load_max_deflection(q_unif);
        const Real rel_err = std::abs(res.max_deflection_m - w_exact) / w_exact;

        if (sup == CoreSupportType::Cantilever) {
          std::cout << "[Parity Core Beam Cantilever timo=" << timo << "] w_max="
                    << (res.max_deflection_m * 1e3) << "mm (exact=" << (w_exact * 1e3)
                    << "mm, err=" << (100.0 * rel_err) << "%) sigma_max="
                    << (res.max_bending_stress_Pa / 1e6) << "MPa\n";
        }
        REQUIRE(rel_err < 0.01);  // < 1% (actually < 0.05%!)
      }
    }
  }

  SECTION("Two-way FSI equilibrium convergence (< 1e-6) & tip-gated vs base-gated coupling") {
    CoreShiftSolver solver(core);
    const int nn = core.num_elements + 1;
    const std::vector<Real> base_dpx(static_cast<size_t>(nn), 3.0e5);  // 0.3 MPa initial asymmetry
    const std::vector<Real> base_dpy(static_cast<size_t>(nn), 0.0);

    // Tip-gated syringe: pressure drops fastest in thinned gap near tip -> self-amplifying core shift!
    CoreShiftFSIConfig fsi_tip{};
    fsi_tip.max_fsi_iters = 80;
    fsi_tip.fsi_rel_tol = 1e-7;
    fsi_tip.use_aitken_relaxation = true;
    fsi_tip.gate_location = CoreGateLocation::TipGated;
    fsi_tip.inlet_pressure_Pa = 5.0e6;   // 5 MPa sub-critical tip gate pressure (1.6x FSI amplification)
    fsi_tip.outlet_pressure_Pa = 101325.0;
    fsi_tip.power_law_index = 0.35;

    const auto res_tip = solver.solve_fsi(fsi_tip, base_dpx, base_dpy);

    // Base-gated barrel: self-centering restoring feedback reduces deflection vs one-way!
    CoreShiftFSIConfig fsi_base = fsi_tip;
    fsi_base.gate_location = CoreGateLocation::BaseGated;
    const auto res_base = solver.solve_fsi(fsi_base, base_dpx, base_dpy);

    std::cout << "[Parity Core-Shift 2-Way FSI Tip-Gated] iters=" << res_tip.fsi_iterations
              << " res=" << res_tip.fsi_residual
              << " one_way=" << (res_tip.one_way_tip_deflection_m * 1e3) << "mm"
              << " fsi_tip=" << (res_tip.tip_deflection_mag_m * 1e3) << "mm"
              << " amp=" << res_tip.fsi_amplification_factor
              << "x wall=[" << (res_tip.min_wall_thickness_m * 1e3) << ", "
              << (res_tip.max_wall_thickness_m * 1e3) << "]mm\n";
    std::cout << "[Parity Core-Shift 2-Way FSI Base-Gated] iters=" << res_base.fsi_iterations
              << " res=" << res_base.fsi_residual
              << " amp=" << res_base.fsi_amplification_factor << "x\n";

    REQUIRE(res_tip.converged);
    REQUIRE(res_tip.fsi_residual < 1e-6);
    REQUIRE(res_tip.fsi_amplification_factor > 1.05);
    REQUIRE(res_tip.min_wall_thickness_m ==
            Catch::Approx(core.nominal_wall_thickness - res_tip.tip_deflection_mag_m).epsilon(1e-12));
    REQUIRE(res_tip.max_wall_thickness_m ==
            Catch::Approx(core.nominal_wall_thickness + res_tip.tip_deflection_mag_m).epsilon(1e-12));

    REQUIRE(res_base.converged);
    REQUIRE(res_base.fsi_residual < 1e-6);
    REQUIRE(res_base.fsi_amplification_factor < 1.0);
  }

  SECTION("3D FVM pressure field projection onto core pin axis") {
    // Build a 3D box mesh surrounding a core pin centered at (0.005, 0.005, 0..0.05)
    auto mesh = make_box_hex_mesh(4, 4, 10, 0.010, 0.010, 0.050);
    FVMState st(mesh);

    const auto& cx = mesh.host_cell_cx();
    auto p_m = Kokkos::create_mirror_view(st.p);
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      // Higher pressure on -x side (x < 0.005) by 1.2 MPa -> pushes core in +x direction.
      p_m(c) = (cx[c] < 0.005) ? 2.2e6 : 1.0e6;
    }
    Kokkos::deep_copy(st.p, p_m);

    CorePinSpec pin = core;
    pin.base_origin = Vec3{0.005, 0.005, 0.0};
    pin.axis_dir = Vec3{0.0, 0.0, 1.0};
    pin.num_elements = 10;

    CoreShiftSolver solver(pin);
    std::vector<Real> qx, qy;
    solver.project_fvm_pressure_load(mesh, st, qx, qy);
    const auto res = solver.solve_beam(qx, qy);

    const Real expected_q = 1.2e6 * pin.outer_diameter_base;
    REQUIRE(qx[5] == Catch::Approx(expected_q).epsilon(1e-6));
    REQUIRE(std::abs(qy[5]) < 1e-6);
    REQUIRE(res.tip_deflection_x_m > 0.0);
    REQUIRE(std::abs(res.tip_deflection_y_m) < 1e-12);
  }
}
