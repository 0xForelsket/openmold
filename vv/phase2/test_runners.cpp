#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/materials/opms.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/mesh/mesh.hpp>
#include <openmold/runners/runner_solver.hpp>

#include <cmath>
#include <vector>

using namespace openmold;
using namespace openmold::materials;
using namespace openmold::runners;

namespace {

constexpr Real kPi = 3.141592653589793238462643383279502884;

/// Build a single straight circular pipe network from (0,0,0) to (0,0,L).
RunnerNetwork make_single_pipe(Real radius,
                               Real length,
                               int n_axial = 8,
                               int n_radial = 12,
                               RunnerThermalMode thermal_mode = RunnerThermalMode::ColdRunner,
                               Real wall_temp_K = 333.15,
                               Real wall_htc = 1e9) {
  RunnerNetwork net;
  const Index n0 = net.add_node({0.0, 0.0, 0.0}, NodeType::Inlet, "inlet");
  const Index n1 = net.add_node({0.0, 0.0, length}, NodeType::Gate, "gate_0", 0);
  RunnerSegmentSpec spec;
  spec.node_start = n0;
  spec.node_end = n1;
  spec.section = CrossSectionSpec::make_circular(radius);
  spec.thermal_mode = thermal_mode;
  spec.role = SegmentRole::PrimaryRunner;
  spec.wall_temp_K = wall_temp_K;
  spec.wall_htc = wall_htc;
  spec.num_axial_cvs = n_axial;
  spec.num_radial_shells = n_radial;
  net.add_segment(spec);
  return net;
}

/// Build a 4-cavity H-runner tree:
///   Sprue (0->1) -> Primary Left (1->2), Primary Right (1->3)
///                -> Secondary (2->4, 2->5, 3->6, 3->7)
///                -> Pin Gates (4->8, 5->9, 6->10, 7->11)
RunnerNetwork make_h_runner_4cav(Real L_sec_left,
                                 Real L_sec_right,
                                 Real R_sec_left,
                                 Real R_sec_right,
                                 Real R_gate = 0.0008,
                                 Real wall_temp_K = 333.15) {
  RunnerNetwork net;
  const Index n0 = net.add_node({0.0, 0.0, 0.0}, NodeType::Inlet, "sprue_inlet");
  const Index n1 = net.add_node({0.0, 0.0, 0.050}, NodeType::Junction, "sprue_base");

  const Index n2 = net.add_node({-0.030, 0.0, 0.050}, NodeType::Junction, "pri_left");
  const Index n3 = net.add_node({+0.030, 0.0, 0.050}, NodeType::Junction, "pri_right");

  const Index n4 = net.add_node({-0.030, +L_sec_left, 0.050}, NodeType::Junction, "sec_0");
  const Index n5 = net.add_node({-0.030, -L_sec_left, 0.050}, NodeType::Junction, "sec_1");
  const Index n6 = net.add_node({+0.030, +L_sec_right, 0.050}, NodeType::Junction, "sec_2");
  const Index n7 = net.add_node({+0.030, -L_sec_right, 0.050}, NodeType::Junction, "sec_3");

  const Real L_gate = 0.0025;
  const Index n8 = net.add_node({-0.030, +L_sec_left, 0.050 + L_gate}, NodeType::Gate, "gate_0", 0);
  const Index n9 = net.add_node({-0.030, -L_sec_left, 0.050 + L_gate}, NodeType::Gate, "gate_1", 1);
  const Index n10 = net.add_node({+0.030, +L_sec_right, 0.050 + L_gate}, NodeType::Gate, "gate_2", 2);
  const Index n11 = net.add_node({+0.030, -L_sec_right, 0.050 + L_gate}, NodeType::Gate, "gate_3", 3);

  // Sprue (tapered 2.5mm -> 3.5mm)
  net.add_segment(n0, n1, CrossSectionSpec::make_circular(0.0025, 0.0035),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::Sprue, 8, 12, "sprue");

  // Primary runners (R = 3.0mm)
  net.add_segment(n1, n2, CrossSectionSpec::make_circular(0.0030),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::PrimaryRunner, 6, 12, "pri_L");
  net.add_segment(n1, n3, CrossSectionSpec::make_circular(0.0030),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::PrimaryRunner, 6, 12, "pri_R");

  // Secondary runners
  net.add_segment(n2, n4, CrossSectionSpec::make_circular(R_sec_left),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::SecondaryRunner, 6, 12, "sec_0");
  net.add_segment(n2, n5, CrossSectionSpec::make_circular(R_sec_left),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::SecondaryRunner, 6, 12, "sec_1");
  net.add_segment(n3, n6, CrossSectionSpec::make_circular(R_sec_right),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::SecondaryRunner, 6, 12, "sec_2");
  net.add_segment(n3, n7, CrossSectionSpec::make_circular(R_sec_right),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::SecondaryRunner, 6, 12, "sec_3");

  // Pin gates
  net.add_segment(n4, n8, CrossSectionSpec::make_circular(R_gate),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::PinGate, 4, 12, "gate_seg_0");
  net.add_segment(n5, n9, CrossSectionSpec::make_circular(R_gate),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::PinGate, 4, 12, "gate_seg_1");
  net.add_segment(n6, n10, CrossSectionSpec::make_circular(R_gate),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::PinGate, 4, 12, "gate_seg_2");
  net.add_segment(n7, n11, CrossSectionSpec::make_circular(R_gate),
                  RunnerThermalMode::ColdRunner, wall_temp_K, SegmentRole::PinGate, 4, 12, "gate_seg_3");

  return net;
}

}  // namespace

// ============================================================================
// Tier-1 Benchmark 1: Analytical Power-Law Hagen-Poiseuille Circular Pipe Flow
// ============================================================================

TEST_CASE("Analytical Power-Law Hagen-Poiseuille circular pipe flow (n=1.0, 0.5, 0.35)",
          "[runners][tier1][poiseuille]") {
  const Real R = 0.003;    // 3 mm radius (6 mm diameter runner)
  const Real L = 0.120;    // 120 mm length
  const Real Q = 1.5e-5;   // 15 cm^3/s
  const Real rho = 1050.0;
  const Real cp = 2000.0;
  const Real k = 0.20;

  struct CaseSpec {
    Real K;
    Real n;
  };
  const std::vector<CaseSpec> cases = {
      {250.0, 1.0},     // Newtonian
      {8000.0, 0.5},    // Moderate shear-thinning
      {25000.0, 0.35},  // Strong polymer melt shear-thinning
  };

  for (const auto& c : cases) {
    PolymerMaterial mat = make_power_law_fluid(c.K, c.n, rho, cp, k);
    RunnerNetwork net = make_single_pipe(R, L, 8, 12);
    RunnerSolverConfig cfg;
    cfg.isothermal = true;

    RunnerNetworkSolver solver(net, mat, cfg);
    solver.set_inlet_flow_rate(Q, 500.0);
    solver.set_gate_pressure(0, 0.0);

    const auto res = solver.solve_isothermal_steady();
    REQUIRE(res.converged);
    REQUIRE(res.mass_balance_error < 1e-8);

    // Exact analytical Power-Law Hagen-Poiseuille solution:
    //   gamma_dot_w = ((3n + 1) / n) * Q / (pi * R^3)
    //   dp = (2 * K * L / R) * gamma_dot_w^n
    //   u_max = ((3n + 1) / (n + 1)) * (Q / (pi * R^2))
    const Real gd_w_exact = ((3.0 * c.n + 1.0) / c.n) * Q / (kPi * R * R * R);
    const Real dp_exact = (2.0 * c.K * L / R) * std::pow(gd_w_exact, c.n);
    const Real u_mean_exact = Q / (kPi * R * R);
    const Real u_max_exact = ((3.0 * c.n + 1.0) / (c.n + 1.0)) * u_mean_exact;

    const Real dp_rel_err = std::abs(res.inlet_pressure - dp_exact) / dp_exact;
    const Real umax_rel_err =
        std::abs(res.segments[0].centerline_velocity_outlet - u_max_exact) / u_max_exact;
    const Real gdw_rel_err =
        std::abs(res.segments[0].wall_shear_rate_outlet - gd_w_exact) / gd_w_exact;

    REQUIRE(dp_rel_err < 0.01);
    REQUIRE(umax_rel_err < 0.01);
    REQUIRE(gdw_rel_err < 0.01);

    // Verify full radial velocity profile across all 12 shells matches u(r) = u_max*(1-(r/R)^((n+1)/n))
    const auto& cv = res.segments[0].axial_states.back();
    REQUIRE(cv.u.size() == 12);
    for (std::size_t j = 0; j < cv.u.size(); ++j) {
      const Real ra = cv.r_faces[j];
      const Real rb = cv.r_faces[j + 1];
      const Real p_exp = (c.n + 1.0) / c.n;
      // Exact shell-averaged velocity: (2/(rb^2-ra^2)) * int_ra^rb r * u_max*(1-(r/R)^p) dr
      const Real r2_diff = rb * rb - ra * ra;
      const Real rp2_diff = (std::pow(rb / R, p_exp) * rb * rb - std::pow(ra / R, p_exp) * ra * ra);
      const Real u_shell_exact =
          u_max_exact * (1.0 - (2.0 / (p_exp + 2.0)) * rp2_diff / r2_diff);
      REQUIRE(std::abs(cv.u[j] - u_shell_exact) / u_max_exact < 0.01);
    }

    // Verify exact round-trip under pressure-controlled inlet BC
    solver.set_inlet_pressure(dp_exact, 500.0);
    const auto res_p = solver.solve_isothermal_steady();
    REQUIRE(res_p.converged);
    const Real Q_rel_err = std::abs(res_p.total_volume_flow_rate - Q) / Q;
    REQUIRE(Q_rel_err < 0.01);
  }
}

// ============================================================================
// Tier-1 Benchmark 2: Tapered Conical Sprue, Annular & Trapezoidal Sections
// ============================================================================

TEST_CASE("Tapered sprue, annular Poiseuille, and trapezoidal runner cross-sections",
          "[runners][tier1][sections]") {
  SECTION("Tapered conical sprue Power-Law integral (n = 0.5)") {
    const Real R0 = 0.0020;  // 2.0 mm nozzle entry radius
    const Real R1 = 0.0040;  // 4.0 mm sprue base radius
    const Real L = 0.060;    // 60 mm sprue length
    const Real K = 10000.0;
    const Real n = 0.5;
    const Real Q = 1.2e-5;

    PolymerMaterial mat = make_power_law_fluid(K, n, 1050.0, 2000.0, 0.2);

    RunnerNetwork net;
    const Index n0 = net.add_node({0.0, 0.0, 0.0}, NodeType::Inlet, "nozzle");
    const Index n1 = net.add_node({0.0, 0.0, L}, NodeType::Gate, "sprue_exit", 0);
    net.add_segment(n0, n1, CrossSectionSpec::make_circular(R0, R1),
                    RunnerThermalMode::ColdRunner, 333.15, SegmentRole::Sprue, 32, 12);

    RunnerSolverConfig cfg;
    cfg.isothermal = true;
    RunnerNetworkSolver solver(net, mat, cfg);
    solver.set_inlet_flow_rate(Q, 500.0);
    const auto res = solver.solve_isothermal_steady();
    REQUIRE(res.converged);

    // Exact integral of (2K/R(z)) * (((3n+1)/n)*Q/(pi*R(z)^3))^n dz for linear R(z):
    const Real coeff = 2.0 * K * std::pow(((3.0 * n + 1.0) / n) * Q / kPi, n);
    const Real dp_exact =
        coeff * (L / (3.0 * n * (R1 - R0))) * (std::pow(R0, -3.0 * n) - std::pow(R1, -3.0 * n));

    const Real rel_err = std::abs(res.inlet_pressure - dp_exact) / dp_exact;
    REQUIRE(rel_err < 0.01);
  }

  SECTION("Analytical Newtonian annular Poiseuille flow (hot-runner torpedo annulus)") {
    const Real Ri = 0.0020;
    const Real Ro = 0.0050;
    const Real L = 0.080;
    const Real mu = 300.0;
    const Real dp = 1.5e6;  // 1.5 MPa

    PolymerMaterial mat = make_power_law_fluid(mu, 1.0, 1000.0, 2000.0, 0.2);

    RunnerNetwork net;
    const Index n0 = net.add_node({0.0, 0.0, 0.0}, NodeType::Inlet, "inlet");
    const Index n1 = net.add_node({0.0, 0.0, L}, NodeType::Gate, "drop_exit", 0);
    net.add_segment(n0, n1, CrossSectionSpec::make_annular(Ri, Ro),
                    RunnerThermalMode::HotRunner, 513.15, SegmentRole::HotDrop, 6, 12);

    RunnerSolverConfig cfg;
    cfg.isothermal = true;
    RunnerNetworkSolver solver(net, mat, cfg);
    solver.set_inlet_pressure(dp, 513.15);
    const auto res = solver.solve_isothermal_steady();
    REQUIRE(res.converged);

    const Real G = dp / L;
    const Real r0_sq = (Ro * Ro - Ri * Ri) / (2.0 * std::log(Ro / Ri));
    const Real Q_exact =
        (kPi * G / (8.0 * mu)) *
        (std::pow(Ro, 4) - std::pow(Ri, 4) -
         std::pow(Ro * Ro - Ri * Ri, 2) / std::log(Ro / Ri));
    const Real umax_exact =
        (G / (4.0 * mu)) * (Ro * Ro - r0_sq + 2.0 * r0_sq * std::log(std::sqrt(r0_sq) / Ro));

    REQUIRE(std::abs(res.total_volume_flow_rate - Q_exact) / Q_exact < 0.01);
    REQUIRE(std::abs(res.segments[0].centerline_velocity_outlet - umax_exact) / umax_exact < 0.01);
  }

  SECTION("Trapezoidal cold runner geometry and flow consistency") {
    const auto trap = CrossSectionSpec::make_trapezoidal(0.006, 0.004, 0.005);
    const Real A_expected = 0.5 * (0.006 + 0.004) * 0.005;
    REQUIRE(trap.area() == Catch::Approx(A_expected).epsilon(1e-12));
    REQUIRE(trap.hydraulic_radius() > 0.002);
    REQUIRE(trap.area_scale() > 1.0);

    PolymerMaterial mat = make_generic_abs();
    RunnerNetwork net;
    const Index n0 = net.add_node({0.0, 0.0, 0.0}, NodeType::Inlet, "inlet");
    const Index n1 = net.add_node({0.080, 0.0, 0.0}, NodeType::Gate, "gate", 0);
    net.add_segment(n0, n1, trap, RunnerThermalMode::ColdRunner, 333.15,
                    SegmentRole::PrimaryRunner, 8, 12);

    RunnerNetworkSolver solver(net, mat);
    solver.set_inlet_flow_rate(1.0e-5, 513.15);
    const auto res = solver.solve_steady();
    REQUIRE(res.converged);
    REQUIRE(res.inlet_pressure > 1e5);
    REQUIRE(res.segments[0].axial_states.back().mean_velocity ==
            Catch::Approx(1.0e-5 / A_expected).epsilon(1e-2));
  }
}

// ============================================================================
// Tier-1 Benchmark 3: Non-Isothermal Cross-WLF Viscous Shear Heating & Frozen Skin
// ============================================================================

TEST_CASE("Non-isothermal Cross-WLF viscous shear heating and radial frozen skin development",
          "[runners][tier1][thermal][cross_wlf]") {
  SECTION("Exact adiabatic mechanical-to-thermal viscous heating energy balance") {
    // In an insulated pipe (wall_htc = 0) with incompressible fluid (beta = 0):
    //   m_dot * cp * (T_bulk_out - T_in) == dp * Q  =>  dT_bulk == dp / (rho * cp)
    const Real R = 0.002;
    const Real L = 0.150;
    const Real Q = 2.0e-5;
    const Real rho = 1000.0;
    const Real cp = 2000.0;
    const Real k = 0.20;
    const Real T_in = 500.0;

    PolymerMaterial mat = make_power_law_fluid(18000.0, 0.4, rho, cp, k);
    RunnerNetwork net = make_single_pipe(R, L, 24, 12, RunnerThermalMode::HotRunner, T_in, 0.0);

    RunnerSolverConfig cfg;
    cfg.include_viscous_heating = true;
    cfg.include_compressive_heating = false;
    RunnerNetworkSolver solver(net, mat, cfg);
    solver.set_inlet_flow_rate(Q, T_in);

    const auto res = solver.solve_steady();
    REQUIRE(res.converged);

    const Real dT_exact = res.inlet_pressure / (rho * cp);
    const Real dT_num = res.segments[0].outlet_bulk_temp - T_in;
    REQUIRE(dT_exact > 5.0);  // Substantial measurable viscous heating (> 5 K)
    REQUIRE(std::abs(dT_num - dT_exact) / dT_exact < 0.01);
  }

  SECTION("Cross-WLF ABS cold runner: near-wall shear heating peak, frozen skin & hot-runner contrast") {
    PolymerMaterial abs = make_generic_abs();
    const Real T_melt = abs.T_melt_ref;  // 513.15 K
    const Real T_wall = abs.T_mold_ref;  // 333.15 K
    const Real T_nf = abs.cross_wlf.T_no_flow;  // 413.15 K
    const Real R = 0.0020;  // 2 mm radius
    const Real L = 0.120;   // 120 mm runner
    const Real Q = 2.5e-5;  // High shear rate flow

    // 1. Cold runner with viscous heating enabled
    RunnerNetwork cold_net =
        make_single_pipe(R, L, 16, 12, RunnerThermalMode::ColdRunner, T_wall, 1e9);
    RunnerSolverConfig cfg_vh;
    cfg_vh.include_viscous_heating = true;
    cfg_vh.include_compressive_heating = false;

    RunnerNetworkSolver cold_solver(cold_net, abs, cfg_vh);
    cold_solver.set_inlet_flow_rate(Q, T_melt);
    const auto cold_res = cold_solver.solve_steady();
    REQUIRE(cold_res.converged);

    // 2. Cold runner with viscous heating disabled (comparison baseline)
    RunnerSolverConfig cfg_novh = cfg_vh;
    cfg_novh.include_viscous_heating = false;
    RunnerNetworkSolver cold_novh_solver(cold_net, abs, cfg_novh);
    cold_novh_solver.set_inlet_flow_rate(Q, T_melt);
    const auto cold_novh_res = cold_novh_solver.solve_steady();
    REQUIRE(cold_novh_res.converged);

    // Viscous shear heating must raise peak & outlet temperatures above no-shear-heating baseline
    REQUIRE(cold_res.segments[0].max_temp > T_melt + 1.0);
    REQUIRE(cold_res.segments[0].outlet_bulk_temp > cold_novh_res.segments[0].outlet_bulk_temp + 2.0);
    // And shear-heating viscosity reduction lowers required pressure drop compared to no-VH cold run
    REQUIRE(cold_res.inlet_pressure < cold_novh_res.inlet_pressure);

    // Radial frozen skin develops along cold wall (outermost shell below T_no_flow, core molten)
    const auto& first_cv = cold_res.segments[0].axial_states.front();
    const auto& last_cv = cold_res.segments[0].axial_states.back();
    REQUIRE(last_cv.T.back() < T_nf);
    REQUIRE(last_cv.T.front() > T_nf);
    REQUIRE(last_cv.frozen_fraction > 0.02);
    REQUIRE(last_cv.frozen_fraction < 0.85);
    // Frozen skin grows downstream along the cold runner
    REQUIRE(last_cv.frozen_fraction > first_cv.frozen_fraction);

    // 3. Hot runner at T_hot = T_melt: zero frozen skin and lower pressure drop than cold runner
    RunnerNetwork hot_net =
        make_single_pipe(R, L, 16, 12, RunnerThermalMode::HotRunner, T_melt, 1e9);
    RunnerNetworkSolver hot_solver(hot_net, abs, cfg_vh);
    hot_solver.set_inlet_flow_rate(Q, T_melt);
    const auto hot_res = hot_solver.solve_steady();
    REQUIRE(hot_res.converged);
    REQUIRE(hot_res.segments[0].max_frozen_fraction == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(hot_res.inlet_pressure < cold_res.inlet_pressure);
  }
}

// ============================================================================
// Tier-1 Benchmark 4: Multi-Cavity Balanced vs Unbalanced H-Runner Tree
// ============================================================================

TEST_CASE("Multi-cavity naturally balanced vs unbalanced H-runner tree flow distribution",
          "[runners][tier1][network][balance]") {
  PolymerMaterial abs = make_generic_abs();
  const Real T_melt = abs.T_melt_ref;
  const Real T_wall = abs.T_mold_ref;
  const Real Q_total = 3.2e-5;  // 32 cm^3/s total injection rate

  SECTION("Naturally balanced 4-cavity H-runner tree") {
    RunnerNetwork net = make_h_runner_4cav(0.035, 0.035, 0.0025, 0.0025, 0.0008, T_wall);
    RunnerNetworkSolver solver(net, abs);
    solver.set_inlet_flow_rate(Q_total, T_melt);

    const auto res = solver.solve_steady();
    REQUIRE(res.converged);
    REQUIRE(res.gates.size() == 4);
    REQUIRE(res.mass_balance_error < 1e-7);

    // Exact 4-way flow split, zero imbalance, identical bulk outlet temperatures
    REQUIRE(res.flow_imbalance_ratio < 1e-6);
    Real sum_mdot_gates = 0.0;
    for (int g = 0; g < 4; ++g) {
      sum_mdot_gates += res.gates[g].gate_mass_flux;
      REQUIRE(res.gates[g].gate_volume_flux ==
              Catch::Approx(res.gates[0].gate_volume_flux).epsilon(1e-6));
      REQUIRE(res.gates[g].gate_bulk_temp ==
              Catch::Approx(res.gates[0].gate_bulk_temp).epsilon(1e-6));
      REQUIRE(res.gates[g].frozen_fraction ==
              Catch::Approx(res.gates[0].frozen_fraction).epsilon(1e-6));
    }
    REQUIRE(std::abs(sum_mdot_gates - res.total_mass_flow_rate) / res.total_mass_flow_rate < 1e-7);
  }

  SECTION("Unbalanced 4-cavity tree vs diameter-balanced tree") {
    // Left cavities have 25 mm secondary runners; right cavities have 45 mm secondary runners
    // (same 2.5 mm radius -> right branches have higher hydraulic resistance and shear-thinning
    // amplifies the flow split!).
    RunnerNetwork unbal_net = make_h_runner_4cav(0.025, 0.045, 0.0025, 0.0025, 0.0009, T_wall);
    RunnerNetworkSolver unbal_solver(unbal_net, abs);
    unbal_solver.set_inlet_flow_rate(Q_total, T_melt);

    const auto unbal = unbal_solver.solve_steady();
    REQUIRE(unbal.converged);
    REQUIRE(unbal.mass_balance_error < 1e-7);

    // Short branches (gates 0,1) receive significantly more flow than long branches (gates 2,3)
    const Real Q_short = unbal.gates[0].gate_volume_flux;
    const Real Q_long = unbal.gates[2].gate_volume_flux;
    REQUIRE(Q_short > Q_long * 1.20);
    REQUIRE(unbal.flow_imbalance_ratio > 0.15);
    // Symmetric pair consistency: gate 0 == gate 1 and gate 2 == gate 3
    REQUIRE(unbal.gates[0].gate_volume_flux ==
            Catch::Approx(unbal.gates[1].gate_volume_flux).epsilon(1e-6));
    REQUIRE(unbal.gates[2].gate_volume_flux ==
            Catch::Approx(unbal.gates[3].gate_volume_flux).epsilon(1e-6));

    // Verify exact path pressure drop balance:
    //   dp(sprue) + dp(pri_L) + dp(sec_0) + dp(gate_0) == p_inlet - p_gate_0
    //   dp(sprue) + dp(pri_R) + dp(sec_2) + dp(gate_2) == p_inlet - p_gate_2
    const Real dp_path_left = unbal.segments[0].pressure_drop + unbal.segments[1].pressure_drop +
                              unbal.segments[3].pressure_drop + unbal.segments[7].pressure_drop;
    const Real dp_path_right = unbal.segments[0].pressure_drop + unbal.segments[2].pressure_drop +
                               unbal.segments[5].pressure_drop + unbal.segments[9].pressure_drop;
    REQUIRE(dp_path_left == Catch::Approx(unbal.inlet_pressure).epsilon(1e-6));
    REQUIRE(dp_path_right == Catch::Approx(unbal.inlet_pressure).epsilon(1e-6));
    REQUIRE(dp_path_left == Catch::Approx(dp_path_right).epsilon(1e-6));

    // Artificial non-Newtonian runner balancing:
    // For shear-thinning flow (dp ~ L / R^(3n+1)), equal resistance requires
    // R_right = R_left * (L_right / L_left)^(1 / (3n + 1)) ~ 2.5mm * (45/25)^(1/1.84) ~ 3.44mm.
    const Real R_balanced = 0.0025 * std::pow(0.045 / 0.025, 1.0 / (3.0 * abs.cross_wlf.n + 1.0));
    RunnerNetwork bal_net = make_h_runner_4cav(0.025, 0.045, 0.0025, R_balanced, 0.0009, T_wall);
    RunnerNetworkSolver bal_solver(bal_net, abs);
    bal_solver.set_inlet_flow_rate(Q_total, T_melt);
    const auto bal = bal_solver.solve_steady();
    REQUIRE(bal.converged);
    REQUIRE(bal.mass_balance_error < 1e-7);
    REQUIRE(bal.flow_imbalance_ratio < unbal.flow_imbalance_ratio * 0.25);
    REQUIRE(bal.flow_imbalance_ratio < 0.10);
  }
}

// ============================================================================
// Tier-1 Benchmark 5: Gate Freeze-Off Detection During Holding / Cooling
// ============================================================================

TEST_CASE("Automatic gate freeze-off detection during packing and holding",
          "[runners][tier1][gate_freeze]") {
  PolymerMaterial abs = make_generic_abs();
  const Real T_melt = abs.T_melt_ref;  // 513.15 K
  const Real T_wall = abs.T_mold_ref;  // 333.15 K

  // Sprue (R=3.5mm, L=45mm) -> Primary Runner (R=2.8mm, L=50mm) -> Pin Gate (R=0.55mm, L=2.5mm)
  RunnerNetwork net;
  const Index n0 = net.add_node({0.0, 0.0, 0.0}, NodeType::Inlet, "nozzle");
  const Index n1 = net.add_node({0.0, 0.0, 0.045}, NodeType::Junction, "sprue_base");
  const Index n2 = net.add_node({0.050, 0.0, 0.045}, NodeType::Junction, "runner_end");
  const Index n3 = net.add_node({0.050, 0.0, 0.0475}, NodeType::Gate, "pin_gate", 0);

  net.add_segment(n0, n1, CrossSectionSpec::make_circular(0.0028, 0.0038),
                  RunnerThermalMode::ColdRunner, T_wall, SegmentRole::Sprue, 6, 12, "sprue");
  net.add_segment(n1, n2, CrossSectionSpec::make_circular(0.0028),
                  RunnerThermalMode::ColdRunner, T_wall, SegmentRole::PrimaryRunner, 6, 12, "runner");
  net.add_segment(n2, n3, CrossSectionSpec::make_circular(0.00055),
                  RunnerThermalMode::ColdRunner, T_wall, SegmentRole::PinGate, 4, 12, "pin_gate");

  RunnerSolverConfig cfg;
  cfg.gate_freeze_threshold = 0.95;
  RunnerNetworkSolver solver(net, abs, cfg);
  solver.reset(T_melt, 0.0);

  // Phase 1: Active filling (0.3 s at Q = 1.0e-5 m^3/s) -> gate stays molten
  solver.set_inlet_flow_rate(1.0e-5, T_melt);
  solver.set_gate_pressure(0, 0.0);
  RunnerNetworkResult fill_res;
  for (int step = 0; step < 6; ++step) {
    fill_res = solver.step(0.05);
  }
  REQUIRE(fill_res.converged);
  REQUIRE_FALSE(fill_res.gates[0].is_frozen);
  REQUIRE(fill_res.gates[0].frozen_fraction < 0.70);
  REQUIRE(fill_res.gates[0].gate_mass_flux > 5e-3);

  // Phase 2: Packing / Holding under constant pressure drop (p_in = 45 MPa, p_cav = 44 MPa)
  // Low packing flow lets the thin 1.1 mm pin gate conduct heat to the cold steel wall and freeze!
  solver.set_inlet_pressure(4.5e7, T_melt);
  solver.set_gate_pressure(0, 4.4e7);

  const auto pack_start = solver.step(0.05);
  const Real mdot_pack_initial = pack_start.gates[0].gate_mass_flux;
  REQUIRE(mdot_pack_initial > 0.0);

  Real prev_frozen = pack_start.gates[0].frozen_fraction;
  RunnerNetworkResult last_pack = pack_start;
  for (int step = 0; step < 50; ++step) {
    last_pack = solver.step(0.05);  // up to t = 2.85 s
    // Frozen fraction grows monotonically (within tiny numerical noise)
    REQUIRE(last_pack.gates[0].frozen_fraction >= prev_frozen - 1e-4);
    prev_frozen = last_pack.gates[0].frozen_fraction;
  }

  // Gate must automatically detect freeze-off, while thicker primary runner remains molten in core!
  REQUIRE(last_pack.gates[0].is_frozen);
  REQUIRE(last_pack.all_gates_frozen);
  REQUIRE(last_pack.gates[0].frozen_fraction >= 0.95);
  REQUIRE(last_pack.gates[0].freeze_time > 0.30);
  REQUIRE(last_pack.gates[0].freeze_time < 2.85);
  // Gate mass flux collapses by > 100x once frozen
  REQUIRE(last_pack.gates[0].gate_mass_flux < mdot_pack_initial * 1e-2);
  // Thick runner (R = 2.8 mm -> 25x longer conduction time) still has molten core
  REQUIRE(last_pack.segments[1].max_frozen_fraction < 0.85);
}

// ============================================================================
// Tier-1 Benchmark 6: HybridMesh Beam Extraction & 1D-3D Gate Coupling API
// ============================================================================

TEST_CASE("HybridMesh BeamSegment import and 1D-3D GateCouplingState interface",
          "[runners][tier1][coupling]") {
  // Construct a small HybridMesh with 1D runner beams (region_id = 0) + cooling beam (region_id = 1)
  openmold::mesh::HybridMesh m;
  m.set_nodes(
      {0.0, 0.0, -0.025, 0.025, -0.025, 0.025, 0.0, 0.05},
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.02},
      {0.0, 0.04, 0.04, 0.04, 0.043, 0.043, 0.01, 0.01});
  // Runner tree: sprue (0-1), two branches (1-2, 1-3), two gates (2-4, 3-5)
  m.add_beam(0, 1, 0.0030, 0);
  m.add_beam(1, 2, 0.0022, 0);
  m.add_beam(1, 3, 0.0022, 0);
  m.add_beam(2, 4, 0.0008, 0);
  m.add_beam(3, 5, 0.0008, 0);
  // Cooling channel (region_id = 1) must be ignored by RunnerNetwork::from_hybrid_mesh
  m.add_beam(6, 7, 0.0040, 1);

  RunnerNetwork net = RunnerNetwork::from_hybrid_mesh(m, 0, {4, 5}, {10, 11}, 333.15, 6, 12);
  REQUIRE(net.num_nodes() == 6);
  REQUIRE(net.num_segments() == 5);
  REQUIRE(net.num_gates() == 2);

  PolymerMaterial pp = make_generic_pp();
  RunnerNetworkSolver solver(net, pp);
  solver.set_inlet_flow_rate(1.6e-5, pp.T_melt_ref);

  const auto res0 = solver.solve_steady();
  REQUIRE(res0.converged);
  REQUIRE(res0.gates.size() == 2);
  REQUIRE(res0.gates[0].patch_id == 10);
  REQUIRE(res0.gates[1].patch_id == 11);
  REQUIRE(res0.gates[0].gate_conductance > 0.0);
  REQUIRE(res0.gates[0].gate_bulk_temp > pp.cross_wlf.T_no_flow);
  REQUIRE(res0.gates[0].gate_mass_flux ==
          Catch::Approx(res0.gates[1].gate_mass_flux).epsilon(1e-6));

  // Simulate 3D cavity feedback: higher back-pressure on gate 0 redirects flow toward gate 1
  auto feedback = solver.gate_states();
  feedback[0].gate_pressure = 8.0e6;  // 8 MPa back-pressure in cavity 0
  feedback[1].gate_pressure = 0.0;    // empty cavity 1
  solver.apply_cavity_feedback(feedback);

  const auto res1 = solver.solve_steady();
  REQUIRE(res1.converged);
  REQUIRE(res1.gates[0].gate_pressure == Catch::Approx(8.0e6));
  REQUIRE(res1.gates[1].gate_mass_flux > res1.gates[0].gate_mass_flux);

  // Sequential valve-gate shutoff on gate 0: 100% of mass flux routes through gate 1
  feedback[0].valve_open = false;
  feedback[0].gate_pressure = 0.0;
  solver.apply_cavity_feedback(feedback);
  const auto res2 = solver.solve_steady();
  REQUIRE(res2.converged);
  REQUIRE(res2.gates[0].gate_mass_flux == Catch::Approx(0.0).margin(1e-14));
  REQUIRE(res2.gates[1].gate_mass_flux ==
          Catch::Approx(res2.total_mass_flow_rate).epsilon(1e-6));
}
