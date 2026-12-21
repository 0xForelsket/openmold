#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/process/controller.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace openmold;
using namespace openmold::process;

namespace {

ProcessRecipe make_base_recipe() {
  ProcessRecipe r;
  r.velocity_profile.points = {
      {0.0, 0.05},
      {0.1, 0.20},
      {0.8, 0.20},
      {0.98, 0.08},
  };
  r.packing_pressure_profile.points = {
      {0.0, 80.0e6},
      {2.0, 80.0e6},
      {2.0, 50.0e6},
      {5.0, 40.0e6},
  };
  r.vp_switchover.volume_fraction = 0.98;
  r.vp_switchover.max_inj_pressure = 180.0e6;
  r.vp_switchover.cavity_sensor_pressure = 1.0e18;
  r.vp_switchover.max_fill_time = 1.0e9;
  r.limits.max_injection_pressure = 200.0e6;
  r.limits.max_clamp_force = 1.0e7;
  r.packing_duration = 5.0;
  r.cooling_duration = 10.0;
  r.target_fill_time = 1.0;

  ValveGateSpec g0;
  g0.patch_name = "gate_main";
  g0.patch_id = 0;
  g0.trigger = ValveTrigger::AlwaysOpen;
  r.valve_gates.push_back(g0);
  return r;
}

}  // namespace

TEST_CASE("PiecewiseProfile interpolation, clamping, sorting, and steps", "[process][tier1]") {
  PiecewiseProfile empty;
  REQUIRE(empty.eval(0.5) == Catch::Approx(0.0));

  PiecewiseProfile single{{{0.2, 42.0}}};
  REQUIRE(single.eval(-1.0) == Catch::Approx(42.0));
  REQUIRE(single.eval(0.2) == Catch::Approx(42.0));
  REQUIRE(single.eval(10.0) == Catch::Approx(42.0));

  // Unsorted input with linear ramp and a vertical step at x = 2.0
  PiecewiseProfile profile{{
      {5.0, 40.0},
      {0.0, 100.0},
      {2.0, 100.0},
      {2.0, 60.0},
  }};
  REQUIRE(profile.eval(-0.5) == Catch::Approx(100.0));
  REQUIRE(profile.eval(0.0) == Catch::Approx(100.0));
  REQUIRE(profile.eval(1.0) == Catch::Approx(100.0));
  REQUIRE(profile.eval(1.999) == Catch::Approx(100.0));
  REQUIRE(profile.eval(2.0) == Catch::Approx(60.0));
  REQUIRE(profile.eval(3.5) == Catch::Approx(50.0));
  REQUIRE(profile.eval(5.0) == Catch::Approx(40.0));
  REQUIRE(profile.eval(8.0) == Catch::Approx(40.0));
}

TEST_CASE("Multi-stage velocity and packing profiles across full cycle", "[process][tier1]") {
  ProcessController ctrl(make_base_recipe());

  REQUIRE(ctrl.stage() == MachineStage::Filling);
  REQUIRE(ctrl.vp_reason() == VPSwitchReason::None);
  REQUIRE(ctrl.vp_switch_time() < 0.0);

  // Filling stage: multi-stage ram velocity vs fill_fraction
  auto cmds = ctrl.step(0.05, 0.05, 20e6, 1e6, 1e-4, 513.15, 0.0, {0.0}, {0.0});
  REQUIRE(cmds.size() == 1);
  REQUIRE(cmds[0].patch_id == 0);
  REQUIRE(cmds[0].is_open);
  REQUIRE_FALSE(cmds[0].pressure_controlled);
  REQUIRE(cmds[0].target_velocity == Catch::Approx(0.125).epsilon(1e-12));

  cmds = ctrl.step(0.40, 0.50, 60e6, 3e6, 2e-4, 518.0, 0.02, {1.0}, {10e6});
  REQUIRE(ctrl.stage() == MachineStage::Filling);
  REQUIRE(cmds[0].target_velocity == Catch::Approx(0.20).epsilon(1e-12));

  cmds = ctrl.step(0.85, 0.89, 110e6, 5e6, 1.5e-4, 520.0, 0.05, {1.0}, {20e6});
  REQUIRE(ctrl.stage() == MachineStage::Filling);
  REQUIRE(cmds[0].target_velocity == Catch::Approx(0.14).epsilon(1e-12));

  // Trigger V/P switchover by volume fraction at t = 1.0 s
  cmds = ctrl.step(1.0, 0.985, 130e6, 6e6, 1.0e-4, 519.0, 0.08, {1.0}, {30e6});
  REQUIRE(ctrl.stage() == MachineStage::Packing);
  REQUIRE(ctrl.vp_reason() == VPSwitchReason::VolumeFraction);
  REQUIRE(ctrl.vp_switch_time() == Catch::Approx(1.0));
  REQUIRE(cmds[0].is_open);
  REQUIRE(cmds[0].pressure_controlled);
  REQUIRE(cmds[0].target_velocity == Catch::Approx(0.0));
  REQUIRE(cmds[0].target_pressure == Catch::Approx(80.0e6));

  // Packing stage 1 (t_pack = 1.5 s -> 80 MPa)
  cmds = ctrl.step(2.5, 1.0, 80e6, 7e6, 1e-5, 500.0, 0.25, {1.0}, {75e6});
  REQUIRE(ctrl.stage() == MachineStage::Packing);
  REQUIRE(cmds[0].pressure_controlled);
  REQUIRE(cmds[0].target_pressure == Catch::Approx(80.0e6));

  // Packing stage 2 step down + ramp (t_pack = 3.5 s -> midpoint of (2, 50MPa) to (5, 40MPa) = 45 MPa)
  cmds = ctrl.step(4.5, 1.0, 45e6, 5e6, 2e-6, 470.0, 0.55, {1.0}, {42e6});
  REQUIRE(ctrl.stage() == MachineStage::Packing);
  REQUIRE(cmds[0].pressure_controlled);
  REQUIRE(cmds[0].target_pressure == Catch::Approx(45.0e6));

  // Cooling stage starts at t = 1.0 + 5.0 = 6.0 s
  cmds = ctrl.step(6.0, 1.0, 10e6, 1e6, 0.0, 430.0, 0.80, {1.0}, {10e6});
  REQUIRE(ctrl.stage() == MachineStage::Cooling);
  REQUIRE_FALSE(cmds[0].is_open);
  REQUIRE_FALSE(cmds[0].pressure_controlled);
  REQUIRE(cmds[0].target_velocity == Catch::Approx(0.0));
  REQUIRE(cmds[0].target_pressure == Catch::Approx(0.0));

  // Complete stage starts at t = 6.0 + 10.0 = 16.0 s
  cmds = ctrl.step(16.0, 1.0, 0.0, 0.0, 0.0, 355.0, 1.0, {1.0}, {0.0});
  REQUIRE(ctrl.stage() == MachineStage::Complete);
  REQUIRE_FALSE(cmds[0].is_open);
  // V/P metadata remains latched to original switchover event
  REQUIRE(ctrl.vp_reason() == VPSwitchReason::VolumeFraction);
  REQUIRE(ctrl.vp_switch_time() == Catch::Approx(1.0));
  REQUIRE(ctrl.telemetry().size() == 8);
}

TEST_CASE("All four V/P switchover triggers fire accurately and latch", "[process][tier1]") {
  SECTION("VolumeFraction trigger") {
    auto recipe = make_base_recipe();
    recipe.vp_switchover.volume_fraction = 0.95;
    ProcessController ctrl(recipe);

    ctrl.step(0.5, 0.94, 50e6, 1e6, 1e-4, 513.0, 0.0, {}, {});
    REQUIRE(ctrl.stage() == MachineStage::Filling);

    auto cmds = ctrl.step(0.6, 0.95, 55e6, 1e6, 1e-4, 513.0, 0.0, {}, {});
    REQUIRE(ctrl.stage() == MachineStage::Packing);
    REQUIRE(ctrl.vp_reason() == VPSwitchReason::VolumeFraction);
    REQUIRE(ctrl.vp_switch_time() == Catch::Approx(0.6));
    REQUIRE(cmds[0].pressure_controlled);
  }

  SECTION("MaxInjectionPressure trigger") {
    auto recipe = make_base_recipe();
    recipe.vp_switchover.volume_fraction = 0.99;
    recipe.vp_switchover.max_inj_pressure = 120.0e6;
    ProcessController ctrl(recipe);

    ctrl.step(0.3, 0.50, 115.0e6, 2e6, 1e-4, 513.0, 0.0, {}, {});
    REQUIRE(ctrl.stage() == MachineStage::Filling);

    auto cmds = ctrl.step(0.35, 0.60, 121.0e6, 2e6, 1e-4, 513.0, 0.0, {}, {});
    REQUIRE(ctrl.stage() == MachineStage::Packing);
    REQUIRE(ctrl.vp_reason() == VPSwitchReason::MaxInjectionPressure);
    REQUIRE(ctrl.vp_switch_time() == Catch::Approx(0.35));
    REQUIRE(cmds[0].pressure_controlled);

    // Subsequent high volume fraction must not overwrite original switchover reason
    ctrl.step(0.45, 0.995, 80.0e6, 2e6, 0.0, 510.0, 0.1, {}, {});
    REQUIRE(ctrl.vp_reason() == VPSwitchReason::MaxInjectionPressure);
    REQUIRE(ctrl.vp_switch_time() == Catch::Approx(0.35));
  }

  SECTION("CavityPressureSensor trigger") {
    auto recipe = make_base_recipe();
    recipe.vp_switchover.volume_fraction = 0.99;
    recipe.vp_switchover.max_inj_pressure = 250.0e6;
    recipe.vp_switchover.cavity_sensor_pressure = 25.0e6;
    recipe.vp_switchover.cavity_sensor_cell = 42;
    ProcessController ctrl(recipe);

    ctrl.step(0.4, 0.70, 90.0e6, 2e6, 1e-4, 513.0, 0.0, {}, {}, 20.0e6);
    REQUIRE(ctrl.stage() == MachineStage::Filling);

    auto cmds = ctrl.step(0.5, 0.85, 110.0e6, 3e6, 1e-4, 513.0, 0.0, {}, {}, 26.0e6);
    REQUIRE(ctrl.stage() == MachineStage::Packing);
    REQUIRE(ctrl.vp_reason() == VPSwitchReason::CavityPressureSensor);
    REQUIRE(ctrl.vp_switch_time() == Catch::Approx(0.5));
    REQUIRE(cmds[0].pressure_controlled);
  }

  SECTION("MaxFillTime trigger") {
    auto recipe = make_base_recipe();
    recipe.vp_switchover.volume_fraction = 0.99;
    recipe.vp_switchover.max_inj_pressure = 250.0e6;
    recipe.vp_switchover.max_fill_time = 1.2;
    ProcessController ctrl(recipe);

    ctrl.step(1.1, 0.80, 90.0e6, 2e6, 1e-4, 513.0, 0.0, {}, {});
    REQUIRE(ctrl.stage() == MachineStage::Filling);

    auto cmds = ctrl.step(1.2, 0.84, 95.0e6, 2e6, 1e-4, 513.0, 0.0, {}, {});
    REQUIRE(ctrl.stage() == MachineStage::Packing);
    REQUIRE(ctrl.vp_reason() == VPSwitchReason::MaxFillTime);
    REQUIRE(ctrl.vp_switch_time() == Catch::Approx(1.2));
    REQUIRE(cmds[0].pressure_controlled);
  }
}

TEST_CASE("Pressure-limited velocity throttling and clamp-force exceedance", "[process][tier1]") {
  auto recipe = make_base_recipe();
  // Disable pressure V/P switchover so we can test pressure-limited filling envelope
  recipe.vp_switchover.max_inj_pressure = 1.0e18;
  recipe.limits.max_injection_pressure = 150.0e6;
  recipe.limits.max_clamp_force = 5.0e6;
  recipe.velocity_profile.points = {{0.0, 0.40}, {1.0, 0.40}};
  recipe.packing_pressure_profile.points = {{0.0, 175.0e6}, {5.0, 175.0e6}};

  ProcessController ctrl(recipe);

  // Step 1: Under both pressure and clamp limits
  auto cmds1 = ctrl.step(0.1, 0.2, 100.0e6, 4.0e6, 1e-4, 513.0, 0.0, {}, {});
  REQUIRE(cmds1[0].target_velocity == Catch::Approx(0.40));
  REQUIRE_FALSE(ctrl.telemetry().back().pressure_limited);
  REQUIRE_FALSE(ctrl.telemetry().back().clamp_limit_exceeded);

  // Step 2: Exceeds machine pressure limit (200 MPa > 150 MPa) and clamp limit (6 MN > 5 MN)
  auto cmds2 = ctrl.step(0.2, 0.4, 200.0e6, 6.0e6, 1e-4, 515.0, 0.01, {}, {});
  REQUIRE(ctrl.stage() == MachineStage::Filling);
  REQUIRE(ctrl.telemetry().back().pressure_limited);
  REQUIRE(ctrl.telemetry().back().clamp_limit_exceeded);
  // Ratio 150/200 = 0.75 -> 0.40 * 0.75 = 0.30
  REQUIRE(cmds2[0].target_velocity == Catch::Approx(0.30).epsilon(1e-12));
  REQUIRE(cmds2[0].target_velocity < 0.40);

  // Step 3: Sustained overpressure continues throttling further down
  auto cmds3 = ctrl.step(0.3, 0.6, 180.0e6, 5.0e6, 8e-5, 516.0, 0.02, {}, {});
  REQUIRE(ctrl.telemetry().back().pressure_limited);
  REQUIRE_FALSE(ctrl.telemetry().back().clamp_limit_exceeded);  // exact equality is within limit
  REQUIRE(cmds3[0].target_velocity < cmds2[0].target_velocity);
  REQUIRE(cmds3[0].target_velocity == Catch::Approx(0.30 * (150.0 / 180.0)).epsilon(1e-12));

  // Step 4: Pressure drops safely below 0.95 * P_max -> velocity begins recovering
  auto cmds4 = ctrl.step(0.4, 0.7, 120.0e6, 3.0e6, 9e-5, 516.0, 0.03, {}, {});
  REQUIRE_FALSE(ctrl.telemetry().back().pressure_limited);
  REQUIRE(cmds4[0].target_velocity > cmds3[0].target_velocity);
  REQUIRE(cmds4[0].target_velocity <= 0.40);

  // Step 5: Switch to Packing; packing profile requests 175 MPa > 150 MPa limit -> clamped to 150 MPa
  auto cmds5 = ctrl.step(0.8, 0.99, 140.0e6, 5.5e6, 2e-5, 512.0, 0.05, {}, {});
  REQUIRE(ctrl.stage() == MachineStage::Packing);
  REQUIRE(cmds5[0].pressure_controlled);
  REQUIRE(cmds5[0].target_pressure == Catch::Approx(150.0e6));
  REQUIRE(ctrl.telemetry().back().pressure_limited);
  REQUIRE(ctrl.telemetry().back().clamp_limit_exceeded);
}

TEST_CASE("Sequential hot-runner valve gates: AlwaysOpen, Time, MeltFrontSensor, CavityPressure",
          "[process][tier1]") {
  ProcessRecipe recipe = make_base_recipe();
  recipe.valve_gates.clear();

  // Gate 0: Center gate, AlwaysOpen, closes at t = 2.0 s
  ValveGateSpec g0;
  g0.patch_name = "gate_center";
  g0.patch_id = 10;
  g0.trigger = ValveTrigger::AlwaysOpen;
  g0.close_time = 2.0;

  // Gate 1: Left gate, opens by Time at t = 0.30 s, closes at t = 3.0 s
  ValveGateSpec g1;
  g1.patch_name = "gate_left";
  g1.patch_id = 11;
  g1.trigger = ValveTrigger::Time;
  g1.open_threshold = 0.30;
  g1.close_time = 3.0;

  // Gate 2: Right gate, opens when MeltFrontSensor reaches phi >= 0.50
  ValveGateSpec g2;
  g2.patch_name = "gate_right";
  g2.patch_id = 12;
  g2.trigger = ValveTrigger::MeltFrontSensor;
  g2.open_threshold = 0.50;
  g2.sensor_cell = 101;
  g2.close_time = 4.0;

  // Gate 3: Auxiliary gate, opens when CavityPressure reaches >= 15 MPa
  ValveGateSpec g3;
  g3.patch_name = "gate_aux";
  g3.patch_id = 13;
  g3.trigger = ValveTrigger::CavityPressure;
  g3.open_threshold = 15.0e6;
  g3.sensor_cell = 202;
  g3.close_time = 5.0;

  recipe.valve_gates = {g0, g1, g2, g3};
  ProcessController ctrl(recipe);

  // Verify non-AlwaysOpen gates start closed despite struct default is_open=true
  REQUIRE(ctrl.recipe().valve_gates[0].is_open);
  REQUIRE_FALSE(ctrl.recipe().valve_gates[1].is_open);
  REQUIRE_FALSE(ctrl.recipe().valve_gates[2].is_open);
  REQUIRE_FALSE(ctrl.recipe().valve_gates[3].is_open);

  // t = 0.10 s: only Gate 0 open
  auto cmds = ctrl.step(0.10, 0.15, 40e6, 1e6, 1e-4, 513.0, 0.0,
                        {1.0, 0.0, 0.10, 0.0}, {10e6, 0.0, 0.0, 5e6});
  REQUIRE(cmds.size() == 4);
  REQUIRE(cmds[0].patch_id == 10);
  REQUIRE(cmds[0].is_open);
  REQUIRE(cmds[0].target_velocity > 0.0);
  REQUIRE_FALSE(cmds[1].is_open);
  REQUIRE(cmds[1].target_velocity == Catch::Approx(0.0));
  REQUIRE_FALSE(cmds[2].is_open);
  REQUIRE_FALSE(cmds[3].is_open);

  // t = 0.30 s: Gate 1 opens by Time; Gate 2 still below phi threshold (0.45 < 0.50)
  cmds = ctrl.step(0.30, 0.40, 60e6, 2e6, 2e-4, 515.0, 0.01,
                   {1.0, 0.4, 0.45, 0.2}, {20e6, 10e6, 5e6, 10e6});
  REQUIRE(cmds[0].is_open);
  REQUIRE(cmds[1].is_open);
  REQUIRE(cmds[1].target_velocity == Catch::Approx(cmds[0].target_velocity));
  REQUIRE_FALSE(cmds[2].is_open);
  REQUIRE_FALSE(cmds[3].is_open);

  // t = 0.50 s: Melt front reaches Gate 2 sensor (phi = 0.55 >= 0.50); Gate 3 pressure still 12 MPa
  cmds = ctrl.step(0.50, 0.65, 80e6, 3e6, 2.5e-4, 517.0, 0.02,
                   {1.0, 0.9, 0.55, 0.5}, {30e6, 20e6, 10e6, 12e6});
  REQUIRE(cmds[0].is_open);
  REQUIRE(cmds[1].is_open);
  REQUIRE(cmds[2].is_open);
  REQUIRE(cmds[2].target_velocity > 0.0);
  REQUIRE_FALSE(cmds[3].is_open);

  // t = 0.70 s: Gate 2 stays latched open even if sensor phi fluctuates; Gate 3 opens at p = 16 MPa
  cmds = ctrl.step(0.70, 0.85, 95e6, 4e6, 2.5e-4, 518.0, 0.03,
                   {1.0, 0.95, 0.40, 0.8}, {40e6, 25e6, 15e6, 16e6});
  REQUIRE(cmds[0].is_open);
  REQUIRE(cmds[1].is_open);
  REQUIRE(cmds[2].is_open);
  REQUIRE(cmds[3].is_open);

  // t = 2.0 s (in Packing after switchover at t=1.0): Gate 0 closes at close_time=2.0, others stay open
  ctrl.step(1.0, 0.985, 110e6, 5e6, 1e-4, 516.0, 0.05,
            {1.0, 1.0, 1.0, 1.0}, {60e6, 50e6, 40e6, 30e6});
  REQUIRE(ctrl.stage() == MachineStage::Packing);

  cmds = ctrl.step(2.0, 1.0, 80e6, 5e6, 1e-5, 505.0, 0.20,
                   {1.0, 1.0, 1.0, 1.0}, {70e6, 65e6, 60e6, 55e6});
  REQUIRE_FALSE(cmds[0].is_open);
  REQUIRE(cmds[0].target_pressure == Catch::Approx(0.0));
  REQUIRE(cmds[1].is_open);
  REQUIRE(cmds[1].pressure_controlled);
  REQUIRE(cmds[1].target_pressure == Catch::Approx(80.0e6));
  REQUIRE(cmds[2].is_open);
  REQUIRE(cmds[3].is_open);

  // t = 6.0 s (Cooling): all valve gates close regardless of close_time
  cmds = ctrl.step(6.0, 1.0, 10e6, 1e6, 0.0, 420.0, 0.75,
                   {1.0, 1.0, 1.0, 1.0}, {10e6, 10e6, 10e6, 10e6});
  REQUIRE(ctrl.stage() == MachineStage::Cooling);
  for (const auto& cmd : cmds) {
    REQUIRE_FALSE(cmd.is_open);
    REQUIRE_FALSE(cmd.pressure_controlled);
    REQUIRE(cmd.target_velocity == Catch::Approx(0.0));
    REQUIRE(cmd.target_pressure == Catch::Approx(0.0));
  }
}

TEST_CASE("Telemetry CSV export writes complete schema and values", "[process][tier1]") {
  auto recipe = make_base_recipe();
  recipe.limits.max_clamp_force = 4.0e6;
  ProcessController ctrl(recipe);

  ctrl.step(0.2, 0.30, 50e6, 2.0e6, 1.5e-4, 514.0, 0.01, {1.0}, {10e6});
  ctrl.step(1.0, 0.99, 130e6, 5.5e6, 5.0e-5, 518.0, 0.06, {1.0}, {40e6});

  const auto tmp_csv = std::filesystem::temp_directory_path() / "openmold_test_telemetry.csv";
  std::filesystem::remove(tmp_csv);

  ctrl.write_telemetry_csv(tmp_csv.string());
  REQUIRE(std::filesystem::exists(tmp_csv));

  std::ifstream in(tmp_csv);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) {
    lines.push_back(line);
  }
  in.close();
  std::filesystem::remove(tmp_csv);

  REQUIRE(lines.size() == 3);
  REQUIRE(lines[0] ==
          "time,stage,fill_fraction,inj_pressure,clamp_force,flow_rate,max_temp,"
          "frozen_fraction,pressure_limited,clamp_limit_exceeded");
  REQUIRE(lines[1].find(",Filling,") != std::string::npos);
  REQUIRE(lines[1].ends_with(",0,0"));
  REQUIRE(lines[2].find(",Packing,") != std::string::npos);
  REQUIRE(lines[2].ends_with(",0,1"));
}
