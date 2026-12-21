#pragma once

#include <openmold/common/types.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace openmold::process {

/// High-level molding machine cycle stage.
enum class MachineStage {
  Filling,
  Packing,
  Cooling,
  Complete
};

/// First-triggered reason for Velocity-to-Pressure (V/P) switchover.
enum class VPSwitchReason {
  None,
  VolumeFraction,
  MaxInjectionPressure,
  CavityPressureSensor,
  MaxFillTime
};

/// Single control point in a piecewise-linear machine profile.
struct ProfilePoint {
  Real x{0.0};
  Real value{0.0};
};

/// Piecewise-linear machine profile (clamped outside [min_x, max_x], right-continuous at steps).
struct PiecewiseProfile {
  std::vector<ProfilePoint> points;

  /// Evaluate profile at coordinate x (clamped at endpoints; supports step discontinuities).
  Real eval(Real x) const;
};

/// Opening trigger mode for a sequential hot-runner valve gate.
enum class ValveTrigger {
  AlwaysOpen,
  Time,
  MeltFrontSensor,
  CavityPressure
};

/// Configuration and live state of a single hot-runner valve gate.
struct ValveGateSpec {
  std::string patch_name;
  int32_t patch_id{-1};
  ValveTrigger trigger{ValveTrigger::AlwaysOpen};
  Real open_threshold{0.0};
  Real close_time{1e9};
  Index sensor_cell{-1};
  bool is_open{true};
};

/// First-triggered V/P switchover criteria during Filling.
struct VPSwitchoverSpec {
  Real volume_fraction{0.98};
  Real max_inj_pressure{1.8e8};
  Real cavity_sensor_pressure{1e18};
  Index cavity_sensor_cell{-1};
  Real max_fill_time{1e9};
};

/// Physical hydraulic/electric press operating envelope limits.
struct MachineLimits {
  Real max_injection_pressure{2.0e8};
  Real max_clamp_force{1.0e7};
};

/// Complete injection molding process recipe.
/// - velocity_profile is evaluated against cavity fill_fraction in [0, 1].
/// - packing_pressure_profile is evaluated against elapsed packing time (time - vp_switch_time) in seconds.
struct ProcessRecipe {
  PiecewiseProfile velocity_profile;
  PiecewiseProfile packing_pressure_profile;
  VPSwitchoverSpec vp_switchover;
  MachineLimits limits;
  std::vector<ValveGateSpec> valve_gates;
  Real melt_temp_K{513.15};
  Real mold_wall_temp_K{333.15};
  Real packing_duration{5.0};
  Real cooling_duration{10.0};
  Real target_fill_time{1.0};
};

/// Per-gate boundary condition command emitted by ProcessController::step().
struct GateCommand {
  int32_t patch_id{-1};
  bool is_open{true};
  bool pressure_controlled{false};
  Real target_velocity{0.0};
  Real target_pressure{0.0};
};

/// Time-series machine telemetry record captured at each controller step.
struct TelemetrySnapshot {
  Real time{0.0};
  MachineStage stage{MachineStage::Filling};
  Real fill_fraction{0.0};
  Real inj_pressure{0.0};
  Real clamp_force{0.0};
  Real flow_rate{0.0};
  Real max_temp{0.0};
  Real frozen_fraction{0.0};
  bool pressure_limited{false};
  bool clamp_limit_exceeded{false};
};

/// Convert MachineStage enum to a canonical string label.
const char* to_string(MachineStage stage);

/// Convert VPSwitchReason enum to a canonical string label.
const char* to_string(VPSwitchReason reason);

/// Real-machine injection molding process controller managing multi-stage filling/packing profiles,
/// first-triggered V/P switchover, machine pressure/tonnage envelopes, sequential valve gates,
/// and time-series telemetry logging.
class ProcessController {
 public:
  explicit ProcessController(ProcessRecipe recipe);

  /// Advance the machine controller by one simulation step and return per-gate BC commands.
  ///
  /// @param time                 Current simulation time [s].
  /// @param fill_fraction        Cavity polymer volume fraction filled in [0, 1].
  /// @param current_inj_pressure Current nozzle / injection pressure [Pa].
  /// @param clamp_force          Integrated parting-plane clamp force [N].
  /// @param flow_rate            Volumetric melt flow rate into cavity [m^3/s].
  /// @param max_temp             Peak polymer temperature in cavity [K].
  /// @param frozen_fraction      Fraction of cavity volume below no-flow temperature in [0, 1].
  /// @param gate_sensor_phi      Polymer VOF values sampled at each valve gate's sensor_cell.
  /// @param gate_sensor_p        Cavity pressure [Pa] sampled at each valve gate's sensor_cell.
  /// @param vp_sensor_p          Cavity pressure [Pa] sampled at vp_switchover.cavity_sensor_cell.
  std::vector<GateCommand> step(
      Real time,
      Real fill_fraction,
      Real current_inj_pressure,
      Real clamp_force,
      Real flow_rate,
      Real max_temp,
      Real frozen_fraction,
      const std::vector<Real>& gate_sensor_phi,
      const std::vector<Real>& gate_sensor_p,
      Real vp_sensor_p = 0.0);

  MachineStage stage() const { return stage_; }
  VPSwitchReason vp_reason() const { return vp_reason_; }

  /// Simulation time [s] at which V/P switchover occurred, or -1.0 if not yet triggered.
  Real vp_switch_time() const { return vp_switch_time_; }

  const ProcessRecipe& recipe() const { return recipe_; }
  const std::vector<TelemetrySnapshot>& telemetry() const { return telemetry_; }

  /// Write recorded telemetry snapshots to a CSV file.
  void write_telemetry_csv(const std::string& path) const;

 private:
  ProcessRecipe recipe_;
  MachineStage stage_{MachineStage::Filling};
  VPSwitchReason vp_reason_{VPSwitchReason::None};
  Real vp_switch_time_{-1.0};
  Real velocity_throttle_{1.0};
  std::vector<bool> gate_triggered_;
  std::vector<TelemetrySnapshot> telemetry_;
};

}  // namespace openmold::process
