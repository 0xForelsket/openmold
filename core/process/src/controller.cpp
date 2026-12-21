#include <openmold/process/controller.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <utility>

namespace openmold::process {

namespace {

bool is_sorted_by_x(const std::vector<ProfilePoint>& pts) {
  for (std::size_t i = 1; i < pts.size(); ++i) {
    if (pts[i].x < pts[i - 1].x) {
      return false;
    }
  }
  return true;
}

Real eval_sorted_profile(const std::vector<ProfilePoint>& pts, Real x) {
  if (pts.empty()) {
    return 0.0;
  }
  if (pts.size() == 1) {
    return pts.front().value;
  }
  if (x < pts.front().x) {
    return pts.front().value;
  }
  if (x >= pts.back().x) {
    return pts.back().value;
  }

  // Find the first point strictly greater than x so vertical steps at duplicate x are right-continuous
  // and (hi->x - lo->x) is guaranteed strictly positive.
  auto hi = std::upper_bound(
      pts.begin(), pts.end(), x,
      [](Real val, const ProfilePoint& p) { return val < p.x; });

  if (hi == pts.begin()) {
    return pts.front().value;
  }
  if (hi == pts.end()) {
    return pts.back().value;
  }

  const auto lo = hi - 1;
  const Real dx = hi->x - lo->x;
  if (dx <= 0.0) {
    return hi->value;
  }
  const Real alpha = (x - lo->x) / dx;
  return lo->value + alpha * (hi->value - lo->value);
}

void sort_profile_points(PiecewiseProfile& profile) {
  if (!is_sorted_by_x(profile.points)) {
    std::stable_sort(
        profile.points.begin(), profile.points.end(),
        [](const ProfilePoint& a, const ProfilePoint& b) { return a.x < b.x; });
  }
}

}  // namespace

Real PiecewiseProfile::eval(Real x) const {
  if (points.empty()) {
    return 0.0;
  }
  if (is_sorted_by_x(points)) {
    return eval_sorted_profile(points, x);
  }
  std::vector<ProfilePoint> sorted = points;
  std::stable_sort(
      sorted.begin(), sorted.end(),
      [](const ProfilePoint& a, const ProfilePoint& b) { return a.x < b.x; });
  return eval_sorted_profile(sorted, x);
}

const char* to_string(MachineStage stage) {
  switch (stage) {
    case MachineStage::Filling:
      return "Filling";
    case MachineStage::Packing:
      return "Packing";
    case MachineStage::Cooling:
      return "Cooling";
    case MachineStage::Complete:
      return "Complete";
  }
  return "Unknown";
}

const char* to_string(VPSwitchReason reason) {
  switch (reason) {
    case VPSwitchReason::None:
      return "None";
    case VPSwitchReason::VolumeFraction:
      return "VolumeFraction";
    case VPSwitchReason::MaxInjectionPressure:
      return "MaxInjectionPressure";
    case VPSwitchReason::CavityPressureSensor:
      return "CavityPressureSensor";
    case VPSwitchReason::MaxFillTime:
      return "MaxFillTime";
  }
  return "Unknown";
}

ProcessController::ProcessController(ProcessRecipe recipe)
    : recipe_(std::move(recipe)),
      stage_(MachineStage::Filling),
      vp_reason_(VPSwitchReason::None),
      vp_switch_time_(-1.0),
      velocity_throttle_(1.0) {
  sort_profile_points(recipe_.velocity_profile);
  sort_profile_points(recipe_.packing_pressure_profile);

  gate_triggered_.resize(recipe_.valve_gates.size(), false);
  for (std::size_t i = 0; i < recipe_.valve_gates.size(); ++i) {
    const bool always_open = (recipe_.valve_gates[i].trigger == ValveTrigger::AlwaysOpen);
    gate_triggered_[i] = always_open;
    recipe_.valve_gates[i].is_open = always_open;
  }
}

std::vector<GateCommand> ProcessController::step(
    Real time,
    Real fill_fraction,
    Real current_inj_pressure,
    Real clamp_force,
    Real flow_rate,
    Real max_temp,
    Real frozen_fraction,
    const std::vector<Real>& gate_sensor_phi,
    const std::vector<Real>& gate_sensor_p,
    Real vp_sensor_p) {
  // 1. Evaluate V/P switchover (first-triggered, latching) while in Filling stage.
  if (stage_ == MachineStage::Filling) {
    VPSwitchReason triggered = VPSwitchReason::None;
    if (fill_fraction >= recipe_.vp_switchover.volume_fraction) {
      triggered = VPSwitchReason::VolumeFraction;
    } else if (current_inj_pressure >= recipe_.vp_switchover.max_inj_pressure) {
      triggered = VPSwitchReason::MaxInjectionPressure;
    } else if (vp_sensor_p >= recipe_.vp_switchover.cavity_sensor_pressure) {
      triggered = VPSwitchReason::CavityPressureSensor;
    } else if (time >= recipe_.vp_switchover.max_fill_time) {
      triggered = VPSwitchReason::MaxFillTime;
    }

    if (triggered != VPSwitchReason::None) {
      vp_reason_ = triggered;
      vp_switch_time_ = time;
      stage_ = MachineStage::Packing;
      velocity_throttle_ = 1.0;
    }
  }

  // 2. Advance time-based Packing -> Cooling -> Complete stage transitions.
  if (stage_ == MachineStage::Packing) {
    const Real pack_elapsed = time - vp_switch_time_;
    if (pack_elapsed >= recipe_.packing_duration) {
      stage_ = MachineStage::Cooling;
    }
  }
  if (stage_ == MachineStage::Cooling) {
    const Real cool_start = vp_switch_time_ + std::max<Real>(0.0, recipe_.packing_duration);
    const Real cool_elapsed = time - cool_start;
    if (cool_elapsed >= recipe_.cooling_duration) {
      stage_ = MachineStage::Complete;
    }
  }

  // 3. Evaluate machine envelope limits & target velocity / packing pressure.
  const Real p_max = recipe_.limits.max_injection_pressure;
  const bool clamp_limit_exceeded = (clamp_force > recipe_.limits.max_clamp_force);
  bool pressure_limited = false;

  Real effective_velocity = 0.0;
  Real effective_pressure = 0.0;
  bool is_pressure_controlled = false;

  if (stage_ == MachineStage::Filling) {
    is_pressure_controlled = false;
    const Real nominal_velocity = std::max<Real>(0.0, recipe_.velocity_profile.eval(fill_fraction));

    if (p_max > 0.0 && current_inj_pressure >= p_max) {
      pressure_limited = true;
      const Real ratio = (current_inj_pressure > p_max) ? (p_max / current_inj_pressure) : 0.9;
      velocity_throttle_ = std::max<Real>(0.05, velocity_throttle_ * ratio);
    } else if (p_max > 0.0 && velocity_throttle_ < 1.0 && current_inj_pressure < 0.95 * p_max) {
      velocity_throttle_ = std::min<Real>(1.0, velocity_throttle_ * 1.1);
    }

    effective_velocity = nominal_velocity * velocity_throttle_;
    effective_pressure = p_max;
  } else if (stage_ == MachineStage::Packing) {
    is_pressure_controlled = true;
    const Real pack_elapsed = std::max<Real>(0.0, time - vp_switch_time_);
    Real nominal_pressure = std::max<Real>(0.0, recipe_.packing_pressure_profile.eval(pack_elapsed));

    if (p_max > 0.0 && (nominal_pressure > p_max || current_inj_pressure >= p_max)) {
      pressure_limited = true;
      nominal_pressure = std::min(nominal_pressure, p_max);
    }

    effective_velocity = 0.0;
    effective_pressure = nominal_pressure;
  } else {
    // Cooling or Complete: gates shut, zero injection velocity and zero applied pressure.
    is_pressure_controlled = false;
    effective_velocity = 0.0;
    effective_pressure = 0.0;
    if (p_max > 0.0 && current_inj_pressure >= p_max) {
      pressure_limited = true;
    }
  }

  // 4. Update sequential hot-runner valve gates and build GateCommands.
  const bool active_injection = (stage_ == MachineStage::Filling || stage_ == MachineStage::Packing);
  std::vector<GateCommand> commands;

  if (recipe_.valve_gates.empty()) {
    GateCommand cmd;
    cmd.patch_id = -1;
    cmd.is_open = active_injection;
    cmd.pressure_controlled = active_injection && is_pressure_controlled;
    cmd.target_velocity = active_injection ? effective_velocity : 0.0;
    cmd.target_pressure = active_injection ? effective_pressure : 0.0;
    commands.push_back(cmd);
  } else {
    commands.reserve(recipe_.valve_gates.size());
    for (std::size_t i = 0; i < recipe_.valve_gates.size(); ++i) {
      auto& gate = recipe_.valve_gates[i];

      if (active_injection && !gate_triggered_[i]) {
        switch (gate.trigger) {
          case ValveTrigger::AlwaysOpen:
            gate_triggered_[i] = true;
            break;
          case ValveTrigger::Time:
            if (time >= gate.open_threshold) {
              gate_triggered_[i] = true;
            }
            break;
          case ValveTrigger::MeltFrontSensor: {
            const Real phi = (i < gate_sensor_phi.size()) ? gate_sensor_phi[i] : 0.0;
            const Real thresh = (gate.open_threshold > 0.0) ? gate.open_threshold : 0.5;
            if (phi >= thresh) {
              gate_triggered_[i] = true;
            }
            break;
          }
          case ValveTrigger::CavityPressure: {
            const Real p_loc = (i < gate_sensor_p.size()) ? gate_sensor_p[i] : 0.0;
            if (gate.open_threshold > 0.0 ? (p_loc >= gate.open_threshold) : (p_loc > 0.0)) {
              gate_triggered_[i] = true;
            }
            break;
          }
        }
      }

      const bool open_now = active_injection && gate_triggered_[i] && (time < gate.close_time);
      gate.is_open = open_now;

      GateCommand cmd;
      cmd.patch_id = gate.patch_id;
      cmd.is_open = open_now;
      if (open_now) {
        cmd.pressure_controlled = is_pressure_controlled;
        cmd.target_velocity = effective_velocity;
        cmd.target_pressure = effective_pressure;
      } else {
        cmd.pressure_controlled = false;
        cmd.target_velocity = 0.0;
        cmd.target_pressure = 0.0;
      }
      commands.push_back(cmd);
    }
  }

  // 5. Record machine telemetry snapshot.
  TelemetrySnapshot snap;
  snap.time = time;
  snap.stage = stage_;
  snap.fill_fraction = fill_fraction;
  snap.inj_pressure = current_inj_pressure;
  snap.clamp_force = clamp_force;
  snap.flow_rate = flow_rate;
  snap.max_temp = max_temp;
  snap.frozen_fraction = frozen_fraction;
  snap.pressure_limited = pressure_limited;
  snap.clamp_limit_exceeded = clamp_limit_exceeded;
  telemetry_.push_back(snap);

  return commands;
}

void ProcessController::write_telemetry_csv(const std::string& path) const {
  std::ofstream out(path);
  if (!out.is_open()) {
    throw std::runtime_error("Failed to open telemetry CSV file for writing: " + path);
  }

  out << "time,stage,fill_fraction,inj_pressure,clamp_force,flow_rate,max_temp,"
         "frozen_fraction,pressure_limited,clamp_limit_exceeded\n";
  out << std::setprecision(10);

  for (const auto& s : telemetry_) {
    out << s.time << ','
        << to_string(s.stage) << ','
        << s.fill_fraction << ','
        << s.inj_pressure << ','
        << s.clamp_force << ','
        << s.flow_rate << ','
        << s.max_temp << ','
        << s.frozen_fraction << ','
        << (s.pressure_limited ? 1 : 0) << ','
        << (s.clamp_limit_exceeded ? 1 : 0) << '\n';
  }
}

}  // namespace openmold::process
