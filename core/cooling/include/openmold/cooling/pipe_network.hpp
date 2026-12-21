#pragma once

#include <openmold/common/types.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace openmold::cooling {

/// Thermophysical properties of an incompressible mold coolant (SI units).
struct CoolantProperties {
  std::string name{"Water"};
  Real density{992.2};          // kg/m^3
  Real viscosity{6.53e-4};      // Pa*s (dynamic viscosity mu)
  Real specific_heat{4179.0};   // J/(kg*K)
  Real conductivity{0.631};     // W/(m*K)

  Real prandtl() const noexcept {
    return (conductivity > 1e-30) ? (viscosity * specific_heat / conductivity) : 0.0;
  }

  /// Pure liquid water properties evaluated at temperature T in [278 K, 373 K].
  static CoolantProperties water(Real temp_K = 313.15);

  /// Water / ethylene-glycol antifreeze blend (glycol_mass_frac in [0, 0.6]).
  static CoolantProperties ethylene_glycol_water(Real glycol_mass_frac = 0.30,
                                                 Real temp_K = 313.15);

  /// High-temperature heat transfer oil (e.g., for high-Tg PEEK/PEI molds).
  static CoolantProperties thermal_oil(Real temp_K = 413.15);
};

enum class PipeNodeBC : uint8_t {
  Internal = 0,       ///< Junction with zero external net flow (sum Q_out - sum Q_in = 0).
  FixedPressure = 1,  ///< Prescribed nodal pressure (inlet manifold or outlet return).
  FixedFlow = 2,      ///< Prescribed external volumetric inflow (+ inflow, - outflow) in m^3/s.
};

enum class PipeSegmentKind : uint8_t {
  StraightPipe = 0,
  Elbow = 1,
  Baffle = 2,
  Bubbler = 3,
  Manifold = 4,
  Valve = 5,
};

enum class FrictionModel : uint8_t {
  Colebrook = 0,  ///< Exact laminar 64/Re + Newton-solved Colebrook-White (smooth blend 2100..2300).
  Churchill = 1,  ///< Smooth all-regime Churchill (1977) explicit smooth-rough correlation.
};

enum class LaminarThermalBC : uint8_t {
  ConstantWallTemp = 0,  ///< Shah-London fully developed circular tube Nu = 3.66.
  ConstantHeatFlux = 1,  ///< Shah-London fully developed circular tube Nu = 4.36.
};

struct PipeNode {
  Index id{0};
  Vec3 position{};
  PipeNodeBC bc{PipeNodeBC::Internal};
  Real pressure_Pa{101325.0};    ///< Used when bc == FixedPressure.
  Real external_flow_m3s{0.0};   ///< Used when bc == FixedFlow (+ into network, - out).
  Real inlet_temp_K{313.15};     ///< Fluid temperature entering through this node.
  std::string name;
};

struct PipeSegment {
  Index id{0};
  Index node_start{0};
  Index node_end{0};
  PipeSegmentKind kind{PipeSegmentKind::StraightPipe};

  Real length{0.0};              ///< Hydraulic path length L [m]; <=0 uses Euclidean node distance.
  Real diameter{0.010};          ///< Hydraulic diameter D_h [m].
  Real area{0.0};                ///< Flow cross-sectional area A [m^2]; <=0 uses pi*D^2/4.
  Real wetted_perimeter{0.0};    ///< Heat-transfer perimeter P_w [m]; <=0 uses pi*D.
  Real roughness{1.5e-5};        ///< Absolute pipe wall roughness eps [m] (0 = smooth).
  Real minor_loss_K{0.0};        ///< Sum of minor loss coefficients (elbows, tees, baffle turn).

  LaminarThermalBC laminar_bc{LaminarThermalBC::ConstantWallTemp};
  int num_axial_steps{10};       ///< Axial discretization for 1D coolant temperature profile T(s).
  std::string name;

  /// Effective hydraulic geometry with automatic circular-pipe defaults.
  Real effective_area() const noexcept;
  Real effective_perimeter() const noexcept;
  Real effective_length(const Vec3& p0, const Vec3& p1) const noexcept;

  /// Factory for a standard drilled circular cooling channel or manifold segment.
  static PipeSegment make_pipe(Index start,
                               Index end,
                               Real diameter,
                               Real length = 0.0,
                               Real roughness = 1.5e-5,
                               Real minor_K = 0.0,
                               std::string name = "");

  /// Factory for a cooling baffle (divided circular bore with 180-degree turnaround).
  /// Path length = 2 * blade_length; semicircular cross-section minus blade thickness.
  static PipeSegment make_baffle(Index start,
                                 Index end,
                                 Real bore_diameter,
                                 Real blade_thickness,
                                 Real blade_length,
                                 Real roughness = 1.5e-5,
                                 Real turn_loss_K = 2.5,
                                 std::string name = "");

  /// Factory for a cooling bubbler (annular return around inner fountain tube).
  static PipeSegment make_bubbler(Index start,
                                  Index end,
                                  Real bore_diameter,
                                  Real inner_tube_od,
                                  Real height,
                                  Real roughness = 1.5e-5,
                                  Real turn_loss_K = 3.0,
                                  std::string name = "");
};

/// Thermal boundary specification along one pipe segment for 1D axial coolant heating.
struct SegmentThermalLoad {
  enum class Mode : uint8_t {
    PrescribedHeatLoad = 0,  ///< Uniform total wall heat input Q_wall [W] into coolant.
    PrescribedWallTemp = 1,  ///< Constant mold wall temperature T_wall [K] (Robin coupling).
  };

  Mode mode{Mode::PrescribedHeatLoad};
  Real heat_load_W{0.0};     ///< Total heat rate [W] absorbed by segment (Mode::PrescribedHeatLoad).
  Real wall_temp_K{333.15};  ///< Wall temperature [K] (Mode::PrescribedWallTemp).
};

struct PipeNetworkOptions {
  FrictionModel friction_model{FrictionModel::Colebrook};
  bool include_entry_length{false};  ///< Optional Gnielinski (1 + (D/L)^(2/3)) entry factor.
  int max_newton_iters{100};
  Real mass_rel_tol{1e-12};
  Real mass_abs_tol{1e-15};
  int max_thermal_iters{50};
  Real thermal_tol_K{1e-10};
};

struct SegmentResult {
  Real flow_rate_m3s{0.0};       ///< Signed volumetric flow Q [m^3/s] (+ from node_start to node_end).
  Real mass_flow_kgs{0.0};       ///< Signed mass flow mdot [kg/s].
  Real velocity_ms{0.0};         ///< Mean axial speed |Q|/A [m/s].
  Real pressure_drop_Pa{0.0};    ///< Signed p_start - p_end [Pa].
  Real reynolds{0.0};            ///< Re = rho * |v| * D_h / mu.
  Real prandtl{0.0};             ///< Pr = mu * cp / k.
  Real friction_factor{0.0};     ///< Darcy friction factor f.
  Real nusselt{0.0};             ///< Convective Nusselt number Nu.
  Real htc_W_m2K{0.0};           ///< Convective film coefficient h_c = Nu * k / D_h [W/(m^2*K)].
  bool is_turbulent{false};

  // 1D axial coolant temperature solution along flow direction (s in [0, L]).
  Real temp_in_K{313.15};
  Real temp_out_K{313.15};
  Real temp_mean_K{313.15};
  Real heat_absorbed_W{0.0};
  std::vector<Real> axial_s;     ///< Sample coordinates s_k in [0, L] (size num_axial_steps + 1).
  std::vector<Real> axial_T_K;   ///< Coolant bulk temperature T(s_k) [K] along flow direction.
};

struct PipeNetworkResult {
  bool converged{false};
  int newton_iterations{0};
  Real max_nodal_mass_residual_m3s{0.0};
  Real total_inflow_m3s{0.0};
  Real total_pressure_drop_Pa{0.0};
  Real total_heat_removed_W{0.0};
  std::vector<Real> nodal_pressure_Pa;
  std::vector<Real> nodal_temp_K;
  std::vector<SegmentResult> segments;
};

/**
 * 1D Incompressible Coolant Pipe-Network Solver for injection mold cooling circuits.
 *
 * Supports arbitrary circuit graphs (series loops, parallel manifolds, baffles, bubblers)
 * with fixed-pressure and/or fixed-flow boundary nodes. Solves Kirchhoff nodal mass
 * conservation coupled to nonlinear Darcy-Weisbach (Colebrook-White / Churchill) friction
 * and minor losses via exact damped Newton-Raphson (Global Gradient Algorithm), then computes
 * per-segment Re, Pr, Gnielinski / Shah-London convective HTC h_c, and 1D axial coolant
 * temperature evolution T_coolant(s) with enthalpy mixing at junctions.
 */
class PipeNetwork {
 public:
  PipeNetwork() = default;

  Index add_node(const Vec3& pos,
                 PipeNodeBC bc = PipeNodeBC::Internal,
                 Real bc_value = 0.0,
                 Real inlet_temp_K = 313.15,
                 std::string name = "");

  Index add_segment(PipeSegment seg);

  Index num_nodes() const noexcept { return static_cast<Index>(nodes_.size()); }
  Index num_segments() const noexcept { return static_cast<Index>(segments_.size()); }

  const std::vector<PipeNode>& nodes() const noexcept { return nodes_; }
  const std::vector<PipeSegment>& segments() const noexcept { return segments_; }
  std::vector<PipeNode>& nodes() noexcept { return nodes_; }
  std::vector<PipeSegment>& segments() noexcept { return segments_; }

  /// Darcy friction factor f(Re, rel_roughness) using Colebrook-White or Churchill.
  static Real darcy_friction_factor(Real reynolds,
                                    Real rel_roughness,
                                    FrictionModel model = FrictionModel::Colebrook);

  /// Convective Nusselt number via Shah-London (laminar, Re < 2300) and
  /// Gnielinski (turbulent, Re >= 2300).
  static Real nusselt_number(Real reynolds,
                             Real prandtl,
                             Real friction_factor,
                             LaminarThermalBC lam_bc = LaminarThermalBC::ConstantWallTemp,
                             Real diameter_over_length = 0.0,
                             bool include_entry_length = false);

  /// Solve hydraulics (nodal pressures, segment flow rates, Re, Pr, f, Nu, h_c)
  /// and 1D axial coolant temperature distribution given optional per-segment thermal loads.
  PipeNetworkResult solve(const CoolantProperties& fluid,
                          const std::vector<SegmentThermalLoad>& thermal_loads = {},
                          const PipeNetworkOptions& opts = {}) const;

  /// Re-solve only the 1D axial coolant temperatures using already-solved hydraulics
  /// (fast inner update during coupled CHT / BEM iterations).
  void solve_thermal(const CoolantProperties& fluid,
                     const std::vector<SegmentThermalLoad>& thermal_loads,
                     PipeNetworkResult& result,
                     const PipeNetworkOptions& opts = {}) const;

 private:
  std::vector<PipeNode> nodes_;
  std::vector<PipeSegment> segments_;
};

}  // namespace openmold::cooling
