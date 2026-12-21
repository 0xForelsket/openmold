#include <openmold/cooling/pipe_network.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace openmold::cooling {

namespace {

constexpr Real kPi = 3.141592653589793238462643383279502884;

/// Solve a dense linear system A * x = b in-place via Gaussian elimination with partial pivoting.
bool solve_dense_linear(int n, std::vector<Real>& A, std::vector<Real>& b, std::vector<Real>& x) {
  if (n <= 0) {
    x.clear();
    return true;
  }
  x.assign(static_cast<size_t>(n), 0.0);
  for (int k = 0; k < n; ++k) {
    int piv = k;
    Real max_val = std::abs(A[static_cast<size_t>(k) * n + k]);
    for (int i = k + 1; i < n; ++i) {
      const Real v = std::abs(A[static_cast<size_t>(i) * n + k]);
      if (v > max_val) {
        max_val = v;
        piv = i;
      }
    }
    if (max_val <= 1e-30) {
      return false;
    }
    if (piv != k) {
      for (int j = k; j < n; ++j) {
        std::swap(A[static_cast<size_t>(k) * n + j], A[static_cast<size_t>(piv) * n + j]);
      }
      std::swap(b[k], b[piv]);
    }
    const Real diag = A[static_cast<size_t>(k) * n + k];
    for (int i = k + 1; i < n; ++i) {
      const Real factor = A[static_cast<size_t>(i) * n + k] / diag;
      A[static_cast<size_t>(i) * n + k] = 0.0;
      for (int j = k + 1; j < n; ++j) {
        A[static_cast<size_t>(i) * n + j] -= factor * A[static_cast<size_t>(k) * n + j];
      }
      b[i] -= factor * b[k];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    Real sum = b[i];
    for (int j = i + 1; j < n; ++j) {
      sum -= A[static_cast<size_t>(i) * n + j] * x[j];
    }
    x[i] = sum / A[static_cast<size_t>(i) * n + i];
  }
  return true;
}

/// Evaluate exact Darcy-Weisbach + minor loss pressure drop dp(Q) and derivative d(dp)/dQ.
/// Uses exact laminar limit as |Q| -> 0 so dp(Q) is strictly monotone and smooth everywhere.
struct EdgeLossEval {
  Real dp{0.0};
  Real ddp_dQ{0.0};
  Real f{0.0};
  Real Re{0.0};
};

EdgeLossEval evaluate_edge_loss(Real Q,
                                Real L,
                                Real Dh,
                                Real A,
                                Real rel_eps,
                                Real K_minor,
                                const CoolantProperties& fluid,
                                FrictionModel model) {
  const Real absQ = std::abs(Q);
  const Real sgn = (Q >= 0.0) ? 1.0 : -1.0;
  const Real v = absQ / A;
  const Real Re = fluid.density * v * Dh / fluid.viscosity;

  // Laminar exact linear resistance coefficient: R_lam = 32 * mu * L / (Dh^2 * A).
  // Note: (64/Re) * (L/Dh) * (rho/(2 A^2)) * |Q| * Q = (32 * mu * L / (Dh^2 * A)) * Q.
  const Real R_lam = 32.0 * fluid.viscosity * L / (Dh * Dh * A);
  const Real dyn_coeff = 0.5 * fluid.density / (A * A);

  if (Re < 1e-6) {
    EdgeLossEval out;
    out.Re = Re;
    out.f = (Re > 1e-30) ? (64.0 / Re) : 64.0e30;
    out.dp = R_lam * Q + K_minor * dyn_coeff * absQ * Q;
    out.ddp_dQ = R_lam + 2.0 * K_minor * dyn_coeff * absQ;
    return out;
  }

  const Real f = PipeNetwork::darcy_friction_factor(Re, rel_eps, model);
  const Real total_K = f * (L / Dh) + K_minor;
  const Real dp = sgn * total_K * dyn_coeff * absQ * absQ;

  // Compute exact numerical derivative df/dRe (central finite difference in Re) so
  // Newton's method achieves true quadratic convergence across all regimes.
  const Real dRe = std::max(1e-6 * Re, 1e-8);
  const Real f_plus = PipeNetwork::darcy_friction_factor(Re + dRe, rel_eps, model);
  const Real f_minus =
      PipeNetwork::darcy_friction_factor(std::max(Re - dRe, 1e-12), rel_eps, model);
  const Real df_dRe = (f_plus - f_minus) / (Re + dRe - std::max(Re - dRe, 1e-12));
  const Real dRe_dabsQ = fluid.density * Dh / (fluid.viscosity * A);
  const Real df_dabsQ = df_dRe * dRe_dabsQ;

  // d/d|Q| [ (f * L/Dh + K_minor) * dyn_coeff * |Q|^2 ]
  // = dyn_coeff * ( 2 * (f * L/Dh + K_minor) * |Q| + df_dabsQ * (L/Dh) * |Q|^2 )
  Real ddp_dQ =
      dyn_coeff * (2.0 * total_K * absQ + df_dabsQ * (L / Dh) * absQ * absQ);
  // Ensure strict positivity even in steep transition region.
  ddp_dQ = std::max(ddp_dQ, 0.5 * R_lam);

  return {dp, ddp_dQ, f, Re};
}

/// Invert dp(Q) = dp_target to machine precision via safeguarded Newton-Raphson.
/// Returns (Q, dQ/d(dp)).
std::pair<Real, Real> invert_edge_flow(Real dp_target,
                                       Real L,
                                       Real Dh,
                                       Real A,
                                       Real rel_eps,
                                       Real K_minor,
                                       const CoolantProperties& fluid,
                                       FrictionModel model) {
  const Real R_lam = 32.0 * fluid.viscosity * L / (Dh * Dh * A);
  if (std::abs(dp_target) <= 1e-30) {
    return {0.0, 1.0 / std::max(R_lam, 1e-30)};
  }

  const Real sgn = (dp_target >= 0.0) ? 1.0 : -1.0;
  const Real dp_abs = std::abs(dp_target);
  const Real dyn_coeff = 0.5 * fluid.density / (A * A);

  // Initial guess combining laminar and turbulent (f ~ 0.025) asymptotes.
  const Real Q_lam = dp_abs / std::max(R_lam, 1e-30);
  const Real K_est = 0.025 * (L / Dh) + K_minor;
  const Real Q_turb = std::sqrt(dp_abs / std::max(K_est * dyn_coeff, 1e-30));
  Real Q = std::min(Q_lam, Q_turb);

  // Maintain bracket [Q_lo, Q_hi] for guaranteed convergence even across laminar-turbulent transition.
  Real Q_lo = 0.0;
  Real Q_hi = std::max(Q_lam, 2.0 * Q_turb) + 1e-12;
  while (evaluate_edge_loss(Q_hi, L, Dh, A, rel_eps, K_minor, fluid, model).dp < dp_abs) {
    Q_hi *= 2.0;
  }

  for (int it = 0; it < 40; ++it) {
    const auto ev = evaluate_edge_loss(Q, L, Dh, A, rel_eps, K_minor, fluid, model);
    const Real res = ev.dp - dp_abs;
    if (res < 0.0) {
      Q_lo = std::max(Q_lo, Q);
    } else {
      Q_hi = std::min(Q_hi, Q);
    }
    if (std::abs(res) <= 1e-13 * dp_abs + 1e-18) {
      return {sgn * Q, 1.0 / std::max(ev.ddp_dQ, 1e-30)};
    }
    Real Q_new = Q - res / std::max(ev.ddp_dQ, 1e-30);
    if (!(Q_new > Q_lo && Q_new < Q_hi)) {
      Q_new = 0.5 * (Q_lo + Q_hi);
    }
    Q = Q_new;
  }

  const auto ev = evaluate_edge_loss(Q, L, Dh, A, rel_eps, K_minor, fluid, model);
  return {sgn * Q, 1.0 / std::max(ev.ddp_dQ, 1e-30)};
}

}  // namespace

// ============================================================================
// CoolantProperties
// ============================================================================

CoolantProperties CoolantProperties::water(Real temp_K) {
  const Real T_C = std::clamp(temp_K - 273.15, 5.0, 99.0);
  CoolantProperties p;
  p.name = "Water";
  // Kell / Vogel / IAPWS smooth engineering correlations for liquid water (5-99 C).
  p.density = 1000.0 - 0.0178 * std::pow(std::abs(T_C - 4.0), 1.7);
  // Vogel equation for dynamic viscosity of liquid water: mu(T) in Pa*s
  p.viscosity = 2.414e-5 * std::pow(10.0, 247.8 / (temp_K - 140.0));
  p.specific_heat = 4178.0 + 0.013 * (T_C - 35.0) * (T_C - 35.0);
  p.conductivity = 0.569 + 0.00188 * T_C - 7.7e-6 * T_C * T_C;
  return p;
}

CoolantProperties CoolantProperties::ethylene_glycol_water(Real glycol_mass_frac, Real temp_K) {
  const Real w = std::clamp(glycol_mass_frac, 0.0, 0.6);
  const auto wat = water(temp_K);
  const Real T_C = std::clamp(temp_K - 273.15, 0.0, 110.0);
  CoolantProperties p;
  p.name = "Water-Glycol";
  p.density = wat.density * (1.0 + 0.14 * w);
  p.viscosity = wat.viscosity * std::exp(w * (3.6 - 0.014 * T_C));
  p.specific_heat = wat.specific_heat * (1.0 - 0.44 * w);
  p.conductivity = wat.conductivity * (1.0 - 0.58 * w);
  return p;
}

CoolantProperties CoolantProperties::thermal_oil(Real temp_K) {
  const Real T_C = std::clamp(temp_K - 273.15, 40.0, 260.0);
  CoolantProperties p;
  p.name = "ThermalOil";
  p.density = 885.0 - 0.65 * (T_C - 20.0);
  p.viscosity = 0.035 * std::exp(-0.025 * (T_C - 40.0));
  p.specific_heat = 1880.0 + 3.6 * T_C;
  p.conductivity = 0.135 - 7.5e-5 * T_C;
  return p;
}

// ============================================================================
// PipeSegment Helpers
// ============================================================================

Real PipeSegment::effective_area() const noexcept {
  return (area > 0.0) ? area : (0.25 * kPi * diameter * diameter);
}

Real PipeSegment::effective_perimeter() const noexcept {
  return (wetted_perimeter > 0.0) ? wetted_perimeter : (kPi * diameter);
}

Real PipeSegment::effective_length(const Vec3& p0, const Vec3& p1) const noexcept {
  if (length > 0.0) return length;
  return std::max(norm(p1 - p0), 1e-6);
}

PipeSegment PipeSegment::make_pipe(Index start,
                                   Index end,
                                   Real diameter,
                                   Real length,
                                   Real roughness,
                                   Real minor_K,
                                   std::string name) {
  PipeSegment s;
  s.node_start = start;
  s.node_end = end;
  s.kind = PipeSegmentKind::StraightPipe;
  s.diameter = diameter;
  s.length = length;
  s.area = 0.25 * kPi * diameter * diameter;
  s.wetted_perimeter = kPi * diameter;
  s.roughness = roughness;
  s.minor_loss_K = minor_K;
  s.name = std::move(name);
  return s;
}

PipeSegment PipeSegment::make_baffle(Index start,
                                     Index end,
                                     Real bore_diameter,
                                     Real blade_thickness,
                                     Real blade_length,
                                     Real roughness,
                                     Real turn_loss_K,
                                     std::string name) {
  PipeSegment s;
  s.node_start = start;
  s.node_end = end;
  s.kind = PipeSegmentKind::Baffle;
  // Semicircular channel on each side of the divider blade.
  const Real A_semi = 0.125 * kPi * bore_diameter * bore_diameter -
                      0.5 * blade_thickness * bore_diameter;
  const Real P_semi = 0.5 * kPi * bore_diameter + bore_diameter;
  s.area = std::max(A_semi, 1e-9);
  s.wetted_perimeter = 0.5 * kPi * bore_diameter;  // Heat transfer occurs along the steel bore wall.
  s.diameter = 4.0 * s.area / P_semi;              // Hydraulic diameter D_h = 4A / P_wetted_total.
  s.length = 2.0 * blade_length;                   // Up one side + down the other.
  s.roughness = roughness;
  s.minor_loss_K = turn_loss_K;
  s.name = std::move(name);
  return s;
}

PipeSegment PipeSegment::make_bubbler(Index start,
                                      Index end,
                                      Real bore_diameter,
                                      Real inner_tube_od,
                                      Real height,
                                      Real roughness,
                                      Real turn_loss_K,
                                      std::string name) {
  PipeSegment s;
  s.node_start = start;
  s.node_end = end;
  s.kind = PipeSegmentKind::Bubbler;
  // Annular return channel between outer steel bore and inner fountain tube.
  const Real A_ann = 0.25 * kPi * (bore_diameter * bore_diameter - inner_tube_od * inner_tube_od);
  s.area = std::max(A_ann, 1e-9);
  s.diameter = std::max(bore_diameter - inner_tube_od, 1e-6);  // Annulus D_h = D_o - D_i.
  s.wetted_perimeter = kPi * bore_diameter;                    // Heat transfer along outer mold bore.
  s.length = height;
  s.roughness = roughness;
  s.minor_loss_K = turn_loss_K;
  s.name = std::move(name);
  return s;
}

// ============================================================================
// PipeNetwork Correlations & Solver
// ============================================================================

Index PipeNetwork::add_node(const Vec3& pos,
                            PipeNodeBC bc,
                            Real bc_value,
                            Real inlet_temp_K,
                            std::string name) {
  PipeNode node;
  node.id = static_cast<Index>(nodes_.size());
  node.position = pos;
  node.bc = bc;
  if (bc == PipeNodeBC::FixedPressure) {
    node.pressure_Pa = bc_value;
  } else if (bc == PipeNodeBC::FixedFlow) {
    node.external_flow_m3s = bc_value;
  }
  node.inlet_temp_K = inlet_temp_K;
  node.name = std::move(name);
  nodes_.push_back(std::move(node));
  return static_cast<Index>(nodes_.size() - 1);
}

Index PipeNetwork::add_segment(PipeSegment seg) {
  if (seg.node_start < 0 || seg.node_start >= num_nodes() ||
      seg.node_end < 0 || seg.node_end >= num_nodes()) {
    throw std::out_of_range("PipeNetwork::add_segment node index out of range");
  }
  if (seg.diameter <= 0.0) {
    throw std::invalid_argument("PipeNetwork::add_segment requires positive hydraulic diameter");
  }
  seg.id = static_cast<Index>(segments_.size());
  segments_.push_back(std::move(seg));
  return static_cast<Index>(segments_.size() - 1);
}

Real PipeNetwork::darcy_friction_factor(Real reynolds, Real rel_roughness, FrictionModel model) {
  const Real Re = std::max(reynolds, 1e-12);
  const Real eps_D = std::max(rel_roughness, 0.0);

  if (model == FrictionModel::Churchill) {
    // Churchill (1977) explicit smooth-rough correlation valid across all Reynolds regimes.
    const Real term = std::pow(7.0 / Re, 0.9) + 0.27 * eps_D;
    const Real A_base = 2.457 * std::log(1.0 / std::max(term, 1e-30));
    const Real A = std::pow(A_base, 16.0);
    const Real B = std::pow(37530.0 / Re, 16.0);
    const Real lam_term = std::pow(8.0 / Re, 12.0);
    const Real turb_term = std::pow(A + B, -1.5);
    return 8.0 * std::pow(lam_term + turb_term, 1.0 / 12.0);
  }

  // Exact Hagen-Poiseuille in laminar regime (Re <= 2100).
  if (Re <= 2100.0) {
    return 64.0 / Re;
  }

  // Exact Colebrook-White in turbulent regime:
  //   1 / sqrt(f) = -2 * log10( eps_D / 3.7 + 2.51 / (Re * sqrt(f)) )
  auto colebrook = [](Real R, Real ed) -> Real {
    // Haaland explicit initial guess (accurate to ~1.5%).
    const Real h_arg = std::pow(ed / 3.7, 1.11) + 6.9 / R;
    Real x = -1.8 * std::log10(std::max(h_arg, 1e-30));  // x = 1 / sqrt(f)
    x = std::max(x, 1.0);
    constexpr Real kInvLn10 = 1.0 / 2.30258509299404568402;
    for (int it = 0; it < 12; ++it) {
      const Real arg = ed / 3.7 + 2.51 * x / R;
      const Real g = x + 2.0 * std::log10(arg);
      const Real dg = 1.0 + (2.0 * kInvLn10 * 2.51 / R) / arg;
      const Real dx = -g / dg;
      x += dx;
      if (std::abs(dx) <= 1e-14 * std::abs(x)) break;
    }
    return 1.0 / (x * x);
  };

  if (Re >= 2300.0) {
    return colebrook(Re, eps_D);
  }

  // Smooth C^1 cubic Hermite blend in transition band Re in (2100, 2300).
  const Real t = (Re - 2100.0) / 200.0;
  const Real s = t * t * (3.0 - 2.0 * t);
  const Real f_lam = 64.0 / Re;
  const Real f_turb = colebrook(2300.0, eps_D);
  return (1.0 - s) * f_lam + s * f_turb;
}

Real PipeNetwork::nusselt_number(Real reynolds,
                                 Real prandtl,
                                 Real friction_factor,
                                 LaminarThermalBC lam_bc,
                                 Real diameter_over_length,
                                 bool include_entry_length) {
  const Real nu_lam = (lam_bc == LaminarThermalBC::ConstantHeatFlux) ? 4.36 : 3.66;
  if (reynolds < 2300.0) {
    return nu_lam;
  }

  // Gnielinski (1976) turbulent correlation:
  //   Nu = (f/8) * (Re - 1000) * Pr / (1 + 12.7 * sqrt(f/8) * (Pr^(2/3) - 1))
  const Real f8 = 0.125 * std::max(friction_factor, 1e-12);
  const Real num = f8 * (reynolds - 1000.0) * prandtl;
  const Real den = 1.0 + 12.7 * std::sqrt(f8) * (std::cbrt(prandtl * prandtl) - 1.0);
  Real nu = num / std::max(den, 1e-12);
  if (include_entry_length && diameter_over_length > 0.0) {
    nu *= (1.0 + std::cbrt(diameter_over_length * diameter_over_length));
  }
  return std::max(nu, nu_lam);
}

PipeNetworkResult PipeNetwork::solve(const CoolantProperties& fluid,
                                     const std::vector<SegmentThermalLoad>& thermal_loads,
                                     const PipeNetworkOptions& opts) const {
  const int n_nodes = num_nodes();
  const int n_segs = num_segments();
  if (n_nodes == 0 || n_segs == 0) {
    throw std::runtime_error("PipeNetwork::solve called on empty network");
  }

  // Identify unknown-pressure nodes vs fixed-pressure nodes.
  std::vector<int> dof_of_node(n_nodes, -1);
  std::vector<int> node_of_dof;
  int fixed_count = 0;
  for (int i = 0; i < n_nodes; ++i) {
    if (nodes_[i].bc == PipeNodeBC::FixedPressure) {
      ++fixed_count;
    }
  }
  // If no node has FixedPressure (all FixedFlow), pin the last node as zero reference pressure.
  const int auto_pin = (fixed_count == 0) ? (n_nodes - 1) : -1;

  for (int i = 0; i < n_nodes; ++i) {
    if (nodes_[i].bc != PipeNodeBC::FixedPressure && i != auto_pin) {
      dof_of_node[i] = static_cast<int>(node_of_dof.size());
      node_of_dof.push_back(i);
    }
  }
  const int n_dofs = static_cast<int>(node_of_dof.size());

  // Initialize nodal pressures.
  Real p_avg = 0.0;
  int p_cnt = 0;
  std::vector<Real> p(n_nodes, 101325.0);
  for (int i = 0; i < n_nodes; ++i) {
    if (nodes_[i].bc == PipeNodeBC::FixedPressure) {
      p[i] = nodes_[i].pressure_Pa;
      p_avg += p[i];
      ++p_cnt;
    } else if (i == auto_pin) {
      p[i] = 101325.0;
      p_avg += p[i];
      ++p_cnt;
    }
  }
  p_avg = (p_cnt > 0) ? (p_avg / p_cnt) : 101325.0;
  for (int i = 0; i < n_nodes; ++i) {
    if (dof_of_node[i] >= 0) {
      p[i] = p_avg;
    }
  }

  // Precompute segment geometry.
  std::vector<Real> seg_L(n_segs), seg_A(n_segs), seg_Dh(n_segs), seg_rel_eps(n_segs);
  for (int e = 0; e < n_segs; ++e) {
    const auto& s = segments_[e];
    seg_L[e] = s.effective_length(nodes_[s.node_start].position, nodes_[s.node_end].position);
    seg_A[e] = s.effective_area();
    seg_Dh[e] = s.diameter;
    seg_rel_eps[e] = s.roughness / s.diameter;
  }

  // Helper to evaluate residual vector F(p) and edge flows/conductances.
  std::vector<Real> Q_edge(n_segs, 0.0);
  std::vector<Real> g_edge(n_segs, 0.0);
  auto eval_residual = [&](const std::vector<Real>& p_vec,
                           std::vector<Real>& F,
                           bool compute_conductance) -> Real {
    F.assign(static_cast<size_t>(std::max(0, n_dofs)), 0.0);
    for (int d = 0; d < n_dofs; ++d) {
      const int u = node_of_dof[d];
      if (nodes_[u].bc == PipeNodeBC::FixedFlow) {
        F[d] -= nodes_[u].external_flow_m3s;  // Outflow - Inflow - Q_ext = 0
      }
    }
    for (int e = 0; e < n_segs; ++e) {
      const auto& s = segments_[e];
      const Real dp = p_vec[s.node_start] - p_vec[s.node_end];
      const auto [q, g] = invert_edge_flow(
          dp, seg_L[e], seg_Dh[e], seg_A[e], seg_rel_eps[e], s.minor_loss_K, fluid,
          opts.friction_model);
      Q_edge[e] = q;
      if (compute_conductance) g_edge[e] = g;
      const int du = dof_of_node[s.node_start];
      const int dv = dof_of_node[s.node_end];
      if (du >= 0) F[du] += q;
      if (dv >= 0) F[dv] -= q;
    }
    Real max_res = 0.0;
    for (Real f : F) max_res = std::max(max_res, std::abs(f));
    return max_res;
  };

  PipeNetworkResult res;
  res.nodal_pressure_Pa = p;
  std::vector<Real> F;
  Real max_res = eval_residual(p, F, true);

  Real q_scale = 0.0;
  for (int i = 0; i < n_nodes; ++i) {
    if (nodes_[i].bc == PipeNodeBC::FixedFlow) {
      q_scale = std::max(q_scale, std::abs(nodes_[i].external_flow_m3s));
    }
  }
  for (Real q : Q_edge) q_scale = std::max(q_scale, std::abs(q));

  int iters = 0;
  bool converged = (n_dofs == 0) || (max_res <= std::max(opts.mass_abs_tol, opts.mass_rel_tol * q_scale));

  if (!converged) {
    std::vector<Real> J(static_cast<size_t>(n_dofs) * n_dofs, 0.0);
    std::vector<Real> rhs(n_dofs, 0.0);
    std::vector<Real> dp_step(n_dofs, 0.0);
    std::vector<Real> p_trial(n_nodes, 0.0);
    std::vector<Real> F_trial;

    for (iters = 1; iters <= opts.max_newton_iters; ++iters) {
      std::fill(J.begin(), J.end(), 0.0);
      for (int e = 0; e < n_segs; ++e) {
        const auto& s = segments_[e];
        const int du = dof_of_node[s.node_start];
        const int dv = dof_of_node[s.node_end];
        const Real g = g_edge[e];
        if (du >= 0) J[static_cast<size_t>(du) * n_dofs + du] += g;
        if (dv >= 0) J[static_cast<size_t>(dv) * n_dofs + dv] += g;
        if (du >= 0 && dv >= 0) {
          J[static_cast<size_t>(du) * n_dofs + dv] -= g;
          J[static_cast<size_t>(dv) * n_dofs + du] -= g;
        }
      }
      for (int d = 0; d < n_dofs; ++d) rhs[d] = -F[d];

      if (!solve_dense_linear(n_dofs, J, rhs, dp_step)) {
        break;
      }

      Real f_l2_old = 0.0;
      for (Real f : F) f_l2_old += f * f;

      // Backtracking line search on ||F(p)||_2^2.
      Real alpha = 1.0;
      bool accepted = false;
      for (int ls = 0; ls < 20; ++ls) {
        p_trial = p;
        for (int d = 0; d < n_dofs; ++d) {
          p_trial[node_of_dof[d]] += alpha * dp_step[d];
        }
        const Real trial_max = eval_residual(p_trial, F_trial, false);
        Real f_l2_new = 0.0;
        for (Real f : F_trial) f_l2_new += f * f;
        if (f_l2_new <= (1.0 - 1e-4 * alpha) * f_l2_old || trial_max <= opts.mass_abs_tol) {
          p = p_trial;
          max_res = eval_residual(p, F, true);
          accepted = true;
          break;
        }
        alpha *= 0.5;
      }
      if (!accepted) {
        for (int d = 0; d < n_dofs; ++d) p[node_of_dof[d]] += alpha * dp_step[d];
        max_res = eval_residual(p, F, true);
      }

      q_scale = 0.0;
      for (Real q : Q_edge) q_scale = std::max(q_scale, std::abs(q));
      if (max_res <= std::max(opts.mass_abs_tol, opts.mass_rel_tol * std::max(q_scale, 1e-12))) {
        converged = true;
        break;
      }
    }
  }

  // Assemble hydraulic segment results.
  res.converged = converged;
  res.newton_iterations = iters;
  res.max_nodal_mass_residual_m3s = max_res;
  res.nodal_pressure_Pa = p;
  res.segments.resize(n_segs);

  const Real Pr = fluid.prandtl();
  Real p_min = std::numeric_limits<Real>::max();
  Real p_max = std::numeric_limits<Real>::lowest();
  for (Real pi : p) {
    p_min = std::min(p_min, pi);
    p_max = std::max(p_max, pi);
  }
  res.total_pressure_drop_Pa = p_max - p_min;

  // Compute net nodal inflows to get total circuit flow rate.
  std::vector<Real> net_out(n_nodes, 0.0);
  for (int e = 0; e < n_segs; ++e) {
    net_out[segments_[e].node_start] += Q_edge[e];
    net_out[segments_[e].node_end] -= Q_edge[e];
  }
  Real total_in = 0.0;
  for (int i = 0; i < n_nodes; ++i) {
    if (net_out[i] > 0.0) total_in += net_out[i];
  }
  res.total_inflow_m3s = total_in;

  for (int e = 0; e < n_segs; ++e) {
    const auto& s = segments_[e];
    auto& sr = res.segments[e];
    sr.flow_rate_m3s = Q_edge[e];
    sr.mass_flow_kgs = fluid.density * Q_edge[e];
    sr.velocity_ms = std::abs(Q_edge[e]) / seg_A[e];
    sr.pressure_drop_Pa = p[s.node_start] - p[s.node_end];
    sr.reynolds = fluid.density * sr.velocity_ms * seg_Dh[e] / fluid.viscosity;
    sr.prandtl = Pr;
    sr.friction_factor = darcy_friction_factor(sr.reynolds, seg_rel_eps[e], opts.friction_model);
    sr.is_turbulent = (sr.reynolds >= 2300.0);
    sr.nusselt = nusselt_number(sr.reynolds,
                                Pr,
                                sr.friction_factor,
                                s.laminar_bc,
                                seg_Dh[e] / seg_L[e],
                                opts.include_entry_length);
    sr.htc_W_m2K = sr.nusselt * fluid.conductivity / seg_Dh[e];
  }

  // Solve 1D axial coolant temperature evolution along the network.
  solve_thermal(fluid, thermal_loads, res, opts);
  return res;
}

void PipeNetwork::solve_thermal(const CoolantProperties& fluid,
                                const std::vector<SegmentThermalLoad>& thermal_loads,
                                PipeNetworkResult& result,
                                const PipeNetworkOptions& opts) const {
  const int n_nodes = num_nodes();
  const int n_segs = num_segments();
  if (static_cast<int>(result.segments.size()) != n_segs) {
    throw std::invalid_argument("PipeNetwork::solve_thermal segment result size mismatch");
  }

  // Determine directed upstream/downstream ends for each segment based on solved flow sign.
  std::vector<int> up_node(n_segs), dn_node(n_segs);
  std::vector<Real> mdot_abs(n_segs);
  std::vector<Real> seg_L(n_segs), seg_Pw(n_segs);
  std::vector<Real> ext_inflow_mdot(n_nodes, 0.0);
  std::vector<std::vector<int>> incoming_segs(n_nodes);

  for (int e = 0; e < n_segs; ++e) {
    const auto& s = segments_[e];
    const Real mf = result.segments[e].mass_flow_kgs;
    if (mf >= 0.0) {
      up_node[e] = s.node_start;
      dn_node[e] = s.node_end;
      mdot_abs[e] = mf;
    } else {
      up_node[e] = s.node_end;
      dn_node[e] = s.node_start;
      mdot_abs[e] = -mf;
    }
    seg_L[e] = s.effective_length(nodes_[s.node_start].position, nodes_[s.node_end].position);
    seg_Pw[e] = s.effective_perimeter();
    if (mdot_abs[e] > 1e-18) {
      incoming_segs[dn_node[e]].push_back(e);
    }
    ext_inflow_mdot[up_node[e]] += mdot_abs[e];
    ext_inflow_mdot[dn_node[e]] -= mdot_abs[e];
  }

  // Initialize nodal temperatures with inlet boundary temperatures.
  Real default_T = 313.15;
  for (int i = 0; i < n_nodes; ++i) {
    if (ext_inflow_mdot[i] > 1e-15) {
      default_T = nodes_[i].inlet_temp_K;
      break;
    }
  }
  result.nodal_temp_K.assign(n_nodes, default_T);
  for (int i = 0; i < n_nodes; ++i) {
    if (ext_inflow_mdot[i] > 1e-15) {
      result.nodal_temp_K[i] = nodes_[i].inlet_temp_K;
    }
  }

  // Helper: compute segment outlet temperature given inlet temperature.
  auto seg_outlet_temp = [&](int e, Real T_in) -> Real {
    const Real mc = mdot_abs[e] * fluid.specific_heat;
    if (mc <= 1e-18 || e >= static_cast<int>(thermal_loads.size())) {
      return T_in;
    }
    const auto& load = thermal_loads[e];
    if (load.mode == SegmentThermalLoad::Mode::PrescribedHeatLoad) {
      return T_in + load.heat_load_W / mc;
    }
    // Prescribed wall temperature: exact analytical exponential decay of (T_wall - T_c(s)).
    const Real ntu = result.segments[e].htc_W_m2K * seg_Pw[e] * seg_L[e] / mc;
    return load.wall_temp_K - (load.wall_temp_K - T_in) * std::exp(-ntu);
  };

  // Fixed-point enthalpy mixing iteration over nodes (converges in 1 sweep on DAGs, few on loops).
  for (int it = 0; it < opts.max_thermal_iters; ++it) {
    Real max_dT = 0.0;
    for (int i = 0; i < n_nodes; ++i) {
      Real m_sum = 0.0;
      Real mT_sum = 0.0;
      if (ext_inflow_mdot[i] > 1e-15) {
        m_sum += ext_inflow_mdot[i];
        mT_sum += ext_inflow_mdot[i] * nodes_[i].inlet_temp_K;
      }
      for (int e : incoming_segs[i]) {
        const Real T_out = seg_outlet_temp(e, result.nodal_temp_K[up_node[e]]);
        m_sum += mdot_abs[e];
        mT_sum += mdot_abs[e] * T_out;
      }
      if (m_sum > 1e-18) {
        const Real T_new = mT_sum / m_sum;
        max_dT = std::max(max_dT, std::abs(T_new - result.nodal_temp_K[i]));
        result.nodal_temp_K[i] = T_new;
      }
    }
    if (max_dT <= opts.thermal_tol_K) break;
  }

  // Populate per-segment 1D axial temperature profiles T_coolant(s) and heat absorption.
  Real total_Q_W = 0.0;
  for (int e = 0; e < n_segs; ++e) {
    auto& sr = result.segments[e];
    const int n_steps = std::max(1, segments_[e].num_axial_steps);
    const Real T_in = result.nodal_temp_K[up_node[e]];
    const Real mc = mdot_abs[e] * fluid.specific_heat;
    const Real L = seg_L[e];

    sr.axial_s.resize(n_steps + 1);
    sr.axial_T_K.resize(n_steps + 1);
    sr.temp_in_K = T_in;

    const bool has_load = (e < static_cast<int>(thermal_loads.size()));
    for (int k = 0; k <= n_steps; ++k) {
      const Real frac = static_cast<Real>(k) / static_cast<Real>(n_steps);
      const Real s = frac * L;
      sr.axial_s[k] = s;
      if (!has_load || mc <= 1e-18) {
        sr.axial_T_K[k] = T_in;
      } else if (thermal_loads[e].mode == SegmentThermalLoad::Mode::PrescribedHeatLoad) {
        sr.axial_T_K[k] = T_in + frac * (thermal_loads[e].heat_load_W / mc);
      } else {
        const Real ntu_s = sr.htc_W_m2K * seg_Pw[e] * s / mc;
        const Real Tw = thermal_loads[e].wall_temp_K;
        sr.axial_T_K[k] = Tw - (Tw - T_in) * std::exp(-ntu_s);
      }
    }

    sr.temp_out_K = sr.axial_T_K.back();
    if (!has_load || mc <= 1e-18) {
      sr.temp_mean_K = T_in;
      sr.heat_absorbed_W = 0.0;
    } else if (thermal_loads[e].mode == SegmentThermalLoad::Mode::PrescribedHeatLoad) {
      sr.temp_mean_K = 0.5 * (sr.temp_in_K + sr.temp_out_K);
      sr.heat_absorbed_W = thermal_loads[e].heat_load_W;
    } else {
      // Exact integral mean of Tw - (Tw - Tin) * exp(-ntu * s/L) over [0, L].
      const Real ntu = sr.htc_W_m2K * seg_Pw[e] * L / mc;
      const Real Tw = thermal_loads[e].wall_temp_K;
      const Real decay_avg = (ntu > 1e-6) ? (-std::expm1(-ntu) / ntu) : (1.0 - 0.5 * ntu);
      sr.temp_mean_K = Tw - (Tw - T_in) * decay_avg;
      sr.heat_absorbed_W = mc * (sr.temp_out_K - sr.temp_in_K);
    }
    total_Q_W += sr.heat_absorbed_W;
  }
  result.total_heat_removed_W = total_Q_W;
}

}  // namespace openmold::cooling
