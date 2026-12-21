#include <openmold/runners/runner_solver.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>

namespace openmold::runners {

namespace {

constexpr Real kPi = 3.141592653589793238462643383279502884;
// 2-point Gauss-Legendre abscissa on [-1, 1]: 1 / sqrt(3)
constexpr Real kGaussPt = 0.577350269189625764509148780501957456;

inline Real clamp_real(Real v, Real lo, Real hi) {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/// Solve dense linear system A * x = b using Gaussian elimination with partial pivoting.
/// Returns false if matrix is numerically singular.
bool solve_dense_lu(std::vector<std::vector<Real>> A,
                    std::vector<Real> b,
                    std::vector<Real>& x) {
  const std::size_t n = b.size();
  x.assign(n, 0.0);
  if (n == 0) return true;

  for (std::size_t k = 0; k < n; ++k) {
    // Partial pivoting
    std::size_t pivot_row = k;
    Real max_val = std::abs(A[k][k]);
    for (std::size_t i = k + 1; i < n; ++i) {
      const Real val = std::abs(A[i][k]);
      if (val > max_val) {
        max_val = val;
        pivot_row = i;
      }
    }
    if (max_val <= 1e-300) {
      return false;
    }
    if (pivot_row != k) {
      std::swap(A[k], A[pivot_row]);
      std::swap(b[k], b[pivot_row]);
    }

    const Real diag = A[k][k];
    for (std::size_t i = k + 1; i < n; ++i) {
      const Real factor = A[i][k] / diag;
      if (factor == 0.0) continue;
      A[i][k] = 0.0;
      for (std::size_t j = k + 1; j < n; ++j) {
        A[i][j] -= factor * A[k][j];
      }
      b[i] -= factor * b[k];
    }
  }

  for (std::size_t ii = n; ii-- > 0;) {
    Real sum = b[ii];
    for (std::size_t j = ii + 1; j < n; ++j) {
      sum -= A[ii][j] * x[j];
    }
    x[ii] = sum / A[ii][ii];
  }
  return true;
}

/// Exact Thomas algorithm for tridiagonal system:
/// a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i],  i = 0..n-1.
void solve_tridiagonal(const std::vector<Real>& a,
                       const std::vector<Real>& b,
                       const std::vector<Real>& c,
                       const std::vector<Real>& d,
                       std::vector<Real>& x) {
  const std::size_t n = d.size();
  x.resize(n);
  if (n == 0) return;
  if (n == 1) {
    x[0] = d[0] / b[0];
    return;
  }

  std::vector<Real> c_prime(n, 0.0);
  std::vector<Real> d_prime(n, 0.0);

  Real denom = b[0];
  c_prime[0] = c[0] / denom;
  d_prime[0] = d[0] / denom;

  for (std::size_t i = 1; i < n; ++i) {
    denom = b[i] - a[i] * c_prime[i - 1];
    if (std::abs(denom) < 1e-300) denom = 1e-300;
    c_prime[i] = (i + 1 < n) ? (c[i] / denom) : 0.0;
    d_prime[i] = (d[i] - a[i] * d_prime[i - 1]) / denom;
  }

  x[n - 1] = d_prime[n - 1];
  for (std::size_t i = n - 1; i-- > 0;) {
    x[i] = d_prime[i] - c_prime[i] * x[i + 1];
  }
}

/// Evaluate piecewise-linear radial temperature T(r) from cell-center temperatures and wall BC.
Real eval_radial_temp_linear(const SegmentAxialState& cv,
                             Real r,
                             Real T_outer_surf,
                             bool is_annular,
                             Real T_inner_surf) {
  const int nr = static_cast<int>(cv.T.size());
  if (nr == 0) return T_outer_surf;
  if (nr == 1) return cv.T[0];

  if (r <= cv.r_centers.front()) {
    if (!is_annular) return cv.T.front();
    const Real r0 = cv.r_faces.front();
    const Real dr = cv.r_centers.front() - r0;
    if (dr <= 0.0) return cv.T.front();
    const Real w = clamp_real((r - r0) / dr, 0.0, 1.0);
    return T_inner_surf + w * (cv.T.front() - T_inner_surf);
  }
  if (r >= cv.r_centers.back()) {
    const Real r_end = cv.r_faces.back();
    const Real dr = r_end - cv.r_centers.back();
    if (dr <= 0.0) return cv.T.back();
    const Real w = clamp_real((r - cv.r_centers.back()) / dr, 0.0, 1.0);
    return cv.T.back() + w * (T_outer_surf - cv.T.back());
  }

  for (int j = 0; j + 1 < nr; ++j) {
    if (r <= cv.r_centers[j + 1]) {
      const Real dr = cv.r_centers[j + 1] - cv.r_centers[j];
      if (dr <= 0.0) return cv.T[j];
      const Real w = (r - cv.r_centers[j]) / dr;
      return cv.T[j] + w * (cv.T[j + 1] - cv.T[j]);
    }
  }
  return cv.T.back();
}

}  // namespace

// ============================================================================
// CrossSectionSpec
// ============================================================================

CrossSectionSpec CrossSectionSpec::make_circular(Real r, Real r_end) {
  CrossSectionSpec s;
  s.type = CrossSectionType::Circular;
  s.radius = r;
  s.radius_end = r_end;
  return s;
}

CrossSectionSpec CrossSectionSpec::make_trapezoidal(Real width_top,
                                                    Real width_bottom,
                                                    Real height) {
  CrossSectionSpec s;
  s.type = CrossSectionType::Trapezoidal;
  s.trap_width_top = width_top;
  s.trap_width_bottom = width_bottom;
  s.trap_height = height;
  s.radius = s.hydraulic_radius(0.5);
  return s;
}

CrossSectionSpec CrossSectionSpec::make_annular(Real r_inner, Real r_outer) {
  CrossSectionSpec s;
  s.type = CrossSectionType::Annular;
  s.inner_radius = r_inner;
  s.radius = r_outer;
  return s;
}

Real CrossSectionSpec::effective_radius(Real xi) const {
  const Real s = clamp_real(xi, 0.0, 1.0);
  switch (type) {
    case CrossSectionType::Circular: {
      const Real r1 = (radius_end > 0.0) ? radius_end : radius;
      return radius + (r1 - radius) * s;
    }
    case CrossSectionType::Trapezoidal:
      return hydraulic_radius(s);
    case CrossSectionType::Annular:
      return radius;
  }
  return radius;
}

Real CrossSectionSpec::area(Real xi) const {
  switch (type) {
    case CrossSectionType::Circular: {
      const Real R = effective_radius(xi);
      return kPi * R * R;
    }
    case CrossSectionType::Trapezoidal:
      return 0.5 * (trap_width_top + trap_width_bottom) * trap_height;
    case CrossSectionType::Annular:
      return kPi * (radius * radius - inner_radius * inner_radius);
  }
  return 0.0;
}

Real CrossSectionSpec::wetted_perimeter(Real xi) const {
  switch (type) {
    case CrossSectionType::Circular:
      return 2.0 * kPi * effective_radius(xi);
    case CrossSectionType::Trapezoidal: {
      const Real dw = 0.5 * (trap_width_top - trap_width_bottom);
      const Real side = std::hypot(trap_height, dw);
      return trap_width_top + trap_width_bottom + 2.0 * side;
    }
    case CrossSectionType::Annular:
      return 2.0 * kPi * (radius + inner_radius);
  }
  return 0.0;
}

Real CrossSectionSpec::hydraulic_radius(Real xi) const {
  const Real P = wetted_perimeter(xi);
  if (P <= 0.0) return 0.0;
  return 2.0 * area(xi) / P;
}

Real CrossSectionSpec::area_scale(Real xi) const {
  if (type == CrossSectionType::Trapezoidal) {
    const Real Rh = hydraulic_radius(xi);
    if (Rh <= 0.0) return 1.0;
    return area(xi) / (kPi * Rh * Rh);
  }
  return 1.0;
}

// ============================================================================
// RunnerNetwork
// ============================================================================

Index RunnerNetwork::add_node(const Vec3& position,
                              NodeType type,
                              const std::string& name,
                              int32_t patch_id) {
  const Index id = static_cast<Index>(nodes_.size());
  RunnerNode node;
  node.id = id;
  node.position = position;
  node.type = type;
  node.name = name.empty() ? ("node_" + std::to_string(id)) : name;
  node.patch_id = patch_id;
  nodes_.push_back(std::move(node));

  if (type == NodeType::Inlet) {
    inlet_node_id_ = id;
  } else if (type == NodeType::Gate) {
    gate_node_ids_.push_back(id);
  }
  return id;
}

Index RunnerNetwork::add_segment(const RunnerSegmentSpec& spec) {
  RunnerSegmentSpec copy = spec;
  copy.id = static_cast<Index>(segments_.size());
  if (copy.name.empty()) {
    copy.name = "seg_" + std::to_string(copy.id);
  }
  segments_.push_back(std::move(copy));
  return static_cast<Index>(segments_.size() - 1);
}

Index RunnerNetwork::add_segment(Index node_start,
                                 Index node_end,
                                 const CrossSectionSpec& section,
                                 RunnerThermalMode thermal_mode,
                                 Real wall_temp_K,
                                 SegmentRole role,
                                 int num_axial_cvs,
                                 int num_radial_shells,
                                 const std::string& name) {
  RunnerSegmentSpec spec;
  spec.node_start = node_start;
  spec.node_end = node_end;
  spec.section = section;
  spec.thermal_mode = thermal_mode;
  spec.wall_temp_K = wall_temp_K;
  spec.role = role;
  spec.num_axial_cvs = num_axial_cvs;
  spec.num_radial_shells = num_radial_shells;
  spec.name = name;
  return add_segment(spec);
}

Real RunnerNetwork::segment_length(Index seg_id) const {
  const auto& s = segments_.at(static_cast<std::size_t>(seg_id));
  if (s.length > 0.0) return s.length;
  const Vec3 d = nodes_.at(static_cast<std::size_t>(s.node_end)).position -
                 nodes_.at(static_cast<std::size_t>(s.node_start)).position;
  return norm(d);
}

RunnerNetwork RunnerNetwork::from_hybrid_mesh(
    const openmold::mesh::HybridMesh& mesh,
    Index inlet_mesh_node,
    const std::vector<Index>& gate_mesh_nodes,
    const std::vector<int32_t>& gate_patch_ids,
    Real wall_temp_K,
    int num_axial_cvs,
    int num_radial_shells) {
  RunnerNetwork net;

  const auto& beams = mesh.beams();
  const auto& hx = mesh.host_node_x();
  const auto& hy = mesh.host_node_y();
  const auto& hz = mesh.host_node_z();

  // Filter runner beams (region_id == 0)
  std::vector<const openmold::mesh::BeamSegment*> runner_beams;
  for (const auto& b : beams) {
    if (b.region_id == 0) {
      runner_beams.push_back(&b);
    }
  }
  if (runner_beams.empty()) {
    throw std::invalid_argument("RunnerNetwork::from_hybrid_mesh: no runner beams (region_id == 0) found");
  }

  // Collect unique mesh nodes participating in runner beams
  std::vector<Index> mesh_to_runner(static_cast<std::size_t>(mesh.num_nodes()), -1);
  auto ensure_node = [&](Index mesh_nid) -> Index {
    if (mesh_nid < 0 || mesh_nid >= mesh.num_nodes()) {
      throw std::invalid_argument("RunnerNetwork::from_hybrid_mesh: beam node index out of range");
    }
    Index& mapped = mesh_to_runner[static_cast<std::size_t>(mesh_nid)];
    if (mapped >= 0) return mapped;

    NodeType ntype = NodeType::Junction;
    int32_t pid = -1;
    std::string nname;
    if (mesh_nid == inlet_mesh_node) {
      ntype = NodeType::Inlet;
      nname = "inlet";
    } else {
      for (std::size_t g = 0; g < gate_mesh_nodes.size(); ++g) {
        if (gate_mesh_nodes[g] == mesh_nid) {
          ntype = NodeType::Gate;
          nname = "gate_" + std::to_string(g);
          if (g < gate_patch_ids.size()) {
            pid = gate_patch_ids[g];
          }
          break;
        }
      }
    }
    const Vec3 pos(hx[static_cast<std::size_t>(mesh_nid)],
                   hy[static_cast<std::size_t>(mesh_nid)],
                   hz[static_cast<std::size_t>(mesh_nid)]);
    mapped = net.add_node(pos, ntype, nname, pid);
    return mapped;
  };

  // Ensure inlet and gate nodes are created first
  const Index inlet_rnode = ensure_node(inlet_mesh_node);
  for (Index gn : gate_mesh_nodes) {
    ensure_node(gn);
  }
  for (const auto* b : runner_beams) {
    ensure_node(b->node0);
    ensure_node(b->node1);
  }

  // Build adjacency to orient edges away from inlet via BFS
  const std::size_t n_rnodes = static_cast<std::size_t>(net.num_nodes());
  std::vector<std::vector<std::pair<Index, std::size_t>>> adj(n_rnodes);
  for (std::size_t i = 0; i < runner_beams.size(); ++i) {
    const Index u = mesh_to_runner[static_cast<std::size_t>(runner_beams[i]->node0)];
    const Index v = mesh_to_runner[static_cast<std::size_t>(runner_beams[i]->node1)];
    adj[static_cast<std::size_t>(u)].push_back({v, i});
    adj[static_cast<std::size_t>(v)].push_back({u, i});
  }

  std::vector<int> depth(n_rnodes, -1);
  std::queue<Index> q;
  depth[static_cast<std::size_t>(inlet_rnode)] = 0;
  q.push(inlet_rnode);
  while (!q.empty()) {
    const Index u = q.front();
    q.pop();
    for (const auto& [v, bidx] : adj[static_cast<std::size_t>(u)]) {
      (void)bidx;
      if (depth[static_cast<std::size_t>(v)] < 0) {
        depth[static_cast<std::size_t>(v)] = depth[static_cast<std::size_t>(u)] + 1;
        q.push(v);
      }
    }
  }

  for (std::size_t i = 0; i < runner_beams.size(); ++i) {
    Index u = mesh_to_runner[static_cast<std::size_t>(runner_beams[i]->node0)];
    Index v = mesh_to_runner[static_cast<std::size_t>(runner_beams[i]->node1)];
    if (depth[static_cast<std::size_t>(u)] > depth[static_cast<std::size_t>(v)]) {
      std::swap(u, v);
    }
    SegmentRole role = SegmentRole::PrimaryRunner;
    if (u == inlet_rnode) {
      role = SegmentRole::Sprue;
    } else if (net.nodes()[static_cast<std::size_t>(v)].type == NodeType::Gate) {
      role = SegmentRole::PinGate;
    }
    net.add_segment(u, v,
                    CrossSectionSpec::make_circular(runner_beams[i]->radius),
                    RunnerThermalMode::ColdRunner,
                    wall_temp_K,
                    role,
                    num_axial_cvs,
                    num_radial_shells);
  }

  net.validate();
  return net;
}

void RunnerNetwork::validate() const {
  if (nodes_.empty()) {
    throw std::invalid_argument("RunnerNetwork: no nodes defined");
  }
  if (segments_.empty()) {
    throw std::invalid_argument("RunnerNetwork: no segments defined");
  }
  int inlet_count = 0;
  for (const auto& n : nodes_) {
    if (n.type == NodeType::Inlet) ++inlet_count;
  }
  if (inlet_count != 1 || inlet_node_id_ < 0) {
    throw std::invalid_argument("RunnerNetwork: exactly one Inlet node is required");
  }
  if (gate_node_ids_.empty()) {
    throw std::invalid_argument("RunnerNetwork: at least one Gate node is required");
  }

  const Index nn = num_nodes();
  for (const auto& s : segments_) {
    if (s.node_start < 0 || s.node_start >= nn || s.node_end < 0 || s.node_end >= nn) {
      throw std::invalid_argument("RunnerNetwork: segment endpoint index out of range");
    }
    if (s.node_start == s.node_end) {
      throw std::invalid_argument("RunnerNetwork: self-loop segment not allowed");
    }
    if (segment_length(s.id) <= 0.0) {
      throw std::invalid_argument("RunnerNetwork: segment length must be positive");
    }
    if (s.num_axial_cvs < 1) {
      throw std::invalid_argument("RunnerNetwork: num_axial_cvs must be >= 1");
    }
    if (s.num_radial_shells < 4) {
      throw std::invalid_argument("RunnerNetwork: num_radial_shells must be >= 4");
    }
    switch (s.section.type) {
      case CrossSectionType::Circular:
        if (s.section.radius <= 0.0) {
          throw std::invalid_argument("RunnerNetwork: circular radius must be positive");
        }
        break;
      case CrossSectionType::Trapezoidal:
        if (s.section.trap_width_top <= 0.0 || s.section.trap_width_bottom <= 0.0 ||
            s.section.trap_height <= 0.0) {
          throw std::invalid_argument("RunnerNetwork: trapezoidal dimensions must be positive");
        }
        break;
      case CrossSectionType::Annular:
        if (s.section.inner_radius <= 0.0 || s.section.radius <= s.section.inner_radius) {
          throw std::invalid_argument("RunnerNetwork: annular requires 0 < inner_radius < radius");
        }
        break;
    }
  }
}

// ============================================================================
// RunnerNetworkSolver
// ============================================================================

RunnerNetworkSolver::RunnerNetworkSolver(RunnerNetwork network,
                                         openmold::materials::PolymerMaterial material,
                                         RunnerSolverConfig config)
    : network_(std::move(network)),
      material_(material),
      config_(config),
      inlet_melt_temp_(material.T_melt_ref) {
  network_.validate();
  initialize_discretization(material_.T_melt_ref, 0.0);
}

void RunnerNetworkSolver::initialize_discretization(Real init_T, Real init_p) {
  const std::size_t nn = static_cast<std::size_t>(network_.num_nodes());
  const std::size_t ns_total = static_cast<std::size_t>(network_.num_segments());
  const std::size_t ng = static_cast<std::size_t>(network_.num_gates());

  nodal_p_.assign(nn, init_p);
  nodal_T_.assign(nn, init_T);
  seg_Q_.assign(ns_total, 0.0);
  seg_mdot_.assign(ns_total, 0.0);
  seg_conductance_.assign(ns_total, 0.0);
  gate_freeze_times_.assign(ng, -1.0);
  current_time_ = 0.0;
  pressure_limited_ = false;

  // Map each gate node to its feeding segment
  gate_terminal_seg_.assign(ng, -1);
  for (std::size_t g = 0; g < ng; ++g) {
    const Index gnode = network_.gate_node_ids()[g];
    for (const auto& s : network_.segments()) {
      if (s.node_end == gnode || s.node_start == gnode) {
        gate_terminal_seg_[g] = s.id;
        break;
      }
    }
  }

  seg_state_.resize(ns_total);
  for (std::size_t e = 0; e < ns_total; ++e) {
    const auto& spec = network_.segments()[e];
    auto& st = seg_state_[e];
    st.length = network_.segment_length(static_cast<Index>(e));
    st.ns = spec.num_axial_cvs;
    st.nr = spec.num_radial_shells;
    st.total_viscous_power = 0.0;
    st.total_wall_heat_loss = 0.0;

    st.cvs.resize(static_cast<std::size_t>(st.ns));
    st.T_old.resize(static_cast<std::size_t>(st.ns));
    st.p_old.assign(static_cast<std::size_t>(st.ns), init_p);

    const Real dz = st.length / static_cast<Real>(st.ns);
    const bool is_annular = (spec.section.type == CrossSectionType::Annular);

    for (int i = 0; i < st.ns; ++i) {
      auto& cv = st.cvs[static_cast<std::size_t>(i)];
      const Real xi = (static_cast<Real>(i) + 0.5) / static_cast<Real>(st.ns);
      cv.z_center = (static_cast<Real>(i) + 0.5) * dz;
      cv.dz = dz;
      cv.radius = spec.section.effective_radius(xi);
      cv.inner_radius = is_annular ? spec.section.inner_radius : 0.0;
      cv.area = spec.section.area(xi);
      cv.pressure = init_p;
      cv.dp_dz = 0.0;
      cv.bulk_temp = init_T;
      cv.centerline_temp = init_T;
      cv.max_temp = init_T;
      cv.centerline_velocity = 0.0;
      cv.mean_velocity = 0.0;
      cv.wall_shear_rate = 0.0;
      cv.wall_shear_stress = 0.0;
      cv.frozen_fraction = 0.0;
      cv.frozen_thickness_fraction = 0.0;

      // Build wall-clustered concentric radial shells (Chebyshev-Lobatto / half-sine clustering)
      cv.r_faces.resize(static_cast<std::size_t>(st.nr + 1));
      cv.r_centers.resize(static_cast<std::size_t>(st.nr));
      if (is_annular) {
        const Real Ri = cv.inner_radius;
        const Real Ro = cv.radius;
        for (int j = 0; j <= st.nr; ++j) {
          const Real theta = kPi * static_cast<Real>(j) / static_cast<Real>(st.nr);
          cv.r_faces[static_cast<std::size_t>(j)] = Ri + 0.5 * (Ro - Ri) * (1.0 - std::cos(theta));
        }
        cv.r_faces.front() = Ri;
        cv.r_faces.back() = Ro;
      } else {
        const Real R = cv.radius;
        for (int j = 0; j <= st.nr; ++j) {
          const Real theta = 0.5 * kPi * static_cast<Real>(j) / static_cast<Real>(st.nr);
          cv.r_faces[static_cast<std::size_t>(j)] = R * std::sin(theta);
        }
        cv.r_faces.front() = 0.0;
        cv.r_faces.back() = R;
      }

      for (int j = 0; j < st.nr; ++j) {
        cv.r_centers[static_cast<std::size_t>(j)] =
            0.5 * (cv.r_faces[static_cast<std::size_t>(j)] +
                   cv.r_faces[static_cast<std::size_t>(j + 1)]);
      }

      cv.T.assign(static_cast<std::size_t>(st.nr), init_T);
      cv.u.assign(static_cast<std::size_t>(st.nr), 0.0);
      cv.shear_rate.assign(static_cast<std::size_t>(st.nr), 0.0);
      cv.viscosity.assign(static_cast<std::size_t>(st.nr),
                          material_.viscosity(1.0, init_T, init_p));
      cv.viscous_heating.assign(static_cast<std::size_t>(st.nr), 0.0);
      st.T_old[static_cast<std::size_t>(i)] = cv.T;
    }
  }

  build_result(false, 0, 0, 0.0);
}

void RunnerNetworkSolver::reset(Real initial_melt_temp_K, Real initial_pressure_Pa) {
  const Real T0 = (initial_melt_temp_K > 0.0) ? initial_melt_temp_K : inlet_melt_temp_;
  initialize_discretization(T0, initial_pressure_Pa);
}

void RunnerNetworkSolver::set_material(const openmold::materials::PolymerMaterial& material) {
  material_ = material;
}

void RunnerNetworkSolver::set_config(const RunnerSolverConfig& config) {
  config_ = config;
}

void RunnerNetworkSolver::set_inlet_flow_rate(Real volumetric_flow_rate_m3s, Real melt_temp_K) {
  inlet_mode_ = InletControlMode::VolumetricFlowRate;
  inlet_vol_flow_ = std::max(volumetric_flow_rate_m3s, 0.0);
  inlet_melt_temp_ = melt_temp_K;
}

void RunnerNetworkSolver::set_inlet_mass_flow_rate(Real mass_flow_rate_kgs, Real melt_temp_K) {
  inlet_mode_ = InletControlMode::MassFlowRate;
  inlet_mass_flow_ = std::max(mass_flow_rate_kgs, 0.0);
  inlet_melt_temp_ = melt_temp_K;
}

void RunnerNetworkSolver::set_inlet_pressure(Real inlet_pressure_Pa, Real melt_temp_K) {
  inlet_mode_ = InletControlMode::Pressure;
  inlet_pressure_bc_ = inlet_pressure_Pa;
  inlet_melt_temp_ = melt_temp_K;
}

void RunnerNetworkSolver::set_gate_pressure(Index gate_idx, Real pressure_Pa) {
  const Index gnode = network_.gate_node_ids().at(static_cast<std::size_t>(gate_idx));
  network_.nodes()[static_cast<std::size_t>(gnode)].boundary_pressure = pressure_Pa;
}

void RunnerNetworkSolver::set_gate_pressures(const std::vector<Real>& gate_pressures_Pa) {
  if (gate_pressures_Pa.size() != network_.gate_node_ids().size()) {
    throw std::invalid_argument("set_gate_pressures: size mismatch with number of gates");
  }
  for (std::size_t g = 0; g < gate_pressures_Pa.size(); ++g) {
    set_gate_pressure(static_cast<Index>(g), gate_pressures_Pa[g]);
  }
}

void RunnerNetworkSolver::set_gate_valve_state(Index gate_idx, bool open) {
  const Index gnode = network_.gate_node_ids().at(static_cast<std::size_t>(gate_idx));
  network_.nodes()[static_cast<std::size_t>(gnode)].valve_open = open;
}

void RunnerNetworkSolver::set_segment_wall_temp(Index segment_id, Real wall_temp_K) {
  network_.segments().at(static_cast<std::size_t>(segment_id)).wall_temp_K = wall_temp_K;
}

void RunnerNetworkSolver::apply_cavity_feedback(
    const std::vector<GateCouplingState>& cavity_feedback) {
  for (const auto& fb : cavity_feedback) {
    Index g_idx = -1;
    if (fb.gate_index >= 0 && fb.gate_index < network_.num_gates()) {
      g_idx = fb.gate_index;
    } else if (fb.patch_id >= 0) {
      for (Index g = 0; g < network_.num_gates(); ++g) {
        const Index gnode = network_.gate_node_ids()[static_cast<std::size_t>(g)];
        if (network_.nodes()[static_cast<std::size_t>(gnode)].patch_id == fb.patch_id) {
          g_idx = g;
          break;
        }
      }
    }
    if (g_idx >= 0) {
      set_gate_pressure(g_idx, fb.gate_pressure);
      set_gate_valve_state(g_idx, fb.valve_open);
    }
  }
}

GateCouplingState RunnerNetworkSolver::gate_state(Index gate_idx) const {
  return last_result_.gates.at(static_cast<std::size_t>(gate_idx));
}

// ============================================================================
// Exact Local Constitutive Inversion: tau = eta(gamma_dot, T, p) * gamma_dot
// ============================================================================

void RunnerNetworkSolver::solve_local_shear_rate(Real tau,
                                                 Real T,
                                                 Real p,
                                                 Real& out_gamma_dot,
                                                 Real& out_eta,
                                                 Real& out_dtau_dgd) const {
  const Real tau_abs = std::max(tau, 0.0);

  if (material_.use_power_law) {
    const Real K = std::max(material_.pl_K, 1e-9);
    const Real n = material_.pl_n;
    const Real eta_max = material_.cross_wlf.eta_max;
    const Real eta_min = 1e-9;

    if (std::abs(n - 1.0) < 1e-14) {
      out_eta = std::max(K, eta_min);
      out_gamma_dot = tau_abs / out_eta;
      out_dtau_dgd = out_eta;
      return;
    }
    if (tau_abs <= 1e-30) {
      out_gamma_dot = 0.0;
      out_eta = material_.viscosity(0.0, T, p);
      out_dtau_dgd = out_eta;
      return;
    }

    // Power-law analytical inverse: gamma_dot = (tau / K)^(1/n), respecting eta_max / eta_min caps
    Real gd = std::pow(tau_abs / K, 1.0 / n);
    Real eta_raw = K * std::pow(std::max(gd, 1e-12), n - 1.0);
    if (eta_raw >= eta_max) {
      out_eta = eta_max;
      out_gamma_dot = tau_abs / eta_max;
      out_dtau_dgd = eta_max;
    } else if (eta_raw <= eta_min) {
      out_eta = eta_min;
      out_gamma_dot = tau_abs / eta_min;
      out_dtau_dgd = eta_min;
    } else {
      out_gamma_dot = gd;
      out_eta = eta_raw;
      out_dtau_dgd = n * eta_raw;
    }
    return;
  }

  // Zero-shear viscosity from PolymerMaterial
  const Real eta0 = material_.viscosity(0.0, T, p);
  if (tau_abs <= 1e-30) {
    out_gamma_dot = 0.0;
    out_eta = eta0;
    out_dtau_dgd = eta0;
    return;
  }

  if (!material_.use_castro_macosko) {
    // Cross-WLF thermoplastic constitutive model with C1-smooth 2 K solidification transition
    // into eta_max as T -> T_no_flow+ (100% identical to opms.hpp outside [T_nf, T_nf + 2 K],
    // eliminating step-discontinuity chattering in coupled non-isothermal iterations).
    const Real eta_max = material_.cross_wlf.eta_max;
    const Real T_nf = material_.cross_wlf.T_no_flow;
    constexpr Real kFreezeBandK = 2.0;

    if (T <= T_nf || eta0 >= eta_max * (1.0 - 1e-12)) {
      out_eta = eta_max;
      out_gamma_dot = tau_abs / eta_max;
      out_dtau_dgd = eta_max;
      return;
    }

    Real w_melt = 1.0;
    if (T < T_nf + kFreezeBandK) {
      const Real xi_f = clamp_real((T - T_nf) / kFreezeBandK, 0.0, 1.0);
      w_melt = xi_f * xi_f * (3.0 - 2.0 * xi_f);  // C1 Hermite smoothstep in [0, 1]
    }

    const Real n = clamp_real(material_.cross_wlf.n, 1e-3, 1.0);
    const Real tau_star = material_.cross_wlf.tau_star;
    if (tau_star <= 0.0 || std::abs(n - 1.0) < 1e-14 || w_melt <= 1e-12) {
      const Real eta_eff = std::exp(w_melt * std::log(eta0) + (1.0 - w_melt) * std::log(eta_max));
      out_eta = clamp_real(eta_eff, 1e-9, eta_max);
      out_gamma_dot = tau_abs / out_eta;
      out_dtau_dgd = out_eta;
      return;
    }

    // Dimensionless equation in y = ln(x), where x = eta0 * gd / tau_star:
    //   eta_eff(gd) = eta_max^(1-w) * (eta0 / (1 + x^(1-n)))^w
    //   tau = eta_eff * gd  <=>  h(y) = y - w * ln(1 + exp((1-n)*y)) - ln(s_eff) = 0
    //   s_eff = (tau / tau_star) * (eta0 / eta_max)^(1 - w)
    //   h'(y) = 1 - w * (1-n) * exp((1-n)*y) / (1 + exp((1-n)*y)) in [n, 1] globally!
    const Real ln_s_eff =
        std::log(tau_abs / tau_star) + (1.0 - w_melt) * std::log(eta0 / eta_max);
    const Real one_minus_n = 1.0 - n;
    const Real n_eff = 1.0 - w_melt * one_minus_n;  // asymptotic high-shear slope in [n, 1]

    Real y = 0.0;
    if (ln_s_eff < 0.0) {
      const Real s_e = std::exp(ln_s_eff);
      y = std::log(s_e + std::pow(s_e, 1.0 / n_eff));
    } else {
      y = ln_s_eff / n_eff + std::log1p(std::exp(clamp_real(ln_s_eff * (1.0 - 1.0 / n_eff), -80.0, 80.0)));
    }

    for (int iter = 0; iter < 15; ++iter) {
      const Real a = one_minus_n * y;
      Real log_denom = 0.0;
      Real frac = 0.0;
      if (a > 35.0) {
        log_denom = a + std::log1p(std::exp(-a));
        frac = 1.0 / (1.0 + std::exp(-a));
      } else {
        const Real ea = std::exp(clamp_real(a, -80.0, 35.0));
        log_denom = std::log1p(ea);
        frac = ea / (1.0 + ea);
      }
      const Real h = y - w_melt * log_denom - ln_s_eff;
      const Real hp = 1.0 - w_melt * one_minus_n * frac;  // strictly in [n, 1]
      const Real dy = h / hp;
      y -= dy;
      if (std::abs(dy) < 1e-13) break;
    }

    const Real x = std::exp(clamp_real(y, -200.0, 200.0));
    const Real gd = (tau_star * x) / eta0;
    Real eta = material_.viscosity(gd, T, p);
    if (w_melt < 1.0) {
      eta = std::exp(w_melt * std::log(std::max(eta, 1e-9)) + (1.0 - w_melt) * std::log(eta_max));
    }

    if (eta >= eta_max * (1.0 - 1e-12)) {
      out_eta = eta_max;
      out_gamma_dot = tau_abs / eta_max;
      out_dtau_dgd = eta_max;
    } else if (eta <= 1.000001e-9) {
      out_eta = 1e-9;
      out_gamma_dot = tau_abs / 1e-9;
      out_dtau_dgd = 1e-9;
    } else {
      const Real a = one_minus_n * y;
      const Real frac = (a > 35.0) ? (1.0 / (1.0 + std::exp(-a)))
                                   : (std::exp(clamp_real(a, -80.0, 35.0)) /
                                      (1.0 + std::exp(clamp_real(a, -80.0, 35.0))));
      const Real hp = 1.0 - w_melt * one_minus_n * frac;
      out_gamma_dot = gd;
      out_eta = eta;
      out_dtau_dgd = eta * hp;
    }
    return;
  }

  // Generic safeguarded log-Newton for Castro-Macosko (or any monotonic viscosity law)
  const Real eta_max = material_.castro_macosko.eta_max;
  if (eta0 >= eta_max * (1.0 - 1e-12)) {
    out_eta = eta_max;
    out_gamma_dot = tau_abs / eta_max;
    out_dtau_dgd = eta_max;
    return;
  }

  Real gd = tau_abs / eta0;
  Real lo = 0.0;
  Real hi = std::max(gd * 10.0, 1.0);
  while (material_.viscosity(hi, T, p) * hi < tau_abs && hi < 1e12) {
    lo = hi;
    hi *= 10.0;
  }
  for (int it = 0; it < 40; ++it) {
    const Real mid = 0.5 * (lo + hi);
    const Real f = material_.viscosity(mid, T, p) * mid - tau_abs;
    if (std::abs(f) <= 1e-12 * tau_abs || (hi - lo) <= 1e-12 * std::max(mid, 1e-12)) {
      gd = mid;
      break;
    }
    if (f < 0.0) {
      lo = mid;
    } else {
      hi = mid;
    }
    gd = mid;
  }
  out_gamma_dot = gd;
  out_eta = material_.viscosity(gd, T, p);
  const Real dgd = std::max(gd * 1e-5, 1e-8);
  const Real tau_p = material_.viscosity(gd + dgd, T, p) * (gd + dgd);
  const Real tau_m = material_.viscosity(std::max(gd - dgd, 0.0), T, p) * std::max(gd - dgd, 0.0);
  out_dtau_dgd = std::max((tau_p - tau_m) / (gd + dgd - std::max(gd - dgd, 0.0)), 1e-9);
}

// ============================================================================
// Axial CV Forward Flow Evaluation (Circular, Trapezoidal, Annular)
// ============================================================================

RunnerNetworkSolver::CVFlowEval RunnerNetworkSolver::eval_cv_flow(Index seg_idx,
                                                                  int cv_idx,
                                                                  Real G,
                                                                  bool populate_fields) {
  const auto& spec = network_.segments()[static_cast<std::size_t>(seg_idx)];
  auto& st = seg_state_[static_cast<std::size_t>(seg_idx)];
  auto& cv = st.cvs[static_cast<std::size_t>(cv_idx)];

  const int nr = st.nr;
  const Real G_pos = std::max(G, 0.0);
  const Real xi = (static_cast<Real>(cv_idx) + 0.5) / static_cast<Real>(st.ns);
  const Real f_A = spec.section.area_scale(xi);
  const Real p_loc = std::max(cv.pressure, 0.0);

  CVFlowEval res{};

  if (spec.section.type != CrossSectionType::Annular) {
    // ------------------------------------------------------------------------
    // Circular & Trapezoidal-equivalent radial-shell integration (2-pt Gauss)
    // ------------------------------------------------------------------------
    Real gd_q0_stack[64];
    Real gd_q1_stack[64];
    std::vector<Real> gd_q0_heap;
    std::vector<Real> gd_q1_heap;
    Real* gd_q0 = gd_q0_stack;
    Real* gd_q1 = gd_q1_stack;
    if (populate_fields && nr > 64) {
      gd_q0_heap.resize(static_cast<std::size_t>(nr), 0.0);
      gd_q1_heap.resize(static_cast<std::size_t>(nr), 0.0);
      gd_q0 = gd_q0_heap.data();
      gd_q1 = gd_q1_heap.data();
    }

    Real Q_circ = 0.0;
    Real dQ_dG_circ = 0.0;

    for (int j = 0; j < nr; ++j) {
      const Real r_a = cv.r_faces[static_cast<std::size_t>(j)];
      const Real r_b = cv.r_faces[static_cast<std::size_t>(j + 1)];
      const Real m = 0.5 * (r_a + r_b);
      const Real h = 0.5 * (r_b - r_a);
      const Real r0 = m - h * kGaussPt;
      const Real r1 = m + h * kGaussPt;
      const Real T_j = cv.T[static_cast<std::size_t>(j)];

      Real gd0 = 0.0, eta0 = 1.0, dtau0 = 1.0;
      Real gd1 = 0.0, eta1 = 1.0, dtau1 = 1.0;
      const Real tau0 = 0.5 * G_pos * r0;
      const Real tau1 = 0.5 * G_pos * r1;
      solve_local_shear_rate(tau0, T_j, p_loc, gd0, eta0, dtau0);
      solve_local_shear_rate(tau1, T_j, p_loc, gd1, eta1, dtau1);

      // Exact integration-by-parts flow rate: Q = pi * int_0^R r^2 * gamma_dot(r) dr
      Q_circ += kPi * h * (r0 * r0 * gd0 + r1 * r1 * gd1);
      // Exact tangent derivative: d(gd)/dG = (r/2) / (dtau/dgd)
      dQ_dG_circ += 0.5 * kPi * h * (r0 * r0 * r0 / dtau0 + r1 * r1 * r1 / dtau1);

      if (populate_fields) {
        gd_q0[j] = gd0;
        gd_q1[j] = gd1;
        const Real A_j = kPi * (r_b * r_b - r_a * r_a);
        const Real inv_A = (A_j > 0.0) ? (1.0 / A_j) : 0.0;
        // Area-averaged shear rate, viscosity, and exact viscous dissipation eta * gamma_dot^2
        cv.shear_rate[static_cast<std::size_t>(j)] =
            2.0 * kPi * h * (r0 * gd0 + r1 * gd1) * inv_A;
        cv.viscosity[static_cast<std::size_t>(j)] =
            2.0 * kPi * h * (r0 * eta0 + r1 * eta1) * inv_A;
        cv.viscous_heating[static_cast<std::size_t>(j)] =
            2.0 * kPi * h * (r0 * tau0 * gd0 + r1 * tau1 * gd1) * inv_A;
      }
    }

    res.Q = f_A * Q_circ;
    res.dQ_dG = f_A * dQ_dG_circ;

    if (populate_fields) {
      // Integrate velocity inward from u(R) = 0 with exact quadratic-in-shell profile
      Real u_outer = 0.0;
      for (int j = nr - 1; j >= 0; --j) {
        const Real r_a = cv.r_faces[static_cast<std::size_t>(j)];
        const Real r_b = cv.r_faces[static_cast<std::size_t>(j + 1)];
        const Real m = 0.5 * (r_a + r_b);
        const Real h = 0.5 * (r_b - r_a);
        const Real r0 = m - h * kGaussPt;
        const Real r1 = m + h * kGaussPt;

        const Real g0 = gd_q0[j];
        const Real g1 = gd_q1[j];
        const Real c0 = 0.5 * (g0 + g1);
        const Real c1 = 0.5 * (g1 - g0) / kGaussPt;

        // Exact u at Gauss points for linear-in-shell gamma_dot
        const Real u_q0 = u_outer + h * (c0 * (1.0 + kGaussPt) + c1 / 3.0);
        const Real u_q1 = u_outer + h * (c0 * (1.0 - kGaussPt) + c1 / 3.0);
        const Real A_j = kPi * (r_b * r_b - r_a * r_a);
        cv.u[static_cast<std::size_t>(j)] =
            (A_j > 0.0) ? (2.0 * kPi * h * (r0 * u_q0 + r1 * u_q1) / A_j) : u_outer;

        u_outer += h * (g0 + g1);
      }

      cv.centerline_velocity = u_outer;
      cv.mean_velocity = (cv.area > 0.0) ? (res.Q / cv.area) : 0.0;

      // Exact wall shear stress & wall shear rate at r = R
      const Real tau_w = 0.5 * G_pos * cv.radius;
      Real gd_w = 0.0, eta_w = 1.0, dtau_w = 1.0;
      solve_local_shear_rate(tau_w, cv.T.back(), p_loc, gd_w, eta_w, dtau_w);
      cv.wall_shear_stress = tau_w;
      cv.wall_shear_rate = gd_w;
    }

    return res;
  }

  // --------------------------------------------------------------------------
  // Annular cross-section: r in [R_i, R_o], zero-shear radius r0 in (R_i, R_o)
  // --------------------------------------------------------------------------
  const Real Ri = cv.inner_radius;
  const Real Ro = cv.radius;

  auto eval_annular_for_r0 = [&](Real G_eval, Real r0_val,
                                 Real& out_u_in, Real& out_u_out,
                                 Real& out_Q_ann) {
    out_u_in = 0.0;
    out_u_out = 0.0;
    out_Q_ann = 0.0;
    const Real r0_sq = r0_val * r0_val;

    auto integrate_sub = [&](Real a, Real b, Real T_j, bool is_inner_side) {
      if (b <= a) return;
      const Real m = 0.5 * (a + b);
      const Real h = 0.5 * (b - a);
      const Real rq0 = m - h * kGaussPt;
      const Real rq1 = m + h * kGaussPt;
      const Real tau0 = 0.5 * G_eval * std::abs(rq0 - r0_sq / rq0);
      const Real tau1 = 0.5 * G_eval * std::abs(rq1 - r0_sq / rq1);
      Real gd0 = 0.0, eta0 = 1.0, dt0 = 1.0;
      Real gd1 = 0.0, eta1 = 1.0, dt1 = 1.0;
      solve_local_shear_rate(tau0, T_j, p_loc, gd0, eta0, dt0);
      solve_local_shear_rate(tau1, T_j, p_loc, gd1, eta1, dt1);

      const Real du = h * (gd0 + gd1);
      if (is_inner_side) {
        out_u_in += du;
      } else {
        out_u_out += du;
      }
      out_Q_ann += kPi * h * (std::abs(rq0 * rq0 - r0_sq) * gd0 +
                              std::abs(rq1 * rq1 - r0_sq) * gd1);
    };

    for (int j = 0; j < nr; ++j) {
      const Real r_a = cv.r_faces[static_cast<std::size_t>(j)];
      const Real r_b = cv.r_faces[static_cast<std::size_t>(j + 1)];
      const Real T_j = cv.T[static_cast<std::size_t>(j)];
      if (r_b <= r0_val) {
        integrate_sub(r_a, r_b, T_j, true);
      } else if (r_a >= r0_val) {
        integrate_sub(r_a, r_b, T_j, false);
      } else {
        integrate_sub(r_a, r0_val, T_j, true);
        integrate_sub(r0_val, r_b, T_j, false);
      }
    }
  };

  auto solve_annular_Q = [&](Real G_eval, Real& out_r0, Real& out_umax) -> Real {
    // Exact Newtonian zero-shear radius as initial bracket midpoint
    Real r0_lo = Ri + 1e-9 * (Ro - Ri);
    Real r0_hi = Ro - 1e-9 * (Ro - Ri);
    Real r0_mid = std::sqrt((Ro * Ro - Ri * Ri) / (2.0 * std::log(Ro / Ri)));
    r0_mid = clamp_real(r0_mid, r0_lo, r0_hi);

    Real u_in = 0.0, u_out = 0.0, Q_ann = 0.0;
    if (G_eval <= 1e-30) {
      out_r0 = r0_mid;
      out_umax = 0.0;
      return 0.0;
    }

    // Check initial Newtonian guess first (instant for isothermal Newtonian!)
    eval_annular_for_r0(G_eval, r0_mid, u_in, u_out, Q_ann);
    Real f_mid = u_in - u_out;
    Real u_scale = std::max(u_in + u_out, 1e-30);
    if (std::abs(f_mid) <= 1e-12 * u_scale) {
      out_r0 = r0_mid;
      out_umax = 0.5 * (u_in + u_out);
      return Q_ann;
    }

    Real f_lo = 0.0, f_hi = 0.0;
    if (f_mid < 0.0) {
      r0_lo = r0_mid;
      f_lo = f_mid;
      eval_annular_for_r0(G_eval, r0_hi, u_in, u_out, Q_ann);
      f_hi = u_in - u_out;
    } else {
      r0_hi = r0_mid;
      f_hi = f_mid;
      eval_annular_for_r0(G_eval, r0_lo, u_in, u_out, Q_ann);
      f_lo = u_in - u_out;
    }

    // Illinois-modified secant/bisection (monotone f(r0), guaranteed fast convergence)
    for (int it = 0; it < 45; ++it) {
      Real r_try = 0.5 * (r0_lo + r0_hi);
      if (f_hi > f_lo && (it % 3 != 2)) {
        const Real sec = r0_lo - f_lo * (r0_hi - r0_lo) / (f_hi - f_lo);
        const Real margin = 0.05 * (r0_hi - r0_lo);
        if (sec > r0_lo + margin && sec < r0_hi - margin) {
          r_try = sec;
        }
      }
      eval_annular_for_r0(G_eval, r_try, u_in, u_out, Q_ann);
      f_mid = u_in - u_out;
      u_scale = std::max(u_in + u_out, 1e-30);
      if (std::abs(f_mid) <= 1e-11 * u_scale || (r0_hi - r0_lo) <= 1e-11 * (Ro - Ri)) {
        r0_mid = r_try;
        break;
      }
      if (f_mid < 0.0) {
        r0_lo = r_try;
        f_lo = f_mid;
      } else {
        r0_hi = r_try;
        f_hi = f_mid;
      }
      r0_mid = r_try;
    }

    out_r0 = r0_mid;
    out_umax = 0.5 * (u_in + u_out);
    return Q_ann;
  };

  Real r0_sol = std::sqrt((Ro * Ro - Ri * Ri) / (2.0 * std::log(Ro / Ri)));
  Real u_max = 0.0;

  if (G_pos <= 1e-24) {
    // Zero-gradient limit: evaluate linear conductance at tiny probe gradient
    const Real G_probe = 1.0;  // 1 Pa/m
    Real r0_p = r0_sol, umax_p = 0.0;
    const Real Q_probe = solve_annular_Q(G_probe, r0_p, umax_p);
    res.Q = 0.0;
    res.dQ_dG = Q_probe / G_probe;
    res.r0 = r0_p;
  } else {
    res.Q = solve_annular_Q(G_pos, r0_sol, u_max);
    res.r0 = r0_sol;
    const Real dG = std::max(G_pos * 1e-5, 1e-6);
    Real r0_p = r0_sol, umax_p = 0.0;
    const Real Q_p = solve_annular_Q(G_pos + dG, r0_p, umax_p);
    res.dQ_dG = std::max((Q_p - res.Q) / dG, 1e-30);
  }

  if (populate_fields) {
    const Real r0_sq = r0_sol * r0_sol;

    // Populate shell shear rates, viscosities, viscous heating, and velocities
    std::vector<Real> u_edge_in(static_cast<std::size_t>(nr + 1), 0.0);
    std::vector<Real> u_edge_out(static_cast<std::size_t>(nr + 1), 0.0);

    // Forward pass from R_i to r0, backward pass from R_o to r0
    Real u_acc = 0.0;
    for (int j = 0; j < nr; ++j) {
      const Real r_a = cv.r_faces[static_cast<std::size_t>(j)];
      const Real r_b = cv.r_faces[static_cast<std::size_t>(j + 1)];
      const Real T_j = cv.T[static_cast<std::size_t>(j)];
      u_edge_in[static_cast<std::size_t>(j)] = u_acc;
      if (r_b <= r0_sol) {
        const Real m = 0.5 * (r_a + r_b);
        const Real h = 0.5 * (r_b - r_a);
        const Real rq0 = m - h * kGaussPt;
        const Real rq1 = m + h * kGaussPt;
        Real gd0 = 0.0, e0 = 1.0, dt0 = 1.0, gd1 = 0.0, e1 = 1.0, dt1 = 1.0;
        solve_local_shear_rate(0.5 * G_pos * std::abs(rq0 - r0_sq / rq0), T_j, p_loc, gd0, e0, dt0);
        solve_local_shear_rate(0.5 * G_pos * std::abs(rq1 - r0_sq / rq1), T_j, p_loc, gd1, e1, dt1);
        u_acc += h * (gd0 + gd1);
      }
      u_edge_in[static_cast<std::size_t>(j + 1)] = u_acc;
    }

    u_acc = 0.0;
    for (int j = nr - 1; j >= 0; --j) {
      const Real r_a = cv.r_faces[static_cast<std::size_t>(j)];
      const Real r_b = cv.r_faces[static_cast<std::size_t>(j + 1)];
      const Real T_j = cv.T[static_cast<std::size_t>(j)];
      u_edge_out[static_cast<std::size_t>(j + 1)] = u_acc;
      if (r_a >= r0_sol) {
        const Real m = 0.5 * (r_a + r_b);
        const Real h = 0.5 * (r_b - r_a);
        const Real rq0 = m - h * kGaussPt;
        const Real rq1 = m + h * kGaussPt;
        Real gd0 = 0.0, e0 = 1.0, dt0 = 1.0, gd1 = 0.0, e1 = 1.0, dt1 = 1.0;
        solve_local_shear_rate(0.5 * G_pos * std::abs(rq0 - r0_sq / rq0), T_j, p_loc, gd0, e0, dt0);
        solve_local_shear_rate(0.5 * G_pos * std::abs(rq1 - r0_sq / rq1), T_j, p_loc, gd1, e1, dt1);
        u_acc += h * (gd0 + gd1);
      }
      u_edge_out[static_cast<std::size_t>(j)] = u_acc;
    }

    for (int j = 0; j < nr; ++j) {
      const Real r_a = cv.r_faces[static_cast<std::size_t>(j)];
      const Real r_b = cv.r_faces[static_cast<std::size_t>(j + 1)];
      const Real A_j = kPi * (r_b * r_b - r_a * r_a);
      const Real inv_A = (A_j > 0.0) ? (1.0 / A_j) : 0.0;
      const Real T_j = cv.T[static_cast<std::size_t>(j)];

      Real gd_int = 0.0, eta_int = 0.0, diss_int = 0.0, u_int = 0.0;
      auto accum_sub = [&](Real a, Real b, Real u_start, bool integrate_from_left) {
        if (b <= a) return;
        const Real m = 0.5 * (a + b);
        const Real h = 0.5 * (b - a);
        const Real rq0 = m - h * kGaussPt;
        const Real rq1 = m + h * kGaussPt;
        const Real tau0 = 0.5 * G_pos * std::abs(rq0 - r0_sq / rq0);
        const Real tau1 = 0.5 * G_pos * std::abs(rq1 - r0_sq / rq1);
        Real gd0 = 0.0, e0 = 1.0, dt0 = 1.0, gd1 = 0.0, e1 = 1.0, dt1 = 1.0;
        solve_local_shear_rate(tau0, T_j, p_loc, gd0, e0, dt0);
        solve_local_shear_rate(tau1, T_j, p_loc, gd1, e1, dt1);

        gd_int += 2.0 * kPi * h * (rq0 * gd0 + rq1 * gd1);
        eta_int += 2.0 * kPi * h * (rq0 * e0 + rq1 * e1);
        diss_int += 2.0 * kPi * h * (rq0 * tau0 * gd0 + rq1 * tau1 * gd1);

        const Real c0 = 0.5 * (gd0 + gd1);
        const Real c1 = 0.5 * (gd1 - gd0) / kGaussPt;
        Real uq0 = 0.0, uq1 = 0.0;
        if (integrate_from_left) {
          uq0 = u_start + h * (c0 * (1.0 - kGaussPt) - c1 / 3.0);
          uq1 = u_start + h * (c0 * (1.0 + kGaussPt) - c1 / 3.0);
        } else {
          uq0 = u_start + h * (c0 * (1.0 + kGaussPt) + c1 / 3.0);
          uq1 = u_start + h * (c0 * (1.0 - kGaussPt) + c1 / 3.0);
        }
        u_int += 2.0 * kPi * h * (rq0 * uq0 + rq1 * uq1);
      };

      if (r_b <= r0_sol) {
        accum_sub(r_a, r_b, u_edge_in[static_cast<std::size_t>(j)], true);
      } else if (r_a >= r0_sol) {
        accum_sub(r_a, r_b, u_edge_out[static_cast<std::size_t>(j + 1)], false);
      } else {
        accum_sub(r_a, r0_sol, u_edge_in[static_cast<std::size_t>(j)], true);
        accum_sub(r0_sol, r_b, u_edge_out[static_cast<std::size_t>(j + 1)], false);
      }

      cv.shear_rate[static_cast<std::size_t>(j)] = gd_int * inv_A;
      cv.viscosity[static_cast<std::size_t>(j)] = eta_int * inv_A;
      cv.viscous_heating[static_cast<std::size_t>(j)] = diss_int * inv_A;
      cv.u[static_cast<std::size_t>(j)] = u_int * inv_A;
    }

    cv.centerline_velocity = u_max;
    cv.mean_velocity = (cv.area > 0.0) ? (res.Q / cv.area) : 0.0;
    const Real tau_w = 0.5 * G_pos * std::abs(Ro - r0_sq / Ro);
    Real gd_w = 0.0, eta_w = 1.0, dtau_w = 1.0;
    solve_local_shear_rate(tau_w, cv.T.back(), p_loc, gd_w, eta_w, dtau_w);
    cv.wall_shear_stress = tau_w;
    cv.wall_shear_rate = gd_w;
  }

  return res;
}

// ============================================================================
// Axial CV Inverse Evaluation: Find G(Q_mag) via Safeguarded Log-Newton
// ============================================================================

void RunnerNetworkSolver::solve_cv_gradient_for_Q(Index seg_idx,
                                                  int cv_idx,
                                                  Real Q_mag,
                                                  Real& out_G,
                                                  Real& out_dG_dQ) {
  const auto& cv = seg_state_[static_cast<std::size_t>(seg_idx)].cvs[static_cast<std::size_t>(cv_idx)];

  if (Q_mag <= 1e-30) {
    const CVFlowEval ev0 = eval_cv_flow(seg_idx, cv_idx, 0.0, false);
    out_G = 0.0;
    out_dG_dQ = (ev0.dQ_dG > 1e-30) ? (1.0 / ev0.dQ_dG) : 1e30;
    return;
  }

  // Initial guess from previous gradient or nominal Hagen-Poiseuille estimate
  Real G = std::abs(cv.dp_dz);
  if (G <= 1e-6) {
    const Real R_eff = std::max(cv.radius - cv.inner_radius, 1e-6);
    const Real eta_est = material_.viscosity(100.0, cv.T.front(), std::max(cv.pressure, 0.0));
    G = std::max(8.0 * eta_est * Q_mag / (kPi * std::pow(R_eff, 4)), 1.0);
  }

  // Bracket G in log-space
  Real lnG = std::log(G);
  Real lnG_lo = -40.0;
  Real lnG_hi = 40.0;
  bool has_lo = false;
  bool has_hi = false;
  const Real lnQ_target = std::log(Q_mag);

  CVFlowEval ev{};
  for (int it = 0; it < 35; ++it) {
    G = std::exp(clamp_real(lnG, -60.0, 60.0));
    ev = eval_cv_flow(seg_idx, cv_idx, G, false);
    if (ev.Q <= 1e-300) {
      lnG += 4.0;
      continue;
    }

    const Real rel_err = (ev.Q - Q_mag) / Q_mag;
    if (std::abs(rel_err) <= 1e-11) {
      break;
    }

    if (ev.Q < Q_mag) {
      lnG_lo = lnG;
      has_lo = true;
    } else {
      lnG_hi = lnG;
      has_hi = true;
    }

    const Real lnQ = std::log(ev.Q);
    const Real slope = clamp_real((G * ev.dQ_dG) / ev.Q, 0.2, 20.0);
    Real lnG_next = lnG - (lnQ - lnQ_target) / slope;

    if (has_lo && has_hi) {
      if (lnG_next <= lnG_lo || lnG_next >= lnG_hi) {
        lnG_next = 0.5 * (lnG_lo + lnG_hi);
      }
    } else {
      lnG_next = clamp_real(lnG_next, lnG - 8.0, lnG + 8.0);
    }
    lnG = lnG_next;
  }

  out_G = G;
  out_dG_dQ = (ev.dQ_dG > 1e-300) ? (1.0 / ev.dQ_dG) : 1e30;
}

// ============================================================================
// Segment Flow Evaluation: Q_e(dp) and dQ_e/d(dp) Across N_s Axial CVs
// ============================================================================

void RunnerNetworkSolver::eval_segment_flow(Index seg_idx,
                                            Real dp,
                                            Real& out_Q,
                                            Real& out_dQ_ddp,
                                            Real& out_rho_avg,
                                            bool populate_fields) {
  const auto& spec = network_.segments()[static_cast<std::size_t>(seg_idx)];
  auto& st = seg_state_[static_cast<std::size_t>(seg_idx)];
  const int ns = st.ns;

  // Compute segment average density from current T and p
  Real rho_sum = 0.0;
  for (int i = 0; i < ns; ++i) {
    const auto& cv = st.cvs[static_cast<std::size_t>(i)];
    rho_sum += material_.density(cv.bulk_temp, std::max(cv.pressure, 0.0));
  }
  out_rho_avg = rho_sum / static_cast<Real>(ns);

  // Check if terminal gate valve is closed
  const auto& end_node = network_.nodes()[static_cast<std::size_t>(spec.node_end)];
  const auto& start_node = network_.nodes()[static_cast<std::size_t>(spec.node_start)];
  if ((end_node.type == NodeType::Gate && !end_node.valve_open) ||
      (start_node.type == NodeType::Gate && !start_node.valve_open)) {
    out_Q = 0.0;
    out_dQ_ddp = 0.0;
    if (populate_fields) {
      st.total_viscous_power = 0.0;
      const Real p0 = nodal_p_[static_cast<std::size_t>(spec.node_start)];
      const Real p1 = nodal_p_[static_cast<std::size_t>(spec.node_end)];
      for (int i = 0; i < ns; ++i) {
        const Real xi = (static_cast<Real>(i) + 0.5) / static_cast<Real>(ns);
        st.cvs[static_cast<std::size_t>(i)].pressure = p0 + (p1 - p0) * xi;
        st.cvs[static_cast<std::size_t>(i)].dp_dz = 0.0;
        eval_cv_flow(seg_idx, i, 0.0, true);
      }
    }
    return;
  }

  const Real sign = (dp >= 0.0) ? 1.0 : -1.0;
  const Real dp_abs = std::abs(dp);

  if (dp_abs <= 1e-18) {
    Real sum_R0 = 0.0;
    for (int i = 0; i < ns; ++i) {
      const CVFlowEval ev = eval_cv_flow(seg_idx, i, 0.0, populate_fields);
      const Real dz = st.cvs[static_cast<std::size_t>(i)].dz;
      sum_R0 += dz / std::max(ev.dQ_dG, 1e-300);
      if (populate_fields) {
        st.cvs[static_cast<std::size_t>(i)].dp_dz = 0.0;
        st.cvs[static_cast<std::size_t>(i)].pressure =
            nodal_p_[static_cast<std::size_t>(spec.node_start)];
      }
    }
    out_Q = 0.0;
    out_dQ_ddp = (sum_R0 > 0.0) ? (1.0 / sum_R0) : 0.0;
    if (populate_fields) st.total_viscous_power = 0.0;
    return;
  }

  // Fast check at uniform gradient G_bar = dp_abs / L
  const Real G_bar = dp_abs / st.length;
  std::vector<Real> G_cv(static_cast<std::size_t>(ns), G_bar);
  std::vector<Real> dG_dQ_cv(static_cast<std::size_t>(ns), 0.0);

  Real Q_min = std::numeric_limits<Real>::max();
  Real Q_max = 0.0;
  Real inv_Q_sum = 0.0;
  Real dQ_dG_uniform_inv_sum = 0.0;

  for (int i = 0; i < ns; ++i) {
    const CVFlowEval ev = eval_cv_flow(seg_idx, i, G_bar, false);
    Q_min = std::min(Q_min, ev.Q);
    Q_max = std::max(Q_max, ev.Q);
    const Real dz = st.cvs[static_cast<std::size_t>(i)].dz;
    inv_Q_sum += dz / std::max(ev.Q, 1e-300);
    dQ_dG_uniform_inv_sum += dz / std::max(ev.dQ_dG, 1e-300);
  }

  Real Q_mag = 0.0;
  Real sum_ddp_dQ = 0.0;

  if (Q_max > 0.0 && (Q_max - Q_min) <= 1e-11 * Q_max) {
    // Axially uniform segment (exact in 0 outer iterations!)
    Q_mag = 0.5 * (Q_min + Q_max);
    sum_ddp_dQ = dQ_dG_uniform_inv_sum;
  } else {
    // Axially varying segment (tapered sprue / non-isothermal frozen skin):
    // Solve sum_i G_i(Q) * dz_i = dp_abs via safeguarded log-Newton
    Q_mag = st.length / std::max(inv_Q_sum, 1e-300);
    if (Q_mag <= 1e-300) Q_mag = std::max(Q_max, 1e-18);

    Real lnQ = std::log(Q_mag);
    Real lnQ_lo = -80.0;
    Real lnQ_hi = 40.0;
    bool has_lo = false;
    bool has_hi = false;
    const Real lndp_target = std::log(dp_abs);

    for (int it = 0; it < 25; ++it) {
      Q_mag = std::exp(clamp_real(lnQ, -80.0, 40.0));
      Real dp_calc = 0.0;
      sum_ddp_dQ = 0.0;
      for (int i = 0; i < ns; ++i) {
        Real Gi = 0.0, dGi_dQ = 0.0;
        solve_cv_gradient_for_Q(seg_idx, i, Q_mag, Gi, dGi_dQ);
        G_cv[static_cast<std::size_t>(i)] = Gi;
        dG_dQ_cv[static_cast<std::size_t>(i)] = dGi_dQ;
        const Real dz = st.cvs[static_cast<std::size_t>(i)].dz;
        dp_calc += Gi * dz;
        sum_ddp_dQ += dGi_dQ * dz;
      }

      if (dp_calc <= 1e-300) {
        lnQ += 4.0;
        continue;
      }
      if (std::abs(dp_calc - dp_abs) <= 1e-10 * dp_abs) {
        break;
      }
      if (dp_calc < dp_abs) {
        lnQ_lo = lnQ;
        has_lo = true;
      } else {
        lnQ_hi = lnQ;
        has_hi = true;
      }

      const Real slope = clamp_real((Q_mag * sum_ddp_dQ) / dp_calc, 0.05, 5.0);
      Real lnQ_next = lnQ - (std::log(dp_calc) - lndp_target) / slope;
      if (has_lo && has_hi) {
        if (lnQ_next <= lnQ_lo || lnQ_next >= lnQ_hi) {
          lnQ_next = 0.5 * (lnQ_lo + lnQ_hi);
        }
      } else {
        lnQ_next = clamp_real(lnQ_next, lnQ - 6.0, lnQ + 6.0);
      }
      lnQ = lnQ_next;
    }
  }

  out_Q = sign * Q_mag;
  out_dQ_ddp = (sum_ddp_dQ > 1e-300) ? (1.0 / sum_ddp_dQ) : 0.0;

  if (populate_fields) {
    const Real p_start = nodal_p_[static_cast<std::size_t>(spec.node_start)];
    Real p_cum = p_start;
    Real total_visc = 0.0;
    for (int i = 0; i < ns; ++i) {
      auto& cv = st.cvs[static_cast<std::size_t>(i)];
      const Real Gi = G_cv[static_cast<std::size_t>(i)];
      cv.dp_dz = sign * Gi;
      cv.pressure = p_cum - sign * Gi * (0.5 * cv.dz);
      p_cum -= sign * Gi * cv.dz;

      eval_cv_flow(seg_idx, i, Gi, true);
      total_visc += Gi * Q_mag * cv.dz;
    }
    st.total_viscous_power = total_visc;
  }
}

// ============================================================================
// Kirchhoff Branching Network Flow Solver (Damped Tangent Newton-Raphson)
// ============================================================================

bool RunnerNetworkSolver::solve_network_flow(int& out_iters, Real& out_mass_err) {
  const std::size_t nn = static_cast<std::size_t>(network_.num_nodes());
  const std::size_t ne = static_cast<std::size_t>(network_.num_segments());
  const Index inlet_id = network_.inlet_node_id();

  // Check if any gate has an open valve
  bool any_valve_open = false;
  for (Index gnode : network_.gate_node_ids()) {
    if (network_.nodes()[static_cast<std::size_t>(gnode)].valve_open) {
      any_valve_open = true;
      break;
    }
  }

  auto run_solve = [&](InletControlMode mode, Real p_in_override,
                       int& iters, Real& mass_err) -> bool {
    // Set Dirichlet boundary pressures
    for (std::size_t k = 0; k < nn; ++k) {
      const auto& node = network_.nodes()[k];
      if (node.type == NodeType::Gate) {
        nodal_p_[k] = node.boundary_pressure;
      } else if (node.type == NodeType::Inlet && mode == InletControlMode::Pressure) {
        nodal_p_[k] = p_in_override;
      }
    }

    if (!any_valve_open) {
      const Real p_fill = (mode == InletControlMode::Pressure)
                              ? p_in_override
                              : config_.max_inlet_pressure;
      for (std::size_t k = 0; k < nn; ++k) {
        if (network_.nodes()[k].type != NodeType::Gate) {
          nodal_p_[k] = p_fill;
        }
      }
      for (std::size_t e = 0; e < ne; ++e) {
        Real Q = 0.0, dQ = 0.0, rho = 1000.0;
        eval_segment_flow(static_cast<Index>(e), 0.0, Q, dQ, rho, true);
        seg_Q_[e] = 0.0;
        seg_mdot_[e] = 0.0;
        seg_conductance_[e] = 0.0;
      }
      iters = 0;
      mass_err = 0.0;
      return true;
    }

    // Map free nodes to dense linear system indices [0 .. n_free-1]
    std::vector<int> node_to_free(nn, -1);
    std::vector<Index> free_to_node;
    for (std::size_t k = 0; k < nn; ++k) {
      const auto& node = network_.nodes()[k];
      if (node.type == NodeType::Junction ||
          (node.type == NodeType::Inlet && mode != InletControlMode::Pressure)) {
        node_to_free[k] = static_cast<int>(free_to_node.size());
        free_to_node.push_back(static_cast<Index>(k));
      }
    }
    const std::size_t n_free = free_to_node.size();

    auto target_inlet_mdot = [&]() -> Real {
      if (mode == InletControlMode::MassFlowRate) return inlet_mass_flow_;
      const Real rho_in = material_.density(
          inlet_melt_temp_, std::max(nodal_p_[static_cast<std::size_t>(inlet_id)], 0.0));
      return rho_in * inlet_vol_flow_;
    };

    // Cold-start initialization via linear nominal-viscosity graph solve if nodal pressures are flat
    Real p_min = nodal_p_[0], p_max = nodal_p_[0];
    for (Real p : nodal_p_) {
      p_min = std::min(p_min, p);
      p_max = std::max(p_max, p);
    }
    if (n_free > 0 && (p_max - p_min) < 1e-3) {
      std::vector<std::vector<Real>> A(n_free, std::vector<Real>(n_free, 0.0));
      std::vector<Real> rhs(n_free, 0.0);
      const Real mdot_in = (mode != InletControlMode::Pressure) ? target_inlet_mdot() : 0.0;

      if (mode != InletControlMode::Pressure && node_to_free[static_cast<std::size_t>(inlet_id)] >= 0) {
        rhs[static_cast<std::size_t>(node_to_free[static_cast<std::size_t>(inlet_id)])] += mdot_in;
      }

      for (std::size_t e = 0; e < ne; ++e) {
        const auto& s = network_.segments()[e];
        const auto& n_end = network_.nodes()[static_cast<std::size_t>(s.node_end)];
        if (n_end.type == NodeType::Gate && !n_end.valve_open) continue;

        const auto& cv_mid = seg_state_[e].cvs[static_cast<std::size_t>(seg_state_[e].ns / 2)];
        const Real R_eff = std::max(cv_mid.radius - cv_mid.inner_radius, 1e-5);
        const Real eta_nom = material_.viscosity(100.0, cv_mid.bulk_temp, 0.0);
        const Real rho_nom = material_.density(cv_mid.bulk_temp, 0.0);
        const Real L = seg_state_[e].length;
        const Real C = rho_nom * kPi * std::pow(R_eff, 4) / (8.0 * eta_nom * L);

        const int ia = node_to_free[static_cast<std::size_t>(s.node_start)];
        const int ib = node_to_free[static_cast<std::size_t>(s.node_end)];
        if (ia >= 0) {
          A[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ia)] += C;
          if (ib >= 0) {
            A[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] -= C;
          } else {
            rhs[static_cast<std::size_t>(ia)] += C * nodal_p_[static_cast<std::size_t>(s.node_end)];
          }
        }
        if (ib >= 0) {
          A[static_cast<std::size_t>(ib)][static_cast<std::size_t>(ib)] += C;
          if (ia >= 0) {
            A[static_cast<std::size_t>(ib)][static_cast<std::size_t>(ia)] -= C;
          } else {
            rhs[static_cast<std::size_t>(ib)] += C * nodal_p_[static_cast<std::size_t>(s.node_start)];
          }
        }
      }
      for (std::size_t i = 0; i < n_free; ++i) {
        if (A[i][i] <= 0.0) A[i][i] = 1e-18;
      }
      std::vector<Real> p_init;
      if (solve_dense_lu(A, rhs, p_init)) {
        for (std::size_t i = 0; i < n_free; ++i) {
          nodal_p_[static_cast<std::size_t>(free_to_node[i])] = p_init[i];
        }
      }
    }

    // Residual evaluator given candidate nodal pressure vector
    auto eval_network_residual = [&](const std::vector<Real>& p_vec,
                                     std::vector<Real>& R_vec,
                                     std::vector<Real>& Q_vec,
                                     std::vector<Real>& mdot_vec,
                                     std::vector<Real>& Ctan_vec,
                                     std::vector<Real>& Csec_vec,
                                     Real& m_scale_out) {
      R_vec.assign(n_free, 0.0);
      Q_vec.assign(ne, 0.0);
      mdot_vec.assign(ne, 0.0);
      Ctan_vec.assign(ne, 0.0);
      Csec_vec.assign(ne, 0.0);

      Real max_seg_mdot = 0.0;
      for (std::size_t e = 0; e < ne; ++e) {
        const auto& s = network_.segments()[e];
        const Real dp = p_vec[static_cast<std::size_t>(s.node_start)] -
                        p_vec[static_cast<std::size_t>(s.node_end)];
        Real Q = 0.0, dQ_ddp = 0.0, rho_avg = 1000.0;
        eval_segment_flow(static_cast<Index>(e), dp, Q, dQ_ddp, rho_avg, false);
        const Real mdot = rho_avg * Q;

        Q_vec[e] = Q;
        mdot_vec[e] = mdot;
        Ctan_vec[e] = rho_avg * dQ_ddp;
        Csec_vec[e] = (std::abs(dp) > 1e-12) ? (std::abs(mdot) / std::abs(dp)) : Ctan_vec[e];
        max_seg_mdot = std::max(max_seg_mdot, std::abs(mdot));

        const int ia = node_to_free[static_cast<std::size_t>(s.node_start)];
        const int ib = node_to_free[static_cast<std::size_t>(s.node_end)];
        if (ia >= 0) R_vec[static_cast<std::size_t>(ia)] += mdot;
        if (ib >= 0) R_vec[static_cast<std::size_t>(ib)] -= mdot;
      }

      Real mdot_in_target = 0.0;
      if (mode != InletControlMode::Pressure) {
        const Real rho_in = material_.density(
            inlet_melt_temp_, std::max(p_vec[static_cast<std::size_t>(inlet_id)], 0.0));
        mdot_in_target = (mode == InletControlMode::MassFlowRate)
                             ? inlet_mass_flow_
                             : (rho_in * inlet_vol_flow_);
        const int i_in = node_to_free[static_cast<std::size_t>(inlet_id)];
        if (i_in >= 0) {
          R_vec[static_cast<std::size_t>(i_in)] -= mdot_in_target;
        }
      }
      m_scale_out = std::max({mdot_in_target, max_seg_mdot, 1e-12});
    };

    // If n_free == 0 (single segment under pressure control), evaluate directly!
    if (n_free == 0) {
      for (std::size_t e = 0; e < ne; ++e) {
        const auto& s = network_.segments()[e];
        const Real dp = nodal_p_[static_cast<std::size_t>(s.node_start)] -
                        nodal_p_[static_cast<std::size_t>(s.node_end)];
        Real Q = 0.0, dQ = 0.0, rho = 1000.0;
        eval_segment_flow(static_cast<Index>(e), dp, Q, dQ, rho, true);
        seg_Q_[e] = Q;
        seg_mdot_[e] = rho * Q;
        seg_conductance_[e] = rho * dQ;
      }
      iters = 1;
      mass_err = 0.0;
      return true;
    }

    std::vector<Real> R, Q_vec, mdot_vec, Ctan_vec, Csec_vec;
    Real m_scale = 1.0;
    eval_network_residual(nodal_p_, R, Q_vec, mdot_vec, Ctan_vec, Csec_vec, m_scale);

    auto norm2_vec = [](const std::vector<Real>& v) {
      Real s = 0.0;
      for (Real x : v) s += x * x;
      return std::sqrt(s);
    };
    auto max_abs_vec = [](const std::vector<Real>& v) {
      Real m = 0.0;
      for (Real x : v) m = std::max(m, std::abs(x));
      return m;
    };

    bool converged = false;
    iters = 0;

    for (int it = 0; it < config_.max_network_iters; ++it) {
      iters = it + 1;
      const Real max_R = max_abs_vec(R);
      mass_err = max_R / m_scale;
      if (mass_err <= config_.flow_rel_tol) {
        converged = true;
        break;
      }

      const Real R_norm = norm2_vec(R);

      auto try_newton_step = [&](const std::vector<Real>& C_vec,
                                 std::vector<Real>& p_best,
                                 Real& R_best_norm) -> bool {
        std::vector<std::vector<Real>> J(n_free, std::vector<Real>(n_free, 0.0));
        std::vector<Real> neg_R(n_free, 0.0);
        for (std::size_t i = 0; i < n_free; ++i) neg_R[i] = -R[i];

        for (std::size_t e = 0; e < ne; ++e) {
          const auto& s = network_.segments()[e];
          const Real Ce = C_vec[e];
          if (Ce <= 0.0) continue;
          const int ia = node_to_free[static_cast<std::size_t>(s.node_start)];
          const int ib = node_to_free[static_cast<std::size_t>(s.node_end)];
          if (ia >= 0) {
            J[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ia)] += Ce;
            if (ib >= 0) J[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] -= Ce;
          }
          if (ib >= 0) {
            J[static_cast<std::size_t>(ib)][static_cast<std::size_t>(ib)] += Ce;
            if (ia >= 0) J[static_cast<std::size_t>(ib)][static_cast<std::size_t>(ia)] -= Ce;
          }
        }
        // Include compressibility derivative of inlet rho(p) for volumetric flow control
        if (mode == InletControlMode::VolumetricFlowRate) {
          const int i_in = node_to_free[static_cast<std::size_t>(inlet_id)];
          if (i_in >= 0) {
            const Real drho_dp = material_.compressibility_drho_dp(
                inlet_melt_temp_, std::max(nodal_p_[static_cast<std::size_t>(inlet_id)], 0.0));
            J[static_cast<std::size_t>(i_in)][static_cast<std::size_t>(i_in)] -=
                drho_dp * inlet_vol_flow_;
          }
        }
        for (std::size_t i = 0; i < n_free; ++i) {
          if (std::abs(J[i][i]) < 1e-28) J[i][i] = 1e-24;
        }

        std::vector<Real> dp_step;
        if (!solve_dense_lu(J, neg_R, dp_step)) return false;

        // Backtracking line search
        Real alpha = 1.0;
        std::vector<Real> p_cand = nodal_p_;
        std::vector<Real> R_cand, Q_c, m_c, Ct_c, Cs_c;
        Real ms_c = 1.0;

        for (int ls = 0; ls < 14; ++ls) {
          p_cand = nodal_p_;
          for (std::size_t i = 0; i < n_free; ++i) {
            p_cand[static_cast<std::size_t>(free_to_node[i])] += alpha * dp_step[i];
          }
          eval_network_residual(p_cand, R_cand, Q_c, m_c, Ct_c, Cs_c, ms_c);
          const Real Rn = norm2_vec(R_cand);
          if (Rn < R_norm * (1.0 - 1e-6 * alpha) || Rn <= config_.flow_rel_tol * ms_c) {
            p_best = std::move(p_cand);
            R_best_norm = Rn;
            R = std::move(R_cand);
            Q_vec = std::move(Q_c);
            mdot_vec = std::move(m_c);
            Ctan_vec = std::move(Ct_c);
            Csec_vec = std::move(Cs_c);
            m_scale = ms_c;
            return true;
          }
          alpha *= 0.5;
        }
        return false;
      };

      std::vector<Real> p_next;
      Real R_next_norm = R_norm;
      bool accepted = try_newton_step(Ctan_vec, p_next, R_next_norm);
      if (!accepted) {
        // Fallback to secant conductance Jacobian (unconditionally well-conditioned for shear thinning)
        accepted = try_newton_step(Csec_vec, p_next, R_next_norm);
      }
      if (accepted) {
        nodal_p_ = std::move(p_next);
      } else {
        break;
      }
    }

    mass_err = max_abs_vec(R) / m_scale;
    if (mass_err <= config_.flow_rel_tol * 10.0) {
      converged = true;
    }

    // Final populate_fields pass on every segment at converged nodal pressures
    for (std::size_t e = 0; e < ne; ++e) {
      const auto& s = network_.segments()[e];
      const Real dp = nodal_p_[static_cast<std::size_t>(s.node_start)] -
                      nodal_p_[static_cast<std::size_t>(s.node_end)];
      Real Q = 0.0, dQ = 0.0, rho = 1000.0;
      eval_segment_flow(static_cast<Index>(e), dp, Q, dQ, rho, true);
      seg_Q_[e] = Q;
      seg_mdot_[e] = rho * Q;
      seg_conductance_[e] = rho * dQ;
    }

    return converged;
  };

  pressure_limited_ = false;
  bool ok = run_solve(inlet_mode_, inlet_pressure_bc_, out_iters, out_mass_err);

  // Enforce machine maximum injection pressure ceiling if enabled
  if (config_.enforce_pressure_limit && inlet_mode_ != InletControlMode::Pressure &&
      nodal_p_[static_cast<std::size_t>(inlet_id)] > config_.max_inlet_pressure) {
    pressure_limited_ = true;
    int lim_iters = 0;
    ok = run_solve(InletControlMode::Pressure, config_.max_inlet_pressure, lim_iters, out_mass_err);
    out_iters += lim_iters;
  }

  return ok;
}

// ============================================================================
// Frozen-Layer Fraction Computation
// ============================================================================

void RunnerNetworkSolver::update_cv_frozen_fraction(Index seg_idx, int cv_idx) {
  const auto& spec = network_.segments()[static_cast<std::size_t>(seg_idx)];
  auto& cv = seg_state_[static_cast<std::size_t>(seg_idx)].cvs[static_cast<std::size_t>(cv_idx)];
  const int nr = static_cast<int>(cv.T.size());

  // Power-law analytical fluids have no thermal freeze-off unless T_no_flow is explicitly reached
  // in Cross-WLF mode.
  if (material_.use_power_law) {
    cv.frozen_fraction = 0.0;
    cv.frozen_thickness_fraction = 0.0;
    return;
  }

  const Real T_nf = material_.cross_wlf.T_no_flow;
  const bool is_annular = (spec.section.type == CrossSectionType::Annular);

  // Estimate outer wall surface temperature from Robin BC
  const Real k_outer = material_.thermal_conductivity(cv.T.back());
  const Real dr_outer = std::max(cv.radius - cv.r_centers.back(), 1e-12);
  Real T_outer_surf = cv.T.back();
  if (spec.wall_htc > 0.0) {
    const Real Bi_local = spec.wall_htc * dr_outer / std::max(k_outer, 1e-6);
    T_outer_surf = (cv.T.back() + Bi_local * spec.wall_temp_K) / (1.0 + Bi_local);
  }

  if (!is_annular) {
    const Real R = cv.radius;
    // Scan inward from wall to centerline to locate r_melt where T(r) crosses T_no_flow
    if (T_outer_surf > T_nf && cv.T.back() > T_nf) {
      // Check if any inner shell is frozen
      bool any_frozen = false;
      for (Real Tj : cv.T) {
        if (Tj <= T_nf) any_frozen = true;
      }
      if (!any_frozen) {
        cv.frozen_fraction = 0.0;
        cv.frozen_thickness_fraction = 0.0;
        return;
      }
    }

    if (cv.T.front() <= T_nf) {
      // Entire cross-section frozen through centerline
      cv.frozen_fraction = 1.0;
      cv.frozen_thickness_fraction = 1.0;
      return;
    }

    Real r_melt = R;
    if (cv.T.back() > T_nf && T_outer_surf <= T_nf) {
      // Frozen skin lies inside outer half-cell [r_centers.back(), R]
      const Real frac = (cv.T.back() - T_nf) / std::max(cv.T.back() - T_outer_surf, 1e-12);
      r_melt = cv.r_centers.back() + clamp_real(frac, 0.0, 1.0) * (R - cv.r_centers.back());
    } else {
      // Find transition between shell j (molten) and shell j+1 (frozen)
      for (int j = nr - 2; j >= 0; --j) {
        if (cv.T[static_cast<std::size_t>(j)] > T_nf &&
            cv.T[static_cast<std::size_t>(j + 1)] <= T_nf) {
          const Real dT = cv.T[static_cast<std::size_t>(j)] - cv.T[static_cast<std::size_t>(j + 1)];
          const Real frac = (cv.T[static_cast<std::size_t>(j)] - T_nf) / std::max(dT, 1e-12);
          r_melt = cv.r_centers[static_cast<std::size_t>(j)] +
                   clamp_real(frac, 0.0, 1.0) *
                       (cv.r_centers[static_cast<std::size_t>(j + 1)] -
                        cv.r_centers[static_cast<std::size_t>(j)]);
          break;
        }
      }
    }

    const Real ratio = clamp_real(r_melt / R, 0.0, 1.0);
    cv.frozen_thickness_fraction = 1.0 - ratio;
    cv.frozen_fraction = 1.0 - ratio * ratio;
    return;
  }

  // Annular frozen area fraction (integrates frozen regions from both inner and outer walls)
  const Real k_inner = material_.thermal_conductivity(cv.T.front());
  const Real dr_inner = std::max(cv.r_centers.front() - cv.inner_radius, 1e-12);
  Real T_inner_surf = cv.T.front();
  if (spec.inner_wall_htc > 0.0) {
    const Real Bi_in = spec.inner_wall_htc * dr_inner / std::max(k_inner, 1e-6);
    T_inner_surf = (cv.T.front() + Bi_in * spec.inner_wall_temp_K) / (1.0 + Bi_in);
  }

  Real A_frozen = 0.0;
  const Real A_total = kPi * (cv.radius * cv.radius - cv.inner_radius * cv.inner_radius);
  const int sub_pts = 4;
  for (int j = 0; j < nr; ++j) {
    const Real ra = cv.r_faces[static_cast<std::size_t>(j)];
    const Real rb = cv.r_faces[static_cast<std::size_t>(j + 1)];
    const Real dr = (rb - ra) / static_cast<Real>(sub_pts);
    for (int s = 0; s < sub_pts; ++s) {
      const Real r0 = ra + static_cast<Real>(s) * dr;
      const Real r1 = r0 + dr;
      const Real rm = 0.5 * (r0 + r1);
      const Real Tm = eval_radial_temp_linear(cv, rm, T_outer_surf, true, T_inner_surf);
      if (Tm <= T_nf) {
        A_frozen += kPi * (r1 * r1 - r0 * r0);
      }
    }
  }
  cv.frozen_fraction = clamp_real(A_frozen / std::max(A_total, 1e-30), 0.0, 1.0);
  cv.frozen_thickness_fraction = cv.frozen_fraction;
}

// ============================================================================
// Implicit Axisymmetric Energy Solver (Topological Flow-Order Sweep)
// ============================================================================

Real RunnerNetworkSolver::solve_network_energy(Real dt, bool steady) {
  const std::size_t nn = static_cast<std::size_t>(network_.num_nodes());
  const std::size_t ne = static_cast<std::size_t>(network_.num_segments());
  const Index inlet_id = network_.inlet_node_id();

  // Sort nodes in descending nodal pressure order (guaranteed topological DAG order for flow)
  std::vector<Index> node_order(nn);
  std::iota(node_order.begin(), node_order.end(), 0);
  std::sort(node_order.begin(), node_order.end(), [&](Index a, Index b) {
    if (a == inlet_id && b != inlet_id) return true;
    if (b == inlet_id && a != inlet_id) return false;
    return nodal_p_[static_cast<std::size_t>(a)] > nodal_p_[static_cast<std::size_t>(b)];
  });

  // Build adjacency of incoming and outgoing segments per node based on current seg_Q_
  std::vector<std::vector<Index>> incoming_segs(nn);
  std::vector<std::vector<Index>> outgoing_segs(nn);
  for (std::size_t e = 0; e < ne; ++e) {
    const auto& s = network_.segments()[e];
    const bool forward = (seg_Q_[e] >= 0.0);
    const Index u = forward ? s.node_start : s.node_end;
    const Index v = forward ? s.node_end : s.node_start;
    outgoing_segs[static_cast<std::size_t>(u)].push_back(static_cast<Index>(e));
    incoming_segs[static_cast<std::size_t>(v)].push_back(static_cast<Index>(e));
  }

  Real max_dT = 0.0;
  const Real omega = clamp_real(config_.temp_under_relaxation, 0.1, 1.0);

  for (Index k : node_order) {
    const std::size_t ku = static_cast<std::size_t>(k);

    // 1. Determine node bulk mixing temperature T_node[k]
    if (k == inlet_id) {
      nodal_T_[ku] = inlet_melt_temp_;
    } else if (!incoming_segs[ku].empty()) {
      Real num = 0.0;
      Real den = 0.0;
      for (Index e : incoming_segs[ku]) {
        const auto& st = seg_state_[static_cast<std::size_t>(e)];
        const bool forward = (seg_Q_[static_cast<std::size_t>(e)] >= 0.0);
        const int exit_cv = forward ? (st.ns - 1) : 0;
        const Real T_out = st.cvs[static_cast<std::size_t>(exit_cv)].bulk_temp;
        const Real mdot_abs = std::abs(seg_mdot_[static_cast<std::size_t>(e)]);
        const Real cp_val = material_.cp(T_out);
        num += mdot_abs * cp_val * T_out;
        den += mdot_abs * cp_val;
      }
      if (den > 1e-24) {
        nodal_T_[ku] = num / den;
      } else {
        // Pure static cooling fallback: average exit bulk temperature of incoming segments
        Real T_sum = 0.0;
        for (Index e : incoming_segs[ku]) {
          const auto& st = seg_state_[static_cast<std::size_t>(e)];
          const bool forward = (seg_Q_[static_cast<std::size_t>(e)] >= 0.0);
          const int exit_cv = forward ? (st.ns - 1) : 0;
          T_sum += st.cvs[static_cast<std::size_t>(exit_cv)].bulk_temp;
        }
        nodal_T_[ku] = T_sum / static_cast<Real>(incoming_segs[ku].size());
      }
    }

    // 2. March energy equation along every outgoing segment leaving node k
    for (Index e : outgoing_segs[ku]) {
      const auto& spec = network_.segments()[static_cast<std::size_t>(e)];
      auto& st = seg_state_[static_cast<std::size_t>(e)];
      const int ns = st.ns;
      const int nr = st.nr;
      const bool forward = (seg_Q_[static_cast<std::size_t>(e)] >= 0.0);
      const bool is_annular = (spec.section.type == CrossSectionType::Annular);

      st.total_wall_heat_loss = 0.0;
      std::vector<Real> a(static_cast<std::size_t>(nr), 0.0);
      std::vector<Real> b(static_cast<std::size_t>(nr), 0.0);
      std::vector<Real> c(static_cast<std::size_t>(nr), 0.0);
      std::vector<Real> d(static_cast<std::size_t>(nr), 0.0);
      std::vector<Real> T_sol(static_cast<std::size_t>(nr), 0.0);

      for (int step_i = 0; step_i < ns; ++step_i) {
        const int i = forward ? step_i : (ns - 1 - step_i);
        const int i_prev = forward ? (i - 1) : (i + 1);
        auto& cv = st.cvs[static_cast<std::size_t>(i)];

        const Real xi = (static_cast<Real>(i) + 0.5) / static_cast<Real>(ns);
        const Real f_A = spec.section.area_scale(xi);
        const Real dz = cv.dz;
        const Real p_loc = std::max(cv.pressure, 0.0);
        const Real G_mag = std::abs(cv.dp_dz);

        // Precompute shell thermophysical properties
        std::vector<Real> k_shell(static_cast<std::size_t>(nr), 0.2);
        std::vector<Real> rho_shell(static_cast<std::size_t>(nr), 1000.0);
        std::vector<Real> cp_shell(static_cast<std::size_t>(nr), 2000.0);
        std::vector<Real> A_shell(static_cast<std::size_t>(nr), 0.0);
        for (int j = 0; j < nr; ++j) {
          const Real Tj = cv.T[static_cast<std::size_t>(j)];
          k_shell[static_cast<std::size_t>(j)] = std::max(material_.thermal_conductivity(Tj), 1e-6);
          rho_shell[static_cast<std::size_t>(j)] = material_.density(Tj, p_loc);
          cp_shell[static_cast<std::size_t>(j)] = std::max(material_.cp(Tj), 1.0);
          const Real ra = cv.r_faces[static_cast<std::size_t>(j)];
          const Real rb = cv.r_faces[static_cast<std::size_t>(j + 1)];
          A_shell[static_cast<std::size_t>(j)] = f_A * kPi * (rb * rb - ra * ra);
        }

        // Assemble radial tridiagonal FVM system
        for (int j = 0; j < nr; ++j) {
          const std::size_t ju = static_cast<std::size_t>(j);
          const Real V_j = A_shell[ju] * dz;
          const Real rho_j = rho_shell[ju];
          const Real cp_j = cp_shell[ju];
          const Real T_j = cv.T[ju];
          const Real u_abs = std::abs(cv.u[ju]);

          Real diag = 0.0;
          Real rhs = 0.0;

          // Transient storage term (implicit Euler)
          if (!steady && dt > 0.0) {
            const Real C_time = rho_j * cp_j * V_j / dt;
            diag += C_time;
            rhs += C_time * st.T_old[static_cast<std::size_t>(i)][ju];
          }

          // Axial upwind advection term
          const Real mdot_j = rho_j * u_abs * A_shell[ju];
          if (mdot_j > 0.0) {
            const Real T_up = (step_i == 0)
                                  ? nodal_T_[ku]
                                  : st.cvs[static_cast<std::size_t>(i_prev)].T[ju];
            const Real C_adv = mdot_j * cp_j;
            diag += C_adv;
            rhs += C_adv * T_up;
          }

          // Inner radial interface (j - 1/2)
          Real G_minus = 0.0;
          if (j > 0) {
            const Real r_face = cv.r_faces[ju];
            const Real dr_l = r_face - cv.r_centers[ju - 1];
            const Real dr_r = cv.r_centers[ju] - r_face;
            const Real R_th = dr_l / k_shell[ju - 1] + dr_r / k_shell[ju];
            G_minus = (f_A * 2.0 * kPi * r_face * dz) / std::max(R_th, 1e-18);
            a[ju] = -G_minus;
            diag += G_minus;
          } else {
            a[ju] = 0.0;
            if (is_annular && spec.inner_wall_htc > 0.0) {
              const Real r_in = cv.r_faces.front();
              const Real dr_in = cv.r_centers.front() - r_in;
              const Real R_th = dr_in / k_shell[0] + 1.0 / spec.inner_wall_htc;
              const Real G_in = (f_A * 2.0 * kPi * r_in * dz) / std::max(R_th, 1e-18);
              diag += G_in;
              rhs += G_in * spec.inner_wall_temp_K;
            }
          }

          // Outer radial interface (j + 1/2)
          Real G_plus = 0.0;
          if (j + 1 < nr) {
            const Real r_face = cv.r_faces[ju + 1];
            const Real dr_l = r_face - cv.r_centers[ju];
            const Real dr_r = cv.r_centers[ju + 1] - r_face;
            const Real R_th = dr_l / k_shell[ju] + dr_r / k_shell[ju + 1];
            G_plus = (f_A * 2.0 * kPi * r_face * dz) / std::max(R_th, 1e-18);
            c[ju] = -G_plus;
            diag += G_plus;
          } else {
            c[ju] = 0.0;
            if (spec.wall_htc > 0.0) {
              const Real r_out = cv.r_faces.back();
              const Real dr_out = r_out - cv.r_centers.back();
              const Real R_th = dr_out / k_shell[ju] + 1.0 / spec.wall_htc;
              const Real G_wall = (f_A * 2.0 * kPi * r_out * dz) / std::max(R_th, 1e-18);
              diag += G_wall;
              rhs += G_wall * spec.wall_temp_K;
            }
          }

          // Viscous shear heating source: eta * gamma_dot^2 * V_j
          if (config_.include_viscous_heating) {
            rhs += V_j * cv.viscous_heating[ju];
          }

          // Compressive / expansion heating: beta * T * (dp/dt + u * dp/dz)
          if (config_.include_compressive_heating) {
            const Real beta = material_.thermal_expansion_beta(T_j, p_loc);
            if (std::abs(beta) > 1e-12) {
              Real Dp_Dt = -u_abs * G_mag;
              if (!steady && dt > 0.0) {
                Dp_Dt += (cv.pressure - st.p_old[static_cast<std::size_t>(i)]) / dt;
              }
              const Real coeff = V_j * beta * Dp_Dt;
              if (coeff < 0.0) {
                // Cooling term treated implicitly for unconditional M-matrix positivity
                diag += -coeff;
              } else {
                rhs += coeff * T_j;
              }
            }
          }

          // Guard against pure zero-flow adiabatic steady state (singular diagonal)
          if (diag <= 1e-24) {
            diag = 1.0;
            rhs = T_j;
          }

          b[ju] = diag;
          d[ju] = rhs;
        }

        solve_tridiagonal(a, b, c, d, T_sol);

        // Apply relaxation, update diagnostics, and compute wall heat flux
        Real mdot_T_sum = 0.0;
        Real mdot_sum = 0.0;
        Real area_T_sum = 0.0;
        Real area_sum = 0.0;
        Real T_max_cv = 0.0;

        for (int j = 0; j < nr; ++j) {
          const std::size_t ju = static_cast<std::size_t>(j);
          const Real T_new = clamp_real(cv.T[ju] + omega * (T_sol[ju] - cv.T[ju]), 200.0, 1500.0);
          max_dT = std::max(max_dT, std::abs(T_new - cv.T[ju]));
          cv.T[ju] = T_new;
          T_max_cv = std::max(T_max_cv, T_new);

          const Real m_j = rho_shell[ju] * std::abs(cv.u[ju]) * A_shell[ju];
          mdot_T_sum += m_j * T_new;
          mdot_sum += m_j;
          area_T_sum += A_shell[ju] * T_new;
          area_sum += A_shell[ju];
        }

        cv.bulk_temp = (mdot_sum > 1e-24) ? (mdot_T_sum / mdot_sum)
                                          : (area_T_sum / std::max(area_sum, 1e-30));
        cv.centerline_temp = is_annular ? T_max_cv : cv.T.front();
        cv.max_temp = T_max_cv;

        if (spec.wall_htc > 0.0) {
          const Real r_out = cv.r_faces.back();
          const Real dr_out = r_out - cv.r_centers.back();
          const Real k_out = std::max(material_.thermal_conductivity(cv.T.back()), 1e-6);
          const Real R_th = dr_out / k_out + 1.0 / spec.wall_htc;
          const Real G_wall = (f_A * 2.0 * kPi * r_out * dz) / std::max(R_th, 1e-18);
          st.total_wall_heat_loss += G_wall * (cv.T.back() - spec.wall_temp_K);
        }

        update_cv_frozen_fraction(e, i);
      }
    }
  }

  return max_dT;
}

// ============================================================================
// Build Public Result & 1D-3D Gate Coupling States
// ============================================================================

void RunnerNetworkSolver::build_result(bool converged,
                                       int coupling_iters,
                                       int network_iters,
                                       Real mass_err) {
  const std::size_t ne = static_cast<std::size_t>(network_.num_segments());
  const std::size_t ng = static_cast<std::size_t>(network_.num_gates());
  const Index inlet_id = network_.inlet_node_id();

  RunnerNetworkResult res;
  res.time = current_time_;
  res.inlet_pressure = nodal_p_[static_cast<std::size_t>(inlet_id)];
  res.mass_balance_error = mass_err;
  res.converged = converged;
  res.pressure_limited = pressure_limited_;
  res.coupling_iters = coupling_iters;
  res.network_iters = network_iters;
  res.nodal_pressures = nodal_p_;
  res.nodal_temps = nodal_T_;

  // Sum total inlet flow from segments incident to inlet node
  Real Q_in_tot = 0.0;
  Real mdot_in_tot = 0.0;
  for (std::size_t e = 0; e < ne; ++e) {
    const auto& s = network_.segments()[e];
    if (s.node_start == inlet_id) {
      Q_in_tot += seg_Q_[e];
      mdot_in_tot += seg_mdot_[e];
    } else if (s.node_end == inlet_id) {
      Q_in_tot -= seg_Q_[e];
      mdot_in_tot -= seg_mdot_[e];
    }
  }
  res.total_volume_flow_rate = Q_in_tot;
  res.total_mass_flow_rate = mdot_in_tot;

  res.segments.resize(ne);
  for (std::size_t e = 0; e < ne; ++e) {
    const auto& s = network_.segments()[e];
    const auto& st = seg_state_[e];
    auto& sr = res.segments[e];

    sr.segment_id = s.id;
    sr.volume_flow_rate = seg_Q_[e];
    sr.mass_flow_rate = seg_mdot_[e];
    sr.pressure_drop = nodal_p_[static_cast<std::size_t>(s.node_start)] -
                       nodal_p_[static_cast<std::size_t>(s.node_end)];
    sr.total_viscous_power = st.total_viscous_power;
    sr.total_wall_heat_loss = st.total_wall_heat_loss;
    sr.axial_states = st.cvs;

    const bool forward = (seg_Q_[e] >= 0.0);
    const auto& cv_in = st.cvs[static_cast<std::size_t>(forward ? 0 : (st.ns - 1))];
    const auto& cv_out = st.cvs[static_cast<std::size_t>(forward ? (st.ns - 1) : 0)];
    sr.inlet_bulk_temp = cv_in.bulk_temp;
    sr.outlet_bulk_temp = cv_out.bulk_temp;
    sr.centerline_velocity_outlet = cv_out.centerline_velocity;
    sr.wall_shear_rate_outlet = cv_out.wall_shear_rate;

    Real max_T = 0.0;
    Real max_frz = 0.0;
    Real sum_frz = 0.0;
    for (const auto& cv : st.cvs) {
      max_T = std::max(max_T, cv.max_temp);
      max_frz = std::max(max_frz, cv.frozen_fraction);
      sum_frz += cv.frozen_fraction;
    }
    sr.max_temp = max_T;
    sr.max_frozen_fraction = max_frz;
    sr.mean_frozen_fraction = sum_frz / static_cast<Real>(st.ns);
    sr.is_frozen = (max_frz >= config_.gate_freeze_threshold);
  }

  // Build 1D-3D GateCouplingState for each gate
  res.gates.resize(ng);
  Real Q_gate_min = std::numeric_limits<Real>::max();
  Real Q_gate_max = 0.0;
  int open_gate_count = 0;
  int frozen_gate_count = 0;

  for (std::size_t g = 0; g < ng; ++g) {
    const Index gnode_id = network_.gate_node_ids()[g];
    const auto& gnode = network_.nodes()[static_cast<std::size_t>(gnode_id)];
    const Index seg_id = gate_terminal_seg_[g];

    auto& gs = res.gates[g];
    gs.gate_index = static_cast<Index>(g);
    gs.gate_node_id = gnode_id;
    gs.terminal_segment_id = seg_id;
    gs.patch_id = gnode.patch_id;
    gs.patch_name = gnode.name;
    gs.gate_pressure = nodal_p_[static_cast<std::size_t>(gnode_id)];
    gs.valve_open = gnode.valve_open;

    if (seg_id >= 0) {
      const auto& s = network_.segments()[static_cast<std::size_t>(seg_id)];
      const auto& sr = res.segments[static_cast<std::size_t>(seg_id)];
      const Real dir = (s.node_end == gnode_id) ? 1.0 : -1.0;

      gs.gate_volume_flux = dir * sr.volume_flow_rate;
      gs.gate_mass_flux = dir * sr.mass_flow_rate;
      gs.gate_conductance = seg_conductance_[static_cast<std::size_t>(seg_id)];

      // Gate constriction is governed by the maximum frozen fraction along the gate segment
      const auto& exit_cv = (s.node_end == gnode_id) ? sr.axial_states.back()
                                                     : sr.axial_states.front();
      gs.gate_bulk_temp = exit_cv.bulk_temp;
      gs.frozen_fraction = sr.max_frozen_fraction;
      Real max_thick = 0.0;
      Real min_T_center = std::numeric_limits<Real>::max();
      for (const auto& cv : sr.axial_states) {
        max_thick = std::max(max_thick, cv.frozen_thickness_fraction);
        min_T_center = std::min(min_T_center, cv.centerline_temp);
      }
      gs.frozen_thickness_fraction = max_thick;
      gs.centerline_temp = min_T_center;
      gs.is_frozen = (gs.frozen_fraction >= config_.gate_freeze_threshold);

      if (gs.is_frozen && gate_freeze_times_[g] < 0.0) {
        gate_freeze_times_[g] = current_time_;
      }
      gs.freeze_time = gate_freeze_times_[g];
    }

    if (gs.is_frozen) ++frozen_gate_count;
    if (gs.valve_open) {
      ++open_gate_count;
      Q_gate_min = std::min(Q_gate_min, std::abs(gs.gate_volume_flux));
      Q_gate_max = std::max(Q_gate_max, std::abs(gs.gate_volume_flux));
    }
  }

  res.all_gates_frozen = (ng > 0 && frozen_gate_count == static_cast<int>(ng));
  if (open_gate_count >= 2 && Q_gate_max > 1e-30) {
    res.flow_imbalance_ratio = (Q_gate_max - Q_gate_min) / Q_gate_max;
  } else {
    res.flow_imbalance_ratio = 0.0;
  }

  last_result_ = std::move(res);
}

// ============================================================================
// Coupled Entry Points: solve_isothermal_steady, solve_steady, step(dt)
// ============================================================================

RunnerNetworkResult RunnerNetworkSolver::run_coupled_solve(Real dt,
                                                           bool steady,
                                                           bool force_isothermal) {
  const bool do_isothermal = force_isothermal || config_.isothermal;

  // Snapshot old-time T and p before advancing a transient step
  if (!steady && dt > 0.0) {
    for (auto& st : seg_state_) {
      for (int i = 0; i < st.ns; ++i) {
        st.T_old[static_cast<std::size_t>(i)] = st.cvs[static_cast<std::size_t>(i)].T;
        st.p_old[static_cast<std::size_t>(i)] = st.cvs[static_cast<std::size_t>(i)].pressure;
      }
    }
    current_time_ += dt;
  }

  if (do_isothermal) {
    int net_iters = 0;
    Real mass_err = 0.0;
    const bool ok = solve_network_flow(net_iters, mass_err);
    for (std::size_t e = 0; e < seg_state_.size(); ++e) {
      for (int i = 0; i < seg_state_[e].ns; ++i) {
        update_cv_frozen_fraction(static_cast<Index>(e), i);
      }
    }
    build_result(ok, 1, net_iters, mass_err);
    return last_result_;
  }

  // Coupled flow <-> thermal outer fixed-point loop with residual-safeguarded Aitken Delta^2
  bool converged = false;
  int total_net_iters = 0;
  int c_iters = 0;
  Real last_mass_err = 0.0;

  std::size_t total_shells = 0;
  for (const auto& st : seg_state_) {
    total_shells += static_cast<std::size_t>(st.ns * st.nr);
  }
  std::vector<Real> x_curr(total_shells, 0.0);
  std::vector<Real> f_curr(total_shells, 0.0);
  std::vector<Real> f_prev(total_shells, 0.0);

  auto gather_T = [&](std::vector<Real>& out) {
    std::size_t idx = 0;
    for (const auto& st : seg_state_) {
      for (int i = 0; i < st.ns; ++i) {
        const auto& T_cv = st.cvs[static_cast<std::size_t>(i)].T;
        for (int j = 0; j < st.nr; ++j) {
          out[idx++] = T_cv[static_cast<std::size_t>(j)];
        }
      }
    }
  };
  auto scatter_T = [&](const std::vector<Real>& in) {
    std::size_t idx = 0;
    for (std::size_t e = 0; e < seg_state_.size(); ++e) {
      const auto& spec = network_.segments()[e];
      auto& st = seg_state_[e];
      for (int i = 0; i < st.ns; ++i) {
        auto& cv = st.cvs[static_cast<std::size_t>(i)];
        const Real xi = (static_cast<Real>(i) + 0.5) / static_cast<Real>(st.ns);
        const Real f_A = spec.section.area_scale(xi);
        const Real p_loc = std::max(cv.pressure, 0.0);
        Real T_max_cv = 0.0;
        Real mdot_T_sum = 0.0;
        Real mdot_sum = 0.0;
        Real area_T_sum = 0.0;
        Real area_sum = 0.0;
        for (int j = 0; j < st.nr; ++j) {
          const std::size_t ju = static_cast<std::size_t>(j);
          const Real Tv = clamp_real(in[idx++], 200.0, 1500.0);
          cv.T[ju] = Tv;
          T_max_cv = std::max(T_max_cv, Tv);
          const Real ra = cv.r_faces[ju];
          const Real rb = cv.r_faces[ju + 1];
          const Real Aj = f_A * kPi * (rb * rb - ra * ra);
          const Real mj = material_.density(Tv, p_loc) * std::abs(cv.u[ju]) * Aj;
          mdot_T_sum += mj * Tv;
          mdot_sum += mj;
          area_T_sum += Aj * Tv;
          area_sum += Aj;
        }
        cv.bulk_temp = (mdot_sum > 1e-24) ? (mdot_T_sum / mdot_sum)
                                          : (area_T_sum / std::max(area_sum, 1e-30));
        cv.max_temp = T_max_cv;
        cv.centerline_temp =
            (spec.section.type == CrossSectionType::Annular) ? T_max_cv : cv.T.front();
        update_cv_frozen_fraction(static_cast<Index>(e), i);
      }
    }
  };

  const Real omega_cfg = clamp_real(config_.temp_under_relaxation, 0.1, 1.0);
  Real omega_aitken = omega_cfg;
  Real prev_f_norm2 = std::numeric_limits<Real>::max();
  bool have_prev = false;

  for (int it = 0; it < config_.max_coupling_iters; ++it) {
    c_iters = it + 1;
    const std::vector<Real> prev_Q = seg_Q_;
    const Real prev_pin = nodal_p_[static_cast<std::size_t>(network_.inlet_node_id())];

    int net_iters = 0;
    const bool flow_ok = solve_network_flow(net_iters, last_mass_err);
    total_net_iters += net_iters;

    gather_T(x_curr);
    (void)solve_network_energy(dt, steady);

    // Unrelaxed fixed-point residual f_curr = G(x_curr) - x_curr
    Real unrelaxed_max_dT = 0.0;
    Real f_norm2 = 0.0;
    {
      std::size_t idx = 0;
      for (const auto& st : seg_state_) {
        for (int i = 0; i < st.ns; ++i) {
          const auto& T_cv = st.cvs[static_cast<std::size_t>(i)].T;
          for (int j = 0; j < st.nr; ++j) {
            const Real r_ij = (T_cv[static_cast<std::size_t>(j)] - x_curr[idx]) / omega_cfg;
            f_curr[idx] = r_ij;
            unrelaxed_max_dT = std::max(unrelaxed_max_dT, std::abs(r_ij));
            f_norm2 += r_ij * r_ij;
            ++idx;
          }
        }
      }
    }

    Real max_dQ_rel = 0.0;
    for (std::size_t e = 0; e < seg_Q_.size(); ++e) {
      const Real denom = std::max(std::abs(seg_Q_[e]), 1e-18);
      max_dQ_rel = std::max(max_dQ_rel, std::abs(seg_Q_[e] - prev_Q[e]) / denom);
    }
    const Real p_in = nodal_p_[static_cast<std::size_t>(network_.inlet_node_id())];
    const Real dp_in_rel = std::abs(p_in - prev_pin) / std::max(std::abs(p_in), 1.0);

    if (flow_ok && unrelaxed_max_dT <= config_.temp_abs_tol &&
        max_dQ_rel <= std::max(config_.flow_rel_tol * 100.0, 1e-6) &&
        dp_in_rel <= 1e-5) {
      int final_net_iters = 0;
      solve_network_flow(final_net_iters, last_mass_err);
      total_net_iters += final_net_iters;
      converged = true;
      break;
    }

    // Residual-safeguarded Aitken Delta^2 update: accelerates slow smooth contraction
    // (omega up to 4.0) while immediately damping any overshoot across T_no_flow / Tait kinks.
    if (have_prev && total_shells > 0) {
      if (f_norm2 > prev_f_norm2 * 1.05) {
        // Overshoot detected: damp back gently to kill oscillations
        omega_aitken = std::min(0.6, omega_cfg);
      } else {
        Real num = 0.0;
        Real den = 0.0;
        for (std::size_t idx = 0; idx < total_shells; ++idx) {
          const Real df = f_curr[idx] - f_prev[idx];
          num += f_prev[idx] * df;
          den += df * df;
        }
        if (den > 1e-24) {
          const Real omega_cand = -omega_aitken * (num / den);
          omega_aitken = clamp_real(omega_cand, 0.3, 4.0);
        } else {
          omega_aitken = omega_cfg;
        }
      }

      std::vector<Real> x_next(total_shells, 0.0);
      for (std::size_t idx = 0; idx < total_shells; ++idx) {
        x_next[idx] = x_curr[idx] + omega_aitken * f_curr[idx];
      }
      scatter_T(x_next);
    }

    f_prev = f_curr;
    prev_f_norm2 = f_norm2;
    have_prev = true;
  }

  build_result(converged, c_iters, total_net_iters, last_mass_err);
  return last_result_;
}

RunnerNetworkResult RunnerNetworkSolver::solve_isothermal_steady() {
  return run_coupled_solve(0.0, true, true);
}

RunnerNetworkResult RunnerNetworkSolver::solve_steady() {
  return run_coupled_solve(0.0, true, false);
}

RunnerNetworkResult RunnerNetworkSolver::step(Real dt) {
  if (dt <= 0.0) {
    throw std::invalid_argument("RunnerNetworkSolver::step: dt must be positive");
  }
  return run_coupled_solve(dt, false, false);
}

}  // namespace openmold::runners
