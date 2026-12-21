#include <openmold/specialty/multishot.hpp>

#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/linalg/smoothers.hpp>
#include <openmold/linalg/sparse_matrix.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace openmold::specialty {

namespace {

constexpr Real R_GAS_MS = 8.314462618;

struct ThermalTriple {
  Real rho{1000.0};
  Real cp{2000.0};
  Real k{0.2};
};

ThermalTriple eval_domain_thermal(const ShotDomainSpec& dom, Real T) {
  if (dom.role == DomainRole::Insert || dom.override_thermal) {
    return {
        std::max(dom.rho_const, 1e-3),
        std::max(dom.cp_const, 1e-3),
        std::max(dom.k_const, 1e-6),
    };
  }
  return {
      std::max(dom.material.density(T, 0.0), 1e-3),
      std::max(dom.material.cp(T), 1e-3),
      std::max(dom.material.thermal_conductivity(T), 1e-6),
  };
}

}  // namespace

VoigtMat66 make_isotropic_stiffness_voigt(Real E, Real nu) {
  VoigtMat66 C{};
  C.fill(0.0);
  const Real nu_c = std::clamp(nu, -0.99, 0.4995);
  const Real factor = E / ((1.0 + nu_c) * (1.0 - 2.0 * nu_c));
  const Real c11 = factor * (1.0 - nu_c);
  const Real c12 = factor * nu_c;
  const Real c44 = E / (2.0 * (1.0 + nu_c));

  C[0 * 6 + 0] = c11;
  C[0 * 6 + 1] = c12;
  C[0 * 6 + 2] = c12;
  C[1 * 6 + 0] = c12;
  C[1 * 6 + 1] = c11;
  C[1 * 6 + 2] = c12;
  C[2 * 6 + 0] = c12;
  C[2 * 6 + 1] = c12;
  C[2 * 6 + 2] = c11;
  C[3 * 6 + 3] = c44;
  C[4 * 6 + 4] = c44;
  C[5 * 6 + 5] = c44;
  return C;
}

MultiShotOrchestrator::MultiShotOrchestrator(
    const mesh::HybridMesh& mesh,
    std::vector<int32_t> cell_domain_ids,
    std::vector<ShotDomainSpec> domains)
    : mesh_(mesh), cell_domain_id_(std::move(cell_domain_ids)), domains_(std::move(domains)) {
  if (static_cast<Index>(cell_domain_id_.size()) != mesh_.num_cells()) {
    throw std::invalid_argument(
        "MultiShotOrchestrator: cell_domain_ids size must equal mesh.num_cells()");
  }
  if (domains_.empty()) {
    throw std::invalid_argument("MultiShotOrchestrator: at least one ShotDomainSpec is required");
  }

  // Extract all inter-domain interface faces from HybridMesh interior faces
  const Index n_int = mesh_.num_interior_faces();
  auto f_own = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_owner);
  auto f_nei = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_neighbor);
  auto f_area = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_area);
  auto f_cx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_cx);
  auto f_cy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_cy);
  auto f_cz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_cz);
  auto f_sx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_sx);
  auto f_sy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_sy);
  auto f_sz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_sz);

  for (Index fid = 0; fid < n_int; ++fid) {
    const Index own = f_own(fid);
    const Index nei = f_nei(fid);
    if (nei < 0) continue;
    const int32_t d_own = cell_domain_id_[own];
    const int32_t d_nei = cell_domain_id_[nei];
    if (d_own != d_nei) {
      InterDomainInterfaceFace iface;
      iface.face_id = fid;
      iface.owner_cell = own;
      iface.neighbor_cell = nei;
      iface.owner_domain = d_own;
      iface.neighbor_domain = d_nei;
      iface.area = f_area(fid);
      iface.centroid = Vec3{f_cx(fid), f_cy(fid), f_cz(fid)};
      const Real inv_a = (iface.area > 1e-30) ? (1.0 / iface.area) : 0.0;
      iface.normal = Vec3{f_sx(fid) * inv_a, f_sy(fid) * inv_a, f_sz(fid) * inv_a};
      interface_faces_.push_back(iface);
    }
  }
}

int MultiShotOrchestrator::domain_index(int32_t domain_id) const {
  for (size_t i = 0; i < domains_.size(); ++i) {
    if (domains_[i].domain_id == domain_id) return static_cast<int>(i);
  }
  return -1;
}

const ShotDomainSpec* MultiShotOrchestrator::find_domain(int32_t domain_id) const {
  const int idx = domain_index(domain_id);
  return (idx >= 0) ? &domains_[idx] : nullptr;
}

MultiShotResult MultiShotOrchestrator::run(const MultiShotSolverOptions& opts) const {
  MultiShotResult result{};
  const Index n_cells = mesh_.num_cells();
  const int n_doms = static_cast<int>(domains_.size());

  // Map every cell to its domain index in domains_
  std::vector<int> cell_dom_idx(n_cells, -1);
  for (Index c = 0; c < n_cells; ++c) {
    const int idx = domain_index(cell_domain_id_[c]);
    if (idx < 0) {
      throw std::invalid_argument(
          "MultiShotOrchestrator: cell references unknown domain_id");
    }
    cell_dom_idx[c] = idx;
  }

  // Mirror mesh topology & geometry to host for implicit CHT CSR assembly
  auto cf_off = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.cell_face_offsets);
  auto cf_ids = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.cell_faces);
  auto f_own = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_owner);
  auto f_nei = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_neighbor);
  auto f_area = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_area);
  auto f_cx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_cx);
  auto f_cy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_cy);
  auto f_cz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh_.face_cz);

  const auto& c_vol = mesh_.host_cell_volumes();
  const auto& c_cx = mesh_.host_cell_cx();
  const auto& c_cy = mesh_.host_cell_cy();
  const auto& c_cz = mesh_.host_cell_cz();

  // Order polymer shots by ascending injection_order
  std::vector<int> polymer_shot_indices;
  std::vector<uint8_t> domain_active(n_doms, uint8_t{0});
  for (int i = 0; i < n_doms; ++i) {
    if (domains_[i].role == DomainRole::Insert) {
      domain_active[i] = uint8_t{1};
    } else {
      polymer_shot_indices.push_back(i);
    }
  }
  std::sort(polymer_shot_indices.begin(), polymer_shot_indices.end(), [&](int a, int b) {
    if (domains_[a].injection_order != domains_[b].injection_order) {
      return domains_[a].injection_order < domains_[b].injection_order;
    }
    return domains_[a].domain_id < domains_[b].domain_id;
  });

  // Per-cell thermal & mechanical inheritance state
  std::vector<Real> T_cell(n_cells, opts.T_final_ambient);
  std::vector<Real> T_max_cell(n_cells, 0.0);
  std::vector<Real> T_overmold_peak(n_cells, 0.0);  // Peak T reached AFTER a shot finished its own stage
  std::vector<Real> T_freeze_cell(n_cells, opts.T_final_ambient);
  std::vector<uint8_t> cell_remelted(n_cells, uint8_t{0});
  std::vector<Real> cell_remelt_time(n_cells, 0.0);
  std::vector<VoigtVec6> sigma0_cell(n_cells, VoigtVec6{0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

  // Initialize pre-placed inserts to their preheat temperature
  for (Index c = 0; c < n_cells; ++c) {
    const auto& d = domains_[cell_dom_idx[c]];
    if (d.role == DomainRole::Insert) {
      T_cell[c] = d.T_init;
      T_max_cell[c] = d.T_init;
      T_freeze_cell[c] = d.T_init;
    }
  }

  // Per-interface-face healing integral D_h and peak interface temperature
  const size_t n_ifaces = interface_faces_.size();
  std::vector<Real> iface_healing_Dh(n_ifaces, 0.0);
  std::vector<Real> iface_peak_T(n_ifaces, 0.0);

  // Reusable Kokkos Views for PCG solves
  View1D<Real> d_T("multishot_T", n_cells);
  View1D<Real> d_rhs("multishot_rhs", n_cells);
  auto h_T_view = Kokkos::create_mirror_view(d_T);
  auto h_rhs_view = Kokkos::create_mirror_view(d_rhs);

  // Pre-allocate assembly buffers
  std::vector<Offset> rp(n_cells + 1, 0);
  std::vector<Index> ci;
  std::vector<Real> val;
  ci.reserve(static_cast<size_t>(n_cells) * 8);
  val.reserve(static_cast<size_t>(n_cells) * 8);
  std::vector<std::pair<Index, Real>> row_entries;
  row_entries.reserve(16);

  Real elapsed_time = 0.0;
  bool all_converged = true;

  // Helper lambda: run one implicit CHT stage (fill/pack/cool or transfer)
  auto run_cht_stage = [&](const std::string& stage_name,
                           int32_t current_shot_order,
                           int active_shot_dom_idx,
                           Real duration,
                           Real dt_target,
                           bool is_transfer) {
    if (duration <= 0.0) return;
    const int n_steps = std::max(1, static_cast<int>(std::ceil(duration / std::max(dt_target, 1e-6))));
    const Real dt = duration / static_cast<Real>(n_steps);
    int stage_iters = 0;

    const auto& stage_dom = domains_[active_shot_dom_idx];

    for (int step = 0; step < n_steps; ++step) {
      const std::vector<Real> T_prev = T_cell;

      // Evaluate current thermal properties per cell
      std::vector<ThermalTriple> props(n_cells);
      for (Index c = 0; c < n_cells; ++c) {
        if (domain_active[cell_dom_idx[c]]) {
          props[c] = eval_domain_thermal(domains_[cell_dom_idx[c]], T_prev[c]);
        }
      }

      // Assemble symmetric positive-definite Backward-Euler CHT matrix
      ci.clear();
      val.clear();
      rp[0] = 0;

      for (Index c = 0; c < n_cells; ++c) {
        const int di = cell_dom_idx[c];
        if (!domain_active[di]) {
          ci.push_back(c);
          val.push_back(1.0);
          rp[c + 1] = static_cast<Offset>(ci.size());
          h_rhs_view(c) = T_prev[c];
          h_T_view(c) = T_prev[c];
          continue;
        }

        row_entries.clear();
        const auto& dom_c = domains_[di];
        const Real cap = props[c].rho * props[c].cp * c_vol[c] / dt;
        Real diag = cap;
        Real rhs_c = cap * T_prev[c];

        const Vec3 xc{c_cx[c], c_cy[c], c_cz[c]};
        const Real h_env = is_transfer ? dom_c.h_transfer_ambient : stage_dom.h_mold_wall;
        const Real T_env = is_transfer ? dom_c.T_ambient : stage_dom.T_mold_wall;

        for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
          const Index fid = cf_ids(k);
          const Index own = f_own(fid);
          const Index nei = f_nei(fid);
          const Real Af = f_area(fid);
          const Vec3 xf{f_cx(fid), f_cy(fid), f_cz(fid)};
          const Real d_c = std::max(norm(xf - xc), 1e-12);

          if (nei >= 0) {
            const Index other = (own == c) ? nei : own;
            const int dj = cell_dom_idx[other];
            if (domain_active[dj]) {
              const Vec3 xo{c_cx[other], c_cy[other], c_cz[other]};
              const Real d_o = std::max(norm(xf - xo), 1e-12);
              Real Rc = 0.0;
              if (di != dj) {
                Rc = std::max(
                    dom_c.interface_contact_resistance,
                    domains_[dj].interface_contact_resistance);
              }
              // Exact harmonic-weighted interface conductance
              const Real Gf = Af / (d_c / props[c].k + d_o / props[other].k + Rc);
              diag += Gf;
              row_entries.push_back({other, -Gf});
            } else {
              // Interface to an inactive future-shot domain: exposed to air during transfer,
              // or shut-off mold insert wall during current shot fill/pack
              const Real inv_h = (h_env > 1e-12) ? (1.0 / h_env) : 1e12;
              const Real G_ext = Af / (d_c / props[c].k + inv_h);
              diag += G_ext;
              rhs_c += G_ext * T_env;
            }
          } else {
            // Exterior mold/ambient boundary face
            const Real inv_h = (h_env > 1e-12) ? (1.0 / h_env) : 1e12;
            const Real G_bc = Af / (d_c / props[c].k + inv_h);
            diag += G_bc;
            rhs_c += G_bc * T_env;
          }
        }

        row_entries.push_back({c, diag});
        std::sort(row_entries.begin(), row_entries.end(), [](const auto& a, const auto& b) {
          return a.first < b.first;
        });

        for (const auto& [col, v] : row_entries) {
          if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[c] && ci.back() == col) {
            val.back() += v;
          } else {
            ci.push_back(col);
            val.push_back(v);
          }
        }
        rp[c + 1] = static_cast<Offset>(ci.size());
        h_rhs_view(c) = rhs_c;
        h_T_view(c) = T_prev[c];
      }

      auto A = linalg::CSRMatrix<Real>::from_host(n_cells, n_cells, rp, ci, val);
      Kokkos::deep_copy(d_rhs, h_rhs_view);
      Kokkos::deep_copy(d_T, h_T_view);

      linalg::SolverOptions sopts;
      sopts.max_iters = opts.pcg_max_iters;
      sopts.rel_tol = opts.pcg_rel_tol;
      sopts.abs_tol = 1e-14;

      linalg::SolveResult sres{};
      if (opts.use_amg_preconditioner && n_cells >= 256) {
        linalg::AnisotropicAMG<Real> amg(A);
        sres = linalg::solve_pcg(A, d_rhs, d_T, amg, sopts);
      } else {
        linalg::L1JacobiSmoother<Real> jac(A, 2, 1.0);
        sres = linalg::solve_pcg(A, d_rhs, d_T, jac, sopts);
      }
      stage_iters += sres.iterations;
      if (!sres.converged) all_converged = false;

      Kokkos::deep_copy(h_T_view, d_T);
      for (Index c = 0; c < n_cells; ++c) {
        if (!domain_active[cell_dom_idx[c]]) continue;
        T_cell[c] = h_T_view(c);
        if (T_cell[c] > T_max_cell[c]) T_max_cell[c] = T_cell[c];
      }

      // Update remelt tracking, interfacial reptation healing, and residual-stress inheritance
      for (Index c = 0; c < n_cells; ++c) {
        const int di = cell_dom_idx[c];
        if (!domain_active[di]) continue;
        const auto& dom = domains_[di];
        if (dom.role != DomainRole::PolymerShot) continue;

        const bool is_prior_shot = (!is_transfer && dom.injection_order < current_shot_order);
        if (is_prior_shot) {
          if (T_cell[c] > T_overmold_peak[c]) {
            T_overmold_peak[c] = T_cell[c];
          }
          if (T_cell[c] > dom.T_melt_remelt) {
            // Substrate cell remelted during overmolding: relax frozen-in prior residual stress!
            cell_remelted[c] = uint8_t{1};
            cell_remelt_time[c] += dt;
            sigma0_cell[c] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            T_freeze_cell[c] = dom.T_no_flow;
            continue;
          }
        }

        // Accumulate constrained in-mold residual stress when cooling below T_no_flow
        if (T_cell[c] < dom.T_no_flow) {
          const Real T_hi = std::min(T_prev[c], dom.T_no_flow);
          const Real dT_solid = T_cell[c] - T_hi;
          if (dT_solid < 0.0) {
            const Real T_mid = 0.5 * (T_hi + T_cell[c]);
            const Real w_solid = std::clamp((dom.T_no_flow - T_mid) / 40.0, 0.25, 1.0);
            const Real biaxial_mod = dom.mechanics.E / std::max(1.0 - dom.mechanics.nu, 0.1);
            const Real dsig =
                -dom.mechanics.residual_stress_constraint * w_solid * biaxial_mod *
                dom.mechanics.cte * dT_solid;
            sigma0_cell[c][0] += dsig;
            sigma0_cell[c][1] += dsig;
            sigma0_cell[c][2] += 0.15 * dsig;
          }
        }
      }

      // Track live interfacial temperature & Wool-O'Connor reptation bonding across active shot interfaces
      if (!is_transfer) {
        for (size_t idx = 0; idx < n_ifaces; ++idx) {
          const auto& iface = interface_faces_[idx];
          const int do_i = domain_index(iface.owner_domain);
          const int dn_i = domain_index(iface.neighbor_domain);
          if (!domain_active[do_i] || !domain_active[dn_i]) continue;

          const auto& dom_o = domains_[do_i];
          const auto& dom_n = domains_[dn_i];
          if (dom_o.role != DomainRole::PolymerShot || dom_n.role != DomainRole::PolymerShot) {
            continue;
          }

          const bool o_is_sub = (dom_o.injection_order < current_shot_order &&
                                 dom_n.injection_order == current_shot_order);
          const bool n_is_sub = (dom_n.injection_order < current_shot_order &&
                                 dom_o.injection_order == current_shot_order);
          if (!o_is_sub && !n_is_sub) continue;

          const Index c_sub = o_is_sub ? iface.owner_cell : iface.neighbor_cell;
          const Index c_ovr = o_is_sub ? iface.neighbor_cell : iface.owner_cell;
          const auto& dom_sub = o_is_sub ? dom_o : dom_n;

          const Real d_sub =
              std::max(norm(iface.centroid - Vec3{c_cx[c_sub], c_cy[c_sub], c_cz[c_sub]}), 1e-12);
          const Real d_ovr =
              std::max(norm(iface.centroid - Vec3{c_cx[c_ovr], c_cy[c_ovr], c_cz[c_ovr]}), 1e-12);
          const Real g_sub = props[c_sub].k / d_sub;
          const Real g_ovr = props[c_ovr].k / d_ovr;
          const Real T_int = (g_sub * T_cell[c_sub] + g_ovr * T_cell[c_ovr]) /
                             std::max(g_sub + g_ovr, 1e-30);

          if (T_int > iface_peak_T[idx]) iface_peak_T[idx] = T_int;

          // Reptation thermal healing active whenever interface exceeds substrate T_no_flow
          if (T_int > dom_sub.T_no_flow) {
            const Real arrh = (dom_sub.E_reptation / R_GAS_MS) *
                              (1.0 / T_int - 1.0 / std::max(dom_sub.T_melt_remelt, 1.0));
            const Real tau_rep = std::max(
                dom_sub.tau_reptation_ref * std::exp(std::clamp(arrh, -30.0, 30.0)), 1e-6);
            iface_healing_Dh[idx] += dt / tau_rep;
          }
        }
      }

      elapsed_time += dt;
    }

    // Collect stage temperature summary across active cells
    MultiShotStageSummary sum;
    sum.stage_name = stage_name;
    sum.active_shot_order = current_shot_order;
    sum.duration_s = duration;
    sum.elapsed_time_s = elapsed_time;
    sum.total_linear_iters = stage_iters;
    sum.min_active_T_K = std::numeric_limits<Real>::max();
    sum.max_active_T_K = std::numeric_limits<Real>::lowest();
    Real sum_vol = 0.0;
    Real sum_Tv = 0.0;
    for (Index c = 0; c < n_cells; ++c) {
      if (!domain_active[cell_dom_idx[c]]) continue;
      sum.min_active_T_K = std::min(sum.min_active_T_K, T_cell[c]);
      sum.max_active_T_K = std::max(sum.max_active_T_K, T_cell[c]);
      sum_vol += c_vol[c];
      sum_Tv += T_cell[c] * c_vol[c];
    }
    sum.mean_active_T_K = (sum_vol > 0.0) ? (sum_Tv / sum_vol) : 0.0;
    result.stages.push_back(std::move(sum));
  };

  // Execute ordered shot sequence: Shot 1 -> Transfer 1 -> Shot 2 -> Transfer 2 -> ... -> Shot K
  for (size_t s = 0; s < polymer_shot_indices.size(); ++s) {
    const int di = polymer_shot_indices[s];
    const auto& shot = domains_[di];

    // Activate this shot domain and initialize to its melt injection temperature
    domain_active[di] = uint8_t{1};
    for (Index c = 0; c < n_cells; ++c) {
      if (cell_dom_idx[c] == di) {
        T_cell[c] = shot.T_init;
        T_max_cell[c] = shot.T_init;
        T_freeze_cell[c] = shot.T_no_flow;
      }
    }

    // Active fill + pack + in-mold cooling with live CHT across all active domains
    const std::string fill_label =
        shot.name.empty() ? ("shot_" + std::to_string(shot.injection_order) + "_fill_pack")
                          : (shot.name + "_fill_pack");
    run_cht_stage(
        fill_label, shot.injection_order, di, shot.t_fill_pack, opts.dt_fill_pack, false);

    // Mold-rotation / transfer cooling between this shot and the next shot
    const bool has_next_shot = (s + 1 < polymer_shot_indices.size());
    if (has_next_shot && shot.t_transfer_after > 0.0) {
      const std::string xfer_label =
          shot.name.empty() ? ("shot_" + std::to_string(shot.injection_order) + "_transfer")
                            : (shot.name + "_transfer");
      run_cht_stage(
          xfer_label, shot.injection_order, di, shot.t_transfer_after, opts.dt_transfer, true);
    }
  }

  // Compute interfacial remelt depth & Wool-O'Connor bonding metrics for every (substrate, overmold) pair
  std::map<std::pair<int32_t, int32_t>, std::vector<size_t>> pair_ifaces;
  for (size_t idx = 0; idx < n_ifaces; ++idx) {
    const auto& iface = interface_faces_[idx];
    const int do_i = domain_index(iface.owner_domain);
    const int dn_i = domain_index(iface.neighbor_domain);
    if (domains_[do_i].role != DomainRole::PolymerShot ||
        domains_[dn_i].role != DomainRole::PolymerShot) {
      continue;
    }
    if (domains_[do_i].injection_order < domains_[dn_i].injection_order) {
      pair_ifaces[{iface.owner_domain, iface.neighbor_domain}].push_back(idx);
    } else if (domains_[dn_i].injection_order < domains_[do_i].injection_order) {
      pair_ifaces[{iface.neighbor_domain, iface.owner_domain}].push_back(idx);
    }
  }

  // Track interface-adjacent bonding index per cell (used if CohesivePenalty bond model is active)
  std::vector<Real> cell_bond_factor(n_cells, 1.0);

  for (const auto& [pair_ids, face_indices] : pair_ifaces) {
    const int32_t sub_id = pair_ids.first;
    const int32_t ovr_id = pair_ids.second;
    const auto& sub_dom = *find_domain(sub_id);

    InterfacialRemeltMetrics m{};
    m.substrate_domain_id = sub_id;
    m.overmold_domain_id = ovr_id;
    m.interface_face_count = static_cast<Index>(face_indices.size());

    Real remelted_area = 0.0;
    Real bond_area_sum = 0.0;
    for (size_t idx : face_indices) {
      const auto& iface = interface_faces_[idx];
      m.interface_area_m2 += iface.area;
      m.peak_interface_T_K = std::max(m.peak_interface_T_K, iface_peak_T[idx]);
      if (iface_peak_T[idx] > sub_dom.T_melt_remelt) {
        remelted_area += iface.area;
      }
      const Real B_face = std::min(1.0, std::pow(std::max(iface_healing_Dh[idx], 0.0), 0.25));
      bond_area_sum += iface.area * B_face;
    }
    if (m.interface_area_m2 > 1e-30) {
      m.remelted_interface_fraction = remelted_area / m.interface_area_m2;
      m.bonding_index = bond_area_sum / m.interface_area_m2;
    }

    // Distance from each substrate cell centroid to nearest interface face centroid
    std::vector<std::pair<Real, Real>> dist_peakT;
    for (Index c = 0; c < n_cells; ++c) {
      if (cell_domain_id_[c] != sub_id) continue;
      const Vec3 xc{c_cx[c], c_cy[c], c_cz[c]};
      Real d_min = std::numeric_limits<Real>::max();
      for (size_t idx : face_indices) {
        const Real d = norm(xc - interface_faces_[idx].centroid);
        if (d < d_min) d_min = d;
      }
      dist_peakT.push_back({d_min, T_overmold_peak[c]});
      if (cell_remelted[c]) {
        ++m.remelted_cell_count;
        m.remelted_volume_m3 += c_vol[c];
        m.max_remelt_depth_m = std::max(m.max_remelt_depth_m, d_min);
      }
    }
    if (m.interface_area_m2 > 1e-30) {
      m.volume_avg_remelt_depth_m = m.remelted_volume_m3 / m.interface_area_m2;
    }

    // Sub-cell isotherm remelt depth: linear interpolation of T_peak(d) = T_melt_remelt
    if (m.peak_interface_T_K > sub_dom.T_melt_remelt && !dist_peakT.empty()) {
      std::sort(dist_peakT.begin(), dist_peakT.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
      });
      Real d_prev = 0.0;
      Real T_prev_iso = m.peak_interface_T_K;
      Real iso_depth = m.volume_avg_remelt_depth_m;
      bool found = false;
      for (const auto& [d_cur, T_cur] : dist_peakT) {
        if (T_cur <= sub_dom.T_melt_remelt) {
          const Real denom = T_prev_iso - T_cur;
          if (denom > 1e-12) {
            const Real frac = (T_prev_iso - sub_dom.T_melt_remelt) / denom;
            iso_depth = d_prev + std::clamp(frac, 0.0, 1.0) * (d_cur - d_prev);
          } else {
            iso_depth = d_prev;
          }
          found = true;
          break;
        }
        d_prev = d_cur;
        T_prev_iso = T_cur;
      }
      if (!found) {
        // Entire substrate exceeded T_melt_remelt
        iso_depth = dist_peakT.back().first;
      }
      m.isotherm_remelt_depth_m = std::max(iso_depth, 0.0);
    }

    if (opts.bond_model == InterfaceBondModel::CohesivePenalty) {
      const Real scale = opts.cohesive_min_stiffness_ratio +
                         (1.0 - opts.cohesive_min_stiffness_ratio) * m.bonding_index;
      for (size_t idx : face_indices) {
        const auto& iface = interface_faces_[idx];
        cell_bond_factor[iface.owner_cell] = std::min(cell_bond_factor[iface.owner_cell], scale);
        cell_bond_factor[iface.neighbor_cell] =
            std::min(cell_bond_factor[iface.neighbor_cell], scale);
      }
    }

    result.interface_metrics.push_back(m);
  }

  // Build combined multi-material residual-stress & stiffness inheritance for core/fem warpage
  auto& wp = result.warpage_input;
  wp.cell_C.resize(n_cells);
  wp.cell_eps0.resize(n_cells);
  wp.cell_sigma0 = sigma0_cell;
  wp.cell_domain_id = cell_domain_id_;
  wp.cell_T_final = T_cell;
  wp.cell_T_max = T_max_cell;
  wp.cell_T_freeze = T_freeze_cell;
  wp.cell_remelted = cell_remelted;
  wp.cell_remelt_time = cell_remelt_time;

  for (Index c = 0; c < n_cells; ++c) {
    const auto& dom = domains_[cell_dom_idx[c]];
    const Real E_eff = dom.mechanics.E * cell_bond_factor[c];
    wp.cell_C[c] = make_isotropic_stiffness_voigt(E_eff, dom.mechanics.nu);

    const Real dT_warp = opts.T_final_ambient - T_freeze_cell[c];
    const Real eps_iso =
        dom.mechanics.cte * dT_warp +
        (1.0 / 3.0) * (dom.mechanics.cure_shrinkage_vol + dom.mechanics.cryst_shrinkage_vol);
    wp.cell_eps0[c] = {eps_iso, eps_iso, eps_iso, 0.0, 0.0, 0.0};
  }

  result.converged = all_converged;
  result.total_cycle_time_s = elapsed_time;
  return result;
}

}  // namespace openmold::specialty
