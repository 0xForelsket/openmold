#include <openmold/cooling/cht_solver.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace openmold::cooling {

namespace {

constexpr Real kStefanBoltzmann = 5.670374419e-8;

std::pair<int32_t, int32_t> canonical_pair(int32_t a, int32_t b) noexcept {
  return (a <= b) ? std::make_pair(a, b) : std::make_pair(b, a);
}

/// Interpolate coolant bulk temperature T_coolant(s) along a PipeNetwork segment
/// by projecting a 3D boundary face centroid onto the segment axis.
Real interpolate_pipe_coolant_temp(const PipeNetwork& net,
                                   const PipeNetworkResult& res,
                                   Index seg_id,
                                   const Vec3& pt) {
  if (seg_id < 0 || seg_id >= net.num_segments() ||
      seg_id >= static_cast<Index>(res.segments.size())) {
    return 313.15;
  }
  const auto& seg = net.segments()[seg_id];
  const auto& sr = res.segments[seg_id];
  if (sr.axial_T_K.empty()) return sr.temp_mean_K;
  if (sr.axial_T_K.size() == 1) return sr.axial_T_K[0];

  const Vec3 p0 = net.nodes()[seg.node_start].position;
  const Vec3 p1 = net.nodes()[seg.node_end].position;
  const Vec3 d = p1 - p0;
  const Real len2 = norm2(d);
  Real frac = 0.5;
  if (len2 > 1e-24) {
    frac = std::clamp(dot(pt - p0, d) / len2, 0.0, 1.0);
  }
  // axial_T_K is ordered along flow direction (start->end if Q>=0, end->start if Q<0).
  if (sr.flow_rate_m3s < 0.0) {
    frac = 1.0 - frac;
  }
  const Real pos = frac * static_cast<Real>(sr.axial_T_K.size() - 1);
  const size_t i0 = static_cast<size_t>(std::floor(pos));
  const size_t i1 = std::min(i0 + 1, sr.axial_T_K.size() - 1);
  const Real t = pos - static_cast<Real>(i0);
  return (1.0 - t) * sr.axial_T_K[i0] + t * sr.axial_T_K[i1];
}

}  // namespace

CHTSolver::CHTSolver(const mesh::HybridMesh& mesh) : mesh_(mesh) {
  cache_.n_cells = mesh.num_cells();
  cache_.n_faces = mesh.num_faces();
  if (cache_.n_cells <= 0 || cache_.n_faces <= 0) {
    throw std::runtime_error("CHTSolver requires a finalized non-empty HybridMesh");
  }

  auto copy_view = [](const auto& dev_view, auto& vec) {
    auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dev_view);
    vec.resize(h.extent(0));
    for (size_t i = 0; i < vec.size(); ++i) vec[i] = h(i);
  };

  copy_view(mesh.cell_face_offsets, cache_.cf_off);
  copy_view(mesh.cell_faces, cache_.cf_ids);
  copy_view(mesh.cell_face_signs, cache_.cf_sgn);
  copy_view(mesh.face_owner, cache_.f_own);
  copy_view(mesh.face_neighbor, cache_.f_nei);
  copy_view(mesh.face_patch, cache_.f_pat);
  copy_view(mesh.face_cx, cache_.f_cx);
  copy_view(mesh.face_cy, cache_.f_cy);
  copy_view(mesh.face_cz, cache_.f_cz);
  copy_view(mesh.face_area, cache_.f_area);
  copy_view(mesh.face_delta_mag, cache_.f_dmag);
  copy_view(mesh.face_dist, cache_.f_dist);
  copy_view(mesh.face_weight, cache_.f_w);
  copy_view(mesh.face_kx, cache_.f_kx);
  copy_view(mesh.face_ky, cache_.f_ky);
  copy_view(mesh.face_kz, cache_.f_kz);

  Real max_k_ratio = 0.0;
  for (Index f = 0; f < cache_.n_faces; ++f) {
    const Real kmag = std::sqrt(cache_.f_kx[f] * cache_.f_kx[f] +
                                cache_.f_ky[f] * cache_.f_ky[f] +
                                cache_.f_kz[f] * cache_.f_kz[f]);
    max_k_ratio = std::max(max_k_ratio, kmag / std::max(cache_.f_area[f], 1e-30));
  }
  cache_.has_nonortho = (max_k_ratio > 1e-10);

  cell_regions_.assign(cache_.n_cells, 0);
  materials_[0] = ThermalMaterial::p20_steel();
}

void CHTSolver::set_region_material(int32_t region_id, const ThermalMaterial& mat) {
  if (mat.k <= 0.0 || mat.rho <= 0.0 || mat.cp <= 0.0) {
    throw std::invalid_argument("CHTSolver::set_region_material requires strictly positive k, rho, cp");
  }
  materials_[region_id] = mat;
}

void CHTSolver::set_cell_regions(std::vector<int32_t> cell_region_ids) {
  if (static_cast<Index>(cell_region_ids.size()) != cache_.n_cells) {
    throw std::invalid_argument("CHTSolver::set_cell_regions size mismatch with mesh cells");
  }
  cell_regions_ = std::move(cell_region_ids);
}

void CHTSolver::assign_region_by_predicate(int32_t region_id,
                                           const std::function<bool(const Vec3&)>& pred) {
  const auto& cx = mesh_.host_cell_cx();
  const auto& cy = mesh_.host_cell_cy();
  const auto& cz = mesh_.host_cell_cz();
  for (Index c = 0; c < cache_.n_cells; ++c) {
    if (pred(Vec3{cx[c], cy[c], cz[c]})) {
      cell_regions_[c] = region_id;
    }
  }
}

void CHTSolver::set_interface_contact_resistance(int32_t region_a,
                                                 int32_t region_b,
                                                 Real R_c_m2K_W) {
  if (R_c_m2K_W < 0.0) {
    throw std::invalid_argument("Contact resistance R_c must be non-negative");
  }
  contact_resistances_[canonical_pair(region_a, region_b)] = R_c_m2K_W;
}

void CHTSolver::set_patch_bc(int32_t patch_id, ThermalPatchBC bc) {
  patch_bcs_[patch_id] = std::move(bc);
}

void CHTSolver::set_patch_bc(const std::string& patch_name, ThermalPatchBC bc) {
  const int32_t pid = mesh_.patch_id(patch_name);
  if (pid < 0) {
    throw std::invalid_argument("CHTSolver::set_patch_bc unknown patch: " + patch_name);
  }
  patch_bcs_[pid] = std::move(bc);
}

void CHTSolver::set_volumetric_source(std::vector<Real> q_vol_W_m3) {
  if (!q_vol_W_m3.empty() && static_cast<Index>(q_vol_W_m3.size()) != cache_.n_cells) {
    throw std::invalid_argument("CHTSolver::set_volumetric_source size mismatch");
  }
  vol_source_ = std::move(q_vol_W_m3);
}

Real CHTSolver::lookup_contact_resistance(int32_t ra, int32_t rb) const noexcept {
  if (ra == rb) return 0.0;
  auto it = contact_resistances_.find(canonical_pair(ra, rb));
  return (it != contact_resistances_.end()) ? it->second : 0.0;
}

const ThermalMaterial& CHTSolver::region_material(int32_t rid) const {
  auto it = materials_.find(rid);
  if (it == materials_.end()) {
    throw std::runtime_error("CHTSolver missing material for region_id " + std::to_string(rid));
  }
  return it->second;
}

std::pair<Real, Real> CHTSolver::evaluate_robin_face(const ThermalPatchBC& bc,
                                                     const Vec3& face_centroid,
                                                     Real T_cell_est,
                                                     const PipeNetwork* pipe_net,
                                                     const PipeNetworkResult* pipe_state) const {
  if (bc.type == ThermalBCType::PipeCoupled) {
    if (!pipe_net || !pipe_state || bc.pipe_segment_id < 0 ||
        bc.pipe_segment_id >= static_cast<Index>(pipe_state->segments.size())) {
      return {bc.htc, bc.temperature_K};
    }
    const Real h_c = pipe_state->segments[bc.pipe_segment_id].htc_W_m2K;
    const Real T_c = interpolate_pipe_coolant_temp(*pipe_net, *pipe_state, bc.pipe_segment_id,
                                                   face_centroid);
    return {h_c, T_c};
  }

  Real h = bc.htc;
  Real T_inf = bc.temperature_K;
  if (bc.robin_fn) {
    std::tie(h, T_inf) = bc.robin_fn(face_centroid);
  }
  if (bc.emissivity > 0.0 && T_cell_est > 1.0) {
    const Real h_rad = bc.emissivity * kStefanBoltzmann *
                       (T_cell_est * T_cell_est + T_inf * T_inf) * (T_cell_est + T_inf);
    h += h_rad;
  }
  return {h, T_inf};
}

void CHTSolver::assemble_system(linalg::CSRMatrix<Real>& A,
                                std::vector<Real>& rhs,
                                const std::vector<Real>* T_old,
                                Real dt_s,
                                const PipeNetwork* pipe_net,
                                const PipeNetworkResult* pipe_state,
                                Real extra_polymer_mold_Rc,
                                int32_t polymer_region_id) const {
  const Index n = cache_.n_cells;
  const auto& c_vol = mesh_.host_cell_volumes();

  // Pre-fetch per-cell conductivity and thermal capacity.
  std::vector<Real> k_cell(n), rho_cp_cell(n);
  for (Index c = 0; c < n; ++c) {
    const auto& m = region_material(cell_regions_[c]);
    k_cell[c] = m.k;
    rho_cp_cell[c] = m.rho * m.cp;
  }

  std::vector<Offset> rp(n + 1, 0);
  std::vector<Index> ci;
  std::vector<Real> val;
  ci.reserve(static_cast<size_t>(n) * 7);
  val.reserve(static_cast<size_t>(n) * 7);
  rhs.assign(n, 0.0);

  std::vector<std::pair<Index, Real>> row_entries;
  row_entries.reserve(16);

  for (Index c = 0; c < n; ++c) {
    row_entries.clear();
    Real diag = 0.0;
    Real rhs_c = 0.0;

    if (dt_s > 0.0 && T_old != nullptr) {
      const Real cap = rho_cp_cell[c] * c_vol[c] / dt_s;
      diag += cap;
      rhs_c += cap * (*T_old)[c];
    }
    if (!vol_source_.empty()) {
      rhs_c += vol_source_[c] * c_vol[c];
    }

    const int32_t rc = cell_regions_[c];
    const Real kc = k_cell[c];
    const Real T_est = (T_old != nullptr) ? (*T_old)[c] : 333.15;

    for (Offset k = cache_.cf_off[c]; k < cache_.cf_off[c + 1]; ++k) {
      const Index fid = cache_.cf_ids[k];
      const Index own = cache_.f_own[fid];
      const Index nei = cache_.f_nei[fid];
      const Real area = cache_.f_area[fid];
      // Exact orthogonal normal distance: d_perp = A_f * d_f / |Delta_f|.
      const Real d_perp =
          area * cache_.f_dist[fid] / std::max(cache_.f_dmag[fid], 1e-30);

      if (nei >= 0) {
        const Index other = (own == c) ? nei : own;
        const int32_t ro = cell_regions_[other];

        // face_weight g_f = d_N / (d_P + d_N) where P = owner, N = neighbor.
        const Real g_f = cache_.f_w[fid];
        const Real d_own = (1.0 - g_f) * d_perp;
        const Real d_nei = g_f * d_perp;

        const Real k_own = k_cell[own];
        const Real k_nei = k_cell[nei];

        Real R_c = lookup_contact_resistance(rc, ro);
        if (extra_polymer_mold_Rc > 0.0 && polymer_region_id >= 0 &&
            ((rc == polymer_region_id) != (ro == polymer_region_id))) {
          R_c += extra_polymer_mold_Rc;
        }

        // Series thermal resistance across heterogeneous interface:
        //   R''_tot = d_own / k_own + R_c + d_nei / k_nei
        // When R_c = 0, this reduces identically to weighted harmonic mean conductivity!
        const Real R_tot = (d_own / k_own) + R_c + (d_nei / k_nei);
        const Real trans = area / std::max(R_tot, 1e-30);
        diag += trans;
        row_entries.push_back({other, -trans});
      } else {
        const int32_t pid = cache_.f_pat[fid];
        auto it = patch_bcs_.find(pid);
        if (it == patch_bcs_.end()) continue;
        const auto& bc = it->second;
        const Vec3 fc{cache_.f_cx[fid], cache_.f_cy[fid], cache_.f_cz[fid]};

        if (bc.type == ThermalBCType::Dirichlet) {
          const Real Tb = bc.temp_fn ? bc.temp_fn(fc) : bc.temperature_K;
          const Real trans = kc * area / std::max(d_perp, 1e-30);
          diag += trans;
          rhs_c += trans * Tb;
        } else if (bc.type == ThermalBCType::Neumann) {
          const Real q_in = bc.flux_fn ? bc.flux_fn(fc) : bc.heat_flux_in;
          rhs_c += q_in * area;
        } else if (bc.type == ThermalBCType::Robin || bc.type == ThermalBCType::PipeCoupled) {
          const auto [h_eff, T_inf] =
              evaluate_robin_face(bc, fc, T_est, pipe_net, pipe_state);
          if (h_eff > 1e-30) {
            // Exact series combination of half-cell conduction + convective film resistance:
            //   U_b = 1 / (d_perp / k_c + 1 / h_eff)
            const Real U_b = 1.0 / (d_perp / kc + 1.0 / h_eff);
            const Real trans = U_b * area;
            diag += trans;
            rhs_c += trans * T_inf;
          }
        }
      }
    }

    row_entries.push_back({c, diag});
    std::sort(row_entries.begin(), row_entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [col, v] : row_entries) {
      if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[c] && ci.back() == col) {
        val.back() += v;
      } else {
        ci.push_back(col);
        val.push_back(v);
      }
    }
    rp[c + 1] = static_cast<Offset>(ci.size());
    rhs[c] = rhs_c;
  }

  A = linalg::CSRMatrix<Real>::from_host(n, n, rp, ci, val);
}

CHTSolveResult CHTSolver::solve_steady(const CHTOptions& opts,
                                       const PipeNetwork* pipe_net,
                                       const PipeNetworkResult* pipe_state) const {
  const Index n = cache_.n_cells;
  linalg::CSRMatrix<Real> A;
  std::vector<Real> h_rhs;
  assemble_system(A, h_rhs, nullptr, 0.0, pipe_net, pipe_state);

  View1D<Real> b("cht_rhs", n);
  View1D<Real> x("cht_T", n);
  auto b_m = Kokkos::create_mirror_view(b);
  for (Index c = 0; c < n; ++c) b_m(c) = h_rhs[c];
  Kokkos::deep_copy(b, b_m);
  linalg::fill(x, 323.15);

  linalg::AnisotropicAMG<Real> amg(A, opts.amg_opts);
  auto sr = linalg::solve_pcg(A, b, x, amg, opts.pcg_opts);
  int total_iters = sr.iterations;

  // Deferred over-relaxed non-orthogonal cross-diffusion correction for non-orthogonal (tet) meshes.
  if (cache_.has_nonortho && opts.nonortho_correctors > 0) {
    const auto& c_cx = mesh_.host_cell_cx();
    const auto& c_cy = mesh_.host_cell_cy();
    const auto& c_cz = mesh_.host_cell_cz();
    std::vector<Real> k_cell(n);
    for (Index c = 0; c < n; ++c) k_cell[c] = region_material(cell_regions_[c]).k;

    std::vector<Real> T_cur(n);
    View1D<Real> b_corr("cht_rhs_corr", n);
    auto b_corr_m = Kokkos::create_mirror_view(b_corr);

    for (int corr_it = 0; corr_it < opts.nonortho_correctors; ++corr_it) {
      auto x_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, x);
      for (Index c = 0; c < n; ++c) T_cur[c] = x_h(c);

      // Weighted least-squares cell gradients (region-local to avoid smearing across R_c jumps).
      // Uses scale-invariant determinant check + Tikhonov minimum-norm fallback so corner/interface
      // tetrahedra with < 3 non-coplanar neighbors never divide by near-zero floating-point noise!
      std::vector<Vec3> grad(n, Vec3{0.0, 0.0, 0.0});
      for (Index c = 0; c < n; ++c) {
        Real m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
        Real r0 = 0, r1 = 0, r2 = 0;
        int n_samples = 0;
        const Vec3 xc{c_cx[c], c_cy[c], c_cz[c]};
        const Real Tc = T_cur[c];
        const Real kc = k_cell[c];
        for (Offset k = cache_.cf_off[c]; k < cache_.cf_off[c + 1]; ++k) {
          const Index fid = cache_.cf_ids[k];
          const Index own = cache_.f_own[fid];
          const Index nei = cache_.f_nei[fid];
          Vec3 dr{};
          Real dT = 0.0;
          if (nei >= 0) {
            const Index other = (own == c) ? nei : own;
            if (cell_regions_[other] != cell_regions_[c]) continue;
            dr = Vec3{c_cx[other], c_cy[other], c_cz[other]} - xc;
            dT = T_cur[other] - Tc;
          } else {
            const int32_t pid = cache_.f_pat[fid];
            auto it = patch_bcs_.find(pid);
            if (it == patch_bcs_.end()) continue;
            const auto& bc = it->second;
            const Vec3 xf{cache_.f_cx[fid], cache_.f_cy[fid], cache_.f_cz[fid]};
            if (bc.type == ThermalBCType::Dirichlet) {
              const Real Tb = bc.temp_fn ? bc.temp_fn(xf) : bc.temperature_K;
              dr = xf - xc;
              dT = Tb - Tc;
            } else if (bc.type == ThermalBCType::Robin || bc.type == ThermalBCType::PipeCoupled) {
              const auto [h_eff, T_inf] =
                  evaluate_robin_face(bc, xf, Tc, pipe_net, pipe_state);
              if (h_eff <= 1e-30) continue;
              const Real area = cache_.f_area[fid];
              const Real d_perp =
                  area * cache_.f_dist[fid] / std::max(cache_.f_dmag[fid], 1e-30);
              const Real U_b = 1.0 / (d_perp / kc + 1.0 / h_eff);
              const Real Tw = Tc - U_b * (Tc - T_inf) * (d_perp / kc);
              dr = xf - xc;
              dT = Tw - Tc;
            } else {
              continue;
            }
          }
          const Real d2 = norm2(dr);
          if (d2 <= 1e-30) continue;
          const Real w = 1.0 / d2;
          m00 += w * dr.x * dr.x;
          m01 += w * dr.x * dr.y;
          m02 += w * dr.x * dr.z;
          m11 += w * dr.y * dr.y;
          m12 += w * dr.y * dr.z;
          m22 += w * dr.z * dr.z;
          r0 += w * dr.x * dT;
          r1 += w * dr.y * dT;
          r2 += w * dr.z * dT;
          ++n_samples;
        }
        if (n_samples == 0) continue;

        auto solve_sym3 = [](Real a00, Real a01, Real a02, Real a11, Real a12, Real a22,
                             Real b0, Real b1, Real b2, Vec3& out) -> bool {
          const Real c00 = a11 * a22 - a12 * a12;
          const Real c01 = a02 * a12 - a01 * a22;
          const Real c02 = a01 * a12 - a02 * a11;
          const Real c11 = a00 * a22 - a02 * a02;
          const Real c12 = a01 * a02 - a00 * a12;
          const Real c22 = a00 * a11 - a01 * a01;
          const Real det = a00 * c00 + a01 * c01 + a02 * c02;
          const Real tr3 = (a00 + a11 + a22) / 3.0;
          if (det <= 1e-4 * tr3 * tr3 * tr3) return false;
          out = Vec3{(c00 * b0 + c01 * b1 + c02 * b2) / det,
                     (c01 * b0 + c11 * b1 + c12 * b2) / det,
                     (c02 * b0 + c12 * b1 + c22 * b2) / det};
          return true;
        };

        Vec3 g_cell{0.0, 0.0, 0.0};
        if (n_samples >= 3 && solve_sym3(m00, m01, m02, m11, m12, m22, r0, r1, r2, g_cell)) {
          grad[c] = g_cell;
        } else {
          // Minimum-norm Tikhonov regularization for under-determined boundary/interface tets:
          // recovers exact gradient along sampled directions and zeroes unconstrained normals.
          const Real eps = 1e-2 * std::max((m00 + m11 + m22) / 3.0, 1.0);
          if (solve_sym3(m00 + eps, m01, m02, m11 + eps, m12, m22 + eps, r0, r1, r2, g_cell)) {
            grad[c] = g_cell;
          }
        }
      }

      for (Index c = 0; c < n; ++c) {
        Real corr = 0.0;
        for (Offset k = cache_.cf_off[c]; k < cache_.cf_off[c + 1]; ++k) {
          const Index fid = cache_.cf_ids[k];
          const Vec3 kf{cache_.f_kx[fid], cache_.f_ky[fid], cache_.f_kz[fid]};
          if (norm2(kf) <= 1e-30) continue;
          const Index own = cache_.f_own[fid];
          const Index nei = cache_.f_nei[fid];
          const Real sgn = static_cast<Real>(cache_.cf_sgn[k]);
          if (nei >= 0) {
            if (cell_regions_[own] != cell_regions_[nei]) continue;
            const Real g = cache_.f_w[fid];
            const Vec3 gf = g * grad[own] + (1.0 - g) * grad[nei];
            corr += sgn * k_cell[own] * dot(kf, gf);
          } else {
            const int32_t pid = cache_.f_pat[fid];
            auto it = patch_bcs_.find(pid);
            if (it == patch_bcs_.end()) continue;
            const auto& bc = it->second;
            if (bc.type == ThermalBCType::Dirichlet) {
              corr += sgn * k_cell[own] * dot(kf, grad[own]);
            } else if (bc.type == ThermalBCType::Robin || bc.type == ThermalBCType::PipeCoupled) {
              const Vec3 xf{cache_.f_cx[fid], cache_.f_cy[fid], cache_.f_cz[fid]};
              const auto [h_eff, T_inf] =
                  evaluate_robin_face(bc, xf, T_cur[own], pipe_net, pipe_state);
              (void)T_inf;
              if (h_eff > 1e-30) {
                const Real area = cache_.f_area[fid];
                const Real d_perp =
                    area * cache_.f_dist[fid] / std::max(cache_.f_dmag[fid], 1e-30);
                const Real kc = k_cell[own];
                const Real factor = h_eff / (h_eff + kc / std::max(d_perp, 1e-30));
                corr += sgn * factor * kc * dot(kf, grad[own]);
              }
            }
          }
        }
        b_corr_m(c) = h_rhs[c] + corr;
      }
      Kokkos::deep_copy(b_corr, b_corr_m);
      sr = linalg::solve_pcg(A, b_corr, x, amg, opts.pcg_opts);
      total_iters += sr.iterations;
    }
  }

  CHTSolveResult res;
  res.converged = sr.converged;
  res.linear_iterations = total_iters;
  res.coupling_iterations = 1;
  res.relative_residual = sr.relative_residual;
  res.temperature = x;
  res.host_temperature.resize(n);
  auto x_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, x);
  res.min_temp_K = std::numeric_limits<Real>::max();
  res.max_temp_K = std::numeric_limits<Real>::lowest();
  for (Index c = 0; c < n; ++c) {
    res.host_temperature[c] = x_h(c);
    res.min_temp_K = std::min(res.min_temp_K, x_h(c));
    res.max_temp_K = std::max(res.max_temp_K, x_h(c));
  }
  return res;
}

CHTSolveResult CHTSolver::solve_coupled_steady(const PipeNetwork& pipe_net,
                                               const CoolantProperties& fluid,
                                               PipeNetworkResult& pipe_result,
                                               const CHTOptions& opts,
                                               const PipeNetworkOptions& pipe_opts) const {
  // 1. Solve cooling circuit hydraulics once (incompressible coolant).
  std::vector<SegmentThermalLoad> loads(pipe_net.num_segments());
  for (auto& ld : loads) {
    ld.mode = SegmentThermalLoad::Mode::PrescribedHeatLoad;
    ld.heat_load_W = 0.0;
  }
  pipe_result = pipe_net.solve(fluid, loads, pipe_opts);

  CHTSolveResult cht_res;
  int total_lin_iters = 0;

  for (int it = 1; it <= opts.max_pipe_coupling_iters; ++it) {
    cht_res = solve_steady(opts, &pipe_net, &pipe_result);
    total_lin_iters += cht_res.linear_iterations;

    // Accumulate heat leaving the mold into each coupled pipe segment.
    std::vector<Real> seg_Q_W(pipe_net.num_segments(), 0.0);
    for (const auto& [pid, bc] : patch_bcs_) {
      if (bc.type != ThermalBCType::PipeCoupled) continue;
      if (bc.pipe_segment_id < 0 || bc.pipe_segment_id >= pipe_net.num_segments()) continue;
      const auto summary = compute_patch_summary(cht_res.host_temperature, pid, &pipe_net, &pipe_result);
      // summary.total_heat_in_W is heat entering mold -> negative is heat absorbed by coolant!
      seg_Q_W[bc.pipe_segment_id] += -summary.total_heat_in_W;
    }

    std::vector<Real> prev_T_mean(pipe_net.num_segments(), 0.0);
    for (Index e = 0; e < pipe_net.num_segments(); ++e) {
      prev_T_mean[e] = pipe_result.segments[e].temp_mean_K;
      loads[e].heat_load_W = seg_Q_W[e];
    }
    pipe_net.solve_thermal(fluid, loads, pipe_result, pipe_opts);

    Real max_dT = 0.0;
    for (Index e = 0; e < pipe_net.num_segments(); ++e) {
      max_dT = std::max(max_dT, std::abs(pipe_result.segments[e].temp_mean_K - prev_T_mean[e]));
    }
    cht_res.coupling_iterations = it;
    cht_res.linear_iterations = total_lin_iters;
    if (max_dT <= opts.pipe_coupling_tol_K) {
      break;
    }
  }
  return cht_res;
}

linalg::SolveResult CHTSolver::step_transient(std::vector<Real>& T_host,
                                              Real dt_s,
                                              const CHTOptions& opts,
                                              const PipeNetwork* pipe_net,
                                              const PipeNetworkResult* pipe_state,
                                              Real extra_polymer_mold_Rc,
                                              int32_t polymer_region_id) const {
  const Index n = cache_.n_cells;
  if (static_cast<Index>(T_host.size()) != n) {
    throw std::invalid_argument("CHTSolver::step_transient T_host size mismatch");
  }
  if (dt_s <= 0.0) {
    throw std::invalid_argument("CHTSolver::step_transient requires positive dt_s");
  }

  linalg::CSRMatrix<Real> A;
  std::vector<Real> h_rhs;
  assemble_system(A, h_rhs, &T_host, dt_s, pipe_net, pipe_state, extra_polymer_mold_Rc,
                  polymer_region_id);

  View1D<Real> b("cht_tr_rhs", n);
  View1D<Real> x("cht_tr_T", n);
  auto b_m = Kokkos::create_mirror_view(b);
  auto x_m = Kokkos::create_mirror_view(x);
  for (Index c = 0; c < n; ++c) {
    b_m(c) = h_rhs[c];
    x_m(c) = T_host[c];
  }
  Kokkos::deep_copy(b, b_m);
  Kokkos::deep_copy(x, x_m);

  linalg::AnisotropicAMG<Real> amg(A, opts.amg_opts);
  const auto sr = linalg::solve_pcg(A, b, x, amg, opts.pcg_opts);

  Kokkos::deep_copy(x_m, x);
  for (Index c = 0; c < n; ++c) T_host[c] = x_m(c);
  return sr;
}

std::vector<Index> CHTSolver::mold_cell_indices(int32_t polymer_region_id) const {
  std::vector<Index> ids;
  ids.reserve(cache_.n_cells);
  for (Index c = 0; c < cache_.n_cells; ++c) {
    if (cell_regions_[c] != polymer_region_id) ids.push_back(c);
  }
  return ids;
}

std::vector<Real> CHTSolver::run_molding_cycle(const std::vector<Real>& T_mold_start,
                                               const MoldingCycleSpec& cycle_spec,
                                               const CHTOptions& opts,
                                               const PipeNetwork* pipe_net,
                                               const PipeNetworkResult* pipe_state) const {
  const auto mold_ids = mold_cell_indices(cycle_spec.polymer_region_id);
  if (T_mold_start.size() != mold_ids.size()) {
    throw std::invalid_argument(
        "CHTSolver::run_molding_cycle T_mold_start size mismatch with mold cells");
  }

  const Index n = cache_.n_cells;
  std::vector<Real> T(n, cycle_spec.melt_temp_K);
  for (size_t i = 0; i < mold_ids.size(); ++i) {
    T[mold_ids[i]] = T_mold_start[i];
  }

  // --- Phase 1: Closed Mold (Polymer + Mold CHT) ---
  // Reuse the SPD matrix and AnisotropicAMG hierarchy across constant-dt substeps whenever
  // the air-gap state does not change!
  if (cycle_spec.t_closed_s > 0.0 && cycle_spec.n_steps_closed > 0) {
    const Real dt = cycle_spec.t_closed_s / static_cast<Real>(cycle_spec.n_steps_closed);
    const auto& c_vol = mesh_.host_cell_volumes();
    std::vector<Real> cap(n);
    for (Index c = 0; c < n; ++c) {
      const auto& m = region_material(cell_regions_[c]);
      cap[c] = m.rho * m.cp * c_vol[c] / dt;
    }

    // Check if any boundary patch uses nonlinear radiation (requires reassembly per step).
    bool has_rad_bc = false;
    for (const auto& [pid, bc] : patch_bcs_) {
      if (bc.type == ThermalBCType::Robin && bc.emissivity > 0.0) has_rad_bc = true;
    }

    linalg::CSRMatrix<Real> A_cached;
    std::unique_ptr<linalg::AnisotropicAMG<Real>> amg_cached;
    std::vector<Real> base_rhs;
    bool cached_airgap_state = false;
    bool has_cache = false;

    View1D<Real> b_dev("cht_cyc_b", n);
    View1D<Real> x_dev("cht_cyc_x", n);
    auto b_m = Kokkos::create_mirror_view(b_dev);
    auto x_m = Kokkos::create_mirror_view(x_dev);

    Real t_cur = 0.0;
    for (int s = 0; s < cycle_spec.n_steps_closed; ++s) {
      const bool airgap_on =
          (cycle_spec.airgap_Rc > 0.0) && (t_cur + 0.5 * dt >= cycle_spec.t_airgap_onset_s);
      const Real extra_Rc = airgap_on ? cycle_spec.airgap_Rc : 0.0;

      if (has_rad_bc || !has_cache || airgap_on != cached_airgap_state) {
        std::vector<Real> zero_T(n, 0.0);
        assemble_system(A_cached, base_rhs, has_rad_bc ? &T : &zero_T, dt, pipe_net, pipe_state,
                        extra_Rc, cycle_spec.polymer_region_id);
        if (has_rad_bc) {
          // Strip cap*T so base_rhs holds only boundary/source terms.
          for (Index c = 0; c < n; ++c) base_rhs[c] -= cap[c] * T[c];
        }
        amg_cached = std::make_unique<linalg::AnisotropicAMG<Real>>(A_cached, opts.amg_opts);
        cached_airgap_state = airgap_on;
        has_cache = true;
      }

      for (Index c = 0; c < n; ++c) {
        b_m(c) = base_rhs[c] + cap[c] * T[c];
        x_m(c) = T[c];
      }
      Kokkos::deep_copy(b_dev, b_m);
      Kokkos::deep_copy(x_dev, x_m);
      linalg::solve_pcg(A_cached, b_dev, x_dev, *amg_cached, opts.pcg_opts);
      Kokkos::deep_copy(x_m, x_dev);
      for (Index c = 0; c < n; ++c) T[c] = x_m(c);
      t_cur += dt;
    }
  }

  // --- Phase 2: Open Mold (Mold-Only Cells; Cavity Interface Exposed to Ambient Air + Radiation) ---
  const Index n_mold = static_cast<Index>(mold_ids.size());
  if (cycle_spec.t_open_s > 0.0 && cycle_spec.n_steps_open > 0 && n_mold > 0) {
    const Real dt = cycle_spec.t_open_s / static_cast<Real>(cycle_spec.n_steps_open);
    const auto& c_vol = mesh_.host_cell_volumes();

    std::vector<Index> full_to_mold(n, -1);
    for (Index i = 0; i < n_mold; ++i) full_to_mold[mold_ids[i]] = i;

    std::vector<Real> k_cell(n), rho_cp_cell(n);
    for (Index c = 0; c < n; ++c) {
      const auto& m = region_material(cell_regions_[c]);
      k_cell[c] = m.k;
      rho_cp_cell[c] = m.rho * m.cp;
    }

    View1D<Real> b_dev("cht_open_b", n_mold);
    View1D<Real> x_dev("cht_open_x", n_mold);
    auto b_m = Kokkos::create_mirror_view(b_dev);
    auto x_m = Kokkos::create_mirror_view(x_dev);

    for (int s = 0; s < cycle_spec.n_steps_open; ++s) {
      std::vector<Offset> rp(n_mold + 1, 0);
      std::vector<Index> ci;
      std::vector<Real> val;
      ci.reserve(static_cast<size_t>(n_mold) * 7);
      val.reserve(static_cast<size_t>(n_mold) * 7);
      std::vector<std::pair<Index, Real>> row_entries;
      row_entries.reserve(16);

      for (Index mi = 0; mi < n_mold; ++mi) {
        const Index c = mold_ids[mi];
        row_entries.clear();
        const Real cap = rho_cp_cell[c] * c_vol[c] / dt;
        Real diag = cap;
        Real rhs_c = cap * T[c];
        if (!vol_source_.empty()) rhs_c += vol_source_[c] * c_vol[c];

        const int32_t rc = cell_regions_[c];
        const Real kc = k_cell[c];

        for (Offset k = cache_.cf_off[c]; k < cache_.cf_off[c + 1]; ++k) {
          const Index fid = cache_.cf_ids[k];
          const Index own = cache_.f_own[fid];
          const Index nei = cache_.f_nei[fid];
          const Real area = cache_.f_area[fid];
          const Real d_perp =
              area * cache_.f_dist[fid] / std::max(cache_.f_dmag[fid], 1e-30);

          if (nei >= 0) {
            const Index other = (own == c) ? nei : own;
            const Index mj = full_to_mold[other];
            if (mj >= 0) {
              const Real g_f = cache_.f_w[fid];
              const Real d_own = (1.0 - g_f) * d_perp;
              const Real d_nei = g_f * d_perp;
              const Real R_c = lookup_contact_resistance(rc, cell_regions_[other]);
              const Real R_tot = (d_own / k_cell[own]) + R_c + (d_nei / k_cell[nei]);
              const Real trans = area / std::max(R_tot, 1e-30);
              diag += trans;
              row_entries.push_back({mj, -trans});
            } else {
              // Interface with ejected polymer -> open-mold convection + linearized radiation!
              const Real g_f = cache_.f_w[fid];
              const Real d_mold = (own == c) ? ((1.0 - g_f) * d_perp) : (g_f * d_perp);
              const Real Ts = T[c];
              const Real Ta = cycle_spec.ambient_temp_K;
              const Real h_rad = cycle_spec.open_emissivity * kStefanBoltzmann *
                                 (Ts * Ts + Ta * Ta) * (Ts + Ta);
              const Real h_open = cycle_spec.open_conv_htc + h_rad;
              if (h_open > 1e-30) {
                const Real U_b = 1.0 / (d_mold / kc + 1.0 / h_open);
                const Real trans = U_b * area;
                diag += trans;
                rhs_c += trans * Ta;
              }
            }
          } else {
            const int32_t pid = cache_.f_pat[fid];
            auto it = patch_bcs_.find(pid);
            if (it == patch_bcs_.end()) continue;
            const auto& bc = it->second;
            const Vec3 fc{cache_.f_cx[fid], cache_.f_cy[fid], cache_.f_cz[fid]};
            if (bc.type == ThermalBCType::Dirichlet) {
              const Real Tb = bc.temp_fn ? bc.temp_fn(fc) : bc.temperature_K;
              const Real trans = kc * area / std::max(d_perp, 1e-30);
              diag += trans;
              rhs_c += trans * Tb;
            } else if (bc.type == ThermalBCType::Neumann) {
              const Real q_in = bc.flux_fn ? bc.flux_fn(fc) : bc.heat_flux_in;
              rhs_c += q_in * area;
            } else if (bc.type == ThermalBCType::Robin || bc.type == ThermalBCType::PipeCoupled) {
              const auto [h_eff, T_inf] =
                  evaluate_robin_face(bc, fc, T[c], pipe_net, pipe_state);
              if (h_eff > 1e-30) {
                const Real U_b = 1.0 / (d_perp / kc + 1.0 / h_eff);
                const Real trans = U_b * area;
                diag += trans;
                rhs_c += trans * T_inf;
              }
            }
          }
        }

        row_entries.push_back({mi, diag});
        std::sort(row_entries.begin(), row_entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [col, v] : row_entries) {
          if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[mi] && ci.back() == col) {
            val.back() += v;
          } else {
            ci.push_back(col);
            val.push_back(v);
          }
        }
        rp[mi + 1] = static_cast<Offset>(ci.size());
        b_m(mi) = rhs_c;
        x_m(mi) = T[c];
      }

      auto A_open = linalg::CSRMatrix<Real>::from_host(n_mold, n_mold, rp, ci, val);
      Kokkos::deep_copy(b_dev, b_m);
      Kokkos::deep_copy(x_dev, x_m);
      linalg::AnisotropicAMG<Real> amg_open(A_open, opts.amg_opts);
      linalg::solve_pcg(A_open, b_dev, x_dev, amg_open, opts.pcg_opts);
      Kokkos::deep_copy(x_m, x_dev);
      for (Index mi = 0; mi < n_mold; ++mi) T[mold_ids[mi]] = x_m(mi);
    }
  }

  std::vector<Real> T_mold_out(mold_ids.size());
  for (size_t i = 0; i < mold_ids.size(); ++i) {
    T_mold_out[i] = T[mold_ids[i]];
  }
  return T_mold_out;
}

PatchThermalSummary CHTSolver::compute_patch_summary(const std::vector<Real>& T_host,
                                                     int32_t patch_id,
                                                     const PipeNetwork* pipe_net,
                                                     const PipeNetworkResult* pipe_state) const {
  PatchThermalSummary out;
  out.min_surface_temp_K = std::numeric_limits<Real>::max();
  out.max_surface_temp_K = std::numeric_limits<Real>::lowest();

  ThermalPatchBC bc;
  auto it = patch_bcs_.find(patch_id);
  if (it != patch_bcs_.end()) bc = it->second;

  Real T_area_sum = 0.0;
  for (Index fid = mesh_.num_interior_faces(); fid < cache_.n_faces; ++fid) {
    if (cache_.f_pat[fid] != patch_id) continue;
    const Index own = cache_.f_own[fid];
    const Real kc = region_material(cell_regions_[own]).k;
    const Real area = cache_.f_area[fid];
    const Real d_perp = area * cache_.f_dist[fid] / std::max(cache_.f_dmag[fid], 1e-30);
    const Vec3 fc{cache_.f_cx[fid], cache_.f_cy[fid], cache_.f_cz[fid]};
    const Real Tc = T_host[own];

    Real Tw = Tc;
    Real q_in = 0.0;
    if (bc.type == ThermalBCType::Dirichlet) {
      Tw = bc.temp_fn ? bc.temp_fn(fc) : bc.temperature_K;
      q_in = kc * (Tw - Tc) / std::max(d_perp, 1e-30);
    } else if (bc.type == ThermalBCType::Neumann) {
      q_in = bc.flux_fn ? bc.flux_fn(fc) : bc.heat_flux_in;
      Tw = Tc + q_in * d_perp / kc;
    } else if (bc.type == ThermalBCType::Robin || bc.type == ThermalBCType::PipeCoupled) {
      const auto [h_eff, T_inf] = evaluate_robin_face(bc, fc, Tc, pipe_net, pipe_state);
      if (h_eff > 1e-30) {
        const Real U_b = 1.0 / (d_perp / kc + 1.0 / h_eff);
        const Real q_out = U_b * (Tc - T_inf);
        q_in = -q_out;
        Tw = Tc - q_out * d_perp / kc;
      }
    }

    out.face_ids.push_back(fid);
    out.face_surface_temp_K.push_back(Tw);
    out.face_flux_in_W_m2.push_back(q_in);
    out.area_m2 += area;
    T_area_sum += Tw * area;
    out.total_heat_in_W += q_in * area;
    out.min_surface_temp_K = std::min(out.min_surface_temp_K, Tw);
    out.max_surface_temp_K = std::max(out.max_surface_temp_K, Tw);
  }

  if (out.area_m2 > 1e-30) {
    out.mean_surface_temp_K = T_area_sum / out.area_m2;
    out.mean_flux_in_W_m2 = out.total_heat_in_W / out.area_m2;
  } else {
    out.min_surface_temp_K = 0.0;
    out.max_surface_temp_K = 0.0;
  }
  return out;
}

PatchThermalSummary CHTSolver::compute_patch_summary(const std::vector<Real>& T_host,
                                                     const std::string& patch_name,
                                                     const PipeNetwork* pipe_net,
                                                     const PipeNetworkResult* pipe_state) const {
  const int32_t pid = mesh_.patch_id(patch_name);
  if (pid < 0) {
    throw std::invalid_argument("CHTSolver::compute_patch_summary unknown patch: " + patch_name);
  }
  return compute_patch_summary(T_host, pid, pipe_net, pipe_state);
}

InterfaceThermalSummary CHTSolver::compute_interface_summary(const std::vector<Real>& T_host,
                                                             int32_t region_a,
                                                             int32_t region_b) const {
  InterfaceThermalSummary out;
  const Real R_c = lookup_contact_resistance(region_a, region_b);
  Real sum_Ta = 0.0, sum_Tb = 0.0;

  for (Index fid = 0; fid < mesh_.num_interior_faces(); ++fid) {
    const Index own = cache_.f_own[fid];
    const Index nei = cache_.f_nei[fid];
    const int32_t ro = cell_regions_[own];
    const int32_t rn = cell_regions_[nei];
    if (!((ro == region_a && rn == region_b) || (ro == region_b && rn == region_a))) {
      continue;
    }

    const Real area = cache_.f_area[fid];
    const Real d_perp = area * cache_.f_dist[fid] / std::max(cache_.f_dmag[fid], 1e-30);
    const Real g_f = cache_.f_w[fid];
    const Real d_own = (1.0 - g_f) * d_perp;
    const Real d_nei = g_f * d_perp;
    const Real k_own = region_material(ro).k;
    const Real k_nei = region_material(rn).k;

    const Real R_tot = (d_own / k_own) + R_c + (d_nei / k_nei);
    const Real q_own_to_nei = (T_host[own] - T_host[nei]) / std::max(R_tot, 1e-30);
    const Real T_face_own = T_host[own] - q_own_to_nei * (d_own / k_own);
    const Real T_face_nei = T_host[nei] + q_own_to_nei * (d_nei / k_nei);

    const Real q_a_to_b = (ro == region_a) ? q_own_to_nei : -q_own_to_nei;
    const Real T_a = (ro == region_a) ? T_face_own : T_face_nei;
    const Real T_b = (ro == region_a) ? T_face_nei : T_face_own;

    ++out.num_faces;
    out.area_m2 += area;
    sum_Ta += T_a * area;
    sum_Tb += T_b * area;
    out.total_heat_a_to_b_W += q_a_to_b * area;
  }

  if (out.area_m2 > 1e-30) {
    out.mean_temp_region_a_K = sum_Ta / out.area_m2;
    out.mean_temp_region_b_K = sum_Tb / out.area_m2;
    out.mean_temp_jump_K = out.mean_temp_region_a_K - out.mean_temp_region_b_K;
    out.mean_flux_a_to_b_W_m2 = out.total_heat_a_to_b_W / out.area_m2;
  }
  return out;
}

}  // namespace openmold::cooling
