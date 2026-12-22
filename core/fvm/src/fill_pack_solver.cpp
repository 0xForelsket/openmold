#include <openmold/fvm/fill_pack_solver.hpp>

#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/linalg/smoothers.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>

namespace openmold::fvm {

namespace {

constexpr Real kPi = 3.14159265358979323846;
constexpr Real kAirCp = 1005.0;  // [J/(kg*K)]
constexpr Real kAirK = 0.026;    // [W/(m*K)]

inline Vec3 solve_wlsq_3x3(
    Real m00, Real m01, Real m02, Real m11, Real m12, Real m22, Real r0, Real r1, Real r2) {
  const Real trace = m00 + m11 + m22;
  if (trace <= 1e-30) return Vec3{0.0, 0.0, 0.0};

  // Decouple any truly degenerate axis (e.g., 1-cell-thick 1D/2D stencils) without perturbing active axes.
  const Real deg_tol = 1e-12 * trace;
  if (m00 <= deg_tol) {
    m00 = 1.0;
    m01 = 0.0;
    m02 = 0.0;
    r0 = 0.0;
  }
  if (m11 <= deg_tol) {
    m11 = 1.0;
    m01 = 0.0;
    m12 = 0.0;
    r1 = 0.0;
  }
  if (m22 <= deg_tol) {
    m22 = 1.0;
    m02 = 0.0;
    m12 = 0.0;
    r2 = 0.0;
  }

  const Real c00 = m11 * m22 - m12 * m12;
  const Real c01 = m02 * m12 - m01 * m22;
  const Real c02 = m01 * m12 - m02 * m11;
  const Real c11 = m00 * m22 - m02 * m02;
  const Real c12 = m01 * m02 - m00 * m12;
  const Real c22 = m00 * m11 - m01 * m01;
  const Real det = m00 * c00 + m01 * c01 + m02 * c02;
  if (std::abs(det) <= 1e-30 * trace * trace * trace) {
    return Vec3{0.0, 0.0, 0.0};
  }
  return Vec3{
      (c00 * r0 + c01 * r1 + c02 * r2) / det,
      (c01 * r0 + c11 * r1 + c12 * r2) / det,
      (c02 * r0 + c12 * r1 + c22 * r2) / det,
  };
}

KOKKOS_INLINE_FUNCTION
Real compute_shear_rate_from_grad(const Vec3& gux, const Vec3& guy, const Vec3& guz) {
  const Real dxx = gux.x;
  const Real dyy = guy.y;
  const Real dzz = guz.z;
  const Real dxy = 0.5 * (gux.y + guy.x);
  const Real dxz = 0.5 * (gux.z + guz.x);
  const Real dyz = 0.5 * (guy.z + guz.y);
  const Real dd = dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * (dxy * dxy + dxz * dxz + dyz * dyz);
  return Kokkos::sqrt(Kokkos::fmax(0.0, 2.0 * dd));
}

template <typename TVal>
inline void copy_vec_to_view(const std::vector<TVal>& src, View1D<TVal>& dst) {
  auto h = Kokkos::create_mirror_view(dst);
  const size_t n = src.size();
  for (size_t i = 0; i < n; ++i) h(i) = src[i];
  Kokkos::deep_copy(dst, h);
}

template <typename TVal>
inline void copy_view_to_vec(const View1D<TVal>& src, std::vector<TVal>& dst) {
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, src);
  const size_t n = h.extent(0);
  dst.resize(n);
  for (size_t i = 0; i < n; ++i) dst[i] = h(i);
}

KOKKOS_INLINE_FUNCTION
Real rheology_tangent_viscosity_dev(
    const materials::PolymerMaterial& mat,
    Real gd,
    Real T,
    Real p,
    Real alpha_par = 1.0,
    Real cure_alpha = 0.0) {
  const Real eta = mat.viscosity(gd, T, p, cure_alpha);
  const Real gd_pos = Kokkos::fmax(gd, 0.0);
  const Real ap = Kokkos::fmin(Kokkos::fmax(alpha_par, 0.0), 1.0);
  if (ap <= 1e-12 || gd_pos <= 1e-12) return eta;
  if (mat.use_power_law) {
    if (mat.pl_n == 1.0 || eta >= mat.cross_wlf.eta_max * 0.999999) {
      return eta;
    }
    return Kokkos::fmax(eta * (1.0 - ap * (1.0 - mat.pl_n)), 1e-9);
  }
  if (mat.use_castro_macosko) {
    if (cure_alpha >= mat.castro_macosko.alpha_g - 1e-6 ||
        eta >= mat.castro_macosko.eta_max * 0.999999 || mat.castro_macosko.tau_star <= 0.0) {
      return eta;
    }
    const Real eta0 = mat.viscosity(0.0, T, p, cure_alpha);
    const Real r_pow =
        Kokkos::pow((eta0 * gd_pos) / mat.castro_macosko.tau_star, 1.0 - mat.castro_macosko.n);
    const Real s = r_pow / (1.0 + r_pow);
    return Kokkos::fmax(eta * (1.0 - ap * (1.0 - mat.castro_macosko.n) * s), 1e-9);
  }
  if (T <= mat.cross_wlf.T_no_flow || eta >= mat.cross_wlf.eta_max * 0.999999 ||
      mat.cross_wlf.tau_star <= 0.0) {
    return eta;
  }
  const Real eta0 = mat.viscosity(0.0, T, p, 0.0);
  const Real r_pow = Kokkos::pow((eta0 * gd_pos) / mat.cross_wlf.tau_star, 1.0 - mat.cross_wlf.n);
  const Real s = r_pow / (1.0 + r_pow);
  return Kokkos::fmax(eta * (1.0 - ap * (1.0 - mat.cross_wlf.n) * s), 1e-9);
}

inline bool is_pressure_boundary(const PatchBC& bc, bool vent_is_open) {
  if (bc.type == PatchBCType::Outlet) return true;
  if (bc.type == PatchBCType::Inlet && bc.fixed_pressure) return true;
  if (bc.type == PatchBCType::Vent && vent_is_open) return true;
  return false;
}

inline Real pressure_boundary_value(const PatchBC& bc, Real p_ambient) {
  if (bc.type == PatchBCType::Vent) return p_ambient;
  return bc.pressure;
}

}  // namespace

void FillPackSolver::DeviceWorkBuffers::allocate(Index n_cells, Index n_faces) {
  rho_poly = View1D<Real>("fvm_dev_rho_poly", n_cells);
  psi_poly = View1D<Real>("fvm_dev_psi_poly", n_cells);
  beta_poly = View1D<Real>("fvm_dev_beta_poly", n_cells);
  cp_cell = View1D<Real>("fvm_dev_cp_cell", n_cells);
  k_cell = View1D<Real>("fvm_dev_k_cell", n_cells);
  eta_poly = View1D<Real>("fvm_dev_eta_poly", n_cells);

  grad_ux = View1D<Vec3>("fvm_dev_grad_ux", n_cells);
  grad_uy = View1D<Vec3>("fvm_dev_grad_uy", n_cells);
  grad_uz = View1D<Vec3>("fvm_dev_grad_uz", n_cells);
  gd_face = View1D<Real>("fvm_dev_gd_face", n_faces);
  eta_face = View1D<Real>("fvm_dev_eta_face", n_faces);
  eta_tan_x = View1D<Real>("fvm_dev_eta_tan_x", n_faces);
  eta_tan_y = View1D<Real>("fvm_dev_eta_tan_y", n_faces);
  eta_tan_z = View1D<Real>("fvm_dev_eta_tan_z", n_faces);

  phi_low = View1D<Real>("fvm_dev_phi_low", n_cells);
  P_plus = View1D<Real>("fvm_dev_P_plus", n_cells);
  P_minus = View1D<Real>("fvm_dev_P_minus", n_cells);
  R_plus = View1D<Real>("fvm_dev_R_plus", n_cells);
  R_minus = View1D<Real>("fvm_dev_R_minus", n_cells);
  anti_div = View1D<Real>("fvm_dev_anti_div", n_cells);
  rho_poly_old = View1D<Real>("fvm_dev_rho_poly_old", n_cells);
  rho_poly_new = View1D<Real>("fvm_dev_rho_poly_new", n_cells);
}

FillPackSolver::FillPackSolver(
    const mesh::HybridMesh& mesh,
    const materials::PolymerMaterial& material,
    const FillPackConfig& config)
    : mesh_(mesh), material_(material), config_(config), state_(mesh) {
  if (mesh_.num_cells() <= 0 || mesh_.num_faces() <= 0) {
    throw std::invalid_argument("FillPackSolver requires a finalized non-empty HybridMesh");
  }

  patch_bcs_.resize(static_cast<size_t>(std::max<Index>(mesh_.num_patches(), 0)));
  for (auto& bc : patch_bcs_) {
    bc.type = PatchBCType::Wall;
    bc.fixed_temp = true;
    bc.temperature = config_.T_init;
  }

  build_mesh_cache_and_sparsity();
  dev_.allocate(mesh_.num_cells(), mesh_.num_faces());

  const Real rho_poly0 = material_.density(config_.T_init, config_.p_init);
  const Real rho0 = config_.phi_init * rho_poly0 + (1.0 - config_.phi_init) * config_.rho_air;
  const Real eta0 = material_.viscosity(100.0, config_.T_init, config_.p_init);
  state_.initialize(config_.p_init, config_.T_init, rho0, eta0, config_.phi_init);
}

void FillPackSolver::set_patch_bc(const std::string& patch_name, const PatchBC& bc) {
  const int32_t pid = mesh_.patch_id(patch_name);
  if (pid < 0) {
    throw std::invalid_argument("FillPackSolver::set_patch_bc unknown patch: " + patch_name);
  }
  set_patch_bc(pid, bc);
}

void FillPackSolver::set_patch_bc(int32_t patch_id, const PatchBC& bc) {
  if (patch_id < 0 || static_cast<size_t>(patch_id) >= patch_bcs_.size()) {
    throw std::out_of_range("FillPackSolver::set_patch_bc invalid patch_id");
  }
  patch_bcs_[static_cast<size_t>(patch_id)] = bc;
}

const PatchBC& FillPackSolver::patch_bc(int32_t patch_id) const {
  if (patch_id < 0 || static_cast<size_t>(patch_id) >= patch_bcs_.size()) {
    throw std::out_of_range("FillPackSolver::patch_bc invalid patch_id");
  }
  return patch_bcs_[static_cast<size_t>(patch_id)];
}

void FillPackSolver::build_mesh_cache_and_sparsity() {
  m_.n_cells = mesh_.num_cells();
  m_.n_faces = mesh_.num_faces();
  m_.n_int_faces = mesh_.num_interior_faces();
  total_volume_ = mesh_.total_volume();

  m_.cell_vol = mesh_.host_cell_volumes();
  m_.cell_cx = mesh_.host_cell_cx();
  m_.cell_cy = mesh_.host_cell_cy();
  m_.cell_cz = mesh_.host_cell_cz();
  m_.f_own = mesh_.host_face_owner();
  m_.f_nei = mesh_.host_face_neighbor();
  m_.f_pat = mesh_.host_face_patch();

  auto copy_view = [](const auto& view, auto& vec) {
    auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, view);
    vec.resize(h.extent(0));
    for (size_t i = 0; i < vec.size(); ++i) vec[i] = h(i);
  };

  copy_view(mesh_.cell_face_offsets, m_.cf_off);
  copy_view(mesh_.cell_faces, m_.cf_ids);
  copy_view(mesh_.cell_face_signs, m_.cf_sgn);
  copy_view(mesh_.face_cx, m_.f_cx);
  copy_view(mesh_.face_cy, m_.f_cy);
  copy_view(mesh_.face_cz, m_.f_cz);
  copy_view(mesh_.face_sx, m_.f_sx);
  copy_view(mesh_.face_sy, m_.f_sy);
  copy_view(mesh_.face_sz, m_.f_sz);
  copy_view(mesh_.face_area, m_.f_area);
  copy_view(mesh_.face_delta_x, m_.f_dx);
  copy_view(mesh_.face_delta_y, m_.f_dy);
  copy_view(mesh_.face_delta_z, m_.f_dz);
  copy_view(mesh_.face_delta_mag, m_.f_dmag);
  copy_view(mesh_.face_kx, m_.f_kx);
  copy_view(mesh_.face_ky, m_.f_ky);
  copy_view(mesh_.face_kz, m_.f_kz);
  copy_view(mesh_.face_dist, m_.f_dist);
  copy_view(mesh_.face_weight, m_.f_w);

  // Build reusable cell-neighbor CSR sparsity pattern once for all scalar FVM solves.
  sparsity_.n_cells = m_.n_cells;
  sparsity_.row_ptr.assign(static_cast<size_t>(m_.n_cells) + 1, 0);
  sparsity_.col_idx.clear();
  sparsity_.col_idx.reserve(static_cast<size_t>(m_.n_cells) * 7);
  sparsity_.diag_pos.assign(static_cast<size_t>(m_.n_cells), -1);

  std::vector<Index> cols;
  cols.reserve(16);

  for (Index c = 0; c < m_.n_cells; ++c) {
    cols.clear();
    cols.push_back(c);
    for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
      const Index fid = m_.cf_ids[k];
      const Index nei = m_.f_nei[fid];
      if (nei >= 0) {
        const Index other = (m_.f_own[fid] == c) ? nei : m_.f_own[fid];
        cols.push_back(other);
      }
    }
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());

    for (Index col : cols) {
      const Offset pos = static_cast<Offset>(sparsity_.col_idx.size());
      sparsity_.col_idx.push_back(col);
      if (col == c) sparsity_.diag_pos[c] = pos;
    }
    sparsity_.row_ptr[c + 1] = static_cast<Offset>(sparsity_.col_idx.size());
  }
  sparsity_.nnz = static_cast<Offset>(sparsity_.col_idx.size());

  // Map every interior face directly to its (owner, neighbor) and (neighbor, owner) CSR slots.
  sparsity_.face_own_nei_pos.assign(static_cast<size_t>(m_.n_int_faces), -1);
  sparsity_.face_nei_own_pos.assign(static_cast<size_t>(m_.n_int_faces), -1);
  auto find_col = [&](Index row, Index col) -> Offset {
    const Offset b = sparsity_.row_ptr[row];
    const Offset e = sparsity_.row_ptr[row + 1];
    auto it = std::lower_bound(sparsity_.col_idx.begin() + b, sparsity_.col_idx.begin() + e, col);
    return static_cast<Offset>(it - sparsity_.col_idx.begin());
  };
  for (Index f = 0; f < m_.n_int_faces; ++f) {
    const Index own = m_.f_own[f];
    const Index nei = m_.f_nei[f];
    sparsity_.face_own_nei_pos[f] = find_col(own, nei);
    sparsity_.face_nei_own_pos[f] = find_col(nei, own);
  }
}

linalg::CSRMatrix<Real> FillPackSolver::make_csr(const std::vector<Real>& vals) const {
  return linalg::CSRMatrix<Real>::from_host(
      sparsity_.n_cells, sparsity_.n_cells, sparsity_.row_ptr, sparsity_.col_idx, vals);
}

// ============================================================================
// Kokkos Device-Resident Hot-Loop Kernels over FVMState & HybridMesh Views
// ============================================================================

void FillPackSolver::evaluate_cell_thermo_rheology_device(
    const std::vector<Real>& T,
    const std::vector<Real>& p,
    const std::vector<Real>& phi,
    const std::vector<Real>& gd_cell,
    bool cold_seed,
    Real omega_eta,
    bool multiphase_blend,
    bool update_rho_poly,
    Real T_melt_ref,
    Real eta_air_eff,
    std::vector<Real>& rho_poly,
    std::vector<Real>& rho_mix,
    std::vector<Real>& psi_poly,
    std::vector<Real>& beta_poly,
    std::vector<Real>& cp_cell,
    std::vector<Real>& k_cell,
    std::vector<Real>& eta_poly,
    std::vector<Real>& eta_mix) {
  const Index n = m_.n_cells;
  copy_vec_to_view(T, state_.T);
  copy_vec_to_view(p, state_.p);
  copy_vec_to_view(phi, state_.phi);
  copy_vec_to_view(gd_cell, state_.gamma_dot);
  if (!update_rho_poly && static_cast<Index>(rho_poly.size()) == n) {
    copy_vec_to_view(rho_poly, dev_.rho_poly);
  }
  if (omega_eta < 1.0 && static_cast<Index>(eta_poly.size()) == n) {
    copy_vec_to_view(eta_poly, dev_.eta_poly);
  }

  const auto mat = material_;
  const Real rho_air = config_.rho_air;
  auto T_v = state_.T;
  auto p_v = state_.p;
  auto phi_v = state_.phi;
  auto gd_v = state_.gamma_dot;
  auto rho_mix_v = state_.rho;
  auto eta_mix_v = state_.eta;
  auto rho_poly_v = dev_.rho_poly;
  auto psi_v = dev_.psi_poly;
  auto beta_v = dev_.beta_poly;
  auto cp_v = dev_.cp_cell;
  auto k_v = dev_.k_cell;
  auto eta_poly_v = dev_.eta_poly;

  Kokkos::parallel_for(
      "fvm::eval_cell_thermo_rheology", n, KOKKOS_LAMBDA(const Index c) {
        const Real ph = Kokkos::fmin(Kokkos::fmax(phi_v(c), 0.0), 1.0);
        const Real Tc = T_v(c);
        const Real pc = p_v(c);
        const Real T_poly = (multiphase_blend && ph < 0.5) ? T_melt_ref : Tc;

        Real rp = rho_poly_v(c);
        Real psi = 0.0;
        if (update_rho_poly) {
          rp = mat.density(T_poly, pc);
          psi = mat.compressibility_drho_dp(T_poly, pc);
          rho_poly_v(c) = rp;
        }
        psi_v(c) = psi;
        beta_v(c) = mat.thermal_expansion_beta(Tc, pc);

        const Real rm = multiphase_blend ? (ph * rp + (1.0 - ph) * rho_air) : rp;
        rho_mix_v(c) = rm;

        const Real cp_p = mat.cp(Tc);
        const Real k_p = mat.thermal_conductivity(Tc);
        if (multiphase_blend) {
          const Real rm_safe = Kokkos::fmax(rm, 1e-6);
          cp_v(c) = (ph * rp * cp_p + (1.0 - ph) * rho_air * kAirCp) / rm_safe;
          k_v(c) = ph * k_p + (1.0 - ph) * kAirK;
        } else {
          cp_v(c) = cp_p;
          k_v(c) = k_p;
        }

        const Real gd_eval = cold_seed ? 100.0 : gd_v(c);
        const Real ep_new = mat.viscosity(gd_eval, T_poly, pc);
        const Real ep =
            (omega_eta < 1.0) ? (omega_eta * ep_new + (1.0 - omega_eta) * eta_poly_v(c)) : ep_new;
        eta_poly_v(c) = ep;
        eta_mix_v(c) = multiphase_blend ? (ph * ep + (1.0 - ph) * eta_air_eff) : ep;
      });
  Kokkos::fence();

  if (update_rho_poly) copy_view_to_vec(dev_.rho_poly, rho_poly);
  copy_view_to_vec(state_.rho, rho_mix);
  if (!psi_poly.empty()) copy_view_to_vec(dev_.psi_poly, psi_poly);
  if (!beta_poly.empty()) copy_view_to_vec(dev_.beta_poly, beta_poly);
  if (!cp_cell.empty()) copy_view_to_vec(dev_.cp_cell, cp_cell);
  if (!k_cell.empty()) copy_view_to_vec(dev_.k_cell, k_cell);
  copy_view_to_vec(dev_.eta_poly, eta_poly);
  if (&eta_mix != &eta_poly) copy_view_to_vec(state_.eta, eta_mix);
}

void FillPackSolver::evaluate_interior_face_viscosity_device(
    const std::vector<Real>& T,
    const std::vector<Real>& p,
    const std::vector<Real>& phi,
    const std::vector<Real>& gd_face,
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    bool cold_seed,
    Real omega_eta,
    bool do_tangent,
    bool multiphase_blend,
    Real T_melt_ref,
    Real eta_air_eff,
    std::vector<Real>& eta_face,
    std::vector<Real>* eta_tan_x,
    std::vector<Real>* eta_tan_y,
    std::vector<Real>* eta_tan_z) {
  const Index n_int = m_.n_int_faces;
  copy_vec_to_view(T, state_.T);
  copy_vec_to_view(p, state_.p);
  copy_vec_to_view(phi, state_.phi);
  copy_vec_to_view(gd_face, dev_.gd_face);
  if (omega_eta < 1.0) {
    copy_vec_to_view(eta_face, dev_.eta_face);
  }
  if (do_tangent) {
    copy_vec_to_view(ux, state_.ux);
    copy_vec_to_view(uy, state_.uy);
    copy_vec_to_view(uz, state_.uz);
  }

  const auto mat = material_;
  auto f_own = mesh_.face_owner;
  auto f_nei = mesh_.face_neighbor;
  auto f_w = mesh_.face_weight;
  auto f_dist = mesh_.face_dist;
  auto T_v = state_.T;
  auto p_v = state_.p;
  auto phi_v = state_.phi;
  auto ux_v = state_.ux;
  auto uy_v = state_.uy;
  auto uz_v = state_.uz;
  auto gd_f_v = dev_.gd_face;
  auto eta_f_v = dev_.eta_face;
  auto etx_v = dev_.eta_tan_x;
  auto ety_v = dev_.eta_tan_y;
  auto etz_v = dev_.eta_tan_z;

  Kokkos::parallel_for(
      "fvm::eval_int_face_viscosity", n_int, KOKKOS_LAMBDA(const Index f) {
        const Index own = f_own(f);
        const Index nei = f_nei(f);
        const Real g = f_w(f);
        const Real phf = Kokkos::fmin(Kokkos::fmax(g * phi_v(own) + (1.0 - g) * phi_v(nei), 0.0), 1.0);
        const Real Tf = (multiphase_blend && phf < 0.5)
                            ? T_melt_ref
                            : (g * T_v(own) + (1.0 - g) * T_v(nei));
        const Real pf = g * p_v(own) + (1.0 - g) * p_v(nei);
        const Real gd_eval = cold_seed ? 100.0 : gd_f_v(f);
        const Real ep = mat.viscosity(gd_eval, Tf, pf);
        const Real ef_new = multiphase_blend ? (phf * ep + (1.0 - phf) * eta_air_eff) : ep;
        const Real ef =
            (omega_eta < 1.0) ? (omega_eta * ef_new + (1.0 - omega_eta) * eta_f_v(f)) : ef_new;
        eta_f_v(f) = ef;

        if (do_tangent) {
          if (gd_eval > 1e-12) {
            const Real inv_d = 1.0 / Kokkos::fmax(f_dist(f), 1e-30);
            const Real inv_gd2 = 1.0 / (gd_eval * gd_eval);
            const Real gx = (ux_v(nei) - ux_v(own)) * inv_d;
            const Real gy = (uy_v(nei) - uy_v(own)) * inv_d;
            const Real gz = (uz_v(nei) - uz_v(own)) * inv_d;
            etx_v(f) = rheology_tangent_viscosity_dev(
                mat, gd_eval, Tf, pf, Kokkos::fmin(1.0, gx * gx * inv_gd2));
            ety_v(f) = rheology_tangent_viscosity_dev(
                mat, gd_eval, Tf, pf, Kokkos::fmin(1.0, gy * gy * inv_gd2));
            etz_v(f) = rheology_tangent_viscosity_dev(
                mat, gd_eval, Tf, pf, Kokkos::fmin(1.0, gz * gz * inv_gd2));
          } else {
            etx_v(f) = ef;
            ety_v(f) = ef;
            etz_v(f) = ef;
          }
        }
      });
  Kokkos::fence();

  auto ef_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dev_.eta_face);
  for (Index f = 0; f < n_int; ++f) eta_face[f] = ef_h(f);

  if (do_tangent && eta_tan_x && eta_tan_y && eta_tan_z) {
    auto tx_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dev_.eta_tan_x);
    auto ty_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dev_.eta_tan_y);
    auto tz_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dev_.eta_tan_z);
    for (Index f = 0; f < n_int; ++f) {
      (*eta_tan_x)[f] = tx_h(f);
      (*eta_tan_y)[f] = ty_h(f);
      (*eta_tan_z)[f] = tz_h(f);
    }
  }
}

void FillPackSolver::compute_cell_and_interior_shear_rate_device(
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    const std::vector<Vec3>& grad_ux,
    const std::vector<Vec3>& grad_uy,
    const std::vector<Vec3>& grad_uz,
    std::vector<Real>& gamma_dot_cell,
    std::vector<Real>& gamma_dot_face) {
  const Index n = m_.n_cells;
  const Index n_int = m_.n_int_faces;
  copy_vec_to_view(ux, state_.ux);
  copy_vec_to_view(uy, state_.uy);
  copy_vec_to_view(uz, state_.uz);
  copy_vec_to_view(grad_ux, dev_.grad_ux);
  copy_vec_to_view(grad_uy, dev_.grad_uy);
  copy_vec_to_view(grad_uz, dev_.grad_uz);

  auto gux_v = dev_.grad_ux;
  auto guy_v = dev_.grad_uy;
  auto guz_v = dev_.grad_uz;
  auto gd_c_v = state_.gamma_dot;
  auto gd_f_v = dev_.gd_face;

  Kokkos::parallel_for(
      "fvm::cell_shear_rate", n, KOKKOS_LAMBDA(const Index c) {
        gd_c_v(c) = compute_shear_rate_from_grad(gux_v(c), guy_v(c), guz_v(c));
      });

  auto f_own = mesh_.face_owner;
  auto f_nei = mesh_.face_neighbor;
  auto f_w = mesh_.face_weight;
  auto f_dist = mesh_.face_dist;
  auto cx_v = mesh_.cell_cx;
  auto cy_v = mesh_.cell_cy;
  auto cz_v = mesh_.cell_cz;
  auto ux_v = state_.ux;
  auto uy_v = state_.uy;
  auto uz_v = state_.uz;

  Kokkos::parallel_for(
      "fvm::int_face_shear_rate", n_int, KOKKOS_LAMBDA(const Index f) {
        const Index own = f_own(f);
        const Index nei = f_nei(f);
        const Real g = f_w(f);
        const Real dist = Kokkos::fmax(f_dist(f), 1e-30);
        const Vec3 dvec{cx_v(nei) - cx_v(own), cy_v(nei) - cy_v(own), cz_v(nei) - cz_v(own)};
        const Vec3 ef = dvec / dist;

        Vec3 gux = g * gux_v(own) + (1.0 - g) * gux_v(nei);
        Vec3 guy = g * guy_v(own) + (1.0 - g) * guy_v(nei);
        Vec3 guz = g * guz_v(own) + (1.0 - g) * guz_v(nei);

        gux += ((ux_v(nei) - ux_v(own)) / dist - dot(gux, ef)) * ef;
        guy += ((uy_v(nei) - uy_v(own)) / dist - dot(guy, ef)) * ef;
        guz += ((uz_v(nei) - uz_v(own)) / dist - dot(guz, ef)) * ef;

        gd_f_v(f) = compute_shear_rate_from_grad(gux, guy, guz);
      });
  Kokkos::fence();

  copy_view_to_vec(state_.gamma_dot, gamma_dot_cell);
  auto gdf_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dev_.gd_face);
  for (Index f = 0; f < n_int; ++f) gamma_dot_face[f] = gdf_h(f);
}

void FillPackSolver::mules_limiter_and_clip_device(
    Real sub_dt,
    Real f1,
    const std::vector<Real>& rho_poly_old,
    const std::vector<Real>& rho_poly_new,
    const std::vector<Real>& phi_low,
    const std::vector<Real>& P_plus,
    const std::vector<Real>& P_minus,
    std::vector<Real>& R_plus,
    std::vector<Real>& R_minus,
    const std::vector<Real>* anti_div,
    std::vector<Real>* phi_out) {
  const Index n = m_.n_cells;
  copy_vec_to_view(rho_poly_old, dev_.rho_poly_old);
  copy_vec_to_view(rho_poly_new, dev_.rho_poly_new);
  copy_vec_to_view(phi_low, dev_.phi_low);

  auto rho0_v = dev_.rho_poly_old;
  auto rho1_v = dev_.rho_poly_new;
  auto vol_v = mesh_.cell_vol;
  auto phil_v = dev_.phi_low;

  if (!anti_div) {
    copy_vec_to_view(P_plus, dev_.P_plus);
    copy_vec_to_view(P_minus, dev_.P_minus);
    auto Pp_v = dev_.P_plus;
    auto Pm_v = dev_.P_minus;
    auto Rp_v = dev_.R_plus;
    auto Rm_v = dev_.R_minus;

    Kokkos::parallel_for(
        "fvm::mules_cell_limiters", n, KOKKOS_LAMBDA(const Index c) {
          const Real rho1 = rho0_v(c) + f1 * (rho1_v(c) - rho0_v(c));
          const Real cap = rho1 * vol_v(c) / sub_dt;
          const Real q_plus = Kokkos::fmax(0.0, 1.0 - phil_v(c)) * cap;
          const Real q_minus = Kokkos::fmax(0.0, phil_v(c)) * cap;
          Rp_v(c) = (Pp_v(c) > 1e-30) ? Kokkos::fmin(1.0, q_plus / Pp_v(c)) : 0.0;
          Rm_v(c) = (Pm_v(c) > 1e-30) ? Kokkos::fmin(1.0, q_minus / Pm_v(c)) : 0.0;
        });
    Kokkos::fence();
    copy_view_to_vec(dev_.R_plus, R_plus);
    copy_view_to_vec(dev_.R_minus, R_minus);
  } else if (phi_out) {
    copy_vec_to_view(*anti_div, dev_.anti_div);
    auto ad_v = dev_.anti_div;
    auto phi_v = state_.phi;

    Kokkos::parallel_for(
        "fvm::mules_bounded_clip_update", n, KOKKOS_LAMBDA(const Index c) {
          const Real rho1 = rho0_v(c) + f1 * (rho1_v(c) - rho0_v(c));
          const Real cap = Kokkos::fmax(rho1 * vol_v(c), 1e-30);
          Real val = phil_v(c) - (sub_dt * ad_v(c)) / cap;
          if (val < 0.0 && val > -1e-12) val = 0.0;
          if (val > 1.0 && val < 1.0 + 1e-12) val = 1.0;
          phi_v(c) = Kokkos::fmin(Kokkos::fmax(val, 0.0), 1.0);
        });
    Kokkos::fence();
    copy_view_to_vec(state_.phi, *phi_out);
  }
}

void FillPackSolver::compute_scalar_grad_wlsq(
    const std::vector<Real>& field,
    const std::vector<GradBCType>& face_bc_type,
    const std::vector<Real>& face_bc_val,
    std::vector<Vec3>& grad) const {
  grad.assign(static_cast<size_t>(m_.n_cells), Vec3{0.0, 0.0, 0.0});

  for (Index c = 0; c < m_.n_cells; ++c) {
    Real m00 = 0.0, m01 = 0.0, m02 = 0.0, m11 = 0.0, m12 = 0.0, m22 = 0.0;
    Real r0 = 0.0, r1 = 0.0, r2 = 0.0;
    const Vec3 xc{m_.cell_cx[c], m_.cell_cy[c], m_.cell_cz[c]};
    const Real fc = field[c];

    for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
      const Index fid = m_.cf_ids[k];
      const Index nei = m_.f_nei[fid];
      Vec3 dr{};
      Real df = 0.0;
      if (nei >= 0) {
        const Index other = (m_.f_own[fid] == c) ? nei : m_.f_own[fid];
        dr = Vec3{m_.cell_cx[other], m_.cell_cy[other], m_.cell_cz[other]} - xc;
        df = field[other] - fc;
      } else {
        const GradBCType bct = face_bc_type[fid];
        if (bct == GradBCType::ZeroGradSkip) continue;
        const Vec3 xf{m_.f_cx[fid], m_.f_cy[fid], m_.f_cz[fid]};
        if (bct == GradBCType::Dirichlet) {
          dr = xf - xc;
          df = face_bc_val[fid] - fc;
        } else {
          // MirrorZeroGrad: ghost centroid reflected across face normal with identical scalar value.
          const Real area = std::max(m_.f_area[fid], 1e-30);
          const Vec3 nhat{m_.f_sx[fid] / area, m_.f_sy[fid] / area, m_.f_sz[fid] / area};
          const Real dn = dot(xf - xc, nhat);
          dr = (2.0 * dn) * nhat;
          df = 0.0;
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
      r0 += w * dr.x * df;
      r1 += w * dr.y * df;
      r2 += w * dr.z * df;
    }

    grad[c] = solve_wlsq_3x3(m00, m01, m02, m11, m12, m22, r0, r1, r2);
  }
}

void FillPackSolver::compute_velocity_gradients_and_shear_rate(
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    const std::vector<PatchBC>& active_bcs,
    const std::vector<uint8_t>& vent_open,
    std::vector<Vec3>& grad_ux,
    std::vector<Vec3>& grad_uy,
    std::vector<Vec3>& grad_uz,
    std::vector<Real>& gamma_dot_cell,
    std::vector<Real>& gamma_dot_face,
    const std::vector<Real>* T_for_slip,
    const std::vector<Real>* p_for_slip) {
  grad_ux.assign(static_cast<size_t>(m_.n_cells), Vec3{0.0, 0.0, 0.0});
  grad_uy.assign(static_cast<size_t>(m_.n_cells), Vec3{0.0, 0.0, 0.0});
  grad_uz.assign(static_cast<size_t>(m_.n_cells), Vec3{0.0, 0.0, 0.0});
  gamma_dot_cell.assign(static_cast<size_t>(m_.n_cells), 0.0);
  gamma_dot_face.assign(static_cast<size_t>(m_.n_faces), 0.0);

  const bool use_slip = config_.enable_wall_slip && config_.wall_slip_config.beta_s > 0.0 &&
                        T_for_slip != nullptr && p_for_slip != nullptr;
  const WallSlipModel slip_model(config_.wall_slip_config);

  auto eval_wall_slip_vec = [&](Index fid, Index own, const PatchBC& bc, const Vec3& uc,
                                const Vec3& nhat) -> Vec3 {
    if (!use_slip) return Vec3{0.0, 0.0, 0.0};
    const Vec3 u_tan = uc - dot(uc, nhat) * nhat;
    const Real u_tan_mag = norm(u_tan);
    if (u_tan_mag <= 1e-18) return Vec3{0.0, 0.0, 0.0};
    const Real Tf = bc.fixed_temp ? (0.5 * ((*T_for_slip)[own] + bc.temperature)) : (*T_for_slip)[own];
    const Real pf = (*p_for_slip)[own];
    const auto st = slip_model.solve_wall_face_coupled(
        material_, u_tan_mag, Tf, pf, m_.f_dist[fid], m_.f_dmag[fid]);
    return (st.u_slip / u_tan_mag) * u_tan;
  };

  // Cell-centered WLSQ velocity gradients with exact wall no-slip / Navier-Mooney slip & symmetry.
  for (Index c = 0; c < m_.n_cells; ++c) {
    Real m00 = 0.0, m01 = 0.0, m02 = 0.0, m11 = 0.0, m12 = 0.0, m22 = 0.0;
    Real rx0 = 0.0, rx1 = 0.0, rx2 = 0.0;
    Real ry0 = 0.0, ry1 = 0.0, ry2 = 0.0;
    Real rz0 = 0.0, rz1 = 0.0, rz2 = 0.0;

    const Vec3 xc{m_.cell_cx[c], m_.cell_cy[c], m_.cell_cz[c]};
    const Vec3 uc{ux[c], uy[c], uz[c]};

    for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
      const Index fid = m_.cf_ids[k];
      const Index nei = m_.f_nei[fid];
      Vec3 dr{};
      Vec3 du{};

      if (nei >= 0) {
        const Index other = (m_.f_own[fid] == c) ? nei : m_.f_own[fid];
        dr = Vec3{m_.cell_cx[other], m_.cell_cy[other], m_.cell_cz[other]} - xc;
        du = Vec3{ux[other] - uc.x, uy[other] - uc.y, uz[other] - uc.z};
      } else {
        const int32_t pid = m_.f_pat[fid];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        const Vec3 xf{m_.f_cx[fid], m_.f_cy[fid], m_.f_cz[fid]};
        const Real area = std::max(m_.f_area[fid], 1e-30);
        const Vec3 nhat{m_.f_sx[fid] / area, m_.f_sy[fid] / area, m_.f_sz[fid] / area};

        const bool is_closed_vent = (bc.type == PatchBCType::Vent && !vent_open[fid]);
        if (bc.type == PatchBCType::Wall || is_closed_vent) {
          dr = xf - xc;
          const Vec3 ub =
              (bc.type == PatchBCType::Wall) ? eval_wall_slip_vec(fid, c, bc, uc, nhat) : Vec3{};
          du = ub - uc;
        } else if (bc.type == PatchBCType::Inlet && !bc.fixed_pressure) {
          dr = xf - xc;
          du = bc.velocity - uc;
        } else if (bc.type == PatchBCType::Symmetry) {
          const Real dn = dot(xf - xc, nhat);
          dr = (2.0 * dn) * nhat;
          const Vec3 u_ghost = uc - (2.0 * dot(uc, nhat)) * nhat;
          du = u_ghost - uc;
        } else {
          // Pressure inlet, outlet, or open vent: zero normal velocity gradient (mirror).
          const Real dn = dot(xf - xc, nhat);
          dr = (2.0 * dn) * nhat;
          du = Vec3{0.0, 0.0, 0.0};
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

      rx0 += w * dr.x * du.x;
      rx1 += w * dr.y * du.x;
      rx2 += w * dr.z * du.x;

      ry0 += w * dr.x * du.y;
      ry1 += w * dr.y * du.y;
      ry2 += w * dr.z * du.y;

      rz0 += w * dr.x * du.z;
      rz1 += w * dr.y * du.z;
      rz2 += w * dr.z * du.z;
    }

    grad_ux[c] = solve_wlsq_3x3(m00, m01, m02, m11, m12, m22, rx0, rx1, rx2);
    grad_uy[c] = solve_wlsq_3x3(m00, m01, m02, m11, m12, m22, ry0, ry1, ry2);
    grad_uz[c] = solve_wlsq_3x3(m00, m01, m02, m11, m12, m22, rz0, rz1, rz2);
  }

  // Kokkos device-resident cell & compact interior-face shear-rate computation over FVMState Views.
  compute_cell_and_interior_shear_rate_device(
      ux, uy, uz, grad_ux, grad_uy, grad_uz, gamma_dot_cell, gamma_dot_face);

  for (Index f = m_.n_int_faces; f < m_.n_faces; ++f) {
    const Index own = m_.f_own[f];
    const int32_t pid = m_.f_pat[f];
    const PatchBC& bc =
        (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
    const bool is_closed_vent = (bc.type == PatchBCType::Vent && !vent_open[f]);

    if (bc.type == PatchBCType::Wall || is_closed_vent ||
        (bc.type == PatchBCType::Inlet && !bc.fixed_pressure)) {
      Vec3 ub{};
      if (bc.type == PatchBCType::Inlet && !bc.fixed_pressure) {
        ub = bc.velocity;
      } else if (bc.type == PatchBCType::Wall && use_slip) {
        const Real area = std::max(m_.f_area[f], 1e-30);
        const Vec3 nhat{m_.f_sx[f] / area, m_.f_sy[f] / area, m_.f_sz[f] / area};
        ub = eval_wall_slip_vec(f, own, bc, Vec3{ux[own], uy[own], uz[own]}, nhat);
      }
      const Real dist = std::max(m_.f_dist[f], 1e-30);
      const Vec3 dvec{
          m_.f_cx[f] - m_.cell_cx[own],
          m_.f_cy[f] - m_.cell_cy[own],
          m_.f_cz[f] - m_.cell_cz[own],
      };
      const Vec3 ef = dvec / dist;

      Vec3 gux = grad_ux[own];
      Vec3 guy = grad_uy[own];
      Vec3 guz = grad_uz[own];

      gux += ((ub.x - ux[own]) / dist - dot(gux, ef)) * ef;
      guy += ((ub.y - uy[own]) / dist - dot(guy, ef)) * ef;
      guz += ((ub.z - uz[own]) / dist - dot(guz, ef)) * ef;

      gamma_dot_face[f] = compute_shear_rate_from_grad(gux, guy, guz);
    } else {
      gamma_dot_face[f] = gamma_dot_cell[own];
    }
  }
}

void FillPackSolver::compute_pressure_gradient(
    const std::vector<Real>& p,
    const std::vector<PatchBC>& active_bcs,
    const std::vector<uint8_t>& vent_open,
    std::vector<Vec3>& grad_p) const {
  std::vector<GradBCType> bct(static_cast<size_t>(m_.n_faces), GradBCType::ZeroGradSkip);
  std::vector<Real> bcv(static_cast<size_t>(m_.n_faces), 0.0);

  for (Index f = m_.n_int_faces; f < m_.n_faces; ++f) {
    const int32_t pid = m_.f_pat[f];
    const PatchBC& bc =
        (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
    if (is_pressure_boundary(bc, vent_open[f] != 0)) {
      bct[f] = GradBCType::Dirichlet;
      bcv[f] = pressure_boundary_value(bc, config_.p_ambient);
    } else if (bc.type == PatchBCType::Wall || bc.type == PatchBCType::Symmetry ||
               (bc.type == PatchBCType::Vent && !vent_open[f])) {
      bct[f] = GradBCType::MirrorZeroGrad;
    } else {
      // Velocity inlet: pressure gradient is non-zero in flow direction -> one-sided WLSQ.
      bct[f] = GradBCType::ZeroGradSkip;
    }
  }

  compute_scalar_grad_wlsq(p, bct, bcv, grad_p);
}

void FillPackSolver::compute_temperature_gradient(
    const std::vector<Real>& T,
    const std::vector<PatchBC>& active_bcs,
    std::vector<Vec3>& grad_T) const {
  std::vector<GradBCType> bct(static_cast<size_t>(m_.n_faces), GradBCType::ZeroGradSkip);
  std::vector<Real> bcv(static_cast<size_t>(m_.n_faces), 0.0);

  for (Index f = m_.n_int_faces; f < m_.n_faces; ++f) {
    const int32_t pid = m_.f_pat[f];
    const PatchBC& bc =
        (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
    if ((bc.type == PatchBCType::Wall || bc.type == PatchBCType::Inlet) && bc.fixed_temp) {
      bct[f] = GradBCType::Dirichlet;
      bcv[f] = bc.temperature;
    } else if (bc.type == PatchBCType::Symmetry ||
               (bc.type == PatchBCType::Wall && !bc.fixed_temp && bc.h_conv <= 0.0)) {
      bct[f] = GradBCType::MirrorZeroGrad;
    } else {
      bct[f] = GradBCType::ZeroGradSkip;
    }
  }

  compute_scalar_grad_wlsq(T, bct, bcv, grad_T);
}

namespace {

void solve_scaled_csr_rhs(
    const linalg::CSRMatrix<Real>& A_scaled,
    const std::vector<Real>& h_rhs_scaled,
    std::vector<Real>& h_x,
    const linalg::Preconditioner<Real>& precond,
    bool is_symmetric_spd,
    Real rel_tol,
    int max_iters) {
  const Index n = A_scaled.num_rows;
  View1D<Real> b("fvm_lin_b", n);
  View1D<Real> x("fvm_lin_x", n);

  auto b_m = Kokkos::create_mirror_view(b);
  auto x_m = Kokkos::create_mirror_view(x);
  Real b_sq = 0.0;
  Real x_sq = 0.0;
  for (Index i = 0; i < n; ++i) {
    b_m(i) = h_rhs_scaled[i];
    x_m(i) = h_x[i];
    b_sq += h_rhs_scaled[i] * h_rhs_scaled[i];
    x_sq += h_x[i] * h_x[i];
  }
  if (b_sq <= 1e-60 && x_sq <= 1e-60) return;

  Kokkos::deep_copy(b, b_m);
  Kokkos::deep_copy(x, x_m);

  linalg::SolverOptions opts;
  opts.max_iters = max_iters;
  opts.rel_tol = rel_tol;
  opts.abs_tol = 1e-30;
  opts.restart = 30;

  linalg::SolveResult res{};
  if (is_symmetric_spd) {
    res = linalg::solve_pcg(A_scaled, b, x, precond, opts);
    if (!res.converged && res.relative_residual > 10.0 * rel_tol) {
      res = linalg::solve_fgmres(A_scaled, b, x, precond, opts);
    }
  } else {
    linalg::SolverOptions bicg_opts = opts;
    bicg_opts.max_iters = std::min(max_iters, 60);
    res = linalg::solve_bicgstab(A_scaled, b, x, precond, bicg_opts);
    if (!res.converged && res.relative_residual > 10.0 * rel_tol) {
      res = linalg::solve_fgmres(A_scaled, b, x, precond, opts);
    }
    if (!res.converged && res.relative_residual > 1e-4) {
      linalg::L1JacobiSmoother<Real> jac(A_scaled, 3, 1.0);
      linalg::SolverOptions fb_opts = opts;
      fb_opts.max_iters = std::min(max_iters, 100);
      res = linalg::solve_fgmres(A_scaled, b, x, jac, fb_opts);
    }
  }

  Kokkos::deep_copy(x_m, x);
  for (Index i = 0; i < n; ++i) h_x[i] = x_m(i);
}

struct RecycledMomentumAMG {
  std::unique_ptr<linalg::AnisotropicAMG<Real>> amg_x;
  std::unique_ptr<linalg::AnisotropicAMG<Real>> amg_y;
  std::unique_ptr<linalg::AnisotropicAMG<Real>> amg_z;

  static linalg::AnisotropicAMG<Real>& get_or_update(
      std::unique_ptr<linalg::AnisotropicAMG<Real>>& slot,
      const linalg::CSRMatrix<Real>& A_s,
      const linalg::AMGOptions& opts,
      bool recycle) {
    if (recycle && slot) {
      slot->update_values(A_s);
      return *slot;
    }
    slot = std::make_unique<linalg::AnisotropicAMG<Real>>(A_s, opts);
    return *slot;
  }
};

// Pollock-Rebholz (2023) QR-Filtered Anderson Acceleration AA(m) (Lean 4 Theorem F).
// Uses 2-pass Modified Gram-Schmidt thin QR from newest column backward with angle guard
// sin(theta) >= sin_tol and L1-norm weight safeguard ||gamma||_1 <= gamma_cap.
class FilteredAnderson {
 public:
  FilteredAnderson(int m, Real beta = 1.0, Real sin_tol = 1e-6, Real gamma_cap = 25.0)
      : m_(m), beta_(beta), sin_tol_(sin_tol), gamma_cap_(gamma_cap) {}

  void reset() {
    has_prev_ = false;
    dX_.clear();
    dF_.clear();
  }

  std::vector<Real> step(const std::vector<Real>& x_k, const std::vector<Real>& g_k) {
    const size_t n = x_k.size();
    std::vector<Real> f_k(n);
    for (size_t i = 0; i < n; ++i) f_k[i] = g_k[i] - x_k[i];

    if (m_ <= 0 || !has_prev_) {
      x_prev_ = x_k;
      f_prev_ = f_k;
      has_prev_ = true;
      std::vector<Real> xn(n);
      for (size_t i = 0; i < n; ++i) xn[i] = x_k[i] + beta_ * f_k[i];
      return xn;
    }

    std::vector<Real> dx(n), df(n);
    Real df_nrm2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
      dx[i] = x_k[i] - x_prev_[i];
      df[i] = f_k[i] - f_prev_[i];
      df_nrm2 += df[i] * df[i];
    }
    x_prev_ = x_k;
    f_prev_ = f_k;

    if (std::sqrt(df_nrm2) > 1e-30) {
      if (static_cast<int>(dF_.size()) >= m_) {
        dX_.erase(dX_.begin());
        dF_.erase(dF_.begin());
      }
      dX_.push_back(std::move(dx));
      dF_.push_back(std::move(df));
    }

    // Two-pass Modified Gram-Schmidt thin QR prioritizing newest secant columns first.
    const int k_avail = static_cast<int>(dF_.size());
    std::vector<int> kept;
    std::vector<std::vector<Real>> Q;
    std::vector<std::vector<Real>> R;

    for (int idx = k_avail - 1; idx >= 0; --idx) {
      std::vector<Real> v = dF_[idx];
      Real v_orig = 0.0;
      for (Real val : v) v_orig += val * val;
      v_orig = std::sqrt(v_orig);
      if (v_orig <= 1e-30) continue;

      const int col = static_cast<int>(Q.size());
      std::vector<Real> r_col(static_cast<size_t>(col) + 1, 0.0);
      for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < col; ++j) {
          Real h = 0.0;
          for (size_t i = 0; i < n; ++i) h += Q[j][i] * v[i];
          r_col[j] += h;
          for (size_t i = 0; i < n; ++i) v[i] -= h * Q[j][i];
        }
      }
      Real v_rem = 0.0;
      for (Real val : v) v_rem += val * val;
      v_rem = std::sqrt(v_rem);

      if (v_rem >= sin_tol_ * v_orig) {
        r_col[col] = v_rem;
        for (Real& val : v) val /= v_rem;
        Q.push_back(std::move(v));
        R.push_back(std::move(r_col));
        kept.push_back(idx);
      }
    }

    const int mk = static_cast<int>(kept.size());
    if (mk == 0) {
      std::vector<Real> xn(n);
      for (size_t i = 0; i < n; ++i) xn[i] = x_k[i] + beta_ * f_k[i];
      return xn;
    }

    // Solve R * gamma = Q^T * f_k by back-substitution.
    std::vector<Real> qtf(static_cast<size_t>(mk), 0.0);
    for (int j = 0; j < mk; ++j) {
      Real s = 0.0;
      for (size_t i = 0; i < n; ++i) s += Q[j][i] * f_k[i];
      qtf[j] = s;
    }
    std::vector<Real> gamma(static_cast<size_t>(mk), 0.0);
    for (int i = mk - 1; i >= 0; --i) {
      Real s = qtf[i];
      for (int j = i + 1; j < mk; ++j) s -= R[j][i] * gamma[j];
      gamma[i] = s / R[i][i];
    }

    Real g_l1 = 0.0;
    for (Real c : gamma) g_l1 += std::abs(c);
    if (!std::isfinite(g_l1) || g_l1 > gamma_cap_) {
      const Real scale = std::isfinite(g_l1) ? (gamma_cap_ / g_l1) : 0.0;
      for (Real& c : gamma) c *= scale;
    }

    std::vector<Real> xn(n);
    for (size_t i = 0; i < n; ++i) {
      Real v = x_k[i] + beta_ * f_k[i];
      for (int j = 0; j < mk; ++j) {
        const int idx = kept[j];
        v -= gamma[j] * (dX_[idx][i] + beta_ * dF_[idx][i]);
      }
      xn[i] = v;
    }
    return xn;
  }

 private:
  int m_;
  Real beta_;
  Real sin_tol_;
  Real gamma_cap_;
  bool has_prev_{false};
  std::vector<Real> x_prev_;
  std::vector<Real> f_prev_;
  std::vector<std::vector<Real>> dX_;
  std::vector<std::vector<Real>> dF_;
};

// Exact analytical 3D SPD directional tangent viscosity for face viscous flux
//   d/d(u_P - u_N) [ eta(gd_f) * (u_P - u_N) / d ] = (eta_tan / d)
// where alpha_par = (gd_par / gd_f)^2 in [0, 1] is the exact 3D chain-rule projection
// onto the face normal difference gd_par = |u_N - u_P| / |d_f| (1 on wall-normal shear faces,
// 0 on in-plane XY prism faces). Strictly SPD in [n*eta, eta] (Lean 4 Theorem G).
inline Real rheology_tangent_viscosity(
    const materials::PolymerMaterial& mat,
    Real gd,
    Real T,
    Real p,
    Real alpha_par = 1.0,
    Real cure_alpha = 0.0) {
  const Real eta = mat.viscosity(gd, T, p, cure_alpha);
  const Real gd_pos = std::max(gd, 0.0);
  const Real ap = std::clamp(alpha_par, 0.0, 1.0);
  if (ap <= 1e-12 || gd_pos <= 1e-12) return eta;
  if (mat.use_power_law) {
    if (mat.pl_n == 1.0 || eta >= mat.cross_wlf.eta_max * 0.999999) {
      return eta;
    }
    return std::max(eta * (1.0 - ap * (1.0 - mat.pl_n)), 1e-9);
  }
  if (mat.use_castro_macosko) {
    if (cure_alpha >= mat.castro_macosko.alpha_g - 1e-6 ||
        eta >= mat.castro_macosko.eta_max * 0.999999 || mat.castro_macosko.tau_star <= 0.0) {
      return eta;
    }
    const Real eta0 = mat.viscosity(0.0, T, p, cure_alpha);
    const Real r_pow =
        std::pow((eta0 * gd_pos) / mat.castro_macosko.tau_star, 1.0 - mat.castro_macosko.n);
    const Real s = r_pow / (1.0 + r_pow);
    return std::max(eta * (1.0 - ap * (1.0 - mat.castro_macosko.n) * s), 1e-9);
  }
  if (T <= mat.cross_wlf.T_no_flow || eta >= mat.cross_wlf.eta_max * 0.999999 ||
      mat.cross_wlf.tau_star <= 0.0) {
    return eta;
  }
  const Real eta0 = mat.viscosity(0.0, T, p, 0.0);
  const Real r_pow = std::pow((eta0 * gd_pos) / mat.cross_wlf.tau_star, 1.0 - mat.cross_wlf.n);
  const Real s = r_pow / (1.0 + r_pow);
  return std::max(eta * (1.0 - ap * (1.0 - mat.cross_wlf.n) * s), 1e-9);
}

void solve_momentum_and_mobility(
    Index n_cells,
    const std::vector<Offset>& row_ptr,
    const std::vector<Index>& col_idx,
    const std::vector<Offset>& diag_pos,
    const std::vector<Real>& vals,
    const std::vector<Real>& rhs,
    const std::vector<Real>& cell_vol,
    std::vector<Real>& u_sol,
    std::vector<Real>& mob_sol,
    bool is_symmetric_spd,
    Real rel_tol,
    int max_iters,
    std::unique_ptr<linalg::AnisotropicAMG<Real>>* amg_slot = nullptr,
    bool recycle_amg = false) {
  Real max_diag = 0.0;
  for (Index c = 0; c < n_cells; ++c) {
    max_diag = std::max(max_diag, std::abs(vals[diag_pos[c]]));
  }
  const Real inv_scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;

  std::vector<Real> s_vals(vals.size());
  for (size_t k = 0; k < vals.size(); ++k) s_vals[k] = vals[k] * inv_scale;

  std::vector<Real> s_rhs(static_cast<size_t>(n_cells));
  std::vector<Real> s_vol(static_cast<size_t>(n_cells));
  for (Index c = 0; c < n_cells; ++c) {
    s_rhs[c] = rhs[c] * inv_scale;
    s_vol[c] = cell_vol[c] * inv_scale;
  }

  const auto A_s = linalg::CSRMatrix<Real>::from_host(n_cells, n_cells, row_ptr, col_idx, s_vals);
  linalg::AMGOptions amg_opts;
  amg_opts.strength_threshold = 0.25;
  amg_opts.double_pairwise = true;
  amg_opts.smooth_prolongation = true;
  amg_opts.smoother_degree = 2;

  std::unique_ptr<linalg::AnisotropicAMG<Real>> local_slot;
  auto& amg = RecycledMomentumAMG::get_or_update(
      amg_slot ? *amg_slot : local_slot, A_s, amg_opts, recycle_amg && amg_slot != nullptr);

  solve_scaled_csr_rhs(A_s, s_rhs, u_sol, amg, is_symmetric_spd, rel_tol, max_iters);
  solve_scaled_csr_rhs(A_s, s_vol, mob_sol, amg, is_symmetric_spd, std::max(rel_tol, 1e-7), max_iters);

  for (Index c = 0; c < n_cells; ++c) {
    const Real min_m = cell_vol[c] / std::max(vals[diag_pos[c]], 1e-30);
    if (!std::isfinite(mob_sol[c]) || mob_sol[c] < min_m) {
      mob_sol[c] = min_m;
    }
  }
}

void solve_momentum_xyz_and_mobility(
    Index n_cells,
    const std::vector<Offset>& row_ptr,
    const std::vector<Index>& col_idx,
    const std::vector<Offset>& diag_pos,
    const std::vector<Real>& vals_x,
    const std::vector<Real>& vals_y,
    const std::vector<Real>& vals_z,
    const std::vector<Real>& rhs_x,
    const std::vector<Real>& rhs_y,
    const std::vector<Real>& rhs_z,
    const std::vector<Real>& cell_vol,
    std::vector<Real>& ux,
    std::vector<Real>& uy,
    std::vector<Real>& uz,
    std::vector<Real>& mob_x,
    std::vector<Real>& mob_y,
    std::vector<Real>& mob_z,
    bool is_symmetric_spd,
    Real rel_tol,
    int max_iters,
    RecycledMomentumAMG* cache = nullptr,
    bool recycle_amg = false) {
  auto diags_equal = [&](const std::vector<Real>& a, const std::vector<Real>& b) {
    for (Index c = 0; c < n_cells; ++c) {
      const Offset d = diag_pos[c];
      if (std::abs(a[d] - b[d]) > 1e-12 * std::max({std::abs(a[d]), std::abs(b[d]), 1.0})) {
        return false;
      }
    }
    return true;
  };

  const bool eq_xy = diags_equal(vals_x, vals_y);
  const bool eq_xz = diags_equal(vals_x, vals_z);

  if (eq_xy && eq_xz) {
    Real max_diag = 0.0;
    for (Index c = 0; c < n_cells; ++c) max_diag = std::max(max_diag, std::abs(vals_x[diag_pos[c]]));
    const Real inv_scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;

    std::vector<Real> s_vals(vals_x.size());
    for (size_t k = 0; k < vals_x.size(); ++k) s_vals[k] = vals_x[k] * inv_scale;
    std::vector<Real> sx(n_cells), sy(n_cells), sz(n_cells), sv(n_cells);
    for (Index c = 0; c < n_cells; ++c) {
      sx[c] = rhs_x[c] * inv_scale;
      sy[c] = rhs_y[c] * inv_scale;
      sz[c] = rhs_z[c] * inv_scale;
      sv[c] = cell_vol[c] * inv_scale;
    }

    const auto A_s = linalg::CSRMatrix<Real>::from_host(n_cells, n_cells, row_ptr, col_idx, s_vals);
    linalg::AMGOptions amg_opts;
    amg_opts.strength_threshold = 0.25;
    amg_opts.double_pairwise = true;
    amg_opts.smooth_prolongation = true;
    amg_opts.smoother_degree = 2;

    std::unique_ptr<linalg::AnisotropicAMG<Real>> local_slot;
    auto& amg = RecycledMomentumAMG::get_or_update(
        cache ? cache->amg_x : local_slot, A_s, amg_opts, recycle_amg && cache != nullptr);

    solve_scaled_csr_rhs(A_s, sx, ux, amg, is_symmetric_spd, rel_tol, max_iters);
    solve_scaled_csr_rhs(A_s, sy, uy, amg, is_symmetric_spd, rel_tol, max_iters);
    solve_scaled_csr_rhs(A_s, sz, uz, amg, is_symmetric_spd, rel_tol, max_iters);
    solve_scaled_csr_rhs(A_s, sv, mob_x, amg, is_symmetric_spd, std::max(rel_tol, 1e-7), max_iters);
    for (Index c = 0; c < n_cells; ++c) {
      const Real min_m = cell_vol[c] / std::max(vals_x[diag_pos[c]], 1e-30);
      if (!std::isfinite(mob_x[c]) || mob_x[c] < min_m) mob_x[c] = min_m;
    }
    mob_y = mob_x;
    mob_z = mob_x;
    return;
  }

  if (eq_xz) {
    Real max_diag = 0.0;
    for (Index c = 0; c < n_cells; ++c) max_diag = std::max(max_diag, std::abs(vals_x[diag_pos[c]]));
    const Real inv_scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;

    std::vector<Real> s_vals(vals_x.size());
    for (size_t k = 0; k < vals_x.size(); ++k) s_vals[k] = vals_x[k] * inv_scale;
    std::vector<Real> sx(n_cells), sz(n_cells), sv(n_cells);
    for (Index c = 0; c < n_cells; ++c) {
      sx[c] = rhs_x[c] * inv_scale;
      sz[c] = rhs_z[c] * inv_scale;
      sv[c] = cell_vol[c] * inv_scale;
    }

    const auto A_s = linalg::CSRMatrix<Real>::from_host(n_cells, n_cells, row_ptr, col_idx, s_vals);
    linalg::AMGOptions amg_opts;
    amg_opts.strength_threshold = 0.25;
    amg_opts.double_pairwise = true;
    amg_opts.smooth_prolongation = true;
    amg_opts.smoother_degree = 2;

    std::unique_ptr<linalg::AnisotropicAMG<Real>> local_slot;
    auto& amg = RecycledMomentumAMG::get_or_update(
        cache ? cache->amg_x : local_slot, A_s, amg_opts, recycle_amg && cache != nullptr);

    solve_scaled_csr_rhs(A_s, sx, ux, amg, is_symmetric_spd, rel_tol, max_iters);
    solve_scaled_csr_rhs(A_s, sz, uz, amg, is_symmetric_spd, rel_tol, max_iters);
    solve_scaled_csr_rhs(A_s, sv, mob_x, amg, is_symmetric_spd, std::max(rel_tol, 1e-7), max_iters);
    for (Index c = 0; c < n_cells; ++c) {
      const Real min_m = cell_vol[c] / std::max(vals_x[diag_pos[c]], 1e-30);
      if (!std::isfinite(mob_x[c]) || mob_x[c] < min_m) mob_x[c] = min_m;
    }
    mob_z = mob_x;

    solve_momentum_and_mobility(
        n_cells, row_ptr, col_idx, diag_pos, vals_y, rhs_y, cell_vol, uy, mob_y, is_symmetric_spd,
        rel_tol, max_iters, cache ? &cache->amg_y : nullptr, recycle_amg);
    return;
  }

  solve_momentum_and_mobility(
      n_cells, row_ptr, col_idx, diag_pos, vals_x, rhs_x, cell_vol, ux, mob_x, is_symmetric_spd,
      rel_tol, max_iters, cache ? &cache->amg_x : nullptr, recycle_amg);
  solve_momentum_and_mobility(
      n_cells, row_ptr, col_idx, diag_pos, vals_y, rhs_y, cell_vol, uy, mob_y, is_symmetric_spd,
      rel_tol, max_iters, cache ? &cache->amg_y : nullptr, recycle_amg);
  solve_momentum_and_mobility(
      n_cells, row_ptr, col_idx, diag_pos, vals_z, rhs_z, cell_vol, uz, mob_z, is_symmetric_spd,
      rel_tol, max_iters, cache ? &cache->amg_z : nullptr, recycle_amg);
}

}  // namespace

void FillPackSolver::solve_linear_system(
    const linalg::CSRMatrix<Real>& A,
    const std::vector<Real>& h_rhs,
    std::vector<Real>& h_x,
    bool is_symmetric_spd,
    Real rel_tol,
    bool allow_mixed_precision) const {
  const Index n = A.num_rows;

  // Normalize system by 1 / max_abs_diag so AMG, FP32 preconditioners, and Krylov tolerances
  // are invariant to tiny SI cell volumes (~1e-9 m^3) and high viscosities (~1e6 Pa*s).
  auto d_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, A.diag);
  Real max_diag = 0.0;
  for (Index i = 0; i < n; ++i) {
    max_diag = std::max(max_diag, std::abs(d_h(i)));
  }
  const Real inv_scale = (max_diag > 1e-30) ? (1.0 / max_diag) : 1.0;

  linalg::CSRMatrix<Real> A_s;
  A_s.num_rows = A.num_rows;
  A_s.num_cols = A.num_cols;
  A_s.nnz = A.nnz;
  A_s.row_ptr = A.row_ptr;
  A_s.col_idx = A.col_idx;
  A_s.values = View1D<Real>("fvm_scaled_vals", A.values.extent(0));
  auto src_v = A.values;
  auto dst_v = A_s.values;
  Kokkos::parallel_for(
      "fvm::scale_csr", A.values.extent(0),
      KOKKOS_LAMBDA(const Offset k) { dst_v(k) = src_v(k) * inv_scale; });
  A_s.extract_diagonal();

  std::vector<Real> s_rhs(static_cast<size_t>(n));
  for (Index i = 0; i < n; ++i) s_rhs[i] = h_rhs[i] * inv_scale;

  linalg::AMGOptions amg_opts;
  amg_opts.strength_threshold = 0.25;
  amg_opts.double_pairwise = true;
  amg_opts.smooth_prolongation = true;
  amg_opts.smoother_degree = 2;

  if (is_symmetric_spd && allow_mixed_precision && config_.use_mixed_precision_amg && n > 64) {
    linalg::MixedPrecisionAMG mp_amg(A_s, amg_opts);
    View1D<Real> b("fvm_lin_b", n);
    View1D<Real> x("fvm_lin_x", n);
    auto b_m = Kokkos::create_mirror_view(b);
    auto x_m = Kokkos::create_mirror_view(x);
    for (Index i = 0; i < n; ++i) {
      b_m(i) = s_rhs[i];
      x_m(i) = h_x[i];
    }
    Kokkos::deep_copy(b, b_m);
    Kokkos::deep_copy(x, x_m);
    linalg::SolverOptions opts;
    opts.max_iters = config_.max_lin_iters;
    opts.rel_tol = rel_tol;
    opts.abs_tol = 1e-30;
    opts.restart = 30;
    linalg::solve_fgmres(A_s, b, x, mp_amg, opts);
    Kokkos::deep_copy(x_m, x);
    for (Index i = 0; i < n; ++i) h_x[i] = x_m(i);
    return;
  }

  linalg::AnisotropicAMG<Real> amg(A_s, amg_opts);
  solve_scaled_csr_rhs(A_s, s_rhs, h_x, amg, is_symmetric_spd, rel_tol, config_.max_lin_iters);
}

void FillPackSolver::solve_energy_equation(
    Real dt,
    bool include_convection,
    bool include_viscous_heating,
    bool include_compression_heating,
    const std::vector<PatchBC>& active_bcs,
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    const std::vector<Real>& p,
    const std::vector<Real>& p_old,
    const std::vector<Vec3>& grad_p,
    const std::vector<Real>& mdot_f,
    const std::vector<Real>& phi,
    const std::vector<Real>& rho,
    const std::vector<Real>& eta_poly,
    const std::vector<Real>& gamma_dot,
    const std::vector<Real>& T_old,
    std::vector<Real>& T,
    std::vector<uint8_t>& frozen) {
  const Index n = m_.n_cells;
  std::vector<Real> k_cell(static_cast<size_t>(n), 0.2);
  std::vector<Real> cp_cell(static_cast<size_t>(n), 2000.0);
  std::vector<Real> beta_cell(static_cast<size_t>(n), 0.0);

  // Kokkos device-resident cell thermal property evaluation (rho_poly, cp, k, beta) on FVMState Views.
  copy_vec_to_view(T, state_.T);
  copy_vec_to_view(p, state_.p);
  copy_vec_to_view(phi, state_.phi);
  {
    const auto mat = material_;
    const Real rho_air = config_.rho_air;
    auto T_v = state_.T;
    auto p_v = state_.p;
    auto phi_v = state_.phi;
    auto cp_v = dev_.cp_cell;
    auto k_v = dev_.k_cell;
    auto beta_v = dev_.beta_poly;
    Kokkos::parallel_for(
        "fvm::energy_cell_props", n, KOKKOS_LAMBDA(const Index c) {
          const Real ph = Kokkos::fmin(Kokkos::fmax(phi_v(c), 0.0), 1.0);
          const Real Tc = T_v(c);
          const Real pc = p_v(c);
          const Real rho_poly = mat.density(Tc, pc);
          const Real cp_poly = mat.cp(Tc);
          const Real k_poly = mat.thermal_conductivity(Tc);
          const Real rho_mix = Kokkos::fmax(ph * rho_poly + (1.0 - ph) * rho_air, 1e-6);
          cp_v(c) = (ph * rho_poly * cp_poly + (1.0 - ph) * rho_air * kAirCp) / rho_mix;
          k_v(c) = ph * k_poly + (1.0 - ph) * kAirK;
          beta_v(c) = include_compression_heating ? mat.thermal_expansion_beta(Tc, pc) : 0.0;
        });
    Kokkos::fence();
    copy_view_to_vec(dev_.cp_cell, cp_cell);
    copy_view_to_vec(dev_.k_cell, k_cell);
    if (include_compression_heating) {
      copy_view_to_vec(dev_.beta_poly, beta_cell);
    }
  }

  std::vector<Real> vals(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> base_rhs(static_cast<size_t>(n), 0.0);

  // Transient term + volumetric sources (viscous dissipation & adiabatic compression heating).
  for (Index c = 0; c < n; ++c) {
    const Real Vc = m_.cell_vol[c];
    Real diag = 0.0;
    Real rhs_c = 0.0;

    if (dt > 0.0) {
      const Real cap = rho[c] * cp_cell[c] * Vc / dt;
      diag += cap;
      rhs_c += cap * T_old[c];
    }

    const Real ph = std::clamp(phi[c], 0.0, 1.0);
    if (include_viscous_heating && ph > 1e-4) {
      rhs_c += Vc * ph * eta_poly[c] * gamma_dot[c] * gamma_dot[c];
    }
    if (include_compression_heating && dt > 0.0 && ph > 1e-4) {
      const Real dpdt = (p[c] - p_old[c]) / dt;
      const Real u_gradp = ux[c] * grad_p[c].x + uy[c] * grad_p[c].y + uz[c] * grad_p[c].z;
      rhs_c += Vc * ph * beta_cell[c] * T[c] * (dpdt + u_gradp);
    }

    vals[sparsity_.diag_pos[c]] += diag;
    base_rhs[c] = rhs_c;
  }

  // Interior faces: harmonic conduction + continuity-consistent upwind convection.
  std::vector<Real> k_face(static_cast<size_t>(m_.n_faces), 0.2);
  for (Index f = 0; f < m_.n_int_faces; ++f) {
    const Index own = m_.f_own[f];
    const Index nei = m_.f_nei[f];
    const Real g = m_.f_w[f];
    const Real kP = k_cell[own];
    const Real kN = k_cell[nei];
    const Real denom = (1.0 - g) * kN + g * kP;
    const Real kf = (denom > 1e-30) ? (kP * kN / denom) : 0.5 * (kP + kN);
    k_face[f] = kf;

    const Real cond = kf * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
    vals[sparsity_.diag_pos[own]] += cond;
    vals[sparsity_.diag_pos[nei]] += cond;
    vals[sparsity_.face_own_nei_pos[f]] -= cond;
    vals[sparsity_.face_nei_own_pos[f]] -= cond;

    if (include_convection) {
      const Real mf = mdot_f[f];
      if (mf > 0.0) {
        // Outflow from own -> inflow to nei (non-conservative continuity-consistent upwind).
        const Real conv = mf * cp_cell[nei];
        vals[sparsity_.diag_pos[nei]] += conv;
        vals[sparsity_.face_nei_own_pos[f]] -= conv;
      } else if (mf < 0.0) {
        // Inflow to own from nei.
        const Real conv = (-mf) * cp_cell[own];
        vals[sparsity_.diag_pos[own]] += conv;
        vals[sparsity_.face_own_nei_pos[f]] -= conv;
      }
    }
  }

  // Boundary faces: isothermal wall, Robin convective wall, inlet thermal BC, adiabatic symmetry/outlet.
  for (Index f = m_.n_int_faces; f < m_.n_faces; ++f) {
    const Index own = m_.f_own[f];
    const int32_t pid = m_.f_pat[f];
    const PatchBC& bc =
        (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
    const Real kf = k_cell[own];
    k_face[f] = kf;
    const Real cond = kf * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);

    if (bc.type == PatchBCType::Wall) {
      if (bc.fixed_temp) {
        vals[sparsity_.diag_pos[own]] += cond;
        base_rhs[own] += cond * bc.temperature;
      } else if (bc.h_conv > 0.0) {
        const Real hA = bc.h_conv * m_.f_area[f];
        const Real k_eff = (cond * hA) / std::max(cond + hA, 1e-30);
        vals[sparsity_.diag_pos[own]] += k_eff;
        base_rhs[own] += k_eff * bc.temperature;
      }
    } else if (bc.type == PatchBCType::Inlet) {
      const Real mf = mdot_f[f];  // negative for inflow into owner
      if (bc.fixed_temp) {
        vals[sparsity_.diag_pos[own]] += cond;
        base_rhs[own] += cond * bc.temperature;
        if (include_convection && mf < 0.0) {
          const Real conv = (-mf) * cp_cell[own];
          vals[sparsity_.diag_pos[own]] += conv;
          base_rhs[own] += conv * bc.temperature;
        }
      }
    }
  }

  const auto A = make_csr(vals);
  const bool is_sym = !include_convection;

  // Solve with deferred non-orthogonal conduction correction.
  std::vector<Real> rhs = base_rhs;
  std::vector<Vec3> grad_T;
  const int n_noc = std::max(0, config_.non_ortho_correctors);
  for (int noc = 0; noc <= n_noc; ++noc) {
    if (noc > 0) {
      compute_temperature_gradient(T, active_bcs, grad_T);
      rhs = base_rhs;
      for (Index c = 0; c < n; ++c) {
        Real corr = 0.0;
        for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
          const Index fid = m_.cf_ids[k];
          const Vec3 kf_vec{m_.f_kx[fid], m_.f_ky[fid], m_.f_kz[fid]};
          if (norm2(kf_vec) <= 1e-30) continue;
          const Real sgn = static_cast<Real>(m_.cf_sgn[k]);
          const Index own = m_.f_own[fid];
          const Index nei = m_.f_nei[fid];
          Vec3 gf{};
          if (nei >= 0) {
            const Real g = m_.f_w[fid];
            gf = g * grad_T[own] + (1.0 - g) * grad_T[nei];
          } else {
            const int32_t pid = m_.f_pat[fid];
            const PatchBC& bc =
                (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
            if (!bc.fixed_temp || (bc.type != PatchBCType::Wall && bc.type != PatchBCType::Inlet)) {
              continue;
            }
            gf = grad_T[own];
          }
          corr += sgn * k_face[fid] * dot(kf_vec, gf);
        }
        rhs[c] += corr;
      }
    }
    solve_linear_system(A, rhs, T, is_sym, config_.energy_rel_tol, false);
  }

  // Kokkos device-resident temperature clamping and frozen-layer mask update on FVMState Views.
  copy_vec_to_view(T, state_.T);
  {
    const bool track_frz = config_.track_frozen_layer && !material_.use_power_law;
    const Real T_nf = material_.cross_wlf.T_no_flow;
    auto T_v = state_.T;
    auto phi_v = state_.phi;
    auto frz_v = state_.frozen;
    Kokkos::parallel_for(
        "fvm::energy_clamp_and_freeze", n, KOKKOS_LAMBDA(const Index c) {
          const Real Tc = Kokkos::fmin(Kokkos::fmax(T_v(c), 200.0), 1200.0);
          T_v(c) = Tc;
          frz_v(c) = (track_frz && phi_v(c) >= 0.5 && Tc <= T_nf) ? uint8_t{1} : uint8_t{0};
        });
    Kokkos::fence();
    copy_view_to_vec(state_.T, T);
    copy_view_to_vec(state_.frozen, frozen);
  }
}

Real FillPackSolver::advect_vof_mules(
    Real dt,
    Real current_time,
    const std::vector<PatchBC>& active_bcs,
    const std::vector<uint8_t>& vent_open,
    const std::vector<Real>& G_f,
    const std::vector<Real>& rho_poly_old,
    const std::vector<Real>& rho_poly_new,
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    std::vector<Real>& phi,
    std::vector<Real>& fill_time,
    std::vector<Vec3>& arrival_dir,
    std::vector<Real>& weld_angle) {
  const Index n = m_.n_cells;
  const Index nf = m_.n_faces;

  // Determine guaranteed-bounded subcycle count from cell-wise inflow Courant number
  // AND open-vent remaining air capacity so polymer stays strictly in [0, 1] with zero vent leakage.
  Real max_cfl = 0.0;
  for (Index c = 0; c < n; ++c) {
    Real inflow_mass = 0.0;
    Real open_vent_outflow = 0.0;
    for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
      const Index fid = m_.cf_ids[k];
      const Real sf_G = static_cast<Real>(m_.cf_sgn[k]) * G_f[fid];
      if (sf_G < 0.0) {
        inflow_mass += (-sf_G);
      } else if (m_.f_nei[fid] < 0 && vent_open[fid]) {
        const int32_t pid = m_.f_pat[fid];
        if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
            active_bcs[pid].type == PatchBCType::Vent) {
          open_vent_outflow += sf_G;
        }
      }
    }
    const Real cell_cap = std::max(std::min(rho_poly_old[c], rho_poly_new[c]) * m_.cell_vol[c], 1e-30);
    max_cfl = std::max(max_cfl, (dt * inflow_mass) / cell_cap);
    if (open_vent_outflow > 0.0 && phi[c] < 0.999) {
      const Real air_cap = std::max((1.0 - phi[c]) * cell_cap, 1e-4 * cell_cap);
      max_cfl = std::max(max_cfl, (dt * open_vent_outflow) / air_cap);
    }
  }

  const int n_sub = std::max(config_.vof_subcycles, static_cast<int>(std::ceil(1.25 * max_cfl)));
  const int n_sub_clamped = std::clamp(n_sub, 1, 200);
  const Real sub_dt = dt / static_cast<Real>(n_sub_clamped);

  std::vector<Real> G_low(static_cast<size_t>(nf), 0.0);
  std::vector<Real> A_anti(static_cast<size_t>(nf), 0.0);
  std::vector<Real> phi_low(static_cast<size_t>(n), 0.0);
  std::vector<Real> P_plus(static_cast<size_t>(n), 0.0);
  std::vector<Real> P_minus(static_cast<size_t>(n), 0.0);
  std::vector<Real> R_plus(static_cast<size_t>(n), 0.0);
  std::vector<Real> R_minus(static_cast<size_t>(n), 0.0);
  std::vector<Vec3> grad_phi(static_cast<size_t>(n), Vec3{0.0, 0.0, 0.0});
  std::vector<GradBCType> phi_bct(static_cast<size_t>(nf), GradBCType::MirrorZeroGrad);
  std::vector<Real> phi_bcv(static_cast<size_t>(nf), 0.0);

  for (Index f = m_.n_int_faces; f < nf; ++f) {
    const int32_t pid = m_.f_pat[f];
    const PatchBC& bc =
        (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
    if (bc.type == PatchBCType::Inlet) {
      phi_bct[f] = GradBCType::Dirichlet;
      phi_bcv[f] = bc.phi_inlet;
    }
  }

  Real step_net_inflow_mass = 0.0;
  std::vector<Real> phi_start = phi;

  for (int sub = 0; sub < n_sub_clamped; ++sub) {
    const Real f0 = static_cast<Real>(sub) / static_cast<Real>(n_sub_clamped);
    const Real f1 = static_cast<Real>(sub + 1) / static_cast<Real>(n_sub_clamped);

    compute_scalar_grad_wlsq(phi, phi_bct, phi_bcv, grad_phi);

    // 1. Low-order upwind fluxes & compressive HRIC/MULES high-order anti-diffusive fluxes.
    for (Index f = 0; f < m_.n_int_faces; ++f) {
      const Index own = m_.f_own[f];
      const Index nei = m_.f_nei[f];
      const Real gf = G_f[f];
      const Real phi_up = (gf >= 0.0) ? phi[own] : phi[nei];
      const Real phi_dn = (gf >= 0.0) ? phi[nei] : phi[own];
      G_low[f] = gf * phi_up;

      // Compressive algebraic VOF flux (HRIC downwind blend + interface compression along n_int).
      const Real g = m_.f_w[f];
      const Vec3 gphi_f = g * grad_phi[own] + (1.0 - g) * grad_phi[nei];
      const Real gphi_mag = norm(gphi_f);
      const Real area = std::max(m_.f_area[f], 1e-30);
      const Vec3 nhat{m_.f_sx[f] / area, m_.f_sy[f] / area, m_.f_sz[f] / area};

      Real cos_theta = 0.0;
      if (gphi_mag > 1e-12) {
        cos_theta = std::abs(dot(gphi_f, nhat)) / gphi_mag;
      }

      // Smooth compressive factor: sharpens when interface normal aligns with face normal.
      const Real phi_lin = g * phi[own] + (1.0 - g) * phi[nei];
      const Real phi_hric = (1.0 - cos_theta) * phi_lin + cos_theta * phi_dn;
      const Real comp_sign = (gphi_mag > 1e-12) ? (dot(gphi_f, nhat) / gphi_mag) : 0.0;
      const Real G_comp =
          config_.vof_c_alpha * std::abs(gf) * comp_sign * phi_lin * (1.0 - phi_lin);
      const Real G_high = gf * phi_hric + G_comp;
      A_anti[f] = G_high - G_low[f];
    }

    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const Index own = m_.f_own[f];
      const int32_t pid = m_.f_pat[f];
      const PatchBC& bc =
          (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
      const Real gf = G_f[f];
      A_anti[f] = 0.0;

      if (bc.type == PatchBCType::Inlet) {
        G_low[f] = (gf <= 0.0) ? (gf * bc.phi_inlet) : (gf * phi[own]);
      } else if (bc.type == PatchBCType::Vent) {
        // Permeable air-only vent: air exits freely, polymer is blocked at the 20-micron parting vent.
        G_low[f] = 0.0;
      } else if (bc.type == PatchBCType::Outlet) {
        G_low[f] = (gf >= 0.0) ? (gf * phi[own]) : (gf * bc.phi_inlet);
      } else {
        G_low[f] = 0.0;
      }
      step_net_inflow_mass += (-sub_dt * G_low[f]);
    }

    // 2. Guaranteed-bounded low-order update.
    for (Index c = 0; c < n; ++c) {
      const Real rho0 = rho_poly_old[c] + f0 * (rho_poly_new[c] - rho_poly_old[c]);
      const Real rho1 = rho_poly_old[c] + f1 * (rho_poly_new[c] - rho_poly_old[c]);
      const Real Vc = m_.cell_vol[c];
      Real net_out = 0.0;
      for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
        net_out += static_cast<Real>(m_.cf_sgn[k]) * G_low[m_.cf_ids[k]];
      }
      const Real m_new = rho0 * Vc * phi[c] - sub_dt * net_out;
      phi_low[c] = m_new / std::max(rho1 * Vc, 1e-30);
    }

    // 3. Zalesak / MULES flux limiter keeping phi strictly in [0, 1] while preserving exact mass.
    std::fill(P_plus.begin(), P_plus.end(), 0.0);
    std::fill(P_minus.begin(), P_minus.end(), 0.0);
    for (Index f = 0; f < m_.n_int_faces; ++f) {
      const Index own = m_.f_own[f];
      const Index nei = m_.f_nei[f];
      const Real af = A_anti[f];
      if (af > 0.0) {
        P_minus[own] += af;
        P_plus[nei] += af;
      } else if (af < 0.0) {
        P_plus[own] += (-af);
        P_minus[nei] += (-af);
      }
    }

    // Kokkos device-resident MULES cell limiter computation on FVMState/DeviceWorkBuffers Views.
    mules_limiter_and_clip_device(
        sub_dt, f1, rho_poly_old, rho_poly_new, phi_low, P_plus, P_minus, R_plus, R_minus,
        nullptr, nullptr);

    // Apply limited anti-diffusive fluxes symmetrically to owner & neighbor (exact telescoping conservation!).
    std::vector<Real> anti_div(static_cast<size_t>(n), 0.0);
    for (Index f = 0; f < m_.n_int_faces; ++f) {
      const Index own = m_.f_own[f];
      const Index nei = m_.f_nei[f];
      const Real af = A_anti[f];
      Real lam = 0.0;
      if (af > 0.0) {
        lam = std::min(R_minus[own], R_plus[nei]);
      } else if (af < 0.0) {
        lam = std::min(R_minus[nei], R_plus[own]);
      }
      const Real lim_af = lam * af;
      anti_div[own] += lim_af;
      anti_div[nei] -= lim_af;
    }

    // Kokkos device-resident MULES bounded [0, 1] clipping update directly onto state_.phi.
    mules_limiter_and_clip_device(
        sub_dt, f1, rho_poly_old, rho_poly_new, phi_low, P_plus, P_minus, R_plus, R_minus,
        &anti_div, &phi);
  }

  // Update melt-front arrival time & weld/meld impingement angle detection.
  for (Index c = 0; c < n; ++c) {
    if (phi_start[c] < 0.5 && phi[c] >= 0.5) {
      if (fill_time[c] < 0.0) {
        fill_time[c] = current_time;
      }
      Vec3 v{ux[c], uy[c], uz[c]};
      const Real vmag = norm(v);
      if (vmag > 1e-12) {
        arrival_dir[c] = v / vmag;
      } else {
        const Real gmag = norm(grad_phi[c]);
        arrival_dir[c] = (gmag > 1e-12) ? (-grad_phi[c] / gmag) : Vec3{1.0, 0.0, 0.0};
      }

      if (config_.detect_weld_lines) {
        // Inspect pairs of already-filled neighbors to detect converging melt fronts.
        std::vector<Index> filled_neis;
        for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
          const Index fid = m_.cf_ids[k];
          const Index nei = m_.f_nei[fid];
          if (nei < 0) continue;
          const Index other = (m_.f_own[fid] == c) ? nei : m_.f_own[fid];
          if (phi[other] >= 0.5 && norm2(arrival_dir[other]) > 0.25) {
            filled_neis.push_back(other);
          }
        }
        Real min_angle = weld_angle[c];
        for (size_t i = 0; i < filled_neis.size(); ++i) {
          const Index n1 = filled_neis[i];
          const Vec3 v1 = arrival_dir[n1];
          const Vec3 x1{m_.cell_cx[n1], m_.cell_cy[n1], m_.cell_cz[n1]};
          for (size_t j = i + 1; j < filled_neis.size(); ++j) {
            const Index n2 = filled_neis[j];
            const Vec3 v2 = arrival_dir[n2];
            const Vec3 x2{m_.cell_cx[n2], m_.cell_cy[n2], m_.cell_cz[n2]};
            // Must be converging toward each other, not diverging around an obstacle.
            if (dot(x2 - x1, v1 - v2) <= 0.0) continue;
            const Real cos_imp = std::clamp(-dot(v1, v2), -1.0, 1.0);
            const Real theta_deg = std::acos(cos_imp) * (180.0 / kPi);
            if (theta_deg < min_angle) min_angle = theta_deg;
          }
        }
        weld_angle[c] = min_angle;
      }
    }
  }

  return step_net_inflow_mass;
}

void FillPackSolver::sync_state_to_device(
    const std::vector<Real>& ux,
    const std::vector<Real>& uy,
    const std::vector<Real>& uz,
    const std::vector<Real>& p,
    const std::vector<Real>& T,
    const std::vector<Real>& rho,
    const std::vector<Real>& eta,
    const std::vector<Real>& phi,
    const std::vector<Real>& phi_old,
    const std::vector<Real>& gamma_dot,
    const std::vector<Real>& fill_time,
    const std::vector<uint8_t>& frozen,
    const std::vector<Real>& weld_angle,
    const std::vector<uint8_t>& air_trap,
    const std::vector<Real>& mdot_f) {
  copy_vec_to_view(ux, state_.ux);
  copy_vec_to_view(uy, state_.uy);
  copy_vec_to_view(uz, state_.uz);
  copy_vec_to_view(p, state_.p);
  copy_vec_to_view(T, state_.T);
  copy_vec_to_view(rho, state_.rho);
  copy_vec_to_view(eta, state_.eta);
  copy_vec_to_view(phi, state_.phi);
  copy_vec_to_view(phi_old, state_.phi_old);
  copy_vec_to_view(gamma_dot, state_.gamma_dot);
  copy_vec_to_view(fill_time, state_.fill_time);
  copy_vec_to_view(frozen, state_.frozen);
  copy_vec_to_view(weld_angle, state_.weld_angle);
  copy_vec_to_view(air_trap, state_.air_trap_flag);
  copy_vec_to_view(mdot_f, state_.mdot_f);
}

Real FillPackSolver::compute_fill_fraction() const {
  auto phi_v = state_.phi;
  auto vol_v = mesh_.cell_vol;
  Real vol_filled = 0.0;
  Kokkos::parallel_reduce(
      "fvm::reduce_fill_fraction", m_.n_cells,
      KOKKOS_LAMBDA(const Index c, Real& acc) {
        acc += Kokkos::fmin(Kokkos::fmax(phi_v(c), 0.0), 1.0) * vol_v(c);
      },
      vol_filled);
  return (total_volume_ > 1e-30) ? std::clamp(vol_filled / total_volume_, 0.0, 1.0) : 0.0;
}

Real FillPackSolver::compute_polymer_mass() const {
  auto phi_v = state_.phi;
  auto T_v = state_.T;
  auto p_v = state_.p;
  auto vol_v = mesh_.cell_vol;
  const auto mat = material_;
  Real mass = 0.0;
  Kokkos::parallel_reduce(
      "fvm::reduce_polymer_mass", m_.n_cells,
      KOKKOS_LAMBDA(const Index c, Real& acc) {
        acc += mat.density(T_v(c), p_v(c)) *
               Kokkos::fmin(Kokkos::fmax(phi_v(c), 0.0), 1.0) * vol_v(c);
      },
      mass);
  return mass;
}

Real FillPackSolver::compute_clamp_force() const {
  Vec3 d = config_.clamp_direction;
  const Real dn = norm(d);
  if (dn > 1e-30) d = d / dn;

  auto p_v = state_.p;
  auto f_own = mesh_.face_owner;
  auto f_sx = mesh_.face_sx;
  auto f_sy = mesh_.face_sy;
  auto f_sz = mesh_.face_sz;
  const Index n_int = m_.n_int_faces;
  const Index n_bnd = m_.n_faces - n_int;
  const Real p_amb = config_.p_ambient;

  Real force = 0.0;
  Kokkos::parallel_reduce(
      "fvm::reduce_clamp_force", n_bnd,
      KOKKOS_LAMBDA(const Index bf, Real& acc) {
        const Index f = n_int + bf;
        const Vec3 sf{f_sx(f), f_sy(f), f_sz(f)};
        const Real proj = dot(sf, d);
        if (proj > 0.0) {
          const Index own = f_own(f);
          const Real p_gauge = Kokkos::fmax(0.0, p_v(own) - p_amb);
          acc += p_gauge * proj;
        }
      },
      force);
  return force;
}

Real FillPackSolver::compute_frozen_fraction() const {
  auto frz_v = state_.frozen;
  auto vol_v = mesh_.cell_vol;
  Real vol_frz = 0.0;
  Kokkos::parallel_reduce(
      "fvm::reduce_frozen_fraction", m_.n_cells,
      KOKKOS_LAMBDA(const Index c, Real& acc) {
        if (frz_v(c)) acc += vol_v(c);
      },
      vol_frz);
  return (total_volume_ > 1e-30) ? (vol_frz / total_volume_) : 0.0;
}

Index FillPackSolver::detect_air_traps() {
  const auto phi_h = state_.host_phi();
  const Index n = m_.n_cells;
  std::vector<uint8_t> reachable(static_cast<size_t>(n), uint8_t{0});
  std::queue<Index> q;

  // Seed BFS from every air cell touching an Outlet or Vent patch.
  for (Index f = m_.n_int_faces; f < m_.n_faces; ++f) {
    const int32_t pid = m_.f_pat[f];
    if (pid < 0 || static_cast<size_t>(pid) >= patch_bcs_.size()) continue;
    const PatchBCType bct = patch_bcs_[pid].type;
    if (bct == PatchBCType::Outlet || bct == PatchBCType::Vent) {
      const Index own = m_.f_own[f];
      if (phi_h[own] < 0.5 && !reachable[own]) {
        reachable[own] = uint8_t{1};
        q.push(own);
      }
    }
  }

  while (!q.empty()) {
    const Index c = q.front();
    q.pop();
    for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
      const Index fid = m_.cf_ids[k];
      const Index nei = m_.f_nei[fid];
      if (nei < 0) continue;
      const Index other = (m_.f_own[fid] == c) ? nei : m_.f_own[fid];
      if (phi_h[other] < 0.5 && !reachable[other]) {
        reachable[other] = uint8_t{1};
        q.push(other);
      }
    }
  }

  auto at_m = Kokkos::create_mirror_view(state_.air_trap_flag);
  Index count = 0;
  for (Index c = 0; c < n; ++c) {
    if (phi_h[c] < 0.5 && !reachable[c]) {
      at_m(c) = uint8_t{1};
      ++count;
    } else {
      at_m(c) = uint8_t{0};
    }
  }
  Kokkos::deep_copy(state_.air_trap_flag, at_m);
  return count;
}

// ============================================================================
// Tier-1 Entry Point 1: Steady Slit Poiseuille + Brinkman Viscous Heating
// ============================================================================
FillPackResult FillPackSolver::solve_steady_slit_flow(const SteadySlitOptions& opts) {
  const Index n = m_.n_cells;
  const Index nf = m_.n_faces;

  std::vector<Real> ux(n, 0.0), uy(n, 0.0), uz(n, 0.0);
  std::vector<Real> p(n, opts.p_init);
  std::vector<Real> T(n, opts.T_init);
  std::vector<Real> phi(n, 1.0), phi_old(n, 1.0);
  std::vector<Real> rho(n, material_.density(opts.T_init, opts.p_init));
  std::vector<Real> eta_cell(n, material_.viscosity(100.0, opts.T_init, opts.p_init));
  std::vector<Real> eta_face(nf, material_.viscosity(100.0, opts.T_init, opts.p_init));
  std::vector<Real> gd_cell(n, 0.0), gd_face(nf, 0.0);
  std::vector<Real> mdot_f(nf, 0.0);
  std::vector<Real> fill_time(n, 0.0);
  std::vector<Real> weld_angle(n, 180.0);
  std::vector<uint8_t> frozen(n, uint8_t{0}), air_trap(n, uint8_t{0});
  std::vector<uint8_t> vent_open(nf, uint8_t{1});

  const auto& active_bcs = patch_bcs_;

  // Check if any boundary sets fixed pressure.
  bool has_p_bc = false;
  for (Index f = m_.n_int_faces; f < nf; ++f) {
    const int32_t pid = m_.f_pat[f];
    if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
        is_pressure_boundary(active_bcs[pid], true)) {
      has_p_bc = true;
      break;
    }
  }

  // Initialize harmonic pressure field if fixed-pressure BCs exist (with non-orthogonal deferred
  // correction so triangular BLM prism meshes recover exact linear pressure gradients).
  if (has_p_bc) {
    std::vector<Real> pvals(static_cast<size_t>(sparsity_.nnz), 0.0);
    std::vector<Real> prhs_base(n, 0.0);
    for (Index f = 0; f < m_.n_int_faces; ++f) {
      const Index own = m_.f_own[f];
      const Index nei = m_.f_nei[f];
      const Real t = m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
      pvals[sparsity_.diag_pos[own]] += t;
      pvals[sparsity_.diag_pos[nei]] += t;
      pvals[sparsity_.face_own_nei_pos[f]] -= t;
      pvals[sparsity_.face_nei_own_pos[f]] -= t;
    }
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const Index own = m_.f_own[f];
      const int32_t pid = m_.f_pat[f];
      if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
          is_pressure_boundary(active_bcs[pid], true)) {
        const Real t = m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        pvals[sparsity_.diag_pos[own]] += t;
        prhs_base[own] += t * pressure_boundary_value(active_bcs[pid], config_.p_ambient);
      }
    }
    const auto A_harm = make_csr(pvals);
    solve_linear_system(A_harm, prhs_base, p, true, 1e-12, false);
    const int n_no = std::max(config_.non_ortho_correctors, 4);
    std::vector<Vec3> gp_init(n);
    std::vector<Real> prhs(n, 0.0);
    for (int nc = 0; nc < n_no; ++nc) {
      compute_pressure_gradient(p, active_bcs, vent_open, gp_init);
      prhs = prhs_base;
      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Vec3 kf{m_.f_kx[f], m_.f_ky[f], m_.f_kz[f]};
        if (norm2(kf) > 1e-30) {
          const Index own = m_.f_own[f];
          const Index nei = m_.f_nei[f];
          const Real g = m_.f_w[f];
          const Real corr = dot(g * gp_init[own] + (1.0 - g) * gp_init[nei], kf);
          prhs[own] += corr;
          prhs[nei] -= corr;
        }
      }
      solve_linear_system(A_harm, prhs, p, true, 1e-12, false);
    }
  }

  std::vector<Vec3> grad_ux(n), grad_uy(n), grad_uz(n), grad_p(n);
  std::vector<Real> aP_x(n, 1.0), aP_y(n, 1.0), aP_z(n, 1.0);
  std::vector<Real> vals_x(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> vals_y(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> vals_z(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> rhs_x(n, 0.0), rhs_y(n, 0.0), rhs_z(n, 0.0);
  std::vector<Real> p_vals(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> p_rhs(n, 0.0), p_corr(n, 0.0);
  std::vector<Real> eta_tan_x(nf, 100.0), eta_tan_y(nf, 100.0), eta_tan_z(nf, 100.0);

  RecycledMomentumAMG mom_amg_cache;
  RecycledMomentumAMG sec_amg_cache;
  const bool use_slip = config_.enable_wall_slip && config_.wall_slip_config.beta_s > 0.0;
  const WallSlipModel slip_model(config_.wall_slip_config);
  const bool use_tangent = config_.use_cross_wlf_tangent && !use_slip;
  const bool use_aa = config_.use_anderson_acceleration && config_.anderson_depth > 0 &&
                      (!use_tangent || opts.solve_energy) && !use_slip;
  FilteredAnderson anderson(
      config_.anderson_depth, config_.anderson_beta, config_.anderson_sin_tol,
      config_.anderson_gamma_cap);

  bool converged = false;
  int iter_done = 0;
  Real max_wall_slip_u = 0.0;

  for (int it = 0; it < opts.max_outer_iters; ++it) {
    iter_done = it + 1;
    std::vector<Real> ux_prev = ux;
    std::vector<Real> uy_prev = uy;
    std::vector<Real> uz_prev = uz;
    std::vector<Real> p_prev = p;
    std::vector<Real> T_prev = T;

    // 1. Compute gradients, shear rate, density, and secant (+ exact 3D component-wise SPD tangent).
    compute_velocity_gradients_and_shear_rate(
        ux, uy, uz, active_bcs, vent_open, grad_ux, grad_uy, grad_uz, gd_cell, gd_face,
        use_slip ? &T : nullptr, use_slip ? &p : nullptr);
    compute_pressure_gradient(p, active_bcs, vent_open, grad_p);

    Real max_u = 0.0;
    for (Index c = 0; c < n; ++c) {
      max_u = std::max(max_u, std::sqrt(ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c]));
    }

    const bool cold_seed = (it == 0 && max_u < 1e-12);
    const bool do_tangent = use_tangent && !cold_seed;
    // Use exact unlagged secant viscosity for Tangent Newton and Anderson AA(m);
    // retain alpha_eta viscosity relaxation only for baseline under-relaxed Picard.
    const Real omega_eta = (cold_seed || do_tangent || use_aa) ? 1.0 : config_.alpha_eta;

    // Kokkos device-resident per-cell Tait density & rheology evaluation over FVMState Views.
    std::vector<Real> empty_buf;
    evaluate_cell_thermo_rheology_device(
        T, p, phi, gd_cell, cold_seed, omega_eta, false, true, opts.T_init, 0.0,
        rho, rho, empty_buf, empty_buf, empty_buf, empty_buf, eta_cell, eta_cell);

    // Kokkos device-resident interior-face secant & SPD directional tangent viscosity evaluation.
    evaluate_interior_face_viscosity_device(
        T, p, phi, gd_face, ux, uy, uz, cold_seed, omega_eta, do_tangent, false, opts.T_init, 0.0,
        eta_face, &eta_tan_x, &eta_tan_y, &eta_tan_z);

    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const Index own = m_.f_own[f];
      const int32_t pid = m_.f_pat[f];
      const PatchBC& bc =
          (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
      Real Tf = T[own];
      if (bc.type == PatchBCType::Wall && bc.fixed_temp) {
        // Half-cell midpoint temperature for 2nd-order wall momentum integral accuracy.
        Tf = 0.5 * (T[own] + bc.temperature);
      } else if (bc.type == PatchBCType::Inlet && bc.fixed_temp) {
        Tf = bc.temperature;
      }
      const Real pf = is_pressure_boundary(bc, true)
                          ? pressure_boundary_value(bc, config_.p_ambient)
                          : p[own];
      const Real gd_eval = cold_seed ? 100.0 : gd_face[f];
      const Real eta_new = material_.viscosity(gd_eval, Tf, pf);
      eta_face[f] = omega_eta * eta_new + (1.0 - omega_eta) * eta_face[f];
      if (do_tangent && gd_eval > 1e-12 &&
          (bc.type == PatchBCType::Wall ||
           (bc.type == PatchBCType::Inlet && !bc.fixed_pressure))) {
        const Vec3 ub = (bc.type == PatchBCType::Inlet) ? bc.velocity : Vec3{};
        const Real inv_d = 1.0 / std::max(m_.f_dist[f], 1e-30);
        const Real inv_gd2 = 1.0 / (gd_eval * gd_eval);
        const Real gx = (ub.x - ux[own]) * inv_d;
        const Real gy = (ub.y - uy[own]) * inv_d;
        const Real gz = (ub.z - uz[own]) * inv_d;
        eta_tan_x[f] = rheology_tangent_viscosity(
            material_, gd_eval, Tf, pf, std::min(1.0, gx * gx * inv_gd2));
        eta_tan_y[f] = rheology_tangent_viscosity(
            material_, gd_eval, Tf, pf, std::min(1.0, gy * gy * inv_gd2));
        eta_tan_z[f] = rheology_tangent_viscosity(
            material_, gd_eval, Tf, pf, std::min(1.0, gz * gz * inv_gd2));
      } else {
        eta_tan_x[f] = eta_face[f];
        eta_tan_y[f] = eta_face[f];
        eta_tan_z[f] = eta_face[f];
      }
    }

    // 2. Assemble implicit viscous (+ optional convective) momentum equations for ux, uy, uz.
    //    When do_tangent == true, assemble exact 3D component-wise SPD directional tangent Jacobian
    //    J_tan_{x,y,z} for the Newton step AND exact secant residual R = A_sec * u - b_phys,
    //    using secant mobility A_sec^{-1} V in Rhie-Chow flux (exact fixed point) and tangent
    //    mobility J_tan^{-1} V in pressure-correction LHS (exact Newton-Schur pressure update).
    std::fill(vals_x.begin(), vals_x.end(), 0.0);
    std::fill(vals_y.begin(), vals_y.end(), 0.0);
    std::fill(vals_z.begin(), vals_z.end(), 0.0);
    std::vector<Real> sec_vals_x, sec_vals_y, sec_vals_z;
    if (do_tangent) {
      sec_vals_x.assign(static_cast<size_t>(sparsity_.nnz), 0.0);
      sec_vals_y.assign(static_cast<size_t>(sparsity_.nnz), 0.0);
      sec_vals_z.assign(static_cast<size_t>(sparsity_.nnz), 0.0);
    }
    std::vector<Real> sec_flux_x(n, 0.0), sec_flux_y(n, 0.0), sec_flux_z(n, 0.0);

    for (Index c = 0; c < n; ++c) {
      const Real Vc = m_.cell_vol[c];
      rhs_x[c] = -Vc * grad_p[c].x + rho[c] * Vc * config_.gravity.x;
      rhs_y[c] = -Vc * grad_p[c].y + rho[c] * Vc * config_.gravity.y;
      rhs_z[c] = -Vc * grad_p[c].z + rho[c] * Vc * config_.gravity.z;
    }

    for (Index f = 0; f < m_.n_int_faces; ++f) {
      const Index own = m_.f_own[f];
      const Index nei = m_.f_nei[f];
      const Real geom = m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
      const Real ef_sec = eta_face[f];
      const Real diff_x = (do_tangent ? eta_tan_x[f] : ef_sec) * geom;
      const Real diff_y = (do_tangent ? eta_tan_y[f] : ef_sec) * geom;
      const Real diff_z = (do_tangent ? eta_tan_z[f] : ef_sec) * geom;

      const Offset d_own = sparsity_.diag_pos[own];
      const Offset d_nei = sparsity_.diag_pos[nei];
      const Offset on_pos = sparsity_.face_own_nei_pos[f];
      const Offset no_pos = sparsity_.face_nei_own_pos[f];

      vals_x[d_own] += diff_x;
      vals_x[d_nei] += diff_x;
      vals_x[on_pos] -= diff_x;
      vals_x[no_pos] -= diff_x;

      vals_y[d_own] += diff_y;
      vals_y[d_nei] += diff_y;
      vals_y[on_pos] -= diff_y;
      vals_y[no_pos] -= diff_y;

      vals_z[d_own] += diff_z;
      vals_z[d_nei] += diff_z;
      vals_z[on_pos] -= diff_z;
      vals_z[no_pos] -= diff_z;

      if (do_tangent) {
        const Real diff_sec = ef_sec * geom;
        sec_vals_x[d_own] += diff_sec;
        sec_vals_x[d_nei] += diff_sec;
        sec_vals_x[on_pos] -= diff_sec;
        sec_vals_x[no_pos] -= diff_sec;
        sec_vals_y[d_own] += diff_sec;
        sec_vals_y[d_nei] += diff_sec;
        sec_vals_y[on_pos] -= diff_sec;
        sec_vals_y[no_pos] -= diff_sec;
        sec_vals_z[d_own] += diff_sec;
        sec_vals_z[d_nei] += diff_sec;
        sec_vals_z[on_pos] -= diff_sec;
        sec_vals_z[no_pos] -= diff_sec;

        const Real fx = diff_sec * (ux[own] - ux[nei]);
        const Real fy = diff_sec * (uy[own] - uy[nei]);
        const Real fz = diff_sec * (uz[own] - uz[nei]);
        sec_flux_x[own] += fx;
        sec_flux_x[nei] -= fx;
        sec_flux_y[own] += fy;
        sec_flux_y[nei] -= fy;
        sec_flux_z[own] += fz;
        sec_flux_z[nei] -= fz;
      }

      if (opts.include_momentum_convection) {
        const Real mf = mdot_f[f];
        if (mf > 0.0) {
          vals_x[d_nei] += mf;
          vals_x[no_pos] -= mf;
          vals_y[d_nei] += mf;
          vals_y[no_pos] -= mf;
          vals_z[d_nei] += mf;
          vals_z[no_pos] -= mf;
          if (do_tangent) {
            sec_vals_x[d_nei] += mf; sec_vals_x[no_pos] -= mf;
            sec_vals_y[d_nei] += mf; sec_vals_y[no_pos] -= mf;
            sec_vals_z[d_nei] += mf; sec_vals_z[no_pos] -= mf;
            sec_flux_x[nei] += mf * (ux[nei] - ux[own]);
            sec_flux_y[nei] += mf * (uy[nei] - uy[own]);
            sec_flux_z[nei] += mf * (uz[nei] - uz[own]);
          }
        } else if (mf < 0.0) {
          const Real amf = -mf;
          vals_x[d_own] += amf;
          vals_x[on_pos] -= amf;
          vals_y[d_own] += amf;
          vals_y[on_pos] -= amf;
          vals_z[d_own] += amf;
          vals_z[on_pos] -= amf;
          if (do_tangent) {
            sec_vals_x[d_own] += amf; sec_vals_x[on_pos] -= amf;
            sec_vals_y[d_own] += amf; sec_vals_y[on_pos] -= amf;
            sec_vals_z[d_own] += amf; sec_vals_z[on_pos] -= amf;
            sec_flux_x[own] += amf * (ux[own] - ux[nei]);
            sec_flux_y[own] += amf * (uy[own] - uy[nei]);
            sec_flux_z[own] += amf * (uz[own] - uz[nei]);
          }
        }
      }

      // Deferred non-orthogonal viscous diffusion correction (evaluated with exact secant eta).
      const Vec3 kf{m_.f_kx[f], m_.f_ky[f], m_.f_kz[f]};
      if (norm2(kf) > 1e-30) {
        const Real g = m_.f_w[f];
        const Real cx = ef_sec * dot(g * grad_ux[own] + (1.0 - g) * grad_ux[nei], kf);
        const Real cy = ef_sec * dot(g * grad_uy[own] + (1.0 - g) * grad_uy[nei], kf);
        const Real cz = ef_sec * dot(g * grad_uz[own] + (1.0 - g) * grad_uz[nei], kf);
        rhs_x[own] += cx;
        rhs_x[nei] -= cx;
        rhs_y[own] += cy;
        rhs_y[nei] -= cy;
        rhs_z[own] += cz;
        rhs_z[nei] -= cz;
      }
    }

    max_wall_slip_u = 0.0;
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const Index own = m_.f_own[f];
      const int32_t pid = m_.f_pat[f];
      const PatchBC& bc =
          (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
      const Real geom = m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
      const Real ef_sec = eta_face[f];
      const Real diff_x = (do_tangent ? eta_tan_x[f] : ef_sec) * geom;
      const Real diff_y = (do_tangent ? eta_tan_y[f] : ef_sec) * geom;
      const Real diff_z = (do_tangent ? eta_tan_z[f] : ef_sec) * geom;
      const Real diff_sec = ef_sec * geom;
      const Offset d_own = sparsity_.diag_pos[own];

      if (bc.type == PatchBCType::Wall) {
        if (use_slip && !cold_seed) {
          const Real area = std::max(m_.f_area[f], 1e-30);
          const Vec3 nhat{m_.f_sx[f] / area, m_.f_sy[f] / area, m_.f_sz[f] / area};
          const Vec3 uc{ux[own], uy[own], uz[own]};
          const Vec3 u_tan = uc - dot(uc, nhat) * nhat;
          const Real Tf = bc.fixed_temp ? (0.5 * (T[own] + bc.temperature)) : T[own];
          const auto st = slip_model.solve_wall_face_coupled(
              material_, norm(u_tan), Tf, p[own], m_.f_dist[f], m_.f_dmag[f]);
          max_wall_slip_u = std::max(max_wall_slip_u, st.u_slip);
          const Real Dt = st.tangential_conductance;
          const Real Dn = diff_sec;
          const Real dDn = Dn - Dt;
          vals_x[d_own] += Dt + dDn * nhat.x * nhat.x;
          vals_y[d_own] += Dt + dDn * nhat.y * nhat.y;
          vals_z[d_own] += Dt + dDn * nhat.z * nhat.z;
          rhs_x[own] -= dDn * nhat.x * (nhat.y * uy[own] + nhat.z * uz[own]);
          rhs_y[own] -= dDn * nhat.y * (nhat.x * ux[own] + nhat.z * uz[own]);
          rhs_z[own] -= dDn * nhat.z * (nhat.x * ux[own] + nhat.y * uy[own]);
        } else {
          vals_x[d_own] += diff_x;
          vals_y[d_own] += diff_y;
          vals_z[d_own] += diff_z;
          if (do_tangent) {
            sec_vals_x[d_own] += diff_sec;
            sec_vals_y[d_own] += diff_sec;
            sec_vals_z[d_own] += diff_sec;
            sec_flux_x[own] += diff_sec * ux[own];
            sec_flux_y[own] += diff_sec * uy[own];
            sec_flux_z[own] += diff_sec * uz[own];
          }
        }
      } else if (bc.type == PatchBCType::Inlet && !bc.fixed_pressure) {
        vals_x[d_own] += diff_x;
        vals_y[d_own] += diff_y;
        vals_z[d_own] += diff_z;
        if (do_tangent) {
          sec_vals_x[d_own] += diff_sec;
          sec_vals_y[d_own] += diff_sec;
          sec_vals_z[d_own] += diff_sec;
          sec_flux_x[own] += diff_sec * (ux[own] - bc.velocity.x);
          sec_flux_y[own] += diff_sec * (uy[own] - bc.velocity.y);
          sec_flux_z[own] += diff_sec * (uz[own] - bc.velocity.z);
        } else {
          rhs_x[own] += diff_x * bc.velocity.x;
          rhs_y[own] += diff_y * bc.velocity.y;
          rhs_z[own] += diff_z * bc.velocity.z;
        }
        if (opts.include_momentum_convection && mdot_f[f] < 0.0) {
          const Real amf = -mdot_f[f];
          vals_x[d_own] += amf;
          vals_y[d_own] += amf;
          vals_z[d_own] += amf;
          if (do_tangent) {
            sec_vals_x[d_own] += amf;
            sec_vals_y[d_own] += amf;
            sec_vals_z[d_own] += amf;
            sec_flux_x[own] += amf * (ux[own] - bc.velocity.x);
            sec_flux_y[own] += amf * (uy[own] - bc.velocity.y);
            sec_flux_z[own] += amf * (uz[own] - bc.velocity.z);
          } else {
            rhs_x[own] += amf * bc.velocity.x;
            rhs_y[own] += amf * bc.velocity.y;
            rhs_z[own] += amf * bc.velocity.z;
          }
        }
      } else if (bc.type == PatchBCType::Symmetry) {
        const Real area = std::max(m_.f_area[f], 1e-30);
        const Vec3 nhat{m_.f_sx[f] / area, m_.f_sy[f] / area, m_.f_sz[f] / area};
        vals_x[d_own] += diff_x * nhat.x * nhat.x;
        vals_y[d_own] += diff_y * nhat.y * nhat.y;
        vals_z[d_own] += diff_z * nhat.z * nhat.z;
        if (do_tangent) {
          sec_vals_x[d_own] += diff_sec * nhat.x * nhat.x;
          sec_vals_y[d_own] += diff_sec * nhat.y * nhat.y;
          sec_vals_z[d_own] += diff_sec * nhat.z * nhat.z;
          const Real un = ux[own] * nhat.x + uy[own] * nhat.y + uz[own] * nhat.z;
          sec_flux_x[own] += diff_sec * nhat.x * un;
          sec_flux_y[own] += diff_sec * nhat.y * un;
          sec_flux_z[own] += diff_sec * nhat.z * un;
        } else {
          rhs_x[own] -= diff_sec * nhat.x * (nhat.y * uy[own] + nhat.z * uz[own]);
          rhs_y[own] -= diff_sec * nhat.y * (nhat.x * ux[own] + nhat.z * uz[own]);
          rhs_z[own] -= diff_sec * nhat.z * (nhat.x * ux[own] + nhat.y * uy[own]);
        }
      }
    }

    const bool sym_mom = !opts.include_momentum_convection;
    Real rel_mom_res = 0.0;
    std::vector<Real> mob_pc_x = aP_x, mob_pc_y = aP_y, mob_pc_z = aP_z;

    if (do_tangent) {
      std::vector<Real> neg_rx(n), neg_ry(n), neg_rz(n);
      Real res_sq = 0.0, rhs_sq = 1e-30;
      for (Index c = 0; c < n; ++c) {
        const Real rx = sec_flux_x[c] - rhs_x[c];
        const Real ry = sec_flux_y[c] - rhs_y[c];
        const Real rz = sec_flux_z[c] - rhs_z[c];
        neg_rx[c] = -rx;
        neg_ry[c] = -ry;
        neg_rz[c] = -rz;
        res_sq += rx * rx + ry * ry + rz * rz;
        rhs_sq += rhs_x[c] * rhs_x[c] + rhs_y[c] * rhs_y[c] + rhs_z[c] * rhs_z[c];
      }
      rel_mom_res = std::sqrt(res_sq / rhs_sq);

      // Solve exact 3D SPD Tangent Newton update J_tan * du = -R and exact Newton-Schur
      // pressure-correction mobility J_tan * mob_pc = V.
      std::vector<Real> dux(n, 0.0), duy(n, 0.0), duz(n, 0.0);
      solve_momentum_xyz_and_mobility(
          n, sparsity_.row_ptr, sparsity_.col_idx, sparsity_.diag_pos, vals_x, vals_y, vals_z,
          neg_rx, neg_ry, neg_rz, m_.cell_vol, dux, duy, duz, mob_pc_x, mob_pc_y, mob_pc_z,
          sym_mom, config_.mom_rel_tol, config_.max_lin_iters, &mom_amg_cache,
          config_.use_recycled_amg);

      // Compute exact secant viscous mobility A_sec * aP = V for Rhie-Chow flux interpolation
      // (guarantees exact discrete fixed-point identity with Picard to machine precision!).
      std::vector<Real> zero_rhs(n, 0.0), zero_u(n, 0.0);
      solve_momentum_xyz_and_mobility(
          n, sparsity_.row_ptr, sparsity_.col_idx, sparsity_.diag_pos, sec_vals_x, sec_vals_y,
          sec_vals_z, zero_rhs, zero_rhs, zero_rhs, m_.cell_vol, zero_u, zero_u, zero_u, aP_x,
          aP_y, aP_z, sym_mom, config_.mom_rel_tol, config_.max_lin_iters, &sec_amg_cache,
          config_.use_recycled_amg);

      // Exact nonlinear momentum residual Armijo backtracking line search (guarantees global
      // monotone decrease from any initial guess; takes full omega = 1.0 quadratically in basin).
      auto eval_trial_mom_res = [&](const std::vector<Real>& tx, const std::vector<Real>& ty,
                                    const std::vector<Real>& tz) -> Real {
        std::vector<Vec3> tgux, tguy, tguz;
        std::vector<Real> tgd_c, tgd_f;
        compute_velocity_gradients_and_shear_rate(
            tx, ty, tz, active_bcs, vent_open, tgux, tguy, tguz, tgd_c, tgd_f);

        std::vector<Real> fx_s(n, 0.0), fy_s(n, 0.0), fz_s(n, 0.0);
        std::vector<Real> rx_b(n, 0.0), ry_b(n, 0.0), rz_b(n, 0.0);
        for (Index c = 0; c < n; ++c) {
          const Real Vc = m_.cell_vol[c];
          rx_b[c] = -Vc * grad_p[c].x + rho[c] * Vc * config_.gravity.x;
          ry_b[c] = -Vc * grad_p[c].y + rho[c] * Vc * config_.gravity.y;
          rz_b[c] = -Vc * grad_p[c].z + rho[c] * Vc * config_.gravity.z;
        }
        for (Index f = 0; f < m_.n_int_faces; ++f) {
          const Index own = m_.f_own[f];
          const Index nei = m_.f_nei[f];
          const Real g = m_.f_w[f];
          const Real Tf = g * T[own] + (1.0 - g) * T[nei];
          const Real pf = g * p[own] + (1.0 - g) * p[nei];
          const Real ef = material_.viscosity(tgd_f[f], Tf, pf);
          const Real d = ef * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
          const Real fx = d * (tx[own] - tx[nei]);
          const Real fy = d * (ty[own] - ty[nei]);
          const Real fz = d * (tz[own] - tz[nei]);
          fx_s[own] += fx; fx_s[nei] -= fx;
          fy_s[own] += fy; fy_s[nei] -= fy;
          fz_s[own] += fz; fz_s[nei] -= fz;
          if (opts.include_momentum_convection) {
            const Real mf = mdot_f[f];
            if (mf > 0.0) {
              fx_s[nei] += mf * (tx[nei] - tx[own]);
              fy_s[nei] += mf * (ty[nei] - ty[own]);
              fz_s[nei] += mf * (tz[nei] - tz[own]);
            } else if (mf < 0.0) {
              const Real amf = -mf;
              fx_s[own] += amf * (tx[own] - tx[nei]);
              fy_s[own] += amf * (ty[own] - ty[nei]);
              fz_s[own] += amf * (tz[own] - tz[nei]);
            }
          }
          const Vec3 kf{m_.f_kx[f], m_.f_ky[f], m_.f_kz[f]};
          if (norm2(kf) > 1e-30) {
            const Real cx = ef * dot(g * tgux[own] + (1.0 - g) * tgux[nei], kf);
            const Real cy = ef * dot(g * tguy[own] + (1.0 - g) * tguy[nei], kf);
            const Real cz = ef * dot(g * tguz[own] + (1.0 - g) * tguz[nei], kf);
            rx_b[own] += cx; rx_b[nei] -= cx;
            ry_b[own] += cy; ry_b[nei] -= cy;
            rz_b[own] += cz; rz_b[nei] -= cz;
          }
        }
        for (Index f = m_.n_int_faces; f < nf; ++f) {
          const Index own = m_.f_own[f];
          const int32_t pid = m_.f_pat[f];
          const PatchBC& bc =
              (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
          Real Tf = T[own];
          if (bc.type == PatchBCType::Wall && bc.fixed_temp) {
            Tf = 0.5 * (T[own] + bc.temperature);
          } else if (bc.type == PatchBCType::Inlet && bc.fixed_temp) {
            Tf = bc.temperature;
          }
          const Real pf = is_pressure_boundary(bc, true)
                              ? pressure_boundary_value(bc, config_.p_ambient)
                              : p[own];
          const Real ef = material_.viscosity(tgd_f[f], Tf, pf);
          const Real d = ef * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
          if (bc.type == PatchBCType::Wall) {
            fx_s[own] += d * tx[own];
            fy_s[own] += d * ty[own];
            fz_s[own] += d * tz[own];
          } else if (bc.type == PatchBCType::Inlet && !bc.fixed_pressure) {
            fx_s[own] += d * (tx[own] - bc.velocity.x);
            fy_s[own] += d * (ty[own] - bc.velocity.y);
            fz_s[own] += d * (tz[own] - bc.velocity.z);
            if (opts.include_momentum_convection && mdot_f[f] < 0.0) {
              const Real amf = -mdot_f[f];
              fx_s[own] += amf * (tx[own] - bc.velocity.x);
              fy_s[own] += amf * (ty[own] - bc.velocity.y);
              fz_s[own] += amf * (tz[own] - bc.velocity.z);
            }
          } else if (bc.type == PatchBCType::Symmetry) {
            const Real area = std::max(m_.f_area[f], 1e-30);
            const Vec3 nhat{m_.f_sx[f] / area, m_.f_sy[f] / area, m_.f_sz[f] / area};
            const Real un = tx[own] * nhat.x + ty[own] * nhat.y + tz[own] * nhat.z;
            fx_s[own] += d * nhat.x * un;
            fy_s[own] += d * nhat.y * un;
            fz_s[own] += d * nhat.z * un;
          }
        }
        Real r2 = 0.0, b2 = 1e-30;
        for (Index c = 0; c < n; ++c) {
          const Real rx = fx_s[c] - rx_b[c];
          const Real ry = fy_s[c] - ry_b[c];
          const Real rz = fz_s[c] - rz_b[c];
          r2 += rx * rx + ry * ry + rz * rz;
          b2 += rx_b[c] * rx_b[c] + ry_b[c] * ry_b[c] + rz_b[c] * rz_b[c];
        }
        return std::sqrt(r2 / b2);
      };

      std::vector<Real> tx(n), ty(n), tz(n);
      Real best_omega = 1.0;
      Real best_res = std::numeric_limits<Real>::max();
      Real omega_ls = 1.0;
      for (int ls = 0; ls < 10; ++ls) {
        for (Index c = 0; c < n; ++c) {
          tx[c] = ux[c] + omega_ls * dux[c];
          ty[c] = uy[c] + omega_ls * duy[c];
          tz[c] = uz[c] + omega_ls * duz[c];
        }
        const Real tr = eval_trial_mom_res(tx, ty, tz);
        if (tr < best_res) {
          best_res = tr;
          best_omega = omega_ls;
        }
        if (tr <= (1.0 - 1e-4 * omega_ls) * rel_mom_res || tr < opts.tol) {
          break;
        }
        omega_ls *= 0.5;
      }
      for (Index c = 0; c < n; ++c) {
        ux[c] += best_omega * dux[c];
        uy[c] += best_omega * duy[c];
        uz[c] += best_omega * duz[c];
      }
      rel_mom_res = best_res;
    } else {
      // Solve unrelaxed implicit momentum A_i * u_i = rhs_i and exact viscous mobility A_i * m_i = V
      // reusing recycled AnisotropicAMG::update_values() across nonlinear iterations!
      solve_momentum_xyz_and_mobility(
          n, sparsity_.row_ptr, sparsity_.col_idx, sparsity_.diag_pos, vals_x, vals_y, vals_z, rhs_x,
          rhs_y, rhs_z, m_.cell_vol, ux, uy, uz, aP_x, aP_y, aP_z, sym_mom, config_.mom_rel_tol,
          config_.max_lin_iters, &mom_amg_cache, config_.use_recycled_amg);
      mob_pc_x = aP_x;
      mob_pc_y = aP_y;
      mob_pc_z = aP_z;
    }

    // 3. Rhie-Chow face mass fluxes (secant aP for exact fixed point) & Newton-Schur
    //    pressure-correction equation (mob_pc for exact zero-overshoot pressure update).
    std::vector<Real> d_rc_face(nf, 0.0);
    std::vector<Real> d_pc_face(nf, 0.0);
    std::vector<Real> rho_face(nf, 1000.0);

    for (Index f = 0; f < m_.n_int_faces; ++f) {
      const Index own = m_.f_own[f];
      const Index nei = m_.f_nei[f];
      const Real g = m_.f_w[f];
      const Real area = std::max(m_.f_area[f], 1e-30);
      const Real nx = m_.f_sx[f] / area;
      const Real ny = m_.f_sy[f] / area;
      const Real nz = m_.f_sz[f] / area;
      const Real mx_f = g * aP_x[own] + (1.0 - g) * aP_x[nei];
      const Real my_f = g * aP_y[own] + (1.0 - g) * aP_y[nei];
      const Real mz_f = g * aP_z[own] + (1.0 - g) * aP_z[nei];
      const Real df = nx * nx * mx_f + ny * ny * my_f + nz * nz * mz_f;
      d_rc_face[f] = df;
      const Real px_f = g * mob_pc_x[own] + (1.0 - g) * mob_pc_x[nei];
      const Real py_f = g * mob_pc_y[own] + (1.0 - g) * mob_pc_y[nei];
      const Real pz_f = g * mob_pc_z[own] + (1.0 - g) * mob_pc_z[nei];
      d_pc_face[f] = nx * nx * px_f + ny * ny * py_f + nz * nz * pz_f;
      const Real rhof = g * rho[own] + (1.0 - g) * rho[nei];
      rho_face[f] = rhof;

      const Vec3 uf{
          g * ux[own] + (1.0 - g) * ux[nei],
          g * uy[own] + (1.0 - g) * uy[nei],
          g * uz[own] + (1.0 - g) * uz[nei],
      };
      const Vec3 sf{m_.f_sx[f], m_.f_sy[f], m_.f_sz[f]};
      const Vec3 delta_f{m_.f_dx[f], m_.f_dy[f], m_.f_dz[f]};
      const Vec3 gp_f = g * grad_p[own] + (1.0 - g) * grad_p[nei];
      const Real dp_orth = (m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30)) * (p[nei] - p[own]);
      const Real vol_flux = dot(uf, sf) - df * (dp_orth - dot(gp_f, delta_f));
      mdot_f[f] = rhof * vol_flux;
    }

    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const Index own = m_.f_own[f];
      const int32_t pid = m_.f_pat[f];
      const PatchBC& bc =
          (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
      const Real area = std::max(m_.f_area[f], 1e-30);
      const Real nx = m_.f_sx[f] / area;
      const Real ny = m_.f_sy[f] / area;
      const Real nz = m_.f_sz[f] / area;
      const Real df = nx * nx * aP_x[own] + ny * ny * aP_y[own] + nz * nz * aP_z[own];
      d_rc_face[f] = df;
      d_pc_face[f] = nx * nx * mob_pc_x[own] + ny * ny * mob_pc_y[own] + nz * nz * mob_pc_z[own];
      rho_face[f] = rho[own];
      const Vec3 sf{m_.f_sx[f], m_.f_sy[f], m_.f_sz[f]};

      if (bc.type == PatchBCType::Wall || bc.type == PatchBCType::Symmetry) {
        mdot_f[f] = 0.0;
      } else if (bc.type == PatchBCType::Inlet && !bc.fixed_pressure) {
        mdot_f[f] = rho[own] * dot(bc.velocity, sf);
      } else if (is_pressure_boundary(bc, true)) {
        const Real pb = pressure_boundary_value(bc, config_.p_ambient);
        const Vec3 delta_f{m_.f_dx[f], m_.f_dy[f], m_.f_dz[f]};
        const Real dp_orth = (m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30)) * (pb - p[own]);
        const Vec3 up{ux[own], uy[own], uz[own]};
        mdot_f[f] = rho[own] * (dot(up, sf) - df * (dp_orth - dot(grad_p[own], delta_f)));
      }
    }

    // Assemble SPD pressure-correction matrix using Newton-Schur mobility d_pc_face.
    std::fill(p_vals.begin(), p_vals.end(), 0.0);
    std::fill(p_rhs.begin(), p_rhs.end(), 0.0);
    std::fill(p_corr.begin(), p_corr.end(), 0.0);

    for (Index f = 0; f < m_.n_int_faces; ++f) {
      const Index own = m_.f_own[f];
      const Index nei = m_.f_nei[f];
      const Real trans = rho_face[f] * d_pc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
      p_vals[sparsity_.diag_pos[own]] += trans;
      p_vals[sparsity_.diag_pos[nei]] += trans;
      p_vals[sparsity_.face_own_nei_pos[f]] -= trans;
      p_vals[sparsity_.face_nei_own_pos[f]] -= trans;
      p_rhs[own] -= mdot_f[f];
      p_rhs[nei] += mdot_f[f];
    }

    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const Index own = m_.f_own[f];
      const int32_t pid = m_.f_pat[f];
      const PatchBC& bc =
          (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
      p_rhs[own] -= mdot_f[f];
      if (is_pressure_boundary(bc, true)) {
        const Real trans = rho_face[f] * d_pc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        p_vals[sparsity_.diag_pos[own]] += trans;
      }
    }

    if (!has_p_bc) {
      const Offset rb = sparsity_.row_ptr[0];
      const Offset re = sparsity_.row_ptr[1];
      for (Offset k = rb; k < re; ++k) p_vals[k] = 0.0;
      p_vals[sparsity_.diag_pos[0]] = 1.0;
      p_rhs[0] = 0.0;
    }

    const auto A_p = make_csr(p_vals);
    solve_linear_system(A_p, p_rhs, p_corr, true, config_.press_rel_tol, true);

    // Correct face fluxes, cell velocities, and pressure.
    std::vector<Vec3> grad_pc;
    std::vector<GradBCType> pc_bct(nf, GradBCType::MirrorZeroGrad);
    std::vector<Real> pc_bcv(nf, 0.0);
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const int32_t pid = m_.f_pat[f];
      if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
          is_pressure_boundary(active_bcs[pid], true)) {
        pc_bct[f] = GradBCType::Dirichlet;
        pc_bcv[f] = 0.0;
      }
    }
    compute_scalar_grad_wlsq(p_corr, pc_bct, pc_bcv, grad_pc);

    for (Index f = 0; f < m_.n_int_faces; ++f) {
      const Index own = m_.f_own[f];
      const Index nei = m_.f_nei[f];
      const Real trans = rho_face[f] * d_pc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
      mdot_f[f] -= trans * (p_corr[nei] - p_corr[own]);
    }
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const Index own = m_.f_own[f];
      const int32_t pid = m_.f_pat[f];
      if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
          is_pressure_boundary(active_bcs[pid], true)) {
        const Real trans = rho_face[f] * d_pc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        mdot_f[f] += trans * p_corr[own];
      }
    }

    const Real ap = std::clamp(config_.alpha_p, 0.05, 1.0);
    for (Index c = 0; c < n; ++c) {
      ux[c] -= mob_pc_x[c] * grad_pc[c].x;
      uy[c] -= mob_pc_y[c] * grad_pc[c].y;
      uz[c] -= mob_pc_z[c] * grad_pc[c].z;
      p[c] += ap * p_corr[c];
    }

    // 4. Optional coupled steady Energy equation (Brinkman / Nahme-Griffith viscous heating).
    if (opts.solve_energy) {
      compute_velocity_gradients_and_shear_rate(
          ux, uy, uz, active_bcs, vent_open, grad_ux, grad_uy, grad_uz, gd_cell, gd_face);
      std::vector<Real> eta_visc(n, 0.0);
      for (Index c = 0; c < n; ++c) {
        eta_visc[c] = material_.viscosity(gd_cell[c], T[c], p[c]);
      }
      std::vector<Real> T_new = T;
      solve_energy_equation(
          0.0,
          opts.include_thermal_convection,
          opts.include_viscous_heating,
          false,
          active_bcs,
          ux,
          uy,
          uz,
          p,
          p,
          grad_p,
          mdot_f,
          phi,
          rho,
          eta_visc,
          gd_cell,
          T,
          T_new,
          frozen);
      const Real aT = use_aa ? 1.0 : std::clamp(config_.alpha_T, 0.1, 1.0);
      for (Index c = 0; c < n; ++c) {
        T[c] = aT * T_new[c] + (1.0 - aT) * T[c];
      }
    }

    // 4b. Pollock-Rebholz QR-Filtered Anderson Acceleration AA(m) on the coupled (u, p[, T])
    //     fixed-point map with positivity/direction & thermal bounds backtracking (Lean 4 Theorem F).
    if (use_aa && !cold_seed) {
      constexpr Real kTScale = 1.0 / 500.0;
      Real max_p_scale = 1.0;
      for (Index c = 0; c < n; ++c) {
        max_p_scale = std::max(max_p_scale, std::abs(p[c]));
      }
      const Real p_scale = 1.0 / max_p_scale;
      const size_t dim = static_cast<size_t>(opts.solve_energy ? (5 * n) : (4 * n));
      std::vector<Real> x_k(dim), g_k(dim);
      Real max_ug = 0.0;
      for (Index c = 0; c < n; ++c) {
        x_k[static_cast<size_t>(c)] = ux_prev[c];
        x_k[static_cast<size_t>(n + c)] = uy_prev[c];
        x_k[static_cast<size_t>(2 * n + c)] = uz_prev[c];
        x_k[static_cast<size_t>(3 * n + c)] = p_prev[c] * p_scale;
        g_k[static_cast<size_t>(c)] = ux[c];
        g_k[static_cast<size_t>(n + c)] = uy[c];
        g_k[static_cast<size_t>(2 * n + c)] = uz[c];
        g_k[static_cast<size_t>(3 * n + c)] = p[c] * p_scale;
        max_ug = std::max(max_ug, std::sqrt(ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c]));
        if (opts.solve_energy) {
          x_k[static_cast<size_t>(4 * n + c)] = T_prev[c] * kTScale;
          g_k[static_cast<size_t>(4 * n + c)] = T[c] * kTScale;
        }
      }

      auto x_aa = anderson.step(x_k, g_k);

      auto is_valid_state = [&](const std::vector<Real>& cand) -> bool {
        for (size_t i = 0; i < dim; ++i) {
          if (!std::isfinite(cand[i])) return false;
        }
        const Real u_thresh = 1e-6 * std::max(max_ug, 1e-12);
        for (Index c = 0; c < n; ++c) {
          const Real gx = g_k[static_cast<size_t>(c)];
          const Real gy = g_k[static_cast<size_t>(n + c)];
          const Real gz = g_k[static_cast<size_t>(2 * n + c)];
          const Real gmag2 = gx * gx + gy * gy + gz * gz;
          if (gmag2 > u_thresh * u_thresh) {
            const Real cx = cand[static_cast<size_t>(c)];
            const Real cy = cand[static_cast<size_t>(n + c)];
            const Real cz = cand[static_cast<size_t>(2 * n + c)];
            // Prevent unphysical flow-reversal overshoot that spikes Cross-WLF viscosity to eta_0.
            if (cx * gx + cy * gy + cz * gz <= 0.0) return false;
            if (cx * cx + cy * cy + cz * cz > 9.0 * std::max(gmag2, max_ug * max_ug)) return false;
          }
          if (opts.solve_energy) {
            const Real Tc = cand[static_cast<size_t>(4 * n + c)] / kTScale;
            if (Tc < 200.0 || Tc > 1200.0) return false;
          }
        }
        return true;
      };

      if (!is_valid_state(x_aa)) {
        Real blend = 0.5;
        bool ok = false;
        std::vector<Real> cand(dim);
        for (int bs = 0; bs < 6; ++bs) {
          for (size_t i = 0; i < dim; ++i) cand[i] = (1.0 - blend) * g_k[i] + blend * x_aa[i];
          if (is_valid_state(cand)) {
            x_aa = std::move(cand);
            ok = true;
            break;
          }
          blend *= 0.5;
        }
        if (!ok) {
          x_aa = g_k;
          anderson.reset();
        }
      }

      for (Index c = 0; c < n; ++c) {
        ux[c] = x_aa[static_cast<size_t>(c)];
        uy[c] = x_aa[static_cast<size_t>(n + c)];
        uz[c] = x_aa[static_cast<size_t>(2 * n + c)];
        p[c] = x_aa[static_cast<size_t>(3 * n + c)] / p_scale;
        if (opts.solve_energy) {
          T[c] = x_aa[static_cast<size_t>(4 * n + c)] / kTScale;
        }
      }
    }

    // 5. Convergence check on velocity, pressure, temperature, and exact nonlinear residual.
    Real du_num = 0.0, u_den = 1e-30;
    Real dp_num = 0.0, p_den = 1e-30;
    Real dT_num = 0.0, T_den = 1e-30;
    for (Index c = 0; c < n; ++c) {
      const Real dux = ux[c] - ux_prev[c];
      const Real duy = uy[c] - uy_prev[c];
      const Real duz = uz[c] - uz_prev[c];
      du_num += dux * dux + duy * duy + duz * duz;
      u_den += ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c];
      dp_num += (p[c] - p_prev[c]) * (p[c] - p_prev[c]);
      p_den += p[c] * p[c] + 1.0;
      dT_num += (T[c] - T_prev[c]) * (T[c] - T_prev[c]);
      T_den += T[c] * T[c];
    }
    const Real rel_u = std::sqrt(du_num / u_den);
    const Real rel_p = std::sqrt(dp_num / p_den);
    const Real rel_T = opts.solve_energy ? std::sqrt(dT_num / T_den) : 0.0;
    const bool mom_ok = (!do_tangent) || (rel_mom_res < opts.tol);
    if (it >= 2 && rel_u < opts.tol && rel_p < opts.tol && rel_T < opts.tol && mom_ok) {
      converged = true;
      break;
    }
  }

  // Final consistent shear rate and viscosity evaluation via Kokkos device kernels.
  compute_velocity_gradients_and_shear_rate(
      ux, uy, uz, active_bcs, vent_open, grad_ux, grad_uy, grad_uz, gd_cell, gd_face,
      use_slip ? &T : nullptr, use_slip ? &p : nullptr);
  {
    std::vector<Real> empty_buf;
    evaluate_cell_thermo_rheology_device(
        T, p, phi, gd_cell, false, 1.0, false, true, opts.T_init, 0.0,
        rho, rho, empty_buf, empty_buf, empty_buf, empty_buf, eta_cell, eta_cell);
  }

  sync_state_to_device(
      ux, uy, uz, p, T, rho, eta_cell, phi, phi_old, gd_cell, fill_time, frozen, weld_angle, air_trap,
      mdot_f);

  FillPackResult res{};
  res.converged = converged;
  res.steps_taken = iter_done;
  res.fill_fraction = 1.0;
  res.min_phi = 1.0;
  res.max_phi = 1.0;
  res.min_temperature = std::numeric_limits<Real>::max();
  res.max_temperature = -std::numeric_limits<Real>::max();
  res.max_pressure = -std::numeric_limits<Real>::max();
  Real p_vol_sum = 0.0;
  for (Index c = 0; c < n; ++c) {
    res.max_pressure = std::max(res.max_pressure, p[c]);
    p_vol_sum += p[c] * m_.cell_vol[c];
    res.max_temperature = std::max(res.max_temperature, T[c]);
    res.min_temperature = std::min(res.min_temperature, T[c]);
    res.max_velocity =
        std::max(res.max_velocity, std::sqrt(ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c]));
    res.max_shear_rate = std::max(res.max_shear_rate, gd_cell[c]);
    res.mass_in_cavity += rho[c] * m_.cell_vol[c];
  }
  res.avg_pressure = p_vol_sum / std::max(total_volume_, 1e-30);
  res.clamp_force = compute_clamp_force();
  res.frozen_fraction = compute_frozen_fraction();
  res.max_wall_slip_velocity = max_wall_slip_u;

  if (config_.enable_bagley_loss) {
    Real q_gate = 0.0;
    Real T_gate_num = 0.0, p_gate_num = 0.0, a_gate_sum = 0.0;
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const int32_t pid = m_.f_pat[f];
      if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
          active_bcs[pid].type == PatchBCType::Inlet) {
        const Index own = m_.f_own[f];
        if (mdot_f[f] < 0.0) {
          q_gate += (-mdot_f[f]) / std::max(rho[own], 1e-30);
        }
        T_gate_num += T[own] * m_.f_area[f];
        p_gate_num += p[own] * m_.f_area[f];
        a_gate_sum += m_.f_area[f];
      }
    }
    const Real T_gate = (a_gate_sum > 1e-30) ? (T_gate_num / a_gate_sum) : opts.T_init;
    const Real p_gate = (a_gate_sum > 1e-30) ? (p_gate_num / a_gate_sum) : res.max_pressure;
    const BagleyJunctionModel bagley(config_.bagley_config);
    const auto bres = bagley.evaluate_gate(material_, q_gate, T_gate, p_gate);
    res.bagley_entrance_pressure_loss = bres.dp_entrance;
    res.nozzle_pressure_with_bagley = res.max_pressure + bres.dp_entrance;
  } else {
    res.nozzle_pressure_with_bagley = res.max_pressure;
  }
  return res;
}

// ============================================================================
// Tier-1 Entry Point 2: Transient Conduction & Solidification
// ============================================================================
FillPackResult FillPackSolver::solve_transient_conduction_solidification(
    Real T_init, Real T_wall, Real total_time, Real dt, Real h_conv) {
  const Index n = m_.n_cells;
  const Index nf = m_.n_faces;

  std::vector<Real> ux(n, 0.0), uy(n, 0.0), uz(n, 0.0);
  std::vector<Real> p(n, config_.p_ambient);
  std::vector<Real> T(n, T_init);
  std::vector<Real> phi(n, 1.0), phi_old(n, 1.0);
  std::vector<Real> rho(n, material_.density(T_init, config_.p_ambient));
  std::vector<Real> eta(n, material_.viscosity(0.0, T_init, config_.p_ambient));
  std::vector<Real> gd(n, 0.0), fill_time(n, 0.0), weld_angle(n, 180.0);
  std::vector<uint8_t> frozen(n, uint8_t{0}), air_trap(n, uint8_t{0});
  std::vector<Real> mdot_f(nf, 0.0);
  std::vector<Vec3> grad_p(n, Vec3{0.0, 0.0, 0.0});

  // Update Wall patches to requested T_wall / h_conv.
  std::vector<PatchBC> active_bcs = patch_bcs_;
  for (auto& bc : active_bcs) {
    if (bc.type == PatchBCType::Wall) {
      bc.temperature = T_wall;
      if (h_conv > 0.0) {
        bc.fixed_temp = false;
        bc.h_conv = h_conv;
      } else {
        bc.fixed_temp = true;
        bc.h_conv = 0.0;
      }
    }
  }

  const int n_steps = std::max(1, static_cast<int>(std::round(total_time / std::max(dt, 1e-12))));
  const Real step_dt = total_time / static_cast<Real>(n_steps);

  for (int step = 0; step < n_steps; ++step) {
    std::vector<Real> T_old = T;
    for (Index c = 0; c < n; ++c) {
      rho[c] = material_.density(T[c], p[c]);
    }
    solve_energy_equation(
        step_dt, false, false, false, active_bcs, ux, uy, uz, p, p, grad_p, mdot_f, phi, rho, eta,
        gd, T_old, T, frozen);
  }

  for (Index c = 0; c < n; ++c) {
    rho[c] = material_.density(T[c], p[c]);
    eta[c] = material_.viscosity(0.0, T[c], p[c]);
  }

  sync_state_to_device(
      ux, uy, uz, p, T, rho, eta, phi, phi_old, gd, fill_time, frozen, weld_angle, air_trap, mdot_f);

  FillPackResult res{};
  res.converged = true;
  res.steps_taken = n_steps;
  res.final_time = total_time;
  res.fill_fraction = 1.0;
  res.min_phi = 1.0;
  res.max_phi = 1.0;
  res.min_temperature = std::numeric_limits<Real>::max();
  res.max_temperature = -std::numeric_limits<Real>::max();
  for (Index c = 0; c < n; ++c) {
    res.min_temperature = std::min(res.min_temperature, T[c]);
    res.max_temperature = std::max(res.max_temperature, T[c]);
    res.mass_in_cavity += rho[c] * m_.cell_vol[c];
  }
  res.frozen_fraction = compute_frozen_fraction();
  return res;
}

// ============================================================================
// Tier-1 Entry Point 3: Compressible 2-Domain Tait pvT Packing & Shrinkage
// ============================================================================
FillPackResult FillPackSolver::solve_tait_cavity_packing(const TaitPackingOptions& opts) {
  const Index n = m_.n_cells;
  const Index nf = m_.n_faces;

  std::vector<Real> ux(n, 0.0), uy(n, 0.0), uz(n, 0.0);
  std::vector<Real> p(n, opts.p_init);
  std::vector<Real> T(n, opts.T_init);
  std::vector<Real> phi(n, 1.0), phi_old(n, 1.0);
  std::vector<Real> rho(n, material_.density(opts.T_init, opts.p_init));
  std::vector<Real> eta_cell(n, material_.viscosity(10.0, opts.T_init, opts.p_init));
  std::vector<Real> eta_face(nf, material_.viscosity(10.0, opts.T_init, opts.p_init));
  std::vector<Real> gd_cell(n, 0.0), gd_face(nf, 0.0);
  std::vector<Real> mdot_f(nf, 0.0);
  std::vector<Real> fill_time(n, 0.0), weld_angle(n, 180.0);
  std::vector<uint8_t> frozen(n, uint8_t{0}), air_trap(n, uint8_t{0});
  std::vector<uint8_t> vent_open(nf, uint8_t{0});  // Vents sealed during packing

  Real initial_mass = 0.0;
  for (Index c = 0; c < n; ++c) {
    initial_mass += rho[c] * m_.cell_vol[c];
  }

  std::vector<PatchBC> active_bcs = patch_bcs_;
  std::vector<Vec3> grad_ux(n), grad_uy(n), grad_uz(n), grad_p(n);
  std::vector<Real> aP_x(n, 1.0), aP_y(n, 1.0), aP_z(n, 1.0);
  std::vector<Real> vals_x(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> vals_y(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> vals_z(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> rhs_x(n, 0.0), rhs_y(n, 0.0), rhs_z(n, 0.0);
  std::vector<Real> p_vals(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> p_rhs(n, 0.0), p_corr(n, 0.0);

  const int n_steps =
      std::max(1, static_cast<int>(std::round(opts.total_time / std::max(opts.dt, 1e-12))));
  const Real step_dt = opts.total_time / static_cast<Real>(n_steps);
  Real cumulative_inflow = 0.0;
  Real t = 0.0;
  RecycledMomentumAMG mom_amg_cache;

  for (int step = 0; step < n_steps; ++step) {
    t = (step + 1) * step_dt;

    if (!opts.gate_pressure_profile.points.empty()) {
      const Real p_gate = opts.gate_pressure_profile.eval(t);
      for (auto& bc : active_bcs) {
        if (bc.type == PatchBCType::Inlet) {
          bc.fixed_pressure = true;
          bc.pressure = p_gate;
        }
      }
    }

    const std::vector<Real> ux_old = ux;
    const std::vector<Real> uy_old = uy;
    const std::vector<Real> uz_old = uz;
    const std::vector<Real> rho_old = rho;
    const std::vector<Real> T_old = T;
    const std::vector<Real> p_old = p;

    // 1. Solve implicit Energy equation for T^{n+1}.
    if (opts.solve_energy) {
      compute_pressure_gradient(p, active_bcs, vent_open, grad_p);
      solve_energy_equation(
          step_dt,
          true,
          false,
          opts.include_compression_heating,
          active_bcs,
          ux,
          uy,
          uz,
          p,
          p_old,
          grad_p,
          mdot_f,
          phi,
          rho,
          eta_cell,
          gd_cell,
          T_old,
          T,
          frozen);
    }

    // 2. Unified compressible PIMPLE loop driving nonlinear Tait mass residual to < 1e-11.
    const int max_pimple = std::max(config_.max_pimple_iters, 12);
    for (int pimple = 0; pimple < max_pimple; ++pimple) {
      compute_velocity_gradients_and_shear_rate(
          ux, uy, uz, active_bcs, vent_open, grad_ux, grad_uy, grad_uz, gd_cell, gd_face);
      compute_pressure_gradient(p, active_bcs, vent_open, grad_p);

      std::vector<Real> psi(n, 0.0);
      {
        std::vector<Real> empty_buf;
        evaluate_cell_thermo_rheology_device(
            T, p, phi, gd_cell, false, 1.0, false, true, opts.T_init, 0.0,
            rho, rho, psi, empty_buf, empty_buf, empty_buf, eta_cell, eta_cell);
        evaluate_interior_face_viscosity_device(
            T, p, phi, gd_face, ux, uy, uz, false, 1.0, false, false, opts.T_init, 0.0,
            eta_face);
      }
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        eta_face[f] = material_.viscosity(gd_face[f], T[own], p[own]);
      }

      // Momentum assembly (implicit transient + implicit viscous diffusion + pressure gradient).
      std::fill(vals_x.begin(), vals_x.end(), 0.0);
      std::fill(vals_y.begin(), vals_y.end(), 0.0);
      std::fill(vals_z.begin(), vals_z.end(), 0.0);
      for (Index c = 0; c < n; ++c) {
        const Real Vc = m_.cell_vol[c];
        const Real tr = rho_old[c] * Vc / step_dt;
        const Offset d = sparsity_.diag_pos[c];
        vals_x[d] = tr;
        vals_y[d] = tr;
        vals_z[d] = tr;
        rhs_x[c] = tr * ux_old[c] - Vc * grad_p[c].x;
        rhs_y[c] = tr * uy_old[c] - Vc * grad_p[c].y;
        rhs_z[c] = tr * uz_old[c] - Vc * grad_p[c].z;
      }

      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real diff = eta_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        const Offset d_own = sparsity_.diag_pos[own];
        const Offset d_nei = sparsity_.diag_pos[nei];
        const Offset on_pos = sparsity_.face_own_nei_pos[f];
        const Offset no_pos = sparsity_.face_nei_own_pos[f];

        vals_x[d_own] += diff;
        vals_x[d_nei] += diff;
        vals_x[on_pos] -= diff;
        vals_x[no_pos] -= diff;
        vals_y[d_own] += diff;
        vals_y[d_nei] += diff;
        vals_y[on_pos] -= diff;
        vals_y[no_pos] -= diff;
        vals_z[d_own] += diff;
        vals_z[d_nei] += diff;
        vals_z[on_pos] -= diff;
        vals_z[no_pos] -= diff;
      }

      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        const Real diff = eta_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        const Offset d = sparsity_.diag_pos[own];

        if (bc.type == PatchBCType::Wall || bc.type == PatchBCType::Vent) {
          vals_x[d] += diff;
          vals_y[d] += diff;
          vals_z[d] += diff;
        } else if (bc.type == PatchBCType::Symmetry) {
          const Real area = std::max(m_.f_area[f], 1e-30);
          const Vec3 nhat{m_.f_sx[f] / area, m_.f_sy[f] / area, m_.f_sz[f] / area};
          vals_x[d] += diff * nhat.x * nhat.x;
          vals_y[d] += diff * nhat.y * nhat.y;
          vals_z[d] += diff * nhat.z * nhat.z;
        }
      }

      solve_momentum_xyz_and_mobility(
          n, sparsity_.row_ptr, sparsity_.col_idx, sparsity_.diag_pos, vals_x, vals_y, vals_z,
          rhs_x, rhs_y, rhs_z, m_.cell_vol, ux, uy, uz, aP_x, aP_y, aP_z, true,
          config_.mom_rel_tol, config_.max_lin_iters, &mom_amg_cache, config_.use_recycled_amg);

      // Rhie-Chow face mass fluxes with directional viscous mobility.
      std::vector<Real> d_rc_face(nf, 0.0);
      std::vector<Real> rho_face(nf, 1000.0);
      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real g = m_.f_w[f];
        const Real area = std::max(m_.f_area[f], 1e-30);
        const Real nx = m_.f_sx[f] / area;
        const Real ny = m_.f_sy[f] / area;
        const Real nz = m_.f_sz[f] / area;
        const Real mx_f = g * aP_x[own] + (1.0 - g) * aP_x[nei];
        const Real my_f = g * aP_y[own] + (1.0 - g) * aP_y[nei];
        const Real mz_f = g * aP_z[own] + (1.0 - g) * aP_z[nei];
        const Real df = nx * nx * mx_f + ny * ny * my_f + nz * nz * mz_f;
        d_rc_face[f] = df;
        const Real rhof = g * rho[own] + (1.0 - g) * rho[nei];
        rho_face[f] = rhof;

        const Vec3 uf{
            g * ux[own] + (1.0 - g) * ux[nei],
            g * uy[own] + (1.0 - g) * uy[nei],
            g * uz[own] + (1.0 - g) * uz[nei],
        };
        const Vec3 sf{m_.f_sx[f], m_.f_sy[f], m_.f_sz[f]};
        const Vec3 delta_f{m_.f_dx[f], m_.f_dy[f], m_.f_dz[f]};
        const Vec3 gp_f = g * grad_p[own] + (1.0 - g) * grad_p[nei];
        const Real dp_orth = (m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30)) * (p[nei] - p[own]);
        mdot_f[f] = rhof * (dot(uf, sf) - df * (dp_orth - dot(gp_f, delta_f)));
      }
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        const Real area = std::max(m_.f_area[f], 1e-30);
        const Real nx = m_.f_sx[f] / area;
        const Real ny = m_.f_sy[f] / area;
        const Real nz = m_.f_sz[f] / area;
        const Real df = nx * nx * aP_x[own] + ny * ny * aP_y[own] + nz * nz * aP_z[own];
        d_rc_face[f] = df;
        rho_face[f] = rho[own];

        if (is_pressure_boundary(bc, false)) {
          const Real pb = pressure_boundary_value(bc, config_.p_ambient);
          const Vec3 sf{m_.f_sx[f], m_.f_sy[f], m_.f_sz[f]};
          const Vec3 delta_f{m_.f_dx[f], m_.f_dy[f], m_.f_dz[f]};
          const Real dp_orth = (m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30)) * (pb - p[own]);
          const Vec3 up{ux[own], uy[own], uz[own]};
          mdot_f[f] = rho[own] * (dot(up, sf) - df * (dp_orth - dot(grad_p[own], delta_f)));
        } else {
          mdot_f[f] = 0.0;
        }
      }

      // Unified compressible Tait pressure-correction equation:
      //   (psi * V_c / dt) * p' + div(-rho * d_rc * grad(p')) = -((rho* - rho_old)*V_c/dt + div(mdot*))
      std::fill(p_vals.begin(), p_vals.end(), 0.0);
      std::fill(p_rhs.begin(), p_rhs.end(), 0.0);
      std::fill(p_corr.begin(), p_corr.end(), 0.0);

      for (Index c = 0; c < n; ++c) {
        const Real Vc = m_.cell_vol[c];
        p_vals[sparsity_.diag_pos[c]] = (psi[c] * Vc) / step_dt;
        p_rhs[c] = -((rho[c] - rho_old[c]) * Vc) / step_dt;
      }

      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real trans = rho_face[f] * d_rc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        p_vals[sparsity_.diag_pos[own]] += trans;
        p_vals[sparsity_.diag_pos[nei]] += trans;
        p_vals[sparsity_.face_own_nei_pos[f]] -= trans;
        p_vals[sparsity_.face_nei_own_pos[f]] -= trans;
        p_rhs[own] -= mdot_f[f];
        p_rhs[nei] += mdot_f[f];
      }

      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        p_rhs[own] -= mdot_f[f];
        if (is_pressure_boundary(bc, false)) {
          const Real trans = rho_face[f] * d_rc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
          p_vals[sparsity_.diag_pos[own]] += trans;
        }
      }

      solve_linear_system(make_csr(p_vals), p_rhs, p_corr, true, 1e-12, true);

      // Update face mass fluxes, pressure, and velocities.
      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real trans = rho_face[f] * d_rc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        mdot_f[f] -= trans * (p_corr[nei] - p_corr[own]);
      }
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
            is_pressure_boundary(active_bcs[pid], false)) {
          const Real trans = rho_face[f] * d_rc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
          mdot_f[f] += trans * p_corr[own];
        }
      }

      std::vector<Vec3> grad_pc;
      std::vector<GradBCType> pc_bct(nf, GradBCType::MirrorZeroGrad);
      std::vector<Real> pc_bcv(nf, 0.0);
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const int32_t pid = m_.f_pat[f];
        if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
            is_pressure_boundary(active_bcs[pid], false)) {
          pc_bct[f] = GradBCType::Dirichlet;
        }
      }
      compute_scalar_grad_wlsq(p_corr, pc_bct, pc_bcv, grad_pc);

      Real max_dp = 0.0;
      Real max_p_abs = 1e5;
      for (Index c = 0; c < n; ++c) {
        ux[c] -= aP_x[c] * grad_pc[c].x;
        uy[c] -= aP_y[c] * grad_pc[c].y;
        uz[c] -= aP_z[c] * grad_pc[c].z;
        p[c] += p_corr[c];
        if (opts.clamp_min_pressure && p[c] < opts.p_ambient) {
          p[c] = opts.p_ambient;
        }
        max_dp = std::max(max_dp, std::abs(p_corr[c]));
        max_p_abs = std::max(max_p_abs, std::abs(p[c]));
        rho[c] = material_.density(T[c], p[c]);
      }

      // Check nonlinear Tait discrete mass balance residual.
      Real res_sum = 0.0;
      Real mass_sum = 0.0;
      for (Index c = 0; c < n; ++c) {
        Real div_m = 0.0;
        for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
          div_m += static_cast<Real>(m_.cf_sgn[k]) * mdot_f[m_.cf_ids[k]];
        }
        res_sum += std::abs((rho[c] - rho_old[c]) * m_.cell_vol[c] + step_dt * div_m);
        mass_sum += rho[c] * m_.cell_vol[c];
      }
      if (max_dp / max_p_abs < 1e-10 && res_sum / std::max(mass_sum, 1e-30) < 1e-11) {
        break;
      }
    }

    for (Index f = m_.n_int_faces; f < nf; ++f) {
      cumulative_inflow += (-step_dt * mdot_f[f]);
    }
  }

  sync_state_to_device(
      ux, uy, uz, p, T, rho, eta_cell, phi, phi_old, gd_cell, fill_time, frozen, weld_angle, air_trap,
      mdot_f);

  FillPackResult res{};
  res.converged = true;
  res.steps_taken = n_steps;
  res.final_time = t;
  res.fill_fraction = 1.0;
  res.min_phi = 1.0;
  res.max_phi = 1.0;
  res.initial_mass_in_cavity = initial_mass;
  res.cumulative_mass_inflow = cumulative_inflow;
  res.min_temperature = std::numeric_limits<Real>::max();
  res.max_temperature = -std::numeric_limits<Real>::max();
  res.max_pressure = -std::numeric_limits<Real>::max();
  Real p_vol_sum = 0.0;
  for (Index c = 0; c < n; ++c) {
    res.mass_in_cavity += rho[c] * m_.cell_vol[c];
    res.max_pressure = std::max(res.max_pressure, p[c]);
    p_vol_sum += p[c] * m_.cell_vol[c];
    res.min_temperature = std::min(res.min_temperature, T[c]);
    res.max_temperature = std::max(res.max_temperature, T[c]);
    res.max_velocity =
        std::max(res.max_velocity, std::sqrt(ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c]));
    res.max_shear_rate = std::max(res.max_shear_rate, gd_cell[c]);
  }
  res.avg_pressure = p_vol_sum / std::max(total_volume_, 1e-30);
  res.mass_conservation_rel_error =
      std::abs((res.mass_in_cavity - initial_mass) - cumulative_inflow) /
      std::max(res.mass_in_cavity, 1e-30);

  const Real avg_rho = res.mass_in_cavity / std::max(total_volume_, 1e-30);
  const Real rho_amb = material_.density(opts.T_ambient, opts.p_ambient);
  res.volumetric_shrinkage = 1.0 - avg_rho / std::max(rho_amb, 1e-30);
  res.clamp_force = compute_clamp_force();
  res.frozen_fraction = compute_frozen_fraction();
  res.nozzle_pressure_with_bagley = res.max_pressure;
  if (config_.enable_sink_mark_prediction) {
    const SinkMarkPredictor sink_pred(config_.sink_mark_config);
    const auto sink_sum = sink_pred.analyze_cavity_state(mesh_, state_, material_);
    res.max_sink_mark_depth_um = sink_sum.max_sink_depth_um;
    res.max_sink_mark_index_pct = sink_sum.max_sink_index_pct;
  }
  return res;
}

// ============================================================================
// Production Entry Point 4: Full 3D Filling -> V/P Switchover -> Packing
// ============================================================================
FillPackResult FillPackSolver::run_fill_pack(process::ProcessController& controller) {
  const Index n = m_.n_cells;
  const Index nf = m_.n_faces;
  const auto& recipe = controller.recipe();

  // Resolve valve-gate patch IDs (by explicit patch_id or patch_name lookup).
  std::vector<int32_t> gate_patch_ids;
  gate_patch_ids.reserve(recipe.valve_gates.size());
  for (const auto& vg : recipe.valve_gates) {
    int32_t pid = vg.patch_id;
    if (pid < 0 && !vg.patch_name.empty()) {
      pid = mesh_.patch_id(vg.patch_name);
    }
    gate_patch_ids.push_back(pid);
  }

  // Initialize field arrays from config & recipe.
  const Real p0 = config_.p_init;
  const Real T0 = config_.T_init;
  const Real phi0 = std::clamp(config_.phi_init, 0.0, 1.0);

  std::vector<Real> ux(n, 0.0), uy(n, 0.0), uz(n, 0.0);
  std::vector<Real> p(n, p0);
  std::vector<Real> T(n, T0);
  std::vector<Real> phi(n, phi0), phi_old(n, phi0);
  const Real rho_melt0 = material_.density(recipe.melt_temp_K, p0);
  const Real eta_melt0 = material_.viscosity(100.0, recipe.melt_temp_K, p0);
  std::vector<Real> rho_poly(n, rho_melt0);
  std::vector<Real> rho_mix(n, phi0 * rho_melt0 + (1.0 - phi0) * config_.rho_air);
  std::vector<Real> eta_poly(n, eta_melt0);
  std::vector<Real> eta_mix(n, eta_melt0);
  std::vector<Real> eta_face(nf, eta_melt0);
  std::vector<Real> gd_cell(n, 0.0), gd_face(nf, 0.0);
  std::vector<Real> G_f(nf, 0.0);     // Pseudo-polymer mass flux rho_poly_f * (u_f . S_f)
  std::vector<Real> mdot_f(nf, 0.0);  // Physical mixture mass flux rho_mix_f * (u_f . S_f)
  std::vector<Real> fill_time(n, (phi0 >= 0.5) ? 0.0 : -1.0);
  std::vector<Vec3> arrival_dir(n, Vec3{0.0, 0.0, 0.0});
  std::vector<Real> weld_angle(n, 180.0);
  std::vector<uint8_t> frozen(n, uint8_t{0}), air_trap(n, uint8_t{0});
  std::vector<uint8_t> vent_open(nf, uint8_t{1});

  Real initial_poly_mass = 0.0;
  for (Index c = 0; c < n; ++c) {
    initial_poly_mass += rho_poly[c] * phi[c] * m_.cell_vol[c];
  }

  std::vector<PatchBC> active_bcs = patch_bcs_;
  // Apply recipe mold wall temperature to Wall patches if not explicitly customized.
  for (auto& bc : active_bcs) {
    if (bc.type == PatchBCType::Wall && bc.fixed_temp) {
      bc.temperature = recipe.mold_wall_temp_K;
    } else if (bc.type == PatchBCType::Inlet) {
      bc.temperature = recipe.melt_temp_K;
      bc.fixed_temp = true;
      bc.phi_inlet = 1.0;
    }
  }

  std::vector<Vec3> grad_ux(n), grad_uy(n), grad_uz(n), grad_p(n);
  std::vector<Real> aP_x(n, 1.0), aP_y(n, 1.0), aP_z(n, 1.0);
  std::vector<Real> vals_x(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> vals_y(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> vals_z(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> rhs_x(n, 0.0), rhs_y(n, 0.0), rhs_z(n, 0.0);
  std::vector<Real> p_vals(static_cast<size_t>(sparsity_.nnz), 0.0);
  std::vector<Real> p_rhs(n, 0.0), p_corr(n, 0.0);

  Real t = 0.0;
  Real dt = std::clamp(config_.dt_init, config_.dt_min, config_.dt_max);
  Real cumulative_poly_inflow = 0.0;
  Real last_flow_rate = 0.0;
  Real last_bagley_dp = 0.0;
  Real peak_bagley_dp = 0.0;
  Real peak_nozzle_p = p0;
  Real max_wall_slip_u = 0.0;
  const bool use_slip = config_.enable_wall_slip && config_.wall_slip_config.beta_s > 0.0;
  const WallSlipModel slip_model(config_.wall_slip_config);
  const BagleyJunctionModel bagley_model(config_.bagley_config);
  int steps = 0;
  bool converged = true;
  RecycledMomentumAMG mom_amg_cache;

  // Helper lambdas for host telemetry computation.
  auto eval_fill_frac = [&]() -> Real {
    Real vf = 0.0;
    for (Index c = 0; c < n; ++c) vf += std::clamp(phi[c], 0.0, 1.0) * m_.cell_vol[c];
    return std::clamp(vf / std::max(total_volume_, 1e-30), 0.0, 1.0);
  };
  auto eval_inj_pressure = [&]() -> Real {
    Real p_sum = 0.0, a_sum = 0.0;
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const int32_t pid = m_.f_pat[f];
      if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
          active_bcs[pid].type == PatchBCType::Inlet) {
        p_sum += p[m_.f_own[f]] * m_.f_area[f];
        a_sum += m_.f_area[f];
      }
    }
    const Real p_cav_gate = (a_sum > 1e-30) ? (p_sum / a_sum) : p0;
    return config_.enable_bagley_loss ? (p_cav_gate + last_bagley_dp) : p_cav_gate;
  };
  auto eval_clamp_force = [&]() -> Real {
    Vec3 d = config_.clamp_direction;
    const Real dn = norm(d);
    if (dn > 1e-30) d = d / dn;
    Real force = 0.0;
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const Vec3 sf{m_.f_sx[f], m_.f_sy[f], m_.f_sz[f]};
      const Real proj = dot(sf, d);
      if (proj > 0.0) {
        force += std::max(0.0, p[m_.f_own[f]] - config_.p_ambient) * proj;
      }
    }
    return force;
  };

  for (int step = 0; step < config_.max_steps && t < config_.end_time - 1e-12; ++step) {
    // 1. Sample sensors & query real-machine ProcessController.
    const Real fill_frac = eval_fill_frac();
    const Real inj_p = eval_inj_pressure();
    peak_nozzle_p = std::max(peak_nozzle_p, inj_p);
    const Real clamp_f = eval_clamp_force();
    Real max_T = 0.0;
    Real frz_vol = 0.0;
    for (Index c = 0; c < n; ++c) {
      max_T = std::max(max_T, T[c]);
      if (frozen[c]) frz_vol += m_.cell_vol[c];
    }
    const Real frz_frac = frz_vol / std::max(total_volume_, 1e-30);

    std::vector<Real> gate_s_phi(recipe.valve_gates.size(), 0.0);
    std::vector<Real> gate_s_p(recipe.valve_gates.size(), p0);
    for (size_t g = 0; g < recipe.valve_gates.size(); ++g) {
      const Index sc = recipe.valve_gates[g].sensor_cell;
      if (sc >= 0 && sc < n) {
        gate_s_phi[g] = phi[sc];
        gate_s_p[g] = p[sc];
      }
    }
    Real vp_sensor_p = p0;
    if (recipe.vp_switchover.cavity_sensor_cell >= 0 &&
        recipe.vp_switchover.cavity_sensor_cell < n) {
      vp_sensor_p = p[recipe.vp_switchover.cavity_sensor_cell];
    }

    const auto gate_cmds = controller.step(
        t, fill_frac, inj_p, clamp_f, last_flow_rate, max_T, frz_frac, gate_s_phi, gate_s_p,
        vp_sensor_p);

    const auto stage = controller.stage();
    if (stage == process::MachineStage::Complete) {
      break;
    }

    // Apply gate commands from ProcessController to active_bcs.
    for (size_t g = 0; g < gate_cmds.size(); ++g) {
      int32_t pid = gate_cmds[g].patch_id;
      if (pid < 0 && g < gate_patch_ids.size()) pid = gate_patch_ids[g];
      if (pid < 0 || static_cast<size_t>(pid) >= active_bcs.size()) continue;

      auto& bc = active_bcs[static_cast<size_t>(pid)];
      if (!gate_cmds[g].is_open || stage == process::MachineStage::Cooling) {
        bc.type = PatchBCType::Wall;
        bc.fixed_pressure = false;
        bc.velocity = Vec3{0.0, 0.0, 0.0};
        bc.temperature = recipe.mold_wall_temp_K;
      } else {
        bc.type = PatchBCType::Inlet;
        bc.temperature = recipe.melt_temp_K;
        bc.fixed_temp = true;
        bc.phi_inlet = 1.0;
        if (gate_cmds[g].pressure_controlled) {
          bc.fixed_pressure = true;
          bc.pressure = std::max(gate_cmds[g].target_pressure, config_.p_ambient);
        } else {
          bc.fixed_pressure = false;
          // Direct velocity inward along the average inward patch normal.
          Vec3 avg_n{0.0, 0.0, 0.0};
          for (Index f = m_.n_int_faces; f < nf; ++f) {
            if (m_.f_pat[f] == pid) {
              avg_n += Vec3{m_.f_sx[f], m_.f_sy[f], m_.f_sz[f]};
            }
          }
          const Real an = norm(avg_n);
          const Vec3 inward = (an > 1e-30) ? (-avg_n / an) : Vec3{1.0, 0.0, 0.0};
          bc.velocity = gate_cmds[g].target_velocity * inward;
        }
      }
    }

    // Update per-face vent closure: open while air, seals as polymer reaches vent or in Packing/Cooling.
    const bool is_packing_or_cooling =
        (stage == process::MachineStage::Packing || stage == process::MachineStage::Cooling);
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const int32_t pid = m_.f_pat[f];
      if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
          active_bcs[pid].type == PatchBCType::Vent) {
        const Index own = m_.f_own[f];
        if (is_packing_or_cooling || phi[own] >= 0.99) {
          vent_open[f] = uint8_t{0};
        } else {
          vent_open[f] = uint8_t{1};
        }
      } else {
        vent_open[f] = uint8_t{0};
      }
    }

    // Adaptive CFL timestep selection.
    if (step > 0) {
      Real max_rate = 0.0;
      for (Index c = 0; c < n; ++c) {
        Real out_vol = 0.0;
        for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
          const Index fid = m_.cf_ids[k];
          const Real g_out = static_cast<Real>(m_.cf_sgn[k]) * G_f[fid];
          if (g_out > 0.0) out_vol += g_out / std::max(rho_poly[c], 1e-30);
        }
        max_rate = std::max(max_rate, out_vol / std::max(m_.cell_vol[c], 1e-30));
      }
      if (stage == process::MachineStage::Filling && max_rate > 1e-12) {
        const Real dt_cfl = config_.cfl_max / max_rate;
        dt = std::clamp(std::min(1.2 * dt, dt_cfl), config_.dt_min, config_.dt_max);
      } else {
        dt = std::clamp(1.25 * dt, config_.dt_min, config_.dt_max);
      }
    }
    if (t + dt > config_.end_time) {
      dt = config_.end_time - t;
    }

    const std::vector<Real> ux_old = ux;
    const std::vector<Real> uy_old = uy;
    const std::vector<Real> uz_old = uz;
    const std::vector<Real> rho_poly_old = rho_poly;
    const std::vector<Real> rho_mix_old = rho_mix;
    const std::vector<Real> T_old = T;
    const std::vector<Real> p_old = p;
    phi_old = phi;

    // Check if any boundary enforces fixed pressure (outlet, open vent, or pressure-controlled gate).
    bool has_p_bc = false;
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const int32_t pid = m_.f_pat[f];
      if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
          is_pressure_boundary(active_bcs[pid], vent_open[f] != 0)) {
        has_p_bc = true;
        break;
      }
    }

    // 2. Unified compressible PIMPLE loop (momentum + Rhie-Chow + Tait pressure-correction).
    const bool use_tait_comp = config_.compressible_packing &&
                               (is_packing_or_cooling || !has_p_bc);
    const int n_pimple = use_tait_comp ? std::max(config_.max_pimple_iters, 16)
                                       : std::max(2, config_.max_pimple_iters);
    const Real eta_melt_ref = material_.viscosity(100.0, recipe.melt_temp_K, config_.p_ambient);
    const Real eta_air_eff =
        std::max(config_.eta_air, eta_melt_ref / std::max(config_.max_visc_ratio, 1.0));

    for (int pimple = 0; pimple < n_pimple; ++pimple) {
      compute_velocity_gradients_and_shear_rate(
          ux, uy, uz, active_bcs, vent_open, grad_ux, grad_uy, grad_uz, gd_cell, gd_face,
          use_slip ? &T : nullptr, use_slip ? &p : nullptr);
      compute_pressure_gradient(p, active_bcs, vent_open, grad_p);

      std::vector<Real> psi_poly(n, 0.0);
      {
        std::vector<Real> empty_buf;
        evaluate_cell_thermo_rheology_device(
            T, p, phi, gd_cell, false, 1.0, true, use_tait_comp, recipe.melt_temp_K, eta_air_eff,
            rho_poly, rho_mix, psi_poly, empty_buf, empty_buf, empty_buf, eta_poly, eta_mix);
        evaluate_interior_face_viscosity_device(
            T, p, phi, gd_face, ux, uy, uz, false, 1.0, false, true, recipe.melt_temp_K, eta_air_eff,
            eta_face);
      }
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const Real ph = std::clamp(phi[own], 0.0, 1.0);
        const Real T_poly = (ph >= 0.5) ? T[own] : recipe.melt_temp_K;
        const Real ep = material_.viscosity(gd_face[f], T_poly, p[own]);
        eta_face[f] = ph * ep + (1.0 - ph) * eta_air_eff;
      }

      // Momentum equations.
      std::fill(vals_x.begin(), vals_x.end(), 0.0);
      std::fill(vals_y.begin(), vals_y.end(), 0.0);
      std::fill(vals_z.begin(), vals_z.end(), 0.0);

      for (Index c = 0; c < n; ++c) {
        const Real Vc = m_.cell_vol[c];
        const Real tr = rho_mix_old[c] * Vc / dt;
        const Offset d = sparsity_.diag_pos[c];
        vals_x[d] = tr;
        vals_y[d] = tr;
        vals_z[d] = tr;
        rhs_x[c] = tr * ux_old[c] - Vc * grad_p[c].x + rho_mix[c] * Vc * config_.gravity.x;
        rhs_y[c] = tr * uy_old[c] - Vc * grad_p[c].y + rho_mix[c] * Vc * config_.gravity.y;
        rhs_z[c] = tr * uz_old[c] - Vc * grad_p[c].z + rho_mix[c] * Vc * config_.gravity.z;
      }

      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real diff = eta_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        const Offset d_own = sparsity_.diag_pos[own];
        const Offset d_nei = sparsity_.diag_pos[nei];
        const Offset on_pos = sparsity_.face_own_nei_pos[f];
        const Offset no_pos = sparsity_.face_nei_own_pos[f];

        vals_x[d_own] += diff;
        vals_x[d_nei] += diff;
        vals_x[on_pos] -= diff;
        vals_x[no_pos] -= diff;
        vals_y[d_own] += diff;
        vals_y[d_nei] += diff;
        vals_y[on_pos] -= diff;
        vals_y[no_pos] -= diff;
        vals_z[d_own] += diff;
        vals_z[d_nei] += diff;
        vals_z[on_pos] -= diff;
        vals_z[no_pos] -= diff;

        const Real mf = mdot_f[f];
        if (mf > 0.0) {
          vals_x[d_nei] += mf;
          vals_x[no_pos] -= mf;
          vals_y[d_nei] += mf;
          vals_y[no_pos] -= mf;
          vals_z[d_nei] += mf;
          vals_z[no_pos] -= mf;
        } else if (mf < 0.0) {
          const Real amf = -mf;
          vals_x[d_own] += amf;
          vals_x[on_pos] -= amf;
          vals_y[d_own] += amf;
          vals_y[on_pos] -= amf;
          vals_z[d_own] += amf;
          vals_z[on_pos] -= amf;
        }
      }

      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        const Real diff = eta_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        const Offset d = sparsity_.diag_pos[own];
        const bool closed_vent = (bc.type == PatchBCType::Vent && !vent_open[f]);

        if (bc.type == PatchBCType::Wall || closed_vent) {
          if (use_slip && bc.type == PatchBCType::Wall && phi[own] >= 0.5) {
            const Real area = std::max(m_.f_area[f], 1e-30);
            const Vec3 nhat{m_.f_sx[f] / area, m_.f_sy[f] / area, m_.f_sz[f] / area};
            const Vec3 uc{ux[own], uy[own], uz[own]};
            const Vec3 u_tan = uc - dot(uc, nhat) * nhat;
            const Real Tf = bc.fixed_temp ? (0.5 * (T[own] + bc.temperature)) : T[own];
            const auto st = slip_model.solve_wall_face_coupled(
                material_, norm(u_tan), Tf, p[own], m_.f_dist[f], m_.f_dmag[f]);
            max_wall_slip_u = std::max(max_wall_slip_u, st.u_slip);
            const Real Dt = st.tangential_conductance;
            const Real dDn = diff - Dt;
            vals_x[d] += Dt + dDn * nhat.x * nhat.x;
            vals_y[d] += Dt + dDn * nhat.y * nhat.y;
            vals_z[d] += Dt + dDn * nhat.z * nhat.z;
            rhs_x[own] -= dDn * nhat.x * (nhat.y * uy[own] + nhat.z * uz[own]);
            rhs_y[own] -= dDn * nhat.y * (nhat.x * ux[own] + nhat.z * uz[own]);
            rhs_z[own] -= dDn * nhat.z * (nhat.x * ux[own] + nhat.y * uy[own]);
          } else {
            vals_x[d] += diff;
            vals_y[d] += diff;
            vals_z[d] += diff;
          }
        } else if (bc.type == PatchBCType::Inlet && !bc.fixed_pressure) {
          vals_x[d] += diff;
          vals_y[d] += diff;
          vals_z[d] += diff;
          rhs_x[own] += diff * bc.velocity.x;
          rhs_y[own] += diff * bc.velocity.y;
          rhs_z[own] += diff * bc.velocity.z;
          if (mdot_f[f] < 0.0) {
            const Real amf = -mdot_f[f];
            vals_x[d] += amf;
            vals_y[d] += amf;
            vals_z[d] += amf;
            rhs_x[own] += amf * bc.velocity.x;
            rhs_y[own] += amf * bc.velocity.y;
            rhs_z[own] += amf * bc.velocity.z;
          }
        } else if (bc.type == PatchBCType::Symmetry) {
          const Real area = std::max(m_.f_area[f], 1e-30);
          const Vec3 nhat{m_.f_sx[f] / area, m_.f_sy[f] / area, m_.f_sz[f] / area};
          vals_x[d] += diff * nhat.x * nhat.x;
          vals_y[d] += diff * nhat.y * nhat.y;
          vals_z[d] += diff * nhat.z * nhat.z;
        }
      }

      solve_momentum_xyz_and_mobility(
          n, sparsity_.row_ptr, sparsity_.col_idx, sparsity_.diag_pos, vals_x, vals_y, vals_z,
          rhs_x, rhs_y, rhs_z, m_.cell_vol, ux, uy, uz, aP_x, aP_y, aP_z, false,
          config_.mom_rel_tol, config_.max_lin_iters, &mom_amg_cache, config_.use_recycled_amg);

      // Rhie-Chow pseudo-polymer mass flux G_f = rho_poly_f * (u_f . S_f) with directional viscous mobility
      // (smooth across 900:1 density ratio in Filling, exact compressible mass flux in Packing!).
      std::vector<Real> d_rc_face(nf, 0.0);
      std::vector<Real> rho_poly_f(nf, 1000.0);
      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real g = m_.f_w[f];
        const Real area = std::max(m_.f_area[f], 1e-30);
        const Real nx = m_.f_sx[f] / area;
        const Real ny = m_.f_sy[f] / area;
        const Real nz = m_.f_sz[f] / area;
        const Real mx_f = g * aP_x[own] + (1.0 - g) * aP_x[nei];
        const Real my_f = g * aP_y[own] + (1.0 - g) * aP_y[nei];
        const Real mz_f = g * aP_z[own] + (1.0 - g) * aP_z[nei];
        const Real df = nx * nx * mx_f + ny * ny * my_f + nz * nz * mz_f;
        d_rc_face[f] = df;
        const Real rpf = g * rho_poly[own] + (1.0 - g) * rho_poly[nei];
        rho_poly_f[f] = rpf;

        const Vec3 uf{
            g * ux[own] + (1.0 - g) * ux[nei],
            g * uy[own] + (1.0 - g) * uy[nei],
            g * uz[own] + (1.0 - g) * uz[nei],
        };
        const Vec3 sf{m_.f_sx[f], m_.f_sy[f], m_.f_sz[f]};
        const Vec3 delta_f{m_.f_dx[f], m_.f_dy[f], m_.f_dz[f]};
        const Vec3 gp_f = g * grad_p[own] + (1.0 - g) * grad_p[nei];
        const Real dp_orth = (m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30)) * (p[nei] - p[own]);
        G_f[f] = rpf * (dot(uf, sf) - df * (dp_orth - dot(gp_f, delta_f)));
      }

      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        const Real area = std::max(m_.f_area[f], 1e-30);
        const Real nx = m_.f_sx[f] / area;
        const Real ny = m_.f_sy[f] / area;
        const Real nz = m_.f_sz[f] / area;
        const Real df = nx * nx * aP_x[own] + ny * ny * aP_y[own] + nz * nz * aP_z[own];
        d_rc_face[f] = df;
        rho_poly_f[f] = rho_poly[own];
        const Vec3 sf{m_.f_sx[f], m_.f_sy[f], m_.f_sz[f]};
        const bool closed_vent = (bc.type == PatchBCType::Vent && !vent_open[f]);

        if (bc.type == PatchBCType::Wall || bc.type == PatchBCType::Symmetry || closed_vent) {
          G_f[f] = 0.0;
        } else if (bc.type == PatchBCType::Inlet && !bc.fixed_pressure) {
          const Real rho_in = material_.density(bc.temperature, p[own]);
          rho_poly_f[f] = rho_in;
          G_f[f] = rho_in * dot(bc.velocity, sf);
        } else if (is_pressure_boundary(bc, vent_open[f] != 0)) {
          const Real pb = pressure_boundary_value(bc, config_.p_ambient);
          const Vec3 delta_f{m_.f_dx[f], m_.f_dy[f], m_.f_dz[f]};
          const Real dp_orth = (m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30)) * (pb - p[own]);
          const Vec3 up{ux[own], uy[own], uz[own]};
          G_f[f] = rho_poly[own] * (dot(up, sf) - df * (dp_orth - dot(grad_p[own], delta_f)));
        }
      }

      // Unified SPD compressible/incompressible pressure-correction equation.
      std::fill(p_vals.begin(), p_vals.end(), 0.0);
      std::fill(p_rhs.begin(), p_rhs.end(), 0.0);
      std::fill(p_corr.begin(), p_corr.end(), 0.0);

      for (Index c = 0; c < n; ++c) {
        const Real Vc = m_.cell_vol[c];
        p_vals[sparsity_.diag_pos[c]] = use_tait_comp ? ((psi_poly[c] * Vc) / dt) : 0.0;
        p_rhs[c] = use_tait_comp ? (-((rho_poly[c] - rho_poly_old[c]) * Vc) / dt) : 0.0;
      }

      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real trans = rho_poly_f[f] * d_rc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        p_vals[sparsity_.diag_pos[own]] += trans;
        p_vals[sparsity_.diag_pos[nei]] += trans;
        p_vals[sparsity_.face_own_nei_pos[f]] -= trans;
        p_vals[sparsity_.face_nei_own_pos[f]] -= trans;
        p_rhs[own] -= G_f[f];
        p_rhs[nei] += G_f[f];
      }

      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        p_rhs[own] -= G_f[f];
        if (is_pressure_boundary(bc, vent_open[f] != 0)) {
          const Real trans =
              rho_poly_f[f] * d_rc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
          p_vals[sparsity_.diag_pos[own]] += trans;
        }
      }

      if (!has_p_bc && !use_tait_comp) {
        const Offset rb = sparsity_.row_ptr[0];
        const Offset re = sparsity_.row_ptr[1];
        for (Offset k = rb; k < re; ++k) p_vals[k] = 0.0;
        p_vals[sparsity_.diag_pos[0]] = 1.0;
        p_rhs[0] = 0.0;
      }

      solve_linear_system(
          make_csr(p_vals), p_rhs, p_corr, true, std::min(config_.press_rel_tol, 1e-12), true);

      // Correct fluxes, velocities, and pressure.
      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real trans = rho_poly_f[f] * d_rc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
        G_f[f] -= trans * (p_corr[nei] - p_corr[own]);
      }
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        if (is_pressure_boundary(bc, vent_open[f] != 0)) {
          const Real trans =
              rho_poly_f[f] * d_rc_face[f] * m_.f_dmag[f] / std::max(m_.f_dist[f], 1e-30);
          G_f[f] += trans * p_corr[own];
        }
      }

      std::vector<Vec3> grad_pc;
      std::vector<GradBCType> pc_bct(nf, GradBCType::MirrorZeroGrad);
      std::vector<Real> pc_bcv(nf, 0.0);
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const int32_t pid = m_.f_pat[f];
        if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
            is_pressure_boundary(active_bcs[pid], vent_open[f] != 0)) {
          pc_bct[f] = GradBCType::Dirichlet;
        }
      }
      compute_scalar_grad_wlsq(p_corr, pc_bct, pc_bcv, grad_pc);

      const Real ap = (pimple + 1 == n_pimple || is_packing_or_cooling)
                          ? 1.0
                          : std::clamp(config_.alpha_p, 0.4, 1.0);
      Real max_dp = 0.0;
      Real max_p_abs = 1e5;
      for (Index c = 0; c < n; ++c) {
        ux[c] -= aP_x[c] * grad_pc[c].x;
        uy[c] -= aP_y[c] * grad_pc[c].y;
        uz[c] -= aP_z[c] * grad_pc[c].z;
        p[c] = std::max(config_.p_ambient, p[c] + ap * p_corr[c]);
        max_dp = std::max(max_dp, std::abs(p_corr[c]));
        max_p_abs = std::max(max_p_abs, std::abs(p[c]));
        if (use_tait_comp) {
          const Real T_poly = (phi[c] >= 0.5) ? T[c] : recipe.melt_temp_K;
          rho_poly[c] = material_.density(T_poly, p[c]);
        }
      }

      // Compute physical mixture face mass flux mdot_f.
      for (Index f = 0; f < m_.n_int_faces; ++f) {
        const Index own = m_.f_own[f];
        const Index nei = m_.f_nei[f];
        const Real g = m_.f_w[f];
        const Real rm_f = g * rho_mix[own] + (1.0 - g) * rho_mix[nei];
        mdot_f[f] = G_f[f] * (rm_f / std::max(rho_poly_f[f], 1e-30));
      }
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        const Index own = m_.f_own[f];
        const int32_t pid = m_.f_pat[f];
        const PatchBC& bc =
            (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size()) ? active_bcs[pid] : PatchBC{};
        if (bc.type == PatchBCType::Inlet) {
          mdot_f[f] = G_f[f];
        } else {
          mdot_f[f] = G_f[f] * (rho_mix[own] / std::max(rho_poly_f[f], 1e-30));
        }
      }

      if (use_tait_comp) {
        Real res_sum = 0.0;
        Real mass_sum = 0.0;
        for (Index c = 0; c < n; ++c) {
          Real div_g = 0.0;
          for (Offset k = m_.cf_off[c]; k < m_.cf_off[c + 1]; ++k) {
            div_g += static_cast<Real>(m_.cf_sgn[k]) * G_f[m_.cf_ids[k]];
          }
          res_sum += std::abs((rho_poly[c] - rho_poly_old[c]) * m_.cell_vol[c] + dt * div_g);
          mass_sum += rho_poly[c] * m_.cell_vol[c];
        }
        if (pimple >= 1 && max_dp / max_p_abs < 1e-9 &&
            res_sum / std::max(mass_sum, 1e-30) < 1e-10) {
          break;
        }
      } else if (pimple >= 1 && max_dp / max_p_abs < config_.pimple_tol) {
        break;
      }
    }

    // During incompressible filling, ensure dt never exceeds the remaining air capacity of any
    // open-vent boundary cell (guarantees phi strictly <= 1 with zero polymer vent leakage).
    if (!use_tait_comp) {
      Real dt_safe = dt;
      for (Index f = m_.n_int_faces; f < nf; ++f) {
        if (!vent_open[f]) continue;
        const Index own = m_.f_own[f];
        Real total_inflow = 0.0;
        for (Offset k = m_.cf_off[own]; k < m_.cf_off[own + 1]; ++k) {
          const Real sf_g = static_cast<Real>(m_.cf_sgn[k]) * G_f[m_.cf_ids[k]];
          if (sf_g < 0.0) total_inflow += (-sf_g);
        }
        if (total_inflow <= 1e-30) continue;
        const Real rem_air = std::max(0.0, 1.0 - phi[own]) * rho_poly_old[own] * m_.cell_vol[own];
        const Real dt_lim = 0.80 * rem_air / total_inflow;
        if (dt_lim > 1e-12 && dt_lim < dt_safe) {
          dt_safe = dt_lim;
        }
      }
      dt = dt_safe;
    }

    // 3. Bounded compressive MULES VOF advection (exact polymer mass conservation!).
    // During incompressible filling (use_tait_comp == false), rho_poly is held equal to rho_poly_old
    // for VOF update consistency so discrete continuity matches VOF mass transport to 1e-14.
    const std::vector<Real>& rho_vof_new = use_tait_comp ? rho_poly : rho_poly_old;
    const Real step_inflow = advect_vof_mules(
        dt, t + dt, active_bcs, vent_open, G_f, rho_poly_old, rho_vof_new, ux, uy, uz, phi,
        fill_time, arrival_dir, weld_angle);
    cumulative_poly_inflow += step_inflow;
    if (!use_tait_comp) {
      rho_poly = rho_poly_old;
    }

    // Compute volumetric flow rate entering through inlets for telemetry & Bagley junction loss.
    Real q_in = 0.0;
    Real p_gate_sum = 0.0, a_gate_sum = 0.0;
    for (Index f = m_.n_int_faces; f < nf; ++f) {
      const int32_t pid = m_.f_pat[f];
      if (pid >= 0 && static_cast<size_t>(pid) < active_bcs.size() &&
          active_bcs[pid].type == PatchBCType::Inlet) {
        const Index own = m_.f_own[f];
        if (G_f[f] < 0.0) {
          q_in += (-G_f[f]) / std::max(rho_poly[own], 1e-30);
        }
        p_gate_sum += p[own] * m_.f_area[f];
        a_gate_sum += m_.f_area[f];
      }
    }
    last_flow_rate = q_in;
    if (config_.enable_bagley_loss) {
      const Real p_gate_cur = (a_gate_sum > 1e-30) ? (p_gate_sum / a_gate_sum) : p0;
      const auto bres = bagley_model.evaluate_gate(material_, q_in, recipe.melt_temp_K, p_gate_cur);
      last_bagley_dp = bres.dp_entrance;
      peak_bagley_dp = std::max(peak_bagley_dp, last_bagley_dp);
      peak_nozzle_p = std::max(peak_nozzle_p, p_gate_cur + last_bagley_dp);
    }

    // 4. Implicit Energy equation (with viscous dissipation & compression heating).
    if (config_.solve_energy) {
      for (Index c = 0; c < n; ++c) {
        const Real ph = std::clamp(phi[c], 0.0, 1.0);
        rho_mix[c] = ph * rho_poly[c] + (1.0 - ph) * config_.rho_air;
      }
      compute_pressure_gradient(p, active_bcs, vent_open, grad_p);
      solve_energy_equation(
          dt,
          true,
          config_.include_viscous_heating,
          config_.include_compression_heating,
          active_bcs,
          ux,
          uy,
          uz,
          p,
          p_old,
          grad_p,
          mdot_f,
          phi,
          rho_mix,
          eta_poly,
          gd_cell,
          T_old,
          T,
          frozen);
    }

    // Recompute polymer density after thermal update if compressible packing is active,
    // ensuring consistent mass balance on next step.
    for (Index c = 0; c < n; ++c) {
      const Real ph = std::clamp(phi[c], 0.0, 1.0);
      rho_mix[c] = ph * rho_poly[c] + (1.0 - ph) * config_.rho_air;
    }

    t += dt;
    ++steps;
  }

  sync_state_to_device(
      ux, uy, uz, p, T, rho_mix, eta_mix, phi, phi_old, gd_cell, fill_time, frozen, weld_angle,
      air_trap, mdot_f);

  Index num_air_traps = 0;
  if (config_.detect_air_traps) {
    num_air_traps = detect_air_traps();
  }

  FillPackResult res{};
  res.converged = converged;
  res.steps_taken = steps;
  res.final_time = t;
  res.fill_fraction = eval_fill_frac();
  res.initial_mass_in_cavity = initial_poly_mass;
  res.cumulative_mass_inflow = cumulative_poly_inflow;
  res.min_phi = 1.0;
  res.max_phi = 0.0;
  res.min_temperature = std::numeric_limits<Real>::max();
  res.max_temperature = -std::numeric_limits<Real>::max();
  res.max_pressure = -std::numeric_limits<Real>::max();
  Real p_vol_sum = 0.0;
  for (Index c = 0; c < n; ++c) {
    res.min_phi = std::min(res.min_phi, phi[c]);
    res.max_phi = std::max(res.max_phi, phi[c]);
    res.mass_in_cavity += rho_poly[c] * phi[c] * m_.cell_vol[c];
    res.max_pressure = std::max(res.max_pressure, p[c]);
    p_vol_sum += p[c] * m_.cell_vol[c];
    res.min_temperature = std::min(res.min_temperature, T[c]);
    res.max_temperature = std::max(res.max_temperature, T[c]);
    res.max_velocity =
        std::max(res.max_velocity, std::sqrt(ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c]));
    res.max_shear_rate = std::max(res.max_shear_rate, gd_cell[c]);
    if (weld_angle[c] < 135.0) ++res.num_weld_cells;
  }
  res.avg_pressure = p_vol_sum / std::max(total_volume_, 1e-30);
  res.mass_conservation_rel_error =
      std::abs((res.mass_in_cavity - initial_poly_mass) - cumulative_poly_inflow) /
      std::max(res.mass_in_cavity, 1e-30);
  res.clamp_force = eval_clamp_force();
  res.frozen_fraction = compute_frozen_fraction();
  res.num_air_trap_cells = num_air_traps;

  const Real avg_rho = res.mass_in_cavity / std::max(total_volume_, 1e-30);
  const Real rho_amb = material_.density(298.15, config_.p_ambient);
  res.volumetric_shrinkage = 1.0 - avg_rho / std::max(rho_amb, 1e-30);

  res.bagley_entrance_pressure_loss = peak_bagley_dp;
  res.nozzle_pressure_with_bagley =
      config_.enable_bagley_loss ? std::max(peak_nozzle_p, res.max_pressure + peak_bagley_dp)
                                 : res.max_pressure;
  res.max_wall_slip_velocity = max_wall_slip_u;
  if (config_.enable_sink_mark_prediction) {
    const SinkMarkPredictor sink_pred(config_.sink_mark_config);
    const auto sink_sum = sink_pred.analyze_cavity_state(mesh_, state_, material_);
    res.max_sink_mark_depth_um = sink_sum.max_sink_depth_um;
    res.max_sink_mark_index_pct = sink_sum.max_sink_index_pct;
  }
  return res;
}

}  // namespace openmold::fvm
