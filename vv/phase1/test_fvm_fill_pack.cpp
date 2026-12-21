#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/fvm/fields.hpp>
#include <openmold/fvm/fill_pack_solver.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/process/controller.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace openmold;
using namespace openmold::mesh;
using namespace openmold::materials;
using namespace openmold::process;
using namespace openmold::fvm;

namespace {

constexpr Real kPi = 3.14159265358979323846;

// Solve eta(gamma_dot, T, p) * gamma_dot = tau for gamma_dot >= 0 via bisection.
Real solve_shear_rate_for_stress(const PolymerMaterial& mat, Real tau, Real T, Real p) {
  if (tau <= 1e-18) return 0.0;
  Real lo = 0.0;
  Real hi = 1.0;
  while (mat.viscosity(hi, T, p) * hi < tau && hi < 1e9) {
    hi *= 2.0;
  }
  for (int it = 0; it < 80; ++it) {
    const Real mid = 0.5 * (lo + hi);
    if (mat.viscosity(mid, T, p) * mid < tau) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

// High-precision 1D reference ODE solver for steady fully-developed slit flow
// (both isothermal Cross-WLF Poiseuille and coupled Nahme-Griffith / Brinkman viscous heating):
//   tau(z) = G * |H/2 - z|,  eta(gamma_dot, T) * gamma_dot = tau(z),
//   du/dz = gamma_dot(z) (for z <= H/2),  u(0) = 0,
//   -d/dz (k(T) dT/dz) = eta(gamma_dot, T) * gamma_dot^2,  T(0) = T_w, dT/dz(H/2) = 0.
struct SlitReferenceODE {
  std::vector<Real> z;
  std::vector<Real> u;
  std::vector<Real> T;
  Real u_avg{0.0};
  Real T_peak{0.0};

  Real interp_u(Real zq) const {
    const Real zs = (zq <= z.back()) ? zq : (2.0 * z.back() - zq);
    const Real dz = z[1] - z[0];
    const size_t idx = std::min<size_t>(static_cast<size_t>(std::max(0.0, zs / dz)), z.size() - 2);
    const Real t = std::clamp((zs - z[idx]) / dz, 0.0, 1.0);
    return (1.0 - t) * u[idx] + t * u[idx + 1];
  }

  Real interp_T(Real zq) const {
    const Real zs = (zq <= z.back()) ? zq : (2.0 * z.back() - zq);
    const Real dz = z[1] - z[0];
    const size_t idx = std::min<size_t>(static_cast<size_t>(std::max(0.0, zs / dz)), z.size() - 2);
    const Real t = std::clamp((zs - z[idx]) / dz, 0.0, 1.0);
    return (1.0 - t) * T[idx] + t * T[idx + 1];
  }
};

SlitReferenceODE solve_slit_reference_ode(
    const PolymerMaterial& mat, Real H, Real G, Real T_wall, Real p_ref, bool couple_energy) {
  const int N = 1000;  // Half-thickness grid [0, H/2]
  const Real half_H = 0.5 * H;
  const Real dz = half_H / static_cast<Real>(N);

  SlitReferenceODE ref;
  ref.z.resize(N + 1);
  ref.u.assign(N + 1, 0.0);
  ref.T.assign(N + 1, T_wall);
  for (int i = 0; i <= N; ++i) ref.z[i] = i * dz;

  const int n_iters = couple_energy ? 120 : 1;
  std::vector<Real> gd(N + 1, 0.0);

  for (int it = 0; it < n_iters; ++it) {
    for (int i = 0; i <= N; ++i) {
      const Real tau = G * std::abs(half_H - ref.z[i]);
      gd[i] = solve_shear_rate_for_stress(mat, tau, ref.T[i], p_ref);
    }

    // Trapezoidal integration of du/dz = gamma_dot from wall (u(0) = 0).
    ref.u[0] = 0.0;
    for (int i = 0; i < N; ++i) {
      ref.u[i + 1] = ref.u[i] + 0.5 * (gd[i] + gd[i + 1]) * dz;
    }

    if (!couple_energy) break;

    // Integrate heat flux q(z) = -k dT/dz from centerline (q(H/2) = 0) down to wall:
    //   dq/dz = Q(z) = tau(z) * gamma_dot(z)
    std::vector<Real> Q(N + 1, 0.0);
    for (int i = 0; i <= N; ++i) {
      const Real tau = G * std::abs(half_H - ref.z[i]);
      Q[i] = tau * gd[i];
    }
    std::vector<Real> q(N + 1, 0.0);  // q(z) = k dT/dz >= 0 for z in [0, H/2]
    q[N] = 0.0;
    for (int i = N - 1; i >= 0; --i) {
      q[i] = q[i + 1] + 0.5 * (Q[i] + Q[i + 1]) * dz;
    }
    std::vector<Real> T_new(N + 1, T_wall);
    T_new[0] = T_wall;
    for (int i = 0; i < N; ++i) {
      const Real k0 = mat.thermal_conductivity(ref.T[i]);
      const Real k1 = mat.thermal_conductivity(ref.T[i + 1]);
      T_new[i + 1] = T_new[i] + 0.5 * (q[i] / k0 + q[i + 1] / k1) * dz;
    }
    Real max_dT = 0.0;
    for (int i = 0; i <= N; ++i) {
      const Real t_upd = 0.5 * T_new[i] + 0.5 * ref.T[i];
      max_dT = std::max(max_dT, std::abs(t_upd - ref.T[i]));
      ref.T[i] = t_upd;
    }
    if (max_dT < 1e-10) break;
  }

  Real u_int = 0.0;
  ref.T_peak = T_wall;
  for (int i = 0; i < N; ++i) {
    u_int += 0.5 * (ref.u[i] + ref.u[i + 1]) * dz;
    ref.T_peak = std::max(ref.T_peak, ref.T[i + 1]);
  }
  ref.u_avg = u_int / half_H;
  return ref;
}

// Configure standard slit-channel boundary conditions on a box/BLM mesh [0, L] x [0, W] x [0, H].
void configure_slit_bcs(
    FillPackSolver& solver, Real p_in, Real p_out, Real T_wall, bool fixed_inlet_T = false,
    Real T_in = 513.15) {
  PatchBC wall{};
  wall.type = PatchBCType::Wall;
  wall.fixed_temp = true;
  wall.temperature = T_wall;
  solver.set_patch_bc("z_min", wall);
  solver.set_patch_bc("z_max", wall);

  PatchBC sym{};
  sym.type = PatchBCType::Symmetry;
  sym.fixed_temp = false;
  solver.set_patch_bc("y_min", sym);
  solver.set_patch_bc("y_max", sym);

  PatchBC inlet{};
  inlet.type = PatchBCType::Inlet;
  inlet.fixed_pressure = true;
  inlet.pressure = p_in;
  inlet.fixed_temp = fixed_inlet_T;
  inlet.temperature = T_in;
  solver.set_patch_bc("x_min", inlet);

  PatchBC outlet{};
  outlet.type = PatchBCType::Outlet;
  outlet.fixed_pressure = true;
  outlet.pressure = p_out;
  outlet.fixed_temp = false;
  solver.set_patch_bc("x_max", outlet);
}

}  // namespace

TEST_CASE("Tier-1 V&V: Power-Law & Cross-WLF slit Poiseuille flow on BLM prism mesh",
          "[phase1][fvm][vv][tier1][poiseuille]") {
  const Real L = 0.04;
  const Real W = 0.01;
  const Real H = 0.002;
  const Real half_H = 0.5 * H;

  // Graded thin-wall BLM prism mesh (10 graded layers per wall + 6 core layers = 26 layers through H).
  auto blm = make_thin_wall_blm_prism_mesh(3, 1, 10, 6, L, W, H, 1.2);

  SECTION("Power-Law (n = 0.4) shear-thinning Poiseuille on BLM prisms") {
    const Real K = 5000.0;
    const Real n = 0.4;
    const Real rho = 1000.0;
    const Real G = 2.0e7;  // 20 MPa/m pressure gradient
    const Real dp = G * L;

    auto mat = make_power_law_fluid(K, n, rho, 2000.0, 0.2);

    FillPackConfig cfg;
    cfg.alpha_u = 1.0;
    cfg.alpha_p = 0.8;
    cfg.alpha_eta = 0.6;
    cfg.p_ambient = 0.0;

    FillPackSolver solver(blm, mat, cfg);
    configure_slit_bcs(solver, dp, 0.0, 513.15);

    SteadySlitOptions opts;
    opts.max_outer_iters = 250;
    opts.tol = 1e-7;
    opts.T_init = 513.15;
    opts.p_init = 0.5 * dp;
    opts.solve_energy = false;

    const auto res = solver.solve_steady_slit_flow(opts);
    REQUIRE(res.converged);

    const auto ux = solver.state().host_ux();
    const auto p = solver.state().host_p();
    const auto& cx = blm.host_cell_cx();
    const auto& cz = blm.host_cell_cz();
    const auto& vol = blm.host_cell_volumes();

    const Real inv_n = 1.0 / n;
    const Real u_pref = (n / (n + 1.0)) * std::pow(G / K, inv_n);
    const Real u_avg_exact = (n / (2.0 * n + 1.0)) * std::pow(G / K, inv_n) *
                             std::pow(half_H, 1.0 + inv_n);

    Real err_sq = 0.0, ref_sq = 0.0;
    Real u_vol_sum = 0.0, vol_sum = 0.0;
    Real p_err_sq = 0.0, p_ref_sq = 0.0;
    for (Index c = 0; c < blm.num_cells(); ++c) {
      const Real z = cz[c];
      const Real u_ex =
          u_pref * (std::pow(half_H, 1.0 + inv_n) - std::pow(std::abs(half_H - z), 1.0 + inv_n));
      const Real du = ux[c] - u_ex;
      err_sq += du * du * vol[c];
      ref_sq += u_ex * u_ex * vol[c];
      u_vol_sum += ux[c] * vol[c];
      vol_sum += vol[c];

      const Real p_ex = dp * (1.0 - cx[c] / L);
      const Real ep = p[c] - p_ex;
      p_err_sq += ep * ep * vol[c];
      p_ref_sq += p_ex * p_ex * vol[c];
    }

    const Real rel_u_l2 = std::sqrt(err_sq / ref_sq);
    const Real u_avg_num = u_vol_sum / vol_sum;
    // Equivalent pressure-drop error for the same volumetric flow rate: dP ~ Q^n.
    const Real rel_dp_equiv = std::abs(std::pow(u_avg_exact / u_avg_num, n) - 1.0);
    const Real rel_p_l2 = std::sqrt(p_err_sq / p_ref_sq);

    std::cout << "[Tier-1 Power-Law n=0.4 Poiseuille] iters=" << res.steps_taken
              << " vel_L2=" << (100.0 * rel_u_l2) << "% dp_equiv_err=" << (100.0 * rel_dp_equiv)
              << "% p_L2=" << (100.0 * rel_p_l2) << "%\n";

    REQUIRE(rel_u_l2 < 0.01);
    REQUIRE(rel_dp_equiv < 0.01);
    REQUIRE(rel_p_l2 < 0.01);
  }

  SECTION("Cross-WLF ABS Poiseuille flow on BLM prisms") {
    auto mat = make_generic_abs();
    const Real T_melt = 513.15;
    const Real G = 2.5e8;  // 250 MPa/m -> high shear-thinning regime (wall shear rate ~1000 1/s)
    const Real dp = G * L;

    const auto ref = solve_slit_reference_ode(mat, H, G, T_melt, 0.5 * dp, false);

    FillPackConfig cfg;
    cfg.alpha_u = 1.0;
    cfg.alpha_p = 0.8;
    cfg.alpha_eta = 0.6;
    cfg.p_ambient = 0.0;

    FillPackSolver solver(blm, mat, cfg);
    configure_slit_bcs(solver, dp, 0.0, T_melt);

    SteadySlitOptions opts;
    opts.max_outer_iters = 250;
    opts.tol = 1e-7;
    opts.T_init = T_melt;
    opts.p_init = 0.5 * dp;
    opts.solve_energy = false;

    const auto res = solver.solve_steady_slit_flow(opts);
    REQUIRE(res.converged);

    const auto ux = solver.state().host_ux();
    const auto& cz = blm.host_cell_cz();
    const auto& vol = blm.host_cell_volumes();

    Real err_sq = 0.0, ref_sq = 0.0;
    Real u_vol_sum = 0.0, vol_sum = 0.0;
    for (Index c = 0; c < blm.num_cells(); ++c) {
      const Real u_ex = ref.interp_u(cz[c]);
      const Real du = ux[c] - u_ex;
      err_sq += du * du * vol[c];
      ref_sq += u_ex * u_ex * vol[c];
      u_vol_sum += ux[c] * vol[c];
      vol_sum += vol[c];
    }

    const Real rel_u_l2 = std::sqrt(err_sq / ref_sq);
    const Real rel_q_err = std::abs((u_vol_sum / vol_sum) - ref.u_avg) / ref.u_avg;

    std::cout << "[Tier-1 Cross-WLF ABS Poiseuille] iters=" << res.steps_taken
              << " vel_L2=" << (100.0 * rel_u_l2) << "% flow_err=" << (100.0 * rel_q_err)
              << "% u_avg=" << (u_vol_sum / vol_sum) << " m/s (ref=" << ref.u_avg << ")\n";

    REQUIRE(rel_u_l2 < 0.01);
    REQUIRE(rel_q_err < 0.01);
  }
}

TEST_CASE("Tier-1 V&V: Brinkman & Nahme-Griffith viscous shear heating on BLM prism mesh",
          "[phase1][fvm][vv][tier1][brinkman]") {
  const Real L = 0.04;
  const Real W = 0.01;
  const Real H = 0.002;
  const Real half_H = 0.5 * H;

  auto blm = make_thin_wall_blm_prism_mesh(3, 1, 10, 6, L, W, H, 1.2);

  SECTION("Newtonian Brinkman viscous heating vs exact quartic analytical solution") {
    const Real eta = 200.0;
    const Real k = 0.2;
    const Real G = 6.0e7;  // Gives exact centerline temperature rise dT_max = 7.5 K
    const Real dp = G * L;
    const Real T_wall = 473.15;

    auto mat = make_power_law_fluid(eta, 1.0, 1000.0, 2000.0, k);

    FillPackConfig cfg;
    cfg.alpha_u = 1.0;
    cfg.alpha_p = 0.8;
    cfg.alpha_T = 0.9;
    cfg.p_ambient = 0.0;

    FillPackSolver solver(blm, mat, cfg);
    configure_slit_bcs(solver, dp, 0.0, T_wall, false, T_wall);

    SteadySlitOptions opts;
    opts.max_outer_iters = 150;
    opts.tol = 1e-8;
    opts.T_init = T_wall;
    opts.p_init = 0.5 * dp;
    opts.solve_energy = true;
    opts.include_viscous_heating = true;
    opts.include_thermal_convection = false;

    const auto res = solver.solve_steady_slit_flow(opts);
    REQUIRE(res.converged);

    // Exact analytical Brinkman solution:
    //   T(z) = T_w + (G^2 / (12 * eta * k)) * ((H/2)^4 - (H/2 - z)^4)
    const Real dT_exact_peak = (G * G * std::pow(half_H, 4)) / (12.0 * eta * k);
    const Real dT_num_peak = res.max_temperature - T_wall;
    const Real peak_rel_err = std::abs(dT_num_peak - dT_exact_peak) / dT_exact_peak;

    const auto T_h = solver.state().host_T();
    const auto& cz = blm.host_cell_cz();
    const auto& vol = blm.host_cell_volumes();
    Real err_sq = 0.0, ref_sq = 0.0;
    for (Index c = 0; c < blm.num_cells(); ++c) {
      const Real dT_ex =
          (G * G / (12.0 * eta * k)) * (std::pow(half_H, 4) - std::pow(std::abs(half_H - cz[c]), 4));
      const Real e = (T_h[c] - T_wall) - dT_ex;
      err_sq += e * e * vol[c];
      ref_sq += dT_ex * dT_ex * vol[c];
    }
    const Real rel_T_l2 = std::sqrt(err_sq / ref_sq);

    std::cout << "[Tier-1 Newtonian Brinkman] dT_peak=" << dT_num_peak << "K (exact="
              << dT_exact_peak << "K) peak_err=" << (100.0 * peak_rel_err)
              << "% L2=" << (100.0 * rel_T_l2) << "%\n";

    REQUIRE(dT_exact_peak > 5.0);
    REQUIRE(peak_rel_err < 0.015);
    REQUIRE(rel_T_l2 < 0.015);
  }

  SECTION("Coupled Cross-WLF Nahme-Griffith viscous heating vs 1D reference ODE") {
    auto mat = make_generic_abs();
    const Real T_wall = 503.15;
    const Real G = 6.5e7;  // Realistic sub-critical shear heating (~3-6 K temperature rise)
    const Real dp = G * L;

    const auto ref = solve_slit_reference_ode(mat, H, G, T_wall, 0.5 * dp, true);
    const Real dT_ref_peak = ref.T_peak - T_wall;

    FillPackConfig cfg;
    cfg.alpha_u = 1.0;
    cfg.alpha_p = 0.8;
    cfg.alpha_T = 0.6;
    cfg.alpha_eta = 0.5;
    cfg.p_ambient = 0.0;

    FillPackSolver solver(blm, mat, cfg);
    configure_slit_bcs(solver, dp, 0.0, T_wall, false, T_wall);

    SteadySlitOptions opts;
    opts.max_outer_iters = 250;
    opts.tol = 1e-7;
    opts.T_init = T_wall;
    opts.p_init = 0.5 * dp;
    opts.solve_energy = true;
    opts.include_viscous_heating = true;
    opts.include_thermal_convection = false;

    const auto res = solver.solve_steady_slit_flow(opts);
    REQUIRE(res.converged);

    const Real dT_num_peak = res.max_temperature - T_wall;
    const Real peak_rel_err = std::abs(dT_num_peak - dT_ref_peak) / dT_ref_peak;

    std::cout << "[Tier-1 Cross-WLF Nahme-Griffith] dT_peak=" << dT_num_peak << "K (ref="
              << dT_ref_peak << "K) peak_err=" << (100.0 * peak_rel_err) << "%\n";

    REQUIRE(dT_ref_peak > 2.0);
    REQUIRE(peak_rel_err < 0.015);
  }
}

TEST_CASE("Tier-1 V&V: Transient slab conduction & frozen-layer tracking",
          "[phase1][fvm][vv][tier1][thermal]") {
  const Real H = 0.004;
  const Real rho = 1000.0;
  const Real cp = 2000.0;
  const Real k = 0.2;
  const Real alpha = k / (rho * cp);
  const Real T_init = 513.15;
  const Real T_wall = 333.15;
  const Real t_end = 2.0;

  auto mat = make_power_law_fluid(100.0, 1.0, rho, cp, k);
  mat.use_power_law = false;  // Enable frozen-layer tracking via cross_wlf.T_no_flow
  mat.cross_wlf.T_no_flow = 413.15;
  // Constant density Tait override matching rho = 1000 kg/m^3.
  mat.tait.b1m = 1.0 / rho;
  mat.tait.b2m = 0.0;
  mat.tait.b1s = 1.0 / rho;
  mat.tait.b2s = 0.0;
  mat.tait.b7 = 0.0;

  auto blm = make_thin_wall_blm_prism_mesh(2, 2, 6, 8, 0.01, 0.01, H, 1.15);

  FillPackConfig cfg;
  cfg.track_frozen_layer = true;
  FillPackSolver solver(blm, mat, cfg);

  PatchBC wall{};
  wall.type = PatchBCType::Wall;
  wall.fixed_temp = true;
  wall.temperature = T_wall;
  solver.set_patch_bc("z_min", wall);
  solver.set_patch_bc("z_max", wall);

  PatchBC sym{};
  sym.type = PatchBCType::Symmetry;
  sym.fixed_temp = false;
  solver.set_patch_bc("x_min", sym);
  solver.set_patch_bc("x_max", sym);
  solver.set_patch_bc("y_min", sym);
  solver.set_patch_bc("y_max", sym);

  const auto res = solver.solve_transient_conduction_solidification(T_init, T_wall, t_end, 0.01);
  REQUIRE(res.converged);

  const auto T_h = solver.state().host_T();
  const auto frz_h = solver.state().host_frozen();
  const auto& cz = blm.host_cell_cz();
  const auto& vol = blm.host_cell_volumes();

  // Exact 1D Fourier series solution for transient slab cooling.
  auto exact_T = [&](Real z) {
    Real sum = 0.0;
    for (int m = 0; m < 40; ++m) {
      const Real odd = static_cast<Real>(2 * m + 1);
      const Real lam = odd * kPi / H;
      sum += (1.0 / odd) * std::sin(lam * z) * std::exp(-alpha * lam * lam * t_end);
    }
    return T_wall + (4.0 * (T_init - T_wall) / kPi) * sum;
  };

  Real err_sq = 0.0, ref_sq = 0.0;
  for (Index c = 0; c < blm.num_cells(); ++c) {
    const Real T_ex = exact_T(cz[c]);
    const Real e = T_h[c] - T_ex;
    err_sq += e * e * vol[c];
    ref_sq += (T_ex - T_wall) * (T_ex - T_wall) * vol[c];
    // Frozen flag must strictly agree with T <= T_no_flow.
    REQUIRE((frz_h[c] != 0) == (T_h[c] <= mat.cross_wlf.T_no_flow));
  }
  const Real rel_l2 = std::sqrt(err_sq / ref_sq);
  std::cout << "[Tier-1 Transient Solidification] rel_L2=" << (100.0 * rel_l2)
            << "% frozen_frac=" << (100.0 * res.frozen_fraction) << "%\n";

  REQUIRE(rel_l2 < 0.01);
  REQUIRE(res.frozen_fraction > 0.1);
  REQUIRE(res.frozen_fraction < 0.95);
}

TEST_CASE("Tier-1 V&V: Compressible 2-domain Tait pvT pressurization & cooling shrinkage",
          "[phase1][fvm][vv][tier1][tait]") {
  auto mat = make_generic_abs();
  const Real T_init = 513.15;
  const Real T_amb = 298.15;
  const Real p_amb = 101325.0;

  SECTION("Gated compressible Tait cavity pressurization & volumetric shrinkage") {
    auto mesh = make_box_hex_mesh(6, 2, 4, 0.03, 0.01, 0.002);
    const Real p_pack = 6.0e7;  // 60 MPa packing pressure

    FillPackConfig cfg;
    cfg.p_ambient = p_amb;
    cfg.compressible_packing = true;
    FillPackSolver solver(mesh, mat, cfg);

    PatchBC wall{};
    wall.type = PatchBCType::Wall;
    wall.fixed_temp = false;  // Adiabatic walls for isothermal pressurization test
    wall.h_conv = 0.0;
    solver.set_patch_bc("x_max", wall);
    solver.set_patch_bc("y_min", wall);
    solver.set_patch_bc("y_max", wall);
    solver.set_patch_bc("z_min", wall);
    solver.set_patch_bc("z_max", wall);

    PatchBC gate{};
    gate.type = PatchBCType::Inlet;
    gate.fixed_pressure = true;
    gate.pressure = p_pack;
    gate.fixed_temp = true;
    gate.temperature = T_init;
    solver.set_patch_bc("x_min", gate);

    TaitPackingOptions opts;
    opts.T_init = T_init;
    opts.p_init = p_amb;
    opts.T_ambient = T_amb;
    opts.p_ambient = p_amb;
    opts.total_time = 0.5;
    opts.dt = 0.025;
    opts.solve_energy = false;
    opts.gate_pressure_profile.points = {{0.0, p_amb}, {0.1, p_pack}, {0.5, p_pack}};

    const auto res = solver.solve_tait_cavity_packing(opts);
    REQUIRE(res.converged);

    // Exact thermodynamic target at (T_init, p_pack):
    const Real rho_exact = mat.density(T_init, p_pack);
    const Real mass_exact = rho_exact * mesh.total_volume();
    const Real rho_amb = mat.density(T_amb, p_amb);
    const Real shrinkage_exact = 1.0 - rho_exact / rho_amb;

    const Real mass_err = std::abs(res.mass_in_cavity - mass_exact) / mass_exact;
    const Real p_err = std::abs(res.avg_pressure - p_pack) / p_pack;
    const Real shrink_err = std::abs(res.volumetric_shrinkage - shrinkage_exact) / shrinkage_exact;

    std::cout << "[Tier-1 Tait Pressurization] p_avg=" << (res.avg_pressure / 1e6)
              << "MPa mass_err=" << (100.0 * mass_err) << "% shrink="
              << (100.0 * res.volumetric_shrinkage) << "% (exact=" << (100.0 * shrinkage_exact)
              << "%, err=" << (100.0 * shrink_err) << "%) cons_err="
              << res.mass_conservation_rel_error << "\n";

    REQUIRE(p_err < 0.002);
    REQUIRE(mass_err < 0.002);
    REQUIRE(shrink_err < 0.002);
    REQUIRE(res.mass_conservation_rel_error < 1e-6);
  }

  SECTION("Closed-cavity isochoric cooling across 2-domain Tait transition") {
    auto mesh = make_box_hex_mesh(3, 2, 6, 0.015, 0.01, 0.003);
    const Real p0 = 6.0e7;  // Sealed cavity at 60 MPa after gate freeze-off
    const Real T_wall = 353.15;

    FillPackConfig cfg;
    cfg.p_ambient = p_amb;
    cfg.compressible_packing = true;
    FillPackSolver solver(mesh, mat, cfg);

    PatchBC wall{};
    wall.type = PatchBCType::Wall;
    wall.fixed_temp = true;
    wall.temperature = T_wall;
    solver.set_patch_bc("z_min", wall);
    solver.set_patch_bc("z_max", wall);

    PatchBC adiab_wall{};
    adiab_wall.type = PatchBCType::Wall;
    adiab_wall.fixed_temp = false;
    adiab_wall.h_conv = 0.0;
    solver.set_patch_bc("x_min", adiab_wall);
    solver.set_patch_bc("x_max", adiab_wall);
    solver.set_patch_bc("y_min", adiab_wall);
    solver.set_patch_bc("y_max", adiab_wall);

    TaitPackingOptions opts;
    opts.T_init = T_init;
    opts.p_init = p0;
    opts.T_ambient = T_amb;
    opts.p_ambient = p_amb;
    opts.total_time = 0.4;  // Cool partially so cavity remains pressurized (p > p_amb)
    opts.dt = 0.02;
    opts.solve_energy = true;
    opts.include_compression_heating = false;
    opts.clamp_min_pressure = true;

    const auto res = solver.solve_tait_cavity_packing(opts);
    REQUIRE(res.converged);

    // Compute exact thermodynamic equilibrium pressure p_exact satisfying:
    //   sum_c rho_Tait(T_c, p_exact) * V_c = M_0
    const auto T_h = solver.state().host_T();
    const auto& vol = mesh.host_cell_volumes();
    const Real M0 = mat.density(T_init, p0) * mesh.total_volume();

    Real plo = p_amb;
    Real phi_p = 2.0 * p0;
    for (int it = 0; it < 80; ++it) {
      const Real pmid = 0.5 * (plo + phi_p);
      Real m_mid = 0.0;
      for (Index c = 0; c < mesh.num_cells(); ++c) {
        m_mid += mat.density(T_h[c], pmid) * vol[c];
      }
      if (m_mid < M0) {
        plo = pmid;
      } else {
        phi_p = pmid;
      }
    }
    const Real p_exact = 0.5 * (plo + phi_p);
    const Real p_rel_err = std::abs(res.avg_pressure - p_exact) / p_exact;

    // Also verify volumetric shrinkage relative to ambient state matches exact thermodynamic value.
    const Real shrink_exact = 1.0 - mat.density(T_init, p0) / mat.density(T_amb, p_amb);
    const Real shrink_rel_err = std::abs(res.volumetric_shrinkage - shrink_exact) / shrink_exact;

    std::cout << "[Tier-1 Tait Isochoric Cooling] p_avg=" << (res.avg_pressure / 1e6)
              << "MPa (exact=" << (p_exact / 1e6) << "MPa, err=" << (100.0 * p_rel_err)
              << "%) shrink_err=" << (100.0 * shrink_rel_err)
              << "% cons_err=" << res.mass_conservation_rel_error << "\n";

    REQUIRE(res.avg_pressure > 5.0e6);
    REQUIRE(res.avg_pressure < p0);
    REQUIRE(p_rel_err < 0.002);
    REQUIRE(shrink_rel_err < 0.002);
    REQUIRE(res.mass_conservation_rel_error < 1e-6);
  }
}

TEST_CASE("Tier-2 V&V: Full 3D thin-wall plate Filling -> V/P Switchover -> Packing",
          "[phase1][fvm][vv][tier2][fill_pack]") {
  const Real L = 0.06;
  const Real W = 0.02;
  const Real H = 0.002;
  auto plate = make_thin_wall_blm_prism_mesh(8, 2, 2, 2, L, W, H, 1.2);
  auto mat = make_generic_abs();

  // Configure real-machine process recipe with V/P switchover at 94% volume filled.
  ProcessRecipe recipe;
  recipe.melt_temp_K = 523.15;
  recipe.mold_wall_temp_K = 353.15;
  recipe.target_fill_time = 0.45;
  recipe.packing_duration = 0.20;
  recipe.cooling_duration = 0.05;
  recipe.velocity_profile.points = {{0.0, 0.16}, {0.8, 0.16}, {1.0, 0.12}};
  recipe.packing_pressure_profile.points = {{0.0, 3.5e7}, {0.20, 2.5e7}};
  recipe.vp_switchover.volume_fraction = 0.94;
  recipe.vp_switchover.max_inj_pressure = 1.8e8;
  recipe.limits.max_injection_pressure = 2.0e8;
  recipe.limits.max_clamp_force = 5.0e6;

  ValveGateSpec gate;
  gate.patch_name = "x_min";
  gate.patch_id = plate.patch_id("x_min");
  gate.trigger = ValveTrigger::AlwaysOpen;
  recipe.valve_gates.push_back(gate);

  ProcessController controller(recipe);

  FillPackConfig cfg;
  cfg.dt_init = 0.015;
  cfg.dt_min = 1e-4;
  cfg.dt_max = 0.03;
  cfg.cfl_max = 0.45;
  cfg.max_steps = 300;
  cfg.end_time = 1.2;
  cfg.max_pimple_iters = 3;
  cfg.max_visc_ratio = 1e3;
  cfg.T_init = recipe.mold_wall_temp_K;
  cfg.p_init = 101325.0;
  cfg.p_ambient = 101325.0;
  cfg.phi_init = 0.0;
  cfg.solve_energy = true;
  cfg.include_viscous_heating = true;
  cfg.include_compression_heating = true;
  cfg.compressible_packing = true;
  cfg.track_frozen_layer = true;
  cfg.detect_weld_lines = true;
  cfg.detect_air_traps = true;

  FillPackSolver solver(plate, mat, cfg);

  PatchBC wall{};
  wall.type = PatchBCType::Wall;
  wall.fixed_temp = true;
  wall.temperature = recipe.mold_wall_temp_K;
  solver.set_patch_bc("z_min", wall);
  solver.set_patch_bc("z_max", wall);
  solver.set_patch_bc("y_min", wall);
  solver.set_patch_bc("y_max", wall);

  PatchBC inlet{};
  inlet.type = PatchBCType::Inlet;
  inlet.fixed_pressure = false;
  inlet.velocity = Vec3{0.16, 0.0, 0.0};
  inlet.fixed_temp = true;
  inlet.temperature = recipe.melt_temp_K;
  solver.set_patch_bc("x_min", inlet);

  PatchBC vent{};
  vent.type = PatchBCType::Vent;
  vent.pressure = cfg.p_ambient;
  solver.set_patch_bc("x_max", vent);

  const auto res = solver.run_fill_pack(controller);

  std::cout << "[Tier-2 3D Fill->Pack] steps=" << res.steps_taken << " t=" << res.final_time
            << "s fill=" << (100.0 * res.fill_fraction) << "% vp_t=" << controller.vp_switch_time()
            << "s p_max=" << (res.max_pressure / 1e6) << "MPa F_clamp=" << (res.clamp_force / 1e3)
            << "kN phi=[" << res.min_phi << ", " << res.max_phi
            << "] mass_err=" << res.mass_conservation_rel_error << "\n";

  // 1. V/P switchover must have occurred on VolumeFraction and entered Packing/Cooling/Complete.
  REQUIRE(controller.vp_reason() == VPSwitchReason::VolumeFraction);
  REQUIRE(controller.vp_switch_time() > 0.0);
  REQUIRE(controller.stage() != MachineStage::Filling);

  // 2. Cavity filled (94% at V/P switchover) and pressurized during packing.
  REQUIRE(res.fill_fraction >= 0.90);
  REQUIRE(res.max_pressure > 5.0e6);
  REQUIRE(res.clamp_force > 0.0);

  // 3. Strict VOF boundedness: phi in [0, 1] everywhere!
  const auto phi_h = solver.state().host_phi();
  for (Real ph : phi_h) {
    REQUIRE(ph >= 0.0);
    REQUIRE(ph <= 1.0);
  }
  REQUIRE(res.min_phi >= 0.0);
  REQUIRE(res.max_phi <= 1.0);

  // 4. Tier-2 global polymer mass conservation < 1e-6!
  REQUIRE(res.mass_conservation_rel_error < 1e-6);

  // 5. Melt-front arrival time increases monotonically from gate (x=0) toward vent (x=L).
  const auto ft_h = solver.state().host_fill_time();
  const auto& cx = plate.host_cell_cx();
  Real ft_near_gate = 0.0, ft_near_vent = 0.0;
  int n_gate = 0, n_vent = 0;
  for (Index c = 0; c < plate.num_cells(); ++c) {
    if (ft_h[c] >= 0.0) {
      if (cx[c] < 0.2 * L) {
        ft_near_gate += ft_h[c];
        ++n_gate;
      } else if (cx[c] > 0.8 * L) {
        ft_near_vent += ft_h[c];
        ++n_vent;
      }
    }
  }
  REQUIRE(n_gate > 0);
  REQUIRE(n_vent > 0);
  REQUIRE((ft_near_vent / n_vent) > (ft_near_gate / n_gate));
}

TEST_CASE("Tier-2 V&V: Dual-gate weld-line impingement & isolated air-trap detection",
          "[phase1][fvm][vv][tier2][diagnostics]") {
  auto mesh = make_box_hex_mesh(10, 2, 2, 0.05, 0.01, 0.004);
  auto mat = make_generic_abs();

  ProcessRecipe recipe;
  recipe.melt_temp_K = 523.15;
  recipe.mold_wall_temp_K = 353.15;
  recipe.packing_duration = 0.05;
  recipe.cooling_duration = 0.0;
  recipe.velocity_profile.points = {{0.0, 0.08}, {1.0, 0.08}};
  recipe.packing_pressure_profile.points = {{0.0, 5.0e7}, {0.2, 5.0e7}};
  recipe.vp_switchover.volume_fraction = 0.99;
  recipe.vp_switchover.max_inj_pressure = 1.8e8;

  ValveGateSpec g1;
  g1.patch_name = "x_min";
  g1.patch_id = mesh.patch_id("x_min");
  ValveGateSpec g2;
  g2.patch_name = "x_max";
  g2.patch_id = mesh.patch_id("x_max");
  recipe.valve_gates = {g1, g2};

  FillPackConfig cfg;
  cfg.dt_init = 0.01;
  cfg.dt_max = 0.02;
  cfg.max_steps = 80;
  cfg.max_pimple_iters = 3;
  cfg.max_visc_ratio = 1e3;
  cfg.T_init = recipe.melt_temp_K;
  cfg.solve_energy = false;
  cfg.compressible_packing = true;
  cfg.detect_weld_lines = true;
  cfg.detect_air_traps = true;
  cfg.p_ambient = 101325.0;
  cfg.p_init = 101325.0;

  PatchBC wall{};
  wall.type = PatchBCType::Wall;
  PatchBC vent{};
  vent.type = PatchBCType::Vent;
  PatchBC in1{};
  in1.type = PatchBCType::Inlet;
  in1.velocity = Vec3{0.08, 0.0, 0.0};
  PatchBC in2{};
  in2.type = PatchBCType::Inlet;
  in2.velocity = Vec3{-0.08, 0.0, 0.0};

  // 1. Unvented cavity (all side walls sealed): polymer enters and hits pressure limit (short shot),
  //    trapping an isolated unvented air pocket in the cavity -> air_trap_flag must trigger.
  cfg.end_time = 0.15;
  FillPackSolver trap_solver(mesh, mat, cfg);
  trap_solver.set_patch_bc("z_min", wall);
  trap_solver.set_patch_bc("z_max", wall);
  trap_solver.set_patch_bc("y_min", wall);
  trap_solver.set_patch_bc("y_max", wall);
  trap_solver.set_patch_bc("x_min", in1);
  trap_solver.set_patch_bc("x_max", in2);
  ProcessController ctrl_trap(recipe);
  const auto res_trap = trap_solver.run_fill_pack(ctrl_trap);
  REQUIRE(res_trap.fill_fraction > 0.01);
  REQUIRE(res_trap.fill_fraction < 0.95);
  REQUIRE(res_trap.num_air_trap_cells > 0);
  REQUIRE(res_trap.mass_conservation_rel_error < 1e-6);

  // 2. Opposing dual gates with vent on y_max: fronts converge head-on at center -> weld line!
  cfg.end_time = 0.45;
  FillPackSolver weld_solver(mesh, mat, cfg);
  weld_solver.set_patch_bc("z_min", wall);
  weld_solver.set_patch_bc("z_max", wall);
  weld_solver.set_patch_bc("y_min", wall);
  weld_solver.set_patch_bc("y_max", vent);
  weld_solver.set_patch_bc("x_min", in1);
  weld_solver.set_patch_bc("x_max", in2);
  ProcessController ctrl_weld(recipe);
  const auto res_weld = weld_solver.run_fill_pack(ctrl_weld);

  std::cout << "[Tier-2 Dual-Gate Weld/AirTrap] air_traps=" << res_trap.num_air_trap_cells
            << " weld_cells=" << res_weld.num_weld_cells
            << " weld_fill=" << (100.0 * res_weld.fill_fraction) << "%\n";

  REQUIRE(res_weld.num_weld_cells > 0);
  REQUIRE(res_weld.mass_conservation_rel_error < 1e-6);
}

TEST_CASE("Speedup #2 V&V: QR-Filtered Anderson AA(m) & Cross-WLF SPD Tangent (n=0.28 BLM slit)",
          "[phase1][fvm][vv][speedup2][anderson][tangent]") {
  const Real L = 0.04;
  const Real W = 0.01;
  const Real H = 0.002;
  auto blm = make_thin_wall_blm_prism_mesh(3, 1, 8, 4, L, W, H, 1.25);

  // Strongly shear-thinning Cross-WLF resin (n = 0.28, matching ABS/BENCHMARK_REPORT.md §2).
  auto mat = make_generic_abs();
  mat.cross_wlf.n = 0.28;

  auto rel_l2 = [](const std::vector<Real>& a, const std::vector<Real>& b) {
    Real num = 0.0, den = 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
      const Real d = a[i] - b[i];
      num += d * d;
      den += a[i] * a[i];
    }
    return std::sqrt(num / den);
  };

  SECTION("Isothermal strongly shear-thinning Cross-WLF (n = 0.28): Picard vs AA(4) vs SPD Tangent") {
    const Real T_melt = 513.15;
    const Real G = 2.2e8;
    const Real dp = G * L;

    SteadySlitOptions opts;
    opts.max_outer_iters = 300;
    opts.tol = 1e-9;
    opts.T_init = T_melt;
    opts.p_init = 0.5 * dp;
    opts.solve_energy = false;

    // 1. Baseline under-relaxed Picard
    FillPackConfig cfg_picard;
    cfg_picard.alpha_u = 1.0;
    cfg_picard.alpha_p = 0.8;
    cfg_picard.alpha_eta = 0.6;
    cfg_picard.p_ambient = 0.0;
    cfg_picard.use_anderson_acceleration = false;
    cfg_picard.use_cross_wlf_tangent = false;
    cfg_picard.use_recycled_amg = false;
    cfg_picard.mom_rel_tol = 1e-11;
    FillPackSolver solver_picard(blm, mat, cfg_picard);
    configure_slit_bcs(solver_picard, dp, 0.0, T_melt);
    const auto res_picard = solver_picard.solve_steady_slit_flow(opts);
    REQUIRE(res_picard.converged);
    const auto ux_picard = solver_picard.state().host_ux();

    // 2. Pollock-Rebholz QR-Filtered Anderson AA(4) on Picard map
    FillPackConfig cfg_aa = cfg_picard;
    cfg_aa.use_anderson_acceleration = true;
    cfg_aa.anderson_depth = 4;
    cfg_aa.anderson_beta = 0.85;
    cfg_aa.use_cross_wlf_tangent = false;
    cfg_aa.use_recycled_amg = true;
    FillPackSolver solver_aa(blm, mat, cfg_aa);
    configure_slit_bcs(solver_aa, dp, 0.0, T_melt);
    const auto res_aa = solver_aa.solve_steady_slit_flow(opts);
    REQUIRE(res_aa.converged);
    const auto ux_aa = solver_aa.state().host_ux();

    // 3. Analytical SPD Cross-WLF Directional Tangent Newton + Recycled AMG (new default)
    FillPackConfig cfg_tan = cfg_picard;
    cfg_tan.use_anderson_acceleration = true;
    cfg_tan.use_cross_wlf_tangent = true;
    cfg_tan.use_recycled_amg = true;
    cfg_tan.alpha_p = 1.0;
    FillPackSolver solver_tan(blm, mat, cfg_tan);
    configure_slit_bcs(solver_tan, dp, 0.0, T_melt);
    const auto res_tan = solver_tan.solve_steady_slit_flow(opts);
    REQUIRE(res_tan.converged);
    const auto ux_tan = solver_tan.state().host_ux();

    const Real err_aa = rel_l2(ux_picard, ux_aa);
    const Real err_tan = rel_l2(ux_picard, ux_tan);
    const Real red_aa = static_cast<Real>(res_picard.steps_taken) / std::max(res_aa.steps_taken, 1);
    const Real red_tan =
        static_cast<Real>(res_picard.steps_taken) / std::max(res_tan.steps_taken, 1);

    std::cout << "[Speedup #2 Isothermal n=0.28] Picard=" << res_picard.steps_taken
              << " iters | AA(4)=" << res_aa.steps_taken << " iters (" << red_aa
              << "x, diff=" << err_aa << ") | SPD Tangent=" << res_tan.steps_taken
              << " iters (" << red_tan << "x, diff=" << err_tan << ")\n";

    REQUIRE(err_aa < 1e-6);
    REQUIRE(err_tan < 1e-6);
    REQUIRE(red_aa >= 3.0);
    REQUIRE(red_tan >= 2.0);
  }

  SECTION("Coupled non-isothermal Cross-WLF (n = 0.28) Brinkman: Picard vs Tangent+AA(4)") {
    const Real T_wall = 503.15;
    const Real G = 6.5e7;
    const Real dp = G * L;

    SteadySlitOptions opts;
    opts.max_outer_iters = 300;
    opts.tol = 1e-8;
    opts.T_init = T_wall;
    opts.p_init = 0.5 * dp;
    opts.solve_energy = true;
    opts.include_viscous_heating = true;
    opts.include_thermal_convection = false;

    FillPackConfig cfg_picard;
    cfg_picard.alpha_u = 1.0;
    cfg_picard.alpha_p = 0.8;
    cfg_picard.alpha_T = 0.6;
    cfg_picard.alpha_eta = 0.5;
    cfg_picard.p_ambient = 0.0;
    cfg_picard.use_anderson_acceleration = false;
    cfg_picard.use_cross_wlf_tangent = false;
    cfg_picard.use_recycled_amg = false;
    cfg_picard.mom_rel_tol = 1e-10;
    FillPackSolver solver_picard(blm, mat, cfg_picard);
    configure_slit_bcs(solver_picard, dp, 0.0, T_wall, false, T_wall);
    const auto res_picard = solver_picard.solve_steady_slit_flow(opts);
    REQUIRE(res_picard.converged);
    const auto ux_picard = solver_picard.state().host_ux();
    const auto T_picard = solver_picard.state().host_T();

    FillPackConfig cfg_accel = cfg_picard;
    cfg_accel.use_anderson_acceleration = true;
    cfg_accel.anderson_depth = 4;
    cfg_accel.anderson_beta = 0.85;
    cfg_accel.use_cross_wlf_tangent = true;
    cfg_accel.use_recycled_amg = true;
    FillPackSolver solver_accel(blm, mat, cfg_accel);
    configure_slit_bcs(solver_accel, dp, 0.0, T_wall, false, T_wall);
    const auto res_accel = solver_accel.solve_steady_slit_flow(opts);
    REQUIRE(res_accel.converged);
    const auto ux_accel = solver_accel.state().host_ux();
    const auto T_accel = solver_accel.state().host_T();

    const Real err_u = rel_l2(ux_picard, ux_accel);
    const Real err_T = rel_l2(T_picard, T_accel);
    const Real red =
        static_cast<Real>(res_picard.steps_taken) / std::max(res_accel.steps_taken, 1);

    std::cout << "[Speedup #2 Coupled Brinkman n=0.28] Picard=" << res_picard.steps_taken
              << " iters | Tangent+AA(4)=" << res_accel.steps_taken << " iters (" << red
              << "x, u_diff=" << err_u << ", T_diff=" << err_T << ")\n";

    REQUIRE(err_u < 1e-6);
    REQUIRE(err_T < 1e-6);
    REQUIRE(red >= 3.0);
  }
}

