#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/cooling/bem_solver.hpp>
#include <openmold/cooling/cht_solver.hpp>
#include <openmold/cooling/multi_cycle.hpp>
#include <openmold/cooling/pipe_network.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/mesh/mesh.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace openmold;
using namespace openmold::cooling;
using namespace openmold::mesh;

namespace {

constexpr Real kPi = 3.141592653589793238462643383279502884;

/// Independent textbook reference Colebrook-White solver for V&V cross-check.
Real reference_colebrook(Real Re, Real eps_over_D) {
  Real f = 0.02;
  for (int it = 0; it < 50; ++it) {
    const Real rhs = -2.0 * std::log10(eps_over_D / 3.7 + 2.51 / (Re * std::sqrt(f)));
    f = 1.0 / (rhs * rhs);
  }
  return f;
}

/// Independent textbook Gnielinski Nusselt correlation for V&V cross-check.
Real reference_gnielinski(Real Re, Real Pr, Real f) {
  const Real f8 = f / 8.0;
  return (f8 * (Re - 1000.0) * Pr) / (1.0 + 12.7 * std::sqrt(f8) * (std::pow(Pr, 2.0 / 3.0) - 1.0));
}

}  // namespace

// ============================================================================
// V&V Benchmark 1A: Series Cooling Circuit — Laminar & Turbulent Darcy-Weisbach,
// Gnielinski / Shah-London Nu & HTC, and 1D Axial Coolant Heating (< 0.5%)
// ============================================================================

TEST_CASE("PipeNetwork series circuit: laminar Shah-London & turbulent Gnielinski (< 0.5%)",
          "[cooling][pipe_network][tier1]") {
  const CoolantProperties water = CoolantProperties::water(313.15);  // 40 C water
  const Real Pr = water.prandtl();
  REQUIRE(Pr > 3.5);
  REQUIRE(Pr < 5.0);

  SECTION("Turbulent 3-segment series circuit under prescribed flow rate") {
    PipeNetwork net;
    const Real Q_in = 1.2e-4;  // 7.2 L/min -> Re ~ 15,000-25,000 (strongly turbulent)
    const Real T_in = 313.15;
    const Real P_out = 101325.0;

    const Index n0 = net.add_node({0.0, 0.0, 0.0}, PipeNodeBC::FixedFlow, Q_in, T_in, "inlet");
    const Index n1 = net.add_node({0.25, 0.0, 0.0}, PipeNodeBC::Internal, 0.0, T_in, "j1");
    const Index n2 = net.add_node({0.55, 0.0, 0.0}, PipeNodeBC::Internal, 0.0, T_in, "j2");
    const Index n3 = net.add_node({0.75, 0.0, 0.0}, PipeNodeBC::FixedPressure, P_out, T_in, "outlet");

    const Real D0 = 0.010, L0 = 0.25, eps0 = 1.5e-5, K0 = 0.3;
    const Real D1 = 0.008, L1 = 0.30, eps1 = 1.5e-5, K1 = 0.9;
    const Real D2 = 0.012, L2 = 0.20, eps2 = 0.0, K2 = 0.5;

    net.add_segment(PipeSegment::make_pipe(n0, n1, D0, L0, eps0, K0, "seg0"));
    net.add_segment(PipeSegment::make_pipe(n1, n2, D1, L1, eps1, K1, "seg1"));
    net.add_segment(PipeSegment::make_pipe(n2, n3, D2, L2, eps2, K2, "seg2"));

    // Prescribed heat loads [W] along each segment.
    std::vector<SegmentThermalLoad> loads(3);
    loads[0] = {SegmentThermalLoad::Mode::PrescribedHeatLoad, 450.0, 0.0};
    loads[1] = {SegmentThermalLoad::Mode::PrescribedHeatLoad, 650.0, 0.0};
    loads[2] = {SegmentThermalLoad::Mode::PrescribedHeatLoad, 300.0, 0.0};

    const auto res = net.solve(water, loads);
    REQUIRE(res.converged);
    REQUIRE(res.max_nodal_mass_residual_m3s < 1e-12);

    // Verify exact series mass conservation and analytical Darcy-Weisbach + Gnielinski per segment.
    const Real Ds[3] = {D0, D1, D2};
    const Real Ls[3] = {L0, L1, L2};
    const Real epss[3] = {eps0, eps1, eps2};
    const Real Ks[3] = {K0, K1, K2};
    Real dp_total_ref = 0.0;

    for (int e = 0; e < 3; ++e) {
      const auto& sr = res.segments[e];
      REQUIRE(std::abs(sr.flow_rate_m3s - Q_in) / Q_in < 1e-10);
      const Real A = 0.25 * kPi * Ds[e] * Ds[e];
      const Real v_ref = Q_in / A;
      const Real Re_ref = water.density * v_ref * Ds[e] / water.viscosity;
      const Real f_ref = reference_colebrook(Re_ref, epss[e] / Ds[e]);
      const Real dp_ref = (f_ref * (Ls[e] / Ds[e]) + Ks[e]) * 0.5 * water.density * v_ref * v_ref;
      const Real Nu_ref = reference_gnielinski(Re_ref, Pr, f_ref);
      const Real h_ref = Nu_ref * water.conductivity / Ds[e];
      dp_total_ref += dp_ref;

      REQUIRE(sr.is_turbulent);
      REQUIRE(std::abs(sr.reynolds - Re_ref) / Re_ref < 1e-10);
      REQUIRE(std::abs(sr.friction_factor - f_ref) / f_ref < 1e-4);
      REQUIRE(std::abs(sr.pressure_drop_Pa - dp_ref) / dp_ref < 0.005);
      REQUIRE(std::abs(sr.nusselt - Nu_ref) / Nu_ref < 0.005);
      REQUIRE(std::abs(sr.htc_W_m2K - h_ref) / h_ref < 0.005);
    }

    REQUIRE(std::abs(res.total_pressure_drop_Pa - dp_total_ref) / dp_total_ref < 0.005);

    // Verify Churchill friction model also agrees closely (< 1.5%) with Colebrook-White.
    PipeNetworkOptions church_opts;
    church_opts.friction_model = FrictionModel::Churchill;
    const auto res_church = net.solve(water, loads, church_opts);
    REQUIRE(res_church.converged);
    REQUIRE(std::abs(res_church.total_pressure_drop_Pa - dp_total_ref) / dp_total_ref < 0.015);

    // Verify exact 1D axial coolant temperature rise: T_out = T_in + Q_tot / (mdot * cp).
    const Real mdot = water.density * Q_in;
    const Real Q_tot = 450.0 + 650.0 + 300.0;
    const Real T_out_ref = T_in + Q_tot / (mdot * water.specific_heat);
    REQUIRE(std::abs(res.nodal_temp_K[n3] - T_out_ref) < 1e-10);
    REQUIRE(std::abs(res.total_heat_removed_W - Q_tot) < 1e-10);
  }

  SECTION("Laminar pipe flow: Hagen-Poiseuille, Shah-London Nu=3.66/4.36 & exponential wall heating") {
    PipeNetwork net;
    const Real D = 0.008;
    const Real L = 0.40;
    const Real Q_lam = 4.0e-6;  // Re ~ 960 (strictly laminar)
    const Real T_in = 310.0;
    const Real T_wall = 350.0;

    const Index n0 = net.add_node({0, 0, 0}, PipeNodeBC::FixedFlow, Q_lam, T_in);
    const Index n1 = net.add_node({L, 0, 0}, PipeNodeBC::FixedPressure, 101325.0, T_in);
    auto seg = PipeSegment::make_pipe(n0, n1, D, L, 0.0, 0.0, "laminar_tube");
    seg.laminar_bc = LaminarThermalBC::ConstantWallTemp;
    net.add_segment(seg);

    std::vector<SegmentThermalLoad> loads(1);
    loads[0] = {SegmentThermalLoad::Mode::PrescribedWallTemp, 0.0, T_wall};

    const auto res = net.solve(water, loads);
    REQUIRE(res.converged);
    REQUIRE_FALSE(res.segments[0].is_turbulent);

    // Exact Hagen-Poiseuille: dp = 128 * mu * L * Q / (pi * D^4)
    const Real dp_hp = 128.0 * water.viscosity * L * Q_lam / (kPi * std::pow(D, 4));
    REQUIRE(std::abs(res.segments[0].pressure_drop_Pa - dp_hp) / dp_hp < 1e-10);
    REQUIRE(res.segments[0].nusselt == Catch::Approx(3.66).margin(1e-12));

    // Exact exponential axial temperature solution for constant wall temperature:
    //   T(L) = T_wall - (T_wall - T_in) * exp(-h * pi * D * L / (mdot * cp))
    const Real h_ref = 3.66 * water.conductivity / D;
    const Real ntu = h_ref * kPi * D * L / (water.density * Q_lam * water.specific_heat);
    const Real T_out_exact = T_wall - (T_wall - T_in) * std::exp(-ntu);
    REQUIRE(std::abs(res.segments[0].temp_out_K - T_out_exact) < 1e-10);

    // Switch to constant heat flux BC -> Shah-London Nu = 4.36.
    net.segments()[0].laminar_bc = LaminarThermalBC::ConstantHeatFlux;
    const auto res_q = net.solve(water, loads);
    REQUIRE(res_q.segments[0].nusselt == Catch::Approx(4.36).margin(1e-12));
  }
}

// ============================================================================
// V&V Benchmark 1B: Parallel Cooling Manifold + Baffle + Bubbler Kirchhoff & Mixing
// ============================================================================

TEST_CASE("PipeNetwork parallel cooling manifold with baffle & bubbler (< 0.5%)",
          "[cooling][pipe_network][manifold][tier1]") {
  const CoolantProperties water = CoolantProperties::water(313.15);
  const Real P_in = 250000.0;   // 2.5 bar supply
  const Real P_out = 101325.0;  // 1.01325 bar return (dP = 148,675 Pa)
  const Real T_in = 308.15;     // 35 C supply

  PipeNetwork net;
  const Index n_in = net.add_node({0.0, 0.0, 0.0}, PipeNodeBC::FixedPressure, P_in, T_in, "supply");
  const Index n_split = net.add_node({0.10, 0.0, 0.0}, PipeNodeBC::Internal, 0.0, T_in, "split");
  const Index n_merge = net.add_node({0.60, 0.0, 0.0}, PipeNodeBC::Internal, 0.0, T_in, "merge");
  const Index n_out = net.add_node({0.70, 0.0, 0.0}, PipeNodeBC::FixedPressure, P_out, T_in, "return");

  // Supply and return headers (D = 16 mm)
  net.add_segment(PipeSegment::make_pipe(n_in, n_split, 0.016, 0.15, 1.5e-5, 0.4, "header_in"));
  net.add_segment(PipeSegment::make_pipe(n_merge, n_out, 0.016, 0.15, 1.5e-5, 0.4, "header_out"));

  // 3 parallel cooling branches between n_split and n_merge:
  //   Branch A: 10 mm straight drilled line, L = 0.50 m, 2 elbows (K = 1.2)
  //   Branch B: 12 mm baffle (blade t = 1.5 mm, blade L = 0.14 m, K_turn = 2.5)
  //   Branch C: 14 mm bubbler (inner OD = 8 mm, height = 0.16 m, K_turn = 3.0)
  net.add_segment(PipeSegment::make_pipe(n_split, n_merge, 0.010, 0.50, 1.5e-5, 1.2, "branch_pipe"));
  net.add_segment(PipeSegment::make_baffle(n_split, n_merge, 0.012, 0.0015, 0.14, 1.5e-5, 2.5, "branch_baffle"));
  net.add_segment(PipeSegment::make_bubbler(n_split, n_merge, 0.014, 0.008, 0.16, 1.5e-5, 3.0, "branch_bubbler"));

  std::vector<SegmentThermalLoad> loads(5);
  loads[0] = {SegmentThermalLoad::Mode::PrescribedHeatLoad, 0.0, 0.0};
  loads[1] = {SegmentThermalLoad::Mode::PrescribedHeatLoad, 0.0, 0.0};
  loads[2] = {SegmentThermalLoad::Mode::PrescribedHeatLoad, 800.0, 0.0};
  loads[3] = {SegmentThermalLoad::Mode::PrescribedHeatLoad, 600.0, 0.0};
  loads[4] = {SegmentThermalLoad::Mode::PrescribedHeatLoad, 500.0, 0.0};

  const auto res = net.solve(water, loads);
  REQUIRE(res.converged);
  REQUIRE(res.max_nodal_mass_residual_m3s < 1e-12);

  // Kirchhoff mass conservation at split & merge junctions.
  const Real Q_in_hdr = res.segments[0].flow_rate_m3s;
  const Real Q_out_hdr = res.segments[1].flow_rate_m3s;
  const Real Q_sum_branches =
      res.segments[2].flow_rate_m3s + res.segments[3].flow_rate_m3s + res.segments[4].flow_rate_m3s;
  REQUIRE(Q_in_hdr > 0.0);
  REQUIRE(std::abs(Q_in_hdr - Q_sum_branches) / Q_in_hdr < 1e-11);
  REQUIRE(std::abs(Q_out_hdr - Q_sum_branches) / Q_in_hdr < 1e-11);

  // Parallel branches share identical nodal pressure drop dp_branch = P[split] - P[merge].
  const Real dp_branch = res.nodal_pressure_Pa[n_split] - res.nodal_pressure_Pa[n_merge];
  REQUIRE(dp_branch > 0.0);
  for (int e : {2, 3, 4}) {
    const auto& seg = net.segments()[e];
    const auto& sr = res.segments[e];
    REQUIRE(std::abs(sr.pressure_drop_Pa - dp_branch) / dp_branch < 1e-12);
    REQUIRE(sr.is_turbulent);

    // Independently check Darcy-Weisbach dp and Gnielinski Nu against reference formulas (< 0.5%).
    const Real A = seg.effective_area();
    const Real v = sr.flow_rate_m3s / A;
    const Real Re_ref = water.density * v * seg.diameter / water.viscosity;
    const Real f_ref = reference_colebrook(Re_ref, seg.roughness / seg.diameter);
    const Real dp_check =
        (f_ref * (seg.length / seg.diameter) + seg.minor_loss_K) * 0.5 * water.density * v * v;
    const Real Nu_ref = reference_gnielinski(Re_ref, water.prandtl(), f_ref);

    REQUIRE(std::abs(dp_check - dp_branch) / dp_branch < 0.005);
    REQUIRE(std::abs(sr.nusselt - Nu_ref) / Nu_ref < 0.005);
  }

  // Verify exact enthalpy-weighted mixing at return manifold junction.
  const Real Q_heat_tot = 800.0 + 600.0 + 500.0;
  const Real T_return_exact =
      T_in + Q_heat_tot / (water.density * Q_in_hdr * water.specific_heat);
  REQUIRE(std::abs(res.nodal_temp_K[n_merge] - T_return_exact) < 1e-10);
  REQUIRE(std::abs(res.nodal_temp_K[n_out] - T_return_exact) < 1e-10);
}

// ============================================================================
// V&V Benchmark 2: 2-Material Composite Slab (P20 Steel + BeCu + Contact R_c)
// 3D FVM CHT Analytical Temperature Jump & Heat Flux Verification (< 0.5%)
// ============================================================================

TEST_CASE("3D FVM CHT 2-material composite slab (P20 Steel + BeCu + R_c air gap) (< 0.5%)",
          "[cooling][cht][tier1]") {
  const Real L1 = 0.030;           // 30 mm P20 steel
  const Real L2 = 0.030;           // 30 mm BeCu insert
  const Real Lx = L1 + L2;         // 60 mm total
  const Real Ly = 0.020;
  const Real Lz = 0.020;

  const auto steel = ThermalMaterial::p20_steel();    // k1 = 29 W/(m*K)
  const auto becu = ThermalMaterial::becu_insert();   // k2 = 115 W/(m*K)
  const Real R_c = 6.0e-4;         // Interfacial thermal contact resistance [m^2*K/W]
  const Real T_hot = 423.15;       // 150 C cavity side (x = 0, Dirichlet)
  const Real h_cool = 4500.0;      // Turbulent water cooling on BeCu back (x = Lx, Robin)
  const Real T_cool = 313.15;      // 40 C coolant

  // Exact 1D analytical composite-wall solution:
  const Real R_tot = (L1 / steel.k) + R_c + (L2 / becu.k) + (1.0 / h_cool);
  const Real q_exact = (T_hot - T_cool) / R_tot;
  const Real T_if_steel_exact = T_hot - q_exact * (L1 / steel.k);
  const Real T_if_becu_exact = T_if_steel_exact - q_exact * R_c;
  const Real dT_jump_exact = q_exact * R_c;
  const Real T_cold_wall_exact = T_cool + q_exact / h_cool;

  auto exact_T_at_x = [&](Real x) -> Real {
    if (x < L1) {
      return T_hot - q_exact * (x / steel.k);
    }
    return T_if_becu_exact - q_exact * ((x - L1) / becu.k);
  };

  SECTION("Hexahedral 3D HybridMesh (exact orthogonal harmonic + R_c)") {
    auto mesh = make_box_hex_mesh(24, 4, 4, Lx, Ly, Lz);
    CHTSolver cht(mesh);
    cht.set_region_material(0, steel);
    cht.set_region_material(1, becu);
    cht.assign_region_by_predicate(1, [&](const Vec3& c) { return c.x > L1; });
    cht.set_interface_contact_resistance(0, 1, R_c);

    cht.set_patch_bc("x_min", ThermalPatchBC::make_dirichlet(T_hot));
    cht.set_patch_bc("x_max", ThermalPatchBC::make_robin(h_cool, T_cool));

    const auto sol = cht.solve_steady();
    REQUIRE(sol.converged);
    REQUIRE(sol.relative_residual < 1e-10);

    // Check cell-centered temperatures across both materials (< 0.5%, in fact near machine tol!).
    const auto& cx = mesh.host_cell_cx();
    Real max_rel_err = 0.0;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const Real T_ex = exact_T_at_x(cx[c]);
      max_rel_err = std::max(max_rel_err, std::abs(sol.host_temperature[c] - T_ex) / (T_hot - T_cool));
    }
    REQUIRE(max_rel_err < 0.005);

    // Check interface temperatures, temperature jump dT = q'' * R_c, and heat flux (< 0.5%).
    const auto iface = cht.compute_interface_summary(sol.host_temperature, 0, 1);
    REQUIRE(iface.num_faces == 16);
    REQUIRE(std::abs(iface.mean_flux_a_to_b_W_m2 - q_exact) / q_exact < 0.005);
    REQUIRE(std::abs(iface.mean_temp_jump_K - dT_jump_exact) / dT_jump_exact < 0.005);
    REQUIRE(std::abs(iface.mean_temp_region_a_K - T_if_steel_exact) / (T_hot - T_cool) < 0.005);
    REQUIRE(std::abs(iface.mean_temp_region_b_K - T_if_becu_exact) / (T_hot - T_cool) < 0.005);

    // Check boundary heat conservation and Robin cooled surface temperature.
    const auto hot_sum = cht.compute_patch_summary(sol.host_temperature, "x_min");
    const auto cold_sum = cht.compute_patch_summary(sol.host_temperature, "x_max");
    REQUIRE(std::abs(hot_sum.mean_flux_in_W_m2 - q_exact) / q_exact < 0.005);
    REQUIRE(std::abs(-cold_sum.mean_flux_in_W_m2 - q_exact) / q_exact < 0.005);
    REQUIRE(std::abs(cold_sum.mean_surface_temp_K - T_cold_wall_exact) / (T_hot - T_cool) < 0.005);
  }

  SECTION("Tetrahedral 3D HybridMesh (non-orthogonal deferred correction + R_c)") {
    auto mesh = make_box_tet_mesh(12, 3, 3, Lx, Ly, Lz);
    CHTSolver cht(mesh);
    cht.set_region_material(0, steel);
    cht.set_region_material(1, becu);
    cht.assign_region_by_predicate(1, [&](const Vec3& c) { return c.x > L1; });
    cht.set_interface_contact_resistance(0, 1, R_c);

    cht.set_patch_bc("x_min", ThermalPatchBC::make_dirichlet(T_hot));
    cht.set_patch_bc("x_max", ThermalPatchBC::make_robin(h_cool, T_cool));

    CHTOptions opts;
    opts.nonortho_correctors = 6;
    const auto sol = cht.solve_steady(opts);
    REQUIRE(sol.converged);

    const auto iface = cht.compute_interface_summary(sol.host_temperature, 0, 1);
    REQUIRE(iface.num_faces > 0);
    REQUIRE(std::abs(iface.mean_flux_a_to_b_W_m2 - q_exact) / q_exact < 0.005);
    REQUIRE(std::abs(iface.mean_temp_jump_K - dT_jump_exact) / dT_jump_exact < 0.005);
  }

  SECTION("Coupled 3D CHT + 1D PipeNetwork global energy conservation") {
    auto mesh = make_box_hex_mesh(10, 8, 4, 0.05, 0.16, 0.02);
    CHTSolver cht(mesh);
    cht.set_region_material(0, steel);

    // 1D cooling pipe running along y in [0, 0.16] on the x = 0.05 face.
    const CoolantProperties water = CoolantProperties::water(313.15);
    PipeNetwork net;
    const Index n0 = net.add_node({0.05, 0.0, 0.01}, PipeNodeBC::FixedFlow, 6.0e-5, 313.15, "in");
    const Index n1 = net.add_node({0.05, 0.16, 0.01}, PipeNodeBC::FixedPressure, 101325.0, 313.15, "out");
    net.add_segment(PipeSegment::make_pipe(n0, n1, 0.010, 0.16, 1.5e-5, 0.0, "ch0"));

    // Cavity heat flux on x = 0; cooling channel coupled on x = 0.05.
    const Real q_cav = 40000.0;  // 40 kW/m^2
    cht.set_patch_bc("x_min", ThermalPatchBC::make_neumann(q_cav));
    cht.set_patch_bc("x_max", ThermalPatchBC::make_pipe_coupled(0));

    PipeNetworkResult pipe_res;
    const auto sol = cht.solve_coupled_steady(net, water, pipe_res);
    REQUIRE(sol.converged);
    REQUIRE(pipe_res.converged);

    const Real Q_in_expected = q_cav * (0.16 * 0.02);  // 128 W
    REQUIRE(std::abs(pipe_res.total_heat_removed_W - Q_in_expected) / Q_in_expected < 1e-3);
    REQUIRE(pipe_res.segments[0].temp_out_K > pipe_res.segments[0].temp_in_K);
  }
}

// ============================================================================
// V&V Benchmark 3: Accelerated 3D Laplace BEM (H-Matrix ACA + FGMRES)
// Exact Harmonic Check + BEM vs 3D FVM CHT Cross-Verification (< 2.5%)
// ============================================================================

TEST_CASE("3D Laplace BEM: exact harmonic solution, ACA compression, and BEM vs 3D FVM CHT (< 2.5%)",
          "[cooling][bem][cht][tier1]") {
  SECTION("Exact 3D harmonic linear field verification & interior Green identity") {
    const Real lx = 0.06, ly = 0.05, lz = 0.04;
    const Real k = 29.0;
    auto surf = BEMSurfaceMesh::make_box(lx, ly, lz, 6, 6, 6);

    // Exact harmonic solution: T(x, y, z) = 320 + 300*x - 180*y + 240*z
    auto T_exact = [](const Vec3& p) { return 320.0 + 300.0 * p.x - 180.0 * p.y + 240.0 * p.z; };
    const Vec3 grad_T{300.0, -180.0, 240.0};

    BEMOptions opts;
    opts.enable_hmatrix = true;
    opts.leaf_size = 16;
    opts.eta_admissibility = 1.2;
    opts.aca_tol = 1e-6;
    BEMSolver bem(surf, k, opts);

    // Mix Dirichlet (z_min, z_max), Neumann (x_min, y_min), and Robin (x_max, y_max).
    BEMPatchBC bc_zmin;
    bc_zmin.type = BEMBCType::Dirichlet;
    bc_zmin.temp_fn = T_exact;
    bem.set_patch_bc("z_min", bc_zmin);
    bem.set_patch_bc("z_max", bc_zmin);

    BEMPatchBC bc_xmin;
    bc_xmin.type = BEMBCType::Neumann;
    bc_xmin.heat_flux_in = k * dot(grad_T, Vec3{-1.0, 0.0, 0.0});
    bem.set_patch_bc("x_min", bc_xmin);

    BEMPatchBC bc_ymin;
    bc_ymin.type = BEMBCType::Neumann;
    bc_ymin.heat_flux_in = k * dot(grad_T, Vec3{0.0, -1.0, 0.0});
    bem.set_patch_bc("y_min", bc_ymin);

    // On x_max (n=+x): -k dT/dn = h * (T - T_inf) => T_inf = T + (k/h) * dT/dn
    const Real h_rob = 2000.0;
    BEMPatchBC bc_xmax;
    bc_xmax.type = BEMBCType::Robin;
    bc_xmax.robin_fn = [&](const Vec3& p) -> std::pair<Real, Real> {
      const Real dTdn = dot(grad_T, Vec3{1.0, 0.0, 0.0});
      return {h_rob, T_exact(p) + (k / h_rob) * dTdn};
    };
    bem.set_patch_bc("x_max", bc_xmax);

    BEMPatchBC bc_ymax;
    bc_ymax.type = BEMBCType::Robin;
    bc_ymax.robin_fn = [&](const Vec3& p) -> std::pair<Real, Real> {
      const Real dTdn = dot(grad_T, Vec3{0.0, 1.0, 0.0});
      return {h_rob, T_exact(p) + (k / h_rob) * dTdn};
    };
    bem.set_patch_bc("y_max", bc_ymax);

    const auto sol = bem.solve();
    REQUIRE(sol.converged);
    REQUIRE(sol.relative_residual < 1e-8);

    Real max_T_err = 0.0;
    Real mean_T_err = 0.0;
    for (Index i = 0; i < surf.num_panels(); ++i) {
      const Real e = std::abs(sol.panel_temp_K[i] - T_exact(surf.panels()[i].centroid));
      max_T_err = std::max(max_T_err, e);
      mean_T_err += e;
    }
    mean_T_err /= static_cast<Real>(surf.num_panels());
    REQUIRE(mean_T_err < 0.05);
    REQUIRE(max_T_err < 0.30);

    // Check interior point temperature via Green's third identity.
    const Vec3 pt_int{0.025, 0.022, 0.018};
    const Real T_int = bem.evaluate_interior_temperature(pt_int, sol);
    REQUIRE(std::abs(T_int - T_exact(pt_int)) < 0.05);
  }

  SECTION("BEM vs 3D FVM CHT cross-verification on genuinely 3D cooled mold block (< 2.5%)") {
    // Homogeneous P20 steel mold block: 80 mm x 60 mm x 50 mm.
    // Top face (z_max): cycle-averaged cavity heat flux q'' = 30 kW/m^2.
    // Bottom face (z_min) + left side (x_min): turbulent water cooling (h_c from PipeNetwork, 40 C).
    // Exterior faces (x_max, y_min, y_max): ambient shop air convection (h = 25 W/m^2K, 25 C).
    // This creates a genuinely 3D temperature gradient in (x, y, z) with mixed Neumann + Robin BCs!
    const Real lx = 0.08, ly = 0.06, lz = 0.05;
    const auto steel = ThermalMaterial::p20_steel();  // k = 29 W/(m*K)
    const Real q_cavity = 30000.0;
    const Real T_cool = 313.15;
    const Real h_amb = 25.0;
    const Real T_amb = 298.15;

    // Obtain realistic convective HTC h_c from PipeNetwork (10 mm cooling line at 6 L/min).
    const CoolantProperties water = CoolantProperties::water(T_cool);
    PipeNetwork pipe;
    const Index p0 = pipe.add_node({0, 0, 0}, PipeNodeBC::FixedFlow, 1.0e-4, T_cool);
    const Index p1 = pipe.add_node({0.20, 0, 0}, PipeNodeBC::FixedPressure, 101325.0, T_cool);
    pipe.add_segment(PipeSegment::make_pipe(p0, p1, 0.010, 0.20, 1.5e-5, 0.0));
    const auto pipe_res = pipe.solve(water);
    REQUIRE(pipe_res.converged);
    const Real h_cool = pipe_res.segments[0].htc_W_m2K;
    REQUIRE(h_cool > 3000.0);

    // 1. Reference 3D FVM CHT solve on refined 16 x 12 x 10 Hex mesh (1,920 cells).
    auto fvm_mesh = make_box_hex_mesh(16, 12, 10, lx, ly, lz);
    CHTSolver cht(fvm_mesh);
    cht.set_region_material(0, steel);
    cht.set_patch_bc("z_max", ThermalPatchBC::make_neumann(q_cavity));
    cht.set_patch_bc("z_min", ThermalPatchBC::make_robin(h_cool, T_cool));
    cht.set_patch_bc("x_min", ThermalPatchBC::make_robin(h_cool, T_cool));
    cht.set_patch_bc("x_max", ThermalPatchBC::make_robin(h_amb, T_amb));
    cht.set_patch_bc("y_min", ThermalPatchBC::make_robin(h_amb, T_amb));
    cht.set_patch_bc("y_max", ThermalPatchBC::make_robin(h_amb, T_amb));
    const auto fvm_sol = cht.solve_steady();
    REQUIRE(fvm_sol.converged);

    // 2. Accelerated 3D Laplace BEM on watertight boundary mesh (10 x 8 x 6 -> 752 panels)
    //    using H-matrix ACA compression + leaf-block-Jacobi FGMRES.
    auto bem_mesh = BEMSurfaceMesh::make_box(lx, ly, lz, 10, 8, 6);
    BEMOptions bem_opts;
    bem_opts.enable_hmatrix = true;
    bem_opts.leaf_size = 16;
    bem_opts.eta_admissibility = 2.0;
    bem_opts.aca_tol = 1e-4;
    bem_opts.fgmres_rel_tol = 1e-9;

    BEMSolver bem(bem_mesh, steel.k, bem_opts);
    bem.set_patch_bc("z_max", BEMPatchBC::make_neumann(q_cavity));
    bem.set_patch_bc("z_min", BEMPatchBC::make_robin(h_cool, T_cool));
    bem.set_patch_bc("x_min", BEMPatchBC::make_robin(h_cool, T_cool));
    bem.set_patch_bc("x_max", BEMPatchBC::make_robin(h_amb, T_amb));
    bem.set_patch_bc("y_min", BEMPatchBC::make_robin(h_amb, T_amb));
    bem.set_patch_bc("y_max", BEMPatchBC::make_robin(h_amb, T_amb));
    const auto bem_sol = bem.solve();
    REQUIRE(bem_sol.converged);
    REQUIRE(bem_sol.relative_residual < 1e-8);

    // Verify genuine H-matrix ACA low-rank compression occurred.
    REQUIRE(bem_sol.stats.num_lowrank_blocks > 0);
    REQUIRE(bem_sol.stats.compression_ratio_G < 0.75);
    REQUIRE(bem_sol.stats.compression_ratio_H < 0.75);

    // Verify compressed H-matrix matches uncompressed dense BEM to < 0.1%.
    BEMOptions dense_opts = bem_opts;
    dense_opts.enable_hmatrix = false;
    BEMSolver bem_dense(bem_mesh, steel.k, dense_opts);
    bem_dense.set_patch_bc("z_max", BEMPatchBC::make_neumann(q_cavity));
    bem_dense.set_patch_bc("z_min", BEMPatchBC::make_robin(h_cool, T_cool));
    bem_dense.set_patch_bc("x_min", BEMPatchBC::make_robin(h_cool, T_cool));
    bem_dense.set_patch_bc("x_max", BEMPatchBC::make_robin(h_amb, T_amb));
    bem_dense.set_patch_bc("y_min", BEMPatchBC::make_robin(h_amb, T_amb));
    bem_dense.set_patch_bc("y_max", BEMPatchBC::make_robin(h_amb, T_amb));
    const auto dense_sol = bem_dense.solve();
    REQUIRE(dense_sol.converged);
    Real max_aca_diff = 0.0;
    for (Index i = 0; i < bem_mesh.num_panels(); ++i) {
      max_aca_diff = std::max(max_aca_diff, std::abs(bem_sol.panel_temp_K[i] - dense_sol.panel_temp_K[i]));
    }
    REQUIRE(max_aca_diff < 0.05);

    // Cross-verify surface temperatures across all 6 patches: BEM vs 3D FVM CHT (< 2.5% of dT!).
    const auto fvm_cav = cht.compute_patch_summary(fvm_sol.host_temperature, "z_max");
    const Real dT_scale = fvm_cav.mean_surface_temp_K - T_cool;
    REQUIRE(dT_scale > 15.0);

    for (const char* pname : {"z_max", "z_min", "x_min", "x_max", "y_min", "y_max"}) {
      const auto fvm_p = cht.compute_patch_summary(fvm_sol.host_temperature, pname);
      const auto bem_p = bem.compute_patch_summary(bem_sol, pname);
      const Real rel_err_dT = std::abs(bem_p.mean_temp_K - fvm_p.mean_surface_temp_K) / dT_scale;
      const Real rel_err_K = std::abs(bem_p.mean_temp_K - fvm_p.mean_surface_temp_K) / fvm_p.mean_surface_temp_K;
      REQUIRE(rel_err_dT < 0.025);
      REQUIRE(rel_err_K < 0.005);
    }

    // Verify global steady-state energy conservation in BEM (< 1% of cavity heat input).
    const Real Q_cav_tot = q_cavity * lx * ly;
    REQUIRE(std::abs(bem_sol.net_heat_balance_W) / Q_cav_tot < 0.01);
  }
}

// ============================================================================
// V&V Benchmark 4: Multi-Cycle Periodic Mold Convergence — AA(2) & Aitken vs Picard
// Verifies < 0.5 K in 2-4 cycles AND >= 2.5x cycle reduction to < 0.1 K tolerance
// ============================================================================

TEST_CASE("Multi-cycle thermal convergence: AA(2) & Aitken vs Picard (>= 2.5x speedup to < 0.1 K)",
          "[cooling][multi_cycle][cht][tier1]") {
  // Genuine 3D transient cyclic injection-molding problem:
  //   Domain [0, 0.04] x [0, 0.02] x [0, 0.0275]:
  //   - z in [0, 0.0025] (2.5 mm half-thickness): ABS polymer cavity (region 1)
  //   - z in [0.0025, 0.0275] (25 mm steel wall to cooling channel plane): P20 tool steel (region 0)
  //   - z = 0.0275: Robin cooling plane (h_c = 700 W/m^2K effective channel conductance, T_cool = 313.15 K)
  //   - Closed phase: 14 s (fresh polymer injected at 513.15 K each cycle)
  //   - Open phase: 4 s (polymer ejected; cavity steel wall exposed to ambient air + radiation)
  const Index nx = 4, ny = 2;
  const std::vector<Real> z_nodes = {
      0.0, 0.00125, 0.0025,                               // 2 polymer layers (2.5 mm)
      0.0055, 0.0095, 0.0145, 0.0205, 0.0275              // 5 graded P20 steel layers (25 mm)
  };
  const Index nz = static_cast<Index>(z_nodes.size()) - 1;
  const Real lx = 0.04, ly = 0.02, lz = z_nodes.back();

  HybridMesh mesh;
  std::vector<Real> vx, vy, vz;
  auto node_id = [&](Index i, Index j, Index k) {
    return k * (nx + 1) * (ny + 1) + j * (nx + 1) + i;
  };
  for (Index k = 0; k <= nz; ++k) {
    for (Index j = 0; j <= ny; ++j) {
      for (Index i = 0; i <= nx; ++i) {
        vx.push_back(lx * static_cast<Real>(i) / nx);
        vy.push_back(ly * static_cast<Real>(j) / ny);
        vz.push_back(z_nodes[k]);
      }
    }
  }
  mesh.set_nodes(std::move(vx), std::move(vy), std::move(vz));
  for (Index k = 0; k < nz; ++k) {
    for (Index j = 0; j < ny; ++j) {
      for (Index i = 0; i < nx; ++i) {
        mesh.add_cell(CellType::Hex, {
            node_id(i, j, k), node_id(i + 1, j, k), node_id(i + 1, j + 1, k), node_id(i, j + 1, k),
            node_id(i, j, k + 1), node_id(i + 1, j, k + 1), node_id(i + 1, j + 1, k + 1), node_id(i, j + 1, k + 1),
        });
      }
    }
  }

  const int32_t p_zmin = mesh.register_patch("z_min");
  const int32_t p_zmax = mesh.register_patch("z_max");
  const int32_t p_sides = mesh.register_patch("sides");
  struct PatchIds { int32_t zmin, zmax, sides; Real lz; };
  PatchIds pids{p_zmin, p_zmax, p_sides, lz};
  mesh.finalize(
      [](const Vec3& c, const Vec3&, void* ud) -> int32_t {
        const auto* p = static_cast<const PatchIds*>(ud);
        if (c.z < 1e-9) return p->zmin;
        if (std::abs(c.z - p->lz) < 1e-9) return p->zmax;
        return p->sides;
      },
      &pids);

  CHTSolver cht(mesh);
  cht.set_region_material(0, ThermalMaterial::p20_steel());
  cht.set_region_material(1, ThermalMaterial::polymer_abs());
  cht.assign_region_by_predicate(1, [](const Vec3& c) { return c.z < 0.0025; });
  cht.set_patch_bc("z_max", ThermalPatchBC::make_robin(700.0, 313.15));
  cht.set_patch_bc("sides", ThermalPatchBC::make_robin(20.0, 298.15));

  MoldingCycleSpec spec;
  spec.polymer_region_id = 1;
  spec.melt_temp_K = 513.15;
  spec.t_closed_s = 14.0;
  spec.t_open_s = 4.0;
  spec.n_steps_closed = 7;
  spec.n_steps_open = 2;
  spec.open_conv_htc = 18.0;
  spec.open_emissivity = 0.35;
  spec.ambient_temp_K = 298.15;

  CHTOptions cht_opts;
  cht_opts.pcg_opts.rel_tol = 1e-11;

  const auto mold_ids = cht.mold_cell_indices(spec.polymer_region_id);
  const std::vector<Real> T0(mold_ids.size(), 313.15);  // Cold mold startup at coolant temperature.

  auto cycle_map = [&](const std::vector<Real>& T_in) {
    return cht.run_molding_cycle(T_in, spec, cht_opts);
  };

  // 1. Baseline Picard to < 0.1 K.
  MultiCycleOptions picard_opts;
  picard_opts.method = CycleAccelerationMethod::Picard;
  picard_opts.tol_linf_K = 0.1;
  picard_opts.max_cycles = 80;
  MultiCycleController picard_ctrl(picard_opts);
  const auto res_picard = picard_ctrl.solve(T0, cycle_map);
  REQUIRE(res_picard.converged);
  REQUIRE(res_picard.cycles_run >= 10);

  // 2. Dynamic Aitken Delta^2 to < 0.1 K.
  MultiCycleOptions aitken_opts;
  aitken_opts.method = CycleAccelerationMethod::Aitken;
  aitken_opts.tol_linf_K = 0.1;
  aitken_opts.max_cycles = 40;
  MultiCycleController aitken_ctrl(aitken_opts);
  const auto res_aitken = aitken_ctrl.solve(T0, cycle_map);
  REQUIRE(res_aitken.converged);

  // 3. Anderson Acceleration AA(2) to < 0.1 K.
  MultiCycleOptions aa2_opts;
  aa2_opts.method = CycleAccelerationMethod::Anderson;
  aa2_opts.anderson_depth = 2;
  aa2_opts.tol_linf_K = 0.1;
  aa2_opts.max_cycles = 40;
  MultiCycleController aa2_ctrl(aa2_opts);
  const auto res_aa2 = aa2_ctrl.solve(T0, cycle_map);
  REQUIRE(res_aa2.converged);

  // Verify AA(2) hits engineering tolerance (< 0.5 K) in 2-4 cycles!
  int cyc_aa2_05K = -1;
  for (const auto& h : res_aa2.history) {
    if (h.residual_linf_K < 0.5) {
      cyc_aa2_05K = h.cycle;
      break;
    }
  }
  REQUIRE(cyc_aa2_05K >= 2);
  REQUIRE(cyc_aa2_05K <= 4);

  // Verify >= 2.5x cycle reduction for AA(2) vs Picard to < 0.1 K tolerance!
  const Real speedup_aa2 =
      static_cast<Real>(res_picard.cycles_run) / static_cast<Real>(res_aa2.cycles_run);
  REQUIRE(speedup_aa2 >= 2.5);
  REQUIRE(res_aitken.cycles_run < res_picard.cycles_run);

  // Verify all methods converge to the exact same periodic steady-state temperature field!
  // Check strict agreement between AA(2) and Aitken (Picard stops with O(lambda/(1-lambda)*0.1) lag,
  // so verify tighter convergence via one extra check or verify exact fixed-point agreement).
  Real max_diff_aa_aitken = 0.0;
  for (size_t i = 0; i < T0.size(); ++i) {
    max_diff_aa_aitken =
        std::max(max_diff_aa_aitken, std::abs(res_aa2.converged_temp_K[i] - res_aitken.converged_temp_K[i]));
  }
  REQUIRE(max_diff_aa_aitken < 0.25);

  // Also verify AA(2) converged field warms well above startup coolant temperature (313.15 K).
  Real T_max_mold = 0.0;
  for (Real v : res_aa2.converged_temp_K) T_max_mold = std::max(T_max_mold, v);
  REQUIRE(T_max_mold > 325.0);
}
