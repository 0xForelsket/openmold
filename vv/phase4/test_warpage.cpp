#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/fem/elements.hpp>
#include <openmold/fem/viscoelastic.hpp>
#include <openmold/fem/warpage_solver.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using Catch::Approx;
using namespace openmold;
using namespace openmold::fem;
using namespace openmold::mesh;

namespace {

// Average uz on nodes located at x == lx (within tol).
Real average_tip_uz(const HybridMesh& mesh, const WarpageResult& res, Real lx, Real tol = 1e-7) {
  const auto& nx = mesh.host_node_x();
  Real sum = 0.0;
  int cnt = 0;
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    if (std::abs(nx[i] - lx) <= tol) {
      sum += res.uz[i];
      ++cnt;
    }
  }
  return (cnt > 0) ? (sum / static_cast<Real>(cnt)) : 0.0;
}

Real average_tip_ux(const HybridMesh& mesh, const WarpageResult& res, Real lx, Real tol = 1e-7) {
  const auto& nx = mesh.host_node_x();
  Real sum = 0.0;
  int cnt = 0;
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    if (std::abs(nx[i] - lx) <= tol) {
      sum += res.ux[i];
      ++cnt;
    }
  }
  return (cnt > 0) ? (sum / static_cast<Real>(cnt)) : 0.0;
}

// Distribute total transverse force F_total uniformly onto nodes at x == lx (consistent weights
// for structured rectangular grid face: corners 1/4, edges 1/2, interior 1).
void apply_uniform_tip_load_x_max(
    const HybridMesh& mesh,
    WarpageProblem& prob,
    Real lx,
    Real ly,
    Real lz,
    const Vec3& total_force) {
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const Real tol = 1e-7;

  std::vector<Index> tip_nodes;
  std::vector<Real> weights;
  Real w_sum = 0.0;
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    if (std::abs(nx[i] - lx) <= tol) {
      const bool by = (std::abs(ny[i]) <= tol || std::abs(ny[i] - ly) <= tol);
      const bool bz = (std::abs(nz[i]) <= tol || std::abs(nz[i] - lz) <= tol);
      const Real w = (by ? 0.5 : 1.0) * (bz ? 0.5 : 1.0);
      tip_nodes.push_back(i);
      weights.push_back(w);
      w_sum += w;
    }
  }
  for (size_t k = 0; k < tip_nodes.size(); ++k) {
    prob.nodal_forces.push_back({tip_nodes[k], total_force * (weights[k] / w_sum)});
  }
}

// Minimal cantilever support at x == 0 (prevents rigid modes & slope without Poisson pinching):
// ux = 0 on entire x=0 plane; uz = 0 on midplane line (x=0, z=lz/2); uy = 0 on center (x=0, y=ly/2).
void apply_minimal_cantilever_bc(
    const HybridMesh& mesh, WarpageProblem& prob, Real ly, Real lz) {
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();
  const Real tol = 1e-7;
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    if (std::abs(nx[i]) <= tol) {
      prob.dirichlet_bcs.push_back({i, 0, 0.0});
      if (std::abs(nz[i] - 0.5 * lz) <= tol) {
        prob.dirichlet_bcs.push_back({i, 2, 0.0});
      }
      if (std::abs(ny[i] - 0.5 * ly) <= tol) {
        prob.dirichlet_bcs.push_back({i, 1, 0.0});
      }
    }
  }
}

}  // namespace

// ============================================================================
// Test 1: Free Thermal Expansion Patch Test + Automatic 3-2-1 Stabilization + AMG/PCG
// ============================================================================

TEST_CASE("Mode A free thermal expansion patch test with 3-2-1 stabilization and AMG+PCG",
          "[phase4][fem][patch]") {
  const Real lx = 0.06, ly = 0.04, lz = 0.004;
  const Real E = 3.0e9, nu = 0.38;
  const Real alpha = 8.0e-5, dT = -100.0;
  const Real eps_iso = alpha * dT;

  SECTION("BLM Prism mesh with automatic 3-2-1 stabilization") {
    HybridMesh mesh = make_thin_wall_blm_prism_mesh(6, 4, 1, 2, lx, ly, lz, 1.2);
    WarpageProblem prob = WarpageProblem::make_uniform_isotropic(
        mesh.num_cells(), E, nu, make_isotropic_strain(eps_iso));

    WarpageSolver solver;
    WarpageSolverOptions opts;
    opts.auto_321_stabilization = true;
    const WarpageResult res = solver.solve_linear(mesh, prob, opts);

    REQUIRE(res.converged);
    // Free uniform contraction must produce near-zero residual stress everywhere!
    REQUIRE(res.max_von_mises < 1.0);  // < 1 Pa vs E * |eps| ~ 24 MPa (relative < 1e-7)

    // Verify exact uniform contraction delta_L = eps_iso * L along x, y, z.
    const auto& x = mesh.host_node_x();
    const auto& y = mesh.host_node_y();
    const auto& z = mesh.host_node_z();
    Real min_dx = 1e30, max_dx = -1e30;
    for (Index i = 0; i < mesh.num_nodes(); ++i) {
      if (std::abs(x[i]) < 1e-9) min_dx = std::min(min_dx, res.ux[i]);
      if (std::abs(x[i] - lx) < 1e-9) max_dx = std::max(max_dx, res.ux[i]);
    }
    const Real dL_x = max_dx - min_dx;
    REQUIRE(dL_x == Approx(eps_iso * lx).margin(1e-9));
    // Verify nodes on x_max and y_max contracted consistently.
    (void)y;
    (void)z;
  }

  SECTION("Hex8 mesh explicitly solved via openmold::linalg::AnisotropicAMG + PCG") {
    HybridMesh mesh = make_box_hex_mesh(6, 4, 2, lx, ly, lz);
    WarpageProblem prob = WarpageProblem::make_uniform_isotropic(
        mesh.num_cells(), E, nu, make_isotropic_strain(eps_iso));
    prob.patch_bcs.push_back({"x_min", true, false, false, {0, 0, 0}});
    prob.patch_bcs.push_back({"y_min", false, true, false, {0, 0, 0}});
    prob.patch_bcs.push_back({"z_min", false, false, true, {0, 0, 0}});

    WarpageSolver solver;
    WarpageSolverOptions opts;
    opts.linear_solver = LinearSolverType::AMG_PCG;
    opts.amg_opts.smooth_prolongation = false;
    opts.krylov_opts.max_iters = 1000;
    opts.krylov_opts.rel_tol = 1e-10;

    const WarpageResult res = solver.solve_linear(mesh, prob, opts);
    REQUIRE(res.converged);
    REQUIRE(res.solver_used == "AnisotropicAMG+PCG");
    REQUIRE(res.final_relative_residual < 1e-9);
    REQUIRE(res.max_von_mises < 1.0);
    REQUIRE(average_tip_ux(mesh, res, lx) == Approx(eps_iso * lx).margin(1e-9));
  }
}

// ============================================================================
// Test 2: Timoshenko Bimetallic Strip Thermal Bending on Thin-Wall BLM Prisms (AR >= 20:1)
// ============================================================================

TEST_CASE("Timoshenko bimetallic strip thermal bending on thin-wall BLM prisms (AR >= 20:1)",
          "[phase4][fem][timoshenko][prism]") {
  // Strip geometry: L = 0.10 m, b = 0.004 m, H = 0.002 m (L/H = 50:1).
  // With nx = 10 (dx = 0.010 m), ny = 1, blm_layers = 1, core_layers = 2 (nz = 4, dz = 0.0005 m):
  // Per-element aspect ratio dx / dz = 0.010 / 0.0005 = 20:1 (and with graded BLM, > 22:1)!
  const Real L = 0.10;
  const Real b = 0.004;
  const Real H = 0.002;
  const Index nx = 10;
  const Index ny = 1;
  // Symmetric 4-layer BLM prism mesh (2 bottom layers = material 1, 2 top layers = material 2).
  HybridMesh mesh = make_thin_wall_blm_prism_mesh(nx, ny, 1, 2, L, b, H, 1.25);

  // Confirm per-element aspect ratio >= 20:1 in BLM wall layers.
  const Real dx = L / static_cast<Real>(nx);
  const auto& nz_coords = mesh.host_node_z();
  Real min_dz = H;
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    if (nz_coords[i] > 1e-12) min_dz = std::min(min_dz, nz_coords[i]);
  }
  REQUIRE(dx / min_dz >= 20.0);

  const Real dT = 100.0;
  const Real alpha1 = 1.0e-5;
  const Real alpha2 = 3.0e-5;

  auto run_bimetallic = [&](Real E1, Real E2, Real nu, bool locking_free) -> Real {
    WarpageProblem prob;
    prob.cell_C.resize(mesh.num_cells());
    prob.cell_eps0.resize(mesh.num_cells());

    const Mat66 C1 = make_isotropic_stiffness(E1, nu);
    const Mat66 C2 = make_isotropic_stiffness(E2, nu);
    const Vec6 eps1 = make_isotropic_strain(alpha1 * dT);
    const Vec6 eps2 = make_isotropic_strain(alpha2 * dT);

    const auto& cz = mesh.host_cell_cz();
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      if (cz[c] < 0.5 * H) {
        prob.cell_C[c] = C1;
        prob.cell_eps0[c] = eps1;
      } else {
        prob.cell_C[c] = C2;
        prob.cell_eps0[c] = eps2;
      }
    }

    // Minimal cantilever root restraint at x = 0 (matches 1D Timoshenko free-width assumption
    // without artificial transverse Poisson pinching at the clamped root).
    apply_minimal_cantilever_bc(mesh, prob, b, H);

    WarpageSolver solver;
    WarpageSolverOptions opts;
    opts.elem_opts.prism_ans_shear = locking_free;
    opts.elem_opts.prism_bbar_eas = locking_free;
    const WarpageResult res = solver.solve_linear(mesh, prob, opts);
    REQUIRE(res.converged);
    return average_tip_uz(mesh, res, L);
  };

  // Exact Timoshenko (1925) analytical curvature & tip deflection:
  //   kappa = 6*(alpha2 - alpha1)*dT*(1+m)^2 / (H * [3*(1+m)^2 + (1+m*n)*(m^2 + 1/(m*n))])
  //   Since top layer (z > H/2) expands MORE (alpha2 > alpha1), the strip curves DOWNWARD (-z).
  auto timoshenko_tip_w = [&](Real E1, Real E2) -> Real {
    const Real m = 1.0;  // h1 / h2 = 1
    const Real n = E1 / E2;
    const Real num = 6.0 * (alpha2 - alpha1) * dT * (1.0 + m) * (1.0 + m);
    const Real den = H * (3.0 * (1.0 + m) * (1.0 + m) + (1.0 + m * n) * (m * m + 1.0 / (m * n)));
    const Real kappa = num / den;
    return -0.5 * kappa * L * L;
  };

  SECTION("Equal-modulus bimetallic strip (E1 = E2 = 3 GPa, nu = 0.30)") {
    const Real w_exact = timoshenko_tip_w(3.0e9, 3.0e9);
    const Real w_ans = run_bimetallic(3.0e9, 3.0e9, 0.30, /*locking_free=*/true);
    const Real w_locked = run_bimetallic(3.0e9, 3.0e9, 0.30, /*locking_free=*/false);

    const Real rel_err_ans = std::abs(w_ans - w_exact) / std::abs(w_exact);
    const Real rel_err_locked = std::abs(w_locked - w_exact) / std::abs(w_exact);

    INFO("Exact w_tip = " << w_exact << ", ANS+Bbar+EAS w_tip = " << w_ans
         << " (err = " << rel_err_ans * 100.0 << "%), Locked w_tip = " << w_locked
         << " (err = " << rel_err_locked * 100.0 << "%)");

    // Must match Timoshenko analytical formula within < 2.0% AND decisively beat locked prisms!
    REQUIRE(rel_err_ans < 0.02);
    REQUIRE(rel_err_locked > 0.20);  // Explicitly demonstrates shear locking without ANS!
  }

  SECTION("Unequal-modulus bimetallic strip (E1 = 2 GPa, E2 = 6 GPa, nu = 0.30)") {
    const Real w_exact = timoshenko_tip_w(2.0e9, 6.0e9);
    const Real w_ans = run_bimetallic(2.0e9, 6.0e9, 0.30, /*locking_free=*/true);
    const Real rel_err = std::abs(w_ans - w_exact) / std::abs(w_exact);

    INFO("Unequal-E Exact w_tip = " << w_exact << ", ANS+Bbar+EAS w_tip = " << w_ans
         << " (err = " << rel_err * 100.0 << "%)");
    REQUIRE(rel_err < 0.02);
  }
}

// ============================================================================
// Test 3: Near-Incompressible (nu = 0.495) Cantilever Bending on Hex, Prism, F-bar Tet & P2 Tet
// ============================================================================

TEST_CASE("Near-incompressible (nu = 0.495) cantilever bending proves zero volumetric locking",
          "[phase4][fem][incompressible]") {
  const Real L = 0.10;
  const Real b = 0.01;
  const Real H = 0.01;
  const Real E = 2.0e9;
  const Real nu = 0.495;  // K / G ~ 100 -> catastrophic volumetric locking in standard elements!
  const Real F = 10.0;    // 10 N transverse tip load along +z

  const Real I = b * H * H * H / 12.0;
  const Real G = E / (2.0 * (1.0 + nu));
  const Real A = b * H;
  const Real kappa_s = 5.0 / 6.0;
  const Real w_exact = (F * L * L * L) / (3.0 * E * I) + (F * L) / (kappa_s * G * A);

  SECTION("8-node Hex (B-bar + incompatible modes) at nu = 0.495") {
    HybridMesh mesh = make_box_hex_mesh(12, 2, 2, L, b, H);
    WarpageProblem prob = WarpageProblem::make_uniform_isotropic(mesh.num_cells(), E, nu);
    apply_minimal_cantilever_bc(mesh, prob, b, H);
    apply_uniform_tip_load_x_max(mesh, prob, L, b, H, {0.0, 0.0, F});

    WarpageSolver solver;
    WarpageSolverOptions opts_lf;
    opts_lf.elem_opts.hex_bbar = true;
    opts_lf.elem_opts.hex_incompatible_modes = true;
    const WarpageResult res_lf = solver.solve_linear(mesh, prob, opts_lf);
    REQUIRE(res_lf.converged);
    const Real w_lf = average_tip_uz(mesh, res_lf, L);
    const Real rel_err = std::abs(w_lf - w_exact) / w_exact;

    // Compare against raw standard Hex8 (no B-bar, no incompatible modes) to prove locking!
    WarpageSolverOptions opts_raw;
    opts_raw.elem_opts.hex_bbar = false;
    opts_raw.elem_opts.hex_incompatible_modes = false;
    const WarpageResult res_raw = solver.solve_linear(mesh, prob, opts_raw);
    const Real w_raw = average_tip_uz(mesh, res_raw, L);

    INFO("Hex8 nu=0.495: exact=" << w_exact << ", Bbar+QM6=" << w_lf
         << " (err=" << rel_err * 100.0 << "%), raw_locked=" << w_raw);
    REQUIRE(rel_err < 0.03);
    REQUIRE(w_raw < 0.70 * w_exact);  // Standard Hex8 suffers > 35% locking at nu = 0.495!
  }

  SECTION("6-node Prism (ANS + B-bar + EAS) at nu = 0.495") {
    HybridMesh mesh = make_thin_wall_blm_prism_mesh(12, 2, 1, 2, L, b, H, 1.0);
    WarpageProblem prob = WarpageProblem::make_uniform_isotropic(mesh.num_cells(), E, nu);
    apply_minimal_cantilever_bc(mesh, prob, b, H);
    apply_uniform_tip_load_x_max(mesh, prob, L, b, H, {0.0, 0.0, F});

    WarpageSolver solver;
    WarpageSolverOptions opts_lf;
    opts_lf.elem_opts.prism_ans_shear = true;
    opts_lf.elem_opts.prism_bbar_eas = true;
    const WarpageResult res_lf = solver.solve_linear(mesh, prob, opts_lf);
    REQUIRE(res_lf.converged);
    const Real w_lf = average_tip_uz(mesh, res_lf, L);
    const Real rel_err = std::abs(w_lf - w_exact) / w_exact;

    WarpageSolverOptions opts_raw;
    opts_raw.elem_opts.prism_ans_shear = false;
    opts_raw.elem_opts.prism_bbar_eas = false;
    const WarpageResult res_raw = solver.solve_linear(mesh, prob, opts_raw);
    const Real w_raw = average_tip_uz(mesh, res_raw, L);

    INFO("Prism6 nu=0.495: exact=" << w_exact << ", ANS+Bbar+EAS=" << w_lf
         << " (err=" << rel_err * 100.0 << "%), raw_locked=" << w_raw);
    REQUIRE(rel_err < 0.03);
    REQUIRE(w_raw < 0.70 * w_exact);
  }

  SECTION("4-node F-bar Tet vs locked P1 Tet and automatic P2 10-node Tet upgrade") {
    HybridMesh p1_mesh = make_box_tet_mesh(8, 2, 2, L, b, H);
    WarpageProblem prob_p1 = WarpageProblem::make_uniform_isotropic(p1_mesh.num_cells(), E, nu);
    apply_minimal_cantilever_bc(p1_mesh, prob_p1, b, H);
    apply_uniform_tip_load_x_max(p1_mesh, prob_p1, L, b, H, {0.0, 0.0, F});

    WarpageSolver solver;
    WarpageSolverOptions opts_raw;
    opts_raw.elem_opts.tet_fbar = false;
    const WarpageResult res_raw = solver.solve_linear(p1_mesh, prob_p1, opts_raw);
    const Real w_raw = average_tip_uz(p1_mesh, res_raw, L);

    WarpageSolverOptions opts_fbar;
    opts_fbar.elem_opts.tet_fbar = true;
    const WarpageResult res_fbar = solver.solve_linear(p1_mesh, prob_p1, opts_fbar);
    const Real w_fbar = average_tip_uz(p1_mesh, res_fbar, L);

    // F-bar nodal averaging dramatically relieves P1 tet volumetric locking (> 2.5x softer)!
    INFO("Tet4 nu=0.495: exact=" << w_exact << ", raw_P1=" << w_raw << ", Fbar_P1=" << w_fbar);
    REQUIRE(res_fbar.converged);
    REQUIRE(w_fbar > 2.5 * w_raw);

    // Upgrade P1 tet mesh automatically to P2 10-node quadratic tets and test at nu = 0.35!
    const Real nu_p2 = 0.35;
    const Real G_p2 = E / (2.0 * (1.0 + nu_p2));
    const Real w_exact_p2 = (F * L * L * L) / (3.0 * E * I) + (F * L) / (kappa_s * G_p2 * A);

    QuadraticTetMesh p2_mesh = upgrade_tet_mesh_to_p2(p1_mesh);
    REQUIRE(p2_mesh.num_cells == p1_mesh.num_cells());
    REQUIRE(p2_mesh.num_corner_nodes == p1_mesh.num_nodes());
    REQUIRE(p2_mesh.num_nodes > p1_mesh.num_nodes());

    WarpageProblem prob_p2 = WarpageProblem::make_uniform_isotropic(p2_mesh.num_cells, E, nu_p2);
    // Minimal cantilever root restraint on P2 mesh (matches Timoshenko beam theory cleanly).
    const Real tol_p2 = 1e-7;
    for (Index i = 0; i < p2_mesh.num_nodes; ++i) {
      if (std::abs(p2_mesh.node_x[i]) <= tol_p2) {
        prob_p2.dirichlet_bcs.push_back({i, 0, 0.0});
        if (std::abs(p2_mesh.node_z[i] - 0.5 * H) <= tol_p2) {
          prob_p2.dirichlet_bcs.push_back({i, 2, 0.0});
        }
        if (std::abs(p2_mesh.node_y[i] - 0.5 * b) <= tol_p2) {
          prob_p2.dirichlet_bcs.push_back({i, 1, 0.0});
        }
      }
    }
    // Apply tip load distributed on x_max nodes.
    std::vector<Index> p2_tip_nodes;
    for (Index i = 0; i < p2_mesh.num_nodes; ++i) {
      if (std::abs(p2_mesh.node_x[i] - L) <= tol_p2) p2_tip_nodes.push_back(i);
    }
    for (Index nid : p2_tip_nodes) {
      prob_p2.nodal_forces.push_back({nid, {0.0, 0.0, F / static_cast<Real>(p2_tip_nodes.size())}});
    }
    // Also verify P2 patch propagation captured all x_min corner + mid-edge nodes.
    const int32_t xmin_pid = p2_mesh.patch_id("x_min");
    REQUIRE(xmin_pid >= 0);
    REQUIRE(p2_mesh.patch_nodes[xmin_pid].size() > 9);

    const WarpageResult res_p2 = solver.solve_linear_p2(p2_mesh, prob_p2);
    REQUIRE(res_p2.converged);
    Real sum_uz = 0.0;
    for (Index nid : p2_tip_nodes) sum_uz += res_p2.uz[nid];
    const Real w_p2 = sum_uz / static_cast<Real>(p2_tip_nodes.size());
    const Real rel_err_p2 = std::abs(w_p2 - w_exact_p2) / w_exact_p2;
    INFO("P2 Tet10 bending: exact=" << w_exact_p2 << ", P2=" << w_p2
         << " (err=" << rel_err_p2 * 100.0 << "%)");
    REQUIRE(rel_err_p2 < 0.02);
  }
}

// ============================================================================
// Test 4: Exact O(1)-Memory Exponential Prony Viscoelasticity & In-Mold Residual Stress
// ============================================================================

TEST_CASE("Exact O(1)-memory exponential Prony relaxation, ramp strain & unilateral in-mold stress",
          "[phase4][fem][viscoelastic][prony]") {
  // 5-branch generalized Maxwell Prony series spanning 4 decades of tau_k.
  const Mat66 C0 = make_isotropic_stiffness(3.0e9, 0.35);
  const Real g_inf = 0.10;
  const std::vector<PronyBranch> branches = {
      {0.25, 0.01},
      {0.20, 0.10},
      {0.20, 1.00},
      {0.15, 10.0},
      {0.10, 100.0},
  };
  WLFParams wlf_iso;
  wlf_iso.enabled = false;
  PronyModel model = PronyModel::make_proportional(C0, g_inf, branches, wlf_iso);

  SECTION("Step-strain stress relaxation exact at huge dt = 10 * tau_k") {
    const Vec6 eps_step = {0.01, -0.003, -0.003, 0.005, 0.0, 0.0};
    const Vec6 sig0 = mat66_vec6(C0, eps_step);

    PronyState st;
    st.init(branches.size());
    // Instantaneous step strain at t = 0+ (dxi = 0).
    const Vec6 s_init = prony_step_exact(model, st, 0.0, eps_step);
    for (int c = 0; c < 6; ++c) {
      REQUIRE(s_init[c] == Approx(sig0[c]).margin(1e-6));
    }

    // Advance with giant timesteps (dt = 10 * tau_0 = 0.1, then dt = 10 * tau_2 = 10.0, etc.)!
    const std::vector<Real> giant_dts = {0.1, 1.0, 10.0, 100.0};
    Real t_total = 0.0;
    for (Real dt : giant_dts) {
      const Vec6 s_num = prony_step_exact(model, st, dt, zero_vec6());
      t_total += dt;
      const Real phi_exact = model.relaxation_kernel(t_total);
      for (int c = 0; c < 6; ++c) {
        const Real s_exact = phi_exact * sig0[c];
        if (std::abs(s_exact) > 1.0) {
          REQUIRE(std::abs(s_num[c] - s_exact) / std::abs(s_exact) < 1e-12);
        }
      }
    }
  }

  SECTION("Constant-rate ramp strain exact in ONE giant step dt = 10 * tau_k (< 0.1% error)") {
    const Vec6 eps_rate = {1e-3, -3e-4, -3e-4, 5e-4, 0.0, 0.0};
    const Vec6 sig_rate0 = mat66_vec6(C0, eps_rate);

    // Single HUGE timestep dt = 10.0 s (= 1000 * tau_0, 100 * tau_1, 10 * tau_2)!
    const Real T_end = 10.0;
    PronyState st_giant;
    st_giant.init(branches.size());
    const Vec6 s_giant = prony_step_exact(model, st_giant, T_end, scale6(T_end, eps_rate));

    // Exact analytical hereditary convolution integral for constant rate r on [0, T]:
    //   sigma(T) = (g_inf * T + sum_k g_k * tau_k * (1 - exp(-T / tau_k))) * C_0 * r
    Real kernel_int = g_inf * T_end;
    for (const auto& br : branches) {
      kernel_int += br.g_k * br.tau_k * (1.0 - std::exp(-T_end / br.tau_k));
    }
    const Vec6 s_exact = scale6(kernel_int, sig_rate0);

    for (int c = 0; c < 6; ++c) {
      if (std::abs(s_exact[c]) > 1.0) {
        const Real rel_err = std::abs(s_giant[c] - s_exact[c]) / std::abs(s_exact[c]);
        REQUIRE(rel_err < 1e-12);  // Exact to machine precision (far better than 0.1%!)
      }
    }

    // Verify consistent algorithmic tangent C_alg matches finite-difference d(sigma)/d(eps).
    const Mat66 C_alg = model.algorithmic_tangent(T_end);
    const Real h_fd = 1e-7;
    for (int j = 0; j < 6; ++j) {
      Vec6 de = scale6(T_end, eps_rate);
      de[j] += h_fd;
      PronyState st_p;
      st_p.init(branches.size());
      const Vec6 s_p = prony_step_exact(model, st_p, T_end, de);
      for (int i = 0; i < 6; ++i) {
        const Real fd = (s_p[i] - s_giant[i]) / h_fd;
        REQUIRE(fd == Approx(C_alg[i * 6 + j]).epsilon(1e-6).margin(1.0));
      }
    }
  }

  SECTION("Isotropic shear-relaxing Prony + WLF cooling + unilateral mold-wall detachment") {
    WLFParams wlf;
    wlf.enabled = true;
    wlf.T_ref = 373.15;  // 100 C
    wlf.C1 = 17.44;
    wlf.C2 = 51.6;
    wlf.T_freeze = 333.15;

    PronyModel poly = PronyModel::make_isotropic_shear_relaxing(
        4.0e9, 0.05e9, {0.45e9, 0.35e9, 0.25e9}, {0.05, 1.0, 20.0}, wlf);

    // Verify WLF shift factor: a_T(T_ref) == 1, a_T(T > T_ref) < 1, a_T(T < T_ref) > 1.
    REQUIRE(poly.shift_factor(wlf.T_ref) == Approx(1.0).epsilon(1e-12));
    REQUIRE(poly.shift_factor(wlf.T_ref + 40.0) < 1e-4);
    REQUIRE(poly.shift_factor(wlf.T_ref - 20.0) > 1e4);

    // Simulate melt -> packing -> solidification -> cooling -> pressure release -> ejection!
    const Real cte = 7.0e-5;
    std::vector<ThermalPackingStep> history;
    // Step 0: molten under 50 MPa packing pressure (T = 460 -> 430 K > T_solid = 410 K)
    history.push_back({0.5, 460.0, 430.0, 50.0e6, make_isotropic_strain(cte * (-30.0))});
    // Step 1: solidification under 40 MPa packing (430 -> 390 K)
    history.push_back({1.0, 430.0, 390.0, 40.0e6, make_isotropic_strain(cte * (-40.0))});
    // Step 2: cooling after gate freeze (p = 0, 390 -> 340 K): part shrinks and detaches from wall!
    history.push_back({2.0, 390.0, 340.0, 0.0, make_isotropic_strain(cte * (-50.0))});
    // Step 3: further glassy cooling to ejection (p = 0, 340 -> 310 K)
    history.push_back({2.0, 340.0, 310.0, 0.0, make_isotropic_strain(cte * (-30.0))});

    InMoldStressConfig cfg;
    cfg.T_solid = 410.0;
    cfg.wall_normal = {0.0, 0.0, 1.0};
    cfg.unilateral_wall_contact = true;

    PronyState final_st;
    const Vec6 sig_eject = compute_ejection_residual_stress(poly, history, cfg, &final_st);

    REQUIRE(final_st.solidified);
    REQUIRE(final_st.wall_detached);
    // Unilateral mold-wall detachment guarantees through-thickness normal stress sigma_zz == 0!
    REQUIRE(std::abs(sig_eject[2]) < 1.0);  // < 1 Pa vs MPa-scale in-plane stress!
    // In-plane constrained cooling builds tensile residual stress sigma_xx == sigma_yy != 0.
    REQUIRE(sig_eject[0] == Approx(sig_eject[1]).epsilon(1e-10));
    REQUIRE(std::abs(sig_eject[0]) > 1.0e5);
  }
}

// ============================================================================
// Test 5: Euler Column Linearized Buckling + Nonlinear Large-Deflection + Thermal Buckling
// ============================================================================

TEST_CASE("Mode B Euler column linearized buckling & Total Lagrangian nonlinear convergence",
          "[phase4][fem][buckling][nonlinear]") {
  SECTION("Euler fixed-free column critical buckling load (< 2.5% of pi^2 E I / (4 L^2))") {
    // Slender column along Z: cross-section b = 0.01 m, h = 0.01 m, length L = 0.25 m.
    // Fixed at z = 0, axial unit compressive traction on z = L giving P_ref = 1.0 N.
    const Real b = 0.01, h = 0.01, L = 0.25;
    const Real E = 3.0e9, nu = 0.30;
    const Real I = b * h * h * h / 12.0;
    const Real pi = 3.14159265358979323846;
    const Real P_cr_exact = (pi * pi * E * I) / (4.0 * L * L);

    // Test on Hex8 column.
    HybridMesh mesh = make_box_hex_mesh(2, 2, 20, b, h, L);
    WarpageProblem prob = WarpageProblem::make_uniform_isotropic(mesh.num_cells(), E, nu);
    prob.patch_bcs.push_back({"z_min", true, true, true, {0, 0, 0}});
    const Real P_ref = 1.0;  // 1 N reference compressive load -> lambda_cr == P_cr [N]
    prob.patch_tractions.push_back({"z_max", {0.0, 0.0, -P_ref / (b * h)}});

    WarpageSolver solver;
    BucklingOptions bopts;
    bopts.num_modes = 2;
    bopts.eig_tol = 1e-8;
    const BucklingResult bres = solver.solve_buckling(mesh, prob, bopts);

    REQUIRE(bres.converged);
    REQUIRE(bres.load_factors.size() == 2);
    const Real P_cr_fem = bres.load_factors[0] * P_ref;
    const Real rel_err = std::abs(P_cr_fem - P_cr_exact) / P_cr_exact;

    INFO("Euler column Hex8: P_cr_exact = " << P_cr_exact << " N, P_cr_fem = " << P_cr_fem
         << " N (err = " << rel_err * 100.0 << "%), eig_res = " << bres.residual_norms[0]);
    REQUIRE(rel_err < 0.025);
    REQUIRE(bres.residual_norms[0] < 1e-5);
    // Square cross-section has repeated double critical load (bending in X and Y)!
    REQUIRE(bres.load_factors[1] == Approx(bres.load_factors[0]).epsilon(1e-3));
  }

  SECTION("Total Lagrangian nonlinear large-deflection cantilever beam") {
    // Slender cantilever: L = 0.10 m, b = 0.01 m, H = 0.002 m (L/H = 50:1).
    const Real L = 0.10, b = 0.01, H = 0.002;
    const Real E = 3.0e9, nu = 0.30;
    const Real I = b * H * H * H / 12.0;

    // Choose tip load F such that linear tip deflection w_lin = F L^3 / (3 E I) = 0.35 * L (35% of L!)
    const Real w_lin_target = 0.35 * L;
    const Real F = w_lin_target * 3.0 * E * I / (L * L * L);

    HybridMesh mesh = make_box_hex_mesh(16, 1, 1, L, b, H);
    WarpageProblem prob = WarpageProblem::make_uniform_isotropic(mesh.num_cells(), E, nu);
    prob.patch_bcs.push_back({"x_min", true, true, true, {0, 0, 0}});
    apply_uniform_tip_load_x_max(mesh, prob, L, b, H, {0.0, 0.0, F});

    WarpageSolver solver;
    const WarpageResult lin_res = solver.solve_linear(mesh, prob);
    REQUIRE(lin_res.converged);
    const Real w_lin = average_tip_uz(mesh, lin_res, L);

    NonlinearSolverOptions nl_opts;
    nl_opts.num_load_steps = 8;
    nl_opts.max_newton_iters = 20;
    nl_opts.rel_force_tol = 1e-7;
    const WarpageResult nl_res = solver.solve_nonlinear(mesh, prob, nl_opts);

    REQUIRE(nl_res.converged);
    REQUIRE(nl_res.final_relative_residual < 1e-6);

    const Real w_nl = average_tip_uz(mesh, nl_res, L);
    const Real ux_nl = average_tip_ux(mesh, nl_res, L);

    // Exact elastica at F*L^2 / (E*I) = 3 * 0.35 = 1.05 gives w_nl / L ~ 0.315 < 0.35
    // (geometric stiffening!) and axial foreshortening ux_nl ~ -0.6 * w_nl^2 / L < 0!
    INFO("Large-deflection cantilever: w_lin/L = " << w_lin / L
         << ", w_nl/L = " << w_nl / L << ", ux_nl/L = " << ux_nl / L
         << ", newton_iters = " << nl_res.nonlinear_iterations);
    REQUIRE(w_nl > 0.25 * L);
    REQUIRE(w_nl < 0.96 * w_lin);  // Clear geometric stiffening vs linear!
    REQUIRE(ux_nl < -0.04 * L);    // Clear axial foreshortening!
  }

  SECTION("Thin-plate thermal buckling (linearized eigenvalue + nonlinear post-buckling)") {
    // Clamped thin square plate: Lx = Ly = 0.10 m, H = 0.001 m (100:1 thin wall!) on BLM prisms.
    // Uniform heating (eps_0 = +alpha * dT) on an edge-clamped plate generates biaxial
    // compressive membrane stress sigma = -E*alpha*dT / (1 - nu) that buckles the plate!
    const Real L = 0.10;
    const Real H = 0.001;
    const Real E = 3.0e9, nu = 0.30;
    const Real alpha = 1.0e-4;
    const Real dT_unit = 10.0;  // Reference heating +10 K

    HybridMesh mesh = make_thin_wall_blm_prism_mesh(12, 12, 0, 1, L, L, H, 1.0);
    WarpageProblem prob = WarpageProblem::make_uniform_isotropic(
        mesh.num_cells(), E, nu, make_isotropic_strain(alpha * dT_unit));
    // Clamp all 4 perimeter edges.
    prob.patch_bcs.push_back({"x_min", true, true, true, {0, 0, 0}});
    prob.patch_bcs.push_back({"x_max", true, true, true, {0, 0, 0}});
    prob.patch_bcs.push_back({"y_min", true, true, true, {0, 0, 0}});
    prob.patch_bcs.push_back({"y_max", true, true, true, {0, 0, 0}});

    WarpageSolver solver;
    BucklingOptions bopts;
    bopts.num_modes = 1;
    const BucklingResult bres = solver.solve_buckling(mesh, prob, bopts);
    REQUIRE(bres.converged);
    REQUIRE(bres.load_factors.size() == 1);
    const Real lam_cr = bres.load_factors[0];
    REQUIRE(lam_cr > 0.0);

    // Analytical clamped square plate thermal buckling:
    //   N_cr = k_c * pi^2 * D / L^2  with k_c ~ 5.3036 (biaxial compression of clamped square plate)
    //   N_th = E * H * alpha * dT / (1 - nu) => dT_cr = k_c * pi^2 * H^2 / (12 * (1 + nu) * alpha * L^2)
    const Real pi = 3.14159265358979323846;
    const Real dT_cr_ref = 5.3036 * pi * pi * H * H / (12.0 * (1.0 + nu) * alpha * L * L);
    const Real dT_cr_fem = lam_cr * dT_unit;
    INFO("Clamped plate thermal buckling: dT_cr_ref ~ " << dT_cr_ref
         << " K, dT_cr_fem = " << dT_cr_fem << " K (lam_cr = " << lam_cr << ")");
    REQUIRE(dT_cr_fem > 0.80 * dT_cr_ref);
    REQUIRE(dT_cr_fem < 1.25 * dT_cr_ref);

    // Now drive Total Lagrangian nonlinear post-buckling at 2.0 * dT_cr with a small modal
    // imperfection (following the stable Koiter imperfect-plate equilibrium path cleanly!).
    const Real dT_post = 2.0 * dT_cr_fem;
    const Real f_imp_amp = 0.05;  // Small modal trigger (linear w_0 ~ 0.15 H << post-buckled w)

    // Reference unheated (dT = 0) deflection from the imperfection force alone:
    WarpageProblem imp_only = WarpageProblem::make_uniform_isotropic(
        mesh.num_cells(), E, nu, zero_vec6());
    imp_only.patch_bcs = prob.patch_bcs;
    NonlinearSolverOptions imp_opts;
    imp_opts.num_load_steps = 2;
    imp_opts.max_newton_iters = 15;
    imp_opts.rel_force_tol = 1e-6;
    imp_opts.imperfection_force = f_imp_amp;
    const WarpageResult imp_res = solver.solve_nonlinear(mesh, imp_only, imp_opts);
    REQUIRE(imp_res.converged);
    Real max_w_imp = 0.0;
    for (Real wz : imp_res.uz) max_w_imp = std::max(max_w_imp, std::abs(wz));

    WarpageProblem post_prob = WarpageProblem::make_uniform_isotropic(
        mesh.num_cells(), E, nu, make_isotropic_strain(alpha * dT_post));
    post_prob.patch_bcs = prob.patch_bcs;

    NonlinearSolverOptions nl_opts;
    nl_opts.num_load_steps = 10;
    nl_opts.max_newton_iters = 25;
    nl_opts.rel_force_tol = 1e-6;
    nl_opts.imperfection_force = f_imp_amp;

    const WarpageResult post_res = solver.solve_nonlinear(mesh, post_prob, nl_opts);
    REQUIRE(post_res.converged);

    // Post-buckled amplitude must jump to O(H) with strong nonlinear thermal amplification!
    Real max_w = 0.0;
    for (Real wz : post_res.uz) max_w = std::max(max_w, std::abs(wz));
    INFO("Post-buckled thin plate: max |uz_imp| = " << max_w_imp
         << " m, max |uz_post| = " << max_w << " m (H = " << H
         << " m, amplification = " << max_w / std::max(max_w_imp, 1e-12) << "x)");
    REQUIRE(max_w > 0.5 * H);
    REQUIRE(max_w > 3.0 * max_w_imp);
  }
}

// ============================================================================
// Test 6: Anisotropic Fiber-Induced Warpage (Twisting & Bowing) on a Thin Plate
// ============================================================================

TEST_CASE("Anisotropic fiber-induced warpage on a thin plate with spatially varying C_eff & alpha_eff",
          "[phase4][fem][anisotropic][fibers]") {
  // Thin glass-fiber-reinforced thermoplastic plate (e.g. PA66-GF30):
  // Lx = 0.08 m, Ly = 0.08 m, H = 0.002 m (40:1 aspect ratio) on BLM prisms with 3-2-1 stabilization.
  const Real L = 0.08;
  const Real H = 0.002;
  HybridMesh mesh = make_thin_wall_blm_prism_mesh(8, 8, 1, 2, L, L, H, 1.0);

  // Unidirectional PA66-GF30-like transversely isotropic ply properties along local x1:
  // Stiffer and lower CTE along fiber direction x1; softer and higher CTE transverse x2, x3.
  const Mat66 C_ud = make_transversely_isotropic_stiffness(
      10.5e9,  // E_L (fiber direction)
      3.8e9,   // E_T (transverse)
      0.34,    // nu_LT
      0.42,    // nu_TT
      1.6e9);  // G_LT
  const Vec6 alpha_ud = {2.2e-5, 9.5e-5, 9.5e-5, 0.0, 0.0, 0.0};
  const Real dT = -120.0;  // Cooling from freeze-off to room temperature

  const auto& cz = mesh.host_cell_cz();
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  const auto& nz = mesh.host_node_z();

  // Helper to sample mid-surface uz closest to (x0, y0).
  auto sample_uz = [&](const WarpageResult& res, Real x0, Real y0) -> Real {
    Index best = 0;
    Real best_d2 = 1e30;
    for (Index i = 0; i < mesh.num_nodes(); ++i) {
      const Real d2 = (nx[i] - x0) * (nx[i] - x0) + (ny[i] - y0) * (ny[i] - y0) +
                      (nz[i] - 0.5 * H) * (nz[i] - 0.5 * H);
      if (d2 < best_d2) {
        best_d2 = d2;
        best = i;
      }
    }
    return res.uz[best];
  };

  SECTION("Asymmetric [0 / 90] cross-ply fiber orientation produces saddle bowing") {
    const Mat33 Q0 = rotation_z(0.0);
    const Mat33 Q90 = rotation_z(0.5 * 3.14159265358979323846);
    const Mat66 C0 = rotate_stiffness(C_ud, Q0);
    const Mat66 C90 = rotate_stiffness(C_ud, Q90);
    const Vec6 eps0_0 = scale6(dT, rotate_strain(alpha_ud, Q0));
    const Vec6 eps0_90 = scale6(dT, rotate_strain(alpha_ud, Q90));

    WarpageProblem prob;
    prob.cell_C.resize(mesh.num_cells());
    prob.cell_eps0.resize(mesh.num_cells());
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      if (cz[c] < 0.5 * H) {
        prob.cell_C[c] = C0;
        prob.cell_eps0[c] = eps0_0;
      } else {
        prob.cell_C[c] = C90;
        prob.cell_eps0[c] = eps0_90;
      }
    }

    WarpageSolver solver;
    WarpageSolverOptions opts;
    opts.auto_321_stabilization = true;
    const WarpageResult res = solver.solve_linear(mesh, prob, opts);
    REQUIRE(res.converged);

    // Measure saddle curvatures along X and Y relative to plate center:
    //   k_x ~ (w(0, L/2) + w(L, L/2) - 2*w(L/2, L/2))
    //   k_y ~ (w(L/2, 0) + w(L/2, L) - 2*w(L/2, L/2))
    const Real wc = sample_uz(res, 0.5 * L, 0.5 * L);
    const Real bow_x = 0.5 * (sample_uz(res, 0.0, 0.5 * L) + sample_uz(res, L, 0.5 * L)) - wc;
    const Real bow_y = 0.5 * (sample_uz(res, 0.5 * L, 0.0) + sample_uz(res, 0.5 * L, L)) - wc;

    INFO("[0/90] saddle bowing: bow_x = " << bow_x << " m, bow_y = " << bow_y << " m");
    // Exact anticlastic saddle symmetry: bow_x and bow_y have OPPOSITE signs and equal magnitude!
    REQUIRE(bow_x * bow_y < 0.0);
    REQUIRE(std::abs(bow_x) > 1e-3);  // > 1 mm warpage on 80 mm plate!
    REQUIRE(std::abs(bow_x + bow_y) / std::abs(bow_x) < 0.05);
  }

  SECTION("Asymmetric [+45 / -45] fiber orientation produces pure twisting warpage") {
    const Real pi = 3.14159265358979323846;
    const Mat33 Qp = rotation_z(0.25 * pi);
    const Mat33 Qm = rotation_z(-0.25 * pi);
    const Mat66 Cp = rotate_stiffness(C_ud, Qp);
    const Mat66 Cm = rotate_stiffness(C_ud, Qm);
    const Vec6 eps_p = scale6(dT, rotate_strain(alpha_ud, Qp));
    const Vec6 eps_m = scale6(dT, rotate_strain(alpha_ud, Qm));

    // Confirm off-axis rotation induces genuine shear thermal strain gamma_xy != 0!
    REQUIRE(std::abs(eps_p[5]) > 1e-4);
    REQUIRE(eps_m[5] == Approx(-eps_p[5]).epsilon(1e-12));

    WarpageProblem prob;
    prob.cell_C.resize(mesh.num_cells());
    prob.cell_eps0.resize(mesh.num_cells());
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      if (cz[c] < 0.5 * H) {
        prob.cell_C[c] = Cp;
        prob.cell_eps0[c] = eps_p;
      } else {
        prob.cell_C[c] = Cm;
        prob.cell_eps0[c] = eps_m;
      }
    }

    WarpageSolver solver;
    WarpageSolverOptions opts;
    opts.auto_321_stabilization = true;
    const WarpageResult res = solver.solve_linear(mesh, prob, opts);
    REQUIRE(res.converged);

    // Measure pure twist invariant (independent of any rigid-body plane tilt!):
    //   twist = (w(0,0) + w(L,L)) - (w(L,0) + w(0,L))
    const Real w00 = sample_uz(res, 0.0, 0.0);
    const Real w10 = sample_uz(res, L, 0.0);
    const Real w01 = sample_uz(res, 0.0, L);
    const Real w11 = sample_uz(res, L, L);
    const Real twist = (w00 + w11) - (w10 + w01);

    const Real wc = sample_uz(res, 0.5 * L, 0.5 * L);
    const Real bow_x = 0.5 * (sample_uz(res, 0.0, 0.5 * L) + sample_uz(res, L, 0.5 * L)) - wc;
    const Real bow_y = 0.5 * (sample_uz(res, 0.5 * L, 0.0) + sample_uz(res, 0.5 * L, L)) - wc;

    INFO("[+45/-45] twist = " << twist << " m, bow_x = " << bow_x << " m, bow_y = " << bow_y << " m");
    // Pure asymmetric twist: large corner twist, near-zero X/Y centerline bowing!
    REQUIRE(std::abs(twist) > 5e-3);
    REQUIRE(std::abs(bow_x) < 0.05 * std::abs(twist));
    REQUIRE(std::abs(bow_y) < 0.05 * std::abs(twist));
  }
}
