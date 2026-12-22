#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/fem/crims.hpp>
#include <openmold/fem/elements.hpp>
#include <openmold/fem/warpage_solver.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using Catch::Approx;
using namespace openmold;
using namespace openmold::fem;
using namespace openmold::mesh;

namespace {

// Minimal cantilever support at x == 0 (prevents rigid modes & slope without Poisson pinching).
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

// Compute relative L2 displacement difference ||u_a - u_b||_2 / ||u_b||_2.
Real relative_disp_diff(const WarpageResult& a, const WarpageResult& b) {
  Real num2 = 0.0;
  Real den2 = 0.0;
  for (size_t i = 0; i < a.ux.size(); ++i) {
    const Real dx = a.ux[i] - b.ux[i];
    const Real dy = a.uy[i] - b.uy[i];
    const Real dz = a.uz[i] - b.uz[i];
    num2 += dx * dx + dy * dy + dz * dz;
    den2 += b.ux[i] * b.ux[i] + b.uy[i] * b.uy[i] + b.uz[i] * b.uz[i];
  }
  return std::sqrt(num2) / std::max<Real>(std::sqrt(den2), 1e-30);
}

// Build a conformal thin-wall 3D Hex8 ribbed plate:
// Base plate: [0, Lx] x [0, Ly] x [0, H_plate] with nx x ny_total x nz_plate cells,
// plus a longitudinal stiffening rib centered in Y of width t_rib and height H_rib
// protruding in +Z from the top surface of the base plate (exact shared nodes at T-junction).
HybridMesh make_thin_wall_ribbed_plate_mesh(
    Index nx,
    Index ny_half,
    Index nz_plate,
    Index nz_rib,
    Real Lx,
    Real Ly,
    Real H_plate,
    Real t_rib,
    Real H_rib) {
  // Y coordinates: ny_half intervals on left flange, 1 rib-width interval in center, ny_half on right.
  const Real y_rib_lo = 0.5 * (Ly - t_rib);
  const Real y_rib_hi = 0.5 * (Ly + t_rib);
  std::vector<Real> y_coords;
  y_coords.reserve(static_cast<size_t>(2 * ny_half + 2));
  for (Index j = 0; j < ny_half; ++j) {
    y_coords.push_back(y_rib_lo * static_cast<Real>(j) / static_cast<Real>(ny_half));
  }
  y_coords.push_back(y_rib_lo);
  y_coords.push_back(y_rib_hi);
  for (Index j = 1; j <= ny_half; ++j) {
    y_coords.push_back(
        y_rib_hi + (Ly - y_rib_hi) * static_cast<Real>(j) / static_cast<Real>(ny_half));
  }
  const Index ny = static_cast<Index>(y_coords.size()) - 1;
  const Index j_rib = ny_half;

  // Base plate node grid: (nx+1) x (ny+1) x (nz_plate+1)
  std::vector<Real> x, y, z;
  auto plate_node = [&](Index i, Index j, Index k) -> Index {
    return (k * (ny + 1) + j) * (nx + 1) + i;
  };

  for (Index k = 0; k <= nz_plate; ++k) {
    const Real zk = H_plate * static_cast<Real>(k) / static_cast<Real>(nz_plate);
    for (Index j = 0; j <= ny; ++j) {
      for (Index i = 0; i <= nx; ++i) {
        x.push_back(Lx * static_cast<Real>(i) / static_cast<Real>(nx));
        y.push_back(y_coords[static_cast<size_t>(j)]);
        z.push_back(zk);
      }
    }
  }

  // Rib upper nodes for k_rib = 1..nz_rib, j in {j_rib, j_rib+1}, i = 0..nx.
  const Index rib_base_offset = static_cast<Index>(x.size());
  auto rib_node = [&](Index i, Index j_loc, Index k_rib) -> Index {
    if (k_rib == 0) return plate_node(i, j_rib + j_loc, nz_plate);
    return rib_base_offset + ((k_rib - 1) * 2 + j_loc) * (nx + 1) + i;
  };
  for (Index k_rib = 1; k_rib <= nz_rib; ++k_rib) {
    const Real zk = H_plate + H_rib * static_cast<Real>(k_rib) / static_cast<Real>(nz_rib);
    for (Index j_loc = 0; j_loc <= 1; ++j_loc) {
      for (Index i = 0; i <= nx; ++i) {
        x.push_back(Lx * static_cast<Real>(i) / static_cast<Real>(nx));
        y.push_back(y_coords[static_cast<size_t>(j_rib + j_loc)]);
        z.push_back(zk);
      }
    }
  }

  HybridMesh mesh;
  mesh.set_nodes(std::move(x), std::move(y), std::move(z));

  auto add_hex = [&](Index n0, Index n1, Index n2, Index n3,
                     Index n4, Index n5, Index n6, Index n7) {
    mesh.add_cell(CellType::Hex, {n0, n1, n2, n3, n4, n5, n6, n7});
  };

  for (Index k = 0; k < nz_plate; ++k) {
    for (Index j = 0; j < ny; ++j) {
      for (Index i = 0; i < nx; ++i) {
        add_hex(
            plate_node(i, j, k),
            plate_node(i + 1, j, k),
            plate_node(i + 1, j + 1, k),
            plate_node(i, j + 1, k),
            plate_node(i, j, k + 1),
            plate_node(i + 1, j, k + 1),
            plate_node(i + 1, j + 1, k + 1),
            plate_node(i, j + 1, k + 1));
      }
    }
  }

  for (Index k = 0; k < nz_rib; ++k) {
    for (Index i = 0; i < nx; ++i) {
      add_hex(
          rib_node(i, 0, k),
          rib_node(i + 1, 0, k),
          rib_node(i + 1, 1, k),
          rib_node(i, 1, k),
          rib_node(i, 0, k + 1),
          rib_node(i + 1, 0, k + 1),
          rib_node(i + 1, 1, k + 1),
          rib_node(i, 1, k + 1));
    }
  }

  mesh.register_patch("wall");
  mesh.finalize();
  return mesh;
}

// Compare two AssembledSystem CSR structures & numerical entries.
void check_assembled_parity(
    const AssembledSystem& par, const AssembledSystem& ser, Real tol = 1e-12) {
  REQUIRE(par.n_dofs == ser.n_dofs);
  REQUIRE(par.row_ptr == ser.row_ptr);
  REQUIRE(par.col_idx == ser.col_idx);
  REQUIRE(par.values.size() == ser.values.size());
  REQUIRE(par.rhs.size() == ser.rhs.size());

  Real max_k = 0.0;
  Real max_dk = 0.0;
  for (size_t i = 0; i < ser.values.size(); ++i) {
    max_k = std::max(max_k, std::abs(ser.values[i]));
    max_dk = std::max(max_dk, std::abs(par.values[i] - ser.values[i]));
  }
  REQUIRE(max_k > 0.0);
  REQUIRE(max_dk / max_k < tol);

  Real f_norm2 = 0.0;
  Real df_norm2 = 0.0;
  for (size_t i = 0; i < ser.rhs.size(); ++i) {
    const Real df = par.rhs[i] - ser.rhs[i];
    df_norm2 += df * df;
    f_norm2 += ser.rhs[i] * ser.rhs[i];
  }
  const Real rel_df = std::sqrt(df_norm2) / std::max<Real>(std::sqrt(f_norm2), 1e-30);
  REQUIRE(rel_df < tol);
}

}  // namespace

// ============================================================================
// Test 1: 3x3 BlockElasticityAMG + PCG on Thin-Wall 20:1 BLM Prism Bimetallic Strip
// ============================================================================

TEST_CASE("3x3 BlockElasticityAMG + PCG on thin-wall 20:1 BLM prism bimetallic strip",
          "[parity][fem][block_amg]") {
  // 20:1+ aspect-ratio thin-wall BLM prism strip: L = 120 mm, b = 8 mm, H = 2 mm (L/H = 60:1).
  const Real L = 0.12;
  const Real b = 0.008;
  const Real H = 0.002;
  HybridMesh mesh = make_thin_wall_blm_prism_mesh(12, 2, 1, 2, L, b, H, 1.25);

  // Confirm per-element aspect ratio >= 20:1 in BLM wall layers.
  const Real dx = L / 12.0;
  const auto& nz_coords = mesh.host_node_z();
  Real min_dz = H;
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    if (nz_coords[i] > 1e-12) min_dz = std::min(min_dz, nz_coords[i]);
  }
  REQUIRE(dx / min_dz >= 20.0);

  WarpageProblem prob;
  prob.cell_C.assign(mesh.num_cells(), make_isotropic_stiffness(3.0e9, 0.35));
  prob.cell_eps0.resize(mesh.num_cells());

  const Vec6 eps_bot = make_isotropic_strain(1.0e-5 * 100.0);
  const Vec6 eps_top = make_isotropic_strain(3.0e-5 * 100.0);
  const auto& cz = mesh.host_cell_cz();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    prob.cell_eps0[c] = (cz[c] < 0.5 * H) ? eps_bot : eps_top;
  }
  apply_minimal_cantilever_bc(mesh, prob, b, H);

  WarpageSolver solver;

  WarpageSolverOptions opts_amg;
  opts_amg.linear_solver = LinearSolverType::BlockAMG;
  opts_amg.krylov_opts.rel_tol = 1e-10;
  opts_amg.krylov_opts.max_iters = 100;
  const WarpageResult res_amg = solver.solve_linear(mesh, prob, opts_amg);

  WarpageSolverOptions opts_direct;
  opts_direct.linear_solver = LinearSolverType::SkylineLDLT;
  const WarpageResult res_ldlt = solver.solve_linear(mesh, prob, opts_direct);

  REQUIRE(res_amg.converged);
  REQUIRE(res_ldlt.converged);
  REQUIRE(res_amg.solver_used == "BlockElasticityAMG+PCG");
  REQUIRE(res_ldlt.solver_used == "RCM-Profile-LDLT");
  REQUIRE(res_amg.linear_iterations > 0);
  REQUIRE(res_amg.linear_iterations < 25);
  REQUIRE(res_amg.final_relative_residual < 1e-9);
  REQUIRE(relative_disp_diff(res_amg, res_ldlt) < 1e-8);

  const Real rel_vm_diff =
      std::abs(res_amg.max_von_mises - res_ldlt.max_von_mises) /
      std::max<Real>(res_ldlt.max_von_mises, 1e-12);
  REQUIRE(rel_vm_diff < 1e-8);

  // Verify Auto mode dispatches directly to BlockElasticityAMG+PCG (no skyline fallback).
  WarpageSolverOptions opts_auto;
  opts_auto.linear_solver = LinearSolverType::Auto;
  const WarpageResult res_auto = solver.solve_linear(mesh, prob, opts_auto);
  REQUIRE(res_auto.converged);
  REQUIRE(res_auto.solver_used == "BlockElasticityAMG+PCG");
  REQUIRE(res_auto.linear_iterations < 25);
}

// ============================================================================
// Test 2: 3x3 BlockElasticityAMG + PCG on Thin-Wall Ribbed Plate (Linear & Nonlinear)
// ============================================================================

TEST_CASE("3x3 BlockElasticityAMG + PCG on thin-wall 3D ribbed plate",
          "[parity][fem][block_amg][ribbed_plate]") {
  // 80 mm x 60 mm x 2 mm base plate with 2 mm thick x 8 mm tall longitudinal stiffening rib.
  const Real Lx = 0.08, Ly = 0.06, H_plate = 0.002, t_rib = 0.002, H_rib = 0.008;
  HybridMesh mesh = make_thin_wall_ribbed_plate_mesh(10, 3, 2, 2, Lx, Ly, H_plate, t_rib, H_rib);

  WarpageProblem prob;
  prob.cell_C.assign(mesh.num_cells(), make_isotropic_stiffness(3.2e9, 0.38));
  prob.cell_eps0.resize(mesh.num_cells());

  // Differential shrinkage across plate thickness + higher cooling shrinkage inside the rib.
  const auto& cz = mesh.host_cell_cz();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Real zc = cz[c];
    Real eps_iso = -0.005;
    if (zc < 0.5 * H_plate) {
      eps_iso = -0.0042;
    } else if (zc <= H_plate) {
      eps_iso = -0.0056;
    } else {
      eps_iso = -0.0068;  // thicker rib junction shrinks more, bowing the plate!
    }
    prob.cell_eps0[c] = make_isotropic_strain(eps_iso);
  }

  // Clamp x == 0 edge of ribbed plate.
  const auto& nx = mesh.host_node_x();
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    if (std::abs(nx[i]) <= 1e-7) {
      prob.dirichlet_bcs.push_back({i, 0, 0.0});
      prob.dirichlet_bcs.push_back({i, 1, 0.0});
      prob.dirichlet_bcs.push_back({i, 2, 0.0});
    }
  }

  WarpageSolver solver;

  WarpageSolverOptions opts_amg;
  opts_amg.linear_solver = LinearSolverType::BlockAMG;
  opts_amg.krylov_opts.rel_tol = 1e-10;
  opts_amg.krylov_opts.max_iters = 100;
  const WarpageResult res_amg = solver.solve_linear(mesh, prob, opts_amg);

  WarpageSolverOptions opts_ldlt;
  opts_ldlt.linear_solver = LinearSolverType::SkylineLDLT;
  const WarpageResult res_ldlt = solver.solve_linear(mesh, prob, opts_ldlt);

  REQUIRE(res_amg.converged);
  REQUIRE(res_ldlt.converged);
  REQUIRE(res_amg.solver_used == "BlockElasticityAMG+PCG");
  REQUIRE(res_amg.linear_iterations > 0);
  REQUIRE(res_amg.linear_iterations < 25);
  REQUIRE(res_amg.final_relative_residual < 1e-9);
  REQUIRE(res_amg.max_displacement > 1e-5);
  REQUIRE(relative_disp_diff(res_amg, res_ldlt) < 1e-8);

  // Verify BlockAMG also drives Total Lagrangian geometric nonlinear warpage cleanly.
  NonlinearSolverOptions nl_amg;
  nl_amg.base.linear_solver = LinearSolverType::BlockAMG;
  nl_amg.num_load_steps = 3;
  nl_amg.rel_force_tol = 1e-7;
  const WarpageResult res_nl_amg = solver.solve_nonlinear(mesh, prob, nl_amg);

  NonlinearSolverOptions nl_ldlt = nl_amg;
  nl_ldlt.base.linear_solver = LinearSolverType::SkylineLDLT;
  const WarpageResult res_nl_ldlt = solver.solve_nonlinear(mesh, prob, nl_ldlt);

  REQUIRE(res_nl_amg.converged);
  REQUIRE(res_nl_ldlt.converged);
  REQUIRE(res_nl_amg.solver_used == "BlockElasticityAMG+PCG");
  REQUIRE(relative_disp_diff(res_nl_amg, res_nl_ldlt) < 1e-7);
}

// ============================================================================
// Test 3: Kokkos-Parallel Element Assembly Parity (< 1e-12) vs Serial Assembly
// ============================================================================

TEST_CASE("Kokkos-parallel FEM assembly matches serial assembly to < 1e-12",
          "[parity][fem][kokkos_assembly]") {
  auto make_varied_problem = [](const HybridMesh& mesh) {
    WarpageProblem prob;
    const Index nc = mesh.num_cells();
    prob.cell_C.resize(static_cast<size_t>(nc));
    prob.cell_eps0.resize(static_cast<size_t>(nc));
    prob.cell_sigma0.resize(static_cast<size_t>(nc));

    const Mat66 C_base = make_transversely_isotropic_stiffness(9.5e9, 3.8e9, 0.32, 0.42, 2.2e9);
    for (Index c = 0; c < nc; ++c) {
      const Real theta = 0.07 * static_cast<Real>(c % 19);
      prob.cell_C[static_cast<size_t>(c)] = rotate_stiffness(C_base, rotation_z(theta));
      prob.cell_eps0[static_cast<size_t>(c)] = {
          -0.004 - 1e-4 * static_cast<Real>(c % 7),
          -0.010 - 1e-4 * static_cast<Real>(c % 5),
          -0.011,
          0.0,
          0.0,
          2e-4 * std::sin(theta),
      };
      prob.cell_sigma0[static_cast<size_t>(c)] = {
          4.0e6 * std::cos(theta),
          2.5e6 * std::sin(theta),
          0.5e6,
          0.0,
          0.0,
          1.2e6,
      };
    }
    prob.nodal_forces.push_back({mesh.num_nodes() - 1, {1.5, -0.7, 2.2}});
    return prob;
  };

  SECTION("Thin-wall BLM Prism6 mesh (MITC3 ANS + B-bar + EAS)") {
    HybridMesh mesh = make_thin_wall_blm_prism_mesh(8, 5, 1, 2, 0.08, 0.05, 0.003, 1.2);
    WarpageProblem prob = make_varied_problem(mesh);
    ElementOptions eopts;
    const AssembledSystem par =
        WarpageSolver::assemble_linear_system(mesh, prob, eopts, /*parallel=*/true);
    const AssembledSystem ser =
        WarpageSolver::assemble_linear_system(mesh, prob, eopts, /*parallel=*/false);
    check_assembled_parity(par, ser, 1e-12);

    // End-to-end linear solve parity (direct solve isolates assembly parity cleanly).
    WarpageSolver solver;
    WarpageSolverOptions o_par;
    o_par.linear_solver = LinearSolverType::SkylineLDLT;
    o_par.parallel_assembly = true;
    WarpageSolverOptions o_ser = o_par;
    o_ser.parallel_assembly = false;
    const WarpageResult r_par = solver.solve_linear(mesh, prob, o_par);
    const WarpageResult r_ser = solver.solve_linear(mesh, prob, o_ser);
    REQUIRE(r_par.converged);
    REQUIRE(r_ser.converged);
    REQUIRE(relative_disp_diff(r_par, r_ser) < 1e-12);
  }

  SECTION("Hex8 mesh (B-bar + 9-mode incompatible bending)") {
    HybridMesh mesh = make_box_hex_mesh(6, 5, 3, 0.06, 0.05, 0.004);
    WarpageProblem prob = make_varied_problem(mesh);
    ElementOptions eopts;
    const AssembledSystem par =
        WarpageSolver::assemble_linear_system(mesh, prob, eopts, /*parallel=*/true);
    const AssembledSystem ser =
        WarpageSolver::assemble_linear_system(mesh, prob, eopts, /*parallel=*/false);
    check_assembled_parity(par, ser, 1e-12);
  }

  SECTION("Tet4 mesh with nodal-averaged F-bar volumetric assembly") {
    HybridMesh mesh = make_box_tet_mesh(4, 4, 2, 0.04, 0.04, 0.004);
    WarpageProblem prob = make_varied_problem(mesh);
    ElementOptions eopts;
    eopts.tet_fbar = true;
    const AssembledSystem par =
        WarpageSolver::assemble_linear_system(mesh, prob, eopts, /*parallel=*/true);
    const AssembledSystem ser =
        WarpageSolver::assemble_linear_system(mesh, prob, eopts, /*parallel=*/false);
    check_assembled_parity(par, ser, 1e-12);

    WarpageSolver solver;
    WarpageSolverOptions o_par;
    o_par.elem_opts = eopts;
    o_par.linear_solver = LinearSolverType::SkylineLDLT;
    o_par.parallel_assembly = true;
    WarpageSolverOptions o_ser = o_par;
    o_ser.parallel_assembly = false;
    const WarpageResult r_par = solver.solve_linear(mesh, prob, o_par);
    const WarpageResult r_ser = solver.solve_linear(mesh, prob, o_ser);
    REQUIRE(r_par.converged);
    REQUIRE(r_ser.converged);
    REQUIRE(relative_disp_diff(r_par, r_ser) < 1e-12);
  }
}

// ============================================================================
// Test 4: CRIMS Bond Matrices & Exact A1..A6 Least-Squares Recovery from Coupon DOE
// ============================================================================

TEST_CASE("CRIMS Bond transformations and exact A1..A6 DOE calibration recovery",
          "[parity][fem][crims]") {
  SECTION("Bond stress/strain transformation work invariance and exact Voigt rotation parity") {
    // General 3D orthogonal rotation Q = R_z(0.57) * R_y(-0.39).
    const Mat33 Rz = rotation_z(0.57);
    const Mat33 Ry = rotation_y(-0.39);
    Mat33 Q{};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        Real s = 0.0;
        for (int k = 0; k < 3; ++k) s += Rz[r * 3 + k] * Ry[k * 3 + c];
        Q[r * 3 + c] = s;
      }
    }

    const Mat66 M_sig = bond_stress_matrix(Q);
    const Mat66 M_eps = bond_strain_matrix(Q);

    // Verify work invariance: M_sigma^T * M_eps == I_6.
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        Real s = 0.0;
        for (int k = 0; k < 6; ++k) s += M_sig[k * 6 + i] * M_eps[k * 6 + j];
        const Real expected = (i == j) ? 1.0 : 0.0;
        REQUIRE(std::abs(s - expected) < 1e-14);
      }
    }

    // Verify exact parity with elements.hpp rotate_strain / rotate_stress.
    const Vec6 eps_loc{-0.0035, -0.0112, -0.0125, 0.0004, -0.0007, 0.0011};
    const Vec6 eps_bond = mat66_vec6(M_eps, eps_loc);
    const Vec6 eps_ref = rotate_strain(eps_loc, Q);
    for (int i = 0; i < 6; ++i) {
      REQUIRE(std::abs(eps_bond[i] - eps_ref[i]) < 1e-14);
    }

    // Verify isotropic orientation tensor gives strictly isotropic shrinkage & trace invariance.
    const CRIMSCoefficients coeffs = CRIMSCoefficients::pa66_gf30();
    CRIMSLocalState st_iso;
    st_iso.volumetric_shrinkage = 0.045;
    st_iso.crystallinity = 0.30;
    st_iso.cooling_rate = 12.0;
    st_iso.packing_pressure = 60.0e6;
    st_iso.frozen_layer_fraction = 0.25;
    st_iso.orientation = OrientationTensor3D::isotropic();
    const CRIMSEvalResult r_iso = evaluate_crims(coeffs, st_iso);
    REQUIRE(r_iso.shrinkage_parallel == Approx(r_iso.shrinkage_perpendicular).margin(1e-15));
    REQUIRE(r_iso.shrinkage_parallel == Approx(r_iso.shrinkage_thickness).margin(1e-15));

    // Trace invariance under strong rotated fiber orientation.
    CRIMSLocalState st_aniso = st_iso;
    // Rotate diag(0.78, 0.17, 0.05) by Q: A = Q * diag(lam) * Q^T.
    const Real lam[3] = {0.78, 0.17, 0.05};
    Real A3[3][3]{};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        Real s = 0.0;
        for (int k = 0; k < 3; ++k) s += Q[r * 3 + k] * lam[k] * Q[c * 3 + k];
        A3[r][c] = s;
      }
    }
    st_aniso.orientation = {A3[0][0], A3[1][1], A3[2][2], A3[0][1], A3[0][2], A3[1][2]};
    const CRIMSEvalResult r_aniso = evaluate_crims(coeffs, st_aniso);
    const Real tr_iso =
        r_iso.shrinkage_parallel + r_iso.shrinkage_perpendicular + r_iso.shrinkage_thickness;
    const Real tr_aniso =
        r_aniso.shrinkage_parallel + r_aniso.shrinkage_perpendicular + r_aniso.shrinkage_thickness;
    REQUIRE(tr_aniso == Approx(tr_iso).margin(1e-14));
  }

  SECTION("Exact recovery of A1..A6 (< 1e-6) from multi-factor molding shrinkage coupon DOE") {
    const CRIMSCoefficients truth = CRIMSCoefficients::pa66_gf30();

    // 18-run DOE: 3 packing pressures x 3 thicknesses x 2 mold temperatures.
    const Real pressures[3] = {30.0e6, 60.0e6, 90.0e6};
    const Real thicknesses_mm[3] = {1.5, 2.5, 4.0};
    const Real mold_temps_C[2] = {60.0, 100.0};

    std::vector<CRIMSCouponRun> runs;
    for (int ip = 0; ip < 3; ++ip) {
      for (int ih = 0; ih < 3; ++ih) {
        for (int it = 0; it < 2; ++it) {
          const Real P = pressures[ip];
          const Real h = thicknesses_mm[ih];
          const Real Tm = mold_temps_C[it];

          CRIMSLocalState st;
          st.packing_pressure = P;
          // Physical molding trends across P, h, T_mold:
          st.volumetric_shrinkage =
              0.052 - 1.2e-10 * P + 0.0025 * (h - 2.0) + 1.0e-4 * (Tm - 60.0);
          st.cooling_rate = 32.0 / (h * h) * (1.0 - 0.003 * (Tm - 60.0));
          st.crystallinity = 0.24 + 0.03 * h + 0.0012 * (Tm - 60.0);
          st.frozen_layer_fraction = std::clamp(0.42 / h - 0.0012 * (Tm - 60.0), 0.06, 0.55);

          // Stronger shear fiber alignment in thinner walls.
          const Real a11 = std::clamp(0.84 - 0.06 * h, 0.58, 0.82);
          const Real a22 = 0.94 - a11;
          const Real a33 = 0.06;
          st.orientation = {a11, a22, a33, 0.0, 0.0, 0.0};

          const CRIMSEvalResult exact_eval = evaluate_crims(truth, st);
          CRIMSCouponRun run;
          run.state = st;
          run.measured_parallel_shrinkage = exact_eval.shrinkage_parallel;
          run.measured_perpendicular_shrinkage = exact_eval.shrinkage_perpendicular;
          runs.push_back(run);
        }
      }
    }

    CRIMSFitOptions fit_opts;
    fit_opts.ridge_lambda = 0.0;
    const CRIMSFitResult fit = fit_crims_coefficients(runs, fit_opts);

    REQUIRE(fit.converged);
    REQUIRE(fit.num_equations == 36);
    REQUIRE(fit.r_squared > 0.999999999);
    REQUIRE(fit.max_abs_error < 1e-12);
    REQUIRE(std::abs(fit.coeffs.A1 - truth.A1) < 1e-6);
    REQUIRE(std::abs(fit.coeffs.A2 - truth.A2) < 1e-6);
    REQUIRE(std::abs(fit.coeffs.A3 - truth.A3) < 1e-6);
    REQUIRE(std::abs(fit.coeffs.A4 - truth.A4) < 1e-6);
    REQUIRE(std::abs(fit.coeffs.A5 - truth.A5) < 1e-6);
    REQUIRE(std::abs(fit.coeffs.A6 - truth.A6) < 1e-6);

    // Also verify robust recovery under realistic +/-0.003% press measurement noise.
    std::vector<CRIMSCouponRun> noisy_runs = runs;
    uint64_t rng = 0x123456789ABCDEFULL;
    auto next_noise = [&]() -> Real {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      const Real u = static_cast<Real>((rng >> 11) & 0xFFFFFFFFULL) / 2147483648.0 - 1.0;
      return 3.0e-5 * u;
    };
    for (auto& r : noisy_runs) {
      r.measured_parallel_shrinkage += next_noise();
      r.measured_perpendicular_shrinkage += next_noise();
    }
    const CRIMSFitResult noisy_fit = fit_crims_coefficients(noisy_runs, fit_opts);
    REQUIRE(noisy_fit.converged);
    REQUIRE(noisy_fit.r_squared > 0.999);
    REQUIRE(noisy_fit.rmse_total < 5.0e-5);
  }
}

// ============================================================================
// Test 5: Glass-Filled PA66-GF30 CRIMS Anisotropic Warpage Plate
// ============================================================================

TEST_CASE("CRIMS glass-filled PA66-GF30 anisotropic shrinkage differential and warpage plate",
          "[parity][fem][crims][pa66_gf30]") {
  // 100 mm x 100 mm x 2.0 mm square molded PA66-GF30 plaque on thin-wall BLM prism mesh.
  const Real Lx = 0.10, Ly = 0.10, H = 0.002;
  HybridMesh mesh = make_thin_wall_blm_prism_mesh(8, 8, 1, 2, Lx, Ly, H, 1.25);
  const Index n_cells = mesh.num_cells();

  // Transversely isotropic PA66-GF30 homogenized elastic stiffness (E_L = 9.5 GPa, E_T = 4.2 GPa).
  const Mat66 C_ud = make_transversely_isotropic_stiffness(9.5e9, 4.2e9, 0.34, 0.42, 2.4e9);
  const CRIMSCoefficients crims_pa66 = CRIMSCoefficients::pa66_gf30();

  WarpageProblem prob;
  prob.cell_C.resize(static_cast<size_t>(n_cells));
  std::vector<CRIMSLocalState> states(static_cast<size_t>(n_cells));

  const auto& cz = mesh.host_cell_cz();
  for (Index c = 0; c < n_cells; ++c) {
    const Real z_rel = cz[c] / H;  // in (0, 1)
    CRIMSLocalState st;
    st.volumetric_shrinkage = 0.045;
    st.packing_pressure = 60.0e6;

    // Realistic shell-core-shell PA66-GF30 fiber orientation + mild top/bottom mold temp delta.
    const bool is_skin = (z_rel < 0.25 || z_rel > 0.75);
    if (is_skin) {
      // Skin layers strongly aligned with flow direction (+X).
      st.orientation = {0.80, 0.15, 0.05, 0.0, 0.0, 0.0};
      st.frozen_layer_fraction = (z_rel < 0.5) ? 0.28 : 0.22;
      st.crystallinity = (z_rel < 0.5) ? 0.29 : 0.34;
      st.cooling_rate = (z_rel < 0.5) ? 18.0 : 12.0;
    } else {
      // Core layers partially transverse-oriented (+Y), slower cooling, higher crystallinity.
      st.orientation = {0.35, 0.58, 0.07, 0.0, 0.0, 0.0};
      st.frozen_layer_fraction = 0.20;
      st.crystallinity = 0.35;
      st.cooling_rate = 8.0;
    }

    const PrincipalFrame frame = eigendecompose_orientation(st.orientation);
    prob.cell_C[static_cast<size_t>(c)] = rotate_stiffness(C_ud, frame.Q);
    states[static_cast<size_t>(c)] = st;
  }

  // Verify realistic PA66-GF30 skin parallel vs transverse shrinkage differential.
  const CRIMSEvalResult skin_eval = evaluate_crims(crims_pa66, states[0], &prob.cell_C[0]);
  REQUIRE(skin_eval.shrinkage_parallel > 0.0025);
  REQUIRE(skin_eval.shrinkage_parallel < 0.0055);
  REQUIRE(skin_eval.shrinkage_perpendicular > 0.0085);
  REQUIRE(skin_eval.shrinkage_perpendicular < 0.0135);
  REQUIRE(skin_eval.shrinkage_perpendicular / skin_eval.shrinkage_parallel > 2.2);
  // Constrained in-mold residual stress must be tensile (positive) along principal axes.
  REQUIRE(skin_eval.sigma_residual_global[0] > 0.0);
  REQUIRE(skin_eval.sigma_residual_global[1] > 0.0);

  // Populate per-cell global incompatible strains in parallel via Kokkos.
  std::vector<Vec6> sigma_crims;
  evaluate_crims_field(crims_pa66, states, prob.cell_eps0, &prob.cell_C, &sigma_crims);
  REQUIRE(prob.cell_eps0.size() == static_cast<size_t>(n_cells));
  REQUIRE(sigma_crims.size() == static_cast<size_t>(n_cells));

  // Solve free-ejection warpage with automatic 3-2-1 stabilization and BlockElasticityAMG + PCG.
  WarpageSolver solver;
  WarpageSolverOptions opts;
  opts.linear_solver = LinearSolverType::BlockAMG;
  opts.auto_321_stabilization = true;
  opts.krylov_opts.rel_tol = 1e-10;
  opts.krylov_opts.max_iters = 100;

  const WarpageResult res = solver.solve_linear(mesh, prob, opts);
  REQUIRE(res.converged);
  REQUIRE(res.solver_used == "BlockElasticityAMG+PCG");
  REQUIRE(res.linear_iterations < 35);

  // Measure average in-plane contraction along flow (X) vs cross-flow (Y) and out-of-plane warpage.
  const auto& nx = mesh.host_node_x();
  const auto& ny = mesh.host_node_y();
  Real sum_ux_min = 0.0, sum_ux_max = 0.0;
  int cnt_x_min = 0, cnt_x_max = 0;
  Real sum_uy_min = 0.0, sum_uy_max = 0.0;
  int cnt_y_min = 0, cnt_y_max = 0;
  Real min_uz = 1e30, max_uz = -1e30;

  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    if (std::abs(nx[i]) < 1e-7) { sum_ux_min += res.ux[i]; ++cnt_x_min; }
    if (std::abs(nx[i] - Lx) < 1e-7) { sum_ux_max += res.ux[i]; ++cnt_x_max; }
    if (std::abs(ny[i]) < 1e-7) { sum_uy_min += res.uy[i]; ++cnt_y_min; }
    if (std::abs(ny[i] - Ly) < 1e-7) { sum_uy_max += res.uy[i]; ++cnt_y_max; }
    min_uz = std::min(min_uz, res.uz[i]);
    max_uz = std::max(max_uz, res.uz[i]);
  }

  const Real shrink_x = -(sum_ux_max / cnt_x_max - sum_ux_min / cnt_x_min) / Lx;
  const Real shrink_y = -(sum_uy_max / cnt_y_max - sum_uy_min / cnt_y_min) / Ly;
  const Real out_of_plane_warpage = max_uz - min_uz;

  // Transverse (Y) contraction must be significantly larger than flow-direction (X) contraction!
  REQUIRE(shrink_x > 0.003);
  REQUIRE(shrink_y > shrink_x * 1.4);
  // Asymmetric top/bottom cooling produces measurable out-of-plane bowing (> 50 microns).
  REQUIRE(out_of_plane_warpage > 5.0e-5);
  REQUIRE(out_of_plane_warpage < 1.0e-2);

  // Verify 45-degree rotated fibers produce exact off-axis shear strain gamma_xy via Bond matrix.
  CRIMSLocalState st_45 = states[0];
  const Real c45 = std::sqrt(0.5);
  const OrientationTensor3D rot45_A{
      0.80 * c45 * c45 + 0.15 * c45 * c45,
      0.80 * c45 * c45 + 0.15 * c45 * c45,
      0.05,
      (0.80 - 0.15) * c45 * c45,
      0.0,
      0.0,
  };
  st_45.orientation = rot45_A;
  const CRIMSEvalResult eval_45 = evaluate_crims(crims_pa66, st_45);
  REQUIRE(eval_45.eps_global[0] == Approx(eval_45.eps_global[1]).margin(1e-12));
  REQUIRE(std::abs(eval_45.eps_global[5]) ==
          Approx(std::abs(eval_45.shrinkage_perpendicular - eval_45.shrinkage_parallel)).margin(1e-12));
}
