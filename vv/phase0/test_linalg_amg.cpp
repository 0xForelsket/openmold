#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/fvm_diffusion.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <cmath>
#include <iostream>

using namespace openmold;
using namespace openmold::mesh;
using namespace openmold::linalg;

TEST_CASE("BSR 3x3 block sparse matrix SpMV exactness", "[linalg][bsr]") {
  // 2x2 block diagonal + off-diagonal coupling (6 DOFs total)
  std::vector<Offset> rp{0, 2, 4};
  std::vector<Index> ci{0, 1, 0, 1};
  std::vector<Real> vals{
      // Block (0,0) = 2*I
      2, 0, 0, 0, 2, 0, 0, 0, 2,
      // Block (0,1) = -I
      -1, 0, 0, 0, -1, 0, 0, 0, -1,
      // Block (1,0) = -I
      -1, 0, 0, 0, -1, 0, 0, 0, -1,
      // Block (1,1) = 3*I
      3, 0, 0, 0, 3, 0, 0, 0, 3};

  auto B = BSRMatrix<Real, 3>::from_host(2, 2, rp, ci, vals);
  View1D<Real> x("x", 6), y("y", 6);
  auto x_h = Kokkos::create_mirror_view(x);
  for (int i = 0; i < 6; ++i) x_h(i) = static_cast<Real>(i + 1);
  Kokkos::deep_copy(x, x_h);

  B.spmv(x, y);
  auto y_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, y);
  // Row 0..2: 2*[1,2,3] - [4,5,6] = [-2, -1, 0]
  REQUIRE(y_h(0) == Catch::Approx(-2.0));
  REQUIRE(y_h(1) == Catch::Approx(-1.0));
  REQUIRE(y_h(2) == Catch::Approx(0.0));
  // Row 3..5: -[1,2,3] + 3*[4,5,6] = [11, 13, 15]
  REQUIRE(y_h(3) == Catch::Approx(11.0));
  REQUIRE(y_h(4) == Catch::Approx(13.0));
  REQUIRE(y_h(5) == Catch::Approx(15.0));
}

TEST_CASE("Krylov solvers (PCG, BiCGSTAB, FGMRES) agree on non-trivial system", "[linalg][krylov]") {
  auto m = make_box_hex_mesh(10, 10, 8, 1.0, 1.0, 1.0);
  auto prob = assemble_fvm_poisson(
      m,
      1.0,
      [](int32_t) { return true; },
      [](const Vec3& p, int32_t) { return p.x + 2.0 * p.y - p.z; },
      [](const Vec3& p) { return std::sin(3.141592653589793 * p.x); });

  AMGOptions amg_opts;
  AnisotropicAMG<Real> amg(prob.A, amg_opts);

  SolverOptions opts;
  opts.rel_tol = 1e-11;
  opts.max_iters = 200;

  View1D<Real> x_pcg("x_pcg", m.num_cells());
  View1D<Real> x_bicg("x_bicg", m.num_cells());
  View1D<Real> x_fgmres("x_fgmres", m.num_cells());
  fill(x_pcg, 0.0);
  fill(x_bicg, 0.0);
  fill(x_fgmres, 0.0);

  auto r_pcg = solve_pcg(prob.A, prob.rhs, x_pcg, amg, opts);
  auto r_bicg = solve_bicgstab(prob.A, prob.rhs, x_bicg, amg, opts);
  auto r_fgmres = solve_fgmres(prob.A, prob.rhs, x_fgmres, amg, opts);

  REQUIRE(r_pcg.converged);
  REQUIRE(r_bicg.converged);
  REQUIRE(r_fgmres.converged);
  REQUIRE(r_pcg.iterations < 15);
  REQUIRE(r_fgmres.iterations < 15);

  View1D<Real> diff("diff", m.num_cells());
  waxpby(1.0, x_pcg, -1.0, x_bicg, diff);
  REQUIRE(l2_norm(diff) / l2_norm(x_pcg) < 1e-10);
  waxpby(1.0, x_pcg, -1.0, x_fgmres, diff);
  REQUIRE(l2_norm(diff) / l2_norm(x_pcg) < 1e-10);
}

TEST_CASE(
    "Phase 0 Exit Gate: Anisotropic 50:1 thin-wall BLM prism AMG converges in < 20 iterations",
    "[linalg][amg][blm][exit_gate]") {
  // Thin-walled injection molded plate: 100mm x 100mm x 1.5mm.
  // dx = 5mm, wall-adjacent prism dz ~ 0.075mm -> aspect ratio ~ 67:1!
  // Boundary condition: Dirichlet only on x_min (gate) and x_max (far end), adiabatic walls
  // (hardest possible elliptic problem: strong wall-normal coupling + long in-plane diffusion!).
  auto run_case = [](Index nx, Index ny) {
    auto m = make_thin_wall_blm_prism_mesh(nx, ny, 4, 2, 0.10, 0.10, 0.0015, 1.3);
    const int32_t pid_xmin = m.patch_id("x_min");
    const int32_t pid_xmax = m.patch_id("x_max");

    auto prob = assemble_fvm_poisson(
        m,
        1.0,
        [&](int32_t pid) { return pid == pid_xmin || pid == pid_xmax; },
        [&](const Vec3&, int32_t pid) { return (pid == pid_xmin) ? 100.0 : 0.0; },
        [](const Vec3&) { return 500.0; });

    AMGOptions amg_opts;
    amg_opts.strength_threshold = 0.25;
    amg_opts.double_pairwise = true;
    amg_opts.smooth_prolongation = true;
    amg_opts.smoother_degree = 2;

    SolverOptions sopts;
    sopts.rel_tol = 1e-10;
    sopts.max_iters = 100;

    AnisotropicAMG<Real> amg64(prob.A, amg_opts);
    View1D<Real> x64("x64", m.num_cells());
    fill(x64, 0.0);
    auto res64 = solve_pcg(prob.A, prob.rhs, x64, amg64, sopts);

    // Mixed-Precision FP32 AMG inside FP64 FGMRES!
    MixedPrecisionAMG amg32(prob.A, amg_opts);
    View1D<Real> x_mp("x_mp", m.num_cells());
    fill(x_mp, 0.0);
    auto res_mp = solve_fgmres(prob.A, prob.rhs, x_mp, amg32, sopts);

    View1D<Real> diff("diff", m.num_cells());
    waxpby(1.0, x64, -1.0, x_mp, diff);
    const Real rel_diff = l2_norm(diff) / std::max(l2_norm(x64), 1e-30);

    std::cout << "[BLM 67:1 AMG] cells=" << m.num_cells() << " levels=" << amg64.num_levels()
              << " op_cx=" << amg64.operator_complexity() << " FP64_PCG_iters=" << res64.iterations
              << " MP_FGMRES_iters=" << res_mp.iterations << " rel_diff=" << rel_diff << "\n";

    REQUIRE(res64.converged);
    REQUIRE(res64.iterations < 20);
    REQUIRE(res_mp.converged);
    REQUIRE(res_mp.iterations < 20);
    REQUIRE(rel_diff < 1e-8);
    return std::make_pair(res64.iterations, res_mp.iterations);
  };

  auto [it_coarse_64, it_coarse_mp] = run_case(12, 12);
  auto [it_fine_64, it_fine_mp] = run_case(24, 24);
  // Mesh-independent convergence check: refining 4x in cells keeps iterations tightly bounded!
  REQUIRE(it_fine_64 <= it_coarse_64 + 4);
  REQUIRE(it_fine_mp <= it_coarse_mp + 4);
}
