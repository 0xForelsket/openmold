#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/fvm_diffusion.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <utility>
#include <vector>

using namespace openmold;
using namespace openmold::mesh;
using namespace openmold::linalg;

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Assemble cell-centered FVM diffusion with spatially varying diffusivity k(x)
// using harmonic face averaging (exact flux continuity across 10^6x frozen-skin jumps).
DiffusionProblem assemble_variable_k_fvm(
    const HybridMesh& mesh,
    const std::vector<Real>& cell_k,
    const std::function<bool(int32_t)>& is_dirichlet_patch,
    const std::function<Real(const Vec3&, int32_t)>& dirichlet_value,
    const std::function<Real(const Vec3&)>& source_term) {
  const Index n_cells = mesh.num_cells();

  auto cf_off = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_face_offsets);
  auto cf_ids = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.cell_faces);
  auto f_own = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_owner);
  auto f_nei = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_neighbor);
  auto f_pat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_patch);
  auto f_dmag = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_delta_mag);
  auto f_dist = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_dist);
  auto f_cx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cx);
  auto f_cy = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cy);
  auto f_cz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mesh.face_cz);

  const auto& c_vol = mesh.host_cell_volumes();
  const auto& c_cx = mesh.host_cell_cx();
  const auto& c_cy = mesh.host_cell_cy();
  const auto& c_cz = mesh.host_cell_cz();

  std::vector<Offset> rp(static_cast<size_t>(n_cells) + 1, 0);
  std::vector<Index> ci;
  std::vector<Real> val;
  std::vector<Real> h_rhs(static_cast<size_t>(n_cells), 0.0);
  ci.reserve(static_cast<size_t>(n_cells) * 7);
  val.reserve(static_cast<size_t>(n_cells) * 7);

  std::vector<std::pair<Index, Real>> row_entries;
  row_entries.reserve(16);

  for (Index c = 0; c < n_cells; ++c) {
    row_entries.clear();
    Real diag = 0.0;
    Real rhs_c = source_term(Vec3{c_cx[static_cast<size_t>(c)], c_cy[static_cast<size_t>(c)],
                                  c_cz[static_cast<size_t>(c)]}) *
                 c_vol[static_cast<size_t>(c)];

    for (Offset k = cf_off(c); k < cf_off(c + 1); ++k) {
      const Index fid = cf_ids(k);
      const Index own = f_own(fid);
      const Index nei = f_nei(fid);
      const Real geom = f_dmag(fid) / std::max(f_dist(fid), 1e-30);

      if (nei >= 0) {
        const Index other = (own == c) ? nei : own;
        const Real kc = cell_k[static_cast<size_t>(c)];
        const Real ko = cell_k[static_cast<size_t>(other)];
        const Real k_face = (2.0 * kc * ko) / std::max(kc + ko, 1e-300);
        const Real trans = k_face * geom;
        diag += trans;
        row_entries.push_back({other, -trans});
      } else {
        const int32_t pid = f_pat(fid);
        if (is_dirichlet_patch(pid)) {
          const Real trans = cell_k[static_cast<size_t>(c)] * geom;
          const Real phi_b = dirichlet_value(Vec3{f_cx(fid), f_cy(fid), f_cz(fid)}, pid);
          diag += trans;
          rhs_c += trans * phi_b;
        }
      }
    }

    row_entries.push_back({c, diag});
    std::sort(row_entries.begin(), row_entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    for (const auto& [col, v] : row_entries) {
      if (!ci.empty() && static_cast<Offset>(ci.size()) > rp[static_cast<size_t>(c)] &&
          ci.back() == col) {
        val.back() += v;
      } else {
        ci.push_back(col);
        val.push_back(v);
      }
    }
    rp[static_cast<size_t>(c) + 1] = static_cast<Offset>(ci.size());
    h_rhs[static_cast<size_t>(c)] = rhs_c;
  }

  DiffusionProblem prob;
  prob.A = CSRMatrix<Real>::from_host(n_cells, n_cells, rp, ci, val);
  prob.rhs = View1D<Real>("var_k_rhs", n_cells);
  auto rhs_m = Kokkos::create_mirror_view(prob.rhs);
  for (Index c = 0; c < n_cells; ++c) rhs_m(c) = h_rhs[static_cast<size_t>(c)];
  Kokkos::deep_copy(prob.rhs, rhs_m);
  return prob;
}

std::vector<Real> make_frozen_skin_mobility(
    const HybridMesh& mesh,
    Real H,
    Real skin_frac,
    Real contrast,
    Real x_grad = 0.0,
    Real scale = 1.0) {
  const Index n = mesh.num_cells();
  const auto& cx = mesh.host_cell_cx();
  const auto& cz = mesh.host_cell_cz();
  std::vector<Real> k(static_cast<size_t>(n), 1.0);
  const Real eps = 0.03 * H;
  for (Index c = 0; c < n; ++c) {
    const Real dist_wall = std::min(cz[static_cast<size_t>(c)], H - cz[static_cast<size_t>(c)]);
    const Real local_skin = skin_frac * H * (1.0 + x_grad * (cx[static_cast<size_t>(c)] / 0.10));
    const Real s = 0.5 * (1.0 + std::tanh((dist_wall - local_skin) / eps));
    const Real log_k = (1.0 - s) * (-std::log10(contrast));
    k[static_cast<size_t>(c)] = scale * std::pow(10.0, log_k);
  }
  return k;
}

}  // namespace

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

TEST_CASE(
    "Lottes 4th-Kind Chebyshev smoother satisfies exact minimax polynomial (Theorem E)",
    "[linalg][smoother][lottes]") {
  // 1D SPD tridiagonal test matrix with known eigenvalues in (0, 2):
  // diagonal = 2, off-diagonal = -1 -> D^{-1} A has Gershgorin bound lambda_hat = 2.0.
  const Index n = 64;
  std::vector<Offset> rp(static_cast<size_t>(n) + 1, 0);
  std::vector<Index> ci;
  std::vector<Real> vals;
  for (Index i = 0; i < n; ++i) {
    if (i > 0) {
      ci.push_back(i - 1);
      vals.push_back(-1.0);
    }
    ci.push_back(i);
    vals.push_back(2.0);
    if (i + 1 < n) {
      ci.push_back(i + 1);
      vals.push_back(-1.0);
    }
    rp[static_cast<size_t>(i) + 1] = static_cast<Offset>(ci.size());
  }
  auto A = CSRMatrix<Real>::from_host(n, n, rp, ci, vals);

  // Verify exact degree-2 polynomial p_2(x) = 1 - 4x + (16/5) x^2 on eigenmode
  // e_k(i) = sin(pi * k * (i+1) / (n+1)), where x = sin^2(pi * k / (2*(n+1))) in (0, 1).
  LottesChebyshevSmoother<Real> sm2(A, 2, true);
  REQUIRE(sm2.lambda_max() == Catch::Approx(2.0).margin(1e-12));

  const Real pi = 3.14159265358979323846;
  View1D<Real> rhs("rhs", n), x("x", n);
  fill(rhs, 0.0);
  auto x_h = Kokkos::create_mirror_view(x);
  for (int mode : {1, 8, 32, 60}) {
    const Real s = std::sin(0.5 * pi * mode / static_cast<Real>(n + 1));
    const Real x_eig = s * s;  // lambda(D^{-1}A) / lambda_hat
    const Real p2_exact = 1.0 - 4.0 * x_eig + (16.0 / 5.0) * x_eig * x_eig;
    REQUIRE(x_eig * p2_exact * p2_exact <= (1.0 / 25.0) + 1e-15);

    for (Index i = 0; i < n; ++i) {
      x_h(i) = std::sin(pi * mode * static_cast<Real>(i + 1) / static_cast<Real>(n + 1));
    }
    Kokkos::deep_copy(x, x_h);
    sm2.smooth(rhs, x, false);
    auto out_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, x);
    for (Index i = 0; i < n; ++i) {
      const Real expected =
          p2_exact * std::sin(pi * mode * static_cast<Real>(i + 1) / static_cast<Real>(n + 1));
      REQUIRE(out_h(i) == Catch::Approx(expected).margin(1e-12));
    }
  }

  // Verify in-place update_values() on rescaled matrix preserves exact SPD preconditioning.
  for (auto& v : vals) v *= 5.0;
  auto A_scaled = CSRMatrix<Real>::from_host(n, n, rp, ci, vals);
  sm2.update_values(A_scaled);
  REQUIRE(sm2.lambda_max() == Catch::Approx(2.0).margin(1e-12));
  fill(rhs, 1.0);
  fill(x, 0.0);
  SolverOptions sopts;
  sopts.rel_tol = 1e-10;
  sopts.max_iters = 200;
  auto sr = solve_pcg(A_scaled, rhs, x, sm2, sopts);
  REQUIRE(sr.converged);
}

TEST_CASE(
    "Lottes 4th-kind Chebyshev + Notay K-cycle beats/matches V-cycle on 67:1 and 100:1 BLM 1e6x frozen skin",
    "[linalg][amg][kcycle][lottes]") {
  SolverOptions sopts;
  sopts.rel_tol = 1e-10;
  sopts.max_iters = 100;

  auto run_comparison = [&](const char* label,
                            Index nx,
                            Index ny,
                            Real lx,
                            Real ly,
                            Real H,
                            Real contrast,
                            Real skin_frac) {
    auto mesh = make_thin_wall_blm_prism_mesh(nx, ny, 4, 2, lx, ly, H, 1.3);
    const int32_t pid_xmin = mesh.patch_id("x_min");
    const int32_t pid_xmax = mesh.patch_id("x_max");
    auto k_cell = (contrast > 1.0)
                      ? make_frozen_skin_mobility(mesh, H, skin_frac, contrast, 0.25)
                      : std::vector<Real>(static_cast<size_t>(mesh.num_cells()), 1.0);

    auto prob = assemble_variable_k_fvm(
        mesh,
        k_cell,
        [&](int32_t pid) { return pid == pid_xmin || pid == pid_xmax; },
        [&](const Vec3&, int32_t pid) { return (pid == pid_xmin) ? 100.0 : 0.0; },
        [](const Vec3&) { return 500.0; });

    // 1. Legacy baseline: V-cycle SA-AMG + 1st-kind Chebyshev (15 power iters) + PCG.
    AMGOptions v_opts;
    v_opts.cycle_type = CycleType::VCycle;
    v_opts.use_lottes_chebyshev = false;
    v_opts.smooth_prolongation = true;
    v_opts.smoother_degree = 2;

    Kokkos::fence();
    auto t0 = SteadyClock::now();
    AnisotropicAMG<Real> amg_v(prob.A, v_opts);
    Kokkos::fence();
    auto t1 = SteadyClock::now();
    View1D<Real> x_v("x_v", mesh.num_cells());
    fill(x_v, 0.0);
    auto r_v = solve_pcg(prob.A, prob.rhs, x_v, amg_v, sopts);
    Kokkos::fence();
    auto t2 = SteadyClock::now();

    // 2. Default upgraded SA-AMG: Notay K-cycle + Lottes 4th-kind Chebyshev + auto-FCG.
    AMGOptions k_sa_opts;
    k_sa_opts.cycle_type = CycleType::KCycle;
    k_sa_opts.use_lottes_chebyshev = true;
    k_sa_opts.smooth_prolongation = true;
    k_sa_opts.smoother_degree = 2;

    Kokkos::fence();
    auto t3 = SteadyClock::now();
    AnisotropicAMG<Real> amg_ksa(prob.A, k_sa_opts);
    Kokkos::fence();
    auto t4 = SteadyClock::now();
    View1D<Real> x_ksa("x_ksa", mesh.num_cells());
    fill(x_ksa, 0.0);
    auto r_ksa = solve_pcg(prob.A, prob.rhs, x_ksa, amg_ksa, sopts);
    Kokkos::fence();
    auto t5 = SteadyClock::now();

    // 3. Notay AGMG K-cycle (unsmoothed boolean P_0) + Lottes 4th-kind Chebyshev + FCG(5).
    AMGOptions k_agmg_opts;
    k_agmg_opts.cycle_type = CycleType::KCycle;
    k_agmg_opts.use_lottes_chebyshev = true;
    k_agmg_opts.smooth_prolongation = false;
    k_agmg_opts.smoother_degree = 2;

    Kokkos::fence();
    auto t6 = SteadyClock::now();
    AnisotropicAMG<Real> amg_agmg(prob.A, k_agmg_opts);
    Kokkos::fence();
    auto t7 = SteadyClock::now();
    View1D<Real> x_agmg("x_agmg", mesh.num_cells());
    fill(x_agmg, 0.0);
    auto r_agmg = solve_fcg(prob.A, prob.rhs, x_agmg, amg_agmg, sopts, 5);
    Kokkos::fence();
    auto t8 = SteadyClock::now();

    View1D<Real> d1("d1", mesh.num_cells()), d2("d2", mesh.num_cells());
    waxpby(1.0, x_v, -1.0, x_ksa, d1);
    waxpby(1.0, x_v, -1.0, x_agmg, d2);
    const Real err_ksa = l2_norm(d1) / std::max(l2_norm(x_v), 1e-30);
    const Real err_agmg = l2_norm(d2) / std::max(l2_norm(x_v), 1e-30);

    std::cout << "[" << label << "] cells=" << mesh.num_cells()
              << " | V(Cheb1): it=" << r_v.iterations << " C_op=" << amg_v.operator_complexity()
              << " su=" << elapsed_ms(t0, t1) << "ms so=" << elapsed_ms(t1, t2) << "ms"
              << " | K-SA(Lottes): it=" << r_ksa.iterations
              << " su=" << elapsed_ms(t3, t4) << "ms so=" << elapsed_ms(t4, t5) << "ms"
              << " | K-AGMG(Lottes): it=" << r_agmg.iterations
              << " C_op=" << amg_agmg.operator_complexity()
              << " su=" << elapsed_ms(t6, t7) << "ms so=" << elapsed_ms(t7, t8) << "ms\n";

    REQUIRE(r_v.converged);
    REQUIRE(r_ksa.converged);
    REQUIRE(r_agmg.converged);
    REQUIRE(r_ksa.iterations < 15);
    REQUIRE(r_agmg.iterations < 15);
    REQUIRE(r_ksa.iterations <= r_v.iterations);
    REQUIRE(amg_agmg.operator_complexity() < amg_v.operator_complexity());
    REQUIRE(err_ksa < 1e-9);
    REQUIRE(err_agmg < 1e-9);
  };

  run_comparison("BLM 67:1 Homogeneous", 24, 24, 0.10, 0.10, 0.0015, 1.0, 0.0);
  run_comparison("BLM 100:1 FrozenSkin 1e6x", 24, 24, 0.12, 0.12, 0.0012, 1e6, 0.18);
}

TEST_CASE(
    "Two-Tier Recycled AMG update_values() gives exact solution with massive setup speedup and safe fallback",
    "[linalg][amg][recycle]") {
  // 100:1 BLM frozen-skin transient sequence (10 steps of smooth viscosity/skin drift).
  auto mesh = make_thin_wall_blm_prism_mesh(20, 20, 4, 2, 0.10, 0.10, 0.0010, 1.3);
  const int32_t pid_xmin = mesh.patch_id("x_min");
  const int32_t pid_xmax = mesh.patch_id("x_max");

  const int n_steps = 10;
  std::vector<DiffusionProblem> seq(static_cast<size_t>(n_steps));
  for (int t = 0; t < n_steps; ++t) {
    const Real f = static_cast<Real>(t) / static_cast<Real>(n_steps - 1);
    const Real skin = 0.14 + 0.02 * f;
    const Real contrast = 1e5 * std::pow(1.5, f);
    auto k_cell = make_frozen_skin_mobility(mesh, 0.0010, skin, contrast, 0.20, 1.0 + 0.25 * f);
    seq[static_cast<size_t>(t)] = assemble_variable_k_fvm(
        mesh,
        k_cell,
        [&](int32_t pid) { return pid == pid_xmin || pid == pid_xmax; },
        [&](const Vec3&, int32_t pid) { return (pid == pid_xmin) ? (100.0 + 5.0 * f) : 0.0; },
        [f](const Vec3&) { return 500.0 * (1.0 - 0.2 * f); });
  }

  SolverOptions sopts;
  sopts.rel_tol = 1e-11;
  sopts.max_iters = 100;

  // Baseline: rebuild legacy V-cycle SA-AMG every timestep.
  AMGOptions base_opts;
  base_opts.cycle_type = CycleType::VCycle;
  base_opts.use_lottes_chebyshev = false;
  base_opts.smooth_prolongation = true;

  double base_setup_ms = 0.0;
  std::vector<View1D<Real>> refs(static_cast<size_t>(n_steps));
  for (int t = 0; t < n_steps; ++t) {
    Kokkos::fence();
    auto a = SteadyClock::now();
    AnisotropicAMG<Real> amg_ref(seq[static_cast<size_t>(t)].A, base_opts);
    Kokkos::fence();
    auto b = SteadyClock::now();
    base_setup_ms += elapsed_ms(a, b);
    refs[static_cast<size_t>(t)] = View1D<Real>("ref", mesh.num_cells());
    fill(refs[static_cast<size_t>(t)], 0.0);
    auto sr = solve_pcg(
        seq[static_cast<size_t>(t)].A, seq[static_cast<size_t>(t)].rhs,
        refs[static_cast<size_t>(t)], amg_ref, sopts);
    REQUIRE(sr.converged);
  }

  // Recycled Two-Tier Notay AGMG K-cycle + Lottes Cheb4: 1 full build + 9 update_values() calls!
  AMGOptions rec_opts;
  rec_opts.cycle_type = CycleType::KCycle;
  rec_opts.use_lottes_chebyshev = true;
  rec_opts.smooth_prolongation = false;

  Kokkos::fence();
  auto t_init0 = SteadyClock::now();
  AnisotropicAMG<Real> amg_rec(seq[0].A, rec_opts);
  Kokkos::fence();
  auto t_init1 = SteadyClock::now();
  double rec_setup_ms = elapsed_ms(t_init0, t_init1);
  double rec_update_only_ms = 0.0;

  Real max_rel_diff = 0.0;
  int max_iters = 0;
  for (int t = 0; t < n_steps; ++t) {
    if (t > 0) {
      Kokkos::fence();
      auto u0 = SteadyClock::now();
      amg_rec.update_values(seq[static_cast<size_t>(t)].A);
      Kokkos::fence();
      auto u1 = SteadyClock::now();
      rec_update_only_ms += elapsed_ms(u0, u1);
      rec_setup_ms += elapsed_ms(u0, u1);
    }
    View1D<Real> x("x_rec", mesh.num_cells());
    fill(x, 0.0);
    auto sr = solve_pcg(seq[static_cast<size_t>(t)].A, seq[static_cast<size_t>(t)].rhs, x, amg_rec, sopts);
    REQUIRE(sr.converged);
    REQUIRE(sr.iterations < 15);
    max_iters = std::max(max_iters, sr.iterations);

    View1D<Real> diff("d_rec", mesh.num_cells());
    waxpby(1.0, refs[static_cast<size_t>(t)], -1.0, x, diff);
    const Real rel_diff = l2_norm(diff) / std::max(l2_norm(refs[static_cast<size_t>(t)]), 1e-30);
    max_rel_diff = std::max(max_rel_diff, rel_diff);
  }

  const double setup_speedup = base_setup_ms / std::max(rec_setup_ms, 1e-6);
  std::cout << "[Recycled AMG 10-step] base_setup=" << base_setup_ms
            << "ms rec_setup=" << rec_setup_ms << "ms (updates_only=" << rec_update_only_ms
            << "ms) speedup=" << setup_speedup << "x max_iters=" << max_iters
            << " max_rel_diff=" << max_rel_diff << "\n";

  REQUIRE(amg_rec.num_full_builds() == 1);
  REQUIRE(amg_rec.num_value_updates() == n_steps - 1);
  REQUIRE(max_rel_diff < 1e-10);
  REQUIRE(setup_speedup > 4.0);

  // Automatic full-rebuild fallback test 1: changed matrix size / sparsity pattern.
  auto m_small = make_box_hex_mesh(6, 6, 4, 1.0, 1.0, 1.0);
  auto prob_small = assemble_fvm_poisson(
      m_small,
      1.0,
      [](int32_t) { return true; },
      [](const Vec3& p, int32_t) { return p.x + p.y; },
      [](const Vec3&) { return 1.0; });
  const int builds_before = amg_rec.num_full_builds();
  amg_rec.update_values(prob_small.A);
  REQUIRE(amg_rec.num_full_builds() == builds_before + 1);
  View1D<Real> x_small("x_small", m_small.num_cells());
  fill(x_small, 0.0);
  auto sr_small = solve_pcg(prob_small.A, prob_small.rhs, x_small, amg_rec, sopts);
  REQUIRE(sr_small.converged);
  REQUIRE(sr_small.iterations < 15);

  // Automatic full-rebuild fallback test 2: same sparsity pattern, flipped strong-edge anisotropy.
  const Index n_flip = m_small.num_cells();
  auto rp_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, prob_small.A.row_ptr);
  auto ci_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, prob_small.A.col_idx);
  auto val_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, prob_small.A.values);
  std::vector<Offset> rp_f(rp_m.extent(0));
  std::vector<Index> ci_f(ci_m.extent(0));
  std::vector<Real> val_f(val_m.extent(0));
  for (size_t i = 0; i < rp_f.size(); ++i) rp_f[i] = rp_m(i);
  for (size_t i = 0; i < ci_f.size(); ++i) {
    ci_f[i] = ci_m(i);
    val_f[i] = val_m(i);
  }
  // Strongly boost x-direction couplings and weaken z-direction couplings on the exact same pattern.
  const auto& cx = m_small.host_cell_cx();
  const auto& cz = m_small.host_cell_cz();
  for (Index i = 0; i < n_flip; ++i) {
    Real diag_sum = 0.0;
    Offset diag_k = rp_f[static_cast<size_t>(i)];
    for (Offset k = rp_f[static_cast<size_t>(i)]; k < rp_f[static_cast<size_t>(i) + 1]; ++k) {
      const Index j = ci_f[static_cast<size_t>(k)];
      if (j == i) {
        diag_k = k;
      } else {
        const Real dx = std::abs(cx[static_cast<size_t>(j)] - cx[static_cast<size_t>(i)]);
        const Real dz = std::abs(cz[static_cast<size_t>(j)] - cz[static_cast<size_t>(i)]);
        const Real factor = (dz > dx) ? 1e4 : 1e-2;
        val_f[static_cast<size_t>(k)] *= factor;
        diag_sum += -val_f[static_cast<size_t>(k)];
      }
    }
    val_f[static_cast<size_t>(diag_k)] = diag_sum + 1.0;
  }
  auto A_aniso = CSRMatrix<Real>::from_host(n_flip, n_flip, rp_f, ci_f, val_f);
  const int builds_before_flip = amg_rec.num_full_builds();
  amg_rec.update_values(A_aniso);
  REQUIRE(amg_rec.num_full_builds() == builds_before_flip + 1);
  View1D<Real> x_aniso("x_aniso", n_flip);
  fill(x_aniso, 0.0);
  auto sr_aniso = solve_pcg(A_aniso, prob_small.rhs, x_aniso, amg_rec, sopts);
  REQUIRE(sr_aniso.converged);
  REQUIRE(sr_aniso.iterations < 15);
}

TEST_CASE(
    "MixedPrecisionAMG nullspace-preserving max-entry scaling prevents FP32 overflow/underflow",
    "[linalg][amg][mixed_precision]") {
  auto mesh = make_thin_wall_blm_prism_mesh(16, 16, 4, 2, 0.10, 0.10, 0.0012, 1.3);
  const int32_t pid_xmin = mesh.patch_id("x_min");
  const int32_t pid_xmax = mesh.patch_id("x_max");

  SolverOptions sopts;
  sopts.rel_tol = 1e-10;
  sopts.abs_tol = 0.0;
  sopts.max_iters = 100;

  AMGOptions opts;
  opts.cycle_type = CycleType::KCycle;
  opts.use_lottes_chebyshev = true;
  opts.smooth_prolongation = false;

  // Test both extreme overflow (max |A_ij| ~ 2e39 > FP32 max 3.4e38) and extreme underflow scale.
  for (Real scale : {1e40, 1e-28}) {
    auto k_cell = make_frozen_skin_mobility(mesh, 0.0012, 0.18, 1e6, 0.2, scale);
    auto prob = assemble_variable_k_fvm(
        mesh,
        k_cell,
        [&](int32_t pid) { return pid == pid_xmin || pid == pid_xmax; },
        [&](const Vec3&, int32_t pid) { return (pid == pid_xmin) ? 100.0 : 0.0; },
        [scale](const Vec3&) { return 500.0 * scale; });

    AnisotropicAMG<Real> amg64(prob.A, opts);
    View1D<Real> x64("mp_x64", mesh.num_cells());
    fill(x64, 0.0);
    auto r64 = solve_pcg(prob.A, prob.rhs, x64, amg64, sopts);
    REQUIRE(r64.converged);
    REQUIRE(r64.iterations > 0);

    MixedPrecisionAMG mp_amg(prob.A, opts);
    View1D<Real> x_mp("mp_x32", mesh.num_cells());
    fill(x_mp, 0.0);
    auto r_mp = solve_fgmres(prob.A, prob.rhs, x_mp, mp_amg, sopts);

    View1D<Real> diff("mp_diff", mesh.num_cells());
    waxpby(1.0, x64, -1.0, x_mp, diff);
    const Real rel_diff = l2_norm(diff) / std::max(l2_norm(x64), 1e-30);

    std::cout << "[Scaled MP-AMG scale=" << scale << "] factor=" << mp_amg.scale_factor()
              << " FP64_it=" << r64.iterations << " MP_FGMRES_it=" << r_mp.iterations
              << " rel_diff=" << rel_diff << "\n";

    REQUIRE(r_mp.converged);
    REQUIRE(r_mp.iterations > 0);
    REQUIRE(r_mp.iterations < 15);
    REQUIRE(rel_diff < 1e-8);
  }
}
