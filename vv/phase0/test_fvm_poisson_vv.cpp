#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/io/vtk_xdmf_writer.hpp>
#include <openmold/linalg/amg.hpp>
#include <openmold/linalg/fvm_diffusion.hpp>
#include <openmold/linalg/krylov.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>

using namespace openmold;
using namespace openmold::mesh;
using namespace openmold::linalg;

TEST_CASE("Tier-1 Analytical: Thin-wall shear-heating conduction on BLM prism and hybrid meshes",
          "[vv][tier1][blm]") {
  // Exact 1D analytical solution across mold thickness H:
  //   -k d^2T/dz^2 = Q,  T(0) = T_w,  T(H) = T_w
  //   => T(z) = T_w + (Q / (2 k)) * z * (H - z)
  const Real H = 0.002;
  const Real k = 0.25;
  const Real Q = 1.0e7;
  const Real Tw = 353.15;

  auto check_mesh = [&](const HybridMesh& m, const std::string& tag) {
    const int32_t zmin = m.patch_id("z_min");
    const int32_t zmax = m.patch_id("z_max");

    auto prob = assemble_fvm_poisson(
        m,
        k,
        [&](int32_t pid) { return pid == zmin || pid == zmax; },
        [&](const Vec3&, int32_t) { return Tw; },
        [&](const Vec3&) { return Q; });

    AnisotropicAMG<Real> amg(prob.A);
    SolverOptions opts;
    opts.rel_tol = 1e-12;

    View1D<Real> T("T", m.num_cells());
    View1D<Real> rhs_corr("rhs_corr", m.num_cells());
    fill(T, Tw);
    auto is_dir = [&](int32_t pid) { return pid == zmin || pid == zmax; };
    auto dir_val = [&](const Vec3&, int32_t) { return Tw; };

    auto res = solve_pcg(prob.A, prob.rhs, T, amg, opts);
    REQUIRE(res.converged);
    for (int noc = 0; noc < 2; ++noc) {
      add_nonorthogonal_correction(m, k, T, prob.rhs, rhs_corr, is_dir, dir_val);
      res = solve_pcg(prob.A, rhs_corr, T, amg, opts);
      REQUIRE(res.converged);
    }

    auto T_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, T);
    const auto& cz = m.host_cell_cz();
    const auto& vol = m.host_cell_volumes();

    Real l2_err_sq = 0.0;
    Real l2_ref_sq = 0.0;
    Real max_err = 0.0;
    const Real dT_peak = (Q / (2.0 * k)) * (0.25 * H * H);
    for (Index c = 0; c < m.num_cells(); ++c) {
      const Real z = cz[c];
      const Real T_exact = Tw + (Q / (2.0 * k)) * z * (H - z);
      const Real err = std::abs(T_h(c) - T_exact);
      l2_err_sq += err * err * vol[c];
      l2_ref_sq += (T_exact - Tw) * (T_exact - Tw) * vol[c];
      max_err = std::max(max_err, err);
    }
    const Real rel_l2 = std::sqrt(l2_err_sq / l2_ref_sq);
    std::cout << "[Tier-1 " << tag << "] iters=" << res.iterations << " rel_L2=" << rel_l2
              << " max_err=" << max_err << "K (peak dT=" << dT_peak << "K)\n";
    REQUIRE(rel_l2 < 1.5e-2);
    return T_h;
  };

  auto blm_prism = make_thin_wall_blm_prism_mesh(10, 10, 5, 4, 0.05, 0.05, H, 1.2);
  auto T_prism = check_mesh(blm_prism, "BLM-Prism");

  auto blm_hybrid = make_hybrid_blm_prism_tet_mesh(6, 6, 4, 2, 0.05, 0.05, H, 1.2);
  auto T_hybrid = check_mesh(blm_hybrid, "BLM-Hybrid-Prism+Tet");

  // Verify VTU & XDMF output writers on the hybrid BLM mesh
  std::vector<Real> vals(blm_hybrid.num_cells());
  for (Index i = 0; i < blm_hybrid.num_cells(); ++i) vals[i] = T_hybrid(i);

  const auto tmp_dir = std::filesystem::temp_directory_path() / "openmold_phase0_io_test";
  std::filesystem::create_directories(tmp_dir);
  const std::string vtu_file = (tmp_dir / "hybrid_blm.vtu").string();
  const std::string xdmf_prefix = (tmp_dir / "hybrid_blm").string();

  io::write_vtu(vtu_file, blm_hybrid, {{"Temperature_K", vals}});
  io::write_xdmf_binary(xdmf_prefix, blm_hybrid, {{"Temperature_K", vals}});

  REQUIRE(std::filesystem::exists(vtu_file));
  REQUIRE(std::filesystem::file_size(vtu_file) > 1000);
  REQUIRE(std::filesystem::exists(xdmf_prefix + ".xdmf"));
  REQUIRE(std::filesystem::exists(xdmf_prefix + ".bin"));
}

TEST_CASE("Tier-2 Spatial Convergence: 2nd-order 3D FVM Poisson convergence", "[vv][tier2]") {
  // Manufactured solution: phi(x,y,z) = sin(pi*x)*sin(pi*y)*sin(pi*z) on [0,1]^3
  // -nabla^2 phi = 3*pi^2 * sin(pi*x)*sin(pi*y)*sin(pi*z), phi = 0 on all boundaries.
  constexpr Real pi = 3.14159265358979323846;

  auto solve_grid = [&](Index n) {
    auto m = make_box_hex_mesh(n, n, n, 1.0, 1.0, 1.0);
    auto prob = assemble_fvm_poisson(
        m,
        1.0,
        [](int32_t) { return true; },
        [](const Vec3&, int32_t) { return 0.0; },
        [&](const Vec3& p) {
          return 3.0 * pi * pi * std::sin(pi * p.x) * std::sin(pi * p.y) * std::sin(pi * p.z);
        });

    AnisotropicAMG<Real> amg(prob.A);
    SolverOptions opts;
    opts.rel_tol = 1e-12;
    View1D<Real> phi("phi", m.num_cells());
    fill(phi, 0.0);
    auto res = solve_pcg(prob.A, prob.rhs, phi, amg, opts);
    REQUIRE(res.converged);
    REQUIRE(res.iterations < 15);

    auto phi_h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, phi);
    const auto& cx = m.host_cell_cx();
    const auto& cy = m.host_cell_cy();
    const auto& cz = m.host_cell_cz();
    const auto& vol = m.host_cell_volumes();

    Real err_sq = 0.0;
    for (Index c = 0; c < m.num_cells(); ++c) {
      const Real exact = std::sin(pi * cx[c]) * std::sin(pi * cy[c]) * std::sin(pi * cz[c]);
      const Real e = phi_h(c) - exact;
      err_sq += e * e * vol[c];
    }
    return std::sqrt(err_sq);
  };

  const Real e8 = solve_grid(8);
  const Real e16 = solve_grid(16);
  const Real e32 = solve_grid(32);

  const Real rate1 = std::log2(e8 / e16);
  const Real rate2 = std::log2(e16 / e32);
  std::cout << "[Tier-2 3D Poisson GCI] e8=" << e8 << " e16=" << e16 << " e32=" << e32
            << " rates=" << rate1 << ", " << rate2 << "\n";

  REQUIRE(rate1 > 1.9);
  REQUIRE(rate2 > 1.95);
}
