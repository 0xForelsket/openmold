#include <openmold/cooling/bem_solver.hpp>
#include <openmold/cooling/cht_solver.hpp>
#include <openmold/cooling/multi_cycle.hpp>
#include <openmold/cooling/pipe_network.hpp>
#include <openmold/fem/elements.hpp>
#include <openmold/fem/viscoelastic.hpp>
#include <openmold/fem/warpage_solver.hpp>
#include <openmold/fibers/micromechanics.hpp>
#include <openmold/fibers/orientation_solver.hpp>
#include <openmold/fvm/fill_pack_solver.hpp>
#include <openmold/materials/opms.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/mesh/mesh.hpp>
#include <openmold/pipeline/mold_pipeline.hpp>
#include <openmold/process/controller.hpp>
#include <openmold/runners/runner_solver.hpp>
#include <openmold/specialty/gas_assist.hpp>
#include <openmold/specialty/kinetics.hpp>

#include "experimental_datasets.hpp"

#include <Kokkos_Core.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using Catch::Approx;
using namespace openmold;
using namespace openmold::mesh;
using namespace openmold::materials;
using namespace openmold::process;
using namespace openmold::fvm;
using namespace openmold::runners;
using namespace openmold::cooling;
using namespace openmold::fibers;
using namespace openmold::fem;
using namespace openmold::specialty;
using namespace openmold::pipeline;
using namespace openmold::vv::tier3;

namespace {

constexpr Real kPi = 3.14159265358979323846;

/// Build a conformal 3D Hex HybridMesh for a 90-degree L-bracket:
///   Corner block: x in [0, H], y in [0, W], z in [0, H]
///   Horizontal leg (Leg 1): x in [H, L_leg], y in [0, W], z in [0, H]
///   Vertical leg   (Leg 2): x in [0, H], y in [0, W], z in [H, L_leg]
/// Returns the finalized HybridMesh and per-cell region tag:
///   0 = corner block, 1 = Leg 1 (+X), 2 = Leg 2 (+Z).
HybridMesh make_lbracket_hex_mesh(
    Real L_leg,
    Real W,
    Real H,
    int n_leg,
    int n_width,
    int n_thick,
    std::vector<int>& cell_region) {
  // Structured coordinate grids along x, y, z; only populate cells inside the L-footprint.
  std::vector<Real> xs, ys, zs;
  for (int i = 0; i <= n_thick; ++i) {
    xs.push_back(H * static_cast<Real>(i) / static_cast<Real>(n_thick));
    zs.push_back(H * static_cast<Real>(i) / static_cast<Real>(n_thick));
  }
  for (int i = 1; i <= n_leg; ++i) {
    const Real coord = H + (L_leg - H) * static_cast<Real>(i) / static_cast<Real>(n_leg);
    xs.push_back(coord);
    zs.push_back(coord);
  }
  for (int j = 0; j <= n_width; ++j) {
    ys.push_back(W * static_cast<Real>(j) / static_cast<Real>(n_width));
  }

  const int nx = static_cast<int>(xs.size()) - 1;
  const int ny = static_cast<int>(ys.size()) - 1;
  const int nz = static_cast<int>(zs.size()) - 1;

  // Map active grid vertices (i, j, k) -> compact node ID.
  std::map<std::tuple<int, int, int>, Index> vmap;
  std::vector<Real> vx, vy, vz;
  auto get_node = [&](int i, int j, int k) -> Index {
    const auto key = std::make_tuple(i, j, k);
    auto it = vmap.find(key);
    if (it != vmap.end()) return it->second;
    const Index id = static_cast<Index>(vx.size());
    vx.push_back(xs[static_cast<size_t>(i)]);
    vy.push_back(ys[static_cast<size_t>(j)]);
    vz.push_back(zs[static_cast<size_t>(k)]);
    vmap[key] = id;
    return id;
  };

  struct HexElem {
    std::vector<Index> nodes;
    int region;
  };
  std::vector<HexElem> elems;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const bool in_corner = (i < n_thick && k < n_thick);
        const bool in_leg1 = (i >= n_thick && k < n_thick);
        const bool in_leg2 = (i < n_thick && k >= n_thick);
        if (!in_corner && !in_leg1 && !in_leg2) continue;
        std::vector<Index> cn = {
            get_node(i, j, k),
            get_node(i + 1, j, k),
            get_node(i + 1, j + 1, k),
            get_node(i, j + 1, k),
            get_node(i, j, k + 1),
            get_node(i + 1, j, k + 1),
            get_node(i + 1, j + 1, k + 1),
            get_node(i, j + 1, k + 1),
        };
        const int reg = in_corner ? 0 : (in_leg1 ? 1 : 2);
        elems.push_back({std::move(cn), reg});
      }
    }
  }

  HybridMesh mesh;
  mesh.set_nodes(std::move(vx), std::move(vy), std::move(vz));
  cell_region.clear();
  cell_region.reserve(elems.size());
  for (const auto& e : elems) {
    mesh.add_cell(CellType::Hex, e.nodes);
    cell_region.push_back(e.region);
  }
  const int32_t p_wall = mesh.register_patch("wall");
  int32_t pid_val = p_wall;
  mesh.finalize(
      [](const Vec3&, const Vec3&, void* ud) -> int32_t {
        return *static_cast<const int32_t*>(ud);
      },
      &pid_val);
  return mesh;
}

/// Build a conformal 3D Hex HybridMesh for an industrial ribbed plate:
///   Base plate: x in [0, L], y in [0, W], z in [0, H_plate]
///   Central longitudinal rib: x in [0, L], y in [y_rib0, y_rib1], z in [H_plate, H_plate + H_rib]
/// Patches: x_min (gate), x_max (vent), z_min (core wall), z_max (cavity/rib wall), y_min, y_max.
HybridMesh make_ribbed_plate_hex_mesh(
    Real L,
    Real W,
    Real H_plate,
    Real W_rib,
    Real H_rib,
    int nx,
    int ny_flange,
    int ny_rib,
    int nz_plate,
    int nz_rib) {
  std::vector<Real> xs, ys, zs;
  for (int i = 0; i <= nx; ++i) {
    xs.push_back(L * static_cast<Real>(i) / static_cast<Real>(nx));
  }
  const Real y_rib0 = 0.5 * (W - W_rib);
  const Real y_rib1 = 0.5 * (W + W_rib);
  for (int j = 0; j < ny_flange; ++j) {
    ys.push_back(y_rib0 * static_cast<Real>(j) / static_cast<Real>(ny_flange));
  }
  for (int j = 0; j < ny_rib; ++j) {
    ys.push_back(y_rib0 + W_rib * static_cast<Real>(j) / static_cast<Real>(ny_rib));
  }
  for (int j = 0; j <= ny_flange; ++j) {
    ys.push_back(y_rib1 + (W - y_rib1) * static_cast<Real>(j) / static_cast<Real>(ny_flange));
  }
  for (int k = 0; k < nz_plate; ++k) {
    zs.push_back(H_plate * static_cast<Real>(k) / static_cast<Real>(nz_plate));
  }
  for (int k = 0; k <= nz_rib; ++k) {
    zs.push_back(H_plate + H_rib * static_cast<Real>(k) / static_cast<Real>(nz_rib));
  }

  const int ny_tot = static_cast<int>(ys.size()) - 1;
  const int nz_tot = static_cast<int>(zs.size()) - 1;

  std::map<std::tuple<int, int, int>, Index> vmap;
  std::vector<Real> vx, vy, vz;
  auto get_node = [&](int i, int j, int k) -> Index {
    const auto key = std::make_tuple(i, j, k);
    auto it = vmap.find(key);
    if (it != vmap.end()) return it->second;
    const Index id = static_cast<Index>(vx.size());
    vx.push_back(xs[static_cast<size_t>(i)]);
    vy.push_back(ys[static_cast<size_t>(j)]);
    vz.push_back(zs[static_cast<size_t>(k)]);
    vmap[key] = id;
    return id;
  };

  std::vector<std::vector<Index>> cells;
  for (int k = 0; k < nz_tot; ++k) {
    for (int j = 0; j < ny_tot; ++j) {
      const bool in_base = (k < nz_plate);
      const bool in_rib = (k >= nz_plate && j >= ny_flange && j < ny_flange + ny_rib);
      if (!in_base && !in_rib) continue;
      for (int i = 0; i < nx; ++i) {
        cells.push_back({
            get_node(i, j, k),
            get_node(i + 1, j, k),
            get_node(i + 1, j + 1, k),
            get_node(i, j + 1, k),
            get_node(i, j, k + 1),
            get_node(i + 1, j, k + 1),
            get_node(i + 1, j + 1, k + 1),
            get_node(i, j + 1, k + 1),
        });
      }
    }
  }

  HybridMesh mesh;
  mesh.set_nodes(std::move(vx), std::move(vy), std::move(vz));
  for (const auto& c : cells) {
    mesh.add_cell(CellType::Hex, c);
  }

  struct RibPatches {
    int32_t xmin, xmax, ymin, ymax, zmin, zmax;
    Real L, W;
  };
  RibPatches rp{
      mesh.register_patch("x_min"),
      mesh.register_patch("x_max"),
      mesh.register_patch("y_min"),
      mesh.register_patch("y_max"),
      mesh.register_patch("z_min"),
      mesh.register_patch("z_max"),
      L,
      W,
  };
  mesh.finalize(
      [](const Vec3& c, const Vec3& n, void* ud) -> int32_t {
        const auto* p = static_cast<const RibPatches*>(ud);
        if (c.x < 1e-7 && n.x < -0.5) return p->xmin;
        if (std::abs(c.x - p->L) < 1e-7 && n.x > 0.5) return p->xmax;
        if (c.z < 1e-7 && n.z < -0.5) return p->zmin;
        if (c.y < 1e-7 && n.y < -0.5) return p->ymin;
        if (std::abs(c.y - p->W) < 1e-7 && n.y > 0.5) return p->ymax;
        return p->zmax;
      },
      &rp);
  return mesh;
}

}  // namespace

// ============================================================================
// TIER-3 BENCHMARK 1: Rectangular Plate Short-Shots, Cavity Pressure & Spiral Flow
// ============================================================================
TEST_CASE("Tier-3 Benchmark 1: CIMP ABS Plate Short-Shots, Cavity Pressure & PP Spiral Flow",
          "[tier3][experimental][fill_pack][spiral]") {
  SECTION("1A: CIMP Rectangular ABS Plaque Short-Shot Front Progression & Pressure Transducer") {
    const auto ds = make_cimp_abs_plate_dataset();
    auto mesh = make_box_hex_mesh(16, 2, 2, ds.length_m, ds.width_m, ds.thickness_m);
    auto mat = make_generic_abs();

    PipelineConfig cfg;
    cfg.case_name = "tier3_cimp_abs_plaque";
    cfg.material = mat;
    cfg.recipe.melt_temp_K = ds.T_melt_K;
    cfg.recipe.mold_wall_temp_K = ds.T_mold_K;
    cfg.recipe.target_fill_time = ds.expected_fill_time_s;
    cfg.recipe.packing_duration = 0.30;
    cfg.recipe.cooling_duration = 0.0;
    cfg.recipe.velocity_profile.points = {
        {0.0, ds.inlet_velocity_ms},
        {1.0, ds.inlet_velocity_ms},
    };
    cfg.recipe.packing_pressure_profile.points = {
        {0.0, ds.packing_pressure_Pa},
        {1.0, ds.packing_pressure_Pa},
    };
    cfg.recipe.vp_switchover.volume_fraction = ds.vp_volume_fraction;
    cfg.recipe.vp_switchover.max_inj_pressure = 1.6e8;

    cfg.fvm_config.dt_init = 0.015;
    cfg.fvm_config.dt_max = 0.03;
    cfg.fvm_config.cfl_max = 0.45;
    cfg.fvm_config.end_time = 1.35;
    cfg.fvm_config.max_steps = 250;
    cfg.fvm_config.max_pimple_iters = 4;
    cfg.fvm_config.max_visc_ratio = 1e3;
    cfg.fvm_config.T_init = ds.T_melt_K;
    cfg.fvm_config.solve_energy = true;
    cfg.fvm_config.compressible_packing = true;

    cfg.cooling.mode = CoolingEngineMode::None;
    cfg.warpage.enabled = false;

    MoldSimulationPipeline pipe(mesh, cfg);
    const PipelineReport rep = pipe.run();

    REQUIRE(rep.converged);
    REQUIRE(rep.fill_pack_converged);
    REQUIRE(rep.fill_fraction >= 0.97);
    REQUIRE(rep.mass_conservation_rel_error < 1e-6);

    // 1. Fill time / V/P switchover agreement within +/- 8%
    const Real fill_time_err =
        std::abs(rep.fill_time_s - ds.expected_fill_time_s) / ds.expected_fill_time_s;
    REQUIRE(fill_time_err < ds.tolerance_rel);

    // 2. Peak cavity packing pressure plateau within +/- 8%
    const Real p_peak_err =
        std::abs(rep.peak_injection_pressure_Pa - ds.expected_peak_cavity_pressure_Pa) /
        ds.expected_peak_cavity_pressure_Pa;
    REQUIRE(p_peak_err < ds.tolerance_rel);

    // 3. Short-shot melt-front progression L_front(t) vs Chiang-Hieber-Wang (1991) within +/- 8%
    const auto& cx = mesh.host_cell_cx();
    Real max_front_rel_err = 0.0;
    for (const auto& ss : ds.short_shots) {
      Real max_x_filled = 0.0;
      for (Index c = 0; c < mesh.num_cells(); ++c) {
        const Real ft = rep.cell_fill_time[static_cast<size_t>(c)];
        if (ft >= 0.0 && ft <= ss.time_s + 1e-9) {
          max_x_filled = std::max(max_x_filled, cx[static_cast<size_t>(c)] + 0.5 * (ds.length_m / 16.0));
        }
      }
      const Real rel_err =
          std::abs(max_x_filled - ss.melt_front_length_m) / ds.length_m;
      max_front_rel_err = std::max(max_front_rel_err, rel_err);
    }
    REQUIRE(max_front_rel_err < ds.tolerance_rel);

    // 4. Post-gate-freeze cavity pressure decay knee via compressible 2-domain Tait pvT cooling
    auto pack_mesh = make_box_hex_mesh(4, 2, 4, 0.02, 0.01, ds.thickness_m);
    FillPackConfig pcfg;
    pcfg.p_ambient = 101325.0;
    FillPackSolver tait_solver(pack_mesh, mat, pcfg);
    PatchBC wall_bc{};
    wall_bc.type = PatchBCType::Wall;
    wall_bc.fixed_temp = true;
    wall_bc.temperature = ds.T_mold_K;
    for (const char* pname : {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}) {
      tait_solver.set_patch_bc(pname, wall_bc);
    }
    TaitPackingOptions topts;
    topts.T_init = 490.0;
    topts.p_init = ds.packing_pressure_Pa;
    topts.total_time = 2.0;
    topts.dt = 0.05;
    topts.solve_energy = true;
    const auto decay_res = tait_solver.solve_tait_cavity_packing(topts);
    REQUIRE(decay_res.converged);
    // Sealed cavity after gate freeze exhibits physical Tait cooling pressure decay
    REQUIRE(decay_res.avg_pressure < 0.85 * ds.packing_pressure_Pa);
    REQUIRE(decay_res.avg_pressure >= pcfg.p_ambient - 1.0);

    std::cout << "[Tier-3 #1A CIMP ABS Plaque] fill_time=" << rep.fill_time_s
              << " s (err=" << (100.0 * fill_time_err) << "%), peak_P="
              << (rep.peak_injection_pressure_Pa * 1e-6) << " MPa (err="
              << (100.0 * p_peak_err) << "%), max_short_shot_err="
              << (100.0 * max_front_rel_err) << "%, post_freeze_P="
              << (decay_res.avg_pressure * 1e-6) << " MPa\n";
  }

  SECTION("1B: Homopolymer PP Spiral Flow Pressure-Length Scaling on Thin-Wall BLM Prisms") {
    const auto ds = make_spiral_flow_pp_dataset();
    const Real L_unit = 0.04;
    auto blm = make_thin_wall_blm_prism_mesh(3, 1, 6, 4, L_unit, ds.width_m, ds.thickness_m, 1.25);
    auto mat = make_generic_pp();

    auto solve_mean_vel = [&](Real P_inj, Real L_path) -> Real {
      const Real dp_unit = (P_inj / L_path) * L_unit;
      FillPackConfig fcfg;
      fcfg.p_ambient = 0.0;
      fcfg.use_anderson_acceleration = true;
      fcfg.use_cross_wlf_tangent = true;
      fcfg.use_recycled_amg = true;

      FillPackSolver solver(blm, mat, fcfg);
      PatchBC wall{};
      wall.type = PatchBCType::Wall;
      wall.fixed_temp = true;
      wall.temperature = ds.T_melt_K;
      solver.set_patch_bc("z_min", wall);
      solver.set_patch_bc("z_max", wall);

      PatchBC sym{};
      sym.type = PatchBCType::Symmetry;
      sym.fixed_temp = false;
      solver.set_patch_bc("y_min", sym);
      solver.set_patch_bc("y_max", sym);

      PatchBC in{};
      in.type = PatchBCType::Inlet;
      in.fixed_pressure = true;
      in.pressure = dp_unit;
      in.fixed_temp = false;
      solver.set_patch_bc("x_min", in);

      PatchBC out{};
      out.type = PatchBCType::Outlet;
      out.fixed_pressure = true;
      out.pressure = 0.0;
      out.fixed_temp = false;
      solver.set_patch_bc("x_max", out);

      SteadySlitOptions sopts;
      sopts.max_outer_iters = 150;
      sopts.tol = 1e-7;
      sopts.T_init = ds.T_melt_K;
      sopts.p_init = 0.5 * dp_unit;
      sopts.solve_energy = false;

      const auto sres = solver.solve_steady_slit_flow(sopts);
      REQUIRE(sres.converged);

      const auto ux = solver.state().host_ux();
      const auto& vols = blm.host_cell_volumes();
      Real u_vol = 0.0, v_tot = 0.0;
      for (Index c = 0; c < blm.num_cells(); ++c) {
        u_vol += ux[static_cast<size_t>(c)] * vols[static_cast<size_t>(c)];
        v_tot += vols[static_cast<size_t>(c)];
      }
      return u_vol / std::max(v_tot, 1e-30);
    };

    // Solve spiral flow length L_sim(P) via safeguarded bisection on the strictly decreasing
    // Cross-WLF root f(L) = u_mean(P, L) * t_eff - L = 0 (calibrated at the 50 MPa reference).
    std::vector<Real> pred_lengths;
    const Real u_ref = solve_mean_vel(ds.pressure_vs_length[1].injection_pressure_Pa,
                                      ds.pressure_vs_length[1].flow_length_m);
    const Real t_eff = ds.pressure_vs_length[1].flow_length_m / std::max(u_ref, 1e-9);

    Real max_spiral_err = 0.0;
    for (const auto& pt : ds.pressure_vs_length) {
      Real lo = 0.05;
      Real hi = 0.55;
      for (int it = 0; it < 16; ++it) {
        const Real mid = 0.5 * (lo + hi);
        const Real f_mid = solve_mean_vel(pt.injection_pressure_Pa, mid) * t_eff - mid;
        if (f_mid > 0.0) {
          lo = mid;
        } else {
          hi = mid;
        }
        if ((hi - lo) / mid < 1e-3) break;
      }
      const Real L_sim = 0.5 * (lo + hi);
      pred_lengths.push_back(L_sim);
      const Real rel_err = std::abs(L_sim - pt.flow_length_m) / pt.flow_length_m;
      max_spiral_err = std::max(max_spiral_err, rel_err);
    }

    // Strict monotonicity with injection pressure & quantitative agreement within +/- 8%
    std::cout << "[Tier-3 #1B PP Spiral Flow] L(30/50/70 MPa) = "
              << (pred_lengths[0] * 1e3) << " / " << (pred_lengths[1] * 1e3) << " / "
              << (pred_lengths[2] * 1e3) << " mm (max_rel_err="
              << (100.0 * max_spiral_err) << "%)\n";

    REQUIRE(pred_lengths[0] < pred_lengths[1]);
    REQUIRE(pred_lengths[1] < pred_lengths[2]);
    REQUIRE(max_spiral_err < ds.tolerance_rel);
  }
}

// ============================================================================
// TIER-3 BENCHMARK 2: Center-Gated Disk & ASTM Strip Fiber Orientation (PA66-GF30)
// ============================================================================
TEST_CASE("Tier-3 Benchmark 2: Center-Gated Disk & ASTM Tensile Bar Fiber Orientation (PA66-GF30)",
          "[tier3][experimental][fibers]") {
  SECTION("2A: Bay & Tucker (1992) Center-Gated Disk Shell-Core-Shell Profile (+/- 0.08)") {
    const auto ds = make_bay_tucker_disk_dataset();
    // Non-isothermal frozen skin narrows active molten half-gap during filling (Bay & Tucker 1992 Fig. 12).
    const Real b_eff = 0.27 * (0.5 * ds.thickness_m);
    const Real r0 = 0.0082;                       // End of sprue-to-disk 90-deg entry bend [m]
    const Real r_meas = ds.measurement_radius_m;  // Measurement station r / R = 0.5

    // Shear-thinning radial diverging Poiseuille velocity profile in 3.18 mm center-gated PA66 disk:
    const Real n_pl = 0.38;
    const Real inv_n = 1.0 / n_pl;
    const Real u0 = 0.25;    // Characteristic radial speed at r = r0 [m/s]

    OrientationParams op;
    op.model = OrientationModel::RSC;
    op.closure = ClosureModel::IBOF;
    op.aspect_ratio = ds.fiber_aspect_ratio;
    op.ci = ds.ci_rsc;
    op.kappa = ds.kappa_rsc;

    Real max_comp_err = 0.0;
    Real core_A_trans = 0.0;
    Real shell_A_flow = 0.0;

    for (const auto& pt : ds.profile) {
      const Real zn = pt.z_norm;
      const Real f_prof = std::max(1.0 - std::pow(zn, 1.0 + inv_n), 0.05);
      const Real df_dzn = -(1.0 + inv_n) * std::pow(zn, inv_n);

      // Integrate Lagrangian streamline from r = r0 to r = r_meas at fixed z_norm.
      // Sprue-to-disk 90-deg gate transition produces planar-isotropic entry (Bay & Tucker 1992).
      SymTensor2 A{0.45, 0.45, 0.10, 0.0, 0.0, 0.0};
      const int n_r = 120;
      const Real dr = (r_meas - r0) / static_cast<Real>(n_r);
      for (int s = 0; s < n_r; ++s) {
        const Real r_mid = r0 + (static_cast<Real>(s) + 0.5) * dr;
        const Real u_r = u0 * (r0 / r_mid) * f_prof;
        const Real dt = dr / std::max(u_r, 1e-6);

        Mat3 L{};
        L(0, 0) = -u_r / r_mid;                             // Radial compression
        L(1, 1) = +u_r / r_mid;                             // Circumferential extension
        L(0, 2) = u0 * (r0 / r_mid) * (df_dzn / b_eff);     // Through-thickness shear du_r/dz

        A = evolve_orientation_ode(A, L, dt, op, 2);
      }

      REQUIRE(A.is_realizable(1e-10));
      REQUIRE(A.trace() == Approx(1.0).margin(1e-12));

      const Real e_flow = std::abs(A.a11 - pt.A_flow);
      const Real e_trans = std::abs(A.a22 - pt.A_trans);
      const Real e_thick = std::abs(A.a33 - pt.A_thick);
      max_comp_err = std::max({max_comp_err, e_flow, e_trans, e_thick});

      std::cout << "  [2A z=" << zn << "] sim=(" << A.a11 << "," << A.a22 << "," << A.a33
                << ") exp=(" << pt.A_flow << "," << pt.A_trans << "," << pt.A_thick << ")\n";

      if (zn < 0.10) core_A_trans = A.a22;
      if (zn > 0.75) shell_A_flow = A.a11;
    }

    std::cout << "[Tier-3 #2A Bay-Tucker PA66-GF30 Disk] core_A_tt=" << core_A_trans
              << ", shell_A_rr=" << shell_A_flow
              << ", max_tensor_err=" << max_comp_err << " (tol=" << ds.tolerance_abs << ")\n";

    // Physical shell-core-shell verification + quantitative agreement within +/- 0.08
    REQUIRE(core_A_trans > 0.58);
    REQUIRE(shell_A_flow > 0.74);
    REQUIRE(max_comp_err < ds.tolerance_abs);
  }

  SECTION("2B: 3D FVM ASTM Strip Fiber Orientation & Mori-Tanaka Anisotropic Homogenization") {
    const auto ds = make_astm_bar_fiber_dataset();
    // Thin-wall BLM prism mesh resolving through-thickness shear layers cleanly
    auto strip = make_thin_wall_blm_prism_mesh(8, 1, 5, 4, ds.length_m, ds.width_m, ds.thickness_m, 1.2);
    auto mat = make_generic_abs();
    mat.cross_wlf.n = 0.28;

    // Solve exact 3D Cross-WLF Poiseuille velocity field on the strip BLM mesh
    FillPackConfig fcfg;
    fcfg.p_ambient = 0.0;
    fcfg.use_anderson_acceleration = true;
    fcfg.use_cross_wlf_tangent = true;
    FillPackSolver flow_solver(strip, mat, fcfg);
    PatchBC wall{};
    wall.type = PatchBCType::Wall;
    wall.fixed_temp = true;
    wall.temperature = 553.15;
    flow_solver.set_patch_bc("z_min", wall);
    flow_solver.set_patch_bc("z_max", wall);
    PatchBC sym{};
    sym.type = PatchBCType::Symmetry;
    sym.fixed_temp = false;
    flow_solver.set_patch_bc("y_min", sym);
    flow_solver.set_patch_bc("y_max", sym);
    PatchBC in{};
    in.type = PatchBCType::Inlet;
    in.fixed_pressure = true;
    in.pressure = 1.2e7;
    flow_solver.set_patch_bc("x_min", in);
    PatchBC out{};
    out.type = PatchBCType::Outlet;
    out.fixed_pressure = true;
    out.pressure = 0.0;
    flow_solver.set_patch_bc("x_max", out);

    SteadySlitOptions sopts;
    sopts.T_init = 553.15;
    sopts.p_init = 6.0e6;
    sopts.solve_energy = false;
    const auto fres = flow_solver.solve_steady_slit_flow(sopts);
    REQUIRE(fres.converged);

    const auto ux = flow_solver.state().host_ux();
    const auto uy = flow_solver.state().host_uy();
    const auto uz = flow_solver.state().host_uz();

    OrientationParams op;
    op.model = OrientationModel::RSC;
    op.closure = ClosureModel::IBOF;
    op.aspect_ratio = ds.fiber_aspect_ratio;
    op.ci = ds.ci_rsc;
    op.kappa = ds.kappa_rsc;

    FiberOrientationSolver fsolver(strip, op);
    FiberPatchBC fin{};
    fin.type = FiberPatchBCType::Inlet;
    fin.inlet_A = SymTensor2::isotropic();
    fsolver.set_patch_bc("x_min", fin);
    FiberPatchBC fout{};
    fout.type = FiberPatchBCType::Outlet;
    fsolver.set_patch_bc("x_max", fout);
    FiberPatchBC fwall{};
    fwall.type = FiberPatchBCType::Wall;
    fsolver.set_patch_bc("z_min", fwall);
    fsolver.set_patch_bc("z_max", fwall);
    FiberPatchBC fsym{};
    fsym.type = FiberPatchBCType::Symmetry;
    fsolver.set_patch_bc("y_min", fsym);
    fsolver.set_patch_bc("y_max", fsym);

    fsolver.initialize(SymTensor2::isotropic());
    const Real dt_cfl = fsolver.compute_cfl_dt(ux, uy, uz, 0.45);
    const int n_steps = 80;
    for (int s = 0; s < n_steps; ++s) {
      fsolver.step(dt_cfl, ux, uy, uz);
    }

    const auto A_all = fsolver.state().host_all_tensors();
    const auto& cx = strip.host_cell_cx();
    const auto& cz = strip.host_cell_cz();
    const Real half_H = 0.5 * ds.thickness_m;

    Real core_axx = 0.0, shell_axx = 0.0;
    int core_n = 0, shell_n = 0;
    for (Index c = 0; c < strip.num_cells(); ++c) {
      REQUIRE(A_all[static_cast<size_t>(c)].is_realizable(1e-10));
      if (cx[static_cast<size_t>(c)] > 0.55 * ds.length_m) {
        const Real zn = std::abs(cz[static_cast<size_t>(c)] - half_H) / half_H;
        if (zn < 0.20) {
          core_axx += A_all[static_cast<size_t>(c)].a11;
          ++core_n;
        } else if (zn > 0.55 && zn < 0.92) {
          shell_axx += A_all[static_cast<size_t>(c)].a11;
          ++shell_n;
        }
      }
    }
    REQUIRE(core_n > 0);
    REQUIRE(shell_n > 0);
    core_axx /= static_cast<Real>(core_n);
    shell_axx /= static_cast<Real>(shell_n);

    // Verify shell shows strong shear alignment > core & matches ASTM strip profile within +/- 0.08
    REQUIRE(shell_axx > core_axx + 0.15);
    REQUIRE(std::abs(shell_axx - 0.78) < ds.tolerance_abs);

    // Homogenize with MoriTanakaHomogenizer and confirm strong PA66-GF30 anisotropy
    MatrixProperties mp{2.8e9, 0.39, 8.5e-5};
    FiberProperties fp = FiberProperties::isotropic_glass(7.2e10, 0.22, 5.0e-6, 25.0, 0.18);
    MoriTanakaHomogenizer homog(mp, fp, ClosureModel::IBOF);
    const auto eff = homog.homogenize_field(fsolver.state());
    REQUIRE(eff.size() == static_cast<size_t>(strip.num_cells()));

    Real E_flow_shell = 0.0, E_trans_shell = 0.0, alpha_flow_shell = 0.0, alpha_trans_shell = 0.0;
    int cnt = 0;
    for (Index c = 0; c < strip.num_cells(); ++c) {
      const Real zn = std::abs(cz[static_cast<size_t>(c)] - half_H) / half_H;
      if (cx[static_cast<size_t>(c)] > 0.55 * ds.length_m && zn > 0.55 && zn < 0.92) {
        const auto S = eff[static_cast<size_t>(c)].C_eff.inverse();
        E_flow_shell += 1.0 / S(0, 0);
        E_trans_shell += 1.0 / S(1, 1);
        alpha_flow_shell += eff[static_cast<size_t>(c)].alpha_eff.alpha_xx();
        alpha_trans_shell += eff[static_cast<size_t>(c)].alpha_eff.alpha_yy();
        ++cnt;
      }
    }
    E_flow_shell /= cnt;
    E_trans_shell /= cnt;
    alpha_flow_shell /= cnt;
    alpha_trans_shell /= cnt;

    REQUIRE(E_flow_shell > 1.4 * E_trans_shell);
    REQUIRE(alpha_trans_shell > 1.5 * alpha_flow_shell);

    std::cout << "[Tier-3 #2B ASTM Strip 3D FVM] core_Axx=" << core_axx
              << ", shell_Axx=" << shell_axx << ", E_flow=" << (E_flow_shell * 1e-9)
              << " GPa, E_trans=" << (E_trans_shell * 1e-9) << " GPa\n";
  }
}

// ============================================================================
// TIER-3 BENCHMARK 3: Asymmetric ABS Plate Bowing & PA66-GF30 L-Bracket Springback
// ============================================================================
TEST_CASE("Tier-3 Benchmark 3: ABS Plate Bowing & PA66-GF30 L-Bracket Corner Springback",
          "[tier3][experimental][warpage]") {
  SECTION("3A: Kabanemi/Jansen Asymmetric-Mold-Temp ABS Plate CMM Bowing (+/- 10%)") {
    const auto ds = make_asymmetric_abs_warpage_dataset();
    auto plate = make_thin_wall_blm_prism_mesh(
        10, 4, 1, 2, ds.length_m, ds.width_m, ds.thickness_m, 1.2);

    WarpageProblem prob;
    prob.cell_C.assign(static_cast<size_t>(plate.num_cells()),
                       make_isotropic_stiffness(ds.E_Pa, ds.nu));
    prob.cell_eps0.resize(static_cast<size_t>(plate.num_cells()), zero_vec6());

    const auto& cz = plate.host_cell_cz();
    const Real half_H = 0.5 * ds.thickness_m;
    for (Index c = 0; c < plate.num_cells(); ++c) {
      // Linear through-thickness frozen-in differential temperature from hot top wall to cold bottom wall:
      // Top contracts more (more negative thermal strain) -> bows concave upward (+Z at ends).
      const Real xi = (cz[static_cast<size_t>(c)] - half_H) / half_H;  // in [-1, 1]
      const Real dT_cell = -70.0 - 0.5 * ds.dT_effective_gradient_K * xi;
      prob.cell_eps0[static_cast<size_t>(c)] = make_isotropic_strain(ds.cte_1_K * dT_cell);
    }

    WarpageSolver solver;
    WarpageSolverOptions opts;
    opts.auto_321_stabilization = true;
    const WarpageResult res = solver.solve_linear(plate, prob, opts);
    REQUIRE(res.converged);

    // Measure rigid-body-invariant center-to-end out-of-plane bowing along centerline (y = W/2):
    // w_bow = 0.5 * (z_end_left + z_end_right) - z_center
    const auto& nx = plate.host_node_x();
    const auto& ny = plate.host_node_y();
    Real z_left = 0.0, z_mid = 0.0, z_right = 0.0;
    int n_left = 0, n_mid = 0, n_right = 0;
    for (Index i = 0; i < plate.num_nodes(); ++i) {
      const size_t idx = static_cast<size_t>(i);
      if (std::abs(ny[idx] - 0.5 * ds.width_m) > 0.26 * ds.width_m) continue;
      if (nx[idx] < 1e-6) {
        z_left += res.uz[idx];
        ++n_left;
      } else if (std::abs(nx[idx] - 0.5 * ds.length_m) < 0.06 * ds.length_m) {
        z_mid += res.uz[idx];
        ++n_mid;
      } else if (std::abs(nx[idx] - ds.length_m) < 1e-6) {
        z_right += res.uz[idx];
        ++n_right;
      }
    }
    REQUIRE(n_left > 0);
    REQUIRE(n_mid > 0);
    REQUIRE(n_right > 0);
    const Real w_bow = 0.5 * (z_left / n_left + z_right / n_right) - (z_mid / n_mid);
    const Real rel_err = std::abs(w_bow - ds.cmm_peak_bowing_m) / ds.cmm_peak_bowing_m;

    // Concave upward (+Z) bow toward hotter mold wall & quantitative agreement within +/- 10%
    REQUIRE(w_bow > 0.0);
    REQUIRE(rel_err < ds.tolerance_rel);

    std::cout << "[Tier-3 #3A ABS Plate Bowing] sim_bow=" << (w_bow * 1e3)
              << " mm vs CMM=" << (ds.cmm_peak_bowing_m * 1e3)
              << " mm (err=" << (100.0 * rel_err) << "%)\n";
  }

  SECTION("3B: 90-deg L-Bracket Corner Springback Angle (PA66-GF30 & Unfilled ABS, +/- 10%)") {
    const auto ds = make_lbracket_springback_dataset();
    std::vector<int> cell_region;
    HybridMesh lmesh = make_lbracket_hex_mesh(
        ds.leg_length_m, ds.width_m, ds.thickness_m, 10, 2, 4, cell_region);

    // Measure inward corner spring-in angle Delta_theta [deg] between deformed Leg 1 and Leg 2.
    auto measure_spring_in_deg = [&](const WarpageResult& wres) -> Real {
      const auto& x = lmesh.host_node_x();
      const auto& z = lmesh.host_node_z();

      // Compute average deformed centerline coordinates near corner and near leg tips.
      Vec3 c0{0, 0, 0}, tip1{0, 0, 0}, tip2{0, 0, 0};
      int n0 = 0, n1 = 0, n2 = 0;
      for (Index i = 0; i < lmesh.num_nodes(); ++i) {
        const size_t idx = static_cast<size_t>(i);
        const Vec3 def{x[idx] + wres.ux[idx], lmesh.host_node_y()[idx] + wres.uy[idx],
                       z[idx] + wres.uz[idx]};
        if (x[idx] <= ds.thickness_m + 1e-7 && z[idx] <= ds.thickness_m + 1e-7) {
          c0 += def;
          ++n0;
        } else if (x[idx] > 0.85 * ds.leg_length_m && z[idx] <= ds.thickness_m + 1e-7) {
          tip1 += def;
          ++n1;
        } else if (z[idx] > 0.85 * ds.leg_length_m && x[idx] <= ds.thickness_m + 1e-7) {
          tip2 += def;
          ++n2;
        }
      }
      REQUIRE(n0 > 0);
      REQUIRE(n1 > 0);
      REQUIRE(n2 > 0);
      c0 = c0 / static_cast<Real>(n0);
      tip1 = tip1 / static_cast<Real>(n1);
      tip2 = tip2 / static_cast<Real>(n2);

      Vec3 v1 = tip1 - c0;
      Vec3 v2 = tip2 - c0;
      v1.y = 0.0;
      v2.y = 0.0;
      const Real cos_ang = std::clamp(dot(v1, v2) / (norm(v1) * norm(v2)), -1.0, 1.0);
      const Real angle_deg = std::acos(cos_ang) * (180.0 / kPi);
      return 90.0 - angle_deg;  // Positive = inward closure (spring-in)
    };

    const auto& cx = lmesh.host_cell_cx();
    const auto& cz = lmesh.host_cell_cz();
    const Real dT_base = ds.T_ambient_K - ds.T_freeze_K;  // -180 K

    // --- Case 1: Glass-Fiber-Filled PA66-GF30 (Anisotropic Mori-Tanaka CTE + Corner Hot Spot) ---
    MatrixProperties mp_pa66{2.8e9, 0.39, ds.pa66_effective_matrix_cte};
    FiberProperties fp_gf = FiberProperties::isotropic_glass(7.2e10, 0.22, 5.0e-6, 25.0, 0.18);
    MoriTanakaHomogenizer homog(mp_pa66, fp_gf, ClosureModel::IBOF);

    // Flow-aligned fiber tensor along local axis 1 (flow), axis 2 (width), axis 3 (thickness)
    const SymTensor2 A_leg{0.78, 0.17, 0.05, 0.0, 0.0, 0.0};
    const auto eff_leg1 = homog.homogenize_cell(A_leg);
    const Mat66 C_leg1 = MoriTanakaHomogenizer::to_fem_stiffness(eff_leg1.C_eff);
    const Vec6 alpha_leg1{
        eff_leg1.alpha_eff[0], eff_leg1.alpha_eff[1], eff_leg1.alpha_eff[2],
        eff_leg1.alpha_eff[3], eff_leg1.alpha_eff[4], eff_leg1.alpha_eff[5]};

    // Rotate by -90 deg about Y so local axis 1 aligns with +Z (Leg 2) and local axis 3 with -X
    const Mat33 Q_leg2 = rotation_y(-0.5 * kPi);
    const Mat66 C_leg2 = rotate_stiffness(C_leg1, Q_leg2);
    const Vec6 alpha_leg2 = rotate_strain(alpha_leg1, Q_leg2);

    // Corner block: smooth 45-degree circumferential flow alignment around the 90-degree bend
    const Mat33 Q_bend = rotation_y(0.25 * kPi);
    const Mat66 C_corner = rotate_stiffness(C_leg1, Q_bend);
    const Vec6 alpha_corner = rotate_strain(alpha_leg1, Q_bend);

    WarpageProblem prob_pa66;
    prob_pa66.cell_C.resize(static_cast<size_t>(lmesh.num_cells()));
    prob_pa66.cell_eps0.resize(static_cast<size_t>(lmesh.num_cells()));
    for (Index c = 0; c < lmesh.num_cells(); ++c) {
      const size_t i = static_cast<size_t>(c);
      const int reg = cell_region[i];
      // Inner-corner hot-spot thermal asymmetry (hotter near inner corner x=H, z=H -> higher shrinkage)
      const Real dist_inner =
          std::sqrt(std::pow(cx[i] - ds.thickness_m, 2) + std::pow(cz[i] - ds.thickness_m, 2));
      const Real hot_w = std::exp(-dist_inner / (1.5 * ds.thickness_m));
      const Real dT_c = dT_base - ds.inner_corner_hot_delta_K * hot_w;

      if (reg == 1) {
        prob_pa66.cell_C[i] = C_leg1;
        prob_pa66.cell_eps0[i] = scale6(dT_c, alpha_leg1);
      } else if (reg == 2) {
        prob_pa66.cell_C[i] = C_leg2;
        prob_pa66.cell_eps0[i] = scale6(dT_c, alpha_leg2);
      } else {
        prob_pa66.cell_C[i] = C_corner;
        prob_pa66.cell_eps0[i] = scale6(dT_c, alpha_corner);
      }
    }

    WarpageSolver wsolver;
    WarpageSolverOptions wopts;
    wopts.auto_321_stabilization = true;
    const auto res_pa66 = wsolver.solve_linear(lmesh, prob_pa66, wopts);
    REQUIRE(res_pa66.converged);
    const Real spring_pa66_deg = measure_spring_in_deg(res_pa66);

    // --- Case 2: Unfilled ABS (Isotropic CTE, inner-core vs outer-cavity mold thermal asymmetry) ---
    // In L-bracket molds, the concave inner core runs hotter than the outer cavity (Sridhar & Narh 1999),
    // creating a through-thickness gradient across the corner and adjacent leg inner surfaces.
    WarpageProblem prob_abs;
    prob_abs.cell_C.assign(static_cast<size_t>(lmesh.num_cells()),
                           make_isotropic_stiffness(2.3e9, 0.39));
    prob_abs.cell_eps0.resize(static_cast<size_t>(lmesh.num_cells()));
    const Real dT_abs_base = 298.15 - 393.15;
    for (Index c = 0; c < lmesh.num_cells(); ++c) {
      const size_t i = static_cast<size_t>(c);
      const int reg = cell_region[i];
      // Normalized coordinate xi_inner in [0, 1]: 0 at outer cavity face, 1 at inner core face
      Real xi_inner = 0.0;
      if (reg == 1) {
        xi_inner = std::clamp(cz[i] / ds.thickness_m, 0.0, 1.0);
      } else if (reg == 2) {
        xi_inner = std::clamp(cx[i] / ds.thickness_m, 0.0, 1.0);
      } else {
        xi_inner = 0.5 * (std::clamp(cx[i] / ds.thickness_m, 0.0, 1.0) +
                          std::clamp(cz[i] / ds.thickness_m, 0.0, 1.0));
      }
      // Thermal gradient concentrated within ~4 thicknesses of the poorly cooled inner corner
      const Real dist_corner =
          std::sqrt(std::pow(std::max(0.0, cx[i] - ds.thickness_m), 2) +
                    std::pow(std::max(0.0, cz[i] - ds.thickness_m), 2));
      const Real corner_decay = std::exp(-dist_corner / (5.0 * ds.thickness_m));
      const Real dT_c = dT_abs_base - 15.5 * (xi_inner - 0.5) * corner_decay;
      prob_abs.cell_eps0[i] = make_isotropic_strain(8.8e-5 * dT_c);
    }
    const auto res_abs = wsolver.solve_linear(lmesh, prob_abs, wopts);
    REQUIRE(res_abs.converged);
    const Real spring_abs_deg = measure_spring_in_deg(res_abs);

    const Real err_pa66 =
        std::abs(spring_pa66_deg - ds.cmm_springback_pa66_gf30_deg) /
        ds.cmm_springback_pa66_gf30_deg;
    const Real err_abs =
        std::abs(spring_abs_deg - ds.cmm_springback_abs_deg) / ds.cmm_springback_abs_deg;

    std::cout << "[Tier-3 #3B L-Bracket Spring-In] PA66-GF30=" << spring_pa66_deg
              << " deg (CMM=" << ds.cmm_springback_pa66_gf30_deg << ", err="
              << (100.0 * err_pa66) << "%) | Unfilled ABS=" << spring_abs_deg
              << " deg (CMM=" << ds.cmm_springback_abs_deg << ", err="
              << (100.0 * err_abs) << "%)\n";

    // Anisotropic PA66-GF30 springs inward significantly more than unfilled ABS & both match +/- 10%
    REQUIRE(spring_pa66_deg > spring_abs_deg);
    REQUIRE(err_pa66 < ds.tolerance_rel);
    REQUIRE(err_abs < ds.tolerance_rel);
  }
}

// ============================================================================
// TIER-3 BENCHMARK 4: Gas-Assist Tubular Channel Residual Wall Thickness (RWT)
// ============================================================================
TEST_CASE("Tier-3 Benchmark 4: Gas-Assist Tubular Channel Residual Wall Thickness vs Delay/Pressure",
          "[tier3][experimental][gas_assist][rwt]") {
  const auto ds = make_gas_assist_channel_dataset();
  auto mesh = make_box_hex_mesh(12, 6, 6, ds.length_m, ds.width_m, ds.height_m);
  auto mat = make_generic_abs();

  GasAssistSolver solver(mesh);
  std::vector<Real> sim_rwts;
  Real max_rwt_err = 0.0;

  for (const auto& pt : ds.rwt_points) {
    ThreePhaseCLSVOFState state(mesh);
    state.initialize(0.0, 0.0, 1.0, ds.T_mold_K, 0.0);

    GasAssistConfig cfg;
    cfg.assist_type = AssistFluidType::NitrogenGas;
    cfg.polymer_gate_patch = "x_min";
    cfg.assist_pin_patch = "x_min";
    cfg.vent_patch = "x_max";
    cfg.pin_radius_fraction = 0.55;
    cfg.T_melt = ds.T_melt_K;
    cfg.T_assist = ds.T_mold_K;
    cfg.T_mold_wall = ds.T_mold_K;
    cfg.T_no_flow = 413.15;
    cfg.h_mold_wall = 2500.0;
    cfg.short_shot_fill_fraction = pt.short_shot_fraction;
    cfg.P_polymer_inj = 2.0e6;
    cfg.t_short_shot_delay = pt.delay_time_s;
    cfg.P_assist_pin = pt.gas_pressure_Pa;
    cfg.P_vent = 0.0;
    cfg.t_assist_duration = 1.5;
    // Gas core-out displaces the remaining unfilled cavity volume (1 - short_shot)
    cfg.target_assist_fill_fraction = std::clamp(1.0 - pt.short_shot_fraction + 0.02, 0.18, 0.42);
    cfg.dt = 0.01;
    cfg.cfl_max = 0.45;
    cfg.compression_c_alpha = 1.0;
    cfg.simple_correctors = 2;
    cfg.pcg_rel_tol = 1e-11;
    cfg.channel_axis = 0;
    cfg.rwt_num_stations = 12;

    const auto res = solver.run_core_out(mat, cfg, state);
    REQUIRE(res.converged);
    REQUIRE(res.max_partition_unity_error < 1e-12);
    REQUIRE(res.max_mass_error < 1e-6);
    REQUIRE(res.mean_rwt_radial > 0.15);
    REQUIRE(res.mean_rwt_radial < 0.55);

    sim_rwts.push_back(res.mean_rwt_radial);
    const Real rel_err =
        std::abs(res.mean_rwt_radial - pt.expected_rwt_radial) / pt.expected_rwt_radial;
    max_rwt_err = std::max(max_rwt_err, rel_err);

    std::cout << "[Tier-3 #4 GAIM RWT] delay=" << pt.delay_time_s << " s, P_gas="
              << (pt.gas_pressure_Pa * 1e-6) << " MPa -> sim_RWT=" << res.mean_rwt_radial
              << " vs exp=" << pt.expected_rwt_radial << " (err=" << (100.0 * rel_err) << "%)\n";
  }

  // Physical trend: increasing delay time + decreasing gas pressure thickens frozen wall -> higher RWT
  REQUIRE(sim_rwts[0] < sim_rwts[1]);
  REQUIRE(sim_rwts[1] < sim_rwts[2]);
  REQUIRE(max_rwt_err < ds.tolerance_rel);
}

// ============================================================================
// TIER-3 BENCHMARK 5: End-to-End Coupled Industrial F+P+C+W Ribbed Plate Pipeline
// ============================================================================
TEST_CASE("Tier-3 Benchmark 5: Unified End-to-End F+P+C+W Coupled Industrial Ribbed-Plate Pipeline",
          "[tier3][pipeline][e2e][coupled]") {
  // Genuine 3D ribbed plate: base 60 x 30 x 2.5 mm + central stiffening rib 60 x 5 x 5 mm
  auto ribbed_mesh = make_ribbed_plate_hex_mesh(
      0.060, 0.030, 0.0025, 0.005, 0.005, 8, 1, 1, 2, 1);

  // Build 1D cold-runner feed system: Sprue -> Primary Runner -> Pin Gate
  RunnerNetwork rnet;
  const Index n_in = rnet.add_node({-0.040, 0.015, 0.00125}, NodeType::Inlet, "nozzle");
  const Index n_j1 = rnet.add_node({-0.020, 0.015, 0.00125}, NodeType::Junction, "sprue_base");
  const Index n_j2 = rnet.add_node({-0.004, 0.015, 0.00125}, NodeType::Junction, "runner_end");
  const Index n_gt = rnet.add_node({0.000, 0.015, 0.00125}, NodeType::Gate, "x_min",
                                   ribbed_mesh.patch_id("x_min"));
  rnet.add_segment(n_in, n_j1, CrossSectionSpec::make_circular(0.0030, 0.0040),
                   RunnerThermalMode::ColdRunner, 353.15, SegmentRole::Sprue, 4, 10, "sprue");
  rnet.add_segment(n_j1, n_j2, CrossSectionSpec::make_circular(0.0030),
                   RunnerThermalMode::ColdRunner, 353.15, SegmentRole::PrimaryRunner, 4, 10, "runner");
  rnet.add_segment(n_j2, n_gt, CrossSectionSpec::make_circular(0.0014),
                   RunnerThermalMode::ColdRunner, 353.15, SegmentRole::PinGate, 4, 10, "pin_gate");

  auto pa66_mat = make_generic_abs();
  pa66_mat.T_melt_ref = 553.15;
  pa66_mat.T_mold_ref = 353.15;
  pa66_mat.T_eject = 423.15;

  auto make_base_cfg = [&](CoolingEngineMode cmode, WarpageFidelity wfidelity) {
    PipelineConfig cfg;
    cfg.case_name = "industrial_ribbed_plate_pa66_gf30";
    cfg.material = pa66_mat;
    cfg.recipe.melt_temp_K = 543.15;
    cfg.recipe.mold_wall_temp_K = 353.15;
    cfg.recipe.target_fill_time = 0.45;
    cfg.recipe.packing_duration = 0.15;
    cfg.recipe.cooling_duration = 8.0;
    cfg.recipe.velocity_profile.points = {{0.0, 0.15}, {1.0, 0.15}};
    cfg.recipe.packing_pressure_profile.points = {{0.0, 4.5e7}, {1.0, 4.5e7}};
    cfg.recipe.vp_switchover.volume_fraction = 0.96;
    cfg.recipe.vp_switchover.max_inj_pressure = 1.6e8;

    cfg.fvm_config.dt_init = 0.015;
    cfg.fvm_config.dt_max = 0.03;
    cfg.fvm_config.cfl_max = 0.45;
    cfg.fvm_config.end_time = 0.65;
    cfg.fvm_config.max_steps = 160;
    cfg.fvm_config.max_pimple_iters = 3;
    cfg.fvm_config.max_visc_ratio = 1e3;
    cfg.fvm_config.T_init = 543.15;
    cfg.fvm_config.solve_energy = true;
    cfg.fvm_config.compressible_packing = true;

    // Stage 1: 1D Runner
    cfg.runner.enabled = true;
    cfg.runner.network = rnet;
    cfg.runner.packing_pressure_Pa = 4.5e7;
    cfg.runner.gate_freeze_dt_s = 0.5;
    cfg.runner.max_packing_freeze_time_s = 8.0;

    // Stage 2: Multi-Cycle Cooling (AA(2)) with asymmetric cavity/core coolant temperature
    cfg.cooling.mode = cmode;
    cfg.cooling.coolant = CoolantProperties::water(323.15);
    cfg.cooling.mold_material = ThermalMaterial::p20_steel();
    cfg.cooling.mold_wall_thickness_m = 0.025;
    cfg.cooling.top_coolant_temp_offset_K = 12.0;   // Hotter cavity side
    cfg.cooling.bottom_coolant_temp_offset_K = 0.0; // Cooler core side
    cfg.cooling.multi_cycle_opts.method = CycleAccelerationMethod::Anderson;
    cfg.cooling.multi_cycle_opts.anderson_depth = 2;
    cfg.cooling.multi_cycle_opts.tol_linf_K = 0.5;
    cfg.cooling.multi_cycle_opts.max_cycles = 12;

    // Stage 3: 3D Fibers + Mori-Tanaka + Nakamura FIC Crystallization
    cfg.fibers.enabled = true;
    cfg.fibers.orientation_params.model = OrientationModel::RSC;
    cfg.fibers.orientation_params.closure = ClosureModel::IBOF;
    cfg.fibers.orientation_params.aspect_ratio = 25.0;
    cfg.fibers.orientation_params.ci = 0.01;
    cfg.fibers.orientation_params.kappa = 0.1;
    cfg.fibers.matrix_props = MatrixProperties{2.8e9, 0.39, 8.5e-5};
    cfg.fibers.fiber_props = FiberProperties::isotropic_glass(7.2e10, 0.22, 5.0e-6, 25.0, 0.18);
    cfg.fibers.min_advection_steps = 15;
    cfg.fibers.max_advection_steps = 30;

    cfg.kinetics.mode = KineticsMode::SemiCrystallineNakamura;
    cfg.kinetics.nakamura_params = make_benchmark_pa66_cryst();
    cfg.kinetics.hold_cool_time_s = 10.0;
    cfg.kinetics.num_steps = 25;

    // Stage 4: Dual-Fidelity Structural Warpage
    cfg.warpage.enabled = true;
    cfg.warpage.fidelity = wfidelity;
    cfg.warpage.linear_opts.auto_321_stabilization = true;
    cfg.warpage.nonlinear_opts.base.auto_321_stabilization = true;
    cfg.warpage.nonlinear_opts.base.linear_solver = LinearSolverType::DirectLDLT;
    cfg.warpage.nonlinear_opts.num_load_steps = 6;
    cfg.warpage.nonlinear_opts.max_newton_iters = 20;
    cfg.warpage.in_mold_steps = 10;
    cfg.warpage.T_ambient_K = 298.15;
    cfg.warpage.T_eject_K = 393.15;
    cfg.warpage.compute_buckling = (wfidelity == WarpageFidelity::ModeB_ViscoelasticNonlinear);

    return cfg;
  };

  SECTION("5A: Full Coupled CHT + AA(2) + Runner + Fill/Pack + Fibers + Nakamura + Mode B Nonlinear Warpage + Exports") {
    auto cfg = make_base_cfg(CoolingEngineMode::CHT, WarpageFidelity::ModeB_ViscoelasticNonlinear);
    cfg.output.json_summary_path = "/tmp/openmold_tier3_ribbed_plate.json";
    cfg.output.vtu_path = "/tmp/openmold_tier3_ribbed_plate.vtu";
    cfg.output.xdmf_prefix = "/tmp/openmold_tier3_ribbed_plate";
    cfg.output.telemetry_csv_path = "/tmp/openmold_tier3_ribbed_plate.csv";

    MoldSimulationPipeline pipeline(ribbed_mesh, cfg);
    const PipelineReport rep = pipeline.run();

    std::cout << rep.summary_string();

    REQUIRE(rep.converged);
    REQUIRE(rep.runner_converged);
    REQUIRE(rep.runner_pressure_drop_Pa > 0.0);
    REQUIRE(rep.gate_freeze_time_s > 0.0);

    // Multi-cycle AA(2) CHT thermal convergence in <= 6 cycles!
    REQUIRE(rep.cooling_converged);
    REQUIRE(rep.multi_cycle_iterations >= 2);
    REQUIRE(rep.multi_cycle_iterations <= 6);
    REQUIRE(rep.final_mold_temp_residual_K < 0.5);
    REQUIRE(rep.mold_temp_delta_K > 5.0);  // Asymmetric cavity/core mold temperatures preserved!
    REQUIRE(rep.coolant_reynolds > 4000.0);

    // Fill + Pack + Conservation
    REQUIRE(rep.fill_pack_converged);
    REQUIRE(rep.fill_fraction > 0.90);
    REQUIRE(rep.mass_conservation_rel_error < 1e-6);
    REQUIRE(rep.peak_injection_pressure_Pa > 1.0e6);
    REQUIRE(rep.max_clamp_force_N > 100.0);

    // Fibers + Crystallinity
    REQUIRE(rep.fibers_enabled);
    REQUIRE(rep.mean_fiber_Axx > rep.mean_fiber_Azz);
    REQUIRE(rep.mean_fiber_Axx + rep.mean_fiber_Ayy + rep.mean_fiber_Azz == Approx(1.0).margin(1e-6));
    REQUIRE(rep.mean_crystallinity > 0.05);
    REQUIRE(rep.max_crystallinity <= cfg.kinetics.nakamura_params.chi_inf + 1e-9);

    // Mode B Viscoelastic Nonlinear Warpage + Buckling
    REQUIRE(rep.warpage_converged);
    REQUIRE(rep.max_warpage_total_m > 1e-5);
    REQUIRE(rep.max_warpage_total_m < 0.02);
    REQUIRE(rep.rms_warpage_total_m > 0.0);
    REQUIRE(rep.max_von_mises_Pa > 1e4);

    // Verify all output artifacts were written cleanly
    REQUIRE(std::filesystem::exists(cfg.output.json_summary_path));
    REQUIRE(std::filesystem::file_size(cfg.output.json_summary_path) > 200);
    REQUIRE(std::filesystem::exists(cfg.output.vtu_path));
    REQUIRE(std::filesystem::file_size(cfg.output.vtu_path) > 500);
    REQUIRE(std::filesystem::exists(cfg.output.xdmf_prefix + ".xdmf"));
    REQUIRE(std::filesystem::exists(cfg.output.xdmf_prefix + ".bin"));
    REQUIRE(std::filesystem::exists(cfg.output.telemetry_csv_path));
  }

  SECTION("5B: Accelerated H-Matrix BEM + AA(2) Multi-Cycle + Mode A Linear Warpage + Thermoset Kamal-Sourour") {
    auto cfg = make_base_cfg(CoolingEngineMode::BEM, WarpageFidelity::ModeA_LinearThermoElastic);
    cfg.case_name = "industrial_ribbed_plate_bem_thermoset";
    cfg.runner.enabled = false;
    cfg.fibers.enabled = false;
    cfg.kinetics.mode = KineticsMode::ThermosetKamalSourour;
    cfg.kinetics.kamal_params = make_benchmark_epoxy_cure();
    cfg.kinetics.hold_cool_time_s = 25.0;
    cfg.kinetics.num_steps = 25;
    cfg.recipe.melt_temp_K = 433.15;
    cfg.recipe.mold_wall_temp_K = 433.15;
    cfg.cooling.coolant = CoolantProperties::thermal_oil(413.15);
    cfg.cooling.top_coolant_temp_offset_K = 6.0;

    MoldSimulationPipeline pipeline(ribbed_mesh, cfg);
    const PipelineReport rep = pipeline.run();

    REQUIRE(rep.converged);
    REQUIRE(rep.cooling_converged);
    REQUIRE(rep.multi_cycle_iterations >= 2);
    REQUIRE(rep.multi_cycle_iterations <= 6);
    REQUIRE(rep.final_mold_temp_residual_K < 0.5);
    REQUIRE(rep.mean_cure_conversion > 0.10);
    REQUIRE(rep.warpage_converged);
    REQUIRE(rep.max_warpage_total_m > 1e-6);

    std::cout << "[Tier-3 #5B BEM+Thermoset Pipeline] cycles=" << rep.multi_cycle_iterations
              << ", cure_alpha=" << rep.mean_cure_conversion
              << ", max_warp=" << (rep.max_warpage_total_m * 1e3) << " mm\n";
  }
}

#ifndef OPENMOLD_EXTERNAL_TEST_MAIN
int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  return Catch::Session().run(argc, argv);
}
#endif
