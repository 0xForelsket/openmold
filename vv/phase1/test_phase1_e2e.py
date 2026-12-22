"""Phase 1 End-to-End Python SDK & V&V Integration Tests for OpenMold."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import openmold
import openmold.materials as om_mat

REPO_ROOT = Path(__file__).resolve().parents[2]
RESINS_DIR = REPO_ROOT / "materials_db" / "resins"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def test_cpp_python_opms_parity_all_resins():
    """C++ load_opms_json evaluators must match Python OPMS evaluators to machine precision."""
    for resin_path in sorted(RESINS_DIR.glob("*.json")):
        doc = json.loads(resin_path.read_text(encoding="utf-8"))
        val = om_mat.validate_opms_dict(doc)
        assert val.valid, f"{resin_path.name} failed validation: {val.errors}"

        mat = openmold.load_opms_json(str(resin_path))
        T_melt = float(np.mean(doc["processing_window"]["melt_temp_K"]))
        T_solid = float(doc["processing_window"]["mold_temp_K"][0])
        p_test = 4.0e7

        # Specific volume parity in melt and solid domains
        for T in (T_melt, T_solid):
            v_py = float(om_mat.eval_tait_specific_volume(T, p_test, doc["pvt"]["params"]))
            v_cpp = mat.specific_volume(T, p_test)
            assert np.isclose(v_cpp, v_py, rtol=1e-10), f"{resin_path.name} pvT mismatch at T={T}"
            assert np.isclose(mat.density(T, p_test), 1.0 / v_py, rtol=1e-10)
            assert mat.compressibility_drho_dp(T, p_test) > 0.0

        # Viscosity parity
        model = doc["rheology"]["model"]
        params = doc["rheology"]["params"]
        if model == "cross_wlf":
            nf = doc["rheology"].get("no_flow_temp_K")
            for gd in (1.0, 100.0, 5000.0):
                eta_py = float(om_mat.eval_cross_wlf(gd, T_melt, p_test, params, no_flow_temp_K=nf))
                eta_cpp = mat.viscosity(gd, T_melt, p_test)
                assert np.isclose(eta_cpp, eta_py, rtol=1e-10), f"{resin_path.name} Cross-WLF mismatch"
        elif model == "castro_macosko":
            for alpha in (0.0, 0.15):
                eta_py = float(om_mat.eval_castro_macosko(100.0, T_melt, alpha, params))
                eta_cpp = mat.viscosity(100.0, T_melt, 0.0, alpha)
                assert np.isclose(eta_cpp, eta_py, rtol=1e-10), f"{resin_path.name} Castro-Macosko mismatch"

        # Thermal tables parity
        cp_py = float(om_mat.eval_thermal_table(T_melt, doc["thermal"]["cp_table_J_kgK"]))
        k_py = float(om_mat.eval_thermal_table(T_melt, doc["thermal"]["k_table_W_mK"]))
        assert np.isclose(mat.cp(T_melt), cp_py, rtol=1e-10)
        assert np.isclose(mat.thermal_conductivity(T_melt), k_py, rtol=1e-10)


def test_python_sdk_poiseuille_and_brinkman_vv():
    """Verify Power-Law Poiseuille (<1.0%) and Newtonian Brinkman heating (<1.5%) via Python SDK."""
    L, W, H = 0.04, 0.01, 0.002
    half_H = 0.5 * H
    blm = openmold.make_thin_wall_blm_prism_mesh(3, 1, 10, 6, L, W, H, 1.2)
    cz = blm.cell_centroids()[:, 2]
    vol = blm.cell_volumes()

    # 1. Power-law n=0.4 slit Poiseuille
    K, n, G = 5000.0, 0.4, 2.0e7
    dp = G * L
    mat_pl = openmold.make_power_law_fluid(K, n, 1000.0, 2000.0, 0.2)

    cfg = openmold.FillPackConfig()
    cfg.alpha_u = 1.0
    cfg.alpha_p = 0.8
    cfg.alpha_eta = 0.6
    cfg.p_ambient = 0.0

    solver = openmold.FillPackSolver(blm, mat_pl, cfg)
    wall = openmold.PatchBC()
    wall.type = openmold.PatchBCType.Wall
    wall.fixed_temp = True
    wall.temperature = 513.15
    solver.set_patch_bc("z_min", wall)
    solver.set_patch_bc("z_max", wall)

    sym = openmold.PatchBC()
    sym.type = openmold.PatchBCType.Symmetry
    sym.fixed_temp = False
    solver.set_patch_bc("y_min", sym)
    solver.set_patch_bc("y_max", sym)

    inlet = openmold.PatchBC()
    inlet.type = openmold.PatchBCType.Inlet
    inlet.fixed_pressure = True
    inlet.pressure = dp
    inlet.fixed_temp = False
    solver.set_patch_bc("x_min", inlet)

    outlet = openmold.PatchBC()
    outlet.type = openmold.PatchBCType.Outlet
    outlet.fixed_pressure = True
    outlet.pressure = 0.0
    outlet.fixed_temp = False
    solver.set_patch_bc("x_max", outlet)

    opts = openmold.SteadySlitOptions()
    opts.max_outer_iters = 250
    opts.tol = 1e-7
    opts.T_init = 513.15
    opts.p_init = 0.5 * dp
    opts.solve_energy = False

    res = solver.solve_steady_slit_flow(opts)
    assert res.converged

    ux = solver.state().ux()
    inv_n = 1.0 / n
    u_exact = (n / (n + 1.0)) * (G / K) ** inv_n * (
        half_H ** (1.0 + inv_n) - np.abs(half_H - cz) ** (1.0 + inv_n)
    )
    rel_u_l2 = np.sqrt(np.sum((ux - u_exact) ** 2 * vol) / np.sum(u_exact ** 2 * vol))
    assert rel_u_l2 < 0.01

    # 2. Newtonian Brinkman viscous heating
    eta_b, k_b, G_b, Tw_b = 200.0, 0.2, 6.0e7, 473.15
    dp_b = G_b * L
    mat_b = openmold.make_power_law_fluid(eta_b, 1.0, 1000.0, 2000.0, k_b)
    cfg_b = openmold.FillPackConfig()
    cfg_b.alpha_u = 1.0
    cfg_b.alpha_p = 0.8
    cfg_b.alpha_T = 0.9
    cfg_b.p_ambient = 0.0

    solver_b = openmold.FillPackSolver(blm, mat_b, cfg_b)
    wall.temperature = Tw_b
    solver_b.set_patch_bc("z_min", wall)
    solver_b.set_patch_bc("z_max", wall)
    solver_b.set_patch_bc("y_min", sym)
    solver_b.set_patch_bc("y_max", sym)
    inlet.pressure = dp_b
    solver_b.set_patch_bc("x_min", inlet)
    solver_b.set_patch_bc("x_max", outlet)

    opts_b = openmold.SteadySlitOptions()
    opts_b.max_outer_iters = 150
    opts_b.tol = 1e-8
    opts_b.T_init = Tw_b
    opts_b.p_init = 0.5 * dp_b
    opts_b.solve_energy = True
    opts_b.include_viscous_heating = True
    opts_b.include_thermal_convection = False

    res_b = solver_b.solve_steady_slit_flow(opts_b)
    assert res_b.converged
    dT_exact = (G_b ** 2 * half_H ** 4) / (12.0 * eta_b * k_b)
    dT_num = res_b.max_temperature - Tw_b
    assert abs(dT_num - dT_exact) / dT_exact < 0.015


def test_python_sdk_tait_packing_and_shrinkage():
    """Verify compressible 2-domain Tait pvT packing & shrinkage (<0.2%, mass <1e-6) via Python SDK."""
    mat = openmold.load_opms_json(str(RESINS_DIR / "generic_abs.json"))
    mesh = openmold.make_box_hex_mesh(6, 2, 4, 0.03, 0.01, 0.002)

    T_init, T_amb, p_amb, p_pack = 513.15, 298.15, 101325.0, 6.0e7
    cfg = openmold.FillPackConfig()
    cfg.p_ambient = p_amb
    cfg.compressible_packing = True
    solver = openmold.FillPackSolver(mesh, mat, cfg)

    wall = openmold.PatchBC()
    wall.type = openmold.PatchBCType.Wall
    wall.fixed_temp = False
    wall.h_conv = 0.0
    for pname in ("x_max", "y_min", "y_max", "z_min", "z_max"):
        solver.set_patch_bc(pname, wall)

    gate = openmold.PatchBC()
    gate.type = openmold.PatchBCType.Inlet
    gate.fixed_pressure = True
    gate.pressure = p_pack
    gate.fixed_temp = True
    gate.temperature = T_init
    solver.set_patch_bc("x_min", gate)

    opts = openmold.TaitPackingOptions()
    opts.T_init = T_init
    opts.p_init = p_amb
    opts.T_ambient = T_amb
    opts.p_ambient = p_amb
    opts.total_time = 0.5
    opts.dt = 0.025
    opts.solve_energy = False
    opts.gate_pressure_profile = openmold.PiecewiseProfile(
        [(0.0, p_amb), (0.1, p_pack), (0.5, p_pack)]
    )

    res = solver.solve_tait_cavity_packing(opts)
    assert res.converged
    rho_exact = mat.density(T_init, p_pack)
    shrink_exact = 1.0 - rho_exact / mat.density(T_amb, p_amb)
    assert abs(res.avg_pressure - p_pack) / p_pack < 0.002
    assert abs(res.volumetric_shrinkage - shrink_exact) / shrink_exact < 0.002
    assert res.mass_conservation_rel_error < 1e-6


def test_python_sdk_full_3d_fill_pack_e2e(tmp_path: Path):
    """End-to-end 3D thin-wall BLM plate Fill -> V/P Switchover -> Pack + telemetry + VTU/XDMF."""
    L, W, H = 0.06, 0.02, 0.002
    plate = openmold.make_thin_wall_blm_prism_mesh(8, 2, 2, 2, L, W, H, 1.2)
    mat = openmold.load_opms_json(str(RESINS_DIR / "generic_abs.json"))

    recipe = openmold.ProcessRecipe()
    recipe.melt_temp_K = 513.15
    recipe.mold_wall_temp_K = 353.15
    recipe.target_fill_time = 0.6
    recipe.packing_duration = 0.25
    recipe.cooling_duration = 0.05
    recipe.velocity_profile = openmold.PiecewiseProfile([(0.0, 0.12), (0.8, 0.12), (1.0, 0.08)])
    recipe.packing_pressure_profile = openmold.PiecewiseProfile([(0.0, 3.5e7), (0.25, 2.5e7)])
    recipe.vp_switchover.volume_fraction = 0.94
    recipe.vp_switchover.max_inj_pressure = 1.8e8
    recipe.limits.max_injection_pressure = 2.0e8
    recipe.limits.max_clamp_force = 5.0e6

    gate = openmold.ValveGateSpec()
    gate.patch_name = "x_min"
    gate.patch_id = plate.patch_id("x_min")
    gate.trigger = openmold.ValveTrigger.AlwaysOpen
    recipe.valve_gates = [gate]

    controller = openmold.ProcessController(recipe)

    cfg = openmold.FillPackConfig()
    cfg.dt_init = 0.015
    cfg.dt_min = 1e-4
    cfg.dt_max = 0.03
    cfg.cfl_max = 0.45
    cfg.max_steps = 300
    cfg.end_time = 1.2
    cfg.max_pimple_iters = 3
    cfg.max_visc_ratio = 1e3
    cfg.T_init = recipe.mold_wall_temp_K
    cfg.p_init = 101325.0
    cfg.p_ambient = 101325.0
    cfg.phi_init = 0.0
    cfg.solve_energy = True
    cfg.include_viscous_heating = True
    cfg.include_compression_heating = True
    cfg.compressible_packing = True
    cfg.track_frozen_layer = True
    cfg.detect_weld_lines = True
    cfg.detect_air_traps = True

    solver = openmold.FillPackSolver(plate, mat, cfg)

    wall = openmold.PatchBC()
    wall.type = openmold.PatchBCType.Wall
    wall.fixed_temp = True
    wall.temperature = recipe.mold_wall_temp_K
    for pname in ("z_min", "z_max", "y_min", "y_max"):
        solver.set_patch_bc(pname, wall)

    inlet = openmold.PatchBC()
    inlet.type = openmold.PatchBCType.Inlet
    inlet.fixed_pressure = False
    inlet.velocity = openmold.Vec3(0.12, 0.0, 0.0)
    inlet.fixed_temp = True
    inlet.temperature = recipe.melt_temp_K
    solver.set_patch_bc("x_min", inlet)

    vent = openmold.PatchBC()
    vent.type = openmold.PatchBCType.Vent
    vent.pressure = cfg.p_ambient
    solver.set_patch_bc("x_max", vent)

    res = solver.run_fill_pack(controller)

    assert controller.vp_reason() == openmold.VPSwitchReason.VolumeFraction
    assert controller.vp_switch_time() > 0.0
    assert controller.stage() != openmold.MachineStage.Filling
    assert res.fill_fraction >= 0.90
    assert res.max_pressure > 5.0e6
    assert res.clamp_force > 0.0
    assert res.mass_conservation_rel_error < 1e-6

    st = solver.state()
    phi = st.phi()
    assert phi.shape == (plate.num_cells(),)
    assert np.all(phi >= 0.0) and np.all(phi <= 1.0)

    # Telemetry CSV export & VTU/XDMF visualization output
    csv_path = tmp_path / "telemetry.csv"
    controller.write_telemetry_csv(str(csv_path))
    assert csv_path.exists() and len(controller.telemetry()) >= res.steps_taken

    vtu_path = tmp_path / "plate_fill_pack.vtu"
    openmold.write_vtu(
        str(vtu_path),
        plate,
        [
            ("phi", phi),
            ("pressure_Pa", st.p()),
            ("temperature_K", st.T()),
            ("fill_time_s", st.fill_time()),
        ],
    )
    assert vtu_path.exists() and vtu_path.stat().st_size > 2000


def test_ci_workflow_yaml_valid():
    """Verify CMakePresets.json build/test presets are valid (and ci.yml if present)."""
    presets_path = REPO_ROOT / "CMakePresets.json"
    assert presets_path.exists(), "Missing CMakePresets.json"
    presets = json.loads(presets_path.read_text(encoding="utf-8"))
    cfg_names = {p["name"] for p in presets.get("configurePresets", [])}
    test_names = {p["name"] for p in presets.get("testPresets", [])}
    assert "cpu-openmp" in cfg_names and "cpu-openmp" in test_names

    if CI_WORKFLOW_PATH.exists():
        raw = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore

            parsed = yaml.safe_load(raw)
            assert isinstance(parsed, dict)
            assert "jobs" in parsed and "cpu-openmp" in parsed["jobs"]
            steps = parsed["jobs"]["cpu-openmp"]["steps"]
            joined = "\n".join(str(s.get("run", "")) for s in steps)
        except ImportError:
            joined = raw

        assert "cmake --preset cpu-openmp" in joined
        assert "cmake --build --preset cpu-openmp" in joined
        assert "ctest --preset cpu-openmp" in joined
        assert "pytest" in joined and "vv/phase0" in joined and "vv/phase1" in joined
