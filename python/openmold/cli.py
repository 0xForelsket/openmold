# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unified OpenMold command-line interface (`python3 -m openmold.cli` / `openmold`).

Subcommands:
    openmold info [--json]
    openmold validate-db [path] [--json]
    openmold fit <cross-wlf|tait> <csv> [options...]
    openmold import-udb <input.udb> [-o <out.json>] [--no-validate]
    openmold run <case.json|case.yaml> [-o <out_dir>]
    openmold serve [--host 0.0.0.0] [--port 8080]
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Sequence

os.environ.setdefault("OMP_PROC_BIND", "false")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np


def _find_repo_root() -> Path:
    """Locate the OpenMold repository root containing materials_db/."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "materials_db" / "resins").is_dir():
            return parent
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        if (parent / "materials_db" / "resins").is_dir():
            return parent
    return here.parent.parent.parent


def _ensure_paths() -> Path:
    repo = _find_repo_root()
    py_src = repo / "python"
    pkg_src = py_src / "openmold"
    for cand in sorted((repo / "build").glob("*/python")):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    if str(repo) not in sys.path:
        sys.path.append(str(repo))
    if str(py_src) not in sys.path:
        sys.path.append(str(py_src))

    # Ensure source tree submodules take precedence if build copy lacks new modules
    if "openmold" in sys.modules:
        pkg = sys.modules["openmold"]
        if hasattr(pkg, "__path__") and str(pkg_src) not in pkg.__path__:
            pkg.__path__.insert(0, str(pkg_src))
    return repo


def _load_core() -> Any | None:
    _ensure_paths()
    try:
        import openmold as om  # type: ignore

        if hasattr(om, "kokkos_backend"):
            return om
    except ImportError:
        pass
    return None


def _parse_scalar_yaml(token: str) -> Any:
    s = token.strip()
    if not s or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar_yaml(p) for p in inner.split(",")]
    try:
        if re.match(r"^[+-]?\d+$", s):
            return int(s)
        return float(s)
    except ValueError:
        return s


def _simple_yaml_load(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML subset parser for case configs when PyYAML is absent."""
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, stripped.strip()))

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        is_list = lines[idx][1].startswith("- ")
        if is_list:
            out_list: list[Any] = []
            while idx < len(lines) and lines[idx][0] >= min_indent and lines[idx][1].startswith("- "):
                item_indent, content = lines[idx]
                rest = content[2:].strip()
                idx += 1
                if ":" in rest and not rest.startswith(("[", '"', "'")):
                    k, v = rest.split(":", 1)
                    d: dict[str, Any] = {k.strip(): _parse_scalar_yaml(v) if v.strip() else None}
                    if idx < len(lines) and lines[idx][0] > item_indent:
                        sub, idx = parse_block(idx, lines[idx][0])
                        if isinstance(sub, dict):
                            d.update(sub)
                    out_list.append(d)
                elif rest:
                    out_list.append(_parse_scalar_yaml(rest))
                elif idx < len(lines) and lines[idx][0] > item_indent:
                    sub, idx = parse_block(idx, lines[idx][0])
                    out_list.append(sub)
            return out_list, idx

        out_dict: dict[str, Any] = {}
        while idx < len(lines) and lines[idx][0] >= min_indent:
            cur_indent, content = lines[idx]
            if cur_indent > min_indent or ":" not in content:
                break
            k, v = content.split(":", 1)
            key = k.strip()
            val_str = v.strip()
            idx += 1
            if val_str:
                out_dict[key] = _parse_scalar_yaml(val_str)
            elif idx < len(lines) and lines[idx][0] > cur_indent:
                sub, idx = parse_block(idx, lines[idx][0])
                out_dict[key] = sub
            else:
                out_dict[key] = None
        return out_dict, idx

    parsed, _ = parse_block(0, lines[0][0] if lines else 0)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level case configuration must be a mapping/object.")
    return parsed


def load_case_file(case_path: str | Path) -> dict[str, Any]:
    """Load a simulation case file from JSON or YAML."""
    p = Path(case_path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(raw)
        except ImportError:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = _simple_yaml_load(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Case file '{p}' must contain a JSON/YAML object.")
    return data


def _resolve_material_path(material_spec: str, resins_dir: Path) -> Path:
    p = Path(material_spec)
    if p.is_file():
        return p
    direct = resins_dir / material_spec
    if direct.is_file():
        return direct
    with_ext = resins_dir / f"{material_spec}.json"
    if with_ext.is_file():
        return with_ext
    # Match by OPMS metadata.id or normalized stem
    target = material_spec.strip().lower()
    for fp in sorted(resins_dir.glob("*.json")):
        if fp.stem.lower() == target:
            return fp
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
            if str(doc.get("metadata", {}).get("id", "")).lower() == target:
                return fp
        except Exception:
            continue
    raise FileNotFoundError(
        f"Material '{material_spec}' not found as file or in catalog '{resins_dir}'."
    )


def _cmd_info(args: argparse.Namespace) -> int:
    repo = _ensure_paths()
    om = _load_core()
    resins_dir = Path(args.resins_dir) if args.resins_dir else (repo / "materials_db" / "resins")

    resin_files = sorted(resins_dir.glob("*.json")) if resins_dir.is_dir() else []
    class_counts: dict[str, int] = {}
    families: set[str] = set()
    for fp in resin_files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
            meta = doc.get("metadata", {})
            pc = str(meta.get("polymer_class", "unknown"))
            class_counts[pc] = class_counts.get(pc, 0) + 1
            if meta.get("family"):
                families.add(str(meta["family"]))
        except Exception:
            continue

    candidate_modules = [
        "HybridMesh",
        "BLMMesher",
        "UsdBRepAdapter",
        "FillPackSolver",
        "ProcessController",
        "PolymerMaterial",
        "RunnerNetworkSolver",
        "CHTSolver",
        "BEMSolver",
        "FiberOrientationSolver",
        "WarpageSolver",
        "CureIntegrator",
        "GasAssistSolver",
        "MultiShotOrchestrator",
    ]
    available_modules = [m for m in candidate_modules if om is not None and hasattr(om, m)]
    backend = om.kokkos_backend() if om is not None else "unavailable"

    payload = {
        "version": "0.6.0",
        "kokkos_backend": backend,
        "core_available": om is not None,
        "cpp_modules": available_modules,
        "resin_catalog_dir": str(resins_dir),
        "resin_count": len(resin_files),
        "polymer_classes": class_counts,
        "families_count": len(families),
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"OpenMold v{payload['version']}")
        print(f"  Kokkos Backend : {payload['kokkos_backend']}")
        print(f"  C++ Core Ready : {payload['core_available']}")
        print(f"  C++ Modules    : {', '.join(available_modules) if available_modules else 'none'}")
        print(f"  Resin Catalog  : {payload['resin_count']} resins across {payload['families_count']} families ({resins_dir})")
        if class_counts:
            breakdown = ", ".join(f"{k}={v}" for k, v in sorted(class_counts.items()))
            print(f"  Classes        : {breakdown}")
    return 0


def _cmd_validate_db(args: argparse.Namespace) -> int:
    repo = _ensure_paths()
    from openmold.materials.opms_validator import validate_directory, validate_opms_file

    target = Path(args.path) if args.path else (repo / "materials_db" / "resins")
    if target.is_dir():
        results = validate_directory(target)
    elif target.is_file():
        results = {target.name: validate_opms_file(target)}
    else:
        print(f"ERROR: Path does not exist: {target}", file=sys.stderr)
        return 1

    passed = sum(1 for r in results.values() if r.valid)
    failed = len(results) - passed
    if args.json:
        out = {
            "path": str(target),
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "all_valid": failed == 0 and len(results) > 0,
            "details": {
                name: {
                    "valid": r.valid,
                    "errors": r.errors,
                    "warnings": r.warnings,
                    "summary": r.summary,
                }
                for name, r in results.items()
            },
        }
        print(json.dumps(out, indent=2))
    else:
        for name, res in results.items():
            tag = "PASS" if res.valid else "FAIL"
            print(f"[{tag}] {name} ({res.summary.get('id', '?')})")
            for w in res.warnings:
                print(f"  WARN: {w}")
            for e in res.errors:
                print(f"  ERROR: {e}")
        print(f"Validated {len(results)} resin(s): {passed} passed, {failed} failed.")
    return 0 if (failed == 0 and len(results) > 0) else 1


def _cmd_fit(args: argparse.Namespace) -> int:
    _ensure_paths()
    from openmold.materials.curve_fitter import main as fit_main

    return int(fit_main(args.fit_args))


def _cmd_import_udb(args: argparse.Namespace) -> int:
    _ensure_paths()
    from openmold.materials.udb_importer import import_udb_file

    doc = import_udb_file(args.input, args.output, validate=not args.no_validate)
    if args.output is None:
        print(json.dumps(doc, indent=2))
    else:
        print(f"Imported '{args.input}' -> '{args.output}' (id={doc['metadata']['id']})")
    return 0


def run_simulation_case(case: dict[str, Any], out_dir: Path, resins_dir: Path) -> dict[str, Any]:
    """Execute a real C++ `_openmold_core` simulation case and export VTU/XDMF + JSON summary."""
    om = _load_core()
    if om is None:
        raise RuntimeError(
            "Compiled C++ extension '_openmold_core' is not available. "
            "Build OpenMold with CMake (`cmake --build --preset cpu-openmp`) first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    case_name = str(case.get("name", "openmold_case"))
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", case_name).strip("_") or "openmold_case"
    mode = str(case.get("mode", "fill_pack")).lower()

    # 1. Material
    mat_spec = str(case.get("material", "generic-abs-v1"))
    mat_path = _resolve_material_path(mat_spec, resins_dir)
    mat_doc = json.loads(mat_path.read_text(encoding="utf-8"))
    mat_cpp = om.load_opms_json(str(mat_path))

    # 2. HybridMesh (thin-wall BLM prism mesh by default)
    mcfg = case.get("mesh", {}) or {}
    mesh_type = str(mcfg.get("type", "blm_prism")).lower()
    lx = float(mcfg.get("lx", 0.06))
    ly = float(mcfg.get("ly", 0.02))
    thickness = float(mcfg.get("thickness", mcfg.get("lz", 0.002)))
    nx = int(mcfg.get("nx", 8))
    ny = int(mcfg.get("ny", 2))
    n_prism = int(mcfg.get("n_prism", 2))
    n_core = int(mcfg.get("n_core", 2))
    growth = float(mcfg.get("growth_ratio", 1.2))
    nz = int(mcfg.get("nz", max(4, 2 * n_prism + n_core)))

    if mesh_type == "box_hex":
        mesh = om.make_box_hex_mesh(nx, ny, nz, lx, ly, thickness)
    else:
        mesh = om.make_thin_wall_blm_prism_mesh(nx, ny, n_prism, n_core, lx, ly, thickness, growth)

    pcfg = case.get("process", {}) or {}
    pw = mat_doc.get("processing_window", {})
    T_melt = float(pcfg.get("melt_temp_K", np.mean(pw.get("melt_temp_K", [513.15, 533.15]))))
    T_mold = float(pcfg.get("mold_temp_K", np.mean(pw.get("mold_temp_K", [333.15, 353.15]))))
    T_eject = float(pcfg.get("eject_temp_K", pw.get("eject_temp_K", 363.15)))

    summary: dict[str, Any] = {
        "case_name": case_name,
        "mode": mode,
        "kokkos_backend": om.kokkos_backend(),
        "material_id": mat_doc.get("metadata", {}).get("id", mat_path.stem),
        "material_file": str(mat_path),
        "mesh": {
            "type": mesh_type,
            "num_nodes": int(mesh.num_nodes()),
            "num_cells": int(mesh.num_cells()),
            "num_faces": int(mesh.num_faces()),
            "total_volume_m3": float(mesh.total_volume()),
        },
        "outputs": {},
    }

    if mode == "thin_wall_conduction":
        k_val = float(mat_cpp.thermal_conductivity(0.5 * (T_melt + T_mold)))
        source_const = float(pcfg.get("volumetric_heat_source_W_m3", 1.0e5))
        t_field, solve_res = om.solve_thin_wall_conduction(
            mesh,
            diffusivity=k_val,
            t_zmin=T_mold,
            t_zmax=T_mold,
            source_const=source_const,
        )
        vtu_path = out_dir / f"{slug}.vtu"
        xdmf_prefix = out_dir / slug
        fields = [("temperature_K", np.asarray(t_field, dtype=np.float64))]
        om.write_vtu(str(vtu_path), mesh, fields)
        om.write_xdmf_binary(str(xdmf_prefix), mesh, fields)
        summary["conduction"] = {
            "converged": bool(solve_res.converged),
            "iterations": int(solve_res.iterations),
            "final_residual": float(solve_res.final_residual),
            "min_temp_K": float(np.min(t_field)),
            "max_temp_K": float(np.max(t_field)),
        }
        summary["outputs"] = {
            "vtu": str(vtu_path),
            "xdmf": str(xdmf_prefix.with_suffix(".xdmf")),
        }
    else:
        # Real 3D C++ Fill+Pack (+ optional Warpage when mode == "coupled")
        t_fill = float(pcfg.get("target_fill_time_s", 0.6))
        t_pack = float(pcfg.get("packing_duration_s", 0.25))
        t_cool = float(pcfg.get("cooling_duration_s", 0.05))
        v_inlet = float(pcfg.get("inlet_velocity_m_s", max(lx / max(t_fill, 0.05), 0.05)))
        p_pack = float(pcfg.get("packing_pressure_Pa", 3.5e7))
        vp_frac = float(pcfg.get("vp_switch_volume_fraction", 0.94))

        recipe = om.ProcessRecipe()
        recipe.melt_temp_K = T_melt
        recipe.mold_wall_temp_K = T_mold
        recipe.target_fill_time = t_fill
        recipe.packing_duration = t_pack
        recipe.cooling_duration = t_cool
        recipe.velocity_profile = om.PiecewiseProfile([(0.0, v_inlet), (0.85, v_inlet), (1.0, 0.7 * v_inlet)])
        recipe.packing_pressure_profile = om.PiecewiseProfile([(0.0, p_pack), (max(t_pack, 0.05), 0.75 * p_pack)])
        recipe.vp_switchover.volume_fraction = vp_frac
        recipe.vp_switchover.max_inj_pressure = float(pcfg.get("max_inj_pressure_Pa", 1.8e8))
        recipe.limits.max_injection_pressure = float(pcfg.get("max_machine_pressure_Pa", 2.0e8))
        recipe.limits.max_clamp_force = float(pcfg.get("max_clamp_force_N", 5.0e6))

        gate = om.ValveGateSpec()
        gate.patch_name = "x_min"
        gate.patch_id = mesh.patch_id("x_min")
        gate.trigger = om.ValveTrigger.AlwaysOpen
        recipe.valve_gates = [gate]

        controller = om.ProcessController(recipe)

        cfg = om.FillPackConfig()
        cfg.dt_init = float(pcfg.get("dt_init_s", 0.015))
        cfg.dt_min = 1.0e-4
        cfg.dt_max = float(pcfg.get("dt_max_s", 0.03))
        cfg.cfl_max = 0.45
        cfg.max_steps = int(pcfg.get("max_steps", 300))
        cfg.end_time = float(pcfg.get("end_time_s", t_fill + t_pack + t_cool + 0.3))
        cfg.max_pimple_iters = 3
        cfg.max_visc_ratio = 1.0e3
        cfg.T_init = T_mold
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

        solver = om.FillPackSolver(mesh, mat_cpp, cfg)

        wall = om.PatchBC()
        wall.type = om.PatchBCType.Wall
        wall.fixed_temp = True
        wall.temperature = T_mold
        for pname in ("z_min", "z_max", "y_min", "y_max"):
            solver.set_patch_bc(pname, wall)

        inlet = om.PatchBC()
        inlet.type = om.PatchBCType.Inlet
        inlet.fixed_pressure = False
        inlet.velocity = om.Vec3(v_inlet, 0.0, 0.0)
        inlet.fixed_temp = True
        inlet.temperature = T_melt
        solver.set_patch_bc("x_min", inlet)

        vent = om.PatchBC()
        vent.type = om.PatchBCType.Vent
        vent.pressure = cfg.p_ambient
        solver.set_patch_bc("x_max", vent)

        fp_res = solver.run_fill_pack(controller)
        st = solver.state()

        phi = np.asarray(st.phi(), dtype=np.float64)
        p_arr = np.asarray(st.p(), dtype=np.float64)
        T_arr = np.asarray(st.T(), dtype=np.float64)
        ft_arr = np.asarray(st.fill_time(), dtype=np.float64)
        ux_arr = np.asarray(st.ux(), dtype=np.float64)

        vtu_path = out_dir / f"{slug}.vtu"
        xdmf_prefix = out_dir / slug
        export_fields: list[tuple[str, np.ndarray]] = [
            ("phi", phi),
            ("pressure_Pa", p_arr),
            ("temperature_K", T_arr),
            ("fill_time_s", ft_arr),
            ("ux_m_s", ux_arr),
        ]

        summary["fill_pack"] = {
            "steps_taken": int(fp_res.steps_taken),
            "final_time_s": float(fp_res.final_time),
            "fill_fraction": float(fp_res.fill_fraction),
            "vp_switch_time_s": float(controller.vp_switch_time()),
            "max_pressure_Pa": float(fp_res.max_pressure),
            "max_pressure_MPa": float(fp_res.max_pressure / 1.0e6),
            "clamp_force_N": float(fp_res.clamp_force),
            "clamp_force_kN": float(fp_res.clamp_force / 1.0e3),
            "max_temperature_K": float(fp_res.max_temperature),
            "mass_conservation_rel_error": float(fp_res.mass_conservation_rel_error),
            "telemetry_samples": len(controller.telemetry()),
        }

        csv_path = out_dir / f"{slug}_telemetry.csv"
        controller.write_telemetry_csv(str(csv_path))

        # Coupled structural warpage using real C++ WarpageSolver
        if mode == "coupled" or bool(case.get("run_warpage", False)):
            mech = (mat_doc.get("mechanics") or {}).get("matrix") or {}
            E_Pa = float(mech.get("E_Pa", 2.3e9))
            nu = float(mech.get("nu", 0.39))
            cte = float(mech.get("cte_1_K", 8.0e-5))
            dT_cool = max(T_eject - 298.15, 25.0)
            # Anisotropic shrinkage strain from Tait density ratio + thermal contraction
            rho_pack = mat_cpp.density(max(T_eject, 310.0), max(float(np.mean(p_arr)), 101325.0))
            rho_amb = mat_cpp.density(298.15, 101325.0)
            vol_shrink = max(0.0, 1.0 - rho_pack / max(rho_amb, 1.0))
            eps_lin = -(vol_shrink / 3.0 + 0.35 * cte * dT_cool)
            eps0 = [eps_lin, eps_lin * 1.15, eps_lin, 0.0, 0.0, 0.0]

            wprob = om.WarpageProblem.make_uniform_isotropic(mesh.num_cells(), E_Pa, nu, eps0)
            wopts = om.WarpageSolverOptions()
            wopts.auto_321_stabilization = True
            wsolver = om.WarpageSolver()
            wres = wsolver.solve_linear(mesh, wprob, wopts)
            vm = np.asarray(wres.cell_von_mises(), dtype=np.float64)
            export_fields.append(("von_mises_Pa", vm))
            summary["warpage"] = {
                "converged": bool(wres.converged),
                "solver_used": str(wres.solver_used),
                "max_displacement_m": float(wres.max_displacement),
                "max_displacement_mm": float(wres.max_displacement * 1000.0),
                "max_von_mises_Pa": float(wres.max_von_mises),
                "max_von_mises_MPa": float(wres.max_von_mises / 1.0e6),
            }

        om.write_vtu(str(vtu_path), mesh, export_fields)
        om.write_xdmf_binary(str(xdmf_prefix), mesh, export_fields)
        summary["outputs"] = {
            "vtu": str(vtu_path),
            "xdmf": str(xdmf_prefix.with_suffix(".xdmf")),
            "telemetry_csv": str(csv_path),
        }

    summary_path = out_dir / f"{slug}_summary.json"
    summary["outputs"]["summary_json"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _cmd_run(args: argparse.Namespace) -> int:
    repo = _ensure_paths()
    resins_dir = Path(args.resins_dir) if args.resins_dir else (repo / "materials_db" / "resins")
    case = load_case_file(args.case)
    out_dir = Path(args.output_dir) if args.output_dir else (Path(args.case).resolve().parent / "openmold_out")
    summary = run_simulation_case(case, out_dir, resins_dir)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    repo = _ensure_paths()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    daemon_mod = importlib.import_module("server.daemon")
    import uvicorn

    resins_dir = Path(args.resins_dir) if args.resins_dir else None
    app = daemon_mod.create_app(resins_dir=resins_dir)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openmold",
        description="OpenMold unified CLI — material catalog, curve fitting, .udb import, C++ simulation runner, and telemetry server.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print Kokkos backend, available C++ modules, and resin catalog stats.")
    p_info.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_info.add_argument("--resins-dir", default=None, help="Optional override for materials_db/resins directory.")
    p_info.set_defaults(func=_cmd_info)

    p_val = sub.add_parser("validate-db", help="Validate all OPMS v1 resins in materials_db/resins/.")
    p_val.add_argument("path", nargs="?", default=None, help="Resin JSON file or directory (default: materials_db/resins).")
    p_val.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_val.set_defaults(func=_cmd_validate_db)

    p_fit = sub.add_parser("fit", help="Fit Cross-WLF or 2-Domain Tait parameters from rheometer/pvT CSVs.")
    p_fit.add_argument("fit_args", nargs=argparse.REMAINDER, help="Arguments forwarded to openmold-fit (e.g. cross-wlf data.csv).")
    p_fit.set_defaults(func=_cmd_fit)

    p_udb = sub.add_parser("import-udb", help="Convert Moldflow .udb/.21000 card to OPMS v1 JSON.")
    p_udb.add_argument("input", help="Path to input .udb or .21000 material card.")
    p_udb.add_argument("-o", "--output", default=None, help="Output OPMS JSON path.")
    p_udb.add_argument("--no-validate", action="store_true", help="Skip OPMS physics validation.")
    p_udb.set_defaults(func=_cmd_import_udb)

    p_run = sub.add_parser("run", help="Run a real C++ _openmold_core simulation case (JSON or YAML) and write VTU/XDMF + summary.")
    p_run.add_argument("case", help="Path to simulation case .json or .yaml file.")
    p_run.add_argument("-o", "--output-dir", default=None, help="Output directory for VTU/XDMF/summary files.")
    p_run.add_argument("--resins-dir", default=None, help="Optional override for materials_db/resins directory.")
    p_run.set_defaults(func=_cmd_run)

    p_srv = sub.add_parser("serve", help="Start the OpenMold headless FastAPI + WebSocket telemetry daemon.")
    p_srv.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    p_srv.add_argument("--resins-dir", default=None, help="Optional override for materials_db/resins directory.")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def serve_main(argv: Sequence[str] | None = None) -> int:
    return main(["serve", *(list(argv) if argv is not None else sys.argv[1:])])


if __name__ == "__main__":
    sys.exit(main())
