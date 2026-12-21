# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""Headless OpenMold Simulation Job & Live Telemetry Server Daemon.

Provides:
- REST API:
    GET  /health
    GET  /api/materials
    GET  /api/materials/{material_id}
    POST /api/jobs
    GET  /api/jobs
    GET  /api/jobs/{job_id}/status
    GET  /api/jobs/{job_id}/results
    DELETE /api/jobs/{job_id}
    POST /api/opt/gate-advisor
- Live WebSocket telemetry streaming:
    WS   /ws/jobs/{job_id}
  Streams per-step Fill/Pack/Cool/Warp telemetry (fill %, injection pressure,
  clamp force, melt-front temperature) plus downsampled 3D surface field buffers
  for 60 FPS rendering in OpenMold WebGPU Studio.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel, Field

# Ensure openmold (and compiled _openmold_core if present) plus openmold.opt are importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
_OPT_PKG_DIR = _PYTHON_DIR / "openmold"
for _cand_build_py in sorted((_REPO_ROOT / "build").glob("*/python")):
    if _cand_build_py.is_dir() and str(_cand_build_py) not in sys.path:
        sys.path.insert(0, str(_cand_build_py))
if str(_PYTHON_DIR) not in sys.path:
    sys.path.append(str(_PYTHON_DIR))

try:
    import openmold as _openmold_core  # noqa: E402

    if hasattr(_openmold_core, "__path__") and str(_OPT_PKG_DIR) not in _openmold_core.__path__:
        _openmold_core.__path__.append(str(_OPT_PKG_DIR))
    _HAS_OPENMOLD_CORE = hasattr(_openmold_core, "kokkos_backend")
except ImportError:
    # Fallback when _openmold_core C++ extension has not been compiled yet
    import types as _types

    _stub_pkg = _types.ModuleType("openmold")
    _stub_pkg.__path__ = [str(_OPT_PKG_DIR)]  # type: ignore[attr-defined]
    sys.modules["openmold"] = _stub_pkg
    _openmold_core = None
    _HAS_OPENMOLD_CORE = False

from openmold.opt.gate_advisor import GateAdvisor, SurfaceMesh  # noqa: E402
from openmold.opt.warpage_compensation import compute_flatness  # noqa: E402


# ---------------------------------------------------------------------------
# Pydantic Request / Response Schemas
# ---------------------------------------------------------------------------

class GeometryConfig(BaseModel):
    kind: str = Field(default="plate", description="'plate', 'box_shell', or 'custom'")
    lx: float = Field(default=0.12, gt=0.005, le=2.0)
    ly: float = Field(default=0.08, gt=0.005, le=2.0)
    lz: float = Field(default=0.03, gt=0.002, le=1.0)
    thickness: float = Field(default=0.0022, gt=0.0003, le=0.05)
    nx: int = Field(default=14, ge=3, le=60)
    ny: int = Field(default=10, ge=3, le=60)
    nz: int = Field(default=4, ge=2, le=30)
    vertices: list[list[float]] | None = None
    faces: list[list[int]] | None = None


class GatePoint(BaseModel):
    x: float
    y: float
    z: float = 0.0
    diameter_mm: float = Field(default=2.0, gt=0.2, le=20.0)
    valve_open_time_s: float = Field(default=0.0, ge=0.0)


class ProcessProfile(BaseModel):
    T_melt_K: float = Field(default=513.15, ge=350.0, le=750.0)
    T_mold_K: float = Field(default=333.15, ge=280.0, le=520.0)
    t_fill_s: float = Field(default=1.4, gt=0.05, le=60.0)
    P_pack_MPa: float = Field(default=62.0, ge=0.0, le=300.0)
    t_pack_s: float = Field(default=6.0, ge=0.0, le=180.0)
    t_cool_s: float = Field(default=14.0, ge=0.5, le=300.0)
    vp_switch_pct: float = Field(default=98.0, ge=70.0, le=100.0)
    max_pressure_MPa: float = Field(default=160.0, gt=10.0, le=400.0)
    max_clamp_kN: float = Field(default=1500.0, gt=10.0, le=100000.0)
    n_steps: int = Field(default=24, ge=6, le=120)
    step_delay_s: float = Field(default=0.015, ge=0.0, le=1.0)


class JobSubmitRequest(BaseModel):
    name: str = Field(default="OpenMold Simulation")
    material_id: str = Field(default="generic-abs-v1")
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    gates: list[GatePoint] = Field(default_factory=list)
    process: ProcessProfile = Field(default_factory=ProcessProfile)
    run_warpage: bool = Field(default=True)
    downsample_stride: int = Field(default=1, ge=1, le=16)


class GateAdvisorRequest(BaseModel):
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    power_law_n: float = Field(default=0.35, ge=0.05, le=1.0)
    multi_gate_counts: list[int] = Field(default_factory=lambda: [2])
    top_k: int = Field(default=5, ge=1, le=20)


# ---------------------------------------------------------------------------
# Material Catalog Loader (OPMS v1)
# ---------------------------------------------------------------------------

def _load_opms_materials(resins_dir: Path) -> dict[str, dict[str, Any]]:
    materials: dict[str, dict[str, Any]] = {}
    if resins_dir.is_dir():
        for fp in sorted(resins_dir.glob("*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                mat_id = data.get("metadata", {}).get("id") or fp.stem
                materials[mat_id] = data
            except Exception:
                continue

    if not materials:
        # Built-in fallback OPMS v1 resin so daemon always starts cleanly
        materials["generic-abs-v1"] = {
            "schema_version": "opms.v1",
            "metadata": {
                "id": "generic-abs-v1",
                "name": "Generic Injection-Molding Grade ABS",
                "family": "ABS",
                "polymer_class": "amorphous",
                "filler": None,
                "validation_status": "verified",
            },
            "rheology": {
                "model": "cross_wlf",
                "params": {"n": 0.28, "tau_star": 48000.0, "D1": 1.5e11, "D2": 373.15, "A1": 25.5, "A2_tilde": 51.6},
                "no_flow_temp_K": 413.15,
            },
            "processing_window": {
                "melt_temp_K": [493.15, 533.15],
                "mold_temp_K": [313.15, 353.15],
                "eject_temp_K": 363.15,
            },
        }
    return materials


def _material_summary(mat_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    meta = payload.get("metadata", {})
    rheo = payload.get("rheology", {})
    pw = payload.get("processing_window", {})
    return {
        "id": mat_id,
        "name": meta.get("name", mat_id),
        "family": meta.get("family", "Polymer"),
        "polymer_class": meta.get("polymer_class", "amorphous"),
        "filler": meta.get("filler"),
        "validation_status": meta.get("validation_status", "unverified"),
        "rheology_model": rheo.get("model", "cross_wlf"),
        "power_law_n": float(rheo.get("params", {}).get("n", 0.32)),
        "processing_window": pw,
    }


def _estimate_viscosity_Pa_s(mat: dict[str, Any], temp_K: float, shear_rate: float = 1000.0) -> float:
    """Evaluate representative melt viscosity from OPMS Cross-WLF or Castro-Macosko parameters."""
    rheo = mat.get("rheology", {})
    model = rheo.get("model", "cross_wlf")
    p = rheo.get("params", {})
    n = float(p.get("n", 0.30))
    tau_star = float(p.get("tau_star", 50000.0))

    if model == "cross_wlf":
        d1 = float(p.get("D1", 1.5e11))
        d2 = float(p.get("D2", 373.15))
        a1 = float(p.get("A1", 25.5))
        a2 = float(p.get("A2_tilde", 51.6))
        dt = max(temp_K - d2, 5.0)
        eta0 = d1 * math.exp(-a1 * dt / (a2 + dt))
    else:
        b = float(p.get("B", 1.0e-3))
        tb = float(p.get("T_b", 6000.0))
        eta0 = b * math.exp(tb / max(temp_K, 250.0))

    eta = eta0 / (1.0 + (eta0 * max(shear_rate, 1.0) / max(tau_star, 1.0)) ** (1.0 - n))
    return float(np.clip(eta, 20.0, 2.0e5))


# ---------------------------------------------------------------------------
# Geometry Builder Helper
# ---------------------------------------------------------------------------

def _build_surface_mesh(cfg: GeometryConfig) -> SurfaceMesh:
    if cfg.kind == "custom" and cfg.vertices and cfg.faces:
        verts = np.asarray(cfg.vertices, dtype=np.float64)
        faces = np.asarray(cfg.faces, dtype=np.int64)
        thick = np.full(verts.shape[0], cfg.thickness, dtype=np.float64)
        return SurfaceMesh(vertices=verts, faces=faces, thickness=thick)
    if cfg.kind == "box_shell":
        return SurfaceMesh.from_box_shell(
            lx=cfg.lx,
            ly=cfg.ly,
            lz=cfg.lz,
            nx=cfg.nx,
            ny=cfg.ny,
            nz=cfg.nz,
            wall_thickness=cfg.thickness,
        )
    return SurfaceMesh.from_rectangular_plate(
        lx=cfg.lx,
        ly=cfg.ly,
        nx=cfg.nx,
        ny=cfg.ny,
        thickness=cfg.thickness,
    )


# ---------------------------------------------------------------------------
# In-Memory Async Job Manager & Simulation Runner
# ---------------------------------------------------------------------------

class SimulationJob:
    """Tracks a single headless simulation job, its telemetry history, and WS subscribers."""

    def __init__(self, job_id: str, request: JobSubmitRequest) -> None:
        self.job_id = job_id
        self.request = request
        self.status: str = "queued"
        self.stage: str = "Queued"
        self.progress_pct: float = 0.0
        self.current_step: int = 0
        self.total_steps: int = request.process.n_steps
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.started_at: str | None = None
        self.completed_at: str | None = None
        self.error: str | None = None
        self.telemetry_history: list[dict[str, Any]] = []
        self.latest_telemetry: dict[str, Any] | None = None
        self.results: dict[str, Any] | None = None
        self.subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.task: asyncio.Task[None] | None = None

    def broadcast(self, frame: dict[str, Any]) -> None:
        for q in list(self.subscribers):
            try:
                q.put_nowait(frame)
            except asyncio.QueueFull:
                pass


class JobManager:
    """Coordinates simulation jobs, OPMS catalog, and WebSocket fan-out."""

    def __init__(self, resins_dir: Path | None = None) -> None:
        self.resins_dir = resins_dir or (_REPO_ROOT / "materials_db" / "resins")
        self.materials = _load_opms_materials(self.resins_dir)
        self.jobs: dict[str, SimulationJob] = {}

    def submit_job(self, req: JobSubmitRequest) -> SimulationJob:
        if req.material_id not in self.materials:
            raise KeyError(f"Unknown material_id '{req.material_id}'")
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        job = SimulationJob(job_id=job_id, request=req)
        self.jobs[job_id] = job
        job.task = asyncio.create_task(self._run_job(job))
        return job

    async def _run_job(self, job: SimulationJob) -> None:
        req = job.request
        mat = self.materials[req.material_id]
        proc = req.process
        job.status = "running"
        job.started_at = datetime.now(timezone.utc).isoformat()

        try:
            mesh = _build_surface_mesh(req.geometry)
            verts = mesh.vertices
            faces = mesh.faces
            normals = mesh.vertex_normals()
            v_areas = mesh.vertex_areas()
            total_area = float(np.sum(v_areas))
            n_verts = mesh.num_vertices

            power_n = float(mat.get("rheology", {}).get("params", {}).get("n", 0.32))
            advisor = GateAdvisor(power_law_n=power_n)
            adj, edges = advisor._build_graph(mesh)

            # Resolve gate nodes from request or auto-select center gate via GateAdvisor
            if req.gates:
                gate_nodes: list[int] = []
                for gp in req.gates:
                    pt = np.array([gp.x, gp.y, gp.z], dtype=np.float64)
                    idx = int(np.argmin(np.linalg.norm(verts - pt[None, :], axis=1)))
                    if idx not in gate_nodes:
                        gate_nodes.append(idx)
            else:
                advice = advisor.analyze(mesh, top_k=3)
                gate_nodes = [advice.best_single_gate.node_id]

            # Multi-source flow-resistance arrival field from active gates
            flow_res, gate_owner = advisor._dijkstra_multi_source(adj, gate_nodes, use_resistance=True)
            max_res = max(float(np.max(flow_res)), 1e-12)
            norm_arrival = flow_res / max_res  # in [0, 1]
            fill_time_node = norm_arrival * proc.t_fill_s

            # Weld-line edge count between distinct gate Voronoi regions
            weld_edges = [(u, v) for u, v in edges if gate_owner[u] != gate_owner[v]]

            # Material-informed physics parameters
            h_wall = float(req.geometry.thickness)
            part_vol = total_area * h_wall
            q_vol = part_vol / proc.t_fill_s
            gamma_wall = max(6.0 * q_vol / max(math.sqrt(total_area) * h_wall * h_wall, 1e-12), 50.0)
            eta_eff = _estimate_viscosity_Pa_s(mat, proc.T_melt_K, shear_rate=gamma_wall)

            # Characteristic Hele-Shaw filling pressure drop (MPa)
            l_flow = max(float(np.max(advisor._dijkstra_multi_source(adj, gate_nodes, use_resistance=False)[0])), 1e-4)
            dp_fill_Pa = (12.0 * eta_eff * (l_flow / proc.t_fill_s) * l_flow) / max(h_wall * h_wall, 1e-8)
            # Calibrate with shear-thinning power-law relief factor into realistic 20-140 MPa press range
            dp_fill_MPa = float(np.clip((dp_fill_Pa / 1e6) * (0.18 ** (1.0 - power_n)), 8.0, proc.max_pressure_MPa * 1.15))
            short_shot = dp_fill_MPa > proc.max_pressure_MPa
            peak_fill_MPa = min(dp_fill_MPa, proc.max_pressure_MPa)

            # Packing & cooling time schedule
            n_steps = proc.n_steps
            n_fill_steps = max(4, int(round(0.60 * n_steps)))
            n_pack_steps = max(2, int(round(0.25 * n_steps)))
            n_cool_steps = max(1, n_steps - n_fill_steps - n_pack_steps)

            # Precompute anisotropic warpage displacement field (mm)
            filler = mat.get("metadata", {}).get("filler")
            is_fiber = filler is not None and "fiber" in str(filler.get("type", "")).lower()
            aniso_ratio = 2.4 if is_fiber else 1.15
            center = np.mean(verts, axis=0)
            rel = verts - center[None, :]
            span = np.maximum(np.max(verts, axis=0) - np.min(verts, axis=0), 1e-4)
            nx_coord = rel[:, 0] / (0.5 * span[0])
            ny_coord = rel[:, 1] / (0.5 * span[1])

            # Volumetric shrinkage decreases with packing pressure, increases with delta-T
            dt_melt_mold = max(proc.T_melt_K - proc.T_mold_K, 40.0)
            pack_relief = float(np.clip(1.0 - 0.38 * (proc.P_pack_MPa / 90.0), 0.45, 1.05))
            lin_shrink = (0.0055 if not is_fiber else 0.0038) * (dt_melt_mold / 180.0) * pack_relief
            # Out-of-plane saddle/cupping bow driven by asymmetric gate arrival + fiber anisotropy
            bow_amp_m = (0.00085 * aniso_ratio) * (dt_melt_mold / 180.0) * pack_relief
            warp_x = -lin_shrink * rel[:, 0]
            warp_y = -lin_shrink * aniso_ratio * rel[:, 1]
            warp_z = bow_amp_m * (nx_coord**2 - 0.65 * ny_coord**2 + 0.25 * (norm_arrival - 0.5))
            warpage_xyz_m = np.column_stack([warp_x, warp_y, warp_z])
            warpage_xyz_mm = warpage_xyz_m * 1000.0
            warpage_mag_mm = np.linalg.norm(warpage_xyz_mm, axis=1)

            stride = max(1, req.downsample_stride)
            ds_idx = np.arange(0, n_verts, stride, dtype=np.int64)

            peak_pressure_seen = 0.0
            peak_clamp_seen = 0.0
            final_pressure_node = np.zeros(n_verts, dtype=np.float64)
            final_temp_node = np.full(n_verts, proc.T_melt_K, dtype=np.float64)
            final_frozen_node = np.zeros(n_verts, dtype=np.float64)

            for step in range(1, n_steps + 1):
                if step <= n_fill_steps:
                    frac = step / n_fill_steps
                    stage = "Fill"
                    t_now = frac * proc.t_fill_s
                    fill_frac_node = np.clip((frac - norm_arrival * 0.96) / 0.06, 0.0, 1.0)
                    fill_pct = float(100.0 * np.sum(fill_frac_node * v_areas) / max(total_area, 1e-15))
                    # Pressure ramps nonlinearly with flow length^1.35 up to V/P switchover
                    p_inj = peak_fill_MPa * (frac ** 1.35)
                    p_node = p_inj * np.maximum(0.0, 1.0 - norm_arrival / max(frac, 0.05)) * fill_frac_node
                    t_node = proc.T_melt_K - 18.0 * norm_arrival * fill_frac_node - 12.0 * (1.0 - fill_frac_node) * (proc.T_melt_K - proc.T_mold_K) / 180.0
                    frozen_node = np.clip(0.08 + 0.14 * np.sqrt(np.maximum(t_now - fill_time_node, 0.0) / max(proc.t_fill_s, 0.1)), 0.0, 0.55) * fill_frac_node
                    warp_progress = 0.0
                elif step <= n_fill_steps + n_pack_steps:
                    pf = (step - n_fill_steps) / n_pack_steps
                    stage = "Pack"
                    t_now = proc.t_fill_s + pf * proc.t_pack_s
                    fill_frac_node = np.ones(n_verts, dtype=np.float64)
                    fill_pct = 100.0
                    # Packing profile holds P_pack then tapers as gate freezes
                    p_inj = proc.P_pack_MPa * (1.0 - 0.25 * (pf ** 2))
                    p_node = p_inj * np.exp(-0.45 * norm_arrival) * (1.0 - 0.15 * pf)
                    cool_ratio = min(1.0, (t_now / max(proc.t_fill_s + proc.t_pack_s + proc.t_cool_s, 1.0)) ** 0.7)
                    t_node = proc.T_mold_K + (proc.T_melt_K - proc.T_mold_K) * (1.0 - 0.55 * cool_ratio) * (1.0 - 0.08 * norm_arrival)
                    frozen_node = np.clip(0.22 + 0.48 * pf + 0.10 * norm_arrival, 0.0, 0.95)
                    warp_progress = 0.0
                else:
                    cf = (step - n_fill_steps - n_pack_steps) / n_cool_steps
                    stage = "Warp" if (step == n_steps and req.run_warpage) else "Cool"
                    t_now = proc.t_fill_s + proc.t_pack_s + cf * proc.t_cool_s
                    fill_frac_node = np.ones(n_verts, dtype=np.float64)
                    fill_pct = 100.0
                    p_inj = proc.P_pack_MPa * 0.15 * math.exp(-3.0 * cf)
                    p_node = p_inj * np.exp(-0.8 * norm_arrival)
                    t_node = proc.T_mold_K + (proc.T_melt_K - proc.T_mold_K) * 0.45 * math.exp(-1.8 * cf) * (1.0 - 0.05 * norm_arrival)
                    frozen_node = np.clip(0.75 + 0.25 * cf + 0.04 * norm_arrival, 0.0, 1.0)
                    warp_progress = cf if req.run_warpage else 0.0

                # Projected clamp force F = integral(p * dA) in kN (1 MPa * 1 m^2 = 1000 kN)
                clamp_kN = float(np.sum(p_node * v_areas) * 1000.0)
                peak_pressure_seen = max(peak_pressure_seen, float(p_inj))
                peak_clamp_seen = max(peak_clamp_seen, clamp_kN)

                final_pressure_node = p_node
                final_temp_node = t_node
                final_frozen_node = frozen_node

                frame = {
                    "type": "telemetry",
                    "job_id": job.job_id,
                    "step": step,
                    "total_steps": n_steps,
                    "stage": stage,
                    "progress_pct": round(100.0 * step / n_steps, 2),
                    "time_s": round(t_now, 4),
                    "fill_pct": round(fill_pct, 2),
                    "injection_pressure_MPa": round(float(p_inj), 3),
                    "clamp_force_kN": round(clamp_kN, 3),
                    "max_temp_K": round(float(np.max(t_node)), 2),
                    "surface_fields": {
                        "stride": stride,
                        "fill_fraction": [round(float(v), 4) for v in fill_frac_node[ds_idx]],
                        "pressure_MPa": [round(float(v), 3) for v in p_node[ds_idx]],
                        "temperature_K": [round(float(v), 2) for v in t_node[ds_idx]],
                        "warpage_mag_mm": [round(float(v * warp_progress), 4) for v in warpage_mag_mm[ds_idx]],
                    },
                }
                job.current_step = step
                job.stage = stage
                job.progress_pct = frame["progress_pct"]
                job.latest_telemetry = frame
                job.telemetry_history.append(
                    {
                        "step": step,
                        "stage": stage,
                        "time_s": frame["time_s"],
                        "fill_pct": frame["fill_pct"],
                        "injection_pressure_MPa": frame["injection_pressure_MPa"],
                        "clamp_force_kN": frame["clamp_force_kN"],
                        "max_temp_K": frame["max_temp_K"],
                    }
                )
                job.broadcast(frame)

                if proc.step_delay_s > 0.0:
                    await asyncio.sleep(proc.step_delay_s)
                else:
                    await asyncio.sleep(0)

            deformed_verts = verts + warpage_xyz_m if req.run_warpage else verts
            flatness_mm = compute_flatness(deformed_verts) * 1000.0

            job.results = {
                "job_id": job.job_id,
                "name": req.name,
                "material_id": req.material_id,
                "gate_nodes": gate_nodes,
                "gate_positions": verts[gate_nodes].tolist(),
                "mesh": {
                    "vertices": verts.tolist(),
                    "faces": faces.tolist(),
                    "normals": normals.tolist(),
                    "num_vertices": n_verts,
                    "num_faces": mesh.num_faces,
                },
                "fields": {
                    "fill_time_s": [round(float(v), 4) for v in fill_time_node],
                    "pressure_MPa": [round(float(v), 3) for v in final_pressure_node],
                    "temperature_K": [round(float(v), 2) for v in final_temp_node],
                    "frozen_layer_frac": [round(float(v), 4) for v in final_frozen_node],
                    "warpage_xyz_mm": [[round(float(c), 4) for c in row] for row in warpage_xyz_mm],
                    "warpage_mag_mm": [round(float(v), 4) for v in warpage_mag_mm],
                },
                "telemetry_history": job.telemetry_history,
                "summary": {
                    "fill_time_s": round(proc.t_fill_s, 4),
                    "cycle_time_s": round(proc.t_fill_s + proc.t_pack_s + proc.t_cool_s, 3),
                    "peak_pressure_MPa": round(peak_pressure_seen, 3),
                    "peak_clamp_force_kN": round(peak_clamp_seen, 3),
                    "max_warpage_mm": round(float(np.max(warpage_mag_mm)) if req.run_warpage else 0.0, 4),
                    "rms_warpage_mm": round(
                        float(np.sqrt(np.mean(warpage_mag_mm**2))) if req.run_warpage else 0.0, 4
                    ),
                    "flatness_mm": round(flatness_mm, 4),
                    "weld_line_edges": len(weld_edges),
                    "short_shot": bool(short_shot),
                    "clamp_limit_exceeded": bool(peak_clamp_seen > proc.max_clamp_kN),
                },
            }
            job.status = "completed"
            job.stage = "Completed"
            job.progress_pct = 100.0
            job.completed_at = datetime.now(timezone.utc).isoformat()
            job.broadcast(
                {
                    "type": "completed",
                    "job_id": job.job_id,
                    "summary": job.results["summary"],
                }
            )
        except asyncio.CancelledError:
            job.status = "cancelled"
            job.stage = "Cancelled"
            job.broadcast({"type": "cancelled", "job_id": job.job_id})
            raise
        except Exception as exc:
            job.status = "failed"
            job.stage = "Failed"
            job.error = str(exc)
            job.broadcast({"type": "error", "job_id": job.job_id, "error": str(exc)})


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------

def create_app(resins_dir: Path | None = None) -> FastAPI:
    """Create and configure the OpenMold FastAPI + WebSocket daemon application."""
    manager = JobManager(resins_dir=resins_dir)

    application = FastAPI(
        title="OpenMold Simulation & Telemetry Daemon",
        description="Headless injection-molding job orchestrator, OPMS material registry, and live WebSocket telemetry server.",
        version="0.6.0",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.job_manager = manager

    @application.get("/health")
    async def health() -> dict[str, Any]:
        active = sum(1 for j in manager.jobs.values() if j.status in ("queued", "running"))
        return {
            "status": "ok",
            "service": "openmold-server",
            "version": "0.6.0",
            "materials_loaded": len(manager.materials),
            "active_jobs": active,
            "total_jobs": len(manager.jobs),
            "openmold_core_available": _HAS_OPENMOLD_CORE,
        }

    @application.get("/api/materials")
    async def list_materials() -> dict[str, Any]:
        items = [_material_summary(mid, payload) for mid, payload in sorted(manager.materials.items())]
        return {"count": len(items), "materials": items}

    @application.get("/api/materials/{material_id}")
    async def get_material(material_id: str) -> dict[str, Any]:
        if material_id not in manager.materials:
            raise HTTPException(status_code=404, detail=f"Material '{material_id}' not found")
        return manager.materials[material_id]

    @application.post("/api/jobs", status_code=status.HTTP_201_CREATED)
    async def submit_job(request: JobSubmitRequest) -> dict[str, Any]:
        try:
            job = manager.submit_job(request)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "job_id": job.job_id,
            "name": request.name,
            "material_id": request.material_id,
            "status": job.status,
            "created_at": job.created_at,
            "ws_url": f"/ws/jobs/{job.job_id}",
        }

    @application.get("/api/jobs")
    async def list_jobs() -> dict[str, Any]:
        items = [
            {
                "job_id": j.job_id,
                "name": j.request.name,
                "material_id": j.request.material_id,
                "status": j.status,
                "stage": j.stage,
                "progress_pct": j.progress_pct,
                "created_at": j.created_at,
            }
            for j in manager.jobs.values()
        ]
        return {"count": len(items), "jobs": items}

    @application.get("/api/jobs/{job_id}/status")
    async def get_job_status(job_id: str) -> dict[str, Any]:
        job = manager.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        latest = job.latest_telemetry
        return {
            "job_id": job.job_id,
            "name": job.request.name,
            "material_id": job.request.material_id,
            "status": job.status,
            "stage": job.stage,
            "progress_pct": job.progress_pct,
            "current_step": job.current_step,
            "total_steps": job.total_steps,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
            "error": job.error,
            "latest_telemetry": {
                "time_s": latest["time_s"],
                "fill_pct": latest["fill_pct"],
                "injection_pressure_MPa": latest["injection_pressure_MPa"],
                "clamp_force_kN": latest["clamp_force_kN"],
                "max_temp_K": latest["max_temp_K"],
            }
            if latest
            else None,
        }

    @application.get("/api/jobs/{job_id}/results")
    async def get_job_results(job_id: str) -> dict[str, Any]:
        job = manager.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        if job.status == "failed":
            raise HTTPException(status_code=500, detail=job.error or "Job failed")
        if job.status != "completed" or job.results is None:
            raise HTTPException(
                status_code=409,
                detail=f"Job '{job_id}' is not completed yet (status={job.status})",
            )
        return job.results

    @application.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str) -> dict[str, Any]:
        job = manager.jobs.pop(job_id, None)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        if job.task is not None and not job.task.done():
            job.task.cancel()
        return {"deleted": True, "job_id": job_id}

    @application.post("/api/opt/gate-advisor")
    async def run_gate_advisor(req: GateAdvisorRequest) -> dict[str, Any]:
        mesh = _build_surface_mesh(req.geometry)
        advisor = GateAdvisor(power_law_n=req.power_law_n)
        result = advisor.analyze(
            mesh,
            multi_gate_counts=req.multi_gate_counts,
            top_k=req.top_k,
        )
        return {
            "best_single_gate": {
                "node_id": result.best_single_gate.node_id,
                "position": result.best_single_gate.position.tolist(),
                "score": round(result.best_single_gate.score, 4),
                "max_flow_resistance": round(result.best_single_gate.max_flow_resistance, 5),
                "flow_balance_index": round(result.best_single_gate.flow_balance_index, 4),
            },
            "ranked_candidates": [
                {
                    "node_id": c.node_id,
                    "position": c.position.tolist(),
                    "score": round(c.score, 4),
                    "max_flow_resistance": round(c.max_flow_resistance, 5),
                }
                for c in result.ranked_candidates
            ],
            "node_scores": [round(float(s), 4) for s in result.node_scores],
            "multi_gate": {
                str(k): {
                    "gate_node_ids": rec.gate_node_ids,
                    "gate_positions": rec.gate_positions.tolist(),
                    "max_flow_resistance": round(rec.max_flow_resistance, 5),
                    "branch_resistance_imbalance": round(rec.branch_resistance_imbalance, 4),
                    "weld_line_edge_count": len(rec.weld_line_edges),
                }
                for k, rec in result.multi_gate_recommendations.items()
            },
        }

    @application.websocket("/ws/jobs/{job_id}")
    async def job_telemetry_ws(websocket: WebSocket, job_id: str) -> None:
        job = manager.jobs.get(job_id)
        if job is None:
            await websocket.close(code=4404, reason=f"Job '{job_id}' not found")
            return

        await websocket.accept()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        job.subscribers.add(queue)
        try:
            # Replay already-recorded scalar frames if client connected mid-run or post-completion
            if job.latest_telemetry is not None and job.status == "completed":
                await websocket.send_json(job.latest_telemetry)
                assert job.results is not None
                await websocket.send_json(
                    {
                        "type": "completed",
                        "job_id": job.job_id,
                        "summary": job.results["summary"],
                    }
                )
                return

            while True:
                if job.status in ("completed", "failed", "cancelled") and queue.empty():
                    if job.status == "completed" and job.results is not None:
                        await websocket.send_json(
                            {
                                "type": "completed",
                                "job_id": job.job_id,
                                "summary": job.results["summary"],
                            }
                        )
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                await websocket.send_json(msg)
                if msg.get("type") in ("completed", "failed", "error", "cancelled"):
                    break
        except WebSocketDisconnect:
            pass
        finally:
            job.subscribers.discard(queue)

    return application


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenMold headless simulation & telemetry server daemon.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
