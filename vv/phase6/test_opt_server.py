# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""Phase 6 V&V Pytest Suite: Optimization, Reverse-Warpage, Daemon Server & Studio."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
_SRC_OPENMOLD_PKG = _PYTHON_DIR / "openmold"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
for _cand_py in sorted((_REPO_ROOT / "build").glob("*/python")):
    if _cand_py.is_dir() and str(_cand_py) not in sys.path:
        sys.path.insert(0, str(_cand_py))
if str(_PYTHON_DIR) not in sys.path:
    sys.path.append(str(_PYTHON_DIR))

try:
    import openmold as _om_pkg

    if hasattr(_om_pkg, "__path__") and str(_SRC_OPENMOLD_PKG) not in _om_pkg.__path__:
        _om_pkg.__path__.append(str(_SRC_OPENMOLD_PKG))
except ImportError:
    import types as _types

    _stub = _types.ModuleType("openmold")
    _stub.__path__ = [str(_SRC_OPENMOLD_PKG)]  # type: ignore[attr-defined]
    sys.modules["openmold"] = _stub

from openmold.opt import (  # noqa: E402
    BayesianProcessOptimizer,
    GaussianProcessSurrogate,
    PowerLawFluid,
    ProcessDesignSpace,
    ReverseWarpageCompensator,
    RunnerBalancer,
    SurfaceMesh,
    compute_flatness,
    expected_improvement,
    export_stl,
    export_usda,
    hypervolume_2d,
    latin_hypercube_sample,
    make_unbalanced_4cavity_family_mold,
    pareto_front_indices,
    sobol_sample,
)
from openmold.opt.gate_advisor import GateAdvisor  # noqa: E402
from server.daemon import create_app  # noqa: E402


# ---------------------------------------------------------------------------
# FastAPI TestClient helper (uses fastapi.testclient.TestClient when httpx is
# installed; otherwise drives the exact FastAPI ASGI app in-process for HTTP
# and WebSocket endpoints with zero extra dependencies).
# ---------------------------------------------------------------------------

class _ASGIResponse:
    def __init__(self, status_code: int, headers: dict[str, str], body: bytes) -> None:
        self.status_code = status_code
        self.headers = headers
        self.content = body

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _InProcessASGITestClient:
    """Minimal synchronous HTTP + WebSocket ASGI client for FastAPI apps."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self._loop = asyncio.new_event_loop()

    def close(self) -> None:
        # Cancel any lingering background tasks cleanly before closing loop
        pending = asyncio.all_tasks(self._loop)
        for task in pending:
            task.cancel()
        if pending:
            self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        self._loop.close()

    def __enter__(self) -> "_InProcessASGITestClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def request(self, method: str, path: str, json_body: Any | None = None) -> _ASGIResponse:
        async def _call() -> _ASGIResponse:
            raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
            headers = [(b"host", b"testserver")]
            if json_body is not None:
                headers.append((b"content-type", b"application/json"))
                headers.append((b"content-length", str(len(raw_body)).encode("ascii")))

            path_part, _, query_part = path.partition("?")
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method.upper(),
                "scheme": "http",
                "path": path_part,
                "raw_path": path_part.encode("ascii"),
                "query_string": query_part.encode("ascii"),
                "headers": headers,
                "client": ("127.0.0.1", 50000),
                "server": ("testserver", 80),
            }

            sent_req = False

            async def receive() -> dict[str, Any]:
                nonlocal sent_req
                if not sent_req:
                    sent_req = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                return {"type": "http.disconnect"}

            status_code = 500
            resp_headers: dict[str, str] = {}
            chunks: list[bytes] = []

            async def send(message: dict[str, Any]) -> None:
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                    for k, v in message.get("headers", []):
                        resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
                elif message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))

            await self.app(scope, receive, send)
            return _ASGIResponse(status_code, resp_headers, b"".join(chunks))

        return self._loop.run_until_complete(_call())

    def get(self, path: str) -> _ASGIResponse:
        return self.request("GET", path)

    def post(self, path: str, json: Any | None = None) -> _ASGIResponse:  # noqa: A002
        return self.request("POST", path, json_body=json)

    def delete(self, path: str) -> _ASGIResponse:
        return self.request("DELETE", path)

    def collect_ws_json(self, path: str, max_messages: int = 100) -> list[dict[str, Any]]:
        async def _ws_run() -> list[dict[str, Any]]:
            scope = {
                "type": "websocket",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "scheme": "ws",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "headers": [(b"host", b"testserver")],
                "client": ("127.0.0.1", 50001),
                "server": ("testserver", 80),
                "subprotocols": [],
            }
            in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            await in_q.put({"type": "websocket.connect"})
            received: list[dict[str, Any]] = []
            closed = asyncio.Event()

            async def receive() -> dict[str, Any]:
                return await in_q.get()

            async def send(message: dict[str, Any]) -> None:
                mtype = message["type"]
                if mtype == "websocket.send" and "text" in message:
                    received.append(json.loads(message["text"]))
                    if len(received) >= max_messages:
                        await in_q.put({"type": "websocket.disconnect", "code": 1000})
                elif mtype == "websocket.close":
                    closed.set()

            await asyncio.wait_for(self.app(scope, receive, send), timeout=10.0)
            return received

        return self._loop.run_until_complete(_ws_run())

    def sleep(self, seconds: float) -> None:
        self._loop.run_until_complete(asyncio.sleep(seconds))


def _make_api_client(app: Any) -> tuple[Any, bool]:
    """Return (client, is_fastapi_testclient)."""
    try:
        from fastapi.testclient import TestClient

        return TestClient(app), True
    except RuntimeError:
        return _InProcessASGITestClient(app), False


# ---------------------------------------------------------------------------
# 1. Gate-Location Advisor Tests
# ---------------------------------------------------------------------------

def test_gate_advisor_recovers_center_gate_on_rectangular_plate():
    lx, ly = 0.12, 0.08
    mesh = SurfaceMesh.from_rectangular_plate(lx=lx, ly=ly, nx=12, ny=8, thickness=0.002)
    advisor = GateAdvisor(power_law_n=0.35)
    result = advisor.analyze(mesh, multi_gate_counts=[2], top_k=5)

    best_pos = result.best_single_gate.position
    center = np.array([lx * 0.5, ly * 0.5, 0.0])
    err = float(np.linalg.norm(best_pos - center))

    # Optimal single gate on a uniform rectangular plate must recover exact center
    assert err < 1e-12, f"Expected center {center}, got {best_pos} (err={err})"
    assert np.isclose(result.best_single_gate.score, 1.0, atol=1e-9)
    assert result.node_scores.shape == (mesh.num_vertices,)
    assert result.face_scores.shape == (mesh.num_faces,)
    assert float(result.node_scores.min()) >= 0.0
    assert float(result.node_scores.max()) <= 1.0 + 1e-9

    # Corner nodes must have strictly lower suitability than the center gate
    corner_idx = int(np.argmin(np.linalg.norm(mesh.vertices, axis=1)))
    assert result.node_scores[corner_idx] < 0.75 * result.best_single_gate.score

    # 2-gate placement should substantially reduce peak flow resistance and detect weld lines
    rec2 = result.multi_gate_recommendations[2]
    assert len(rec2.gate_node_ids) == 2
    assert rec2.max_flow_resistance < 0.85 * result.best_single_gate.max_flow_resistance
    assert rec2.branch_resistance_imbalance < 0.15
    assert len(rec2.weld_line_edges) > 0


def test_gate_advisor_thickness_weighting_prefers_thicker_region():
    lx, ly = 0.10, 0.06
    mesh = SurfaceMesh.from_rectangular_plate(lx=lx, ly=ly, nx=10, ny=6, thickness=0.0015)
    # Create a thicker pad centered around x = 0.07 (right of geometric center)
    dist_pad = np.linalg.norm(mesh.vertices[:, :2] - np.array([0.07, 0.03]), axis=1)
    thick = np.where(dist_pad < 0.02, 0.0035, 0.0015)
    mesh_var = SurfaceMesh(vertices=mesh.vertices, faces=mesh.faces, thickness=thick)

    advisor = GateAdvisor(power_law_n=0.35, weight_pressure=0.45, weight_balance=0.15, weight_thickness=0.40)
    res = advisor.analyze(mesh_var)
    # Best gate should shift into the thicker region (x > 0.055)
    assert res.best_single_gate.position[0] > 0.055
    assert res.best_single_gate.local_thickness > 0.0025


# ---------------------------------------------------------------------------
# 2. Automated 1D Runner Balancer Tests
# ---------------------------------------------------------------------------

def test_runner_balancer_hagen_poiseuille_exact_limit():
    # Verify exact analytical Hagen-Poiseuille drop for Newtonian fluid (n = 1.0)
    fluid = PowerLawFluid(consistency_K=150.0, power_law_n=1.0)
    net = make_unbalanced_4cavity_family_mold(fluid=fluid, target_fill_time_s=1.0)
    seg = net.segments["sprue"]
    c_num = net.segment_resistance_coeff(seg, seg.diameter_m)
    c_exact = 128.0 * fluid.consistency_K * seg.length_m / (math.pi * (seg.diameter_m ** 4))
    assert math.isclose(c_num, c_exact, rel_tol=1e-12)


def test_runner_balancer_converges_4cavity_family_mold_below_half_percent():
    network = make_unbalanced_4cavity_family_mold()
    init_eval = network.evaluate()
    # Unbalanced 4-cavity family mold must start with > 40% fill-time imbalance
    assert init_eval.fill_time_imbalance > 0.40, (
        f"Expected initial imbalance > 40%, got {init_eval.fill_time_imbalance:.2%}"
    )

    balancer = RunnerBalancer(target_imbalance=0.005, max_iterations=60)
    result = balancer.balance(network)

    assert result.converged, f"Runner balancer failed to converge (imbalance={result.final_eval.fill_time_imbalance:.4f})"
    assert result.final_eval.fill_time_imbalance < 0.005, (
        f"Expected final imbalance < 0.5%, got {result.final_eval.fill_time_imbalance:.4%}"
    )
    assert result.final_eval.fill_time_cv < 0.003

    # Verify all adjusted diameters respect box bounds and larger cavities get larger runners
    for sid, seg in network.segments.items():
        d_final = result.balanced_diameters_m[sid]
        assert seg.min_diameter_m - 1e-12 <= d_final <= seg.max_diameter_m + 1e-12
    assert result.balanced_diameters_m["s4"] > result.balanced_diameters_m["s1"]

    # Verify custom solver hook path works identically
    hook_calls = {"count": 0}

    def custom_hook(diams):
        hook_calls["count"] += 1
        return network.evaluate(diams)

    hook_res = balancer.balance(network, solver_hook=custom_hook)
    assert hook_calls["count"] > 5
    assert hook_res.final_eval.fill_time_imbalance < 0.005


# ---------------------------------------------------------------------------
# 3. DOE + Gaussian Process + Multi-Objective Bayesian Optimization Tests
# ---------------------------------------------------------------------------

def test_doe_lhs_and_sobol_sampling_properties():
    space = ProcessDesignSpace.molding_default()
    n = 32
    X_lhs = latin_hypercube_sample(n, space, seed=7)
    X_sob = sobol_sample(n, space, scramble=True, seed=7)

    assert X_lhs.shape == (n, 5)
    assert X_sob.shape == (n, 5)
    assert np.all(X_lhs >= space.low) and np.all(X_lhs <= space.high)
    assert np.all(X_sob >= space.low) and np.all(X_sob <= space.high)

    # LHS stratification check: each of n equal strata per dim must have exactly 1 sample
    U_lhs = space.to_unit(X_lhs)
    for j in range(space.dim):
        bins = np.floor(U_lhs[:, j] * n).astype(int)
        assert set(bins.tolist()) == set(range(n))


@pytest.mark.parametrize("kernel", ["matern52", "rbf"])
def test_gp_surrogate_accuracy_and_uncertainty(kernel: str):
    rng = np.random.default_rng(123)
    X_train = rng.uniform(0.0, 1.0, size=(28, 2))
    f_true = lambda X: np.sin(2.5 * X[:, 0]) + 0.6 * np.cos(3.0 * X[:, 1]) + 0.5 * (X[:, 0] - 0.5) ** 2
    y_train = f_true(X_train)

    gp = GaussianProcessSurrogate(kernel=kernel, ard=True, optimize_hyperparams=True)
    gp.fit(X_train, y_train)

    X_test = rng.uniform(0.05, 0.95, size=(40, 2))
    y_test = f_true(X_test)
    y_pred, y_std = gp.predict(X_test, return_std=True)

    ss_res = float(np.sum((y_test - y_pred) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.94, f"GP ({kernel}) R^2 too low: {r2:.4f}"

    # Uncertainty at training points must be strictly smaller than far away
    _, std_train = gp.predict(X_train[:5], return_std=True)
    assert float(np.mean(std_train)) < float(np.mean(y_std))

    # Expected improvement is strictly positive where predicted mean beats best
    ei = expected_improvement(np.array([-2.0, 2.0]), np.array([0.2, 0.2]), y_best=-1.0, minimize=True)
    assert ei[0] > ei[1] and ei[0] > 0.5


def test_bayesian_multi_objective_reduces_warpage_and_cycle_time():
    space = ProcessDesignSpace.molding_default()

    # Synthetic physics-grounded 2-objective molding model: [warpage_mm, cycle_time_s]
    def molding_objectives(x: np.ndarray) -> tuple[float, float]:
        t_melt, t_mold, t_fill, p_pack, vp = x
        # Warpage minimized at moderate T_melt (~518 K), higher P_pack (~82 MPa),
        # balanced T_mold (~343 K), moderate t_fill (~1.3 s), vp_switch (~98%)
        warpage = (
            0.32
            + 1.15 * ((t_melt - 518.15) / 25.0) ** 2
            + 0.65 * ((t_mold - 343.15) / 20.0) ** 2
            + 0.55 * ((p_pack - 84.0) / 30.0) ** 2
            + 0.35 * ((t_fill - 1.35) / 1.2) ** 2
            + 0.45 * ((vp - 98.2) / 3.0) ** 2
        )
        # Cycle time increases with T_melt, T_mold, t_fill, and packing pressure
        cycle_time = (
            8.0
            + 1.6 * t_fill
            + 0.14 * (t_melt - 503.15)
            + 0.18 * (t_mold - 323.15)
            + 0.04 * (p_pack - 35.0)
        )
        return float(warpage), float(cycle_time)

    opt = BayesianProcessOptimizer(
        space=space,
        kernel="matern52",
        doe_method="sobol",
        candidate_pool_size=256,
        seed=42,
    )
    res = opt.optimize(molding_objectives, n_init=10, n_iter=16)

    assert res.X_history.shape == (26, 5)
    assert res.Y_history.shape == (26, 2)
    assert res.pareto_Y.shape[0] >= 3
    assert len(res.hypervolume_history) == 17

    # Hypervolume must increase monotonically and meaningfully improve over initial DOE
    assert res.hypervolume_history[-1] > res.hypervolume_history[0] * 1.10
    for a, b in zip(res.hypervolume_history[:-1], res.hypervolume_history[1:]):
        assert b >= a - 1e-12

    # Combined scalar objective must strictly improve over initial DOE
    assert res.scalar_best_history[-1] < res.scalar_best_history[0]

    # Verify Pareto front points are mutually non-dominated
    p_check = pareto_front_indices(res.pareto_Y)
    assert len(p_check) == res.pareto_Y.shape[0]
    assert hypervolume_2d(res.pareto_Y, np.array([5.0, 35.0])) > 0.0


# ---------------------------------------------------------------------------
# 4. Reverse-Warpage Mold Compensation & STL / OpenUSD Export Tests
# ---------------------------------------------------------------------------

def test_warpage_compensation_converges_over_90_percent_and_exports_stl_usda(tmp_path: Path):
    mesh = SurfaceMesh.from_rectangular_plate(lx=0.12, ly=0.08, nx=10, ny=6, thickness=0.002)
    X_nom = mesh.vertices.copy()
    faces = mesh.faces.copy()

    # Nonlinear coupled forward warpage model:
    # Base anisotropic shrinkage + saddle bow + 12% nonlinear geometric feedback from mold offset
    center = np.mean(X_nom, axis=0)
    rel_nom = X_nom - center[None, :]
    nx_c = rel_nom[:, 0] / 0.06
    ny_c = rel_nom[:, 1] / 0.04
    base_warp = np.column_stack(
        [
            -0.006 * rel_nom[:, 0],
            -0.011 * rel_nom[:, 1],
            0.0018 * (nx_c**2 - 0.7 * ny_c**2) + 0.0004 * np.sin(math.pi * nx_c),
        ]
    )

    def nonlinear_forward_warpage(X_mold: np.ndarray) -> np.ndarray:
        d = X_mold - X_nom
        # Mild nonlinear stiffness coupling (typical 10-15% Jacobian in real FEM)
        coupling = -0.12 * d + 0.015 * np.tanh(d / 0.002) * 0.002
        return base_warp + coupling

    comp = ReverseWarpageCompensator(alpha=1.0, max_iterations=3, target_rms=1e-6, target_reduction=0.98)
    result = comp.compensate(X_nom, faces, nonlinear_forward_warpage)

    assert result.iterations_run <= 3
    assert result.reduction_ratio > 0.90, f"Expected >90% reduction, got {result.reduction_ratio:.2%}"
    assert result.final_stats.rms_deviation < 0.10 * result.initial_stats.rms_deviation
    assert result.final_stats.max_deviation < 0.10 * result.initial_stats.max_deviation
    # GD&T flatness must dramatically improve
    assert result.initial_stats.flatness > 0.001
    assert result.final_stats.flatness < 0.10 * result.initial_stats.flatness
    assert compute_flatness(X_nom) < 1e-12

    # Export ASCII STL, Binary STL, and OpenUSD (.usda)
    stl_ascii = export_stl(tmp_path / "compensated_ascii.stl", result.compensated_mold_vertices, faces, binary=False)
    stl_bin = export_stl(tmp_path / "compensated_bin.stl", result.compensated_mold_vertices, faces, binary=True)
    usda_file = export_usda(
        tmp_path / "compensated.usda",
        result.compensated_mold_vertices,
        faces,
        compensation_vectors=result.compensation_vectors,
        residual_deviation=result.final_stats.per_node_deviation,
        nominal_vertices=X_nom,
    )

    ascii_text = stl_ascii.read_text(encoding="utf-8")
    assert ascii_text.startswith("solid openmold_compensated")
    assert ascii_text.count("facet normal") == faces.shape[0]
    assert "endsolid openmold_compensated" in ascii_text

    bin_bytes = stl_bin.read_bytes()
    assert len(bin_bytes) == 84 + 50 * faces.shape[0]
    (tri_count,) = struct.unpack("<I", bin_bytes[80:84])
    assert tri_count == faces.shape[0]

    usda_text = usda_file.read_text(encoding="utf-8")
    assert usda_text.startswith("#usda 1.0")
    assert 'def Mesh "CompensatedMold"' in usda_text
    assert 'def Mesh "NominalCAD"' in usda_text
    assert "faceVertexCounts" in usda_text
    assert "faceVertexIndices" in usda_text
    assert "primvars:compensationDisplacement" in usda_text
    assert "primvars:residualDeviation" in usda_text


# ---------------------------------------------------------------------------
# 5. Headless Server Daemon REST & WebSocket End-to-End Tests
# ---------------------------------------------------------------------------

def test_server_daemon_rest_and_websocket_job_lifecycle():
    daemon_app = create_app()
    client, is_fastapi_tc = _make_api_client(daemon_app)

    with client:
        # 1. Health endpoint
        r_health = client.get("/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "ok"
        assert health["materials_loaded"] >= 5

        # 2. OPMS materials catalog
        r_mats = client.get("/api/materials")
        assert r_mats.status_code == 200
        mats_payload = r_mats.json()
        mat_ids = [m["id"] for m in mats_payload["materials"]]
        assert "generic-abs-v1" in mat_ids
        assert "generic-pa66-gf30-v1" in mat_ids

        r_single_mat = client.get("/api/materials/generic-pa66-gf30-v1")
        assert r_single_mat.status_code == 200
        assert r_single_mat.json()["metadata"]["family"] == "PA66"

        # 3. Gate advisor endpoint
        r_ga = client.post(
            "/api/opt/gate-advisor",
            json={
                "geometry": {"kind": "plate", "lx": 0.12, "ly": 0.08, "nx": 8, "ny": 6, "thickness": 0.002},
                "multi_gate_counts": [2],
                "top_k": 3,
            },
        )
        assert r_ga.status_code == 200
        ga_data = r_ga.json()
        assert np.allclose(ga_data["best_single_gate"]["position"], [0.06, 0.04, 0.0], atol=1e-9)
        assert len(ga_data["node_scores"]) == 9 * 7

        # 4. Submit simulation job
        r_submit = client.post(
            "/api/jobs",
            json={
                "name": "Phase 6 E2E Plate Test",
                "material_id": "generic-pa66-gf30-v1",
                "geometry": {"kind": "plate", "lx": 0.12, "ly": 0.08, "nx": 8, "ny": 6, "thickness": 0.0022},
                "gates": [{"x": 0.06, "y": 0.04, "z": 0.0}],
                "process": {
                    "T_melt_K": 563.15,
                    "T_mold_K": 363.15,
                    "t_fill_s": 1.2,
                    "P_pack_MPa": 68.0,
                    "t_pack_s": 4.0,
                    "t_cool_s": 10.0,
                    "n_steps": 10,
                    "step_delay_s": 0.002,
                },
                "run_warpage": True,
            },
        )
        assert r_submit.status_code == 201
        job_info = r_submit.json()
        job_id = job_info["job_id"]
        ws_url = job_info["ws_url"]
        assert ws_url == f"/ws/jobs/{job_id}"

        # 5. Live WebSocket telemetry streaming
        ws_frames: list[dict[str, Any]] = []
        if is_fastapi_tc:
            with client.websocket_connect(ws_url) as ws:
                for _ in range(30):
                    msg = ws.receive_json()
                    ws_frames.append(msg)
                    if msg.get("type") in ("completed", "error"):
                        break
        else:
            ws_frames = client.collect_ws_json(ws_url, max_messages=30)

        assert len(ws_frames) >= 2
        assert any(f.get("type") == "telemetry" for f in ws_frames)
        assert ws_frames[-1].get("type") == "completed"

        tele_frames = [f for f in ws_frames if f.get("type") == "telemetry"]
        assert "fill_pct" in tele_frames[0]
        assert "injection_pressure_MPa" in tele_frames[0]
        assert "clamp_force_kN" in tele_frames[0]
        assert "surface_fields" in tele_frames[0]
        assert len(tele_frames[0]["surface_fields"]["fill_fraction"]) == 9 * 7

        # 6. Poll status until completed
        status_data = None
        for _ in range(20):
            r_status = client.get(f"/api/jobs/{job_id}/status")
            assert r_status.status_code == 200
            status_data = r_status.json()
            if status_data["status"] == "completed":
                break
            if is_fastapi_tc:
                time.sleep(0.02)
            else:
                client.sleep(0.02)
        assert status_data is not None and status_data["status"] == "completed"
        assert status_data["progress_pct"] == 100.0

        # 7. Fetch full results
        r_res = client.get(f"/api/jobs/{job_id}/results")
        assert r_res.status_code == 200
        results = r_res.json()
        assert results["mesh"]["num_vertices"] == 9 * 7
        assert results["mesh"]["num_faces"] == 8 * 6 * 2
        assert len(results["fields"]["warpage_xyz_mm"]) == 9 * 7
        assert len(results["fields"]["fill_time_s"]) == 9 * 7
        assert results["summary"]["peak_pressure_MPa"] > 0.0
        assert results["summary"]["peak_clamp_force_kN"] > 0.0
        assert results["summary"]["max_warpage_mm"] > 0.0
        assert results["summary"]["flatness_mm"] > 0.0
        assert len(results["telemetry_history"]) == 10

        # 8. Delete job & verify 404
        r_del = client.delete(f"/api/jobs/{job_id}")
        assert r_del.status_code == 200
        assert client.get(f"/api/jobs/{job_id}/status").status_code == 404


# ---------------------------------------------------------------------------
# 6. WebGPU Studio UI Integrity Check
# ---------------------------------------------------------------------------

def test_webgpu_studio_files_and_wgsl_shaders_present():
    studio_dir = _REPO_ROOT / "studio"
    required = [
        studio_dir / "package.json",
        studio_dir / "tsconfig.json",
        studio_dir / "index.html",
        studio_dir / "src" / "main.ts",
        studio_dir / "src" / "webgpu_viewport.ts",
        studio_dir / "src" / "studio_app.ts",
        studio_dir / "src" / "styles.css",
        studio_dir / "src-tauri" / "tauri.conf.json",
    ]
    for fp in required:
        assert fp.is_file() and fp.stat().st_size > 100, f"Missing or empty Studio file: {fp}"

    # Validate JSON configs
    pkg = json.loads((studio_dir / "package.json").read_text(encoding="utf-8"))
    assert pkg["name"] == "openmold-studio"
    tauri_cfg = json.loads((studio_dir / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    assert tauri_cfg["productName"] == "OpenMold Studio"

    # Verify real WGSL vertex/fragment shaders and animated warpage displacement exist
    vp_src = (studio_dir / "src" / "webgpu_viewport.ts").read_text(encoding="utf-8")
    assert "@vertex" in vp_src and "@fragment" in vp_src
    assert "colormapTurbo" in vp_src and "v.displacement" in vp_src
    assert "createRenderPipeline" in vp_src
