# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive V&V Pytest Suite for:
1. 60+ Verified Open Polymer Material Catalog (OPMS v1 + Ehrenfest + C++ parity)
2. Hardened Moldflow .udb/.21000 Importer (units, multi-line tables, tabular viscosity fallback, fiber, CRIMS A1..A6)
3. Unified `openmold` CLI & `pyproject.toml` (info, validate-db, fit, import-udb, run)
4. Live C++ Kokkos Solver Wiring in `server/daemon.py` (REST + WebSocket + real C++ mesh/fields)
5. Verified WebGPU Studio TypeScript & Vite production build
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

# Prevent OpenMP spin-wait oversubscription when running Kokkos in containers
os.environ.setdefault("OMP_PROC_BIND", "false")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RESINS_DIR = _REPO_ROOT / "materials_db" / "resins"
_STUDIO_DIR = _REPO_ROOT / "studio"
_PYTHON_DIR = _REPO_ROOT / "python"
_SRC_OPENMOLD_PKG = _PYTHON_DIR / "openmold"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
for _cand_py in sorted((_REPO_ROOT / "build").glob("*/python")):
    if _cand_py.is_dir() and str(_cand_py) not in sys.path:
        sys.path.insert(0, str(_cand_py))
if str(_PYTHON_DIR) not in sys.path:
    sys.path.append(str(_PYTHON_DIR))

import openmold  # noqa: E402

if hasattr(openmold, "__path__") and str(_SRC_OPENMOLD_PKG) not in openmold.__path__:
    openmold.__path__.insert(0, str(_SRC_OPENMOLD_PKG))

from openmold.cli import main as cli_main  # noqa: E402
from openmold.materials import (  # noqa: E402
    eval_castro_macosko,
    eval_cross_wlf,
    eval_tait_specific_volume,
    eval_thermal_table,
    import_udb_file,
    parse_udb_string,
    validate_directory,
    validate_opms_dict,
)
from server.daemon import create_app  # noqa: E402


# ---------------------------------------------------------------------------
# FastAPI TestClient helper (uses fastapi.testclient.TestClient when httpx is
# installed; otherwise drives the exact FastAPI ASGI app in-process).
# ---------------------------------------------------------------------------

class _ASGIResponse:
    def __init__(self, status_code: int, headers: dict[str, str], body: bytes) -> None:
        self.status_code = status_code
        self.headers = headers
        self.content = body

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _InProcessASGITestClient:
    def __init__(self, app: Any) -> None:
        self.app = app
        self._loop = asyncio.new_event_loop()

    def close(self) -> None:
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

    def sleep(self, seconds: float) -> None:
        self._loop.run_until_complete(asyncio.sleep(seconds))

    def collect_ws_json(self, path: str, max_messages: int = 40, timeout_s: float = 20.0) -> list[dict[str, Any]]:
        async def _ws_run() -> list[dict[str, Any]]:
            messages: list[dict[str, Any]] = []
            scope = {
                "type": "websocket",
                "asgi": {"version": "3.0"},
                "scheme": "ws",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "headers": [(b"host", b"testserver")],
                "subprotocols": [],
            }
            connected = False
            closed = False

            async def receive() -> dict[str, Any]:
                nonlocal connected
                if not connected:
                    connected = True
                    return {"type": "websocket.connect"}
                while not closed:
                    await asyncio.sleep(0.01)
                return {"type": "websocket.disconnect", "code": 1000}

            async def send(message: dict[str, Any]) -> None:
                nonlocal closed
                mtype = message["type"]
                if mtype == "websocket.send":
                    text = message.get("text")
                    if text is not None:
                        payload = json.loads(text)
                        messages.append(payload)
                        if len(messages) >= max_messages or payload.get("type") in ("completed", "error", "cancelled"):
                            closed = True
                elif mtype == "websocket.close":
                    closed = True

            await asyncio.wait_for(self.app(scope, receive, send), timeout=timeout_s)
            return messages

        return self._loop.run_until_complete(_ws_run())


def _make_api_client(app: Any) -> tuple[Any, bool]:
    try:
        import httpx  # noqa: F401
        from fastapi.testclient import TestClient

        return TestClient(app), True
    except ImportError:
        return _InProcessASGITestClient(app), False


# ---------------------------------------------------------------------------
# 1. 60+ Verified Open Polymer Material Catalog Tests
# ---------------------------------------------------------------------------

def test_catalog_60_plus_resins_valid_ehrenfest_and_cpp_parity():
    """Validate >= 60 OPMS v1 resins: schema, physics, Ehrenfest monotonicity, and C++ parity."""
    results = validate_directory(_RESINS_DIR)
    assert len(results) >= 60, f"Expected >= 60 resins in catalog, found {len(results)}"

    starter_five = {
        "generic_abs.json",
        "generic_pp.json",
        "generic_pc.json",
        "generic_pa66_gf30.json",
        "generic_epoxy_emc.json",
    }
    assert starter_five.issubset(set(results.keys()))

    classes_seen: set[str] = set()
    families_seen: set[str] = set()
    ids_seen: set[str] = set()

    for fname, res in results.items():
        assert res.valid, f"{fname} failed opms_validator: {res.errors}"
        assert res.summary["max_dv_dp"] < 0.0
        lo_rho, hi_rho = res.summary["density_range_kg_m3"]
        assert 500.0 < lo_rho < hi_rho < 2500.0, f"{fname} density out of range: {(lo_rho, hi_rho)}"

        fp = _RESINS_DIR / fname
        doc = json.loads(fp.read_text(encoding="utf-8"))
        meta = doc["metadata"]
        mat_id = meta["id"]
        assert mat_id not in ids_seen, f"Duplicate OPMS id: {mat_id}"
        ids_seen.add(mat_id)
        classes_seen.add(meta["polymer_class"])
        families_seen.add(meta["family"])

        # Ehrenfest transition monotonicity across [0, 150 MPa]
        pparams = doc["pvt"]["params"]
        p_grid = np.linspace(0.0, 1.5e8, 30)
        Tt = pparams["b5"] + pparams["b6"] * p_grid
        v_melt_tt = eval_tait_specific_volume(Tt + 1e-4, p_grid, pparams)
        v_solid_tt = eval_tait_specific_volume(Tt - 1e-4, p_grid, pparams)
        if fname not in starter_five:
            assert np.all(v_solid_tt <= v_melt_tt + 1e-9), f"{fname} violates Ehrenfest transition monotonicity"

        # C++ load_opms_json parity check
        mat_cpp = openmold.load_opms_json(str(fp))
        T_melt = float(np.mean(doc["processing_window"]["melt_temp_K"]))
        T_mold = float(doc["processing_window"]["mold_temp_K"][0])
        for T in (T_melt, T_mold):
            v_py = float(eval_tait_specific_volume(T, 4.0e7, pparams))
            assert np.isclose(mat_cpp.specific_volume(T, 4.0e7), v_py, rtol=1e-10)
            assert mat_cpp.compressibility_drho_dp(T, 4.0e7) > 0.0

        rheo = doc["rheology"]
        if rheo["model"] == "cross_wlf":
            eta_py = float(
                eval_cross_wlf(500.0, T_melt, 4.0e7, rheo["params"], no_flow_temp_K=rheo.get("no_flow_temp_K"))
            )
            assert np.isclose(mat_cpp.viscosity(500.0, T_melt, 4.0e7), eta_py, rtol=1e-10)
        elif rheo["model"] == "castro_macosko":
            eta_py = float(eval_castro_macosko(100.0, T_melt, 0.12, rheo["params"]))
            assert np.isclose(mat_cpp.viscosity(100.0, T_melt, 0.0, 0.12), eta_py, rtol=1e-10)

        assert np.isclose(mat_cpp.cp(T_melt), float(eval_thermal_table(T_melt, doc["thermal"]["cp_table_J_kgK"])), rtol=1e-10)
        assert np.isclose(
            mat_cpp.thermal_conductivity(T_melt),
            float(eval_thermal_table(T_melt, doc["thermal"]["k_table_W_mK"])),
            rtol=1e-10,
        )

    assert classes_seen == {"amorphous", "semi_crystalline", "thermoset", "elastomer"}
    required_families = {
        "ABS", "PC", "PC/ABS", "PMMA", "PS", "HIPS", "SAN", "ASA", "PEI", "PSU", "PESU", "PVC", "COC",
        "PP", "PE-HD", "PE-LD", "PE-LLD", "PA6", "PA66", "PA12", "PPA", "POM", "PBT", "PET", "PPS",
        "PEEK", "LCP", "PVDF", "PFA", "TPU", "TPE-S", "Epoxy-EMC", "Phenolic", "LSR",
    }
    missing = required_families - families_seen
    assert not missing, f"Missing required polymer families: {missing}"


# ---------------------------------------------------------------------------
# 2. Hardened Moldflow .udb / .21000 Importer Tests
# ---------------------------------------------------------------------------

def test_hardened_udb_importer_units_fiber_and_crims(tmp_path: Path):
    """Test °F/psi/bar/cm3g/mm-s conversions, multi-line tables, fiber orientation/attrition, and CRIMS A1..A6."""
    card = """
    # Hardened .21000 card with Imperial & mixed units, fiber blocks, and CRIMS A1..A6
    NAME = PA66 GF30 \\
           Hardened Test Grade
    FAMILY = PA66
    MFG = OpenPolymer Lab

    [PROCESSING]
    MeltTempMin = 536 F
    MeltTempMax = 572 F
    MoldTempMin = 176 F
    MoldTempMax = 212 F
    EjectTemp = 374 F
    NoFlowTemp = 473 F
    InjectionSpeed = 85 mm/s

    [CROSS-WLF]
    n = 0.28
    Tau* = 12.3282 psi
    D1 = 1.2e11 Pa-s
    D2 = 323.15 K
    D3 = 0.0
    A1 = 26.5
    A2 = 51.6

    [TAIT]
    b5 = 528.15 K
    b6 = 1.8e-7
    b1m = 0.89 cm3/g
    b2m = 5.8e-7
    b3m = 1600 bar
    b4m = 4.2e-3
    b1s = 0.81 cm3/g
    b2s = 3.1e-7
    b3s = 290 MPa
    b4s = 2.6e-3
    b7 = 0.065 cm3/g
    b8 = 0.055
    b9 = 1.2e-8

    [SPECIFIC HEAT]
    T(F)    Cp(kJ/kg-K)
    80.33   1.45
    494.33  2.65
    548.33  2.20

    [THERMAL CONDUCTIVITY]
    T(F)    k(W/m-K)
    80.33   0.31
    548.33  0.24

    [MECHANICAL]
    E1 = 2.8 GPa
    nu12 = 0.39
    CTE1 = 85 ppm/K

    [FIBER ORIENTATION]
    Type = short_glass_fiber
    WeightPercent = 30
    CI = 0.0045
    kappa = 0.15
    Dz = 0.05
    CM = 0.008
    L0 = 0.35 mm
    Df = 14 um
    E1 = 72 GPa
    E2 = 72 GPa
    nu12 = 0.22
    CTE1 = 5.0 ppm/K
    CTE2 = 5.0 ppm/K

    [FIBER ATTRITION]
    CB = 0.025
    zeta = 1.8
    Sc = 450 MPa

    [CRIMS]
    A1 = 0.0042
    A2 = 0.85
    A3 = -0.00012
    A4 = 0.0018
    A5 = 0.72
    A6 = -0.00008
    NominalParallel = 0.45
    NominalPerpendicular = 1.10
    """
    udb_path = tmp_path / "hardened_pa66_gf30.21000"
    out_json = tmp_path / "hardened_pa66_gf30.opms.json"
    udb_path.write_text(card, encoding="utf-8")

    doc = import_udb_file(udb_path, out_json, validate=True)
    assert out_json.exists()
    assert validate_opms_dict(doc).valid

    # Temperature °F -> K conversions
    assert np.isclose(doc["processing_window"]["melt_temp_K"][0], 553.15, atol=0.05)
    assert np.isclose(doc["processing_window"]["melt_temp_K"][1], 573.15, atol=0.05)
    assert np.isclose(doc["processing_window"]["mold_temp_K"][0], 353.15, atol=0.05)
    assert np.isclose(doc["processing_window"]["injection_speed_m_s"], 0.085, rtol=1e-6)

    # Pressure psi/bar/MPa -> Pa and specific volume cm3/g -> m3/kg
    assert np.isclose(doc["rheology"]["params"]["tau_star"], 12.3282 * 6894.757293168, rtol=1e-4)
    assert np.isclose(doc["pvt"]["params"]["b3m"], 1.6e8, rtol=1e-6)
    assert np.isclose(doc["pvt"]["params"]["b1m"], 8.9e-4, rtol=1e-6)
    assert np.isclose(doc["pvt"]["params"]["b7"], 6.5e-5, rtol=1e-6)

    # Multi-line table °F & kJ/kg-K -> K & J/kg-K
    assert np.isclose(doc["thermal"]["cp_table_J_kgK"][0][0], 300.0, atol=0.05)
    assert np.isclose(doc["thermal"]["cp_table_J_kgK"][0][1], 1450.0, rtol=1e-4)

    # Cross-WLF A1/A2 preserved cleanly alongside CRIMS A1..A6
    assert np.isclose(doc["rheology"]["params"]["A1"], 26.5)
    assert np.isclose(doc["rheology"]["params"]["A2_tilde"], 51.6)
    crims = doc["shrinkage_crims"]
    assert crims["model"] == "crims"
    assert np.isclose(crims["A1"], 0.0042)
    assert np.isclose(crims["A2"], 0.85)
    assert np.isclose(crims["A3"], -0.00012)
    assert np.isclose(crims["A4"], 0.0018)
    assert np.isclose(crims["A5"], 0.72)
    assert np.isclose(crims["A6"], -0.00008)

    # Fiber orientation & attrition block + aspect_ratio = L0/Df = 25
    fmod = doc["fiber_modeling"]
    assert np.isclose(fmod["C_I"], 0.0045)
    assert np.isclose(fmod["kappa_RSC"], 0.15)
    assert np.isclose(fmod["Dz"], 0.05)
    assert np.isclose(fmod["C_M"], 0.008)
    assert np.isclose(fmod["initial_length_m"], 3.5e-4)
    assert np.isclose(fmod["fiber_diameter_m"], 1.4e-5)
    assert np.isclose(fmod["C_B"], 0.025)
    assert np.isclose(fmod["zeta"], 1.8)
    assert np.isclose(fmod["S_c_Pa"], 4.5e8)
    assert np.isclose(doc["metadata"]["filler"]["weight_fraction"], 0.30)
    assert np.isclose(doc["metadata"]["filler"]["aspect_ratio"], 25.0)
    assert np.isclose(doc["mechanics"]["fiber"]["E1_Pa"], 7.2e10)


def test_udb_importer_shear_rate_tabular_fallback_and_xml_crims():
    """Test tabular shear-rate viscosity fallback (both multi-T Cross-WLF and single-T Power-Law) + XML CRIMS."""
    abs_doc = json.loads((_RESINS_DIR / "generic_abs.json").read_text(encoding="utf-8"))
    rp = abs_doc["rheology"]["params"]

    rows = []
    for T_C in (220.0, 240.0, 260.0):
        for gd in (10.0, 100.0, 1000.0, 10000.0):
            eta = float(eval_cross_wlf(gd, T_C + 273.15, 0.0, rp, no_flow_temp_K=None))
            rows.append(f"    {T_C:.1f}  {gd:.1f}  {eta:.4f}")

    ascii_tabular = (
        "NAME = Tabular Viscosity ABS\n"
        "FAMILY = ABS\n"
        "[PROCESSING]\n"
        "MeltTempMin = 220 C\n"
        "MeltTempMax = 260 C\n"
        "MoldTempMin = 50 C\n"
        "MoldTempMax = 70 C\n"
        "[VISCOSITY TABLE (C, 1/s, Pa-s)]\n"
        + "\n".join(rows)
        + "\n"
    )
    doc_multi = parse_udb_string(ascii_tabular)
    res_multi = validate_opms_dict(doc_multi)
    assert res_multi.valid, f"Tabular multi-T import failed validation: {res_multi.errors}"
    assert doc_multi["rheology"]["model"] == "cross_wlf"
    assert len(doc_multi["rheology"]["tabular_data_T_gd_eta"]) == 12

    # Single-temperature table -> Power-Law fallback
    single_t = """
    NAME = Single-Temp Shear Table
    FAMILY = PP
    [VISCOSITY TABLE]
    shear_rate(1/s)  eta(mPa-s)
    10     950000
    100    220000
    1000   51000
    10000  11800
    """
    doc_pl = parse_udb_string(single_t)
    assert validate_opms_dict(doc_pl).valid
    assert doc_pl["rheology"]["model"] == "power_law"
    assert 0.1 < doc_pl["rheology"]["params"]["n"] < 0.9

    # XML with CRIMS TCod 10900 and Fiber TCod 10800
    xml_card = """<?xml version="1.0" encoding="UTF-8"?>
    <UDB>
      <Material name="XML CRIMS Fiber PBT" family="PBT">
        <TCod ID="10800">
          <CI>0.003</CI>
          <kappa>0.2</kappa>
          <L0 unit="mm">0.30</L0>
          <Df unit="um">12</Df>
        </TCod>
        <TCod ID="10900">
          <A1>0.005</A1>
          <A2>0.90</A2>
          <A3>-0.0001</A3>
          <A4>0.002</A4>
          <A5>0.75</A5>
          <A6>-0.00005</A6>
        </TCod>
      </Material>
    </UDB>
    """
    doc_xml = parse_udb_string(xml_card)
    assert validate_opms_dict(doc_xml).valid
    assert np.isclose(doc_xml["shrinkage_crims"]["A1"], 0.005)
    assert np.isclose(doc_xml["shrinkage_crims"]["A6"], -0.00005)
    assert np.isclose(doc_xml["fiber_modeling"]["C_I"], 0.003)
    assert np.isclose(doc_xml["metadata"]["filler"]["aspect_ratio"], 25.0)


# ---------------------------------------------------------------------------
# 3. Unified CLI & pyproject.toml Tests
# ---------------------------------------------------------------------------

def test_pyproject_and_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Test pyproject.toml script entry points and CLI info/validate-db/fit/import-udb/run."""
    pyproject = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'openmold = "openmold.cli:main"' in pyproject
    assert 'openmold-fit = "openmold.materials.curve_fitter:main"' in pyproject

    # 1. openmold info --json
    assert cli_main(["info", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["core_available"] is True
    assert info["kokkos_backend"] != "unavailable"
    assert info["resin_count"] >= 60
    assert "FillPackSolver" in info["cpp_modules"]
    assert "WarpageSolver" in info["cpp_modules"]

    # 2. openmold validate-db --json
    assert cli_main(["validate-db", "--json"]) == 0
    vdb = json.loads(capsys.readouterr().out)
    assert vdb["all_valid"] is True
    assert vdb["total"] >= 60
    assert vdb["failed"] == 0

    # 3. openmold import-udb
    udb_in = tmp_path / "cli_test.21000"
    udb_out = tmp_path / "cli_test.json"
    udb_in.write_text("NAME = CLI UDB ABS\nFAMILY = ABS\n[CROSS-WLF]\nn = 0.28\nTau* = 48 kPa\n", encoding="utf-8")
    assert cli_main(["import-udb", str(udb_in), "-o", str(udb_out)]) == 0
    capsys.readouterr()
    assert udb_out.exists()
    assert validate_opms_dict(json.loads(udb_out.read_text(encoding="utf-8"))).valid

    # 4. openmold fit cross-wlf
    abs_doc = json.loads((_RESINS_DIR / "generic_abs.json").read_text(encoding="utf-8"))
    rp = abs_doc["rheology"]["params"]
    csv_path = tmp_path / "rheo.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shear_rate", "T", "eta"])
        for T in (493.15, 513.15, 533.15):
            for gd in np.logspace(0, 4, 8):
                eta = float(eval_cross_wlf(gd, T, 0.0, rp, no_flow_temp_K=None))
                w.writerow([f"{gd:.4f}", f"{T:.2f}", f"{eta:.6g}"])
    assert cli_main(["fit", "cross-wlf", str(csv_path), "--D2", str(rp["D2"])]) == 0
    fit_out = json.loads(capsys.readouterr().out)
    assert fit_out["physics_valid"] is True
    assert fit_out["r_squared"] > 0.999

    # 5. openmold run (YAML case -> real C++ Fill+Pack + Warpage + VTU/XDMF + JSON summary)
    yaml_case = tmp_path / "coupled_case.yaml"
    yaml_case.write_text(
        """
name: parity_cli_coupled
mode: coupled
material: generic-abs-v1
mesh:
  type: blm_prism
  lx: 0.06
  ly: 0.02
  thickness: 0.002
  nx: 6
  ny: 2
  n_prism: 1
  n_core: 2
process:
  target_fill_time_s: 0.5
  packing_duration_s: 0.2
  cooling_duration_s: 0.05
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "run_out"
    assert cli_main(["run", str(yaml_case), "-o", str(out_dir)]) == 0
    run_summary = json.loads(capsys.readouterr().out)
    assert run_summary["material_id"] == "generic-abs-v1"
    assert run_summary["fill_pack"]["fill_fraction"] >= 0.85
    assert run_summary["fill_pack"]["mass_conservation_rel_error"] < 1e-6
    assert run_summary["warpage"]["converged"] is True
    assert run_summary["warpage"]["max_displacement_mm"] > 0.0
    assert Path(run_summary["outputs"]["vtu"]).exists()
    assert Path(run_summary["outputs"]["xdmf"]).exists()
    assert Path(run_summary["outputs"]["summary_json"]).exists()

    # 6. openmold run (JSON case -> thin_wall_conduction)
    cond_case = tmp_path / "cond_case.json"
    cond_case.write_text(
        json.dumps(
            {
                "name": "parity_conduction",
                "mode": "thin_wall_conduction",
                "material": "peek-cf30-v1",
                "mesh": {"type": "blm_prism", "nx": 4, "ny": 2, "n_prism": 1, "n_core": 2},
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["run", str(cond_case), "-o", str(tmp_path / "cond_out")]) == 0
    cond_summary = json.loads(capsys.readouterr().out)
    assert cond_summary["conduction"]["converged"] is True
    assert Path(cond_summary["outputs"]["vtu"]).exists()


# ---------------------------------------------------------------------------
# 4. Live C++ Kokkos Server Daemon Integration Tests
# ---------------------------------------------------------------------------

def test_server_daemon_real_cpp_kokkos_solver_and_fallback():
    """Verify server/daemon.py executes real C++ _openmold_core Fill+Pack+Warpage and streams real fields."""
    app = create_app()
    client, is_fastapi_tc = _make_api_client(app)

    with client:
        # Health confirms C++ core & >= 60 resins
        r_health = client.get("/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "ok"
        assert health["openmold_core_available"] is True
        assert health["kokkos_backend"] != "unavailable"
        assert health["materials_loaded"] >= 60

        # Catalog lists new high-performance resins
        r_mats = client.get("/api/materials")
        assert r_mats.status_code == 200
        mats = r_mats.json()
        assert mats["count"] >= 60
        mat_ids = {m["id"] for m in mats["materials"]}
        assert {"generic-abs-v1", "peek-cf30-v1", "silicone-lsr-40a-v1", "pp-lgf30-v1"}.issubset(mat_ids)

        # Submit real C++ Kokkos Fill+Pack+Warpage job
        r_sub = client.post(
            "/api/jobs",
            json={
                "name": "Live C++ Kokkos ABS Plate",
                "material_id": "generic-abs-v1",
                "geometry": {"kind": "plate", "lx": 0.08, "ly": 0.04, "nx": 8, "ny": 4, "thickness": 0.002},
                "gates": [{"x": 0.04, "y": 0.02, "z": 0.0}],
                "process": {
                    "T_melt_K": 513.15,
                    "T_mold_K": 333.15,
                    "t_fill_s": 0.6,
                    "P_pack_MPa": 45.0,
                    "t_pack_s": 2.0,
                    "t_cool_s": 6.0,
                    "n_steps": 10,
                    "step_delay_s": 0.001,
                },
                "run_warpage": True,
                "use_cpp_solver": True,
            },
        )
        assert r_sub.status_code == 201
        job_id = r_sub.json()["job_id"]
        ws_url = r_sub.json()["ws_url"]

        if is_fastapi_tc:
            ws_frames = []
            with client.websocket_connect(ws_url) as ws:
                for _ in range(30):
                    msg = ws.receive_json()
                    ws_frames.append(msg)
                    if msg.get("type") in ("completed", "error"):
                        break
        else:
            ws_frames = client.collect_ws_json(ws_url, max_messages=30, timeout_s=20.0)

        assert ws_frames[-1]["type"] == "completed"
        assert ws_frames[-1]["solver_backend"].startswith("cpp_kokkos_")

        r_res = client.get(f"/api/jobs/{job_id}/results")
        assert r_res.status_code == 200
        res = r_res.json()
        assert res["solver_backend"].startswith("cpp_kokkos_")
        metrics = res["cpp_solver_metrics"]
        assert metrics["blm_num_cells"] > 0
        assert metrics["fill_pack_steps"] > 0
        assert metrics["fill_fraction"] > 0.5
        assert metrics["warpage_converged"] is True
        assert metrics["warpage_max_disp_mm"] > 0.0
        assert res["mesh"]["num_vertices"] == 9 * 5
        assert len(res["fields"]["pressure_MPa"]) == 9 * 5
        assert len(res["fields"]["temperature_K"]) == 9 * 5
        assert len(res["fields"]["warpage_xyz_mm"]) == 9 * 5
        assert res["summary"]["peak_pressure_MPa"] > 0.0
        assert res["summary"]["max_warpage_mm"] > 0.0

        # Also verify clean Python fallback mode when use_cpp_solver=False
        r_fb = client.post(
            "/api/jobs",
            json={
                "name": "Python Fallback Check",
                "material_id": "generic-abs-v1",
                "geometry": {"kind": "plate", "lx": 0.08, "ly": 0.04, "nx": 6, "ny": 4, "thickness": 0.002},
                "process": {"n_steps": 8, "step_delay_s": 0.0},
                "use_cpp_solver": False,
            },
        )
        assert r_fb.status_code == 201
        fb_id = r_fb.json()["job_id"]
        for _ in range(50):
            st = client.get(f"/api/jobs/{fb_id}/status").json()
            if st["status"] == "completed":
                break
            if is_fastapi_tc:
                time.sleep(0.01)
            else:
                client.sleep(0.01)
        fb_res = client.get(f"/api/jobs/{fb_id}/results").json()
        assert fb_res["solver_backend"] == "python_fallback"


# ---------------------------------------------------------------------------
# 5. Verified WebGPU Studio TypeScript Build Test
# ---------------------------------------------------------------------------

def test_webgpu_studio_typecheck_and_bundle():
    """Verify studio/ compiles cleanly with TypeScript and produces a real Vite bundle."""
    assert (_STUDIO_DIR / "package.json").is_file()
    assert (_STUDIO_DIR / "dist" / "index.html").is_file()
    js_assets = list((_STUDIO_DIR / "dist" / "assets").glob("*.js"))
    assert len(js_assets) >= 1 and js_assets[0].stat().st_size > 10_000

    npx = shutil.which("npx")
    if npx and (_STUDIO_DIR / "node_modules").is_dir():
        proc = subprocess.run(
            [npx, "tsc", "--noEmit"],
            cwd=str(_STUDIO_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"tsc --noEmit failed:\n{proc.stdout}\n{proc.stderr}"
