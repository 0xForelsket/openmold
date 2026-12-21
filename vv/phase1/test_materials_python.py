"""Phase 1 Python V&V tests for OPMS validator, curve-fitter (openmold-fit), and .udb importer."""

from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RESINS_DIR = REPO_ROOT / "materials_db" / "resins"
SCHEMA_PATH = REPO_ROOT / "materials_db" / "schema" / "opms.v1.schema.json"

# Ensure openmold.materials is importable whether PYTHONPATH points to build/python or python/
try:
    import openmold.materials as om_mat
except ImportError:
    py_src = str(REPO_ROOT / "python")
    if py_src not in sys.path:
        sys.path.insert(0, py_src)
    import openmold
    if hasattr(openmold, "__path__"):
        src_pkg = str(REPO_ROOT / "python" / "openmold")
        if src_pkg not in openmold.__path__:
            openmold.__path__.append(src_pkg)
    import openmold.materials as om_mat


def test_schema_and_all_starter_resins_valid():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["properties"]["schema_version"]["const"] == "opms.v1"

    expected_files = {
        "generic_abs.json",
        "generic_pp.json",
        "generic_pc.json",
        "generic_pa66_gf30.json",
        "generic_epoxy_emc.json",
    }
    results = om_mat.validate_directory(RESINS_DIR)
    assert expected_files.issubset(set(results.keys()))
    for fname, res in results.items():
        assert res.valid, f"{fname} failed OPMS validation: {res.errors}"
        assert res.summary["max_dv_dp"] < 0.0
        lo_rho, hi_rho = res.summary["density_range_kg_m3"]
        assert 500.0 < lo_rho < hi_rho < 2500.0


def test_validator_rejects_unphysical_materials():
    base = json.loads((RESINS_DIR / "generic_abs.json").read_text(encoding="utf-8"))
    assert om_mat.validate_opms_dict(base).valid

    # 1. Shear-thickening n > 1 must fail
    bad_n = copy.deepcopy(base)
    bad_n["rheology"]["params"]["n"] = 1.25
    res_n = om_mat.validate_opms_dict(bad_n)
    assert not res_n.valid

    # 2. Negative zero-shear viscosity D1 must fail
    bad_d1 = copy.deepcopy(base)
    bad_d1["rheology"]["params"]["D1"] = -1.0e10
    assert not om_mat.validate_opms_dict(bad_d1).valid

    # 3. Negative specific heat must fail
    bad_cp = copy.deepcopy(base)
    bad_cp["thermal"]["cp_table_J_kgK"][0][1] = -500.0
    assert not om_mat.validate_opms_dict(bad_cp).valid

    # 4. Zero/negative thermal conductivity must fail
    bad_k = copy.deepcopy(base)
    bad_k["thermal"]["k_table_W_mK"][0][1] = 0.0
    assert not om_mat.validate_opms_dict(bad_k).valid

    # 5. Negative Tait bulk modulus parameter b3m must fail
    bad_tait = copy.deepcopy(base)
    bad_tait["pvt"]["params"]["b3m"] = -1.0e8
    assert not om_mat.validate_opms_dict(bad_tait).valid

    # 6. Non-positive-definite elasticity Poisson's ratio >= 0.5 must fail
    bad_nu = copy.deepcopy(base)
    bad_nu["mechanics"]["matrix"]["nu"] = 0.52
    assert not om_mat.validate_opms_dict(bad_nu).valid


def test_curve_fitter_cross_wlf_arrays_and_csv(tmp_path: Path):
    abs_doc = json.loads((RESINS_DIR / "generic_abs.json").read_text(encoding="utf-8"))
    true_params = abs_doc["rheology"]["params"]

    gd_vals = np.logspace(0, 4.5, 14)
    T_vals = np.array([493.15, 513.15, 533.15])
    GD, TT = np.meshgrid(gd_vals, T_vals, indexing="ij")
    gd_flat = GD.ravel()
    T_flat = TT.ravel()
    eta_clean = om_mat.eval_cross_wlf(gd_flat, T_flat, 0.0, true_params, no_flow_temp_K=None)

    # Exact noiseless recovery with known D2
    fit_clean = om_mat.fit_cross_wlf(gd_flat, T_flat, eta_clean, D2=true_params["D2"])
    assert fit_clean.converged
    assert fit_clean.physics_valid
    assert fit_clean.rms_rel_error < 1e-4
    assert fit_clean.r_squared > 0.99999
    assert np.isclose(fit_clean.params["n"], true_params["n"], rtol=1e-3)
    assert np.isclose(fit_clean.params["tau_star"], true_params["tau_star"], rtol=1e-3)

    # Free D2 + 1% synthetic measurement noise from CSV file
    rng = np.random.default_rng(42)
    eta_noisy = eta_clean * (1.0 + rng.normal(0.0, 0.01, size=eta_clean.shape))
    csv_path = tmp_path / "rheo_abs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shear_rate", "T", "eta"])
        for g, t, e in zip(gd_flat, T_flat, eta_noisy):
            w.writerow([f"{g:.6g}", f"{t:.4f}", f"{e:.6g}"])

    fit_csv = om_mat.fit_cross_wlf_csv(csv_path)
    assert fit_csv.physics_valid
    assert fit_csv.rms_rel_error < 0.02
    assert fit_csv.r_squared > 0.999


def test_curve_fitter_tait_amorphous_and_semicrystalline(tmp_path: Path):
    # Amorphous ABS pvT
    abs_doc = json.loads((RESINS_DIR / "generic_abs.json").read_text(encoding="utf-8"))
    p_true_abs = abs_doc["pvt"]["params"]

    T_grid = np.linspace(303.15, 533.15, 24)
    p_grid = np.array([0.0, 2.5e7, 5.0e7, 1.0e8, 1.5e8])
    TT, PP = np.meshgrid(T_grid, p_grid, indexing="ij")
    T_flat, P_flat = TT.ravel(), PP.ravel()
    v_abs = om_mat.eval_tait_specific_volume(T_flat, P_flat, p_true_abs)

    csv_path = tmp_path / "pvt_abs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["T", "p", "v"])
        for t, p, v in zip(T_flat, P_flat, v_abs):
            w.writerow([f"{t:.4f}", f"{p:.2f}", f"{v:.8e}"])

    fit_abs = om_mat.fit_tait_csv(csv_path, semi_crystalline=False)
    assert fit_abs.physics_valid
    assert fit_abs.rms_rel_error < 5e-4
    assert fit_abs.r_squared > 0.9999

    # Semi-crystalline PP pvT (with b7, b8, b9 > 0)
    pp_doc = json.loads((RESINS_DIR / "generic_pp.json").read_text(encoding="utf-8"))
    p_true_pp = pp_doc["pvt"]["params"]
    T_pp = np.linspace(303.15, 513.15, 26)
    TT2, PP2 = np.meshgrid(T_pp, p_grid, indexing="ij")
    v_pp = om_mat.eval_tait_specific_volume(TT2.ravel(), PP2.ravel(), p_true_pp)

    fit_pp = om_mat.fit_tait_2domain(
        TT2.ravel(), PP2.ravel(), v_pp,
        semi_crystalline=True,
        b5_init=p_true_pp["b5"],
        b6_init=p_true_pp["b6"],
    )
    assert fit_pp.physics_valid
    assert fit_pp.rms_rel_error < 1e-3
    assert fit_pp.r_squared > 0.999


def test_udb_importer_ascii_21000_and_xml(tmp_path: Path):
    ascii_card = """
    # Sample Moldflow .21000 ASCII Material Card
    NAME = Generic ABS Test Grade
    FAMILY = ABS
    MFG = OpenPolymer
    GRADE = OP-ABS-100

    [PROCESSING]
    MeltTempMin = 220 C
    MeltTempMax = 260 C
    MoldTempMin = 50 C
    MoldTempMax = 70 C
    EjectTemp = 90 C
    NoFlowTemp = 140 C

    [CROSS-WLF]
    n = 0.28
    Tau* = 48.0 kPa
    D1 = 1.5e11
    D2 = 373.15 K
    D3 = 0.0
    A1 = 25.5
    A2 = 51.6

    [TAIT]
    b5 = 373.15 K
    b6 = 4.2e-7
    b1m = 0.965 cm3/g
    b2m = 6.2e-7
    b3m = 165.0 MPa
    b4m = 4.2e-3
    b1s = 0.965 cm3/g
    b2s = 2.5e-7
    b3s = 230.0 MPa
    b4s = 2.6e-3
    b7 = 0.0
    b8 = 0.0
    b9 = 0.0

    [SPECIFIC HEAT (C, J/kg-K)]
    25.0   1400.0
    100.0  1850.0
    240.0  2150.0

    [THERMAL CONDUCTIVITY (C, W/m-K)]
    25.0   0.18
    240.0  0.17

    [MECHANICAL]
    E1 = 2.3 GPa
    nu12 = 0.39
    CTE1 = 8.8e-5
    """

    in_ascii = tmp_path / "sample_abs.21000"
    out_ascii = tmp_path / "sample_abs.opms.json"
    in_ascii.write_text(ascii_card, encoding="utf-8")

    doc_ascii = om_mat.import_udb_file(in_ascii, out_ascii)
    assert out_ascii.exists()
    assert om_mat.validate_opms_file(out_ascii).valid
    assert np.isclose(doc_ascii["rheology"]["params"]["tau_star"], 48000.0)
    assert np.isclose(doc_ascii["pvt"]["params"]["b1m"], 9.65e-4)
    assert np.isclose(doc_ascii["pvt"]["params"]["b3m"], 1.65e8)
    assert np.isclose(doc_ascii["processing_window"]["melt_temp_K"][0], 493.15)
    assert np.isclose(doc_ascii["thermal"]["cp_table_J_kgK"][0][0], 298.15)
    assert np.isclose(doc_ascii["mechanics"]["matrix"]["E_Pa"], 2.3e9)

    xml_card = """<?xml version="1.0" encoding="UTF-8"?>
    <UDB>
      <Material name="Sample EMC XML" family="Epoxy-EMC" manufacturer="OpenSemi">
        <TCod ID="10100">
          <MeltTempMin unit="C">80</MeltTempMin>
          <MeltTempMax unit="C">100</MeltTempMax>
          <MoldTempMin unit="C">165</MoldTempMin>
          <MoldTempMax unit="C">185</MoldTempMax>
          <EjectTemp unit="C">175</EjectTemp>
        </TCod>
        <TCod ID="10250">
          <n>0.45</n>
          <TauStar unit="Pa">12000</TauStar>
          <B>1.5e-6</B>
          <Tb>7200</Tb>
          <AlphaG>0.32</AlphaG>
          <C1>2.1</C1>
          <C2>1.2</C2>
        </TCod>
        <TCod ID="10400">
          <b5 unit="K">408.15</b5>
          <b6>2.8e-7</b6>
          <b1m>5.48e-4</b1m>
          <b2m>3.2e-7</b2m>
          <b3m unit="MPa">340</b3m>
          <b4m>2.8e-3</b4m>
          <b1s>5.48e-4</b1s>
          <b2s>1.4e-7</b2s>
          <b3s unit="MPa">450</b3s>
          <b4s>1.8e-3</b4s>
          <b7>0</b7>
          <b8>0</b8>
          <b9>0</b9>
        </TCod>
        <TCod ID="10500" temp_unit="C" unit="J/kg-K">
          <Point T="25" Cp="980"/>
          <Point T="175" Cp="1250"/>
        </TCod>
        <TCod ID="10600" temp_unit="C">
          <Point T="25" k="0.78"/>
          <Point T="175" k="0.71"/>
        </TCod>
        <Filler>
          <Type>fused_silica</Type>
          <WeightPercent>75</WeightPercent>
          <AspectRatio>1.0</AspectRatio>
        </Filler>
      </Material>
    </UDB>
    """
    doc_xml = om_mat.parse_udb_string(xml_card)
    res_xml = om_mat.validate_opms_dict(doc_xml)
    assert res_xml.valid, f"XML import failed validation: {res_xml.errors}"
    assert doc_xml["rheology"]["model"] == "castro_macosko"
    assert np.isclose(doc_xml["pvt"]["params"]["b3m"], 3.4e8)
    assert np.isclose(doc_xml["metadata"]["filler"]["weight_fraction"], 0.75)
