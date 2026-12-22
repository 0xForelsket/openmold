"""Importer for user-supplied Moldflow .udb / .21000 ASCII & XML material cards into OPMS v1 JSON.

Supports:
- Moldflow .21000 ASCII and .udb XML cards (including TCOD/TSET blocks and multi-line tables)
- Automatic SI unit conversion (°C/°F -> K, MPa/kPa/GPa/bar/psi/ksi -> Pa, cm³/g/in³/lb -> m³/kg,
  mm/s/in/s -> m/s, mPa·s/cP/Poise -> Pa·s, kJ/kg-K/BTU -> J/kg-K, ppm/K -> 1/K)
- Shear-rate tabular viscosity fallback (fits Cross-WLF or Power-Law automatically)
- Fiber orientation (Folgar-Tucker CI, RSC kappa, ARD-RSC Dz/D1..D3, iARD-RPR CM) &
  Phelps-Tucker attrition blocks (L0, Df, CB, zeta, Sc)
- CRIMS (Corrected Residual In-Mold Stress) shrinkage model A1..A6 coefficient extraction
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .curve_fitter import fit_cross_wlf
from .opms_validator import validate_opms_dict

_NUM_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*)$"
)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "imported-material"


def _parse_num_and_unit(raw: str) -> tuple[float, str]:
    m = _NUM_UNIT_RE.match(raw.strip())
    if not m:
        raise ValueError(f"Cannot parse numeric value from {raw!r}")
    return float(m.group(1)), m.group(2).strip().strip("()[]")


def _clean_temp_unit(unit: str) -> str:
    return (
        unit.lower()
        .replace("°", "")
        .replace("deg", "")
        .replace(".", "")
        .strip()
    )


def _to_kelvin(val: float, unit: str, *, kind: str = "generic") -> float:
    u = _clean_temp_unit(unit)
    if u in ("k", "kelvin"):
        return val
    if u in ("c", "celsius", "centigrade"):
        return val + 273.15
    if u in ("f", "fahrenheit"):
        return (val - 32.0) * (5.0 / 9.0) + 273.15
    # Unlabeled heuristics aligned with Moldflow .21000 conventions:
    if kind in ("d2", "b5"):
        # Moldflow stores Cross-WLF D2 and Tait b5 natively in Kelvin
        return val
    if kind == "melt":
        return val + 273.15 if val < 420.0 else val
    if kind in ("mold", "eject", "no_flow"):
        return val + 273.15 if val < 270.0 else val
    return val + 273.15 if val < 250.0 else val


def _to_pa(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "").strip()
    if u == "gpa":
        return val * 1.0e9
    if u == "mpa":
        return val * 1.0e6
    if u == "kpa":
        return val * 1.0e3
    if u == "bar":
        return val * 1.0e5
    if u == "mbar":
        return val * 1.0e2
    if u in ("psi", "lbf/in2", "lb/in2", "psig", "psia"):
        return val * 6894.757293168
    if u == "ksi":
        return val * 6.894757293168e6
    if u == "atm":
        return val * 101325.0
    if u in ("dyne/cm2", "dyn/cm2"):
        return val * 0.1
    return val


def _to_pa_s(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "").replace("·", "*").replace("-", "*")
    if u in ("mpa*s", "mpas", "cp", "centipoise"):
        return val * 1.0e-3
    if u in ("p", "poise", "dyne*s/cm2", "dyn*s/cm2"):
        return val * 0.1
    if u in ("kpa*s", "kpas"):
        return val * 1.0e3
    return val


def _to_specific_vol_si(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "").replace("³", "3")
    if u in ("cm3/g", "cc/g", "cm^3/g", "ml/g"):
        return val * 1.0e-3
    if u in ("in3/lb", "in^3/lb", "cuin/lb"):
        return val * 3.6127292e-5
    if u in ("ft3/lb", "ft^3/lb"):
        return val * 0.06242796
    return val


def _to_length_m(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "").strip()
    if u in ("mm", "millimeter", "millimeters"):
        return val * 1.0e-3
    if u in ("um", "µm", "μm", "micron", "microns", "micrometer", "micrometers"):
        return val * 1.0e-6
    if u in ("cm", "centimeter", "centimeters"):
        return val * 1.0e-2
    if u in ("in", "inch", "inches"):
        return val * 0.0254
    return val


def _to_velocity_m_s(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "").strip()
    if u in ("mm/s", "mm/sec"):
        return val * 1.0e-3
    if u in ("cm/s", "cm/sec"):
        return val * 1.0e-2
    if u in ("in/s", "in/sec", "ips"):
        return val * 0.0254
    if u in ("mm/min",):
        return val * (1.0e-3 / 60.0)
    return val


def _to_cp_si(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "")
    if "btu" in u:
        return val * 4186.8
    if "cal" in u:
        return val * 4184.0
    if "kj" in u or "j/(g" in u or "j/g" in u:
        return val * 1.0e3
    return val


def _to_k_si(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "")
    if "btu" in u:
        return val * 1.730735
    if "cal" in u:
        return val * 418.4
    if u.startswith("mw/"):
        return val * 1.0e-3
    return val


def _to_cte_si(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "").replace("°", "")
    if "ppm" in u or "1e-6" in u or "10^-6" in u:
        return val * 1.0e-6
    if "/f" in u or "f^-1" in u:
        return val * 1.8
    return val


def _normalize_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", k.lower())


def _fit_tabular_viscosity(
    rows: list[tuple[float, float, float]],
    temp_unit: str,
    eta_unit: str,
    default_temp_K: float = 513.15,
) -> tuple[str, dict[str, float], list[list[float]]]:
    """Fit Cross-WLF (multi-temperature) or Power-Law (single-temperature) from viscosity table.

    Each row is (T_raw, shear_rate_1_s, eta_raw) where T_raw may be NaN if 2-column (gamma_dot, eta).
    Returns (model_name, params_dict, normalized_si_table).
    """
    finite_temps = [r[0] for r in rows if math.isfinite(r[0])]
    u_t = _clean_temp_unit(temp_unit)
    is_f = u_t in ("f", "fahrenheit")
    is_c = (u_t in ("c", "celsius")) or (
        u_t == "" and bool(finite_temps) and min(finite_temps) < 250.0
    )

    si_rows: list[list[float]] = []
    for t_raw, gd_raw, eta_raw in rows:
        if gd_raw <= 0.0 or eta_raw <= 0.0:
            continue
        if not math.isfinite(t_raw):
            t_k = default_temp_K
        elif is_f:
            t_k = (t_raw - 32.0) * (5.0 / 9.0) + 273.15
        elif is_c:
            t_k = t_raw + 273.15
        else:
            t_k = t_raw
        eta_si = _to_pa_s(eta_raw, eta_unit)
        si_rows.append([float(t_k), float(gd_raw), float(eta_si)])

    if not si_rows:
        return (
            "cross_wlf",
            {
                "n": 0.30,
                "tau_star": 5.0e4,
                "D1": 1.0e11,
                "D2": 373.15,
                "D3": 0.0,
                "A1": 25.0,
                "A2_tilde": 51.6,
            },
            [],
        )

    arr = np.asarray(si_rows, dtype=np.float64)
    T_arr = arr[:, 0]
    gd_arr = arr[:, 1]
    eta_arr = arr[:, 2]
    unique_T = np.unique(np.round(T_arr, 1))

    # Multi-temperature table: attempt Cross-WLF fit first
    if unique_T.size >= 2 and arr.shape[0] >= 6:
        try:
            fit = fit_cross_wlf(gd_arr, T_arr, eta_arr)
            if fit.physics_valid and fit.r_squared > 0.85:
                return "cross_wlf", dict(fit.params), si_rows
        except Exception:
            pass

    # Fallback: robust log-log Power-Law fit eta = K * gamma_dot^(n - 1), clamped to 0 < n <= 1
    if arr.shape[0] >= 2 and np.ptp(np.log(gd_arr)) > 1e-6:
        log_gd = np.log(gd_arr)
        log_eta = np.log(eta_arr)
        slope, intercept = np.polyfit(log_gd, log_eta, 1)
        n_fit = float(np.clip(slope + 1.0, 0.05, 1.0))
        K_fit = float(math.exp(intercept))
        if not math.isfinite(K_fit) or K_fit <= 0.0:
            K_fit = float(np.median(eta_arr))
    else:
        n_fit = 1.0
        K_fit = float(np.median(eta_arr))

    return "power_law", {"K": K_fit, "n": n_fit}, si_rows


def _build_opms_from_collected(col: dict[str, Any]) -> dict[str, Any]:
    """Assemble a schema-compliant OPMS v1 dict from normalized parsed fields."""
    name = col.get("name") or col.get("grade") or "Imported Moldflow Material"
    family = col.get("family") or "Thermoplastic"
    mat_id = col.get("id") or f"udb-{_slugify(name)}-v1"

    # Processing window (resolved early so tabular rheology can use nominal melt temp)
    melt_min = col.get("melt_temp_min_K")
    melt_max = col.get("melt_temp_max_K")
    melt_nom = col.get("melt_temp_K")
    if melt_min is None and melt_max is None:
        m_mid = float(melt_nom) if melt_nom is not None else 513.15
        melt_min, melt_max = m_mid - 15.0, m_mid + 15.0
    else:
        melt_min = float(melt_min if melt_min is not None else melt_max)
        melt_max = float(melt_max if melt_max is not None else melt_min)
        if melt_min > melt_max:
            melt_min, melt_max = melt_max, melt_min

    mold_min = col.get("mold_temp_min_K")
    mold_max = col.get("mold_temp_max_K")
    mold_nom = col.get("mold_temp_K")
    if mold_min is None and mold_max is None:
        mo_mid = float(mold_nom) if mold_nom is not None else 333.15
        mold_min, mold_max = mo_mid - 10.0, mo_mid + 10.0
    else:
        mold_min = float(mold_min if mold_min is not None else mold_max)
        mold_max = float(mold_max if mold_max is not None else mold_min)
        if mold_min > mold_max:
            mold_min, mold_max = mold_max, mold_min

    eject_T = float(col.get("eject_temp_K", 363.15))

    rheo_model = col.get("rheology_model", "cross_wlf")
    r_raw = col.get("rheology_params", {})
    visc_table_raw = col.get("viscosity_table_raw") or []
    visc_si_table: list[list[float]] = []

    # Shear-rate tabular fallback when explicit Cross-WLF/Castro-Macosko coefficients are absent
    has_explicit_wlf = all(k in r_raw for k in ("n", "tau_star", "D1"))
    has_explicit_cm = all(k in r_raw for k in ("B", "Tb", "alpha_g"))
    if visc_table_raw and not has_explicit_wlf and not has_explicit_cm:
        fitted_model, fitted_params, visc_si_table = _fit_tabular_viscosity(
            visc_table_raw,
            col.get("visc_t_unit", ""),
            col.get("visc_v_unit", ""),
            default_temp_K=0.5 * (melt_min + melt_max),
        )
        rheo_model = fitted_model
        r_raw = fitted_params
    elif visc_table_raw:
        _, _, visc_si_table = _fit_tabular_viscosity(
            visc_table_raw,
            col.get("visc_t_unit", ""),
            col.get("visc_v_unit", ""),
            default_temp_K=0.5 * (melt_min + melt_max),
        )

    if rheo_model == "castro_macosko":
        rheology: dict[str, Any] = {
            "model": "castro_macosko",
            "params": {
                "n": float(r_raw.get("n", 0.45)),
                "tau_star": float(r_raw.get("tau_star", 1.2e4)),
                "B": float(r_raw.get("B", 1.5e-6)),
                "Tb": float(r_raw.get("Tb", 7200.0)),
                "alpha_g": float(r_raw.get("alpha_g", 0.35)),
                "C1": float(r_raw.get("C1", 2.0)),
                "C2": float(r_raw.get("C2", 1.0)),
            },
            "eta_max_Pa_s": float(col.get("eta_max_Pa_s", 1.0e7)),
        }
    elif rheo_model == "power_law":
        rheology = {
            "model": "power_law",
            "params": {
                "K": float(r_raw.get("K", 5000.0)),
                "n": float(r_raw.get("n", 0.35)),
            },
            "eta_max_Pa_s": float(col.get("eta_max_Pa_s", 1.0e7)),
        }
    else:
        rheology = {
            "model": "cross_wlf",
            "params": {
                "n": float(r_raw.get("n", 0.30)),
                "tau_star": float(r_raw.get("tau_star", 5.0e4)),
                "D1": float(r_raw.get("D1", 1.0e11)),
                "D2": float(r_raw.get("D2", 373.15)),
                "D3": float(r_raw.get("D3", 0.0)),
                "A1": float(r_raw.get("A1", 25.0)),
                "A2_tilde": float(r_raw.get("A2_tilde", 51.6)),
            },
            "no_flow_temp_K": float(col.get("no_flow_temp_K", 413.15)),
            "eta_max_Pa_s": float(col.get("eta_max_Pa_s", 1.0e7)),
        }

    if visc_si_table:
        rheology["tabular_data_T_gd_eta"] = visc_si_table

    p_raw = col.get("pvt_params", {})
    pvt_params = {
        "b5": float(p_raw.get("b5", 373.15)),
        "b6": float(p_raw.get("b6", 4.5e-7 if float(p_raw.get("b7", 0.0)) == 0.0 else 1.8e-7)),
        "b1m": float(p_raw.get("b1m", 9.65e-4)),
        "b2m": float(p_raw.get("b2m", 6.2e-7)),
        "b3m": float(p_raw.get("b3m", 1.65e8)),
        "b4m": float(p_raw.get("b4m", 4.2e-3)),
        "b1s": float(p_raw.get("b1s", p_raw.get("b1m", 9.65e-4))),
        "b2s": float(p_raw.get("b2s", 2.5e-7)),
        "b3s": float(p_raw.get("b3s", 2.30e8)),
        "b4s": float(p_raw.get("b4s", 2.6e-3)),
        "b7": float(p_raw.get("b7", 0.0)),
        "b8": float(p_raw.get("b8", 0.0)),
        "b9": float(p_raw.get("b9", 0.0)),
    }

    cp_table = col.get("cp_table") or [[300.0, 1800.0], [520.0, 2200.0]]
    k_table = col.get("k_table") or [[300.0, 0.20], [520.0, 0.18]]
    cp_table = sorted([[float(t), float(v)] for t, v in cp_table], key=lambda row: row[0])
    k_table = sorted([[float(t), float(v)] for t, v in k_table], key=lambda row: row[0])

    polymer_class = "thermoset" if rheo_model == "castro_macosko" else (
        "semi_crystalline" if pvt_params["b7"] > 0.0 else "amorphous"
    )

    # Derive fiber aspect_ratio from L0 / Df if available
    fiber_mod = col.get("fiber_modeling")
    if isinstance(fiber_mod, dict):
        L0 = fiber_mod.get("initial_length_m")
        Df = fiber_mod.get("fiber_diameter_m")
        if L0 and Df and Df > 0.0:
            filler = col.setdefault("filler", {"type": "short_glass_fiber", "weight_fraction": 0.0})
            filler.setdefault("aspect_ratio", round(L0 / Df, 2))

    proc_win: dict[str, Any] = {
        "melt_temp_K": [melt_min, melt_max],
        "mold_temp_K": [mold_min, mold_max],
        "eject_temp_K": eject_T,
    }
    if "injection_speed_m_s" in col:
        proc_win["injection_speed_m_s"] = float(col["injection_speed_m_s"])
    if "max_shear_rate_1_s" in col:
        proc_win["max_shear_rate_1_s"] = float(col["max_shear_rate_1_s"])
    if "max_shear_stress_Pa" in col:
        proc_win["max_shear_stress_Pa"] = float(col["max_shear_stress_Pa"])

    doc: dict[str, Any] = {
        "schema_version": "opms.v1",
        "metadata": {
            "id": mat_id,
            "name": name,
            "family": family,
            "polymer_class": polymer_class,
            "filler": col.get("filler"),
            "source": col.get("source", "moldflow-udb-import"),
            "validation_status": "imported",
        },
        "rheology": rheology,
        "pvt": {
            "model": "modified_tait_2domain",
            "params": pvt_params,
        },
        "thermal": {
            "cp_table_J_kgK": cp_table,
            "k_table_W_mK": k_table,
        },
        "processing_window": proc_win,
    }

    if col.get("manufacturer"):
        doc["metadata"]["manufacturer"] = col["manufacturer"]
    if col.get("grade"):
        doc["metadata"]["grade"] = col["grade"]
    if col.get("mechanics"):
        doc["mechanics"] = col["mechanics"]
    if fiber_mod:
        doc["fiber_modeling"] = fiber_mod
    if col.get("shrinkage_crims"):
        crims_raw = col["shrinkage_crims"]
        crims_block: dict[str, Any] = {"model": "crims"}
        for idx in range(1, 7):
            k_name = f"A{idx}"
            if k_name in crims_raw:
                crims_block[k_name] = float(crims_raw[k_name])
        for extra_k in ("nominal_parallel", "nominal_perpendicular"):
            if extra_k in crims_raw:
                crims_block[extra_k] = float(crims_raw[extra_k])
        doc["shrinkage_crims"] = crims_block

    return doc


def _assign_kv(col: dict[str, Any], section: str, key: str, raw_val: str, unit_hint: str = "") -> None:
    nk = _normalize_key(key)
    sec = section.lower()

    # String metadata
    if nk in ("name", "tradename", "materialname", "description") and sec in ("", "header", "metadata", "material"):
        col["name"] = raw_val.strip()
        return
    if nk in ("family", "familyname", "resinfamily", "polymer"):
        col["family"] = raw_val.strip()
        return
    if nk in ("mfg", "manufacturer", "supplier"):
        col["manufacturer"] = raw_val.strip()
        return
    if nk in ("grade", "gradename"):
        col["grade"] = raw_val.strip()
        return
    if nk in ("fillertype", "fillerdescription") or (sec in ("filler", "fiber") and nk in ("type", "description")):
        col.setdefault("filler", {"type": "filler", "weight_fraction": 0.0})["type"] = raw_val.strip()
        return
    if sec in ("fiber", "fiberorientation", "fiberattrition") and nk in ("orientationmodel", "closure", "model"):
        col.setdefault("fiber_modeling", {})[nk] = raw_val.strip()
        return

    try:
        val, parsed_unit = _parse_num_and_unit(raw_val)
    except ValueError:
        return
    unit = unit_hint or parsed_unit

    r_params = col.setdefault("rheology_params", {})
    p_params = col.setdefault("pvt_params", {})

    # CRIMS shrinkage coefficients A1..A6 (either inside shrinkage/crims section or explicitly prefixed)
    crims_key_map = {
        "crimsa1": "A1", "shrinkagea1": "A1", "m1": "A1",
        "crimsa2": "A2", "shrinkagea2": "A2", "m2": "A2",
        "crimsa3": "A3", "shrinkagea3": "A3", "m3": "A3",
        "crimsa4": "A4", "shrinkagea4": "A4", "m4": "A4",
        "crimsa5": "A5", "shrinkagea5": "A5", "m5": "A5",
        "crimsa6": "A6", "shrinkagea6": "A6", "m6": "A6",
    }
    if nk in crims_key_map:
        col.setdefault("shrinkage_crims", {})[crims_key_map[nk]] = val
        return
    if sec in ("crims", "shrinkage"):
        if nk in ("a1", "a2", "a3", "a4", "a5", "a6"):
            col.setdefault("shrinkage_crims", {})[nk.upper()] = val
            return
        if nk in ("nominalparallel", "parallelshrinkage", "shrinkageparallel"):
            col.setdefault("shrinkage_crims", {})["nominal_parallel"] = val / 100.0 if val > 0.2 else val
            return
        if nk in ("nominalperpendicular", "perpendicularshrinkage", "shrinkageperpendicular", "transverseshrinkage"):
            col.setdefault("shrinkage_crims", {})["nominal_perpendicular"] = val / 100.0 if val > 0.2 else val
            return

    # Fiber orientation & attrition block
    if sec in ("fiber", "fiberorientation", "fiberattrition") or nk in (
        "ci", "interactioncoeff", "folgartuckerci",
        "kappa", "rscfactor", "strainreductionfactor", "srf",
        "dz", "ardd1", "ardd2", "ardd3", "cm", "iardcm", "rpralpha",
        "initiallength", "l0", "fiberlength", "fiberdiameter", "df",
        "cb", "breakagecoeff", "attritioncb", "zeta", "dragcoeff", "sc", "criticalbucklingstress",
    ):
        fmod = col.setdefault("fiber_modeling", {})
        if nk in ("ci", "interactioncoeff", "folgartuckerci"):
            fmod["C_I"] = val
            return
        if nk in ("kappa", "rscfactor", "strainreductionfactor", "srf"):
            fmod["kappa_RSC"] = val
            return
        if nk == "dz":
            fmod["Dz"] = val
            return
        if nk in ("ardd1", "d1") and sec in ("fiber", "fiberorientation"):
            fmod["ARD_D1"] = val
            return
        if nk in ("ardd2", "d2") and sec in ("fiber", "fiberorientation"):
            fmod["ARD_D2"] = val
            return
        if nk in ("ardd3", "d3") and sec in ("fiber", "fiberorientation"):
            fmod["ARD_D3"] = val
            return
        if nk in ("cm", "iardcm"):
            fmod["C_M"] = val
            return
        if nk in ("rpralpha", "alpha") and sec in ("fiber", "fiberorientation"):
            fmod["RPR_alpha"] = val
            return
        if nk in ("initiallength", "l0", "fiberlength"):
            fmod["initial_length_m"] = _to_length_m(val, unit or "mm")
            return
        if nk in ("fiberdiameter", "df", "diameter") and sec in ("fiber", "fiberorientation", "fiberattrition", "filler"):
            fmod["fiber_diameter_m"] = _to_length_m(val, unit or "um")
            return
        if nk in ("cb", "breakagecoeff", "attritioncb"):
            fmod["C_B"] = val
            return
        if nk in ("zeta", "dragcoeff"):
            fmod["zeta"] = val
            return
        if nk in ("sc", "criticalbucklingstress"):
            fmod["S_c_Pa"] = _to_pa(val, unit)
            return
        if sec in ("fiber", "fiberorientation", "fiberattrition") and nk in ("e1", "e1pa"):
            fib_m = col.setdefault("mechanics", {}).setdefault("fiber", {"E1_Pa": 7.2e10, "E2_Pa": 7.2e10, "nu12": 0.22, "cte1_1_K": 5.0e-6, "cte2_1_K": 5.0e-6})
            fib_m["E1_Pa"] = _to_pa(val, unit)
            return
        if sec in ("fiber", "fiberorientation", "fiberattrition") and nk in ("e2", "e2pa"):
            fib_m = col.setdefault("mechanics", {}).setdefault("fiber", {"E1_Pa": 7.2e10, "E2_Pa": 7.2e10, "nu12": 0.22, "cte1_1_K": 5.0e-6, "cte2_1_K": 5.0e-6})
            fib_m["E2_Pa"] = _to_pa(val, unit)
            return
        if sec in ("fiber", "fiberorientation", "fiberattrition") and nk in ("nu12", "nu"):
            fib_m = col.setdefault("mechanics", {}).setdefault("fiber", {"E1_Pa": 7.2e10, "E2_Pa": 7.2e10, "nu12": 0.22, "cte1_1_K": 5.0e-6, "cte2_1_K": 5.0e-6})
            fib_m["nu12"] = val
            return
        if sec in ("fiber", "fiberorientation", "fiberattrition") and nk in ("cte1", "alpha1"):
            fib_m = col.setdefault("mechanics", {}).setdefault("fiber", {"E1_Pa": 7.2e10, "E2_Pa": 7.2e10, "nu12": 0.22, "cte1_1_K": 5.0e-6, "cte2_1_K": 5.0e-6})
            fib_m["cte1_1_K"] = _to_cte_si(val, unit)
            return
        if sec in ("fiber", "fiberorientation", "fiberattrition") and nk in ("cte2", "alpha2"):
            fib_m = col.setdefault("mechanics", {}).setdefault("fiber", {"E1_Pa": 7.2e10, "E2_Pa": 7.2e10, "nu12": 0.22, "cte1_1_K": 5.0e-6, "cte2_1_K": 5.0e-6})
            fib_m["cte2_1_K"] = _to_cte_si(val, unit)
            return

    # Filler numeric fields
    if sec in ("filler", "fiber") or nk.startswith("filler"):
        filler = col.setdefault("filler", {"type": "glass_fiber", "weight_fraction": 0.0})
        if nk in ("weightfraction", "fillerweightfraction", "wtfrac"):
            filler["weight_fraction"] = val / 100.0 if val > 1.0 else val
            return
        if nk in ("weightpercent", "fillerweightpercent", "wtpct", "content"):
            filler["weight_fraction"] = val / 100.0 if val > 1.0 else val
            return
        if nk in ("aspectratio", "filleraspectratio", "ld"):
            filler["aspect_ratio"] = val
            return

    # Processing & no-flow temperatures + injection speeds/limits
    if nk in ("injectionspeed", "ramspeed", "flowfrontspeed", "velocity"):
        col["injection_speed_m_s"] = _to_velocity_m_s(val, unit or "mm/s")
        return
    if nk in ("maxshearrate", "shearratelimit"):
        col["max_shear_rate_1_s"] = val
        return
    if nk in ("maxshearstress", "shearstresslimit"):
        col["max_shear_stress_Pa"] = _to_pa(val, unit)
        return

    def _temp_suffix_unit(key_norm: str, explicit: str) -> str:
        if explicit:
            return explicit
        if key_norm.endswith("k"):
            return "k"
        if key_norm.endswith("f"):
            return "f"
        if key_norm.endswith("c"):
            return "c"
        return ""

    if nk in ("noflowtemp", "noflowtempc", "noflowtempk", "noflowtempf", "tnf", "tfreeze"):
        col["no_flow_temp_K"] = _to_kelvin(val, _temp_suffix_unit(nk, unit), kind="no_flow")
        return
    if nk in ("melttemp", "melttempc", "melttempk", "melttempf", "recommendedmelttemp"):
        col["melt_temp_K"] = _to_kelvin(val, _temp_suffix_unit(nk, unit), kind="melt")
        return
    if nk in ("melttempmin", "minmelttemp", "melttempminc", "melttempmink", "melttempminf"):
        col["melt_temp_min_K"] = _to_kelvin(val, _temp_suffix_unit(nk, unit), kind="melt")
        return
    if nk in ("melttempmax", "maxmelttemp", "melttempmaxc", "melttempmaxk", "melttempmaxf"):
        col["melt_temp_max_K"] = _to_kelvin(val, _temp_suffix_unit(nk, unit), kind="melt")
        return
    if nk in ("moldtemp", "moldtempc", "moldtempk", "moldtempf", "recommendedmoldtemp", "mouldtemp"):
        col["mold_temp_K"] = _to_kelvin(val, _temp_suffix_unit(nk, unit), kind="mold")
        return
    if nk in ("moldtempmin", "minmoldtemp", "moldtempminc", "moldtempmink", "moldtempminf"):
        col["mold_temp_min_K"] = _to_kelvin(val, _temp_suffix_unit(nk, unit), kind="mold")
        return
    if nk in ("moldtempmax", "maxmoldtemp", "moldtempmaxc", "moldtempmaxk", "moldtempmaxf"):
        col["mold_temp_max_K"] = _to_kelvin(val, _temp_suffix_unit(nk, unit), kind="mold")
        return
    if nk in ("ejecttemp", "ejectiontemp", "ejecttempc", "ejecttempk", "ejecttempf", "teject"):
        col["eject_temp_K"] = _to_kelvin(val, _temp_suffix_unit(nk, unit), kind="eject")
        return

    # Tait pvT parameters
    if nk in ("b5", "b6", "b1m", "b2m", "b3m", "b4m", "b1s", "b2s", "b3s", "b4s", "b7", "b8", "b9"):
        if nk == "b5":
            p_params["b5"] = _to_kelvin(val, unit, kind="b5")
        elif nk in ("b1m", "b1s", "b7"):
            p_params[nk] = _to_specific_vol_si(val, unit)
        elif nk in ("b3m", "b3s"):
            p_params[nk] = _to_pa(val, unit)
        else:
            p_params[nk] = val
        return

    # Rheology parameters (Cross-WLF & Castro-Macosko)
    if nk == "n":
        r_params["n"] = val
        return
    if nk in ("taustar", "tau"):
        r_params["tau_star"] = _to_pa(val, unit)
        return
    if nk == "d1":
        r_params["D1"] = _to_pa_s(val, unit)
        return
    if nk == "d2":
        r_params["D2"] = _to_kelvin(val, unit, kind="d2")
        return
    if nk == "d3":
        r_params["D3"] = val
        return
    if nk == "a1":
        r_params["A1"] = val
        return
    if nk in ("a2", "a2tilde", "a2t"):
        r_params["A2_tilde"] = val
        return
    if nk == "b" and sec in ("castro", "castromacosko", "rheology", "viscosity"):
        col["rheology_model"] = "castro_macosko"
        r_params["B"] = _to_pa_s(val, unit)
        return
    if nk == "tb":
        col["rheology_model"] = "castro_macosko"
        r_params["Tb"] = val
        return
    if nk in ("alphag", "ag"):
        col["rheology_model"] = "castro_macosko"
        r_params["alpha_g"] = val
        return
    if nk == "c1" and sec in ("castro", "castromacosko", "rheology", "viscosity"):
        col["rheology_model"] = "castro_macosko"
        r_params["C1"] = val
        return
    if nk == "c2" and sec in ("castro", "castromacosko", "rheology", "viscosity"):
        col["rheology_model"] = "castro_macosko"
        r_params["C2"] = val
        return

    # Mechanical properties
    if nk in ("e", "e1", "elasticmodulus", "youngsmodulus", "epa"):
        mech = col.setdefault("mechanics", {}).setdefault("matrix", {"E_Pa": 2.5e9, "nu": 0.38, "cte_1_K": 8.0e-5})
        mech["E_Pa"] = _to_pa(val, unit)
        return
    if nk in ("nu", "nu12", "poissonsratio"):
        mech = col.setdefault("mechanics", {}).setdefault("matrix", {"E_Pa": 2.5e9, "nu": 0.38, "cte_1_K": 8.0e-5})
        mech["nu"] = val
        return
    if nk in ("cte", "cte1", "alpha1", "cte1k"):
        mech = col.setdefault("mechanics", {}).setdefault("matrix", {"E_Pa": 2.5e9, "nu": 0.38, "cte_1_K": 8.0e-5})
        mech["cte_1_K"] = _to_cte_si(val, unit)
        return


def _convert_table_temps(rows: list[tuple[float, float]], temp_unit: str, val_unit: str, is_cp: bool) -> list[list[float]]:
    if not rows:
        return []
    u_t = _clean_temp_unit(temp_unit)
    is_f = u_t in ("f", "fahrenheit")
    is_celsius = (not is_f) and ((u_t in ("c", "celsius")) or (u_t == "" and min(r[0] for r in rows) < 220.0))
    out = []
    for t_raw, v_raw in rows:
        if is_f:
            t_k = (t_raw - 32.0) * (5.0 / 9.0) + 273.15
        elif is_celsius:
            t_k = t_raw + 273.15
        else:
            t_k = t_raw
        v_si = _to_cp_si(v_raw, val_unit) if is_cp else _to_k_si(v_raw, val_unit)
        out.append([t_k, v_si])
    return out


def _parse_multiline_table_text(text: str, ncols: int = 2) -> list[list[float]]:
    """Parse multi-line numeric rows separated by whitespace, commas, tabs, or semicolons."""
    rows: list[list[float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";", "//", "!")):
            continue
        parts = [p for p in re.split(r"[\s,;|]+", line) if p]
        nums: list[float] = []
        for p in parts:
            try:
                nums.append(float(p))
            except ValueError:
                break
        if len(nums) >= ncols:
            rows.append(nums[:ncols])
    return rows


def _parse_udb_xml(content: str) -> dict[str, Any]:
    root = ET.fromstring(content)
    col: dict[str, Any] = {"source": "moldflow-udb-xml"}

    # Locate primary material element (or use root)
    mat_elem = root
    for tag in ("Material", "Mtrl", "material"):
        found = root.find(f".//{tag}")
        if found is not None:
            mat_elem = found
            break

    for attr_k, attr_v in mat_elem.attrib.items():
        _assign_kv(col, "metadata", attr_k, attr_v)

    cp_rows: list[tuple[float, float]] = []
    cp_t_unit = ""
    cp_v_unit = ""
    k_rows: list[tuple[float, float]] = []
    k_t_unit = ""
    k_v_unit = ""
    visc_rows: list[tuple[float, float, float]] = []
    visc_t_unit = ""
    visc_v_unit = ""

    def walk(elem: ET.Element, section: str) -> None:
        nonlocal cp_t_unit, cp_v_unit, k_t_unit, k_v_unit, visc_t_unit, visc_v_unit
        tag = elem.tag.split("}")[-1]
        ntag = _normalize_key(tag)

        # Detect Moldflow TCod IDs or semantic sections
        cur_sec = section
        tcod_id = elem.attrib.get("ID") or elem.attrib.get("id") or ""
        if ntag in ("crosswlf", "viscosity", "rheology") or tcod_id == "10200":
            cur_sec = "rheology"
        elif ntag in ("viscositytable", "shearratetable", "tabularviscosity") or tcod_id == "10210":
            cur_sec = "viscosity_table"
            visc_t_unit = elem.attrib.get("temp_unit", elem.attrib.get("T_unit", visc_t_unit))
            visc_v_unit = elem.attrib.get("unit", elem.attrib.get("eta_unit", visc_v_unit))
        elif ntag in ("castromacosko",) or tcod_id == "10250":
            cur_sec = "castromacosko"
            col["rheology_model"] = "castro_macosko"
        elif ntag in ("tait", "tait2domain", "pvt") or tcod_id == "10400":
            cur_sec = "pvt"
        elif ntag in ("specificheat", "cp", "cptable") or tcod_id == "10500":
            cur_sec = "cp"
            cp_t_unit = elem.attrib.get("temp_unit", elem.attrib.get("T_unit", cp_t_unit))
            cp_v_unit = elem.attrib.get("unit", cp_v_unit)
        elif ntag in ("thermalconductivity", "ktable", "tc") or tcod_id == "10600":
            cur_sec = "k"
            k_t_unit = elem.attrib.get("temp_unit", elem.attrib.get("T_unit", k_t_unit))
            k_v_unit = elem.attrib.get("unit", k_v_unit)
        elif ntag in ("processing", "molding", "processingwindow") or tcod_id == "10100":
            cur_sec = "processing"
        elif ntag in ("mechanical", "mechanics") or tcod_id == "10700":
            cur_sec = "mechanics"
        elif ntag in ("fiberorientation", "fiberattrition", "fiber") or tcod_id in ("10800", "10810"):
            cur_sec = "fiber"
        elif ntag in ("crims", "shrinkage", "residualstrain") or tcod_id in ("10900", "10910"):
            cur_sec = "crims"
        elif ntag == "filler":
            cur_sec = "filler"

        # Tabular viscosity rows: <Point T="..." shear_rate="..." eta="..."/> or multi-line text
        if cur_sec == "viscosity_table" and ntag in ("point", "row", "data", "entry"):
            t_str = elem.attrib.get("T") or elem.attrib.get("temp") or elem.attrib.get("temperature")
            gd_str = elem.attrib.get("shear_rate") or elem.attrib.get("gd") or elem.attrib.get("gamma_dot")
            e_str = elem.attrib.get("eta") or elem.attrib.get("viscosity") or elem.attrib.get("val")
            if gd_str is not None and e_str is not None:
                t_val, tu = _parse_num_and_unit(t_str) if t_str is not None else (float("nan"), "")
                gd_val, _ = _parse_num_and_unit(gd_str)
                e_val, eu = _parse_num_and_unit(e_str)
                visc_t_unit = visc_t_unit or tu
                visc_v_unit = visc_v_unit or eu
                visc_rows.append((t_val, gd_val, e_val))
                return
            if elem.text and elem.text.strip():
                for row in _parse_multiline_table_text(elem.text, ncols=2):
                    if len(row) >= 3:
                        visc_rows.append((row[0], row[1], row[2]))
                    elif len(row) == 2:
                        visc_rows.append((float("nan"), row[0], row[1]))
                return

        # Multi-line <Table> / <Data> inside cp/k/viscosity_table
        if cur_sec in ("cp", "k") and not list(elem) and elem.text and "\n" in elem.text.strip():
            parsed_rows = _parse_multiline_table_text(elem.text, ncols=2)
            if parsed_rows:
                for row in parsed_rows:
                    if cur_sec == "cp":
                        cp_rows.append((row[0], row[1]))
                    else:
                        k_rows.append((row[0], row[1]))
                return

        # Table rows in cp/k sections: <Point T="..." Cp="..."/> or <Row><T>..</T><Val>..</Val></Row>
        if cur_sec in ("cp", "k") and ntag in ("point", "row", "data", "entry"):
            t_str = elem.attrib.get("T") or elem.attrib.get("temp") or elem.attrib.get("temperature")
            v_str = elem.attrib.get("Cp") or elem.attrib.get("cp") or elem.attrib.get("k") or elem.attrib.get("val") or elem.attrib.get("value")
            if t_str is not None and v_str is not None:
                t_val, tu = _parse_num_and_unit(t_str)
                v_val, vu = _parse_num_and_unit(v_str)
                if cur_sec == "cp":
                    cp_t_unit = cp_t_unit or tu
                    cp_v_unit = cp_v_unit or vu
                    cp_rows.append((t_val, v_val))
                else:
                    k_t_unit = k_t_unit or tu
                    k_v_unit = k_v_unit or vu
                    k_rows.append((t_val, v_val))
                return
            children = list(elem)
            if len(children) >= 2:
                t_val, tu = _parse_num_and_unit(children[0].text or "")
                v_val, vu = _parse_num_and_unit(children[1].text or "")
                if cur_sec == "cp":
                    cp_t_unit = cp_t_unit or children[0].attrib.get("unit", tu)
                    cp_v_unit = cp_v_unit or children[1].attrib.get("unit", vu)
                    cp_rows.append((t_val, v_val))
                else:
                    k_t_unit = k_t_unit or children[0].attrib.get("unit", tu)
                    k_v_unit = k_v_unit or children[1].attrib.get("unit", vu)
                    k_rows.append((t_val, v_val))
                return
            if elem.text and elem.text.strip():
                parts = re.split(r"[\s,;]+", elem.text.strip())
                if len(parts) >= 2:
                    t_val, v_val = float(parts[0]), float(parts[1])
                    if cur_sec == "cp":
                        cp_rows.append((t_val, v_val))
                    else:
                        k_rows.append((t_val, v_val))
                return

        # Generic <Param name="n" unit="...">0.28</Param>
        if ntag in ("param", "property", "field") and ("name" in elem.attrib or "key" in elem.attrib):
            pname = elem.attrib.get("name") or elem.attrib.get("key") or ""
            pval = elem.attrib.get("value") or (elem.text or "").strip()
            punit = elem.attrib.get("unit", "")
            if pname and pval:
                _assign_kv(col, cur_sec, pname, pval, punit)
            return

        # Leaf text element <D1>1.5e11</D1>
        children = list(elem)
        if not children:
            text = (elem.text or "").strip()
            if text:
                if cur_sec == "viscosity_table" and "\n" in text:
                    for row in _parse_multiline_table_text(text, ncols=2):
                        if len(row) >= 3:
                            visc_rows.append((row[0], row[1], row[2]))
                        else:
                            visc_rows.append((float("nan"), row[0], row[1]))
                    return
                _assign_kv(col, cur_sec, tag, text, elem.attrib.get("unit", ""))
            for ak, av in elem.attrib.items():
                if ak.lower() not in ("id", "unit", "temp_unit", "t_unit", "eta_unit"):
                    _assign_kv(col, cur_sec, ak, av, elem.attrib.get("unit", ""))
            return

        for child in children:
            walk(child, cur_sec)

    walk(mat_elem, "header")

    if cp_rows:
        col["cp_table"] = _convert_table_temps(cp_rows, cp_t_unit, cp_v_unit, is_cp=True)
    if k_rows:
        col["k_table"] = _convert_table_temps(k_rows, k_t_unit, k_v_unit, is_cp=False)
    if visc_rows:
        col["viscosity_table_raw"] = visc_rows
        col["visc_t_unit"] = visc_t_unit
        col["visc_v_unit"] = visc_v_unit

    return _build_opms_from_collected(col)


def _join_continuation_lines(content: str) -> list[str]:
    """Merge lines joined with trailing backslash '\\' for multi-line ASCII cards."""
    out: list[str] = []
    buf = ""
    for raw in content.splitlines():
        s = raw.rstrip()
        if s.endswith("\\"):
            buf += s[:-1] + " "
        else:
            out.append(buf + s)
            buf = ""
    if buf:
        out.append(buf)
    return out


def _parse_udb_ascii(content: str) -> dict[str, Any]:
    """Parse Moldflow .21000 / ASCII .udb material card into OPMS v1 dict."""
    col: dict[str, Any] = {"source": "moldflow-21000-ascii"}
    section = "header"
    cp_rows: list[tuple[float, float]] = []
    k_rows: list[tuple[float, float]] = []
    visc_rows: list[tuple[float, float, float]] = []
    cp_t_unit = ""
    cp_v_unit = ""
    k_t_unit = ""
    k_v_unit = ""
    visc_t_unit = ""
    visc_v_unit = ""
    pending_visc_temp: float | None = None

    section_headers = {
        "crosswlf": "rheology",
        "viscosity": "rheology",
        "rheology": "rheology",
        "viscositytable": "viscosity_table",
        "shearrateviscosity": "viscosity_table",
        "tabularviscosity": "viscosity_table",
        "castromacosko": "castromacosko",
        "tait": "pvt",
        "tait2domain": "pvt",
        "pvt": "pvt",
        "specificheat": "cp",
        "cp": "cp",
        "cptable": "cp",
        "thermalconductivity": "k",
        "conductivity": "k",
        "ktable": "k",
        "tc": "k",
        "processing": "processing",
        "molding": "processing",
        "processingwindow": "processing",
        "mechanical": "mechanics",
        "mechanics": "mechanics",
        "filler": "filler",
        "fiber": "fiber",
        "fiberorientation": "fiber",
        "fiberattrition": "fiber",
        "crims": "crims",
        "shrinkage": "crims",
        "residualstrain": "crims",
    }

    for raw_line in _join_continuation_lines(content):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";") or line.startswith("//") or line.startswith("!"):
            continue

        # Section header: [CROSS-WLF] or CROSS-WLF: or [CRIMS] or [FIBER ORIENTATION]
        header_cand = line.strip("[]").rstrip(":").strip()
        norm_hdr = _normalize_key(header_cand.split("(")[0])
        if (line.startswith("[") and line.endswith("]")) or (
            "=" not in line and ":" not in line.rstrip(":") and norm_hdr in section_headers
        ) or (line.endswith(":") and norm_hdr in section_headers):
            if norm_hdr in section_headers:
                section = section_headers[norm_hdr]
                pending_visc_temp = None
                if section == "castromacosko":
                    col["rheology_model"] = "castro_macosko"
                m_paren = re.search(r"\(([^)]+)\)", line)
                if m_paren and section in ("cp", "k", "viscosity_table"):
                    u_parts = [p.strip() for p in m_paren.group(1).split(",")]
                    if section == "cp":
                        if len(u_parts) >= 1:
                            cp_t_unit = u_parts[0]
                        if len(u_parts) >= 2:
                            cp_v_unit = u_parts[1]
                    elif section == "k":
                        if len(u_parts) >= 1:
                            k_t_unit = u_parts[0]
                        if len(u_parts) >= 2:
                            k_v_unit = u_parts[1]
                    elif section == "viscosity_table":
                        if len(u_parts) >= 3:
                            visc_t_unit = u_parts[0]
                            visc_v_unit = u_parts[2]
                        elif len(u_parts) == 2:
                            visc_v_unit = u_parts[1]
                continue

        # Moldflow TCOD/TSET numeric section switching (e.g., "TCOD 10200")
        m_tcod = re.match(r"^(?:TCOD|TSET)\s+(\d+)", line, re.IGNORECASE)
        if m_tcod:
            code = m_tcod.group(1)
            code_map = {
                "10100": "processing",
                "10200": "rheology",
                "10210": "viscosity_table",
                "10250": "castromacosko",
                "10400": "pvt",
                "10500": "cp",
                "10600": "k",
                "10700": "mechanics",
                "10800": "fiber",
                "10810": "fiber",
                "10900": "crims",
                "10910": "crims",
            }
            if code in code_map:
                section = code_map[code]
                pending_visc_temp = None
                if section == "castromacosko":
                    col["rheology_model"] = "castro_macosko"
            continue

        # Multi-line table column header rows inside tabular sections (e.g. "T(F)  Cp(J/kg-K)")
        if section in ("cp", "k", "viscosity_table") and "=" not in line and ":" not in line:
            toks = [t for t in re.split(r"[\s,;|]+", line) if t]
            # Check if first token is non-numeric (column header)
            first_is_num = False
            try:
                float(toks[0])
                first_is_num = True
            except (ValueError, IndexError):
                first_is_num = False

            if not first_is_num:
                # Extract inline unit hints from column headers like T(F) or eta(mPa-s)
                unit_matches = re.findall(r"\(([^)]+)\)|\[([^\]]+)\]", line)
                found_units = [u1 or u2 for u1, u2 in unit_matches]
                if section == "cp" and len(found_units) >= 1:
                    cp_t_unit = cp_t_unit or found_units[0]
                    if len(found_units) >= 2:
                        cp_v_unit = cp_v_unit or found_units[1]
                elif section == "k" and len(found_units) >= 1:
                    k_t_unit = k_t_unit or found_units[0]
                    if len(found_units) >= 2:
                        k_v_unit = k_v_unit or found_units[1]
                elif section == "viscosity_table" and found_units:
                    if len(found_units) >= 3:
                        visc_t_unit = visc_t_unit or found_units[0]
                        visc_v_unit = visc_v_unit or found_units[2]
                    elif len(found_units) == 2:
                        visc_v_unit = visc_v_unit or found_units[1]
                continue

            # Numeric tabular data row
            if section in ("cp", "k") and len(toks) >= 2:
                try:
                    t_v = float(toks[0])
                    p_v = float(toks[1])
                    if section == "cp":
                        cp_rows.append((t_v, p_v))
                    else:
                        k_rows.append((t_v, p_v))
                    continue
                except ValueError:
                    pass
            elif section == "viscosity_table":
                nums: list[float] = []
                for tok in toks:
                    try:
                        nums.append(float(tok))
                    except ValueError:
                        break
                if len(nums) >= 3:
                    visc_rows.append((nums[0], nums[1], nums[2]))
                    continue
                if len(nums) == 2:
                    t_use = pending_visc_temp if pending_visc_temp is not None else float("nan")
                    visc_rows.append((t_use, nums[0], nums[1]))
                    continue

        # Temperature block specifier inside viscosity_table: e.g. "T = 220 C"
        if section == "viscosity_table" and ("=" in line or ":" in line):
            sep = "=" if "=" in line else ":"
            k_part, v_part = line.split(sep, 1)
            if _normalize_key(k_part) in ("t", "temp", "temperature"):
                try:
                    tv, tu = _parse_num_and_unit(v_part)
                    pending_visc_temp = tv
                    if tu:
                        visc_t_unit = visc_t_unit or tu
                    continue
                except ValueError:
                    pass

        # Key-Value lines: "key = value" or "key: value" or "KEY   value"
        if "=" in line:
            k, v = line.split("=", 1)
            _assign_kv(col, section, k.strip(), v.strip())
        elif ":" in line:
            k, v = line.split(":", 1)
            _assign_kv(col, section, k.strip(), v.strip())
        else:
            parts = line.split(None, 1)
            if len(parts) == 2:
                _assign_kv(col, section, parts[0].strip(), parts[1].strip())

    if cp_rows:
        col["cp_table"] = _convert_table_temps(cp_rows, cp_t_unit, cp_v_unit, is_cp=True)
    if k_rows:
        col["k_table"] = _convert_table_temps(k_rows, k_t_unit, k_v_unit, is_cp=False)
    if visc_rows:
        col["viscosity_table_raw"] = visc_rows
        col["visc_t_unit"] = visc_t_unit
        col["visc_v_unit"] = visc_v_unit

    return _build_opms_from_collected(col)


def parse_udb_string(content: str, fmt: str = "auto") -> dict[str, Any]:
    """Parse a Moldflow .udb (XML) or .21000 (ASCII) string into an OPMS v1 JSON dict."""
    stripped = content.lstrip()
    if fmt == "xml" or (fmt == "auto" and stripped.startswith("<")):
        return _parse_udb_xml(content)
    if fmt in ("ascii", "21000", "auto"):
        return _parse_udb_ascii(content)
    raise ValueError(f"Unsupported format {fmt!r}; expected 'auto', 'xml', or 'ascii'.")


def import_udb_file(
    filepath: str | Path,
    output_json: str | Path | None = None,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Read a Moldflow .udb/.21000 file, convert to OPMS v1 dict, optionally validate & save."""
    src = Path(filepath)
    content = src.read_text(encoding="utf-8", errors="replace")
    doc = parse_udb_string(content, fmt="auto")
    if validate:
        res = validate_opms_dict(doc)
        if not res.valid:
            raise ValueError(f"Imported OPMS material failed validation: {res.errors}")
    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="openmold-import-udb",
        description="Convert user-supplied Moldflow .udb/.21000 ASCII or XML cards to OPMS v1 JSON.",
    )
    parser.add_argument("input", help="Path to .udb or .21000 file.")
    parser.add_argument("-o", "--output", default=None, help="Output OPMS JSON path (prints to stdout if omitted).")
    parser.add_argument("--no-validate", action="store_true", help="Skip OPMS physics validation.")
    args = parser.parse_args(argv)

    doc = import_udb_file(args.input, args.output, validate=not args.no_validate)
    if args.output is None:
        print(json.dumps(doc, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
