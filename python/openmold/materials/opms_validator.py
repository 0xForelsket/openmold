"""OPMS v1 material schema & physics-sanity validator (strict SI units)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TAIT_C: float = 0.0894


@dataclass
class ValidationResult:
    """Result of validating an OPMS v1 material definition."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def eval_cross_wlf(
    shear_rate: np.ndarray | float,
    T: np.ndarray | float,
    p: np.ndarray | float,
    params: Mapping[str, float],
    no_flow_temp_K: float | None = None,
    eta_max: float = 1.0e7,
) -> np.ndarray:
    """Evaluate Cross-WLF viscosity eta(gamma_dot, T, p) [Pa*s] matching C++ opms.hpp."""
    gd = np.maximum(np.asarray(shear_rate, dtype=np.float64), 0.0)
    T_arr = np.asarray(T, dtype=np.float64)
    p_eff = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    gd, T_arr, p_eff = np.broadcast_arrays(gd, T_arr, p_eff)

    n = float(params["n"])
    tau_star = float(params["tau_star"])
    D1 = float(params["D1"])
    D2 = float(params["D2"])
    D3 = float(params.get("D3", 0.0))
    A1 = float(params["A1"])
    A2_tilde = float(params["A2_tilde"])

    T_star = D2 + D3 * p_eff
    A2 = A2_tilde + D3 * p_eff
    dT = T_arr - T_star
    wlf_denom = A2 + dT

    eta0 = np.full_like(T_arr, eta_max, dtype=np.float64)
    valid_denom = wlf_denom > 1e-6
    if np.any(valid_denom):
        wlf_arg = np.where(valid_denom, -A1 * dT / np.where(valid_denom, wlf_denom, 1.0), 100.0)
        in_range = valid_denom & (wlf_arg < 100.0)
        clamped = np.clip(wlf_arg, -200.0, 100.0)
        eta0 = np.where(in_range, D1 * np.exp(clamped), eta_max)

    if tau_star > 0.0:
        ratio = np.where(gd > 0.0, (eta0 * gd) / tau_star, 0.0)
        eta = eta0 / (1.0 + np.power(ratio, 1.0 - n))
    else:
        eta = eta0

    eta = np.clip(eta, 1e-9, eta_max)
    if no_flow_temp_K is not None:
        eta = np.where(T_arr <= float(no_flow_temp_K), eta_max, eta)
    return eta


def eval_castro_macosko(
    shear_rate: np.ndarray | float,
    T: np.ndarray | float,
    alpha: np.ndarray | float,
    params: Mapping[str, float],
    eta_max: float = 1.0e7,
) -> np.ndarray:
    """Evaluate Castro-Macosko thermoset viscosity eta(gamma_dot, T, alpha) [Pa*s]."""
    gd = np.maximum(np.asarray(shear_rate, dtype=np.float64), 0.0)
    T_eff = np.maximum(np.asarray(T, dtype=np.float64), 1.0)
    a_arr = np.maximum(np.asarray(alpha, dtype=np.float64), 0.0)
    gd, T_eff, a_arr = np.broadcast_arrays(gd, T_eff, a_arr)

    n = float(params["n"])
    tau_star = float(params["tau_star"])
    B = float(params["B"])
    Tb = float(params["Tb"])
    alpha_g = float(params["alpha_g"])
    C1 = float(params["C1"])
    C2 = float(params["C2"])

    gelled = a_arr >= (alpha_g - 1e-6)
    safe_a = np.where(gelled, 0.0, a_arr)
    exp_arg = np.minimum(Tb / T_eff, 100.0)
    eta0 = B * np.exp(exp_arg)

    if tau_star > 0.0:
        ratio = np.where(gd > 0.0, (eta0 * gd) / tau_star, 0.0)
        denom = 1.0 + np.power(ratio, 1.0 - n)
    else:
        denom = 1.0

    gel_factor = np.power(alpha_g / (alpha_g - safe_a), C1 + C2 * safe_a)
    eta = (eta0 / denom) * gel_factor
    eta = np.where(gelled, eta_max, np.clip(eta, 1e-9, eta_max))
    return eta


def eval_power_law(
    shear_rate: np.ndarray | float,
    params: Mapping[str, float],
    eta_max: float = 1.0e7,
) -> np.ndarray:
    """Evaluate Power-Law viscosity eta(gamma_dot) = K * gamma_dot^(n - 1) [Pa*s]."""
    gd = np.maximum(np.asarray(shear_rate, dtype=np.float64), 1e-12)
    K = float(params.get("K", params.get("pl_K", 1000.0)))
    n = float(params.get("n", params.get("pl_n", 1.0)))
    if n == 1.0:
        return np.full_like(gd, max(K, 1e-9), dtype=np.float64)
    return np.clip(K * np.power(gd, n - 1.0), 1e-9, eta_max)


def eval_tait_specific_volume(
    T: np.ndarray | float,
    p: np.ndarray | float,
    params: Mapping[str, float],
) -> np.ndarray:
    """Evaluate 2-domain Modified Tait specific volume v(T, p) [m^3/kg]."""
    T_arr = np.asarray(T, dtype=np.float64)
    p_eff = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    T_arr, p_eff = np.broadcast_arrays(T_arr, p_eff)

    b5 = float(params["b5"])
    b6 = float(params["b6"])
    b1m = float(params["b1m"])
    b2m = float(params["b2m"])
    b3m = float(params["b3m"])
    b4m = float(params["b4m"])
    b1s = float(params["b1s"])
    b2s = float(params["b2s"])
    b3s = float(params["b3s"])
    b4s = float(params["b4s"])
    b7 = float(params.get("b7", 0.0))
    b8 = float(params.get("b8", 0.0))
    b9 = float(params.get("b9", 0.0))

    T_t = b5 + b6 * p_eff
    T_bar = T_arr - b5
    is_melt = T_arr > T_t

    v0_m = b1m + b2m * T_bar
    B_m = np.maximum(b3m * np.exp(np.clip(-b4m * T_bar, -50.0, 50.0)), 1.0)
    v_m = v0_m * (1.0 - TAIT_C * np.log(1.0 + p_eff / B_m))

    v0_s = b1s + b2s * T_bar
    B_s = np.maximum(b3s * np.exp(np.clip(-b4s * T_bar, -50.0, 50.0)), 1.0)
    vt_s = b7 * np.exp(np.clip(b8 * T_bar - b9 * p_eff, -100.0, 50.0)) if b7 != 0.0 else 0.0
    v_s = v0_s * (1.0 - TAIT_C * np.log(1.0 + p_eff / B_s)) + vt_s

    return np.where(is_melt, v_m, v_s)


def eval_tait_dv_dp(
    T: np.ndarray | float,
    p: np.ndarray | float,
    params: Mapping[str, float],
) -> np.ndarray:
    """Analytical isothermal derivative (dv/dp)_T [m^3 / (kg * Pa)] for 2-domain Tait."""
    T_arr = np.asarray(T, dtype=np.float64)
    p_eff = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    T_arr, p_eff = np.broadcast_arrays(T_arr, p_eff)

    b5 = float(params["b5"])
    b6 = float(params["b6"])
    b1m = float(params["b1m"])
    b2m = float(params["b2m"])
    b3m = float(params["b3m"])
    b4m = float(params["b4m"])
    b1s = float(params["b1s"])
    b2s = float(params["b2s"])
    b3s = float(params["b3s"])
    b4s = float(params["b4s"])
    b7 = float(params.get("b7", 0.0))
    b8 = float(params.get("b8", 0.0))
    b9 = float(params.get("b9", 0.0))

    T_t = b5 + b6 * p_eff
    T_bar = T_arr - b5
    is_melt = T_arr > T_t

    v0_m = b1m + b2m * T_bar
    B_m = np.maximum(b3m * np.exp(np.clip(-b4m * T_bar, -50.0, 50.0)), 1.0)
    dv_dp_m = -(v0_m * TAIT_C) / (B_m + p_eff)

    v0_s = b1s + b2s * T_bar
    B_s = np.maximum(b3s * np.exp(np.clip(-b4s * T_bar, -50.0, 50.0)), 1.0)
    if b7 != 0.0:
        vt_s = b7 * np.exp(np.clip(b8 * T_bar - b9 * p_eff, -100.0, 50.0))
        dvt_dp_s = -b9 * vt_s
    else:
        dvt_dp_s = 0.0
    dv_dp_s = -(v0_s * TAIT_C) / (B_s + p_eff) + dvt_dp_s

    return np.where(is_melt, dv_dp_m, dv_dp_s)


def eval_thermal_table(
    T: np.ndarray | float,
    table: Sequence[Sequence[float]],
) -> np.ndarray:
    """Evaluate piecewise-linear thermal property table with constant endpoint clamping."""
    pts = sorted([(float(row[0]), float(row[1])) for row in table], key=lambda x: x[0])
    T_pts = np.array([p[0] for p in pts], dtype=np.float64)
    V_pts = np.array([p[1] for p in pts], dtype=np.float64)
    return np.interp(np.asarray(T, dtype=np.float64), T_pts, V_pts)


def validate_opms_dict(data: Mapping[str, Any]) -> ValidationResult:
    """Validate an OPMS v1 dictionary for schema conformance and physical thermodynamic sanity."""
    errors: list[str] = []
    warnings: list[str] = []
    summary: dict[str, Any] = {}

    if not isinstance(data, Mapping):
        return ValidationResult(valid=False, errors=["OPMS document must be a JSON object."])

    # 1. Schema version & top-level structure
    if data.get("schema_version") != "opms.v1":
        errors.append(f"Expected schema_version 'opms.v1', got {data.get('schema_version')!r}.")

    for req_section in ("metadata", "rheology", "pvt", "thermal", "processing_window"):
        if req_section not in data or not isinstance(data[req_section], Mapping):
            errors.append(f"Missing or invalid required section '{req_section}'.")

    if errors:
        return ValidationResult(valid=False, errors=errors, warnings=warnings, summary=summary)

    meta = data["metadata"]
    summary["id"] = meta.get("id", "<unknown>")
    summary["family"] = meta.get("family", "<unknown>")
    for req_meta in ("id", "family", "source", "validation_status"):
        if not isinstance(meta.get(req_meta), str) or not meta[req_meta].strip():
            errors.append(f"metadata.{req_meta} must be a non-empty string.")

    # 2. Processing window
    proc = data["processing_window"]
    T_min_check = 293.15
    T_max_check = 573.15
    for key in ("melt_temp_K", "mold_temp_K"):
        rng = proc.get(key)
        if not (isinstance(rng, Sequence) and not isinstance(rng, (str, bytes)) and len(rng) == 2
                and _is_real_number(rng[0]) and _is_real_number(rng[1])):
            errors.append(f"processing_window.{key} must be a 2-element numeric [min_K, max_K] array.")
        else:
            lo, hi = float(rng[0]), float(rng[1])
            if lo <= 0.0 or hi <= 0.0 or lo > hi:
                errors.append(f"processing_window.{key} has invalid range [{lo}, {hi}].")
            else:
                T_max_check = max(T_max_check, hi + 20.0)
    eject_T = proc.get("eject_temp_K")
    if not _is_real_number(eject_T) or float(eject_T) <= 0.0:
        errors.append("processing_window.eject_temp_K must be a positive number.")

    # 3. Thermal tables
    thermal = data["thermal"]
    for tkey, label in (("cp_table_J_kgK", "cp"), ("k_table_W_mK", "k")):
        tbl = thermal.get(tkey)
        if not isinstance(tbl, Sequence) or isinstance(tbl, (str, bytes)) or len(tbl) == 0:
            errors.append(f"thermal.{tkey} must be a non-empty list of [T_K, {label}] pairs.")
            continue
        prev_T = -1.0
        bad_table = False
        for idx, pt in enumerate(tbl):
            if not (isinstance(pt, Sequence) and not isinstance(pt, (str, bytes)) and len(pt) == 2
                    and _is_real_number(pt[0]) and _is_real_number(pt[1])):
                errors.append(f"thermal.{tkey}[{idx}] must be a numeric [T_K, val] pair.")
                bad_table = True
                break
            t_val, p_val = float(pt[0]), float(pt[1])
            if t_val <= 0.0:
                errors.append(f"thermal.{tkey}[{idx}] temperature {t_val} K must be > 0.")
                bad_table = True
            if p_val <= 0.0:
                errors.append(f"thermal.{tkey}[{idx}] {label}={p_val} must be > 0.")
                bad_table = True
            if t_val <= prev_T:
                warnings.append(f"thermal.{tkey} is not strictly ascending at index {idx}.")
            prev_T = t_val
        if not bad_table:
            T_grid = np.linspace(T_min_check, T_max_check, 50)
            vals = eval_thermal_table(T_grid, tbl)
            if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
                errors.append(f"thermal.{tkey} evaluates to non-positive or non-finite values.")
            summary[f"{label}_range"] = [float(np.min(vals)), float(np.max(vals))]

    # 4. Rheology model & physics checks
    rheo = data["rheology"]
    rheo_model = rheo.get("model")
    rparams = rheo.get("params")
    summary["rheology_model"] = rheo_model
    if not isinstance(rparams, Mapping):
        errors.append("rheology.params must be an object.")
    elif rheo_model == "cross_wlf":
        req = ("n", "tau_star", "D1", "D2", "D3", "A1", "A2_tilde")
        missing = [k for k in req if not _is_real_number(rparams.get(k))]
        if missing:
            errors.append(f"Missing or non-numeric Cross-WLF params: {missing}.")
        else:
            n_val = float(rparams["n"])
            if not (0.0 < n_val <= 1.0):
                errors.append(f"Cross-WLF n={n_val} must satisfy 0 < n <= 1 for shear-thinning.")
            for pos_k in ("tau_star", "D1", "D2", "A1", "A2_tilde"):
                if float(rparams[pos_k]) <= 0.0:
                    errors.append(f"Cross-WLF {pos_k}={rparams[pos_k]} must be > 0.")
            if float(rparams["D3"]) < 0.0:
                errors.append(f"Cross-WLF D3={rparams['D3']} must be >= 0.")

            no_flow = rheo.get("no_flow_temp_K")
            if no_flow is not None and (not _is_real_number(no_flow) or float(no_flow) <= 0.0):
                errors.append("rheology.no_flow_temp_K must be positive.")
                no_flow = None
            eta_max = float(rheo.get("eta_max_Pa_s", 1.0e7))
            if eta_max <= 0.0:
                errors.append("rheology.eta_max_Pa_s must be > 0.")

            if not errors:
                # Sweep T in [T_amb, T_max], p in [0, 150 MPa], gamma_dot in [0.1, 1e5]
                gd_grid = np.logspace(-1, 5, 25)
                T_grid = np.linspace(T_min_check, T_max_check, 20)
                p_grid = np.array([0.0, 5.0e7, 1.5e8])
                GD, TT, PP = np.meshgrid(gd_grid, T_grid, p_grid, indexing="ij")
                eta = eval_cross_wlf(GD, TT, PP, rparams, no_flow_temp_K=no_flow, eta_max=eta_max)
                if not np.all(np.isfinite(eta)) or np.any(eta <= 0.0):
                    errors.append("Cross-WLF viscosity is non-positive or non-finite on operating grid.")
                # Shear-thinning: d(eta)/d(gamma_dot) <= 0 along axis 0
                d_eta = np.diff(eta, axis=0)
                if np.any(d_eta > 1e-10 * np.maximum(eta[:-1], 1.0)):
                    errors.append("Cross-WLF violates shear-thinning monotonicity d(eta)/d(gamma_dot) <= 0.")
                summary["eta_min_Pa_s"] = float(np.min(eta))
                summary["eta_max_eval_Pa_s"] = float(np.max(eta))

    elif rheo_model == "castro_macosko":
        req = ("n", "tau_star", "B", "Tb", "alpha_g", "C1", "C2")
        missing = [k for k in req if not _is_real_number(rparams.get(k))]
        if missing:
            errors.append(f"Missing or non-numeric Castro-Macosko params: {missing}.")
        else:
            n_val = float(rparams["n"])
            alpha_g = float(rparams["alpha_g"])
            if not (0.0 < n_val <= 1.0):
                errors.append(f"Castro-Macosko n={n_val} must satisfy 0 < n <= 1.")
            for pos_k in ("tau_star", "B", "Tb"):
                if float(rparams[pos_k]) <= 0.0:
                    errors.append(f"Castro-Macosko {pos_k}={rparams[pos_k]} must be > 0.")
            if not (0.0 < alpha_g <= 1.0):
                errors.append(f"Castro-Macosko alpha_g={alpha_g} must satisfy 0 < alpha_g <= 1.")
            if float(rparams["C1"]) < 0.0 or float(rparams["C2"]) < 0.0:
                errors.append("Castro-Macosko C1 and C2 must be >= 0.")

            eta_max = float(rheo.get("eta_max_Pa_s", 1.0e7))
            if not errors:
                gd_grid = np.logspace(-1, 5, 25)
                T_grid = np.linspace(T_min_check, T_max_check, 15)
                alpha_grid = np.linspace(0.0, 0.9 * alpha_g, 8)
                GD, TT, AA = np.meshgrid(gd_grid, T_grid, alpha_grid, indexing="ij")
                eta = eval_castro_macosko(GD, TT, AA, rparams, eta_max=eta_max)
                if not np.all(np.isfinite(eta)) or np.any(eta <= 0.0):
                    errors.append("Castro-Macosko viscosity is non-positive or non-finite.")
                d_eta = np.diff(eta, axis=0)
                if np.any(d_eta > 1e-10 * np.maximum(eta[:-1], 1.0)):
                    errors.append("Castro-Macosko violates shear-thinning d(eta)/d(gamma_dot) <= 0.")
                # Cure thickening: d(eta)/d(alpha) >= 0
                d_eta_a = np.diff(eta, axis=2)
                if np.any(d_eta_a < -1e-10 * np.maximum(eta[:, :, :-1], 1.0)):
                    errors.append("Castro-Macosko violates cure thickening d(eta)/d(alpha) >= 0.")
                summary["eta_min_Pa_s"] = float(np.min(eta))
                summary["eta_max_eval_Pa_s"] = float(np.max(eta))

    elif rheo_model == "power_law":
        K = rparams.get("K", rparams.get("pl_K"))
        n_val = rparams.get("n", rparams.get("pl_n"))
        if not _is_real_number(K) or float(K) <= 0.0:
            errors.append("Power-law K must be > 0.")
        if not _is_real_number(n_val) or not (0.0 < float(n_val) <= 1.0):
            errors.append("Power-law n must satisfy 0 < n <= 1.")
    else:
        errors.append(f"Unsupported rheology.model {rheo_model!r}.")

    # 5. pvT (2-domain Modified Tait) & positive bulk modulus dv/dp < 0
    pvt = data["pvt"]
    pvt_model = pvt.get("model")
    pparams = pvt.get("params")
    if pvt_model != "modified_tait_2domain":
        errors.append(f"Unsupported pvt.model {pvt_model!r}; expected 'modified_tait_2domain'.")
    elif not isinstance(pparams, Mapping):
        errors.append("pvt.params must be an object.")
    else:
        req_pvt = ("b5", "b6", "b1m", "b2m", "b3m", "b4m", "b1s", "b2s", "b3s", "b4s")
        missing = [k for k in req_pvt if not _is_real_number(pparams.get(k))]
        if missing:
            errors.append(f"Missing or non-numeric Tait pvT params: {missing}.")
        else:
            for pos_k in ("b5", "b1m", "b3m", "b1s", "b3s"):
                if float(pparams[pos_k]) <= 0.0:
                    errors.append(f"Tait {pos_k}={pparams[pos_k]} must be > 0.")
            for nn_k in ("b6", "b2m", "b4m", "b2s", "b4s"):
                if float(pparams[nn_k]) < 0.0:
                    errors.append(f"Tait {nn_k}={pparams[nn_k]} must be >= 0.")
            for opt_k in ("b7", "b8", "b9"):
                if opt_k in pparams and (not _is_real_number(pparams[opt_k]) or float(pparams[opt_k]) < 0.0):
                    errors.append(f"Tait {opt_k}={pparams[opt_k]} must be a non-negative number.")

            if not any("Tait" in e for e in errors):
                T_grid = np.linspace(T_min_check, T_max_check, 35)
                p_grid = np.linspace(0.0, 1.5e8, 25)
                TT, PP = np.meshgrid(T_grid, p_grid, indexing="ij")
                v = eval_tait_specific_volume(TT, PP, pparams)
                dv_dp = eval_tait_dv_dp(TT, PP, pparams)
                if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
                    errors.append("Tait specific volume v(T, p) is non-positive or non-finite.")
                if not np.all(np.isfinite(dv_dp)) or np.any(dv_dp >= 0.0):
                    errors.append("Tait pvT violates positive bulk modulus (dv/dp < 0).")
                # Also check discrete monotonicity along pressure axis (dv < 0 as p increases)
                dv_step = np.diff(v, axis=1)
                if np.any(dv_step >= 0.0):
                    errors.append("Tait specific volume is not strictly decreasing with pressure.")
                rho = 1.0 / np.maximum(v, 1e-9)
                summary["density_range_kg_m3"] = [float(np.min(rho)), float(np.max(rho))]
                summary["max_dv_dp"] = float(np.max(dv_dp))

    # 6. Optional mechanics positivity / positive-definite elasticity check
    if "mechanics" in data and data["mechanics"] is not None:
        mech = data["mechanics"]
        if not isinstance(mech, Mapping):
            errors.append("mechanics must be an object or null.")
        else:
            mat = mech.get("matrix")
            if isinstance(mat, Mapping):
                E_Pa = mat.get("E_Pa")
                nu = mat.get("nu")
                if not _is_real_number(E_Pa) or float(E_Pa) <= 0.0:
                    errors.append("mechanics.matrix.E_Pa must be > 0.")
                if not _is_real_number(nu) or not (-1.0 < float(nu) < 0.5):
                    errors.append("mechanics.matrix.nu must satisfy -1 < nu < 0.5 for positive-definite elasticity.")
            fib = mech.get("fiber")
            if isinstance(fib, Mapping):
                for fk in ("E1_Pa", "E2_Pa"):
                    if fk in fib and (not _is_real_number(fib[fk]) or float(fib[fk]) <= 0.0):
                        errors.append(f"mechanics.fiber.{fk} must be > 0.")

    return ValidationResult(
        valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def validate_opms_file(path: str | Path) -> ValidationResult:
    """Load and validate an OPMS v1 JSON file from disk."""
    p = Path(path)
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        return ValidationResult(valid=False, errors=[f"Failed to read/parse '{p}': {exc}"])
    return validate_opms_dict(data)


def validate_directory(directory: str | Path) -> dict[str, ValidationResult]:
    """Validate every *.json resin file in a directory."""
    d = Path(directory)
    results: dict[str, ValidationResult] = {}
    for fp in sorted(d.glob("*.json")):
        results[fp.name] = validate_opms_file(fp)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="openmold-validate-opms",
        description="Validate OPMS v1 resin JSON files for schema conformance and physics sanity.",
    )
    parser.add_argument("paths", nargs="+", help="OPMS JSON files or directories to validate.")
    args = parser.parse_args(argv)

    all_ok = True
    for raw in args.paths:
        p = Path(raw)
        targets = sorted(p.glob("*.json")) if p.is_dir() else [p]
        for fp in targets:
            res = validate_opms_file(fp)
            status = "PASS" if res.valid else "FAIL"
            print(f"[{status}] {fp}")
            for w in res.warnings:
                print(f"  WARN: {w}")
            for e in res.errors:
                print(f"  ERROR: {e}")
            if not res.valid:
                all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
