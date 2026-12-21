"""Experimental curve-fitting toolkit (openmold-fit) for Cross-WLF and 2-Domain Modified Tait.

Uses a pure-NumPy damped Levenberg-Marquardt nonlinear least-squares solver with box
constraints (optional SciPy acceleration is not required).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .opms_validator import (
    TAIT_C,
    eval_cross_wlf,
    eval_tait_dv_dp,
    eval_tait_specific_volume,
)


@dataclass
class FitResult:
    """Summary of a constitutive model parameter fit."""

    model: str
    params: dict[str, float]
    rms_rel_error: float
    max_rel_error: float
    r_squared: float
    iterations: int
    converged: bool
    physics_valid: bool


def _levenberg_marquardt(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_iter: int = 200,
    ftol: float = 1e-11,
    xtol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Box-constrained damped Levenberg-Marquardt solver in pure NumPy."""
    x = np.clip(np.asarray(x0, dtype=np.float64), lower, upper)
    r = residual_fn(x)
    cost = 0.5 * float(np.dot(r, r))
    lam = 1e-3
    n = x.size
    m = r.size
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        J = np.empty((m, n), dtype=np.float64)
        for j in range(n):
            h = max(1e-6 * abs(x[j]), 1e-7)
            xp = x.copy()
            xm = x.copy()
            if x[j] + h <= upper[j] and x[j] - h >= lower[j]:
                xp[j] = x[j] + h
                xm[j] = x[j] - h
                J[:, j] = (residual_fn(xp) - residual_fn(xm)) / (2.0 * h)
            elif x[j] + h <= upper[j]:
                xp[j] = x[j] + h
                J[:, j] = (residual_fn(xp) - r) / h
            else:
                xm[j] = max(lower[j], x[j] - h)
                step = x[j] - xm[j]
                J[:, j] = (r - residual_fn(xm)) / max(step, 1e-12)

        JtJ = J.T @ J
        g = J.T @ r
        if np.linalg.norm(g, ord=np.inf) < 1e-12:
            converged = True
            break

        diag = np.maximum(np.diag(JtJ), 1e-8)
        accepted = False
        for _ in range(14):
            A = JtJ + lam * np.diag(diag)
            try:
                dx = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                dx, *_ = np.linalg.lstsq(A, -g, rcond=None)
            x_new = np.clip(x + dx, lower, upper)
            step_norm = float(np.linalg.norm(x_new - x))
            if step_norm == 0.0:
                lam = min(lam * 5.0, 1e12)
                continue
            r_new = residual_fn(x_new)
            cost_new = 0.5 * float(np.dot(r_new, r_new))
            if np.isfinite(cost_new) and cost_new < cost:
                rel_improv = (cost - cost_new) / max(cost, 1e-30)
                x = x_new
                r = r_new
                cost = cost_new
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                if rel_improv < ftol or step_norm < xtol * (1.0 + float(np.linalg.norm(x))):
                    converged = True
                break
            lam = min(lam * 5.0, 1e12)

        if converged:
            break
        if not accepted and lam >= 1e12:
            converged = True
            break

    return x, r, iters, converged


def _estimate_cross_wlf_initial(
    gd: np.ndarray,
    T: np.ndarray,
    eta: np.ndarray,
    D2_fixed: float | None,
    A2_tilde: float,
) -> tuple[float, float, float, float, float]:
    """Heuristic initial guess (n, log10_tau_star, log10_D1, D2, A1) from rheometer data."""
    # Estimate power-law index n from upper half of shear rates at median temperature
    unique_T = np.unique(np.round(T, 3))
    slopes = []
    for t_val in unique_T:
        mask = np.abs(T - t_val) < 1.0
        if np.sum(mask) >= 3:
            g_sub = gd[mask]
            e_sub = eta[mask]
            hi = g_sub >= np.median(g_sub)
            if np.sum(hi) >= 2 and np.ptp(np.log10(g_sub[hi])) > 0.3:
                slope = np.polyfit(np.log10(g_sub[hi]), np.log10(e_sub[hi]), 1)[0]
                slopes.append(slope + 1.0)
    n_init = float(np.clip(np.median(slopes) if slopes else 0.3, 0.1, 0.85))

    # Estimate tau_star from characteristic shear stress near mid shear-rate
    stresses = eta * gd
    tau_init = float(np.clip(np.percentile(stresses, 40), 1e3, 5e5))
    log10_tau = float(np.log10(tau_init))

    D2_init = float(D2_fixed) if D2_fixed is not None else float(np.clip(np.min(T) - 110.0, 220.0, np.min(T) - 25.0))
    A1_init = 25.0

    # Match D1 to low-shear points at median temperature
    low_mask = gd <= np.percentile(gd, 25)
    T_ref = float(np.median(T[low_mask]))
    eta_ref = float(np.median(eta[low_mask]))
    dT = max(T_ref - D2_init, 10.0)
    wlf_term = -A1_init * dT / (A2_tilde + dT)
    log10_D1 = float(np.clip(np.log10(max(eta_ref, 1.0)) - wlf_term / np.log(10.0), 6.0, 16.0))
    return n_init, log10_tau, log10_D1, D2_init, A1_init


def fit_cross_wlf(
    shear_rate: Sequence[float] | np.ndarray,
    T: Sequence[float] | np.ndarray,
    eta: Sequence[float] | np.ndarray,
    p: Sequence[float] | np.ndarray | None = None,
    *,
    D2: float | None = None,
    A2_tilde: float = 51.6,
    fit_D3: bool = False,
    max_iter: int = 250,
) -> FitResult:
    """Fit Cross-WLF viscosity parameters from (shear_rate [1/s], T [K], eta [Pa*s]) data."""
    gd = np.asarray(shear_rate, dtype=np.float64).ravel()
    T_arr = np.asarray(T, dtype=np.float64).ravel()
    eta_obs = np.asarray(eta, dtype=np.float64).ravel()
    p_arr = np.zeros_like(gd) if p is None else np.asarray(p, dtype=np.float64).ravel()

    if not (gd.size == T_arr.size == eta_obs.size == p_arr.size):
        raise ValueError("shear_rate, T, eta, and p must have identical lengths.")
    if gd.size < 5:
        raise ValueError("At least 5 data points are required to fit Cross-WLF.")
    if np.any(gd <= 0.0) or np.any(T_arr <= 0.0) or np.any(eta_obs <= 0.0):
        raise ValueError("shear_rate, T, and eta must all be strictly positive.")

    log_eta_obs = np.log(eta_obs)
    fit_D2 = D2 is None
    has_p_var = fit_D3 and (np.ptp(p_arr) > 1e4)

    n0, ltau0, lD10, D20, A10 = _estimate_cross_wlf_initial(gd, T_arr, eta_obs, D2, A2_tilde)

    def unpack(x: np.ndarray) -> dict[str, float]:
        idx = 0
        n_v = float(x[idx]); idx += 1
        tau_v = float(10.0 ** x[idx]); idx += 1
        D1_v = float(10.0 ** x[idx]); idx += 1
        A1_v = float(x[idx]); idx += 1
        if fit_D2:
            D2_v = float(x[idx]); idx += 1
        else:
            D2_v = float(D2)
        if has_p_var:
            D3_v = float(x[idx]); idx += 1
        else:
            D3_v = 0.0
        return {
            "n": n_v,
            "tau_star": tau_v,
            "D1": D1_v,
            "D2": D2_v,
            "D3": D3_v,
            "A1": A1_v,
            "A2_tilde": float(A2_tilde),
        }

    def residual_fn(x: np.ndarray) -> np.ndarray:
        params = unpack(x)
        eta_pred = eval_cross_wlf(gd, T_arr, p_arr, params, no_flow_temp_K=None, eta_max=1e15)
        return np.log(np.maximum(eta_pred, 1e-12)) - log_eta_obs

    # Bounds
    lo_list = [0.05, 2.0, 4.0, 5.0]
    hi_list = [0.99, 7.0, 18.0, 65.0]
    if fit_D2:
        lo_list.append(180.0)
        hi_list.append(float(np.min(T_arr)) - 5.0)
    if has_p_var:
        lo_list.append(0.0)
        hi_list.append(1e-5)
    lower = np.array(lo_list, dtype=np.float64)
    upper = np.array(hi_list, dtype=np.float64)

    # Multi-start seeds
    seeds = [
        (n0, ltau0, lD10, A10, D20),
        (0.28, 4.7, 11.2, 25.5, D20),
        (0.35, 4.2, 12.5, 28.0, max(220.0, float(np.min(T_arr)) - 140.0)),
        (0.22, 5.3, 10.5, 22.0, max(220.0, float(np.min(T_arr)) - 80.0)),
    ]

    best_cost = float("inf")
    best_x = None
    best_iters = 0
    best_conv = False

    for sn, sltau, slD1, sA1, sD2 in seeds:
        x_start = [sn, sltau, slD1, sA1]
        if fit_D2:
            x_start.append(sD2)
        if has_p_var:
            x_start.append(1e-7)
        x_opt, r_opt, iters, conv = _levenberg_marquardt(
            residual_fn, np.array(x_start, dtype=np.float64), lower, upper, max_iter=max_iter
        )
        c = 0.5 * float(np.dot(r_opt, r_opt))
        if c < best_cost:
            best_cost = c
            best_x = x_opt
            best_iters = iters
            best_conv = conv

    assert best_x is not None
    fitted = unpack(best_x)
    eta_pred = eval_cross_wlf(gd, T_arr, p_arr, fitted, no_flow_temp_K=None, eta_max=1e15)
    rel_err = (eta_pred - eta_obs) / eta_obs
    rms_rel = float(np.sqrt(np.mean(rel_err ** 2)))
    max_rel = float(np.max(np.abs(rel_err)))

    ss_res = float(np.sum((np.log(eta_pred) - log_eta_obs) ** 2))
    ss_tot = float(np.sum((log_eta_obs - np.mean(log_eta_obs)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

    # Physics check: positive eta and shear-thinning monotonicity
    gd_test = np.logspace(-1, 5, 20)
    T_test = np.linspace(float(np.min(T_arr)), float(np.max(T_arr)), 6)
    GD, TT = np.meshgrid(gd_test, T_test, indexing="ij")
    eta_chk = eval_cross_wlf(GD, TT, 0.0, fitted, no_flow_temp_K=None, eta_max=1e15)
    phys_ok = (
        0.0 < fitted["n"] <= 1.0
        and fitted["tau_star"] > 0.0
        and fitted["D1"] > 0.0
        and bool(np.all(eta_chk > 0.0))
        and bool(np.all(np.diff(eta_chk, axis=0) <= 1e-10 * np.maximum(eta_chk[:-1], 1.0)))
    )

    return FitResult(
        model="cross_wlf",
        params=fitted,
        rms_rel_error=rms_rel,
        max_rel_error=max_rel,
        r_squared=r2,
        iterations=best_iters,
        converged=best_conv,
        physics_valid=phys_ok,
    )


def _estimate_tait_transition(T: np.ndarray, p: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Estimate (b5, b6) transition temperature line T_t(p) = b5 + b6 * p from pvT data."""
    p_min = float(np.min(p))
    p_span = max(float(np.ptp(p)), 1.0)
    low_p_mask = p <= (p_min + 0.05 * p_span)
    T_lo = T[low_p_mask]
    v_lo = v[low_p_mask]

    def find_kink(t_iso: np.ndarray, v_iso: np.ndarray) -> float:
        order = np.argsort(t_iso)
        ts, vs = t_iso[order], v_iso[order]
        if ts.size < 6:
            return float(np.median(ts))
        best_sse = float("inf")
        best_t = float(np.median(ts))
        for k in range(2, ts.size - 2):
            tk = 0.5 * (ts[k - 1] + ts[k])
            t1, v1 = ts[:k], vs[:k]
            t2, v2 = ts[k:], vs[k:]
            if np.ptp(t1) < 1e-6 or np.ptp(t2) < 1e-6:
                continue
            p1 = np.polyfit(t1, v1, 1)
            p2 = np.polyfit(t2, v2, 1)
            sse = float(np.sum((np.polyval(p1, t1) - v1) ** 2) + np.sum((np.polyval(p2, t2) - v2) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_t = tk
        return best_t

    b5_est = find_kink(T_lo, v_lo)
    b6_est = 1.8e-7
    if p_span > 2e7:
        hi_p_mask = p >= (np.max(p) - 0.05 * p_span)
        if np.sum(hi_p_mask) >= 6:
            T_hi_kink = find_kink(T[hi_p_mask], v[hi_p_mask])
            dp = float(np.mean(p[hi_p_mask]) - np.mean(p[low_p_mask]))
            if dp > 1e6 and T_hi_kink > b5_est:
                b6_est = float(np.clip((T_hi_kink - b5_est) / dp, 0.0, 5e-7))
    return b5_est, b6_est


def _init_tait_domain_params(
    T: np.ndarray, p: np.ndarray, v: np.ndarray, b5: float, b6: float, semi_crystalline: bool
) -> dict[str, float]:
    """Analytical stage-wise initial guess for Tait melt & solid parameters."""
    T_t = b5 + b6 * p
    T_bar = T - b5
    melt = T > T_t
    solid = ~melt

    def fit_branch(mask: np.ndarray, is_solid_sc: bool) -> tuple[float, float, float, float]:
        if np.sum(mask) < 3:
            return 9.5e-4, 4.0e-7, 1.8e8, 3.0e-3
        tb = T_bar[mask]
        pm = p[mask]
        vm = v[mask]
        p_low = pm <= (np.min(pm) + 0.05 * max(float(np.ptp(pm)), 1.0))
        if np.sum(p_low) >= 2:
            tb_l, vm_l = tb[p_low], vm[p_low]
            if is_solid_sc and tb_l.size >= 4:
                # Use coldest half away from crystallization step
                order = np.argsort(tb_l)
                half = max(2, tb_l.size // 2)
                tb_l, vm_l = tb_l[order[:half]], vm_l[order[:half]]
            if np.ptp(tb_l) > 1e-6:
                slope, intercept = np.polyfit(tb_l, vm_l, 1)
                b1 = float(max(intercept, 1e-4))
                b2 = float(max(slope, 1e-9))
            else:
                b1, b2 = float(np.mean(vm_l)), 3.0e-7
        else:
            b1, b2 = float(np.mean(vm)), 4.0e-7

        # Estimate b3, b4 from higher-pressure points
        hi_p = pm > max(1e7, float(np.min(pm)) + 1e7)
        if np.sum(hi_p) >= 2:
            tb_h, pm_h, vm_h = tb[hi_p], pm[hi_p], vm[hi_p]
            v0_h = np.maximum(b1 + b2 * tb_h, 1e-5)
            ratio = np.clip((1.0 - vm_h / v0_h) / TAIT_C, 1e-4, 5.0)
            denom = np.exp(ratio) - 1.0
            valid = denom > 1e-6
            if np.sum(valid) >= 2:
                B_est = pm_h[valid] / denom[valid]
                pos = B_est > 1e5
                if np.sum(pos) >= 2 and np.ptp(tb_h[valid][pos]) > 1.0:
                    s, ic = np.polyfit(tb_h[valid][pos], np.log(B_est[pos]), 1)
                    b3 = float(np.clip(np.exp(ic), 1e7, 2e9))
                    b4 = float(np.clip(-s, 1e-5, 2e-2))
                    return b1, b2, b3, b4
        return b1, b2, 1.8e8, 3.5e-3

    b1m, b2m, b3m, b4m = fit_branch(melt, False)
    b1s, b2s, b3s, b4s = fit_branch(solid, semi_crystalline)

    b7, b8, b9 = 0.0, 0.0, 0.0
    if semi_crystalline:
        b7 = float(np.clip(max(b1m - b1s, 3e-5), 1e-6, 3e-4))
        b8 = 0.05
        b9 = 1.0e-8

    return {
        "b5": b5, "b6": b6,
        "b1m": b1m, "b2m": b2m, "b3m": b3m, "b4m": b4m,
        "b1s": b1s, "b2s": b2s, "b3s": b3s, "b4s": b4s,
        "b7": b7, "b8": b8, "b9": b9,
    }


def fit_tait_2domain(
    T: Sequence[float] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    v: Sequence[float] | np.ndarray,
    *,
    semi_crystalline: bool = False,
    b5_init: float | None = None,
    b6_init: float | None = None,
    fix_transition: bool = False,
    max_iter: int = 250,
) -> FitResult:
    """Fit 2-Domain Modified Tait pvT parameters from (T [K], p [Pa], v [m^3/kg]) data."""
    T_arr = np.asarray(T, dtype=np.float64).ravel()
    p_arr = np.asarray(p, dtype=np.float64).ravel()
    v_obs = np.asarray(v, dtype=np.float64).ravel()

    if not (T_arr.size == p_arr.size == v_obs.size):
        raise ValueError("T, p, and v must have identical lengths.")
    if T_arr.size < 10:
        raise ValueError("At least 10 data points are required to fit 2-Domain Tait.")
    if np.any(T_arr <= 0.0) or np.any(p_arr < 0.0) or np.any(v_obs <= 0.0):
        raise ValueError("T > 0, p >= 0, and v > 0 are required.")

    est_b5, est_b6 = _estimate_tait_transition(T_arr, p_arr, v_obs)
    b5_0 = float(b5_init) if b5_init is not None else est_b5
    b6_0 = float(b6_init) if b6_init is not None else est_b6

    def solve_for_transition(b5_val: float, b6_val: float) -> tuple[dict[str, float], float, int, bool]:
        init = _init_tait_domain_params(T_arr, p_arr, v_obs, b5_val, b6_val, semi_crystalline)
        # Parameter vector: scaled for O(1) conditioning
        # [b1m*1e3, b2m*1e6, log10(b3m), b4m*1e3, b1s*1e3, b2s*1e6, log10(b3s), b4s*1e3 (, b7*1e4, b8*10, b9*1e8)]
        x0 = [
            init["b1m"] * 1e3, init["b2m"] * 1e6, np.log10(init["b3m"]), init["b4m"] * 1e3,
            init["b1s"] * 1e3, init["b2s"] * 1e6, np.log10(init["b3s"]), init["b4s"] * 1e3,
        ]
        lo = [0.2, 0.0, 6.5, 0.0, 0.2, 0.0, 6.5, 0.0]
        hi = [3.0, 5.0, 10.0, 20.0, 3.0, 5.0, 10.0, 20.0]
        if semi_crystalline:
            x0 += [init["b7"] * 1e4, init["b8"] * 10.0, init["b9"] * 1e8]
            lo += [0.0, 0.01, 0.0]
            hi += [5.0, 5.0, 20.0]

        def unpack(x: np.ndarray) -> dict[str, float]:
            d = {
                "b5": float(b5_val),
                "b6": float(b6_val),
                "b1m": float(x[0] * 1e-3),
                "b2m": float(x[1] * 1e-6),
                "b3m": float(10.0 ** x[2]),
                "b4m": float(x[3] * 1e-3),
                "b1s": float(x[4] * 1e-3),
                "b2s": float(x[5] * 1e-6),
                "b3s": float(10.0 ** x[6]),
                "b4s": float(x[7] * 1e-3),
                "b7": float(x[8] * 1e-4) if semi_crystalline else 0.0,
                "b8": float(x[9] * 1e-1) if semi_crystalline else 0.0,
                "b9": float(x[10] * 1e-8) if semi_crystalline else 0.0,
            }
            return d

        def res_fn(x: np.ndarray) -> np.ndarray:
            v_pred = eval_tait_specific_volume(T_arr, p_arr, unpack(x))
            return (v_pred - v_obs) / v_obs

        x_opt, r_opt, iters, conv = _levenberg_marquardt(
            res_fn, np.array(x0, dtype=np.float64), np.array(lo, dtype=np.float64),
            np.array(hi, dtype=np.float64), max_iter=max_iter
        )
        return unpack(x_opt), float(np.dot(r_opt, r_opt)), iters, conv

    best_params, best_sse, best_iters, best_conv = solve_for_transition(b5_0, b6_0)

    if not fix_transition:
        # Coordinate refinement over (b5, b6) to handle piecewise domain boundary cleanly
        T_lo_lim = float(np.min(T_arr)) + 5.0
        T_hi_lim = float(np.max(T_arr)) - 5.0
        cur_b5, cur_b6 = b5_0, b6_0
        for step_b5, step_b6 in ((10.0, 5e-8), (3.0, 2e-8), (1.0, 5e-9)):
            improved = True
            while improved:
                improved = False
                for db5 in (-step_b5, 0.0, step_b5):
                    for db6 in (-step_b6, 0.0, step_b6):
                        if db5 == 0.0 and db6 == 0.0:
                            continue
                        cand_b5 = float(np.clip(cur_b5 + db5, T_lo_lim, T_hi_lim))
                        cand_b6 = float(np.clip(cur_b6 + db6, 0.0, 6e-7))
                        p_cand, sse_cand, it_cand, conv_cand = solve_for_transition(cand_b5, cand_b6)
                        if sse_cand < best_sse * (1.0 - 1e-6):
                            best_sse = sse_cand
                            best_params = p_cand
                            best_iters += it_cand
                            best_conv = conv_cand
                            cur_b5, cur_b6 = cand_b5, cand_b6
                            improved = True

    v_pred = eval_tait_specific_volume(T_arr, p_arr, best_params)
    rel_err = (v_pred - v_obs) / v_obs
    rms_rel = float(np.sqrt(np.mean(rel_err ** 2)))
    max_rel = float(np.max(np.abs(rel_err)))

    ss_res = float(np.sum((v_pred - v_obs) ** 2))
    ss_tot = float(np.sum((v_obs - np.mean(v_obs)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)

    # Physics check: v > 0 and dv/dp < 0 over fitted operating range
    TT, PP = np.meshgrid(
        np.linspace(float(np.min(T_arr)), float(np.max(T_arr)), 20),
        np.linspace(0.0, max(float(np.max(p_arr)), 1e8), 15),
        indexing="ij",
    )
    v_chk = eval_tait_specific_volume(TT, PP, best_params)
    dv_dp_chk = eval_tait_dv_dp(TT, PP, best_params)
    phys_ok = bool(np.all(v_chk > 0.0) and np.all(dv_dp_chk < 0.0))

    return FitResult(
        model="modified_tait_2domain",
        params=best_params,
        rms_rel_error=rms_rel,
        max_rel_error=max_rel,
        r_squared=r2,
        iterations=best_iters,
        converged=best_conv,
        physics_valid=phys_ok,
    )


def _read_csv_columns(csv_path: str | Path, required_cols: Sequence[str], optional_cols: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """Read numeric columns from a CSV file (case-insensitive header matching)."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{path}' has no header row.")
        norm_map = {h.strip().lower(): h for h in reader.fieldnames}
        col_keys: dict[str, str] = {}
        for col in required_cols:
            if col.lower() not in norm_map:
                raise ValueError(f"CSV '{path}' missing required column '{col}'. Found: {reader.fieldnames}")
            col_keys[col] = norm_map[col.lower()]
        for col in optional_cols:
            if col.lower() in norm_map:
                col_keys[col] = norm_map[col.lower()]

        data: dict[str, list[float]] = {k: [] for k in col_keys}
        for row in reader:
            if not any((val or "").strip() for val in row.values()):
                continue
            for k, orig in col_keys.items():
                data[k].append(float(row[orig]))
    return {k: np.array(v, dtype=np.float64) for k, v in data.items()}


def fit_cross_wlf_csv(csv_path: str | Path, **kwargs: Any) -> FitResult:
    """Fit Cross-WLF parameters from a CSV file with columns: shear_rate, T, eta [, p]."""
    cols = _read_csv_columns(csv_path, required_cols=("shear_rate", "T", "eta"), optional_cols=("p",))
    return fit_cross_wlf(cols["shear_rate"], cols["T"], cols["eta"], p=cols.get("p"), **kwargs)


def fit_tait_csv(csv_path: str | Path, **kwargs: Any) -> FitResult:
    """Fit 2-Domain Modified Tait parameters from a CSV file with columns: T, p, v."""
    cols = _read_csv_columns(csv_path, required_cols=("T", "p", "v"))
    return fit_tait_2domain(cols["T"], cols["p"], cols["v"], **kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="openmold-fit",
        description="Fit Cross-WLF viscosity or 2-Domain Modified Tait pvT models from CSV data.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wlf = sub.add_parser("cross-wlf", help="Fit Cross-WLF from (shear_rate, T, eta) CSV.")
    p_wlf.add_argument("csv", help="Input CSV path.")
    p_wlf.add_argument("--D2", type=float, default=None, help="Optional fixed D2 [K].")
    p_wlf.add_argument("--A2-tilde", type=float, default=51.6, help="Fixed A2_tilde [K].")

    p_tait = sub.add_parser("tait", help="Fit 2-Domain Modified Tait from (T, p, v) CSV.")
    p_tait.add_argument("csv", help="Input CSV path.")
    p_tait.add_argument("--semi-crystalline", action="store_true", help="Enable b7, b8, b9 step.")
    p_tait.add_argument("--b5", type=float, default=None, help="Optional initial b5 [K].")
    p_tait.add_argument("--b6", type=float, default=None, help="Optional initial b6 [K/Pa].")

    args = parser.parse_args(argv)
    if args.cmd == "cross-wlf":
        res = fit_cross_wlf_csv(args.csv, D2=args.D2, A2_tilde=args.A2_tilde)
    else:
        res = fit_tait_csv(args.csv, semi_crystalline=args.semi_crystalline, b5_init=args.b5, b6_init=args.b6)

    print(json.dumps({
        "model": res.model,
        "params": res.params,
        "rms_rel_error": res.rms_rel_error,
        "max_rel_error": res.max_rel_error,
        "r_squared": res.r_squared,
        "converged": res.converged,
        "physics_valid": res.physics_valid,
    }, indent=2))
    return 0 if res.physics_valid else 1


if __name__ == "__main__":
    sys.exit(main())
