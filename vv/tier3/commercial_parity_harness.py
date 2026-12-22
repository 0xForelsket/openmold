#!/usr/bin/env python3
"""
OpenMold Tier-3 Commercial & Molding-Press Parity Validation Harness.

Standalone CLI scorecard generator comparing OpenMold simulation outputs
(JSON summary from PipelineReport::export_json, telemetry CSV, and/or VTU cell fields)
side-by-side against user-supplied commercial CAE exports (Moldflow XML / CSV) or
real injection-molding press cavity-transducer logs (CSV).

Computes:
  - Fill time relative difference (%)
  - Peak injection / cavity pressure relative difference (%)
  - Gate freeze time & max clamp force relative differences (%)
  - Cavity pressure transducer time-series curve RMSE [MPa] & NRMSE (%)
  - Warpage max & RMS differences (X / Y / Z / Total magnitude, mm & %)
  - Optional VTU field-by-field RMS & max comparison
  - Quantitative PASS / FAIL badges against OpenMold Tier-3 acceptance criteria

Zero external dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class CurveSeries:
    times_s: List[float] = field(default_factory=list)
    pressures_pa: List[float] = field(default_factory=list)

    def is_valid(self) -> bool:
        return len(self.times_s) >= 2 and len(self.times_s) == len(self.pressures_pa)


@dataclass
class SimulationMetrics:
    source_label: str = ""
    fill_time_s: Optional[float] = None
    peak_pressure_pa: Optional[float] = None
    max_clamp_force_n: Optional[float] = None
    gate_freeze_time_s: Optional[float] = None
    max_warpage_x_m: Optional[float] = None
    max_warpage_y_m: Optional[float] = None
    max_warpage_z_m: Optional[float] = None
    max_warpage_total_m: Optional[float] = None
    rms_warpage_total_m: Optional[float] = None
    pressure_curve: CurveSeries = field(default_factory=CurveSeries)
    vtu_fields: Dict[str, List[float]] = field(default_factory=dict)


@dataclass
class MetricCheck:
    name: str
    openmold_value: float
    reference_value: float
    unit: str
    abs_diff: float
    rel_diff_pct: float
    tolerance_pct: float
    passed: bool


@dataclass
class ParityScorecard:
    openmold_source: str
    reference_source: str
    checks: List[MetricCheck] = field(default_factory=list)
    curve_rmse_mpa: Optional[float] = None
    curve_nrmse_pct: Optional[float] = None
    curve_tolerance_pct: float = 8.0
    curve_passed: Optional[bool] = None
    vtu_field_diffs: Dict[str, Dict[str, float]] = field(default_factory=dict)
    overall_passed: bool = False


# =============================================================================
# Parsers: OpenMold JSON / CSV / VTU & Moldflow XML / Press CSV
# =============================================================================

def _safe_float(val: object) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = str(val).strip()
    if not s:
        return None
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _detect_pressure_scale(header_name: str, values: Sequence[float]) -> float:
    """Return multiplier converting column values to Pascals."""
    h = header_name.lower()
    if "mpa" in h:
        return 1e6
    if "bar" in h:
        return 1e5
    if "kpa" in h:
        return 1e3
    if "psi" in h:
        return 6894.757293168
    if "pa" in h:
        return 1.0
    # Heuristic fallback when units are omitted: press logs in [0, 500] are MPa/bar
    vmax = max((abs(v) for v in values), default=0.0)
    if 0.0 < vmax < 1000.0:
        return 1e6
    return 1.0


def _detect_length_scale(header_name: str) -> float:
    """Return multiplier converting length/warpage values to meters."""
    h = header_name.lower()
    if "mm" in h:
        return 1e-3
    if "um" in h or "micron" in h:
        return 1e-6
    if "in" in h and "min" not in h:
        return 0.0254
    return 1.0


def parse_vtu_cell_fields(vtu_path: Path) -> Dict[str, List[float]]:
    """Parse ASCII scalar DataArrays from a VTK XML UnstructuredGrid (.vtu) file."""
    tree = ET.parse(vtu_path)
    root = tree.getroot()
    fields: Dict[str, List[float]] = {}
    for cell_data in root.findall(".//CellData"):
        for da in cell_data.findall("DataArray"):
            name = da.attrib.get("Name", "").strip()
            fmt = da.attrib.get("format", "ascii").lower()
            if not name or fmt != "ascii" or not da.text:
                continue
            vals = [float(tok) for tok in da.text.split()]
            if vals:
                fields[name] = vals
    return fields


def load_openmold_json(json_path: Path) -> SimulationMetrics:
    """Load OpenMold PipelineReport::export_json() output."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    proc = data.get("process_kpis", data)
    warp = data.get("warpage_kpis", data)

    m = SimulationMetrics(
        source_label=str(json_path.name),
        fill_time_s=_safe_float(proc.get("fill_time_s")),
        peak_pressure_pa=_safe_float(proc.get("peak_injection_pressure_Pa")),
        max_clamp_force_n=_safe_float(proc.get("max_clamp_force_N")),
        gate_freeze_time_s=_safe_float(proc.get("gate_freeze_time_s")),
        max_warpage_x_m=_safe_float(warp.get("max_warpage_x_m")),
        max_warpage_y_m=_safe_float(warp.get("max_warpage_y_m")),
        max_warpage_z_m=_safe_float(warp.get("max_warpage_z_m")),
        max_warpage_total_m=_safe_float(warp.get("max_warpage_total_m")),
        rms_warpage_total_m=_safe_float(warp.get("rms_warpage_total_m")),
    )

    curve = data.get("cavity_pressure_curve", [])
    if isinstance(curve, list) and curve:
        for pt in curve:
            t = _safe_float(pt.get("time_s"))
            p = _safe_float(pt.get("pressure_Pa"))
            if t is not None and p is not None:
                m.pressure_curve.times_s.append(t)
                m.pressure_curve.pressures_pa.append(p)
    return m


def load_csv_log(csv_path: Path) -> SimulationMetrics:
    """
    Load time-series molding-press transducer CSV or OpenMold/Moldflow CSV export.

    Supports flexible column names:
      time: time_s, time, t, elapsed_time_s
      pressure: cavity_pressure_Pa, cavity_pressure_MPa, inj_pressure_Pa, pressure_MPa, P1_MPa, P_cav
      clamp: clamp_force_N, clamp_force_kN, clamp_tonnage_ton
      warpage: max_warpage_mm, warpage_total_m, warpage_z_mm, rms_warpage_mm
      or key,value summary tables (metric,value)
    """
    m = SimulationMetrics(source_label=str(csv_path.name))
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return m
        headers = [h.strip() for h in reader.fieldnames if h is not None]
        rows = list(reader)

    if not rows:
        return m

    lower_map = {h.lower(): h for h in headers}

    # Mode 1: Two-column summary CSV (metric,value)
    if ("metric" in lower_map or "parameter" in lower_map) and "value" in lower_map:
        kcol = lower_map.get("metric", lower_map.get("parameter", ""))
        vcol = lower_map["value"]
        kv: Dict[str, float] = {}
        for r in rows:
            k = (r.get(kcol) or "").strip().lower()
            v = _safe_float(r.get(vcol))
            if k and v is not None:
                kv[k] = v
        for k, v in kv.items():
            if "fill_time" in k:
                m.fill_time_s = v
            elif "peak" in k and "press" in k:
                m.peak_pressure_pa = v * _detect_pressure_scale(k, [v])
            elif "clamp" in k:
                mult = 1e3 if "kn" in k else (9806.65 if "ton" in k else 1.0)
                m.max_clamp_force_n = v * mult
            elif "freeze" in k:
                m.gate_freeze_time_s = v
            elif "rms" in k and "warp" in k:
                m.rms_warpage_total_m = v * _detect_length_scale(k)
            elif "warp" in k and ("_z" in k or "z_" in k):
                m.max_warpage_z_m = v * _detect_length_scale(k)
            elif "warp" in k and ("_x" in k or "x_" in k):
                m.max_warpage_x_m = v * _detect_length_scale(k)
            elif "warp" in k and ("_y" in k or "y_" in k):
                m.max_warpage_y_m = v * _detect_length_scale(k)
            elif "warp" in k:
                m.max_warpage_total_m = v * _detect_length_scale(k)
        return m

    # Mode 2: Time-series press / simulation log
    time_col = next(
        (h for h in headers if h.lower() in ("time_s", "time", "t", "t_s", "elapsed_time_s")),
        None,
    )
    press_col = next(
        (
            h
            for h in headers
            if any(tok in h.lower() for tok in ("cavity_pressure", "p_cav", "p1", "inj_pressure", "pressure"))
        ),
        None,
    )
    fill_col = next((h for h in headers if "fill_fraction" in h.lower() or "fill_pct" in h.lower()), None)
    clamp_col = next((h for h in headers if "clamp" in h.lower()), None)

    raw_t: List[float] = []
    raw_p: List[float] = []
    raw_fill: List[float] = []
    raw_clamp: List[float] = []

    for r in rows:
        if time_col:
            tv = _safe_float(r.get(time_col))
            if tv is not None:
                raw_t.append(tv)
        if press_col:
            pv = _safe_float(r.get(press_col))
            if pv is not None:
                raw_p.append(pv)
        if fill_col:
            fv = _safe_float(r.get(fill_col))
            if fv is not None:
                raw_fill.append(fv)
        if clamp_col:
            cv = _safe_float(r.get(clamp_col))
            if cv is not None:
                raw_clamp.append(cv)

    if press_col and raw_p:
        pscale = _detect_pressure_scale(press_col, raw_p)
        p_pa = [v * pscale for v in raw_p]
        m.peak_pressure_pa = max(p_pa)
        if time_col and len(raw_t) == len(p_pa):
            m.pressure_curve = CurveSeries(times_s=raw_t, pressures_pa=p_pa)

    if time_col and fill_col and len(raw_t) == len(raw_fill):
        is_pct = max(raw_fill, default=0.0) > 1.5
        thresh = 98.0 if is_pct else 0.98
        for t, fv in zip(raw_t, raw_fill):
            if fv >= thresh:
                m.fill_time_s = t
                break

    if clamp_col and raw_clamp:
        cscale = 1e3 if "kn" in clamp_col.lower() else (9806.65 if "ton" in clamp_col.lower() else 1.0)
        m.max_clamp_force_n = max(raw_clamp) * cscale

    return m


def load_moldflow_xml(xml_path: Path) -> SimulationMetrics:
    """
    Parse Moldflow Insight / Synergy XML summary & XY curve export.

    Accepts standard Moldflow XML structures such as:
      <MoldflowSummary>
        <Summary>
          <FillTime unit="s">0.98</FillTime>
          <PeakInjectionPressure unit="MPa">35.0</PeakInjectionPressure>
          <MaxClampForce unit="kN">140.0</MaxClampForce>
          <GateFreezeTime unit="s">3.2</GateFreezeTime>
          <WarpageMaxTotal unit="mm">0.88</WarpageMaxTotal>
          <WarpageRmsTotal unit="mm">0.42</WarpageRmsTotal>
          <WarpageMaxZ unit="mm">0.85</WarpageMaxZ>
        </Summary>
        <CavityPressureCurve pressure_unit="MPa">
          <Point time_s="0.0" pressure="0.1"/>
          ...
        </CavityPressureCurve>
      </MoldflowSummary>
    Also supports generic <Result name="..." value="..." unit="..."/> tags.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    m = SimulationMetrics(source_label=str(xml_path.name))

    def _apply_kv(key: str, val: float, unit: str) -> None:
        k = key.lower()
        u = unit.lower()
        if "filltime" in k or "fill_time" in k:
            m.fill_time_s = val
        elif "peak" in k and "pressure" in k:
            m.peak_pressure_pa = val * _detect_pressure_scale(u or k, [val])
        elif "clamp" in k:
            mult = 1e3 if "kn" in u else (9806.65 if "ton" in u else 1.0)
            m.max_clamp_force_n = val * mult
        elif "gatefreeze" in k or "gate_freeze" in k:
            m.gate_freeze_time_s = val
        elif "warp" in k and "rms" in k:
            m.rms_warpage_total_m = val * _detect_length_scale(u or k)
        elif "warp" in k and ("maxz" in k or "_z" in k):
            m.max_warpage_z_m = val * _detect_length_scale(u or k)
        elif "warp" in k and ("maxx" in k or "_x" in k):
            m.max_warpage_x_m = val * _detect_length_scale(u or k)
        elif "warp" in k and ("maxy" in k or "_y" in k):
            m.max_warpage_y_m = val * _detect_length_scale(u or k)
        elif "warp" in k and ("max" in k or "total" in k):
            m.max_warpage_total_m = val * _detect_length_scale(u or k)

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag.lower() == "result" and "name" in elem.attrib:
            val = _safe_float(elem.attrib.get("value", elem.text))
            if val is not None:
                _apply_kv(elem.attrib["name"], val, elem.attrib.get("unit", ""))
        elif tag.lower() not in ("point", "cavitypressurecurve", "summary", "moldflowsummary"):
            val = _safe_float(elem.text)
            if val is not None:
                _apply_kv(tag, val, elem.attrib.get("unit", ""))

    # Parse XY pressure transducer curve if present
    for curve_elem in root.iter():
        tag = curve_elem.tag.split("}")[-1].lower()
        if "pressurecurve" in tag or "pressure_curve" in tag or "xycurve" in tag:
            p_unit = curve_elem.attrib.get("pressure_unit", curve_elem.attrib.get("unit", ""))
            ts: List[float] = []
            ps: List[float] = []
            for pt in curve_elem:
                t = _safe_float(pt.attrib.get("time_s", pt.attrib.get("t", pt.attrib.get("x"))))
                p = _safe_float(pt.attrib.get("pressure", pt.attrib.get("pressure_Pa", pt.attrib.get("y"))))
                if t is not None and p is not None:
                    ts.append(t)
                    ps.append(p)
            if ts:
                scale = _detect_pressure_scale(p_unit, ps)
                m.pressure_curve = CurveSeries(times_s=ts, pressures_pa=[v * scale for v in ps])
                if m.peak_pressure_pa is None:
                    m.peak_pressure_pa = max(m.pressure_curve.pressures_pa)
                break

    return m


def load_dataset(
    primary_path: Path,
    csv_path: Optional[Path] = None,
    vtu_path: Optional[Path] = None,
) -> SimulationMetrics:
    """Load metrics from JSON, XML, or CSV, optionally enriching with CSV curve and VTU fields."""
    ext = primary_path.suffix.lower()
    if ext == ".json":
        m = load_openmold_json(primary_path)
    elif ext == ".xml":
        m = load_moldflow_xml(primary_path)
    elif ext == ".csv":
        m = load_csv_log(primary_path)
    else:
        raise ValueError(f"Unsupported input format '{ext}' for {primary_path} (expected .json, .xml, or .csv)")

    if csv_path is not None:
        m_csv = load_csv_log(csv_path)
        if not m.pressure_curve.is_valid() and m_csv.pressure_curve.is_valid():
            m.pressure_curve = m_csv.pressure_curve
        if m.fill_time_s is None:
            m.fill_time_s = m_csv.fill_time_s
        if m.peak_pressure_pa is None:
            m.peak_pressure_pa = m_csv.peak_pressure_pa
        if m.max_clamp_force_n is None:
            m.max_clamp_force_n = m_csv.max_clamp_force_n

    if vtu_path is not None:
        m.vtu_fields = parse_vtu_cell_fields(vtu_path)

    return m


# =============================================================================
# Quantitative Comparison & Scorecard Engine
# =============================================================================

def _interp_curve(times: Sequence[float], values: Sequence[float], t_query: float) -> float:
    """Piecewise-linear interpolation on monotonically ordered time series."""
    if t_query <= times[0]:
        return values[0]
    if t_query >= times[-1]:
        return values[-1]
    lo, hi = 0, len(times) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if times[mid] <= t_query:
            lo = mid
        else:
            hi = mid
    dt = times[hi] - times[lo]
    if dt <= 1e-15:
        return values[lo]
    w = (t_query - times[lo]) / dt
    return values[lo] + w * (values[hi] - values[lo])


def compute_curve_rmse(
    sim_curve: CurveSeries, ref_curve: CurveSeries, n_samples: int = 100
) -> Tuple[float, float]:
    """
    Compute cavity pressure curve RMSE [Pa] and peak-normalized NRMSE (%) over the
    overlapping time interval [t_start, t_end].
    """
    t_start = max(sim_curve.times_s[0], ref_curve.times_s[0])
    t_end = min(sim_curve.times_s[-1], ref_curve.times_s[-1])
    if t_end <= t_start:
        return float("inf"), float("inf")

    sq_err = 0.0
    ref_peak = 0.0
    for i in range(n_samples):
        tq = t_start + (t_end - t_start) * (i / max(n_samples - 1, 1))
        ps = _interp_curve(sim_curve.times_s, sim_curve.pressures_pa, tq)
        pr = _interp_curve(ref_curve.times_s, ref_curve.pressures_pa, tq)
        sq_err += (ps - pr) ** 2
        ref_peak = max(ref_peak, abs(pr))

    rmse_pa = math.sqrt(sq_err / n_samples)
    nrmse_pct = 100.0 * rmse_pa / max(ref_peak, 1.0)
    return rmse_pa, nrmse_pct


def compare_simulations(
    om: SimulationMetrics,
    ref: SimulationMetrics,
    tol_fill_pct: float = 8.0,
    tol_pressure_pct: float = 8.0,
    tol_curve_nrmse_pct: float = 8.0,
    tol_warpage_pct: float = 10.0,
    tol_clamp_pct: float = 10.0,
) -> ParityScorecard:
    """Compare OpenMold outputs against commercial/press reference and produce PASS/FAIL scorecard."""
    sc = ParityScorecard(
        openmold_source=om.source_label,
        reference_source=ref.source_label,
        curve_tolerance_pct=tol_curve_nrmse_pct,
    )

    def _add_check(
        name: str,
        om_val: Optional[float],
        ref_val: Optional[float],
        unit: str,
        scale: float,
        tol_pct: float,
    ) -> None:
        if om_val is None or ref_val is None:
            return
        if ref_val <= 0.0 and om_val <= 0.0:
            return
        ov = om_val * scale
        rv = ref_val * scale
        abs_d = abs(ov - rv)
        rel_pct = 100.0 * abs_d / max(abs(rv), 1e-12)
        sc.checks.append(
            MetricCheck(
                name=name,
                openmold_value=ov,
                reference_value=rv,
                unit=unit,
                abs_diff=abs_d,
                rel_diff_pct=rel_pct,
                tolerance_pct=tol_pct,
                passed=(rel_pct <= tol_pct),
            )
        )

    _add_check("Fill Time", om.fill_time_s, ref.fill_time_s, "s", 1.0, tol_fill_pct)
    _add_check("Peak Pressure", om.peak_pressure_pa, ref.peak_pressure_pa, "MPa", 1e-6, tol_pressure_pct)
    _add_check("Max Clamp Force", om.max_clamp_force_n, ref.max_clamp_force_n, "kN", 1e-3, tol_clamp_pct)
    _add_check("Gate Freeze Time", om.gate_freeze_time_s, ref.gate_freeze_time_s, "s", 1.0, tol_fill_pct)
    _add_check("Max Warpage (Total)", om.max_warpage_total_m, ref.max_warpage_total_m, "mm", 1e3, tol_warpage_pct)
    _add_check("RMS Warpage (Total)", om.rms_warpage_total_m, ref.rms_warpage_total_m, "mm", 1e3, tol_warpage_pct)
    _add_check("Max Warpage (X)", om.max_warpage_x_m, ref.max_warpage_x_m, "mm", 1e3, tol_warpage_pct)
    _add_check("Max Warpage (Y)", om.max_warpage_y_m, ref.max_warpage_y_m, "mm", 1e3, tol_warpage_pct)
    _add_check("Max Warpage (Z)", om.max_warpage_z_m, ref.max_warpage_z_m, "mm", 1e3, tol_warpage_pct)

    # Cavity pressure transducer time-series curve RMSE
    if om.pressure_curve.is_valid() and ref.pressure_curve.is_valid():
        rmse_pa, nrmse_pct = compute_curve_rmse(om.pressure_curve, ref.pressure_curve)
        sc.curve_rmse_mpa = rmse_pa * 1e-6
        sc.curve_nrmse_pct = nrmse_pct
        sc.curve_passed = (nrmse_pct <= tol_curve_nrmse_pct)

    # Optional VTU cell-field parity
    common_fields = sorted(set(om.vtu_fields.keys()) & set(ref.vtu_fields.keys()))
    for fname in common_fields:
        a = om.vtu_fields[fname]
        b = ref.vtu_fields[fname]
        if len(a) != len(b) or not a:
            continue
        diffs = [abs(x - y) for x, y in zip(a, b)]
        rms_diff = math.sqrt(sum(d * d for d in diffs) / len(diffs))
        max_diff = max(diffs)
        ref_scale = max(max(abs(y) for y in b), 1e-12)
        sc.vtu_field_diffs[fname] = {
            "rms_diff": rms_diff,
            "max_diff": max_diff,
            "rel_rms_pct": 100.0 * rms_diff / ref_scale,
        }

    all_checks_ok = all(c.passed for c in sc.checks) if sc.checks else True
    curve_ok = True if sc.curve_passed is None else sc.curve_passed
    has_any_metric = bool(sc.checks) or (sc.curve_passed is not None) or bool(sc.vtu_field_diffs)
    sc.overall_passed = has_any_metric and all_checks_ok and curve_ok
    return sc


# =============================================================================
# Formatting: Terminal Scorecard & Markdown Report
# =============================================================================

def format_markdown_scorecard(sc: ParityScorecard) -> str:
    badge = "PASS" if sc.overall_passed else "FAIL"
    lines = [
        f"# OpenMold Tier-3 Commercial / Press Parity Scorecard — **[{badge}]**",
        "",
        f"- **OpenMold Output:** `{sc.openmold_source}`",
        f"- **Reference Target:** `{sc.reference_source}`",
        "",
        "| Metric | OpenMold | Reference | Abs Diff | Rel Diff (%) | Limit (%) | Status |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for c in sc.checks:
        st = "PASS" if c.passed else "FAIL"
        lines.append(
            f"| {c.name} ({c.unit}) | {c.openmold_value:.4f} | {c.reference_value:.4f} | "
            f"{c.abs_diff:.4f} | {c.rel_diff_pct:.2f}% | +/- {c.tolerance_pct:.1f}% | **{st}** |"
        )
    if sc.curve_rmse_mpa is not None and sc.curve_nrmse_pct is not None:
        cst = "PASS" if sc.curve_passed else "FAIL"
        lines.append(
            f"| Pressure Curve RMSE (MPa) | — | — | {sc.curve_rmse_mpa:.4f} | "
            f"{sc.curve_nrmse_pct:.2f}% (NRMSE) | +/- {sc.curve_tolerance_pct:.1f}% | **{cst}** |"
        )
    if sc.vtu_field_diffs:
        lines.extend([
            "",
            "## VTU 3D Cell-Field Parity",
            "",
            "| Field | RMS Diff | Max Diff | Rel RMS (%) |",
            "| :--- | ---: | ---: | ---: |",
        ])
        for fname, stats in sc.vtu_field_diffs.items():
            lines.append(
                f"| `{fname}` | {stats['rms_diff']:.6g} | {stats['max_diff']:.6g} | {stats['rel_rms_pct']:.2f}% |"
            )
    lines.append("")
    return "\n".join(lines)


def format_terminal_scorecard(sc: ParityScorecard) -> str:
    badge = "[ PASS ]" if sc.overall_passed else "[ FAIL ]"
    sep = "=" * 86
    lines = [
        sep,
        f"  OpenMold Tier-3 Commercial & Press Parity Scorecard   {badge}",
        f"  OpenMold : {sc.openmold_source}",
        f"  Reference: {sc.reference_source}",
        sep,
        f"  {'Metric':<26} {'OpenMold':>11} {'Reference':>11} {'Diff%':>9} {'Limit':>9} {'Status':>8}",
        "-" * 86,
    ]
    for c in sc.checks:
        st = "PASS" if c.passed else "FAIL"
        label = f"{c.name} [{c.unit}]"
        lines.append(
            f"  {label:<26} {c.openmold_value:>11.4f} {c.reference_value:>11.4f} "
            f"{c.rel_diff_pct:>8.2f}% {c.tolerance_pct:>8.1f}% {st:>8}"
        )
    if sc.curve_rmse_mpa is not None and sc.curve_nrmse_pct is not None:
        st = "PASS" if sc.curve_passed else "FAIL"
        lines.append(
            f"  {'Pressure Curve RMSE [MPa]':<26} {'(NRMSE)':>11} {sc.curve_rmse_mpa:>11.4f} "
            f"{sc.curve_nrmse_pct:>8.2f}% {sc.curve_tolerance_pct:>8.1f}% {st:>8}"
        )
    if sc.vtu_field_diffs:
        lines.append("-" * 86)
        for fname, stats in sc.vtu_field_diffs.items():
            lines.append(
                f"  VTU Field '{fname}': RMS={stats['rms_diff']:.4g}, "
                f"Max={stats['max_diff']:.4g} ({stats['rel_rms_pct']:.2f}%)"
            )
    lines.append(sep)
    return "\n".join(lines)


# =============================================================================
# Built-In Verification Self-Test
# =============================================================================

def run_self_test() -> int:
    """Verify JSON, Moldflow XML, Press CSV, and VTU parsing + PASS/FAIL scoring."""
    with tempfile.TemporaryDirectory(prefix="openmold_parity_selftest_") as td:
        d = Path(td)

        # 1. Synthetic OpenMold PipelineReport JSON + VTU
        om_json = d / "openmold_report.json"
        om_json.write_text(
            json.dumps(
                {
                    "case_name": "cimp_abs_plaque",
                    "process_kpis": {
                        "fill_time_s": 0.99,
                        "peak_injection_pressure_Pa": 3.58e7,
                        "max_clamp_force_N": 1.44e5,
                        "gate_freeze_time_s": 3.12,
                    },
                    "warpage_kpis": {
                        "max_warpage_x_m": 0.00042,
                        "max_warpage_y_m": 0.00018,
                        "max_warpage_z_m": 0.00086,
                        "max_warpage_total_m": 0.00091,
                        "rms_warpage_total_m": 0.00041,
                    },
                    "cavity_pressure_curve": [
                        {"time_s": 0.0, "pressure_Pa": 1.01325e5},
                        {"time_s": 0.5, "pressure_Pa": 9.2e6},
                        {"time_s": 1.0, "pressure_Pa": 3.55e7},
                        {"time_s": 2.0, "pressure_Pa": 3.45e7},
                        {"time_s": 3.2, "pressure_Pa": 2.80e7},
                    ],
                }
            ),
            encoding="utf-8",
        )

        om_vtu = d / "openmold.vtu"
        om_vtu.write_text(
            "<VTKFile type='UnstructuredGrid'><UnstructuredGrid><Piece><CellData>"
            "<DataArray Name='temperature_K' format='ascii'>350.0 355.0 360.0</DataArray>"
            "</CellData></Piece></UnstructuredGrid></VTKFile>",
            encoding="utf-8",
        )
        ref_vtu = d / "ref.vtu"
        ref_vtu.write_text(
            "<VTKFile type='UnstructuredGrid'><UnstructuredGrid><Piece><CellData>"
            "<DataArray Name='temperature_K' format='ascii'>351.0 354.5 359.5</DataArray>"
            "</CellData></Piece></UnstructuredGrid></VTKFile>",
            encoding="utf-8",
        )

        # 2. Synthetic Moldflow XML reference (within tolerance -> PASS)
        mf_xml = d / "moldflow_ref.xml"
        mf_xml.write_text(
            "<MoldflowSummary>"
            "  <Summary>"
            "    <FillTime unit='s'>0.98</FillTime>"
            "    <PeakInjectionPressure unit='MPa'>35.0</PeakInjectionPressure>"
            "    <MaxClampForce unit='kN'>140.0</MaxClampForce>"
            "    <GateFreezeTime unit='s'>3.20</GateFreezeTime>"
            "    <WarpageMaxTotal unit='mm'>0.88</WarpageMaxTotal>"
            "    <WarpageRmsTotal unit='mm'>0.40</WarpageRmsTotal>"
            "    <WarpageMaxZ unit='mm'>0.85</WarpageMaxZ>"
            "  </Summary>"
            "  <CavityPressureCurve pressure_unit='MPa'>"
            "    <Point time_s='0.0' pressure='0.10'/>"
            "    <Point time_s='0.5' pressure='9.00'/>"
            "    <Point time_s='1.0' pressure='35.00'/>"
            "    <Point time_s='2.0' pressure='34.20'/>"
            "    <Point time_s='3.2' pressure='28.50'/>"
            "  </CavityPressureCurve>"
            "</MoldflowSummary>",
            encoding="utf-8",
        )

        om_m = load_dataset(om_json, vtu_path=om_vtu)
        mf_m = load_dataset(mf_xml, vtu_path=ref_vtu)
        sc_pass = compare_simulations(om_m, mf_m)
        print(format_terminal_scorecard(sc_pass))
        assert sc_pass.overall_passed, "Expected PASS scorecard vs Moldflow XML"
        assert sc_pass.curve_passed is True
        assert "temperature_K" in sc_pass.vtu_field_diffs

        # 3. Synthetic molding press cavity transducer CSV log (PASS)
        press_csv = d / "press_log.csv"
        press_csv.write_text(
            "time_s,cavity_pressure_MPa,clamp_force_kN\n"
            "0.0,0.10,0.0\n"
            "0.5,9.10,38.0\n"
            "1.0,35.20,141.0\n"
            "2.0,34.40,138.0\n"
            "3.2,28.40,112.0\n",
            encoding="utf-8",
        )
        press_m = load_dataset(press_csv)
        sc_press = compare_simulations(om_m, press_m)
        assert sc_press.overall_passed, "Expected PASS scorecard vs Press CSV"

        # 4. Out-of-tolerance reference must trigger FAIL badge
        bad_xml = d / "bad_ref.xml"
        bad_xml.write_text(
            "<MoldflowSummary><Summary>"
            "<FillTime unit='s'>1.50</FillTime>"
            "<PeakInjectionPressure unit='MPa'>55.0</PeakInjectionPressure>"
            "<WarpageMaxTotal unit='mm'>2.00</WarpageMaxTotal>"
            "</Summary></MoldflowSummary>",
            encoding="utf-8",
        )
        sc_fail = compare_simulations(om_m, load_dataset(bad_xml))
        assert not sc_fail.overall_passed, "Expected FAIL badge on >30% discrepancy"

    print("commercial_parity_harness.py --self-test: ALL CHECKS PASSED.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="OpenMold Tier-3 Commercial (Moldflow XML/CSV) & Press Transducer Parity Scorecard"
    )
    parser.add_argument("--openmold", type=Path, help="OpenMold JSON summary or CSV telemetry file")
    parser.add_argument("--openmold-csv", type=Path, default=None, help="Optional OpenMold telemetry CSV")
    parser.add_argument("--openmold-vtu", type=Path, default=None, help="Optional OpenMold .vtu field file")
    parser.add_argument("--reference", type=Path, help="Reference Moldflow .xml/.csv or press transducer .csv")
    parser.add_argument("--reference-csv", type=Path, default=None, help="Optional reference pressure curve CSV")
    parser.add_argument("--reference-vtu", type=Path, default=None, help="Optional reference .vtu field file")
    parser.add_argument("--tol-fill", type=float, default=8.0, help="Fill/freeze time tolerance [%%] (default: 8.0)")
    parser.add_argument("--tol-pressure", type=float, default=8.0, help="Peak pressure tolerance [%%] (default: 8.0)")
    parser.add_argument("--tol-curve", type=float, default=8.0, help="Pressure curve NRMSE tolerance [%%] (default: 8.0)")
    parser.add_argument("--tol-warpage", type=float, default=10.0, help="Warpage tolerance [%%] (default: 10.0)")
    parser.add_argument("--tol-clamp", type=float, default=10.0, help="Clamp force tolerance [%%] (default: 10.0)")
    parser.add_argument("--output-json", type=Path, default=None, help="Write JSON scorecard to path")
    parser.add_argument("--output-md", type=Path, default=None, help="Write Markdown scorecard report to path")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification self-test suite")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    if not args.openmold or not args.reference:
        parser.error("--openmold and --reference are required unless --self-test is specified")

    om = load_dataset(args.openmold, csv_path=args.openmold_csv, vtu_path=args.openmold_vtu)
    ref = load_dataset(args.reference, csv_path=args.reference_csv, vtu_path=args.reference_vtu)
    sc = compare_simulations(
        om,
        ref,
        tol_fill_pct=args.tol_fill,
        tol_pressure_pct=args.tol_pressure,
        tol_curve_nrmse_pct=args.tol_curve,
        tol_warpage_pct=args.tol_warpage,
        tol_clamp_pct=args.tol_clamp,
    )

    print(format_terminal_scorecard(sc))

    if args.output_json:
        args.output_json.write_text(json.dumps(asdict(sc), indent=2), encoding="utf-8")
    if args.output_md:
        args.output_md.write_text(format_markdown_scorecard(sc), encoding="utf-8")

    return 0 if sc.overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
