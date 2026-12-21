"""Importer for user-supplied Moldflow .udb / .21000 ASCII & XML material cards into OPMS v1 JSON."""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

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


def _to_kelvin(val: float, unit: str, *, kind: str = "generic") -> float:
    u = unit.lower().replace("°", "").replace("deg", "").strip()
    if u in ("k", "kelvin"):
        return val
    if u in ("c", "celsius"):
        return val + 273.15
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
    u = unit.lower().strip()
    if u == "gpa":
        return val * 1.0e9
    if u == "mpa":
        return val * 1.0e6
    if u == "kpa":
        return val * 1.0e3
    if u == "bar":
        return val * 1.0e5
    return val


def _to_specific_vol_si(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "")
    if u in ("cm3/g", "cc/g", "cm^3/g", "ml/g"):
        return val * 1.0e-3
    return val


def _to_cp_si(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "")
    if "kj" in u or "j/(g" in u or "j/g" in u:
        return val * 1.0e3
    return val


def _normalize_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", k.lower())


def _build_opms_from_collected(col: dict[str, Any]) -> dict[str, Any]:
    """Assemble a schema-compliant OPMS v1 dict from normalized parsed fields."""
    name = col.get("name") or col.get("grade") or "Imported Moldflow Material"
    family = col.get("family") or "Thermoplastic"
    mat_id = col.get("id") or f"udb-{_slugify(name)}-v1"

    rheo_model = col.get("rheology_model", "cross_wlf")
    r_raw = col.get("rheology_params", {})
    if rheo_model == "castro_macosko":
        rheology = {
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

    p_raw = col.get("pvt_params", {})
    pvt_params = {
        "b5": float(p_raw.get("b5", 373.15)),
        "b6": float(p_raw.get("b6", 1.5e-7)),
        "b1m": float(p_raw.get("b1m", 9.6e-4)),
        "b2m": float(p_raw.get("b2m", 6.0e-7)),
        "b3m": float(p_raw.get("b3m", 1.5e8)),
        "b4m": float(p_raw.get("b4m", 4.0e-3)),
        "b1s": float(p_raw.get("b1s", p_raw.get("b1m", 9.6e-4))),
        "b2s": float(p_raw.get("b2s", 2.5e-7)),
        "b3s": float(p_raw.get("b3s", 2.5e8)),
        "b4s": float(p_raw.get("b4s", 2.5e-3)),
        "b7": float(p_raw.get("b7", 0.0)),
        "b8": float(p_raw.get("b8", 0.0)),
        "b9": float(p_raw.get("b9", 0.0)),
    }

    cp_table = col.get("cp_table") or [[300.0, 1800.0], [520.0, 2200.0]]
    k_table = col.get("k_table") or [[300.0, 0.20], [520.0, 0.18]]
    cp_table = sorted([[float(t), float(v)] for t, v in cp_table], key=lambda row: row[0])
    k_table = sorted([[float(t), float(v)] for t, v in k_table], key=lambda row: row[0])

    # Processing window
    melt_min = col.get("melt_temp_min_K")
    melt_max = col.get("melt_temp_max_K")
    melt_nom = col.get("melt_temp_K")
    if melt_min is None and melt_max is None:
        m_mid = float(melt_nom) if melt_nom is not None else 513.15
        melt_min, melt_max = m_mid - 15.0, m_mid + 15.0
    else:
        melt_min = float(melt_min if melt_min is not None else melt_max)
        melt_max = float(melt_max if melt_max is not None else melt_min)

    mold_min = col.get("mold_temp_min_K")
    mold_max = col.get("mold_temp_max_K")
    mold_nom = col.get("mold_temp_K")
    if mold_min is None and mold_max is None:
        mo_mid = float(mold_nom) if mold_nom is not None else 333.15
        mold_min, mold_max = mo_mid - 10.0, mo_mid + 10.0
    else:
        mold_min = float(mold_min if mold_min is not None else mold_max)
        mold_max = float(mold_max if mold_max is not None else mold_min)

    eject_T = float(col.get("eject_temp_K", 363.15))

    polymer_class = "thermoset" if rheo_model == "castro_macosko" else (
        "semi_crystalline" if pvt_params["b7"] > 0.0 else "amorphous"
    )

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
        "processing_window": {
            "melt_temp_K": [melt_min, melt_max],
            "mold_temp_K": [mold_min, mold_max],
            "eject_temp_K": eject_T,
        },
    }

    if col.get("manufacturer"):
        doc["metadata"]["manufacturer"] = col["manufacturer"]
    if col.get("grade"):
        doc["metadata"]["grade"] = col["grade"]
    if col.get("mechanics"):
        doc["mechanics"] = col["mechanics"]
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
    if nk in ("fillertype", "fillerdescription") or (sec == "filler" and nk in ("type", "description")):
        col.setdefault("filler", {"type": "filler", "weight_fraction": 0.0})["type"] = raw_val.strip()
        return

    try:
        val, parsed_unit = _parse_num_and_unit(raw_val)
    except ValueError:
        return
    unit = unit_hint or parsed_unit

    r_params = col.setdefault("rheology_params", {})
    p_params = col.setdefault("pvt_params", {})

    # Filler numeric fields
    if sec == "filler" or nk.startswith("filler"):
        filler = col.setdefault("filler", {"type": "glass_fiber", "weight_fraction": 0.0})
        if nk in ("weightfraction", "fillerweightfraction", "wtfrac"):
            filler["weight_fraction"] = val / 100.0 if val > 1.0 else val
        elif nk in ("weightpercent", "fillerweightpercent", "wtpct", "content"):
            filler["weight_fraction"] = val / 100.0 if val > 1.0 else val
        elif nk in ("aspectratio", "filleraspectratio", "ld"):
            filler["aspect_ratio"] = val
        return

    # Processing & no-flow temperatures
    if nk in ("noflowtemp", "noflowtempc", "noflowtempk", "tnf", "tfreeze"):
        u = unit or ("k" if nk.endswith("k") else ("c" if nk.endswith("c") else ""))
        col["no_flow_temp_K"] = _to_kelvin(val, u, kind="no_flow")
        return
    if nk in ("melttemp", "melttempc", "melttempk", "recommendedmelttemp"):
        u = unit or ("k" if nk.endswith("k") else ("c" if nk.endswith("c") else ""))
        col["melt_temp_K"] = _to_kelvin(val, u, kind="melt")
        return
    if nk in ("melttempmin", "minmelttemp", "melttempminc", "melttempmink"):
        u = unit or ("k" if nk.endswith("k") else ("c" if nk.endswith("c") else ""))
        col["melt_temp_min_K"] = _to_kelvin(val, u, kind="melt")
        return
    if nk in ("melttempmax", "maxmelttemp", "melttempmaxc", "melttempmaxk"):
        u = unit or ("k" if nk.endswith("k") else ("c" if nk.endswith("c") else ""))
        col["melt_temp_max_K"] = _to_kelvin(val, u, kind="melt")
        return
    if nk in ("moldtemp", "moldtempc", "moldtempk", "recommendedmoldtemp", "mouldtemp"):
        u = unit or ("k" if nk.endswith("k") else ("c" if nk.endswith("c") else ""))
        col["mold_temp_K"] = _to_kelvin(val, u, kind="mold")
        return
    if nk in ("moldtempmin", "minmoldtemp", "moldtempminc", "moldtempmink"):
        u = unit or ("k" if nk.endswith("k") else ("c" if nk.endswith("c") else ""))
        col["mold_temp_min_K"] = _to_kelvin(val, u, kind="mold")
        return
    if nk in ("moldtempmax", "maxmoldtemp", "moldtempmaxc", "moldtempmaxk"):
        u = unit or ("k" if nk.endswith("k") else ("c" if nk.endswith("c") else ""))
        col["mold_temp_max_K"] = _to_kelvin(val, u, kind="mold")
        return
    if nk in ("ejecttemp", "ejectiontemp", "ejecttempc", "ejecttempk", "teject"):
        u = unit or ("k" if nk.endswith("k") else ("c" if nk.endswith("c") else ""))
        col["eject_temp_K"] = _to_kelvin(val, u, kind="eject")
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
        r_params["D1"] = val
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
        r_params["B"] = val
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
        mech["cte_1_K"] = val
        return


def _convert_table_temps(rows: list[tuple[float, float]], temp_unit: str, val_unit: str, is_cp: bool) -> list[list[float]]:
    if not rows:
        return []
    u_t = temp_unit.lower().replace("°", "").replace("deg", "").strip()
    is_celsius = (u_t in ("c", "celsius")) or (u_t == "" and min(r[0] for r in rows) < 220.0)
    out = []
    for t_raw, v_raw in rows:
        t_k = t_raw + 273.15 if is_celsius else t_raw
        v_si = _to_cp_si(v_raw, val_unit) if is_cp else v_raw
        out.append([t_k, v_si])
    return out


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

    def walk(elem: ET.Element, section: str) -> None:
        nonlocal cp_t_unit, cp_v_unit, k_t_unit, k_v_unit
        tag = elem.tag.split("}")[-1]
        ntag = _normalize_key(tag)

        # Detect Moldflow TCod IDs or semantic sections
        cur_sec = section
        tcod_id = elem.attrib.get("ID") or elem.attrib.get("id") or ""
        if ntag in ("crosswlf", "viscosity", "rheology") or tcod_id == "10200":
            cur_sec = "rheology"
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
        elif ntag == "filler":
            cur_sec = "filler"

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
            # Check text like "300.0 1450.0" or child elements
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
                _assign_kv(col, cur_sec, tag, text, elem.attrib.get("unit", ""))
            for ak, av in elem.attrib.items():
                if ak.lower() not in ("id", "unit", "temp_unit", "t_unit"):
                    _assign_kv(col, cur_sec, ak, av, elem.attrib.get("unit", ""))
            return

        for child in children:
            walk(child, cur_sec)

    walk(mat_elem, "header")

    if cp_rows:
        col["cp_table"] = _convert_table_temps(cp_rows, cp_t_unit, cp_v_unit, is_cp=True)
    if k_rows:
        col["k_table"] = _convert_table_temps(k_rows, k_t_unit, k_v_unit, is_cp=False)

    return _build_opms_from_collected(col)


def _parse_udb_ascii(content: str) -> dict[str, Any]:
    """Parse Moldflow .21000 / ASCII .udb material card into OPMS v1 dict."""
    col: dict[str, Any] = {"source": "moldflow-21000-ascii"}
    section = "header"
    cp_rows: list[tuple[float, float]] = []
    k_rows: list[tuple[float, float]] = []
    cp_t_unit = ""
    cp_v_unit = ""
    k_t_unit = ""
    k_v_unit = ""

    section_headers = {
        "crosswlf": "rheology",
        "viscosity": "rheology",
        "rheology": "rheology",
        "castromacosko": "castromacosko",
        "tait": "pvt",
        "tait2domain": "pvt",
        "pvt": "pvt",
        "specificheat": "cp",
        "cp": "cp",
        "thermalconductivity": "k",
        "conductivity": "k",
        "tc": "k",
        "processing": "processing",
        "molding": "processing",
        "processingwindow": "processing",
        "mechanical": "mechanics",
        "mechanics": "mechanics",
        "filler": "filler",
    }

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";") or line.startswith("//") or line.startswith("!"):
            continue

        # Section header: [CROSS-WLF] or CROSS-WLF: or TSET / TCOD directives
        header_cand = line.strip("[]").rstrip(":").strip()
        norm_hdr = _normalize_key(header_cand.split("(")[0])
        if (line.startswith("[") and line.endswith("]")) or (
            "=" not in line and ":" not in line.rstrip(":") and norm_hdr in section_headers
        ) or (line.endswith(":") and norm_hdr in section_headers):
            if norm_hdr in section_headers:
                section = section_headers[norm_hdr]
                if section == "castromacosko":
                    col["rheology_model"] = "castro_macosko"
                # Extract optional unit annotations in header e.g. "SPECIFIC HEAT (C, J/kg-K)"
                m_paren = re.search(r"\(([^)]+)\)", line)
                if m_paren and section in ("cp", "k"):
                    u_parts = [p.strip() for p in m_paren.group(1).split(",")]
                    if section == "cp":
                        if len(u_parts) >= 1:
                            cp_t_unit = u_parts[0]
                        if len(u_parts) >= 2:
                            cp_v_unit = u_parts[1]
                    else:
                        if len(u_parts) >= 1:
                            k_t_unit = u_parts[0]
                        if len(u_parts) >= 2:
                            k_v_unit = u_parts[1]
                continue

        # Moldflow TCOD numeric section switching (e.g., "TCOD 10200")
        m_tcod = re.match(r"^(?:TCOD|TSET)\s+(\d+)", line, re.IGNORECASE)
        if m_tcod:
            code = m_tcod.group(1)
            code_map = {
                "10100": "processing",
                "10200": "rheology",
                "10250": "castromacosko",
                "10400": "pvt",
                "10500": "cp",
                "10600": "k",
                "10700": "mechanics",
            }
            if code in code_map:
                section = code_map[code]
                if section == "castromacosko":
                    col["rheology_model"] = "castro_macosko"
            continue

        # Tabular data rows inside cp or k sections: "<T> <val>" or "<T>, <val>"
        if section in ("cp", "k") and "=" not in line and ":" not in line:
            parts = re.split(r"[\s,;]+", line)
            if len(parts) >= 2:
                try:
                    t_v = float(parts[0])
                    p_v = float(parts[1])
                    if section == "cp":
                        cp_rows.append((t_v, p_v))
                    else:
                        k_rows.append((t_v, p_v))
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
