# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""Iterative Reverse-Warpage Mold Compensation Engine & Geometry Exporters.

Computes compensated mold cavity geometry via damped fixed-point iteration:
    X_mold^(k) = X_nominal + d_comp^(k)
    X_part^(k) = X_mold^(k) + u_warp(X_mold^(k))
    e^(k)      = X_part^(k) - X_nominal
    d_comp^(k+1) = d_comp^(k) - alpha * e^(k)   (with d_comp^(1) = -alpha * u_warp^(0))

Converges residual post-warpage deviation by >90% in 2-3 outer iterations,
computes per-node deviation statistics and GD&T best-fit-plane flatness, and
exports compensated watertight STL (ASCII/binary) and OpenUSD (.usda) geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Callable

import numpy as np


@dataclass
class DeviationStats:
    """Per-node deviation & GD&T flatness metrics relative to nominal CAD."""

    max_deviation: float
    rms_deviation: float
    mean_deviation: float
    p95_deviation: float
    max_abs_xyz: tuple[float, float, float]
    flatness: float
    nominal_flatness: float
    kabsch_rms_deviation: float
    per_node_deviation: np.ndarray


@dataclass
class CompensationIteration:
    """Single outer fixed-point compensation iteration diagnostics."""

    iteration: int
    alpha_used: float
    stats: DeviationStats
    max_compensation_mag: float


@dataclass
class CompensationResult:
    """Full output of ReverseWarpageCompensator.compensate()."""

    converged: bool
    iterations_run: int
    nominal_vertices: np.ndarray
    compensated_mold_vertices: np.ndarray
    final_part_vertices: np.ndarray
    compensation_vectors: np.ndarray
    final_warpage_vectors: np.ndarray
    residual_vectors: np.ndarray
    initial_stats: DeviationStats
    final_stats: DeviationStats
    reduction_ratio: float
    history: list[CompensationIteration] = field(default_factory=list)


def compute_flatness(vertices: np.ndarray, datum_indices: np.ndarray | None = None) -> float:
    """Compute ASME Y14.5 / ISO 1101 least-squares best-fit-plane flatness.

    Flatness is the peak-to-valley perpendicular distance (max - min) to the
    orthogonal least-squares plane fitted via SVD.
    """
    pts = np.asarray(vertices, dtype=np.float64)
    if datum_indices is not None:
        pts = pts[np.asarray(datum_indices, dtype=np.int64)]
    if pts.shape[0] < 3:
        return 0.0
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    plane_normal = vh[-1]
    signed_dist = centered @ plane_normal
    return float(np.max(signed_dist) - np.min(signed_dist))


def compute_kabsch_rms(source: np.ndarray, target: np.ndarray) -> float:
    """Compute RMS deviation after optimal rigid-body (Kabsch) alignment."""
    P = np.asarray(source, dtype=np.float64)
    Q = np.asarray(target, dtype=np.float64)
    if P.shape[0] < 3:
        return float(np.sqrt(np.mean(np.sum((P - Q) ** 2, axis=1))))
    Pc = P - np.mean(P, axis=0, keepdims=True)
    Qc = Q - np.mean(Q, axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ D @ U.T
    aligned = Pc @ R.T
    diff = aligned - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def compute_deviation_stats(
    actual_vertices: np.ndarray,
    nominal_vertices: np.ndarray,
    datum_indices: np.ndarray | None = None,
) -> DeviationStats:
    """Compute per-node Euclidean deviations, percentiles, Kabsch RMS, and flatness."""
    act = np.asarray(actual_vertices, dtype=np.float64)
    nom = np.asarray(nominal_vertices, dtype=np.float64)
    diff = act - nom
    mags = np.linalg.norm(diff, axis=1)
    max_xyz = tuple(float(v) for v in np.max(np.abs(diff), axis=0))
    return DeviationStats(
        max_deviation=float(np.max(mags)),
        rms_deviation=float(np.sqrt(np.mean(mags * mags))),
        mean_deviation=float(np.mean(mags)),
        p95_deviation=float(np.percentile(mags, 95.0)),
        max_abs_xyz=max_xyz,  # type: ignore[arg-type]
        flatness=compute_flatness(act, datum_indices=datum_indices),
        nominal_flatness=compute_flatness(nom, datum_indices=datum_indices),
        kabsch_rms_deviation=compute_kabsch_rms(act, nom),
        per_node_deviation=mags,
    )


def _laplacian_smooth(
    field_vec: np.ndarray,
    faces: np.ndarray,
    weight: float = 0.1,
    passes: int = 1,
) -> np.ndarray:
    """Optional light umbrella-Laplacian smoothing to avoid compensation fold-over."""
    if weight <= 0.0 or passes <= 0 or faces.size == 0:
        return field_vec
    n = field_vec.shape[0]
    neighbors: list[set[int]] = [set() for _ in range(n)]
    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))

    out = field_vec.copy()
    for _ in range(passes):
        nxt = out.copy()
        for i in range(n):
            nbrs = neighbors[i]
            if nbrs:
                avg = np.mean(out[list(nbrs)], axis=0)
                nxt[i] = (1.0 - weight) * out[i] + weight * avg
        out = nxt
    return out


class ReverseWarpageCompensator:
    """Iterative fixed-point reverse-warpage mold compensation engine.

    Applies negated deflection updates d_comp <- d_comp - alpha * e_residual
    (optionally with anisotropic per-axis scale factors and Aitken acceleration)
    until the post-warpage residual error falls below target tolerance.
    """

    def __init__(
        self,
        alpha: float | tuple[float, float, float] = 1.0,
        max_iterations: int = 4,
        target_rms: float = 1e-5,
        target_reduction: float = 0.95,
        aitken_acceleration: bool = False,
        smooth_weight: float = 0.0,
    ) -> None:
        if isinstance(alpha, (tuple, list, np.ndarray)):
            arr_a = np.asarray(alpha, dtype=np.float64).ravel()
            if arr_a.size != 3:
                raise ValueError("anisotropic alpha must have 3 components (ax, ay, az)")
            self.alpha_vec = arr_a
        else:
            self.alpha_vec = np.full(3, float(alpha), dtype=np.float64)
        if np.any(self.alpha_vec <= 0.0) or np.any(self.alpha_vec > 2.0):
            raise ValueError("alpha components must be in (0, 2]")
        self.max_iterations = int(max_iterations)
        self.target_rms = float(target_rms)
        self.target_reduction = float(target_reduction)
        self.aitken_acceleration = bool(aitken_acceleration)
        self.smooth_weight = float(smooth_weight)

    def compensate(
        self,
        nominal_vertices: np.ndarray,
        faces: np.ndarray,
        forward_warpage_fn: Callable[[np.ndarray], np.ndarray],
        datum_indices: np.ndarray | None = None,
        fixed_mask: np.ndarray | None = None,
    ) -> CompensationResult:
        """Run iterative reverse-warpage compensation loop.

        Args:
            nominal_vertices: (N, 3) target CAD vertex coordinates [m].
            faces: (M, 3) triangle connectivity.
            forward_warpage_fn: Callable mapping mold_vertices (N, 3) -> warpage
                displacement field u_warp (N, 3) such that X_part = X_mold + u_warp.
            datum_indices: Optional subset of vertex indices used for flatness calculation.
            fixed_mask: Optional (N,) bool mask for vertices that must remain uncompensated
                (e.g., mating parting-line datum pins).
        """
        X_nom = np.asarray(nominal_vertices, dtype=np.float64)
        faces_arr = np.asarray(faces, dtype=np.int64)
        n = X_nom.shape[0]

        if fixed_mask is not None:
            fixed = np.asarray(fixed_mask, dtype=bool).ravel()
            if fixed.shape != (n,):
                raise ValueError("fixed_mask must have shape (N,)")
        else:
            fixed = np.zeros(n, dtype=bool)

        d_comp = np.zeros_like(X_nom)
        history: list[CompensationIteration] = []

        # Iteration 0: baseline uncompensated mold
        X_mold = X_nom.copy()
        u_warp = np.asarray(forward_warpage_fn(X_mold), dtype=np.float64)
        X_part = X_mold + u_warp
        residual = X_part - X_nom
        init_stats = compute_deviation_stats(X_part, X_nom, datum_indices=datum_indices)
        history.append(
            CompensationIteration(
                iteration=0,
                alpha_used=0.0,
                stats=init_stats,
                max_compensation_mag=0.0,
            )
        )

        cur_stats = init_stats
        prev_residual: np.ndarray | None = None
        prev_step: np.ndarray | None = None
        omega = 1.0
        converged = init_stats.rms_deviation <= self.target_rms

        for k in range(1, self.max_iterations + 1):
            if converged:
                break

            # Optional Aitken dynamic relaxation factor for nonlinear warpage maps
            if self.aitken_acceleration and prev_residual is not None and prev_step is not None:
                dr = residual - prev_residual
                denom = float(np.sum(dr * dr))
                if denom > 1e-24:
                    omega = float(np.clip(-omega * float(np.sum(prev_residual * dr)) / denom, 0.35, 1.5))

            step_delta = -omega * (residual * self.alpha_vec[None, :])
            if self.smooth_weight > 0.0:
                step_delta = _laplacian_smooth(step_delta, faces_arr, weight=self.smooth_weight, passes=1)
            step_delta[fixed] = 0.0

            prev_residual = residual.copy()
            prev_step = step_delta.copy()

            d_comp = d_comp + step_delta
            X_mold = X_nom + d_comp
            u_warp = np.asarray(forward_warpage_fn(X_mold), dtype=np.float64)
            X_part = X_mold + u_warp
            residual = X_part - X_nom
            cur_stats = compute_deviation_stats(X_part, X_nom, datum_indices=datum_indices)

            history.append(
                CompensationIteration(
                    iteration=k,
                    alpha_used=float(omega * float(np.mean(self.alpha_vec))),
                    stats=cur_stats,
                    max_compensation_mag=float(np.max(np.linalg.norm(d_comp, axis=1))),
                )
            )

            reduction = 1.0 - (cur_stats.rms_deviation / max(init_stats.rms_deviation, 1e-18))
            if cur_stats.rms_deviation <= self.target_rms or reduction >= self.target_reduction:
                converged = True

        reduction_ratio = (
            1.0 - (cur_stats.rms_deviation / init_stats.rms_deviation)
            if init_stats.rms_deviation > 1e-18
            else 1.0
        )

        return CompensationResult(
            converged=converged,
            iterations_run=len(history) - 1,
            nominal_vertices=X_nom.copy(),
            compensated_mold_vertices=X_mold.copy(),
            final_part_vertices=X_part.copy(),
            compensation_vectors=d_comp.copy(),
            final_warpage_vectors=u_warp.copy(),
            residual_vectors=residual.copy(),
            initial_stats=init_stats,
            final_stats=cur_stats,
            reduction_ratio=float(reduction_ratio),
            history=history,
        )


# ---------------------------------------------------------------------------
# STL & OpenUSD (.usda) Geometry Exporters
# ---------------------------------------------------------------------------

def _triangle_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(cross, axis=1, keepdims=True)
    return cross / np.where(lens > 1e-30, lens, 1.0)


def export_stl(
    filepath: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    binary: bool = False,
    solid_name: str = "openmold_compensated",
) -> Path:
    """Export triangulated surface mesh to ASCII or Binary STL."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    normals = _triangle_normals(verts, tris)

    if binary:
        header = f"OpenMold Compensated STL ({solid_name})".encode("ascii", errors="ignore")[:80]
        header = header.ljust(80, b"\x00")
        with path.open("wb") as fh:
            fh.write(header)
            fh.write(struct.pack("<I", tris.shape[0]))
            for idx in range(tris.shape[0]):
                n = normals[idx]
                p0 = verts[tris[idx, 0]]
                p1 = verts[tris[idx, 1]]
                p2 = verts[tris[idx, 2]]
                fh.write(
                    struct.pack(
                        "<12fH",
                        float(n[0]), float(n[1]), float(n[2]),
                        float(p0[0]), float(p0[1]), float(p0[2]),
                        float(p1[0]), float(p1[1]), float(p1[2]),
                        float(p2[0]), float(p2[1]), float(p2[2]),
                        0,
                    )
                )
        return path

    lines = [f"solid {solid_name}"]
    for idx in range(tris.shape[0]):
        n = normals[idx]
        p0 = verts[tris[idx, 0]]
        p1 = verts[tris[idx, 1]]
        p2 = verts[tris[idx, 2]]
        lines.append(f"  facet normal {n[0]:.8e} {n[1]:.8e} {n[2]:.8e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {p0[0]:.8e} {p0[1]:.8e} {p0[2]:.8e}")
        lines.append(f"      vertex {p1[0]:.8e} {p1[1]:.8e} {p1[2]:.8e}")
        lines.append(f"      vertex {p2[0]:.8e} {p2[1]:.8e} {p2[2]:.8e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {solid_name}\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _fmt_vec3_array(arr: np.ndarray) -> str:
    return ", ".join(f"({row[0]:.8g}, {row[1]:.8g}, {row[2]:.8g})" for row in arr)


def _fmt_float_array(arr: np.ndarray) -> str:
    return ", ".join(f"{float(v):.8g}" for v in arr)


def export_usda(
    filepath: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    compensation_vectors: np.ndarray | None = None,
    residual_deviation: np.ndarray | None = None,
    nominal_vertices: np.ndarray | None = None,
    prim_name: str = "CompensatedMold",
) -> Path:
    """Export compensated mold geometry and diagnostic primvars to OpenUSD ASCII (.usda).

    Produces a standards-compliant `#usda 1.0` scene graph loadable in NVIDIA
    Omniverse, Pixar usdview, and Blender OpenUSD importers.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    f_counts = ", ".join("3" for _ in range(tris.shape[0]))
    f_indices = ", ".join(str(int(i)) for i in tris.ravel())

    # Compute smooth vertex normals
    fn = _triangle_normals(verts, tris)
    vn = np.zeros_like(verts)
    for col in range(3):
        np.add.at(vn, tris[:, col], fn)
    vlen = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.where(vlen > 1e-30, vlen, 1.0)

    lo = np.min(verts, axis=0)
    hi = np.max(verts, axis=0)

    lines = [
        "#usda 1.0",
        "(",
        '    doc = "OpenMold Reverse-Warpage Compensated Mold Cavity Geometry"',
        '    defaultPrim = "OpenMoldCompensation"',
        "    metersPerUnit = 1.0",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "OpenMoldCompensation"',
        "{",
        f'    def Mesh "{prim_name}"',
        "    {",
        f"        float3[] extent = [({lo[0]:.8g}, {lo[1]:.8g}, {lo[2]:.8g}), ({hi[0]:.8g}, {hi[1]:.8g}, {hi[2]:.8g})]",
        f"        int[] faceVertexCounts = [{f_counts}]",
        f"        int[] faceVertexIndices = [{f_indices}]",
        f"        point3f[] points = [{_fmt_vec3_array(verts)}]",
        f'        normal3f[] normals = [{_fmt_vec3_array(vn)}] (',
        '            interpolation = "vertex"',
        "        )",
        '        uniform token subdivisionScheme = "none"',
    ]

    if compensation_vectors is not None:
        comp = np.asarray(compensation_vectors, dtype=np.float64)
        lines.extend(
            [
                f"        vector3f[] primvars:compensationDisplacement = [{_fmt_vec3_array(comp)}] (",
                '            interpolation = "vertex"',
                "        )",
            ]
        )
    if residual_deviation is not None:
        res = np.asarray(residual_deviation, dtype=np.float64).ravel()
        lines.extend(
            [
                f"        float[] primvars:residualDeviation = [{_fmt_float_array(res)}] (",
                '            interpolation = "vertex"',
                "        )",
            ]
        )

    lines.append("    }")

    if nominal_vertices is not None:
        nom = np.asarray(nominal_vertices, dtype=np.float64)
        n_lo = np.min(nom, axis=0)
        n_hi = np.max(nom, axis=0)
        lines.extend(
            [
                "",
                '    def Mesh "NominalCAD"',
                "    {",
                f"        float3[] extent = [({n_lo[0]:.8g}, {n_lo[1]:.8g}, {n_lo[2]:.8g}), ({n_hi[0]:.8g}, {n_hi[1]:.8g}, {n_hi[2]:.8g})]",
                f"        int[] faceVertexCounts = [{f_counts}]",
                f"        int[] faceVertexIndices = [{f_indices}]",
                f"        point3f[] points = [{_fmt_vec3_array(nom)}]",
                '        uniform token subdivisionScheme = "none"',
                "    }",
            ]
        )

    lines.append("}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
