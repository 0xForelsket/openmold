# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""Gate-Location Advisor for 3D injection-molded parts.

Computes flow-resistance weighted geodesic distances (Hele-Shaw power-law
hydraulic resistance scaling L / H^(1 + 2n)) and thickness-weighted gate
suitability scores across all candidate surface nodes/faces on a 3D mesh.
Ranks optimal single-gate and multi-gate placements minimizing peak fill
pressure and flow-path imbalance, and predicts inter-gate weld-line fronts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Iterable, Sequence

import numpy as np


@dataclass
class SurfaceMesh:
    """Triangulated 3D part surface mesh with optional wall thickness field.

    Attributes:
        vertices: (N, 3) float64 vertex positions in meters.
        faces: (M, 3) int64 triangle vertex indices.
        thickness: Optional (N,) float64 local wall thickness [m] per vertex.
            If omitted, estimated automatically or defaulted to 2 mm.
        excluded_mask: Optional (N,) bool mask where True marks no-gate zones
            (e.g., cosmetic A-surfaces, sealing lands, or sliding cores).
    """

    vertices: np.ndarray
    faces: np.ndarray
    thickness: np.ndarray | None = None
    excluded_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"vertices must have shape (N, 3), got {self.vertices.shape}")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces must have shape (M, 3), got {self.faces.shape}")
        n_verts = self.vertices.shape[0]
        if self.faces.size > 0 and (self.faces.min() < 0 or self.faces.max() >= n_verts):
            raise ValueError("face vertex indices out of bounds")

        if self.thickness is None:
            self.thickness = estimate_wall_thickness(self.vertices, self.faces)
        else:
            self.thickness = np.asarray(self.thickness, dtype=np.float64)
            if self.thickness.shape == (self.faces.shape[0],) and self.faces.shape[0] != n_verts:
                self.thickness = _face_to_vertex_field(self.thickness, self.faces, n_verts)
            if self.thickness.shape != (n_verts,):
                raise ValueError(
                    f"thickness must have shape ({n_verts},) or ({self.faces.shape[0]},), "
                    f"got {self.thickness.shape}"
                )
            if np.any(self.thickness <= 0.0):
                raise ValueError("wall thickness must be strictly positive")

        if self.excluded_mask is None:
            self.excluded_mask = np.zeros(n_verts, dtype=bool)
        else:
            self.excluded_mask = np.asarray(self.excluded_mask, dtype=bool)
            if self.excluded_mask.shape != (n_verts,):
                raise ValueError(f"excluded_mask must have shape ({n_verts},)")

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    def face_normals_and_areas(self) -> tuple[np.ndarray, np.ndarray]:
        """Return unit face normals (M, 3) and triangle areas (M,)."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        dbl_area = np.linalg.norm(cross, axis=1)
        areas = 0.5 * dbl_area
        safe = np.where(dbl_area > 1e-30, dbl_area, 1.0)
        normals = cross / safe[:, None]
        return normals, areas

    def vertex_areas(self) -> np.ndarray:
        """Compute lumped barycentric area per vertex (N,)."""
        _, face_areas = self.face_normals_and_areas()
        v_areas = np.zeros(self.num_vertices, dtype=np.float64)
        third = face_areas / 3.0
        for col in range(3):
            np.add.at(v_areas, self.faces[:, col], third)
        return v_areas

    def vertex_normals(self) -> np.ndarray:
        """Compute area-weighted unit vertex normals (N, 3)."""
        f_normals, f_areas = self.face_normals_and_areas()
        weighted = f_normals * f_areas[:, None]
        v_norm = np.zeros_like(self.vertices)
        for col in range(3):
            np.add.at(v_norm, self.faces[:, col], weighted)
        lengths = np.linalg.norm(v_norm, axis=1, keepdims=True)
        lengths = np.where(lengths > 1e-30, lengths, 1.0)
        return v_norm / lengths

    @classmethod
    def from_rectangular_plate(
        cls,
        lx: float = 0.12,
        ly: float = 0.08,
        nx: int = 12,
        ny: int = 8,
        thickness: float | np.ndarray = 0.002,
        z0: float = 0.0,
    ) -> "SurfaceMesh":
        """Create a triangulated rectangular plate mid-surface mesh."""
        if nx < 2 or ny < 2:
            raise ValueError("nx and ny must be >= 2")
        xs = np.linspace(0.0, lx, nx + 1)
        ys = np.linspace(0.0, ly, ny + 1)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        zz = np.full_like(xx, z0)
        vertices = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

        faces = []
        stride = ny + 1
        for i in range(nx):
            for j in range(ny):
                v00 = i * stride + j
                v10 = (i + 1) * stride + j
                v11 = (i + 1) * stride + (j + 1)
                v01 = i * stride + (j + 1)
                # Alternate diagonals for symmetric geodesic graph
                if (i + j) % 2 == 0:
                    faces.append((v00, v10, v11))
                    faces.append((v00, v11, v01))
                else:
                    faces.append((v00, v10, v01))
                    faces.append((v10, v11, v01))

        faces_arr = np.asarray(faces, dtype=np.int64)
        if np.ndim(thickness) == 0:
            thick_arr = np.full(vertices.shape[0], float(thickness), dtype=np.float64)
        else:
            thick_arr = np.asarray(thickness, dtype=np.float64).ravel()
        return cls(vertices=vertices, faces=faces_arr, thickness=thick_arr)

    @classmethod
    def from_box_shell(
        cls,
        lx: float = 0.10,
        ly: float = 0.06,
        lz: float = 0.03,
        nx: int = 8,
        ny: int = 6,
        nz: int = 4,
        wall_thickness: float = 0.0025,
    ) -> "SurfaceMesh":
        """Create an open-bottom thin-wall rectangular enclosure (5 faces)."""
        verts_map: dict[tuple[int, int, int], int] = {}
        verts_list: list[tuple[float, float, float]] = []
        faces: list[tuple[int, int, int]] = []

        dx, dy, dz = lx / nx, ly / ny, lz / nz

        def get_v(ix: int, iy: int, iz: int) -> int:
            key = (ix, iy, iz)
            if key not in verts_map:
                verts_map[key] = len(verts_list)
                verts_list.append((ix * dx, iy * dy, iz * dz))
            return verts_map[key]

        def add_quad(a: int, b: int, c: int, d: int, flip: bool = False) -> None:
            if not flip:
                faces.append((a, b, c))
                faces.append((a, c, d))
            else:
                faces.append((a, c, b))
                faces.append((a, d, c))

        # Top face (iz == nz)
        for i in range(nx):
            for j in range(ny):
                add_quad(
                    get_v(i, j, nz),
                    get_v(i + 1, j, nz),
                    get_v(i + 1, j + 1, nz),
                    get_v(i, j + 1, nz),
                )
        # Side walls: y = 0 and y = ny
        for i in range(nx):
            for k in range(nz):
                add_quad(
                    get_v(i, 0, k),
                    get_v(i + 1, 0, k),
                    get_v(i + 1, 0, k + 1),
                    get_v(i, 0, k + 1),
                )
                add_quad(
                    get_v(i, ny, k),
                    get_v(i + 1, ny, k),
                    get_v(i + 1, ny, k + 1),
                    get_v(i, ny, k + 1),
                    flip=True,
                )
        # Side walls: x = 0 and x = nx
        for j in range(ny):
            for k in range(nz):
                add_quad(
                    get_v(0, j, k),
                    get_v(0, j + 1, k),
                    get_v(0, j + 1, k + 1),
                    get_v(0, j, k + 1),
                    flip=True,
                )
                add_quad(
                    get_v(nx, j, k),
                    get_v(nx, j + 1, k),
                    get_v(nx, j + 1, k + 1),
                    get_v(nx, j, k + 1),
                )

        vertices = np.asarray(verts_list, dtype=np.float64)
        thick = np.full(vertices.shape[0], float(wall_thickness), dtype=np.float64)
        return cls(vertices=vertices, faces=np.asarray(faces, dtype=np.int64), thickness=thick)


@dataclass
class GateCandidate:
    """Evaluated single-gate candidate metrics."""

    node_id: int
    position: np.ndarray
    score: float
    max_flow_resistance: float
    mean_flow_resistance: float
    max_geodesic_distance: float
    flow_balance_index: float
    local_thickness: float


@dataclass
class MultiGateRecommendation:
    """Evaluated multi-gate configuration."""

    gate_node_ids: list[int]
    gate_positions: np.ndarray
    max_flow_resistance: float
    branch_resistance_imbalance: float
    area_imbalance: float
    overall_score: float
    voronoi_gate_ids: np.ndarray
    flow_resistance_field: np.ndarray
    weld_line_edges: list[tuple[int, int]]


@dataclass
class GateAdviceResult:
    """Full output from GateAdvisor evaluation."""

    best_single_gate: GateCandidate
    ranked_candidates: list[GateCandidate]
    node_scores: np.ndarray
    face_scores: np.ndarray
    node_max_resistance: np.ndarray
    best_gate_flow_resistance: np.ndarray
    best_gate_geodesic_distance: np.ndarray
    multi_gate_recommendations: dict[int, MultiGateRecommendation] = field(default_factory=dict)


def _face_to_vertex_field(face_values: np.ndarray, faces: np.ndarray, n_verts: int) -> np.ndarray:
    accum = np.zeros(n_verts, dtype=np.float64)
    counts = np.zeros(n_verts, dtype=np.float64)
    for col in range(3):
        np.add.at(accum, faces[:, col], face_values)
        np.add.at(counts, faces[:, col], 1.0)
    return accum / np.maximum(counts, 1.0)


def estimate_wall_thickness(
    vertices: np.ndarray,
    faces: np.ndarray,
    default_thickness: float = 0.002,
) -> np.ndarray:
    """Estimate local wall thickness from opposing-surface vertex pairing.

    For open mid-surface shells (no opposing wall), smoothly falls back to
    `default_thickness`.
    """
    n = vertices.shape[0]
    if n == 0 or faces.shape[0] == 0:
        return np.full(n, default_thickness, dtype=np.float64)

    # Compute vertex normals
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices)
    for col in range(3):
        np.add.at(vn, faces[:, col], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.where(norms > 1e-30, norms, 1.0)

    # Only run pairwise opposing-normal check for moderate surface meshes
    bbox_diag = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    if n > 1500 or bbox_diag <= 1e-12:
        return np.full(n, default_thickness, dtype=np.float64)

    # Check if opposing normals exist at all (closed 3D thin-wall shell vs mid-surface)
    dot_mat = vn @ vn.T
    if float(dot_mat.min()) > -0.7:
        return np.full(n, default_thickness, dtype=np.float64)

    diff = vertices[None, :, :] - vertices[:, None, :]  # (N, N, 3)
    dist = np.linalg.norm(diff, axis=2)
    # Opposing wall lies roughly along -vn[i] with normal dot < -0.7
    proj = -np.einsum("ijk,ik->ij", diff, vn)
    opp_mask = (dot_mat < -0.7) & (proj > 1e-6) & (dist < 0.25 * bbox_diag)
    thickness = np.full(n, default_thickness, dtype=np.float64)
    has_opp = np.any(opp_mask, axis=1)
    if np.any(has_opp):
        masked_dist = np.where(opp_mask, dist, np.inf)
        min_d = np.min(masked_dist, axis=1)
        valid = has_opp & np.isfinite(min_d)
        thickness[valid] = np.clip(min_d[valid], 1e-4, 0.25 * bbox_diag)
    return thickness


class GateAdvisor:
    """Flow-resistance & thickness-weighted optimal gate-location advisor.

    Uses Hele-Shaw thin-wall hydraulic resistance scaling:
        dR = ds / (H_edge ^ (1 + 2 * power_law_n))
    so flow preferentially traverses thick runners/bosses and penalizes
    long thin sections accurately.
    """

    def __init__(
        self,
        power_law_n: float = 0.35,
        weight_pressure: float = 0.55,
        weight_balance: float = 0.25,
        weight_thickness: float = 0.20,
        thickness_exponent: float = 0.75,
    ) -> None:
        if not (0.05 <= power_law_n <= 1.0):
            raise ValueError("power_law_n must be in [0.05, 1.0]")
        w_sum = weight_pressure + weight_balance + weight_thickness
        if w_sum <= 0.0:
            raise ValueError("weights must sum to a positive number")
        self.power_law_n = float(power_law_n)
        self.weight_pressure = float(weight_pressure / w_sum)
        self.weight_balance = float(weight_balance / w_sum)
        self.weight_thickness = float(weight_thickness / w_sum)
        self.thickness_exponent = float(thickness_exponent)

    def _build_graph(
        self, mesh: SurfaceMesh
    ) -> tuple[list[list[tuple[int, float, float]]], list[tuple[int, int]]]:
        """Build undirected weighted adjacency list: adj[u] -> [(v, d_res, d_geo)]."""
        n = mesh.num_vertices
        thick = mesh.thickness
        assert thick is not None
        exp = 1.0 + 2.0 * self.power_law_n
        # Normalize thickness by median so resistance numbers stay O(L) well-conditioned
        h_ref = float(np.median(thick))

        edge_set: set[tuple[int, int]] = set()
        for f in mesh.faces:
            a, b, c = int(f[0]), int(f[1]), int(f[2])
            for u, v in ((a, b), (b, c), (c, a)):
                if u > v:
                    u, v = v, u
                edge_set.add((u, v))

        edges = sorted(edge_set)
        adj: list[list[tuple[int, float, float]]] = [[] for _ in range(n)]
        verts = mesh.vertices
        for u, v in edges:
            d_geo = float(np.linalg.norm(verts[v] - verts[u]))
            h_edge = 0.5 * (float(thick[u]) + float(thick[v]))
            d_res = d_geo / ((h_edge / h_ref) ** exp)
            adj[u].append((v, d_res, d_geo))
            adj[v].append((u, d_res, d_geo))
        return adj, edges

    @staticmethod
    def _dijkstra_multi_source(
        adj: list[list[tuple[int, float, float]]],
        sources: Sequence[int],
        use_resistance: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Multi-source Dijkstra returning (distance_field, nearest_source_index)."""
        n = len(adj)
        dist = np.full(n, np.inf, dtype=np.float64)
        owner = np.full(n, -1, dtype=np.int64)
        heap: list[tuple[float, int, int]] = []
        for idx, src in enumerate(sources):
            dist[src] = 0.0
            owner[src] = idx
            heapq.heappush(heap, (0.0, src, idx))

        while heap:
            d_u, u, src_idx = heapq.heappop(heap)
            if d_u > dist[u]:
                continue
            for v, d_res, d_geo in adj[u]:
                w = d_res if use_resistance else d_geo
                nd = d_u + w
                if nd < dist[v]:
                    dist[v] = nd
                    owner[v] = src_idx
                    heapq.heappush(heap, (nd, v, src_idx))
        return dist, owner

    @staticmethod
    def _boundary_vertices(mesh: SurfaceMesh) -> np.ndarray:
        """Return indices of mesh boundary vertices (or all vertices if closed)."""
        edge_counts: dict[tuple[int, int], int] = {}
        for f in mesh.faces:
            a, b, c = int(f[0]), int(f[1]), int(f[2])
            for u, v in ((a, b), (b, c), (c, a)):
                if u > v:
                    u, v = v, u
                edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1
        b_verts: set[int] = set()
        for (u, v), cnt in edge_counts.items():
            if cnt == 1:
                b_verts.add(u)
                b_verts.add(v)
        if not b_verts:
            return np.arange(mesh.num_vertices, dtype=np.int64)
        return np.array(sorted(b_verts), dtype=np.int64)

    def analyze(
        self,
        mesh: SurfaceMesh,
        candidate_nodes: Sequence[int] | None = None,
        multi_gate_counts: Iterable[int] = (),
        top_k: int = 10,
    ) -> GateAdviceResult:
        """Compute suitability heatmap across the mesh and rank optimal gates.

        Args:
            mesh: Part surface mesh.
            candidate_nodes: Optional subset of vertex IDs to consider as gate
                candidates. Defaults to all non-excluded vertices.
            multi_gate_counts: Optional iterable of gate counts K >= 2 to optimize.
            top_k: Number of top-ranked single-gate candidates to return.

        Returns:
            GateAdviceResult with ranked single gates, per-node/per-face scores,
            and optional multi-gate recommendations.
        """
        n = mesh.num_vertices
        adj, edges = self._build_graph(mesh)
        thick = mesh.thickness
        assert thick is not None
        excluded = mesh.excluded_mask
        assert excluded is not None

        if candidate_nodes is None:
            candidates = [i for i in range(n) if not excluded[i]]
        else:
            candidates = [int(i) for i in candidate_nodes if not excluded[int(i)]]
        if not candidates:
            raise ValueError("No eligible candidate gate nodes available")

        boundary_ids = self._boundary_vertices(mesh)
        h_max = float(np.max(thick[candidates]))

        max_res = np.full(n, np.inf, dtype=np.float64)
        mean_res = np.full(n, np.inf, dtype=np.float64)
        max_geo = np.full(n, np.inf, dtype=np.float64)
        balance_idx = np.zeros(n, dtype=np.float64)

        # Cache resistance fields for multi-gate reuse if mesh is moderate
        res_cache: dict[int, np.ndarray] = {}
        store_cache = len(candidates) <= 600 and n <= 1200

        for u in candidates:
            d_res, _ = self._dijkstra_multi_source(adj, [u], use_resistance=True)
            finite_mask = np.isfinite(d_res)
            if not np.any(finite_mask):
                continue
            r_vals = d_res[finite_mask]
            r_max = float(np.max(r_vals))
            r_mean = float(np.mean(r_vals))
            max_res[u] = r_max
            mean_res[u] = r_mean

            # Balance index: uniformity of arrival flow resistance at mesh perimeter / extremes
            b_res = d_res[boundary_ids]
            b_res = b_res[np.isfinite(b_res)]
            if b_res.size > 1 and float(np.mean(b_res)) > 1e-15:
                cv_b = float(np.std(b_res) / np.mean(b_res))
                balance_idx[u] = 1.0 / (1.0 + cv_b)
            else:
                balance_idx[u] = 1.0

            d_geo, _ = self._dijkstra_multi_source(adj, [u], use_resistance=False)
            g_vals = d_geo[np.isfinite(d_geo)]
            max_geo[u] = float(np.max(g_vals)) if g_vals.size > 0 else np.inf

            if store_cache:
                res_cache[u] = d_res

        valid_cand = [u for u in candidates if np.isfinite(max_res[u])]
        if not valid_cand:
            raise RuntimeError("Mesh graph is disconnected or empty; no finite paths found")

        r_min_global = float(np.min(max_res[valid_cand]))
        r_max_global = float(np.max(max_res[valid_cand]))

        node_scores = np.zeros(n, dtype=np.float64)
        scored_candidates: list[GateCandidate] = []

        for u in valid_cand:
            # Pressure efficiency score: 1.0 at minimum max_flow_resistance
            if r_max_global > r_min_global + 1e-15:
                s_press = r_min_global / max_res[u]
            else:
                s_press = 1.0

            s_bal = balance_idx[u]
            s_thick = float((thick[u] / h_max) ** self.thickness_exponent) if h_max > 0 else 1.0

            score = (
                self.weight_pressure * s_press
                + self.weight_balance * s_bal
                + self.weight_thickness * s_thick
            )
            node_scores[u] = score
            scored_candidates.append(
                GateCandidate(
                    node_id=u,
                    position=mesh.vertices[u].copy(),
                    score=float(score),
                    max_flow_resistance=float(max_res[u]),
                    mean_flow_resistance=float(mean_res[u]),
                    max_geodesic_distance=float(max_geo[u]),
                    flow_balance_index=float(s_bal),
                    local_thickness=float(thick[u]),
                )
            )

        # Normalize node_scores to [0, 1] for clean visualization while preserving ranking
        top_raw = max(c.score for c in scored_candidates)
        if top_raw > 1e-15:
            node_scores = node_scores / top_raw
            for c in scored_candidates:
                c.score = float(c.score / top_raw)

        scored_candidates.sort(key=lambda c: (-c.score, c.max_flow_resistance))
        best_single = scored_candidates[0]

        best_res_field, _ = self._dijkstra_multi_source(adj, [best_single.node_id], use_resistance=True)
        best_geo_field, _ = self._dijkstra_multi_source(adj, [best_single.node_id], use_resistance=False)

        face_scores = node_scores[mesh.faces].mean(axis=1)

        multi_recs: dict[int, MultiGateRecommendation] = {}
        for k in multi_gate_counts:
            if k >= 2:
                multi_recs[int(k)] = self._optimize_multi_gate(
                    mesh=mesh,
                    adj=adj,
                    edges=edges,
                    candidates=valid_cand,
                    n_gates=int(k),
                    res_cache=res_cache,
                    single_min_res=r_min_global,
                )

        return GateAdviceResult(
            best_single_gate=best_single,
            ranked_candidates=scored_candidates[: max(1, top_k)],
            node_scores=node_scores,
            face_scores=face_scores,
            node_max_resistance=max_res,
            best_gate_flow_resistance=best_res_field,
            best_gate_geodesic_distance=best_geo_field,
            multi_gate_recommendations=multi_recs,
        )

    def _optimize_multi_gate(
        self,
        mesh: SurfaceMesh,
        adj: list[list[tuple[int, float, float]]],
        edges: list[tuple[int, int]],
        candidates: list[int],
        n_gates: int,
        res_cache: dict[int, np.ndarray],
        single_min_res: float,
    ) -> MultiGateRecommendation:
        """Optimize K-gate placement via farthest-point init + Voronoi medoid refinement."""
        if n_gates > len(candidates):
            raise ValueError(f"Requested {n_gates} gates, only {len(candidates)} candidates available")

        v_areas = mesh.vertex_areas()
        thick = mesh.thickness
        assert thick is not None
        h_max = float(np.max(thick[candidates]))

        def get_single_dist(u: int) -> np.ndarray:
            if u not in res_cache:
                d, _ = self._dijkstra_multi_source(adj, [u], use_resistance=True)
                res_cache[u] = d
            return res_cache[u]

        def eval_gate_set(gates: list[int]) -> tuple[float, np.ndarray, np.ndarray, float, float, float]:
            dists = np.vstack([get_single_dist(g) for g in gates])  # (K, N)
            owner = np.argmin(dists, axis=0)
            min_d = dists[owner, np.arange(dists.shape[1])]
            max_r = float(np.max(min_d))

            branch_max = np.zeros(len(gates), dtype=np.float64)
            branch_area = np.zeros(len(gates), dtype=np.float64)
            for idx in range(len(gates)):
                mask = owner == idx
                if np.any(mask):
                    branch_max[idx] = float(np.max(min_d[mask]))
                    branch_area[idx] = float(np.sum(v_areas[mask]))
            res_imb = (
                float((np.max(branch_max) - np.min(branch_max)) / max(np.max(branch_max), 1e-15))
                if len(gates) > 1
                else 0.0
            )
            area_imb = (
                float((np.max(branch_area) - np.min(branch_area)) / max(np.max(branch_area), 1e-15))
                if len(gates) > 1
                else 0.0
            )
            thick_pen = float(np.mean([1.0 - (thick[g] / h_max) ** self.thickness_exponent for g in gates]))
            # Lower objective is better
            obj = (
                (max_r / max(single_min_res, 1e-15))
                + 0.35 * res_imb
                + 0.20 * area_imb
                + 0.15 * thick_pen
            )
            return obj, min_d, owner, max_r, res_imb, area_imb

        def _lloyd_minimax_refine(init_gates: list[int]) -> list[int]:
            cur = list(init_gates)
            cand_set_local = set(candidates)
            for _ in range(10):
                dists = np.vstack([get_single_dist(g) for g in cur])
                owner = np.argmin(dists, axis=0)
                updated: list[int] = []
                used: set[int] = set()
                for k_idx in range(n_gates):
                    cell_mask = owner == k_idx
                    cell_verts = np.where(cell_mask)[0]
                    cell_cands = [int(i) for i in cell_verts if int(i) in cand_set_local and int(i) not in used]
                    if not cell_cands:
                        updated.append(cur[k_idx])
                        used.add(cur[k_idx])
                        continue
                    if len(cell_cands) > 90:
                        step = max(1, len(cell_cands) // 90)
                        trial_cands = cell_cands[::step]
                    else:
                        trial_cands = cell_cands
                    best_c = cur[k_idx]
                    best_key = (np.inf, np.inf)
                    for c in trial_cands:
                        d_cell = get_single_dist(c)[cell_verts]
                        key = (float(np.max(d_cell)), float(np.mean(d_cell)))
                        if key < best_key:
                            best_key = key
                            best_c = c
                    updated.append(best_c)
                    used.add(best_c)
                if updated == cur:
                    break
                cur = updated
            return cur

        # Seed A: Principal-axis quantile seeding (naturally aligns along longest part axis)
        cand_pts = mesh.vertices[candidates]
        centered_pts = cand_pts - np.mean(cand_pts, axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(centered_pts, full_matrices=False)
        proj = centered_pts @ vh[0]
        p_min, p_max = float(np.min(proj)), float(np.max(proj))
        pca_seeds: list[int] = []
        for k_idx in range(n_gates):
            target_p = p_min + (k_idx + 0.5) * (p_max - p_min) / n_gates
            # Pick candidate closest to target_p along principal axis and near transverse center
            t_dist = np.linalg.norm(centered_pts - np.outer(proj, vh[0]), axis=1)
            score_seed = np.abs(proj - target_p) + 0.35 * t_dist
            for chosen in pca_seeds:
                score_seed[candidates.index(chosen)] = np.inf
            pca_seeds.append(candidates[int(np.argmin(score_seed))])

        # Seed B: Farthest-point seeding
        d0 = get_single_dist(candidates[0])
        seed_a = int(candidates[int(np.argmax(d0[candidates]))])
        da = get_single_dist(seed_a)
        seed_b = int(candidates[int(np.argmax(da[candidates]))])
        fp_seeds = [seed_a, seed_b]
        while len(fp_seeds) < n_gates:
            cur_min = np.min(np.vstack([get_single_dist(g) for g in fp_seeds]), axis=0)
            remaining = [c for c in candidates if c not in fp_seeds]
            nxt = int(remaining[int(np.argmax(cur_min[remaining]))])
            fp_seeds.append(nxt)

        # Run Lloyd minimax-Voronoi centering on both seeds and pick the superior solution
        refined_a = _lloyd_minimax_refine(pca_seeds)
        refined_b = _lloyd_minimax_refine(fp_seeds)
        eval_a = eval_gate_set(refined_a)
        eval_b = eval_gate_set(refined_b)
        if eval_a[0] <= eval_b[0]:
            gates = refined_a
            best_obj, best_field, best_owner, best_max_r, best_r_imb, best_a_imb = eval_a
        else:
            gates = refined_b
            best_obj, best_field, best_owner, best_max_r, best_r_imb, best_a_imb = eval_b

        # Fine-tune via coordinate-descent swap refinement
        cand_set = set(candidates)
        for _ in range(10):
            improved = False
            for k_idx in range(n_gates):
                cell_nodes = [int(i) for i in np.where(best_owner == k_idx)[0] if int(i) in cand_set]
                if not cell_nodes:
                    continue
                if len(cell_nodes) > 80:
                    step = max(1, len(cell_nodes) // 80)
                    trial_nodes = cell_nodes[::step]
                else:
                    trial_nodes = cell_nodes

                other_set = {g for j, g in enumerate(gates) if j != k_idx}
                for cand in trial_nodes:
                    if cand in other_set or cand == gates[k_idx]:
                        continue
                    trial = list(gates)
                    trial[k_idx] = cand
                    obj, fld, own, mr, ri, ai = eval_gate_set(trial)
                    if obj < best_obj - 1e-9:
                        gates = trial
                        best_obj, best_field, best_owner = obj, fld, own
                        best_max_r, best_r_imb, best_a_imb = mr, ri, ai
                        improved = True
            if not improved:
                break

        weld_edges = [(u, v) for u, v in edges if best_owner[u] != best_owner[v]]
        overall_score = float(
            np.clip(
                (single_min_res / max(best_max_r * n_gates * 0.5, 1e-15))
                * (1.0 - 0.5 * best_r_imb),
                0.0,
                1.0,
            )
        )

        return MultiGateRecommendation(
            gate_node_ids=list(gates),
            gate_positions=mesh.vertices[gates].copy(),
            max_flow_resistance=best_max_r,
            branch_resistance_imbalance=best_r_imb,
            area_imbalance=best_a_imb,
            overall_score=overall_score,
            voronoi_gate_ids=best_owner,
            flow_resistance_field=best_field,
            weld_line_edges=weld_edges,
        )
