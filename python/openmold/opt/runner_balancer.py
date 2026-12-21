# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""Automated 1D Multi-Cavity Runner Balancer.

Implements an iterative sensitivity-driven diameter optimizer for branching 1D
injection-molding runner trees (cold or hot runners, balanced or unbalanced
multi-cavity family molds). Uses a pure-NumPy Rabinowitsch-corrected power-law
/ Hagen-Poiseuille hydraulic tree solver and supports an optional external
solver hook for `openmold.runners` (C++ 1D non-isothermal runner engine).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Mapping

import numpy as np


@dataclass
class RunnerNodeSpec:
    """Node in a 1D runner tree."""

    node_id: str
    node_type: str  # "inlet", "junction", or "gate"
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class RunnerSegment:
    """1D runner/gate segment connecting start_node -> end_node."""

    segment_id: str
    start_node: str
    end_node: str
    length_m: float
    diameter_m: float
    min_diameter_m: float = 0.002
    max_diameter_m: float = 0.012
    adjustable: bool = True
    role: str = "runner"  # "sprue", "primary", "secondary", "gate"
    frozen_skin_fraction: float = 0.0  # Effective cold-runner wall freeze fraction in [0, 0.45)

    def __post_init__(self) -> None:
        if self.length_m <= 0.0:
            raise ValueError(f"Segment {self.segment_id}: length_m must be > 0")
        if self.diameter_m <= 0.0:
            raise ValueError(f"Segment {self.segment_id}: diameter_m must be > 0")
        if not (0.0 < self.min_diameter_m <= self.max_diameter_m):
            raise ValueError(f"Segment {self.segment_id}: invalid diameter bounds")
        if not (0.0 <= self.frozen_skin_fraction < 0.48):
            raise ValueError(f"Segment {self.segment_id}: frozen_skin_fraction must be in [0, 0.48)")


@dataclass
class CavityTarget:
    """Terminal cavity attached to a gate node."""

    cavity_id: str
    gate_node_id: str
    volume_m3: float
    cavity_resistance_coeff: float = 0.0  # Optional cavity flow impedance C_cav [Pa / (m^3/s)^n]
    back_pressure_Pa: float = 0.0

    def __post_init__(self) -> None:
        if self.volume_m3 <= 0.0:
            raise ValueError(f"Cavity {self.cavity_id}: volume_m3 must be > 0")
        if self.cavity_resistance_coeff < 0.0:
            raise ValueError(f"Cavity {self.cavity_id}: cavity_resistance_coeff must be >= 0")


@dataclass
class PowerLawFluid:
    """Generalized power-law melt rheology: eta(gamma_dot) = K * gamma_dot^(n - 1)."""

    consistency_K: float = 2.2e4  # Pa * s^n
    power_law_n: float = 0.35     # dimensionless in (0, 1]

    def __post_init__(self) -> None:
        if self.consistency_K <= 0.0:
            raise ValueError("consistency_K must be > 0")
        if not (0.05 <= self.power_law_n <= 1.0):
            raise ValueError("power_law_n must be in [0.05, 1.0]")


@dataclass
class RunnerNetworkEval:
    """Hydraulic evaluation snapshot of a 1D runner network."""

    inlet_pressure_Pa: float
    node_pressures_Pa: dict[str, float]
    segment_flows_m3_s: dict[str, float]
    segment_pressure_drops_Pa: dict[str, float]
    cavity_flows_m3_s: dict[str, float]
    cavity_fill_times_s: dict[str, float]
    fill_time_imbalance: float  # (t_max - t_min) / t_max
    fill_time_cv: float         # std(t) / mean(t)


@dataclass
class RunnerBalanceResult:
    """Result returned by RunnerBalancer.balance()."""

    converged: bool
    iterations: int
    initial_diameters_m: dict[str, float]
    balanced_diameters_m: dict[str, float]
    initial_eval: RunnerNetworkEval
    final_eval: RunnerNetworkEval
    imbalance_history: list[float] = field(default_factory=list)
    pressure_history_Pa: list[float] = field(default_factory=list)


class RunnerTreeModel:
    """Pure-NumPy Rabinowitsch power-law hydraulic solver for branching runner trees."""

    def __init__(
        self,
        nodes: list[RunnerNodeSpec],
        segments: list[RunnerSegment],
        cavities: list[CavityTarget],
        fluid: PowerLawFluid | None = None,
        target_fill_time_s: float = 1.5,
    ) -> None:
        self.nodes = {n.node_id: n for n in nodes}
        self.segments = {s.segment_id: s for s in segments}
        self.cavities = {c.cavity_id: c for c in cavities}
        self.fluid = fluid if fluid is not None else PowerLawFluid()
        self.target_fill_time_s = float(target_fill_time_s)
        if self.target_fill_time_s <= 0.0:
            raise ValueError("target_fill_time_s must be > 0")

        inlets = [n.node_id for n in nodes if n.node_type == "inlet"]
        if len(inlets) != 1:
            raise ValueError(f"Runner tree must have exactly 1 inlet node, found {len(inlets)}")
        self.inlet_id = inlets[0]

        self.children: dict[str, list[RunnerSegment]] = {nid: [] for nid in self.nodes}
        for seg in segments:
            if seg.start_node not in self.nodes or seg.end_node not in self.nodes:
                raise ValueError(f"Segment {seg.segment_id} references unknown node")
            self.children[seg.start_node].append(seg)

        self.gate_to_cavity: dict[str, CavityTarget] = {}
        for cav in cavities:
            if cav.gate_node_id not in self.nodes:
                raise ValueError(f"Cavity {cav.cavity_id} references unknown gate node")
            self.gate_to_cavity[cav.gate_node_id] = cav

        self.total_cavity_volume_m3 = sum(c.volume_m3 for c in cavities)
        self.total_flow_rate_m3_s = self.total_cavity_volume_m3 / self.target_fill_time_s

    def segment_resistance_coeff(self, seg: RunnerSegment, diameter_m: float) -> float:
        """Return C_seg such that dP = C_seg * Q^n for circular power-law pipe.

        Exact Rabinowitsch formula:
            dP = (2 * K * L / R) * (((3n + 1) / (pi * n)) * Q / R^3)^n
               = (2 * K * L / R^(3n + 1)) * ((3n + 1) / (pi * n))^n * Q^n
        For n = 1 (Newtonian): C_seg = 128 * K * L / (pi * D^4) (exact Hagen-Poiseuille).
        """
        n = self.fluid.power_law_n
        k = self.fluid.consistency_K
        d_eff = diameter_m * (1.0 - 2.0 * seg.frozen_skin_fraction)
        r = 0.5 * max(d_eff, 1e-6)
        rabinowitsch = ((3.0 * n + 1.0) / (math.pi * n)) ** n
        return (2.0 * k * seg.length_m / (r ** (3.0 * n + 1.0))) * rabinowitsch

    def evaluate(
        self,
        diameters_m: Mapping[str, float] | None = None,
        total_flow_rate_m3_s: float | None = None,
    ) -> RunnerNetworkEval:
        """Solve exact nonlinear flow split and pressure drops across the runner tree."""
        d_map = {
            sid: (float(diameters_m[sid]) if diameters_m and sid in diameters_m else seg.diameter_m)
            for sid, seg in self.segments.items()
        }
        q_total = self.total_flow_rate_m3_s if total_flow_rate_m3_s is None else float(total_flow_rate_m3_s)
        n = self.fluid.power_law_n
        inv_n = 1.0 / n

        seg_coeff = {
            sid: self.segment_resistance_coeff(seg, d_map[sid])
            for sid, seg in self.segments.items()
        }

        has_nonzero_bp = any(abs(c.back_pressure_Pa) > 1e-9 for c in self.cavities.values())

        # Exact closed-form bottom-up equivalent power-law resistance for zero back-pressure
        node_eq_coeff: dict[str, float] = {}
        branch_eq_coeff: dict[str, float] = {}

        def compute_eq(nid: str) -> float:
            kids = self.children[nid]
            if not kids:
                cav = self.gate_to_cavity.get(nid)
                c_leaf = cav.cavity_resistance_coeff if cav is not None else 0.0
                node_eq_coeff[nid] = c_leaf
                return c_leaf
            conductance_sum = 0.0
            for seg in kids:
                c_child = compute_eq(seg.end_node)
                c_branch = seg_coeff[seg.segment_id] + c_child
                branch_eq_coeff[seg.segment_id] = c_branch
                conductance_sum += c_branch ** (-inv_n)
            c_node = conductance_sum ** (-n)
            node_eq_coeff[nid] = c_node
            return c_node

        c_root = compute_eq(self.inlet_id)
        p_inlet = c_root * (q_total ** n)

        node_pressures: dict[str, float] = {self.inlet_id: p_inlet}
        seg_flows: dict[str, float] = {}
        seg_drops: dict[str, float] = {}

        if not has_nonzero_bp:
            def distribute(nid: str) -> None:
                p_u = node_pressures[nid]
                for seg in self.children[nid]:
                    c_br = branch_eq_coeff[seg.segment_id]
                    q_br = (max(p_u, 0.0) / c_br) ** inv_n
                    dp = seg_coeff[seg.segment_id] * (q_br ** n)
                    seg_flows[seg.segment_id] = q_br
                    seg_drops[seg.segment_id] = dp
                    node_pressures[seg.end_node] = max(p_u - dp, 0.0)
                    distribute(seg.end_node)

            distribute(self.inlet_id)
        else:
            # General back-pressure recursive monotone root-finding
            p_max_bp = max(c.back_pressure_Pa for c in self.cavities.values())

            def subtree_flow(nid: str, p_u: float) -> float:
                kids = self.children[nid]
                if not kids:
                    cav = self.gate_to_cavity[nid]
                    if p_u <= cav.back_pressure_Pa:
                        return 0.0
                    c_cav = max(cav.cavity_resistance_coeff, 1e-18)
                    return ((p_u - cav.back_pressure_Pa) / c_cav) ** inv_n
                total = 0.0
                for seg in kids:
                    c_s = seg_coeff[seg.segment_id]
                    if not self.children[seg.end_node]:
                        cav = self.gate_to_cavity[seg.end_node]
                        if p_u <= cav.back_pressure_Pa:
                            continue
                        total += ((p_u - cav.back_pressure_Pa) / (c_s + cav.cavity_resistance_coeff)) ** inv_n
                    else:
                        # Solve ((p_u - p_v)/c_s)^(1/n) = subtree_flow(v, p_v) by bisection
                        lo, hi = 0.0, p_u
                        for _ in range(48):
                            mid = 0.5 * (lo + hi)
                            q_edge = ((max(p_u - mid, 0.0)) / c_s) ** inv_n
                            q_sub = subtree_flow(seg.end_node, mid)
                            if q_edge > q_sub:
                                lo = mid
                            else:
                                hi = mid
                        total += ((max(p_u - 0.5 * (lo + hi), 0.0)) / c_s) ** inv_n
                return total

            lo_p = p_max_bp
            hi_p = max(p_inlet * 2.0 + p_max_bp, p_max_bp + 1e5)
            while subtree_flow(self.inlet_id, hi_p) < q_total:
                hi_p *= 2.0
            for _ in range(60):
                mid = 0.5 * (lo_p + hi_p)
                if subtree_flow(self.inlet_id, mid) < q_total:
                    lo_p = mid
                else:
                    hi_p = mid
            p_inlet = 0.5 * (lo_p + hi_p)
            node_pressures[self.inlet_id] = p_inlet

            def distribute_bp(nid: str) -> None:
                p_u = node_pressures[nid]
                for seg in self.children[nid]:
                    c_s = seg_coeff[seg.segment_id]
                    if not self.children[seg.end_node]:
                        cav = self.gate_to_cavity[seg.end_node]
                        q_br = (
                            ((max(p_u - cav.back_pressure_Pa, 0.0)) / (c_s + cav.cavity_resistance_coeff))
                            ** inv_n
                        )
                        dp = c_s * (q_br ** n)
                        seg_flows[seg.segment_id] = q_br
                        seg_drops[seg.segment_id] = dp
                        node_pressures[seg.end_node] = p_u - dp
                    else:
                        lo, hi = 0.0, p_u
                        for _ in range(52):
                            mid = 0.5 * (lo + hi)
                            q_edge = ((max(p_u - mid, 0.0)) / c_s) ** inv_n
                            q_sub = subtree_flow(seg.end_node, mid)
                            if q_edge > q_sub:
                                lo = mid
                            else:
                                hi = mid
                        p_v = 0.5 * (lo + hi)
                        q_br = ((max(p_u - p_v, 0.0)) / c_s) ** inv_n
                        seg_flows[seg.segment_id] = q_br
                        seg_drops[seg.segment_id] = p_u - p_v
                        node_pressures[seg.end_node] = p_v
                        distribute_bp(seg.end_node)

            distribute_bp(self.inlet_id)

        cavity_flows: dict[str, float] = {}
        cavity_times: dict[str, float] = {}
        for cav_id, cav in self.cavities.items():
            # Incoming segment flow into gate_node_id
            incoming = [
                seg_flows[seg.segment_id]
                for seg in self.segments.values()
                if seg.end_node == cav.gate_node_id
            ]
            q_cav = max(sum(incoming), 1e-18)
            cavity_flows[cav_id] = q_cav
            cavity_times[cav_id] = cav.volume_m3 / q_cav

        times_arr = np.array(list(cavity_times.values()), dtype=np.float64)
        t_max = float(np.max(times_arr))
        t_min = float(np.min(times_arr))
        imbalance = (t_max - t_min) / max(t_max, 1e-15)
        t_cv = float(np.std(times_arr) / max(np.mean(times_arr), 1e-15))

        return RunnerNetworkEval(
            inlet_pressure_Pa=float(p_inlet),
            node_pressures_Pa=node_pressures,
            segment_flows_m3_s=seg_flows,
            segment_pressure_drops_Pa=seg_drops,
            cavity_flows_m3_s=cavity_flows,
            cavity_fill_times_s=cavity_times,
            fill_time_imbalance=float(imbalance),
            fill_time_cv=t_cv,
        )


def make_openmold_runners_hook(
    network: RunnerTreeModel,
) -> Callable[[Mapping[str, float]], RunnerNetworkEval]:
    """Create a solver hook that delegates to `openmold.runners` if bound, else built-in engine.

    Allows seamless upgrade from the pure-NumPy analytical power-law engine to
    the full non-isothermal C++ 1D radial-shell solver once exposed in Python.
    """
    try:
        import openmold  # type: ignore

        runners_mod = getattr(openmold, "runners", None)
    except Exception:
        runners_mod = None

    if runners_mod is not None and hasattr(runners_mod, "evaluate_runner_tree"):
        def _cpp_hook(diameters: Mapping[str, float]) -> RunnerNetworkEval:
            return runners_mod.evaluate_runner_tree(network, dict(diameters))

        return _cpp_hook

    return network.evaluate


class RunnerBalancer:
    """Sensitivity-driven Levenberg-Marquardt 1D multi-cavity runner balancer.

    Simultaneously drives cavity fill-time imbalance below `target_imbalance`
    (default < 0.5%) while pushing the limiting flow path toward `max_diameter_m`
    to minimize overall injection pressure drop.
    """

    def __init__(
        self,
        target_imbalance: float = 0.005,
        max_iterations: int = 60,
        damping: float = 1e-3,
        pressure_weight: float = 0.04,
        fd_rel_step: float = 1e-4,
    ) -> None:
        if target_imbalance <= 0.0:
            raise ValueError("target_imbalance must be > 0")
        self.target_imbalance = float(target_imbalance)
        self.max_iterations = int(max_iterations)
        self.damping = float(damping)
        self.pressure_weight = float(pressure_weight)
        self.fd_rel_step = float(fd_rel_step)

    def balance(
        self,
        network: RunnerTreeModel,
        solver_hook: Callable[[Mapping[str, float]], RunnerNetworkEval] | None = None,
    ) -> RunnerBalanceResult:
        """Iteratively adjust runner diameters to balance cavity fill times."""
        evaluator = solver_hook if solver_hook is not None else make_openmold_runners_hook(network)

        adj_segs = [seg for seg in network.segments.values() if seg.adjustable]
        if not adj_segs:
            raise ValueError("No adjustable segments in runner network")

        cavity_ids = sorted(network.cavities.keys())
        n_cav = len(cavity_ids)
        n_var = len(adj_segs)

        init_diam = {sid: seg.diameter_m for sid, seg in network.segments.items()}
        diam = dict(init_diam)
        lo_log = np.array([math.log(s.min_diameter_m) for s in adj_segs], dtype=np.float64)
        hi_log = np.array([math.log(s.max_diameter_m) for s in adj_segs], dtype=np.float64)
        x = np.array([math.log(diam[s.segment_id]) for s in adj_segs], dtype=np.float64)
        x = np.clip(x, lo_log, hi_log)

        def eval_vec(x_vec: np.ndarray) -> RunnerNetworkEval:
            trial = dict(diam)
            for idx, seg in enumerate(adj_segs):
                trial[seg.segment_id] = math.exp(float(x_vec[idx]))
            return evaluator(trial)

        def residual_vec(ev: RunnerNetworkEval) -> np.ndarray:
            times = np.array([ev.cavity_fill_times_s[cid] for cid in cavity_ids], dtype=np.float64)
            log_t = np.log(np.maximum(times, 1e-18))
            return log_t - float(np.mean(log_t))

        init_eval = eval_vec(x)
        cur_eval = init_eval
        imbalance_hist = [cur_eval.fill_time_imbalance]
        pressure_hist = [cur_eval.inlet_pressure_Pa]

        p_ref = max(init_eval.inlet_pressure_Pa, 1.0)
        lam = self.damping
        converged = cur_eval.fill_time_imbalance <= self.target_imbalance

        # Phase 1: Expand non-terminal trunk segments (sprue/primary) toward upper bound
        # and run sensitivity-driven LM iterations minimizing imbalance + pressure drop
        for it in range(1, self.max_iterations + 1):
            r = residual_vec(cur_eval)
            j_res = np.zeros((n_cav, n_var), dtype=np.float64)
            g_press = np.zeros(n_var, dtype=np.float64)
            p_cur = cur_eval.inlet_pressure_Pa

            for j in range(n_var):
                h = self.fd_rel_step
                xp = x.copy()
                xm = x.copy()
                xp[j] = min(hi_log[j], x[j] + h)
                xm[j] = max(lo_log[j], x[j] - h)
                dh = xp[j] - xm[j]
                if dh < 1e-12:
                    continue
                ev_p = eval_vec(xp)
                ev_m = eval_vec(xm)
                j_res[:, j] = (residual_vec(ev_p) - residual_vec(ev_m)) / dh
                g_press[j] = (math.log(max(ev_p.inlet_pressure_Pa, 1.0)) - math.log(max(ev_m.inlet_pressure_Pa, 1.0))) / dh

            # Combined Gauss-Newton system:
            # Minimize ||r + J dx||^2 + w_p * (log(P/P_ref) + g_p^T dx)^2 + lam ||dx||^2
            # We aim to reduce pressure only softly while driving imbalance strictly to 0.
            w_p = self.pressure_weight if cur_eval.fill_time_imbalance < 0.05 else 0.005
            # Target pressure reduction nudge (push limiting paths toward max diameter)
            p_target_delta = -0.15  # desire lower log-pressure in nullspace of balance
            H_mat = (j_res.T @ j_res) + w_p * np.outer(g_press, g_press) + lam * np.eye(n_var)
            rhs = -(j_res.T @ r) + w_p * p_target_delta * g_press

            try:
                dx = np.linalg.solve(H_mat, rhs)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(H_mat, rhs, rcond=None)[0]

            # Clamp single-step diameter change to +/- 35% for physical stability
            max_step = float(np.max(np.abs(dx)))
            if max_step > 0.35:
                dx = dx * (0.35 / max_step)

            # Backtracking line search on merit = ||r||^2 + 0.01 * w_p * log(P / p_ref)
            cur_merit = float(np.dot(r, r)) + 0.01 * w_p * math.log(max(p_cur, 1.0) / p_ref)
            accepted = False
            step_alpha = 1.0
            for _ in range(10):
                x_try = np.clip(x + step_alpha * dx, lo_log, hi_log)
                ev_try = eval_vec(x_try)
                r_try = residual_vec(ev_try)
                try_merit = float(np.dot(r_try, r_try)) + 0.01 * w_p * math.log(
                    max(ev_try.inlet_pressure_Pa, 1.0) / p_ref
                )
                if try_merit < cur_merit - 1e-12 or ev_try.fill_time_imbalance < cur_eval.fill_time_imbalance - 1e-6:
                    x = x_try
                    cur_eval = ev_try
                    lam = max(lam * 0.5, 1e-7)
                    accepted = True
                    break
                step_alpha *= 0.5

            if not accepted:
                lam = min(lam * 5.0, 1e3)

            imbalance_hist.append(cur_eval.fill_time_imbalance)
            pressure_hist.append(cur_eval.inlet_pressure_Pa)

            # Converge only once imbalance < target AND pressure optimization has settled
            if cur_eval.fill_time_imbalance <= self.target_imbalance:
                converged = True
                if it >= 5 and abs(pressure_hist[-1] - pressure_hist[-2]) / max(pressure_hist[-2], 1.0) < 1e-3:
                    break

        final_diam = dict(diam)
        for idx, seg in enumerate(adj_segs):
            final_diam[seg.segment_id] = math.exp(float(x[idx]))

        return RunnerBalanceResult(
            converged=converged,
            iterations=len(imbalance_hist) - 1,
            initial_diameters_m=init_diam,
            balanced_diameters_m=final_diam,
            initial_eval=init_eval,
            final_eval=cur_eval,
            imbalance_history=imbalance_hist,
            pressure_history_Pa=pressure_hist,
        )


def make_unbalanced_4cavity_family_mold(
    fluid: PowerLawFluid | None = None,
    target_fill_time_s: float = 1.2,
) -> RunnerTreeModel:
    """Construct a realistic unbalanced 4-cavity family mold benchmark.

    Four cavities with distinct part volumes (12, 18, 25, 35 cm^3) fed through
    asymmetric primary and secondary cold-runner branches initially sharing
    uniform 5 mm branch diameters — producing >45% initial fill-time imbalance.
    """
    nodes = [
        RunnerNodeSpec("inlet", "inlet", (0.0, 0.0, 0.06)),
        RunnerNodeSpec("j_sprue", "junction", (0.0, 0.0, 0.0)),
        RunnerNodeSpec("j_left", "junction", (-0.045, 0.0, 0.0)),
        RunnerNodeSpec("j_right", "junction", (0.065, 0.0, 0.0)),
        RunnerNodeSpec("g1", "gate", (-0.045, 0.030, 0.0)),
        RunnerNodeSpec("g2", "gate", (-0.045, -0.055, 0.0)),
        RunnerNodeSpec("g3", "gate", (0.065, 0.040, 0.0)),
        RunnerNodeSpec("g4", "gate", (0.065, -0.070, 0.0)),
    ]
    segments = [
        RunnerSegment("sprue", "inlet", "j_sprue", length_m=0.060, diameter_m=0.008, min_diameter_m=0.006, max_diameter_m=0.012, adjustable=False, role="sprue"),
        RunnerSegment("p_left", "j_sprue", "j_left", length_m=0.045, diameter_m=0.006, min_diameter_m=0.003, max_diameter_m=0.010, adjustable=True, role="primary"),
        RunnerSegment("p_right", "j_sprue", "j_right", length_m=0.065, diameter_m=0.006, min_diameter_m=0.003, max_diameter_m=0.010, adjustable=True, role="primary"),
        RunnerSegment("s1", "j_left", "g1", length_m=0.030, diameter_m=0.005, min_diameter_m=0.002, max_diameter_m=0.009, adjustable=True, role="secondary"),
        RunnerSegment("s2", "j_left", "g2", length_m=0.055, diameter_m=0.005, min_diameter_m=0.002, max_diameter_m=0.009, adjustable=True, role="secondary"),
        RunnerSegment("s3", "j_right", "g3", length_m=0.040, diameter_m=0.005, min_diameter_m=0.002, max_diameter_m=0.009, adjustable=True, role="secondary"),
        RunnerSegment("s4", "j_right", "g4", length_m=0.070, diameter_m=0.005, min_diameter_m=0.002, max_diameter_m=0.009, adjustable=True, role="secondary"),
    ]
    cavities = [
        CavityTarget("cav_1", "g1", volume_m3=12.0e-6, cavity_resistance_coeff=1.2e8),
        CavityTarget("cav_2", "g2", volume_m3=18.0e-6, cavity_resistance_coeff=1.4e8),
        CavityTarget("cav_3", "g3", volume_m3=25.0e-6, cavity_resistance_coeff=1.6e8),
        CavityTarget("cav_4", "g4", volume_m3=35.0e-6, cavity_resistance_coeff=1.8e8),
    ]
    return RunnerTreeModel(
        nodes=nodes,
        segments=segments,
        cavities=cavities,
        fluid=fluid if fluid is not None else PowerLawFluid(consistency_K=2.2e4, power_law_n=0.35),
        target_fill_time_s=target_fill_time_s,
    )
