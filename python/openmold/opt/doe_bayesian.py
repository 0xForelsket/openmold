# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy DOE Sampling, Gaussian Process Surrogate, and Multi-Objective Bayesian Optimization.

Provides:
- Maximin Latin Hypercube Sampling (LHS)
- Joe-Kuo Sobol low-discrepancy quasi-random sampling (pure NumPy)
- Gaussian Process regression with RBF and Matérn-5/2 kernels, Cholesky solver,
  and log-marginal-likelihood hyperparameter tuning
- Expected Improvement (EI) single-objective and Pareto-front / Expected
  Hypervolume Improvement (EHVI) + Augmented Tchebycheff multi-objective
  Bayesian optimization over molding process parameters (T_melt, T_mold,
  t_fill, P_pack, vp_switch).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Process parameter design space
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParameterBound:
    """Continuous process parameter bound."""

    name: str
    low: float
    high: float
    unit: str = ""

    def __post_init__(self) -> None:
        if not (self.low < self.high):
            raise ValueError(f"Parameter {self.name}: low ({self.low}) must be < high ({self.high})")


class ProcessDesignSpace:
    """Box-constrained injection-molding process parameter space."""

    def __init__(self, bounds: Sequence[ParameterBound]) -> None:
        if len(bounds) == 0:
            raise ValueError("Design space must contain at least one parameter")
        self.bounds = list(bounds)
        self.low = np.array([b.low for b in self.bounds], dtype=np.float64)
        self.high = np.array([b.high for b in self.bounds], dtype=np.float64)
        self.span = self.high - self.low

    @property
    def dim(self) -> int:
        return len(self.bounds)

    @property
    def names(self) -> list[str]:
        return [b.name for b in self.bounds]

    def to_unit(self, x: np.ndarray) -> np.ndarray:
        """Map physical coordinates X -> [0, 1]^d."""
        arr = np.asarray(x, dtype=np.float64)
        return (arr - self.low) / self.span

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        """Map unit coordinates U in [0, 1]^d -> physical coordinates."""
        arr = np.asarray(u, dtype=np.float64)
        return self.low + arr * self.span

    def to_dict(self, x: np.ndarray) -> dict[str, float]:
        arr = np.asarray(x, dtype=np.float64).ravel()
        return {b.name: float(arr[i]) for i, b in enumerate(self.bounds)}

    @classmethod
    def molding_default(cls) -> "ProcessDesignSpace":
        """Default 5D thermoplastic injection-molding process window."""
        return cls(
            [
                ParameterBound("T_melt", 503.15, 553.15, "K"),
                ParameterBound("T_mold", 323.15, 363.15, "K"),
                ParameterBound("t_fill", 0.5, 3.0, "s"),
                ParameterBound("P_pack", 35.0, 95.0, "MPa"),
                ParameterBound("vp_switch", 94.0, 99.5, "%"),
            ]
        )


# ---------------------------------------------------------------------------
# Pure-NumPy DOE samplers: Latin Hypercube & Sobol
# ---------------------------------------------------------------------------

def latin_hypercube_sample(
    n_samples: int,
    space: ProcessDesignSpace | Sequence[tuple[float, float]],
    seed: int | None = None,
    maximin_iters: int = 25,
) -> np.ndarray:
    """Generate stratified maximin Latin Hypercube samples in physical coordinates."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if isinstance(space, ProcessDesignSpace):
        dim = space.dim
        low, span = space.low, space.span
    else:
        arr_b = np.asarray(space, dtype=np.float64)
        dim = arr_b.shape[0]
        low = arr_b[:, 0]
        span = arr_b[:, 1] - arr_b[:, 0]

    rng = np.random.default_rng(seed)

    def _draw_lhs() -> np.ndarray:
        u = np.empty((n_samples, dim), dtype=np.float64)
        for j in range(dim):
            perm = rng.permutation(n_samples)
            u[:, j] = (perm + rng.uniform(0.0, 1.0, size=n_samples)) / n_samples
        return u

    def _min_pairwise_dist(u: np.ndarray) -> float:
        if n_samples < 2:
            return 1.0
        diff = u[:, None, :] - u[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(d2, np.inf)
        return float(np.min(d2))

    best_u = _draw_lhs()
    best_d2 = _min_pairwise_dist(best_u)
    for _ in range(max(0, maximin_iters)):
        cand = _draw_lhs()
        d2 = _min_pairwise_dist(cand)
        if d2 > best_d2:
            best_u = cand
            best_d2 = d2

    return low + best_u * span


# Joe & Kuo (2008) primitive polynomials and initial direction numbers for up to 16D Sobol
_SOBOL_POLY: list[tuple[int, int, list[int]]] = [
    # (degree s, polynomial bits a, initial odd direction numbers m_1..m_s)
    (1, 0, [1]),                     # dim 2
    (2, 1, [1, 3]),                  # dim 3
    (3, 1, [1, 3, 1]),               # dim 4
    (3, 2, [1, 1, 1]),               # dim 5
    (4, 1, [1, 1, 3, 3]),            # dim 6
    (4, 4, [1, 3, 5, 13]),           # dim 7
    (5, 2, [1, 1, 5, 5, 17]),        # dim 8
    (5, 4, [1, 1, 5, 5, 5]),         # dim 9
    (5, 7, [1, 1, 7, 11, 19]),       # dim 10
    (5, 11, [1, 1, 5, 1, 1]),        # dim 11
    (5, 13, [1, 1, 1, 3, 11]),       # dim 12
    (5, 14, [1, 3, 5, 5, 31]),       # dim 13
    (6, 1, [1, 3, 3, 9, 7, 49]),     # dim 14
    (6, 13, [1, 1, 1, 15, 21, 21]),  # dim 15
    (6, 16, [1, 3, 1, 13, 27, 49]),  # dim 16
]


def sobol_unit_samples(
    n_samples: int,
    dim: int,
    scramble: bool = True,
    seed: int | None = None,
) -> np.ndarray:
    """Generate low-discrepancy Sobol sequence in [0, 1)^dim using pure NumPy."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if dim < 1 or dim > 1 + len(_SOBOL_POLY):
        raise ValueError(f"Sobol sampler supports 1..{1 + len(_SOBOL_POLY)} dimensions, got {dim}")

    bits = 30
    scale = float(1 << bits)

    # Precompute direction numbers V[j, k] for dim j, bit k (0..bits-1)
    V = np.zeros((dim, bits), dtype=np.uint64)
    # Dimension 0: standard Van der Corput in base 2
    for k in range(bits):
        V[0, k] = np.uint64(1 << (bits - 1 - k))

    for d_idx in range(1, dim):
        s, a, m_init = _SOBOL_POLY[d_idx - 1]
        m = [0] * bits
        for i in range(min(s, bits)):
            m[i] = m_init[i]
        for i in range(s, bits):
            val = m[i - s] ^ (m[i - s] << s)
            for k in range(1, s):
                if (a >> (s - 1 - k)) & 1:
                    val ^= m[i - k] << k
            m[i] = val
        for k in range(bits):
            V[d_idx, k] = np.uint64(m[k]) << np.uint64(bits - 1 - k)

    # Generate points using Gray code indexing (skip index 0 to avoid exact origin corner)
    out_int = np.zeros((n_samples, dim), dtype=np.uint64)
    state = np.zeros(dim, dtype=np.uint64)
    for i in range(1, n_samples + 1):
        # Rightmost zero bit of (i - 1)
        c = 0
        val = i - 1
        while (val & 1) == 1:
            val >>= 1
            c += 1
        state ^= V[:, c]
        out_int[i - 1] = state

    if scramble:
        rng = np.random.default_rng(seed)
        shifts = rng.integers(0, 1 << bits, size=(1, dim), dtype=np.uint64)
        out_int ^= shifts

    return out_int.astype(np.float64) / scale


def sobol_sample(
    n_samples: int,
    space: ProcessDesignSpace | Sequence[tuple[float, float]],
    scramble: bool = True,
    seed: int | None = None,
) -> np.ndarray:
    """Generate Sobol quasi-random DOE points mapped to physical design bounds."""
    if isinstance(space, ProcessDesignSpace):
        dim = space.dim
        low, span = space.low, space.span
    else:
        arr_b = np.asarray(space, dtype=np.float64)
        dim = arr_b.shape[0]
        low = arr_b[:, 0]
        span = arr_b[:, 1] - arr_b[:, 0]
    u = sobol_unit_samples(n_samples, dim, scramble=scramble, seed=seed)
    return low + u * span


# ---------------------------------------------------------------------------
# Normal distribution utilities (pure math/NumPy, no SciPy)
# ---------------------------------------------------------------------------

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * z * z)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    flat = np.asarray(z, dtype=np.float64).ravel()
    out = np.fromiter((0.5 * (1.0 + math.erf(float(v) * _INV_SQRT_2)) for v in flat), dtype=np.float64, count=flat.size)
    return out.reshape(np.shape(z))


# ---------------------------------------------------------------------------
# Gaussian Process Surrogate (RBF / Matérn-5/2 + Cholesky + LML tuning)
# ---------------------------------------------------------------------------

class GaussianProcessSurrogate:
    """Pure-NumPy Gaussian Process regressor with RBF or Matérn-5/2 kernel.

    Uses Cholesky factorization with adaptive jitter and marginal log-likelihood
    hyperparameter optimization over (signal_std, lengthscales, noise_std).
    """

    def __init__(
        self,
        kernel: str = "matern52",
        lengthscale: float | np.ndarray = 0.35,
        signal_std: float = 1.0,
        noise_std: float = 1e-4,
        ard: bool = True,
        optimize_hyperparams: bool = True,
    ) -> None:
        if kernel not in ("matern52", "rbf"):
            raise ValueError(f"Unsupported kernel '{kernel}'; expected 'matern52' or 'rbf'")
        self.kernel = kernel
        self.init_lengthscale = lengthscale
        self.signal_std = float(signal_std)
        self.noise_std = float(noise_std)
        self.ard = bool(ard)
        self.optimize_hyperparams = bool(optimize_hyperparams)

        self._X: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._lengthscales: np.ndarray | None = None
        self._L: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._log_marginal_likelihood: float = -np.inf

    def _compute_kernel(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
        lengthscales: np.ndarray,
        signal_std: float,
    ) -> np.ndarray:
        scaled1 = X1 / lengthscales[None, :]
        scaled2 = X2 / lengthscales[None, :]
        # Squared Euclidean distance matrix
        sq_dist = (
            np.sum(scaled1 * scaled1, axis=1, keepdims=True)
            + np.sum(scaled2 * scaled2, axis=1, keepdims=True).T
            - 2.0 * (scaled1 @ scaled2.T)
        )
        sq_dist = np.maximum(sq_dist, 0.0)
        sf2 = signal_std * signal_std

        if self.kernel == "rbf":
            return sf2 * np.exp(-0.5 * sq_dist)

        # Matérn-5/2: sf2 * (1 + sqrt(5) r + 5/3 r^2) * exp(-sqrt(5) r)
        r = np.sqrt(sq_dist)
        sr5 = math.sqrt(5.0) * r
        return sf2 * (1.0 + sr5 + (5.0 / 3.0) * sq_dist) * np.exp(-sr5)

    def _cholesky_solve_system(
        self,
        X: np.ndarray,
        y_norm: np.ndarray,
        lengthscales: np.ndarray,
        signal_std: float,
        noise_std: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        n = X.shape[0]
        K = self._compute_kernel(X, X, lengthscales, signal_std)
        base_diag = noise_std * noise_std
        jitter = 1e-9
        L = None
        for _ in range(8):
            try:
                K_reg = K.copy()
                K_reg[np.diag_indices(n)] += base_diag + jitter
                L = np.linalg.cholesky(K_reg)
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        if L is None:
            raise np.linalg.LinAlgError("GP kernel matrix is not positive definite")

        # Solve L * z = y_norm, then L^T * alpha = z
        z = np.linalg.solve(L, y_norm)
        alpha = np.linalg.solve(L.T, z)
        lml = -0.5 * float(np.dot(y_norm, alpha)) - float(np.sum(np.log(np.diag(L)))) - 0.5 * n * math.log(2.0 * math.pi)
        return L, alpha, lml

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcessSurrogate":
        """Fit GP surrogate to training points X (N, d) and targets y (N,)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        n, d = X_arr.shape

        self._X = X_arr.copy()
        self._y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self._y_std = y_std if y_std > 1e-12 else 1.0
        y_norm = (y_arr - self._y_mean) / self._y_std

        if np.ndim(self.init_lengthscale) == 0:
            ls_init = np.full(d, float(self.init_lengthscale), dtype=np.float64)
        else:
            ls_init = np.asarray(self.init_lengthscale, dtype=np.float64).ravel()
            if ls_init.size != d:
                ls_init = np.full(d, float(ls_init[0]), dtype=np.float64)

        best_ls = ls_init.copy()
        best_sf = float(self.signal_std)
        best_sn = float(self.noise_std)
        best_L, best_alpha, best_lml = self._cholesky_solve_system(
            X_arr, y_norm, best_ls, best_sf, best_sn
        )

        if self.optimize_hyperparams and n >= 4:
            # Stage 1: Coarse multi-scale grid over isotropic lengthscale and noise
            for ls_val in (0.12, 0.25, 0.45, 0.8, 1.5):
                for sn_val in (1e-4, 5e-3, 3e-2):
                    ls_vec = np.full(d, ls_val, dtype=np.float64)
                    try:
                        L_c, a_c, lml_c = self._cholesky_solve_system(X_arr, y_norm, ls_vec, 1.0, sn_val)
                        if lml_c > best_lml:
                            best_ls, best_sf, best_sn = ls_vec, 1.0, sn_val
                            best_L, best_alpha, best_lml = L_c, a_c, lml_c
                    except np.linalg.LinAlgError:
                        continue

            # Stage 2: Coordinate-wise pattern search in log-space (fast, derivative-free, robust)
            if self.ard:
                params = np.concatenate([np.log(best_ls), [math.log(best_sf), math.log(best_sn)]])
                lo_p = np.concatenate([np.full(d, math.log(0.03)), [math.log(0.1), math.log(1e-6)]])
                hi_p = np.concatenate([np.full(d, math.log(8.0)), [math.log(5.0), math.log(0.5)]])
            else:
                params = np.array([math.log(float(best_ls[0])), math.log(best_sf), math.log(best_sn)])
                lo_p = np.array([math.log(0.03), math.log(0.1), math.log(1e-6)])
                hi_p = np.array([math.log(8.0), math.log(5.0), math.log(0.5)])

            for step in (0.5, 0.22, 0.09):
                for _pass in range(2):
                    improved = False
                    for idx in range(params.size):
                        for direction in (-1.0, 1.0):
                            cand_p = params.copy()
                            cand_p[idx] = float(np.clip(cand_p[idx] + direction * step, lo_p[idx], hi_p[idx]))
                            if abs(cand_p[idx] - params[idx]) < 1e-9:
                                continue
                            if self.ard:
                                ls_c = np.exp(cand_p[:d])
                                sf_c = float(math.exp(cand_p[d]))
                                sn_c = float(math.exp(cand_p[d + 1]))
                            else:
                                ls_c = np.full(d, float(math.exp(cand_p[0])))
                                sf_c = float(math.exp(cand_p[1]))
                                sn_c = float(math.exp(cand_p[2]))
                            try:
                                L_c, a_c, lml_c = self._cholesky_solve_system(X_arr, y_norm, ls_c, sf_c, sn_c)
                                if lml_c > best_lml + 1e-4:
                                    params = cand_p
                                    best_ls, best_sf, best_sn = ls_c, sf_c, sn_c
                                    best_L, best_alpha, best_lml = L_c, a_c, lml_c
                                    improved = True
                                    break
                            except np.linalg.LinAlgError:
                                continue
                    if not improved:
                        break

        self._lengthscales = best_ls
        self.signal_std = best_sf
        self.noise_std = best_sn
        self._L = best_L
        self._alpha = best_alpha
        self._log_marginal_likelihood = best_lml
        return self

    def predict(
        self, X_query: np.ndarray, return_std: bool = True
    ) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
        """Predict posterior mean (and optionally std) at query points X_query."""
        if self._X is None or self._L is None or self._alpha is None or self._lengthscales is None:
            raise RuntimeError("GaussianProcessSurrogate must be fit before calling predict()")
        Xq = np.asarray(X_query, dtype=np.float64)
        if Xq.ndim == 1:
            Xq = Xq[None, :]

        K_star = self._compute_kernel(Xq, self._X, self._lengthscales, self.signal_std)
        mean_norm = K_star @ self._alpha
        mean = self._y_mean + self._y_std * mean_norm
        if not return_std:
            return mean

        # Solve L * v = K_star^T -> predictive variance = k(x*, x*) - ||v||^2
        v = np.linalg.solve(self._L, K_star.T)
        k_diag = np.full(Xq.shape[0], self.signal_std * self.signal_std, dtype=np.float64)
        var_norm = np.maximum(k_diag - np.sum(v * v, axis=0), 1e-12)
        std = self._y_std * np.sqrt(var_norm)
        return mean, std


# ---------------------------------------------------------------------------
# Acquisition functions & Pareto front utilities
# ---------------------------------------------------------------------------

def expected_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    y_best: float,
    xi: float = 0.01,
    minimize: bool = True,
) -> np.ndarray:
    """Analytical Expected Improvement (EI) acquisition function."""
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.maximum(np.asarray(std, dtype=np.float64), 1e-12)
    improvement = (y_best - mean_arr - xi) if minimize else (mean_arr - y_best - xi)
    z = improvement / std_arr
    ei = improvement * _norm_cdf(z) + std_arr * _norm_pdf(z)
    return np.where(std_arr > 1e-11, np.maximum(ei, 0.0), 0.0)


def pareto_front_indices(Y: np.ndarray) -> np.ndarray:
    """Return sorted indices of non-dominated points (minimization in all objectives)."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[:, None]
    n = Y_arr.shape[0]
    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_nd[i]:
            continue
        # Point j dominates i if Y[j] <= Y[i] in all dims and strictly < in at least one
        dom = np.all(Y_arr <= Y_arr[i], axis=1) & np.any(Y_arr < Y_arr[i], axis=1)
        if np.any(dom):
            is_nd[i] = False
    idx = np.where(is_nd)[0]
    if idx.size > 1:
        order = np.argsort(Y_arr[idx, 0])
        idx = idx[order]
    return idx


def hypervolume_2d(pareto_Y: np.ndarray, ref_point: np.ndarray) -> float:
    """Exact 2D dominated hypervolume (minimization) bounded above by ref_point."""
    pts = np.asarray(pareto_Y, dtype=np.float64)
    ref = np.asarray(ref_point, dtype=np.float64)
    if pts.size == 0:
        return 0.0
    valid = pts[(pts[:, 0] < ref[0]) & (pts[:, 1] < ref[1])]
    if valid.size == 0:
        return 0.0
    nd = valid[pareto_front_indices(valid)]
    # nd is sorted ascending in obj 0, descending in obj 1
    hv = 0.0
    prev_y1 = float(ref[1])
    for row in nd:
        x0, x1 = float(row[0]), float(row[1])
        if x1 < prev_y1:
            hv += (float(ref[0]) - x0) * (prev_y1 - x1)
            prev_y1 = x1
    return float(hv)


# ---------------------------------------------------------------------------
# Multi-Objective & Single-Objective Bayesian Optimizer
# ---------------------------------------------------------------------------

@dataclass
class OptimizationResult:
    """Complete history and optimal solutions from BayesianProcessOptimizer."""

    X_history: np.ndarray
    Y_history: np.ndarray
    best_x: np.ndarray
    best_y: np.ndarray
    best_params: dict[str, float]
    pareto_X: np.ndarray
    pareto_Y: np.ndarray
    pareto_indices: np.ndarray
    hypervolume_history: list[float] = field(default_factory=list)
    scalar_best_history: list[float] = field(default_factory=list)
    surrogates: list[GaussianProcessSurrogate] = field(default_factory=list)


class BayesianProcessOptimizer:
    """Bayesian optimizer over injection-molding process parameters.

    Supports single-objective minimization (via analytical EI) and
    multi-objective Pareto-front optimization (via MC Expected Hypervolume
    Improvement for 2 objectives / ParEGO augmented Tchebycheff EI for >= 2).
    """

    def __init__(
        self,
        space: ProcessDesignSpace,
        kernel: str = "matern52",
        doe_method: str = "sobol",
        candidate_pool_size: int = 512,
        xi: float = 0.01,
        seed: int | None = 42,
    ) -> None:
        if doe_method not in ("sobol", "lhs"):
            raise ValueError("doe_method must be 'sobol' or 'lhs'")
        self.space = space
        self.kernel = kernel
        self.doe_method = doe_method
        self.candidate_pool_size = int(candidate_pool_size)
        self.xi = float(xi)
        self.seed = seed

    def optimize(
        self,
        objective_fn: Callable[[np.ndarray], float | Sequence[float] | np.ndarray],
        n_init: int = 12,
        n_iter: int = 18,
        objective_weights: Sequence[float] | None = None,
        ref_point: Sequence[float] | None = None,
    ) -> OptimizationResult:
        """Run DOE initialization followed by Bayesian optimization iterations.

        Args:
            objective_fn: Evaluates physical parameter vector x (d,) -> scalar
                or vector of m objectives to minimize.
            n_init: Number of initial space-filling DOE evaluations.
            n_iter: Number of sequential Bayesian optimization queries.
            objective_weights: Optional preference weights for reporting `best_x`
                in multi-objective mode (defaults to equal weights on normalized objectives).
            ref_point: Optional reference point for hypervolume tracking (2D).
        """
        rng = np.random.default_rng(self.seed)

        if self.doe_method == "sobol":
            X_init = sobol_sample(n_init, self.space, scramble=True, seed=self.seed)
        else:
            X_init = latin_hypercube_sample(n_init, self.space, seed=self.seed)

        def _eval_row(x_phys: np.ndarray) -> np.ndarray:
            val = objective_fn(x_phys)
            arr = np.atleast_1d(np.asarray(val, dtype=np.float64)).ravel()
            return arr

        Y_list = [_eval_row(x) for x in X_init]
        Y_all = np.vstack(Y_list)
        X_all = X_init.copy()
        n_obj = Y_all.shape[1]

        if objective_weights is None:
            weights = np.ones(n_obj, dtype=np.float64) / n_obj
        else:
            weights = np.asarray(objective_weights, dtype=np.float64)
            weights = weights / np.sum(weights)

        # Reference point for 2D hypervolume tracking (fixed from initial DOE envelope)
        if n_obj == 2:
            if ref_point is not None:
                hv_ref = np.asarray(ref_point, dtype=np.float64)
            else:
                y_min0 = np.min(Y_all, axis=0)
                y_max0 = np.max(Y_all, axis=0)
                hv_ref = y_max0 + 0.15 * np.maximum(y_max0 - y_min0, 1e-6)
        else:
            hv_ref = None

        hv_history: list[float] = []
        scalar_history: list[float] = []

        def _record_metrics(Y_cur: np.ndarray) -> None:
            y_lo = np.min(Y_all[:n_init], axis=0)
            y_hi = np.max(Y_all[:n_init], axis=0)
            y_norm = (Y_cur - y_lo) / np.maximum(y_hi - y_lo, 1e-12)
            scalar_vals = y_norm @ weights
            scalar_history.append(float(np.min(scalar_vals)))
            if hv_ref is not None:
                p_idx = pareto_front_indices(Y_cur)
                hv_history.append(hypervolume_2d(Y_cur[p_idx], hv_ref))

        _record_metrics(Y_all)
        surrogates: list[GaussianProcessSurrogate] = []

        for step in range(n_iter):
            U_train = self.space.to_unit(X_all)

            # Fit one GP surrogate per objective
            surrogates = []
            for m in range(n_obj):
                gp = GaussianProcessSurrogate(kernel=self.kernel, ard=True, optimize_hyperparams=True)
                gp.fit(U_train, Y_all[:, m])
                surrogates.append(gp)

            # Build hybrid candidate pool: Sobol global + local perturbations around Pareto/best
            n_global = int(self.candidate_pool_size * 0.7)
            n_local = self.candidate_pool_size - n_global
            U_global = sobol_unit_samples(
                n_global, self.space.dim, scramble=True, seed=int(rng.integers(0, 2**31 - 1))
            )
            p_idx = pareto_front_indices(Y_all)
            anchors = U_train[p_idx]
            pick = rng.integers(0, anchors.shape[0], size=n_local)
            scale = 0.08 * (0.94 ** step)
            U_local = np.clip(anchors[pick] + rng.normal(0.0, scale, size=(n_local, self.space.dim)), 0.0, 1.0)
            U_cand = np.vstack([U_global, U_local])

            if n_obj == 1:
                mean, std = surrogates[0].predict(U_cand, return_std=True)
                acq = expected_improvement(mean, std, float(np.min(Y_all[:, 0])), xi=self.xi, minimize=True)
            elif n_obj == 2:
                # Combined MC Expected Hypervolume Improvement + ParEGO exploration
                m0, s0 = surrogates[0].predict(U_cand, return_std=True)
                m1, s1 = surrogates[1].predict(U_cand, return_std=True)
                assert hv_ref is not None
                cur_pareto = Y_all[p_idx]
                cur_hv = hypervolume_2d(cur_pareto, hv_ref)
                # Fast vectorized MC-EHVI with 32 antithetic normal draws per candidate
                n_mc = 32
                z0 = rng.standard_normal((U_cand.shape[0], n_mc))
                z1 = rng.standard_normal((U_cand.shape[0], n_mc))
                y0_s = m0[:, None] + s0[:, None] * z0
                y1_s = m1[:, None] + s1[:, None] * z1

                # Precompute Pareto staircase rectangles for O(|P|) HV gain per sample
                valid_p = cur_pareto[(cur_pareto[:, 0] < hv_ref[0]) & (cur_pareto[:, 1] < hv_ref[1])]
                acq = np.zeros(U_cand.shape[0], dtype=np.float64)
                # Score top candidates accurately via exact 2D HV gain; pre-filter with ParEGO if large
                y_lo = np.min(Y_all, axis=0)
                y_span = np.maximum(np.max(Y_all, axis=0) - y_lo, 1e-12)
                w_rand = rng.dirichlet(np.ones(2))
                # Normalize mean/std for Tchebycheff screening
                f0_n = (m0 - y_lo[0]) / y_span[0]
                f1_n = (m1 - y_lo[1]) / y_span[1]
                s_comb = np.maximum(w_rand[0] * f0_n, w_rand[1] * f1_n) + 0.05 * (w_rand[0] * f0_n + w_rand[1] * f1_n)
                std_comb = np.sqrt((w_rand[0] * s0 / y_span[0]) ** 2 + (w_rand[1] * s1 / y_span[1]) ** 2)
                y_train_n = (Y_all - y_lo) / y_span
                tcheb_train = np.max(y_train_n * w_rand[None, :], axis=1) + 0.05 * (y_train_n @ w_rand)
                ei_screen = expected_improvement(s_comb, std_comb, float(np.min(tcheb_train)), xi=self.xi, minimize=True)

                top_idx = np.argsort(-ei_screen)[: min(64, U_cand.shape[0])]
                for c_idx in top_idx:
                    gain = 0.0
                    for k_mc in range(n_mc):
                        pt = np.array([[y0_s[c_idx, k_mc], y1_s[c_idx, k_mc]]], dtype=np.float64)
                        if pt[0, 0] < hv_ref[0] and pt[0, 1] < hv_ref[1]:
                            hv_new = hypervolume_2d(
                                np.vstack([valid_p, pt]) if valid_p.size > 0 else pt, hv_ref
                            )
                            if hv_new > cur_hv:
                                gain += hv_new - cur_hv
                    acq[c_idx] = gain / n_mc
                if float(np.max(acq)) <= 1e-15:
                    acq = ei_screen
            else:
                # General M >= 3 objectives: ParEGO Augmented Tchebycheff + GP EI
                y_lo = np.min(Y_all, axis=0)
                y_span = np.maximum(np.max(Y_all, axis=0) - y_lo, 1e-12)
                w_rand = rng.dirichlet(np.ones(n_obj))
                Y_norm = (Y_all - y_lo) / y_span
                y_scalar = np.max(Y_norm * w_rand[None, :], axis=1) + 0.05 * (Y_norm @ w_rand)
                gp_sc = GaussianProcessSurrogate(kernel=self.kernel, ard=True, optimize_hyperparams=True)
                gp_sc.fit(U_train, y_scalar)
                m_sc, s_sc = gp_sc.predict(U_cand, return_std=True)
                acq = expected_improvement(m_sc, s_sc, float(np.min(y_scalar)), xi=self.xi, minimize=True)

            # Avoid duplicate points already in training set
            dists_to_train = np.min(
                np.linalg.norm(U_cand[:, None, :] - U_train[None, :, :], axis=2), axis=1
            )
            acq = np.where(dists_to_train < 1e-4, -1.0, acq)

            next_u = U_cand[int(np.argmax(acq))]
            next_x = self.space.from_unit(next_u)
            next_y = _eval_row(next_x)

            X_all = np.vstack([X_all, next_x[None, :]])
            Y_all = np.vstack([Y_all, next_y[None, :]])
            _record_metrics(Y_all)

        # Finalize best solution and Pareto front
        p_idx = pareto_front_indices(Y_all)
        y_lo_f = np.min(Y_all, axis=0)
        y_span_f = np.maximum(np.max(Y_all, axis=0) - y_lo_f, 1e-12)
        scalar_final = ((Y_all - y_lo_f) / y_span_f) @ weights
        best_idx = int(np.argmin(scalar_final))

        return OptimizationResult(
            X_history=X_all,
            Y_history=Y_all,
            best_x=X_all[best_idx].copy(),
            best_y=Y_all[best_idx].copy(),
            best_params=self.space.to_dict(X_all[best_idx]),
            pareto_X=X_all[p_idx].copy(),
            pareto_Y=Y_all[p_idx].copy(),
            pareto_indices=p_idx,
            hypervolume_history=hv_history,
            scalar_best_history=scalar_history,
            surrogates=surrogates,
        )
