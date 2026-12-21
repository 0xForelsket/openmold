# Copyright 2026 OpenMold Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenMold Phase 6 Optimization & Reverse-Warpage Compensation Toolkit."""

from .doe_bayesian import (
    BayesianProcessOptimizer,
    GaussianProcessSurrogate,
    OptimizationResult,
    ParameterBound,
    ProcessDesignSpace,
    expected_improvement,
    hypervolume_2d,
    latin_hypercube_sample,
    pareto_front_indices,
    sobol_sample,
    sobol_unit_samples,
)
from .gate_advisor import (
    GateAdviceResult,
    GateAdvisor,
    GateCandidate,
    MultiGateRecommendation,
    SurfaceMesh,
    estimate_wall_thickness,
)
from .runner_balancer import (
    CavityTarget,
    PowerLawFluid,
    RunnerBalanceResult,
    RunnerBalancer,
    RunnerNetworkEval,
    RunnerNodeSpec,
    RunnerSegment,
    RunnerTreeModel,
    make_openmold_runners_hook,
    make_unbalanced_4cavity_family_mold,
)
from .warpage_compensation import (
    CompensationIteration,
    CompensationResult,
    DeviationStats,
    ReverseWarpageCompensator,
    compute_deviation_stats,
    compute_flatness,
    compute_kabsch_rms,
    export_stl,
    export_usda,
)

__all__ = [
    # Gate Advisor
    "SurfaceMesh",
    "GateCandidate",
    "MultiGateRecommendation",
    "GateAdviceResult",
    "GateAdvisor",
    "estimate_wall_thickness",
    # Runner Balancer
    "RunnerNodeSpec",
    "RunnerSegment",
    "CavityTarget",
    "PowerLawFluid",
    "RunnerNetworkEval",
    "RunnerBalanceResult",
    "RunnerTreeModel",
    "RunnerBalancer",
    "make_openmold_runners_hook",
    "make_unbalanced_4cavity_family_mold",
    # DOE & Bayesian Optimization
    "ParameterBound",
    "ProcessDesignSpace",
    "latin_hypercube_sample",
    "sobol_unit_samples",
    "sobol_sample",
    "GaussianProcessSurrogate",
    "expected_improvement",
    "pareto_front_indices",
    "hypervolume_2d",
    "OptimizationResult",
    "BayesianProcessOptimizer",
    # Reverse-Warpage Compensation
    "DeviationStats",
    "CompensationIteration",
    "CompensationResult",
    "ReverseWarpageCompensator",
    "compute_flatness",
    "compute_kabsch_rms",
    "compute_deviation_stats",
    "export_stl",
    "export_usda",
]
