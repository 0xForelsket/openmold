"""OpenMold Python SDK — GPU-portable 3D injection molding simulation core."""

from ._openmold_core import (
    AMGOptions,
    HybridMesh,
    SolveResult,
    SolverOptions,
    kokkos_backend,
    make_box_hex_mesh,
    make_box_tet_mesh,
    make_hybrid_blm_prism_tet_mesh,
    make_thin_wall_blm_prism_mesh,
    solve_thin_wall_conduction,
    write_vtu,
    write_xdmf_binary,
)

__all__ = [
    "AMGOptions",
    "HybridMesh",
    "SolveResult",
    "SolverOptions",
    "kokkos_backend",
    "make_box_hex_mesh",
    "make_box_tet_mesh",
    "make_hybrid_blm_prism_tet_mesh",
    "make_thin_wall_blm_prism_mesh",
    "solve_thin_wall_conduction",
    "write_vtu",
    "write_xdmf_binary",
]
