"""Phase 0 Python SDK verification tests for OpenMold."""

from pathlib import Path
import numpy as np
import openmold


def test_kokkos_backend_and_meshes():
    backend = openmold.kokkos_backend()
    assert isinstance(backend, str) and len(backend) > 0

    m_prism = openmold.make_thin_wall_blm_prism_mesh(
        nx=10, ny=10, blm_layers_per_wall=4, core_layers=2,
        lx=0.10, ly=0.10, thickness=0.002, growth_ratio=1.25
    )
    assert m_prism.num_cells() == 10 * 10 * 2 * 10
    assert np.isclose(m_prism.total_volume(), 0.10 * 0.10 * 0.002, rtol=1e-12)
    assert m_prism.max_divergence_closure_error() < 1e-13

    m_hybrid = openmold.make_hybrid_blm_prism_tet_mesh(
        nx=6, ny=6, blm_layers_per_wall=3, core_layers=2,
        lx=0.06, ly=0.06, thickness=0.002, growth_ratio=1.25
    )
    assert m_hybrid.max_divergence_closure_error() < 1e-13
    centroids = m_hybrid.cell_centroids()
    assert centroids.shape == (m_hybrid.num_cells(), 3)


def test_thin_wall_conduction_fp64_and_mixed_precision(tmp_path: Path):
    H = 0.002
    k = 0.25
    Q = 1.0e7
    Tw = 353.15

    m = openmold.make_thin_wall_blm_prism_mesh(
        nx=8, ny=8, blm_layers_per_wall=5, core_layers=4,
        lx=0.08, ly=0.08, thickness=H, growth_ratio=1.2
    )

    T64, res64 = openmold.solve_thin_wall_conduction(
        m, diffusivity=k, t_zmin=Tw, t_zmax=Tw, source_const=Q, mixed_precision=False
    )
    T_mp, res_mp = openmold.solve_thin_wall_conduction(
        m, diffusivity=k, t_zmin=Tw, t_zmax=Tw, source_const=Q, mixed_precision=True
    )

    assert res64.converged and res64.iterations < 20
    assert res_mp.converged and res_mp.iterations < 20
    assert np.linalg.norm(T64 - T_mp) / np.linalg.norm(T64) < 1e-8

    z = m.cell_centroids()[:, 2]
    T_exact = Tw + (Q / (2.0 * k)) * z * (H - z)
    rel_l2 = np.linalg.norm(T64 - T_exact) / np.linalg.norm(T_exact - Tw)
    assert rel_l2 < 1.5e-2

    vtu_path = tmp_path / "thin_wall.vtu"
    xdmf_prefix = tmp_path / "thin_wall"
    openmold.write_vtu(str(vtu_path), m, [("Temperature_K", T64)])
    openmold.write_xdmf_binary(str(xdmf_prefix), m, [("Temperature_K", T64)])

    assert vtu_path.exists() and vtu_path.stat().st_size > 1000
    assert (tmp_path / "thin_wall.xdmf").exists()
    assert (tmp_path / "thin_wall.bin").exists()
