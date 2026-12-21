# OpenMold

**High-performance, GPU-accelerated, open-source 3D injection molding simulation engine built from scratch in C++20 + Kokkos + Python.**

Licensed under **Apache-2.0**. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete Physics, Numerical Discretization, CAD (`NVIDIA USD BRep`), BLM Meshing, HPC, Material Standard (OPMS), and 6-Phase Roadmap specification.

## Phase 0 Capabilities (Implemented)
- **Performance-Portable Kokkos Core (`C++20`)**: Single-source GPU/CPU SoA execution targeting CUDA, ROCm, SYCL, OpenMP, and Serial backends, with MPI communicator abstraction.
- **Hybrid 3D Mesh + 1D Beam Topology (`openmold_mesh`)**: Supports hexahedra, triangular prisms (wedges), tetrahedra, pyramids, and 1D runner/cooling beams with exact cell volumes, centroids, face normals, non-orthogonal flux decomposition ($\mathbf{\Delta}_f + \mathbf{k}_f$), boundary patches, and a built-in thin-wall Boundary-Layer Mesh (BLM) generator for high-aspect-ratio (50:1+) verification.
- **From-Scratch Sparse Linear Algebra (`openmold_linalg`)**:
  - `CSRMatrix<Scalar>` and `BSRMatrix<Scalar, BlockSize>` in Kokkos `View` memory spaces with FP64 $\leftrightarrow$ FP32 casting.
  - Krylov solvers: `PCG`, `BiCGSTAB`, `GMRES(m)`, and `FGMRES(m)` supporting mixed-precision FP32 preconditioners inside FP64 outer solves.
  - GPU-friendly smoothers (`L1Jacobi`, `Chebyshev`) and **Anisotropic Semi-Coarsened Algebraic Multigrid (`AnisotropicAMG`)** tuned for thin-wall BLM prism meshes.
- **Open Visualization I/O (`openmold_io`)**: Native VTK XML UnstructuredGrid (`.vtu`) and XDMF + binary writers for ParaView.
- **Python SDK (`openmold`)**: Zero-copy NumPy interop via `nanobind`.
- **Automated V&V (`vv/phase0`)**: Catch2 + Pytest verification suite covering divergence-theorem geometric integrity, anisotropic 50:1 prism AMG mesh-independent convergence, mixed-precision FGMRES parity, and 2nd-order 3D FVM Poisson spatial convergence.

## Quick Start

```bash
cmake --preset cpu-openmp
cmake --build --preset cpu-openmp
ctest --preset cpu-openmp --output-on-failure
PYTHONPATH=build/cpu-openmp/python:python pytest vv/phase0
```
