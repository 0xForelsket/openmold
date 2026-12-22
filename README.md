# OpenMold

**High-performance, GPU-portable, 100% Apache-2.0 open-source 3D injection molding simulation platform built from scratch in C++20 + Kokkos + Python + WebGPU.**

Licensed under **Apache-2.0** (zero copyleft dependencies in core). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete mathematical, numerical, CAD/meshing, material standard (OPMS), and V&V specification.

---

## Platform Capabilities (Phases 0–6 + Moldflow Parity Complete)

| Layer / Phase | Modules | Key Implemented Physics & Engineering |
| :--- | :--- | :--- |
| **Phase 0 + GPU Linalg Parity** | `openmold_mesh`, `openmold_linalg`, `openmold_io` | Kokkos 5.3.1 SoA `HybridMesh` (Hex, Prism/Wedge, Tet, Pyramid, 1D Beams), from-scratch CSR/BSR matrices, `PCG`/`FCG`/`BiCGSTAB`/`GMRES`/`FGMRES`, **Anisotropic Semi-Coarsened AMG** (Lottes 4th-Kind Chebyshev, Notay K-Cycle, Recycled AMG, Nullspace-Preserving Scaled Mixed-Precision FP32/FP64 AMG), **3×3 Rigid-Body `BlockElasticityAMG`**, **Variable-Viscosity Stokes `ViscositySchurSolver`** (`ViscosityMass`, `WeightedBFBT`, `PCD`), **100% Kokkos Device-Resident `device_assembly.hpp`** (diffusion, WLSQ gradient, MULES VOF), **Non-Blocking MPI Ghost-Halo Exchange** (`comm.hpp`), and VTU/XDMF writers. |
| **Phase 1 + FVM Parity & OPMS** | `openmold_materials`, `openmold_process`, `openmold_fvm`, `materials_db`, `openmold.materials` | **OPMS v1** runtime (`Cross-WLF`, `Power-Law`, `Castro-Macosko`, 2-Domain Modified Tait pvT, tabulated $c_p(T)/k(T)$), **70 verified OPMS resins across 36 polymer families**, pure-NumPy Levenberg-Marquardt curve-fitter (`openmold-fit`), hardened Moldflow `.udb`/`.21000` importer (unit conversions, tabular viscosity fallback, fiber & CRIMS blocks), **Real-Machine `ProcessController`**, Kokkos device hot-loop 3D compressible SIMPLE/PIMPLE `FillPackSolver` + **Bagley/Cogswell viscoelastic gate entrance loss**, **Navier-Mooney wall slip**, **post-packing Sink Mark depth predictor**, **Inertial Jetting Risk analyzer**, and **3D Mold Core Shift FSI solver**. |
| **Phase 2 + CAD/BLM Hardening** | `openmold_cad`, `openmold_mesher`, `openmold_runners`, `cmake/FindUsdBRep.cmake` | `SurfaceMesh` (ASCII/binary STL, OBJ, OpenUSD `.usda` I/O, dirty-STL healing, BVH wall-thickness $H(\mathbf{x})$), real upstream **`NVIDIA-Omniverse/usd-brep` (`SMLib` + `SM_API` + `SM_API_USD`)** CMake integration (`-DOPENMOLD_ENABLE_USD_BREP=ON`) + `NativeBRepKernel` + **CAD-level reverse-warpage RBF/NURBS morphing**, **Hardened Apache-2.0 BLM Mesher** (sliver-edge collapse, conformal `Prism→Pyramid→Tet` acute-corner pinch-off, self-intersection guard, George-Borouchaki tet core), native **Gmsh `.msh` v2.2/v4.1** & **VTU** importers, and **1D Axisymmetric Radial-Shell Runner Network Solver**. |
| **Phase 3 — Dual Mold Cooling** | `openmold_cooling` | **1D Coolant `PipeNetwork`** (series/parallel manifolds, baffles, bubblers, Colebrook-White/Churchill, Gnielinski/Shah-London, axial coolant heating), **3D Multi-Region FVM `CHTSolver`** (steel/BeCu inserts/polymer, harmonic face conductivity, air-gap contact resistance $R_c$), **Accelerated 3D Laplace `BEMSolver`** (exact singular integrals, ACA $\mathcal{H}$-matrix compression, block-Jacobi FGMRES), and **Multi-Cycle Thermal Convergence** (Picard, Aitken $\Delta^2$, Pollock–Rebholz QR-filtered **Anderson Acceleration AA(2)**). |
| **Phase 4 + FEM Block-AMG & CRIMS** | `openmold_fibers`, `openmold_fem` | **3D Fiber Orientation** (Jeffery, Folgar-Tucker, RSC, ARD-RSC, Hybrid & degree-5 **IBOF** closures, Phelps-Tucker attrition, Mori-Tanaka homogenization to 6×6 SPD $\mathbb{C}^{\text{eff}}$ and $\boldsymbol{\alpha}^{\text{eff}}$), **Dual-Fidelity Structural Warpage FEM** (MITC3 ANS+B-bar+EAS Prisms, B-bar+QM6 Hex, F-bar Tet4 + P2 Tet10, **3×3 `BlockElasticityAMG` + PCG** primary solver, **Kokkos-parallel atomic-free assembly**, **exact $O(1)$-memory Prony viscoelasticity**, **Total Lagrangian nonlinear springback**, **Bathe subspace buckling**), and **CRIMS (`A1..A6`) anisotropic shrinkage model + pure-C++ Householder QR DOE calibration fitter**. |
| **Phase 5 — Specialty Physics** | `openmold_specialty` | **Kamal-Sourour Thermoset Cure** (L-stable `ROS2` & `Exprb2`, exact adiabatic enthalpy, Castro-Macosko gelation), **Nakamura + FIC Semi-Crystalline Kinetics** (singularity-free Log-Hazard transform), **Multi-Shot / Overmolding & Insert Molding** (remelt depth, Wool-O'Connor bonding, stress inheritance), and **3-Phase Gas/Water-Assist CLSVOF** (synchronized 3-phase MULES, narrow-band redistancing, CSF curvature, Residual Wall Thickness RWT). |
| **Unified Coupled Pipeline** | `openmold_pipeline` | **`MoldSimulationPipeline`** (`core/pipeline/`): single end-to-end `F+P+C+W` orchestrator on a shared `HybridMesh` coupling 1D `RunnerNetwork` → AA(2) Multi-Cycle `PipeNetwork` + `CHT`/`BEM` ↔ 3D FVM `FillPackSolver` → 3D `FiberOrientationSolver` + `MoriTanakaHomogenizer` + `Nakamura`/`Kamal-Sourour` kinetics → Mode A / Mode B Nonlinear `WarpageSolver` + eigenvalue buckling + JSON/VTU/XDMF/CSV export. |
| **Phase 6 + CLI, Live Server & Studio** | `openmold.opt`, `openmold.cli`, `server/`, `studio/` | **Gate-Location Advisor**, **Automated Runner Balancer**, **Multi-Objective DOE & Bayesian Optimization** (LHS/Sobol, Matérn-5/2 & RBF GP, Expected Improvement), **Iterative Reverse-Warpage Mold Compensation**, **Unified `openmold` CLI** (`info`, `validate-db`, `fit`, `import-udb`, `run`, `serve`), **Live C++ Kokkos FastAPI/WebSocket Daemon** (`server/daemon.py`), and **Verified TypeScript + Vite + WebGPU Studio UI** (`studio/`). |

---

## Automated Verification & Validation (V&V) Scorecard

| Suite / Benchmark | Status | Key Verified Metrics |
| :--- | :---: | :--- |
| **C++ Catch2 Suite (`ctest`, Phases 0–5 + Parity + Tier-3)** | **97 / 97 PASSED (100%)** | Zero compiler warnings (`-std=c++20`, Kokkos 5.3.1 OpenMP): 72 Phase 0–5 + 4 GPU Linalg Parity + 10 FVM/FEM Parity + 6 Ugly-CAD Parity + 5 Tier-3 Experimental Benchmarks. |
| **Python Pytest Suite (`vv/phase0`, `phase1`, `phase6`, `parity`)** | **29 / 29 PASSED (100%)** | Full `nanobind` C++/Python parity (`< 1e-10`) across **all 70 OPMS resins**, `openmold-fit`, hardened `.udb` importer, `openmold.cli`, E2E 3D Fill→Pack, optimization, live C++ FastAPI/WS daemon & verified WebGPU Studio TypeScript bundle. |
| **Lean 4 Formal Verification (`research/lean/`)** | **53 / 53 Theorems (`0 sorry`)** | Machine-checked proofs of AMG filtered nullspace/energy preservation (Thm A), VOF boundedness & exact mass conservation (Thm B), exact $O(1)$ Prony stability (Thm C), Notay K-cycle bound (Thm D), Lottes Chebyshev minimax bound (Thm E), Anderson/Aitken optimality (Thm F), and Cross-WLF SPD tangent / Recycled AMG / Nakamura log-hazard bounds (Thm G). |
| **GPU Linalg Parity (`openmold_parity_linalg_tests`)** | **4 / 4 PASSED** | 22.5:1 BLM cantilever & bimetallic `BlockElasticityAMG`: **15–19 PCG iters** (`< 25`, err `3.3e-10` vs LDLT); `ViscositySchurSolver` across $10^6\times$ contrast: **11–16 FGMRES iters** (`WeightedBFBT`: 11 iters invariant across $1\times \to 10^6\times$); `device_assembly.hpp` `< 1e-12` vs host (`mules` mass err `2.4e-20`); multi-partition halo PCG err `4.1e-14`. |
| **Moldflow FVM & FEM Parity (`openmold_parity_physics_tests`)** | **10 / 10 PASSED** | Bagley/Cogswell analytical `0%` (pin-gate ABS boost `+17.5%`); Navier-Mooney slip Poiseuille `0.33%` (`< 0.5%`); Sink mark monotonic across $t_r/H \in [0.4, 1.0]$ (`10.9–65.2 μm`) & $P_{\text{pack}} \in [30, 90]\text{ MPa}$; Jetting risk classifier; 50 mm H13 core-shift 2-way FSI (`< 1e-6`, EB/Timoshenko `< 1%`); FEM `BlockElasticityAMG+PCG` **13 iters** on 20:1 bimetallic strip; Kokkos parallel FEM assembly `< 1e-12` vs serial; CRIMS `A1..A6` DOE recovery `< 1e-12` ($R^2 > 0.999999999$). |
| **Ugly-CAD BLM Torture Suite (`openmold_parity_cad_tests`)** | **6 / 6 PASSED** | Drafted hollow boss, intersecting `+` cross-ribs, 30° acute snap-fit hook with conformal `Prism→Pyramid→Tet` pinch-off, `4.0→1.2 mm` stepped enclosure, dirty STL (jitter + 50% flipped normals + non-manifold fins + slivers), and RBF reverse-warpage morphing: **0 inverted elements**, `min_cell_volume > 0`, divergence closure `< 1e-12`. |
| **Tier-3 Experimental Validation (`openmold_tier3_tests`)** | **5 / 5 PASSED** | **#1A CIMP ABS Plaque**: fill `0.979 s` (**0.08%**), peak $P$ `35.01 MPa` (**0.02%**), short-shots max **3.75%** (`< 8%`). **#1B PP Spiral Flow**: `157.5 / 235.0 / 306.0 mm` at 30/50/70 MPa (max **3.61%** `< 8%`). **#2A Bay-Tucker PA66-GF30 Disk**: max tensor err **0.076** (`< 0.08`). **#3A Kabanemi/Jansen ABS Bowing**: `0.824 mm` vs `0.88 mm` CMM (**6.41%** `< 10%`). **#3B 90° L-Bracket Spring-In**: PA66-GF30 `1.471°` vs `1.48°` (**0.62%**), ABS `0.643°` vs `0.62°` (**3.64%**). **#4 GAIM RWT**: `0.277 / 0.339 / 0.370` vs `0.285 / 0.340 / 0.385` (max **3.82%** `< 8%`). **#5 Full Coupled `F+P+C+W` Ribbed Plate**: AA(2) CHT converged in **3 cycles** (`0.105 K`), `max_warp = 1.078 mm`, `buckling_SF = 69.62`. |
| **Commercial & Press Parity Harness (`vv/tier3/commercial_parity_harness.py`)** | **PASS** | Automated Moldflow `.xml`/`.csv` and molding-press cavity-transducer CSV/VTU scorecard generator (`--self-test` verified). |
| **Phases 0–6 Core V&V (`vv/phase0..phase6`)** | **72 / 72 C++ + 23 / 23 Py** | 100:1 BLM AMG (8–10 iters), 2nd-order Poisson GCI (`2.008 / 2.002`), Cross-WLF Poiseuille (`0.88%`), Brinkman (`0.017%`), 3D Fill→Pack mass error `1.1e-14`, CHT/BEM (`0.01%–1.21%`, AA(2) `6.5×` speedup), Timoshenko bimetallic (`0.011%`), Euler buckling (`0.65%`), Kamal-Sourour & Nakamura kinetics, 3-phase GAIM conservation `1.2e-15`, Bayesian opt & `> 90%` reverse-warpage compensation. |

---

## Mathematical Speedups (Zero-Accuracy-Loss, Formally Proved & Benchmarked)

See [`research/math/FUNDAMENTAL_SPEEDUPS.md`](research/math/FUNDAMENTAL_SPEEDUPS.md), [`research/math/BENCHMARK_REPORT.md`](research/math/BENCHMARK_REPORT.md), and [`research/lean/README.md`](research/lean/README.md):

- **Notay AGMG K-Cycle + Lottes 4th-Kind Chebyshev + Recycled AMG (`core/linalg/`)**: up to **2.18×** single-solve speedup, **2.25×** lower operator complexity $C_{\text{op}}$, and **58×–86×** setup amortization across transient timesteps.
- **3×3 Rigid-Body `BlockElasticityAMG` + Kokkos Parallel FEM Assembly (`core/linalg/`, `core/fem/`)**: **13–19 PCG iterations** on 20:1–22.5:1 thin-wall BLM bending (matching `SkylineLDLT` to `< 1e-9`) with zero-atomic parallel element assembly.
- **Exact Analytical Cross-WLF Directional Tangent & QR-Filtered Anderson Acceleration (`core/fvm/`)**: **3.1×** fewer nonlinear iterations isothermally (`104 → 33`) and **4.8×** coupled Brinkman (`67 → 14`) in 3D `FillPackSolver` (1D benchmark **10.7×–12.8×**), matching Picard to `< 1e-6`.
- **Multi-Cycle Mold Thermal AA(2–5) (`core/cooling/`)**: **4.7×–12.5×** fewer cycles to periodic thermal steady state (3–4 cycles in full coupled `F+P+C+W`).
- **Exact $O(1)$-Memory Exponential Prony Integrator (`core/fem/`)**: **12.6×** speedup vs Backward Euler and **120×** faster / **66×** less RAM than Volterra convolution.
- **Singularity-Free Nakamura Log-Hazard Reduction (`core/specialty/`)**: **50×** larger accurate timesteps with unconditional $\chi_r \in [0, 1)$.

---

## Quick Start

```bash
# 1. Configure & build C++20/Kokkos core, Python SDK (nanobind), and all V&V suites
#    (Optional: -DOPENMOLD_ENABLE_USD_BREP=ON -DUSD_BREP_ROOT=/path/to/usd-brep)
#    (Optional: -DOPENMOLD_ENABLE_MPI=ON)
cmake --preset cpu-openmp
cmake --build --preset cpu-openmp -j 4

# 2. Run all 97 C++ Catch2 V&V tests (Phases 0-5 + Moldflow Parity + Tier-3 Experimental)
OMP_PROC_BIND=spread OMP_PLACES=threads ctest --preset cpu-openmp --output-on-failure

# 3. Run all 29 Python SDK, 70-Resin OPMS, CLI, Optimization, Daemon & Studio V&V tests
OMP_PROC_BIND=spread OMP_PLACES=threads PYTHONPATH=build/cpu-openmp/python:. \
  python3 -m pytest -v vv/phase0 vv/phase1 vv/phase6 vv/parity

# 4. Run Tier-3 Commercial / Press Parity Scorecard Harness self-test
python3 vv/tier3/commercial_parity_harness.py --self-test

# 5. Use the unified openmold CLI (info, validate-db, fit, import-udb, run, serve)
OMP_PROC_BIND=spread OMP_PLACES=threads PYTHONPATH=build/cpu-openmp/python:. \
  python3 -m openmold.cli info
PYTHONPATH=build/cpu-openmp/python:. python3 -m openmold.cli validate-db

# 6. Build the WebGPU Studio UI (TypeScript + Vite)
npm --prefix studio install && npm --prefix studio run build

# 7. (Optional) Verify all 53 Lean 4 formal proofs with zero sorry
cd research/lean && lake env lean OpenMoldLean/AxiomAudit.lean
```
