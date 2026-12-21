# OpenMold

**High-performance, GPU-portable, 100% Apache-2.0 open-source 3D injection molding simulation platform built from scratch in C++20 + Kokkos + Python + WebGPU.**

Licensed under **Apache-2.0** (zero copyleft dependencies in core). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete mathematical, numerical, CAD/meshing, material standard (OPMS), and V&V specification.

---

## Platform Capabilities (Phases 0–6 Complete)

| Phase | Modules | Key Implemented Physics & Engineering |
| :--- | :--- | :--- |
| **Phase 0 — Core & HPC Linalg** | `openmold_mesh`, `openmold_linalg`, `openmold_io` | Kokkos 5.3.1 SoA `HybridMesh` (Hex, Prism/Wedge, Tet, Pyramid, 1D Beams), from-scratch CSR/BSR matrices, `PCG`/`FCG`/`BiCGSTAB`/`GMRES`/`FGMRES`, **Anisotropic Semi-Coarsened AMG** with **Lottes 4th-Kind Chebyshev**, **Notay K-Cycle**, **Two-Tier Recycled AMG Setup**, and **Nullspace-Preserving Scaled Mixed-Precision FP32/FP64 AMG**, VTU/XDMF writers. |
| **Phase 1 — Fill + Pack + OPMS** | `openmold_materials`, `openmold_process`, `openmold_fvm`, `materials_db`, `openmold.materials` | **OPMS v1** runtime (`Cross-WLF`, `Power-Law`, `Castro-Macosko`, 2-Domain Modified Tait pvT, tabulated $c_p(T)/k(T)$), 5 verified starter resins, pure-NumPy Levenberg-Marquardt curve-fitter (`openmold-fit`), Moldflow `.udb`/`.21000` importer, **Real-Machine `ProcessController`** (multi-stage profiles, 4 V/P switchover triggers, pressure throttling, sequential valve gates), unified 3D compressible SIMPLE/PIMPLE `FillPackSolver` with WLSQ gradients, Rhie-Chow interpolation, bounded compressive MULES VOF, viscous/compressive heating, frozen skin, weld-line & air-trap detection. |
| **Phase 2 — CAD, BLM & Runners** | `openmold_cad`, `openmold_mesher`, `openmold_runners` | `SurfaceMesh` (ASCII/binary STL, OBJ, OpenUSD `.usda` I/O, healing, BVH wall-thickness $H(\mathbf{x})$), `UsdBRepAdapter` (`NVIDIA usd-brep` hook + `NativeBRepKernel` CSG/cavity subtraction), **Custom Apache-2.0 BLM Mesher** (graded inward prism extrusion with $\le 0.35 H(\mathbf{x})$ capping, positive-Jacobian pullback, conformal tet core), native **Gmsh `.msh` v2.2/v4.1** & **VTU** importers, and **1D Axisymmetric Radial-Shell Runner Network Solver** ($N_r = 12$ shells, circular/trapezoidal/annular, Kirchhoff Newton solver, gate freeze-off, 1D–3D `GateCouplingState`). |
| **Phase 3 — Dual Mold Cooling** | `openmold_cooling` | **1D Coolant `PipeNetwork`** (series/parallel manifolds, baffles, bubblers, Colebrook-White/Churchill, Gnielinski/Shah-London, axial coolant heating), **3D Multi-Region FVM `CHTSolver`** (steel/BeCu inserts/polymer, harmonic face conductivity, air-gap contact resistance $R_c$, transient closed/open cycling), **Accelerated 3D Laplace `BEMSolver`** (exact singular/near-field integrals, ACA $\mathcal{H}$-matrix compression, block-Jacobi FGMRES), and **Multi-Cycle Thermal Convergence** (Picard, Aitken $\Delta^2$, Pollock–Rebholz QR-filtered **Anderson Acceleration AA(2)**). |
| **Phase 4 — Fibers & Warpage FEM** | `openmold_fibers`, `openmold_fem` | **3D Fiber Orientation** (Jeffery, Folgar-Tucker, RSC, ARD-RSC, Hybrid & degree-5 **IBOF** closures, Phelps-Tucker length attrition & FLD, Eshelby/Mori-Tanaka/Advani-Tucker/Camacho-Tucker homogenization to 6×6 SPD $\mathbb{C}^{\text{eff}}$ and $\boldsymbol{\alpha}^{\text{eff}}$), and **Dual-Fidelity Structural Warpage FEM** (locking-free MITC3 ANS+B-bar+EAS Prisms, B-bar+QM6 Hex, F-bar Tet4 + P2 Tet10 upgrade, **exact $O(1)$-memory exponential Prony viscoelasticity** with unilateral mold contact, 3-2-1 kinematic stabilization, **Total Lagrangian nonlinear springback**, and **Bathe subspace eigenvalue buckling**). |
| **Phase 5 — Specialty Physics** | `openmold_specialty` | **Kamal-Sourour Thermoset Cure** (L-stable `ROS2` & `Exprb2`, exact adiabatic enthalpy conservation, Castro-Macosko gelation), **Nakamura + FIC Semi-Crystalline Kinetics** (singularity-free Log-Hazard transform $u = [-\ln(1-\chi_r)]^{1/n_A}$), **Multi-Shot / Overmolding & Insert Molding** (transfer cooling, remelt depth, Wool-O'Connor bonding, stress relaxation & warpage inheritance), and **3-Phase Gas/Water-Assist CLSVOF** (synchronized 3-phase MULES partition-of-unity transport, narrow-band level-set redistancing, CSF curvature, Residual Wall Thickness Ratio RWT). |
| **Phase 6 — Opt, Server & Studio** | `openmold.opt`, `server/`, `studio/` | **Gate-Location Advisor** (geodesic + thickness-weighted flow resistance), **Automated Runner Balancer**, **Multi-Objective DOE & Bayesian Optimization** (LHS/Sobol, Matérn-5/2 & RBF GP surrogates, Expected Improvement, Pareto hypervolume), **Iterative Reverse-Warpage Mold Compensation** (STL & OpenUSD `.usda` export), **FastAPI REST + WebSocket Live Telemetry Daemon** (`server/daemon.py`), and **Tauri + TypeScript + WebGPU Studio UI** (`studio/`). |

---

## Automated Verification & Validation (V&V) Scorecard

| Suite / Artifact | Status | Key Verified Metrics |
| :--- | :---: | :--- |
| **C++ Catch2 Suite (`ctest`, Phases 0–5)** | **72 / 72 PASSED (100%)** | Zero compiler warnings (`-std=c++20`, Kokkos 5.3.1 OpenMP). |
| **Python Pytest Suite (Phases 0, 1, 6)** | **23 / 23 PASSED (100%)** | Full `nanobind` C++/Python parity (`< 1e-10`), `openmold-fit`, `.udb` importer, E2E 3D Fill→Pack, optimization, FastAPI/WS daemon & WebGPU Studio checks. |
| **Lean 4 Formal Verification (`research/lean/`)** | **53 / 53 Theorems (`0 sorry`)** | Lean 4.37.1 machine-checked proofs of AMG filtered nullspace/energy preservation (Thm A), VOF boundedness & exact mass conservation (Thm B), exact $O(1)$ exponential Prony stability (Thm C), Notay K-cycle uniform condition bound (Thm D), Lottes 4th-kind Chebyshev minimax bound (Thm E), Anderson/Aitken optimality (Thm F), and Cross-WLF tangent SPD / Recycled AMG / Nakamura log-hazard bounds (Thm G). Verified via `AxiomAudit.lean` (standard Lean axioms only). |
| **Phase 0 — Anisotropic BLM AMG & Poisson** | Verified | 67:1–100:1 BLM prisms ($10^6\times$ frozen skin): **8–10 iters**, 2nd-order 3D Poisson GCI rates `2.008 / 2.002`, recycled AMG **8.6×–86× setup speedup** (`rel_diff = 3.8e-12`), scaled MP-AMG handles `1e-28` to `1e+40`. |
| **Phase 1 — Fill+Pack Analytical & Mass Cons.** | Verified | Power-Law ($n=0.4$) Poiseuille `0.74%` (< 1%), Cross-WLF ABS Poiseuille `0.88%` (< 1%), Newtonian Brinkman `0.017%` & Cross-WLF Nahme-Griffith `1.36%` (< 1.5%), 2-domain Tait pressurization/cooling `< 2.4e-6%` (< 0.2%), 3D plate Fill→V/P→Pack global mass conservation **`1.1e-14`** (< `1e-6`), strict VOF $\phi \in [0, 1]$. |
| **Phase 2 — CAD/BLM & 1D Runners** | Verified | BVH wall-thickness error `< 1%`, BLM mesher 0 inverted elements & divergence closure `< 1e-12`, Power-Law pipe ($n=1.0, 0.5, 0.35$) error `< 0.001%`, 4-cavity H-runner balance & gate freeze-off verified. |
| **Phase 3 — Cooling CHT / BEM / AA(2)** | Verified | PipeNetwork Colebrook/Gnielinski `< 5e-16`, composite CHT + $R_c$ `< 0.5%` on Hex & Tet, 3D H-matrix BEM vs FVM CHT agreement `0.01%–1.21%` (< 2.5%), **AA(2) multi-cycle speedup `6.50×`** (`26 -> 4` cycles to `< 0.1 K`). |
| **Phase 4 — Fibers & Structural Warpage FEM** | Verified | Jeffery orbit `< 0.5%`, IBOF total symmetry `< 1e-14` & PSD across realizable triangle, Timoshenko bimetallic strip on 20:1 BLM prisms **`0.011%`** (zero shear locking), near-incompressible ($\nu=0.495$) P2 Tet10 `0.25%` / Hex8 `0.47%`, exact Prony `< 5e-16`, Euler column buckling **`0.65%`**. |
| **Phase 5 — Cure, Cryst, Overmold, Gas-Assist** | Verified | Kamal-Sourour `ROS2`/`Exprb2` `< 0.5%` & exact adiabatic $\Delta T$ `< 1e-10`, Nakamura log-hazard Avrami `< 1e-12`, 2-shot remelt & stress inheritance, 3-phase Gas-Assist partition-of-unity **`8.9e-16`**, 3-phase mass conservation **`1.2e-15`**, RWT `0.342`. |
| **Phase 6 — Opt, Compensation, Daemon & Studio** | Verified | 4-cavity family mold runner balance `< 0.5%` imbalance, Bayesian multi-objective GP optimization, reverse-warpage mold compensation `> 90%` deflection reduction + STL/USDA export, live FastAPI/WS telemetry & WebGPU WGSL studio verified. |

---

## Mathematical Speedups (Zero-Accuracy-Loss, Formally Proved & Benchmarked)

See [`research/math/FUNDAMENTAL_SPEEDUPS.md`](research/math/FUNDAMENTAL_SPEEDUPS.md), [`research/math/BENCHMARK_REPORT.md`](research/math/BENCHMARK_REPORT.md), and [`research/lean/README.md`](research/lean/README.md):

- **Notay AGMG K-Cycle + Lottes 4th-Kind Chebyshev + Recycled AMG (`core/linalg/`)**: up to **2.18×** single-solve speedup, **2.25×** lower operator complexity $C_{\text{op}}$, and **58×–86×** setup amortization across transient timesteps.
- **Exact Analytical Cross-WLF Directional Tangent & QR-Filtered Anderson Acceleration (`core/fvm/`, default-on, toggle via `FillPackConfig`)**: 1D-benchmark **10.7×–12.8×** wall-clock speedup (`128 -> 8` nonlinear iterations); in the 3D `FillPackSolver` (Cross-WLF $n=0.28$ BLM slit) measured **3.1×** fewer nonlinear iterations isothermally (`104 -> 33`) and **4.8×** coupled Brinkman (`67 -> 14`), matching baseline Picard to `< 1e-6` (outer SIMPLE p-u coupling limits the 3D gain vs 1D).
- **Multi-Cycle Mold Thermal AA(2–5)**: **4.7×–12.5×** fewer cycles to periodic thermal steady state.
- **Exact $O(1)$-Memory Exponential Prony Integrator (`core/fem/`)**: **12.6×** speedup vs Backward Euler and **120×** faster / **66×** less RAM than Volterra convolution.
- **Singularity-Free Nakamura Log-Hazard Reduction (`core/specialty/`)**: **50×** larger accurate timesteps with unconditional $\chi_r \in [0, 1)$.

---

## Quick Start

```bash
# 1. Configure & build C++20/Kokkos core, Python SDK (nanobind), and all V&V suites
cmake --preset cpu-openmp
cmake --build --preset cpu-openmp -j 4

# 2. Run all 72 C++ Catch2 V&V tests (Phases 0-5)
OMP_PROC_BIND=spread OMP_PLACES=threads ctest --preset cpu-openmp --output-on-failure

# 3. Run all 23 Python SDK, OPMS, Optimization & Daemon V&V tests (Phases 0, 1, 6)
OMP_PROC_BIND=spread OMP_PLACES=threads PYTHONPATH=build/cpu-openmp/python:. \
  python3 -m pytest -v vv/phase0 vv/phase1 vv/phase6

# 4. (Optional) Verify all 53 Lean 4 formal proofs with zero sorry
cd research/lean && lake env lean OpenMoldLean/AxiomAudit.lean

# 5. (Optional) Launch headless FastAPI/WebSocket solver daemon
PYTHONPATH=build/cpu-openmp/python:. python3 -m server.daemon --host 0.0.0.0 --port 8080
```
