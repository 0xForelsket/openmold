# OpenMold Tier-3 Experimental & Industrial Validation Suite

This directory implements **Tier-3 Experimental & Industrial Validation** as specified in [`docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md) (Sections 4.3 and 9), exercising the unified end-to-end coupled `F+P+C+W` orchestrator (`openmold::pipeline::MoldSimulationPipeline` in [`core/pipeline/`](../../core/pipeline/)) alongside all core physics solvers.

## Contents

| File | Purpose |
| :--- | :--- |
| `experimental_datasets.hpp` | Digitized published literature reference datasets with exact citations, geometries, materials, processing conditions, and Tier-3 acceptance criteria. |
| `test_tier3_benchmarks.cpp` | Automated Catch2 validation suite running `MoldSimulationPipeline` and subsystem solvers against all 4 published experimental benchmarks plus an end-to-end coupled industrial ribbed-plate `F+P+C+W` simulation (both CHT/Mode-B and BEM/Mode-A/Thermoset). |
| `commercial_parity_harness.py` | Zero-dependency Python CLI scorecard generator comparing OpenMold `.json`/`.csv`/`.vtu` outputs side-by-side against user-supplied Moldflow `.xml`/`.csv` exports or molding-press cavity-transducer logs. |

## Published Experimental Benchmarks & Acceptance Criteria

| # | Benchmark | Literature Reference | Physics Validated | Acceptance Gate |
| :-: | :--- | :--- | :--- | :---: |
| **1A** | **CIMP Rectangular Plaque Short-Shots & Cavity Pressure (ABS)** | Chiang, Hieber & Wang (1991), *Polym. Eng. Sci.* 31(2):125–139 | 3D FVM MULES VOF fill front $L(t)$, V/P switchover, packing pressure plateau, post-freeze Tait pressure decay, global mass conservation ($< 10^{-6}$) | **±8%** |
| **1B** | **Spiral Flow Pressure-Length Scaling (PP)** | ASTM D3123 / Beaumont (2007); Griffiths et al. (2007), *JMPT* 189:418–427 | Cross-WLF non-Newtonian shear-thinning slit flow on thin-wall BLM prism meshes | **±8%** |
| **2A** | **Center-Gated Disk Fiber Orientation (PA66-GF30)** | Bay & Tucker (1992), *Polym. Compos.* 13(4):332–341; Phelps & Tucker (2009), *JNNFM* 156:165–176 | Through-thickness shell-core-shell orientation tensor $(A_{rr}, A_{\theta\theta}, A_{zz})$ via RSC + IBOF closure | **±0.08** |
| **2B** | **ASTM Tensile Strip Fiber Orientation & Homogenization (PA66-GF30)** | Wang, O'Gara & Tucker (2008), *J. Rheol.* 52(5):1179–1200 | 3D FVM `FiberOrientationSolver` + `MoriTanakaHomogenizer` anisotropic $(C^{\text{eff}}, \boldsymbol{\alpha}^{\text{eff}})$ | **±0.08** |
| **3A** | **Asymmetric-Mold-Temp Plate CMM Bowing (Unfilled ABS)** | Kabanemi et al. (1998), *Polym. Eng. Sci.* 38(1):21–37; Jansen et al. (1998) | Locking-free thin-wall BLM prism FEM warpage & asymmetric thermal bending direction/magnitude | **±10%** |
| **3B** | **90° L-Bracket Corner Springback (PA66-GF30 & Unfilled ABS)** | Sridhar & Narh (1999), *J. Inj. Mold. Technol.*; Huang & Tai (2001), *JMPT* 110:1–9 | Anisotropic Mori-Tanaka CTE mismatch + inner-corner thermal asymmetry 3D FEM spring-in angle $\Delta\theta$ | **±10%** |
| **4** | **Gas-Assist Tubular Channel Residual Wall Thickness (RWT)** | Polynkin, Pittman & Sienz (2005), *Polym. Eng. Sci.* 45(8):1049–1058; Gao et al. (1998) | 3-phase CLSVOF `GasAssistSolver` RWT vs short-shot / delay time / gas pressure + strict $< 10^{-6}$ 3-phase conservation | **±8%** |
| **5** | **End-to-End Coupled Industrial Ribbed-Plate Pipeline (`F+P+C+W`)** | OpenMold `MoldSimulationPipeline` release gate | 1D `RunnerNetwork` (`GateCouplingState`) + AA(2) Multi-Cycle `PipeNetwork` + `CHTSolver`/`BEMSolver` + 3D FVM `FillPackSolver` + 3D `FiberOrientationSolver` + `MoriTanakaHomogenizer` + `Nakamura+FIC` / `Kamal-Sourour` + Mode A/B `WarpageSolver` (O(1) Prony + Total Lagrangian + Buckling) + VTU/XDMF/JSON/CSV exports | **All stages converged** |

## Running the Commercial / Press Parity Harness

Run the built-in self-test:

```bash
python3 vv/tier3/commercial_parity_harness.py --self-test
```

Compare an OpenMold `PipelineReport` JSON (plus optional `.csv` / `.vtu`) against a Moldflow XML export or press transducer CSV log:

```bash
python3 vv/tier3/commercial_parity_harness.py \
  --openmold /tmp/openmold_tier3_ribbed_plate.json \
  --openmold-vtu /tmp/openmold_tier3_ribbed_plate.vtu \
  --reference path/to/moldflow_export.xml \
  --output-md parity_scorecard.md \
  --output-json parity_scorecard.json
```

Exit code is `0` when all evaluated metrics pass Tier-3 tolerances (`[ PASS ]`), and `1` otherwise (`[ FAIL ]`).
