# Open-Source Injection Molding Simulation Platform — Architecture & Engineering Master Specification

> [!NOTE]
> **Working Codename:** `OpenMold` (placeholder—renameable at repository creation)  
> **License:** Apache-2.0 (100% permissive core; zero copyleft contamination)  
> **Document Purpose:** Master architectural blueprint and engineering specification locking down physics, numerical discretization, CAD/meshing, GPU/MPI compute, material modeling, UI/optimization, and Verification & Validation (V&V) prior to scaffolding and implementation.

---

## 1. Finalized Design Decisions Matrix

| Domain | Architectural Decision | Rationale |
| :--- | :--- | :--- |
| **Physics Scope** | Full Thermoplastics **Fill + Pack + Cool + Warp (F+P+C+W)** + **Fiber Orientation**, **Multi-Shot / Overmolding / Insert Molding**, **Thermoset / Reactive Curing**, **3-Phase Gas/Water-Assist**, and **Semi-Crystalline Kinetics** | Single unified PDE & coupling architecture capable of replacing commercial Moldflow Insight / Moldex3D end-to-end. |
| **Geometric Paradigm** | **Pure 3D volumetric engine** (hybrid tet/prism/hex/pyramid with thin-wall boundary-layer resolution) + **1D beam elements** for runners and cooling channels | Uniformly handles fountain flow, thick ribs/bosses, 3D gas core-out, multi-shot interfaces, and 3D fiber tensors without maintaining two divergent 2.5D/3D codebases. |
| **Numerical Discretization** | **Hybrid FVM + FEM** (Moldex3D-style): cell-centered FVM (pressure-based SIMPLE/PIMPLE + sharp conservative VOF) for flow/thermal/multiphase/kinetics/fibers; FEM on identical mesh topology for warpage & residual stress | Strict local mass/energy/phase conservation for 3-phase gas-assist & compressible pvT packing, coupled with locking-free anisotropic structural FEM without geometric projection loss. |
| **Mold Cooling** | **Dual Engine**: 3D FVM Conjugate Heat Transfer (CHT) for mold blocks/heterogeneous inserts/conformal cooling **+** accelerated Boundary Element Method (BEM) for fast no-mold-mesh screening, both coupled to 1D pipe-network coolant models | Supports both rapid early-design iterations (no steel mesh needed) and production-grade transient conformal/insert cooling. |
| **Warpage Constitutive Model** | **Dual-Fidelity Structural FEM**: (1) Fast linear anisotropic thermo-elastic mode; (2) Full **thermoviscoelastic** in-mold residual stress (generalized Maxwell / WLF) + **geometric nonlinear** (large-deflection / buckling) post-ejection springback | Matches speed when screening and delivers physics-grounded residual stress and snap-through buckling accuracy when validating tooling. |
| **"From Scratch" Boundary & CAD Kernel** | All physics solvers, FVM/FEM/BEM discretizations, constitutive models, and core GPU/CPU sparse linear solvers (Krylov + AMG) built from scratch. Use **NVIDIA USD BRep (SMLib, Apache-2.0)** for NURBS B-rep CAD; custom Apache-2.0 BLM mesher + decoupled external mesh importers | Eliminates OpenFOAM/CalculiX wrapping and LGPL/GPL lock-in while leveraging an industrial 28-year NURBS B-rep kernel (`usd-brep`) under Apache-2.0. |
| **Language & Compute Stack** | **C++20/23 core + Kokkos** (CUDA / ROCm / SYCL / OpenMP) + **MPI** + **Python SDK (`nanobind`)** | Native zero-overhead C++ interop with `usd-brep`, single-source performance portability across GPU vendors and CPUs, and scalable multi-GPU MPI clusters. |
| **Performance & Precision** | **Single-GPU workstation first** (24–80 GB VRAM; 1M–5M BLM cells Fill+Pack in minutes), MPI multi-GPU to 50M+ cells + CPU/OpenMP fallback. **FP64** governing conservation/pressure/FEM + optional **FP32** preconditioners/smoothers | Guarantees numerical robustness on high-aspect-ratio BLM prism meshes while maximizing GPU memory bandwidth where safe. |
| **Material Database** | **Open Polymer Material Standard (OPMS)** schema + experimental curve-fitting toolkit (rheometer/DSC/pvT/DMA CSV) + user-supplied Moldflow (`.udb`/`.21000`) importers + Git-backed community resin catalog with CI physics-sanity checks | Directly addresses commercial Moldflow's data moat with open standards, reproducible fitting, and automated physical validity checks. |
| **Process Controller** | **Full real-machine controller**: multi-stage ram velocity & packing profiles, V/P switchover (vol %, cavity pressure sensor, stroke), machine pressure/tonnage limits, sequential hot-runner valve gates, automated multi-cycle Cool-Fill-Pack convergence | Enables 1-to-1 reproduction of real injection molding press setups and sequential automotive molding workflows. |
| **UI & Ecosystem** | Decoupled headless C++/Python engine & server daemon (HDF5/XDMF, VTU/PVTU, OpenUSD export) + **WebGPU Studio UI (Tauri + TypeScript/WebGPU)** | Clean separation of heavy remote/local GPU compute from interactive pre/post-processing, live monitoring, and ParaView/Omniverse interoperability. |
| **Optimization & Compensation** | Built-in gate-location advisor, runner balancer, multi-objective DOE/Bayesian optimization (Python SDK), and **reverse-warpage mold compensation** (deformed mesh + NURBS/USD BRep offset workflow) | Closes the CAE-to-tooling loop for practical moldmakers. |
| **V&V Accuracy Standard** | **3-Tier Automated V&V**: Tier 1 analytical PDE benchmarks in CI; Tier 2 conservation (< 1e-6) & GCI mesh convergence; Tier 3 published experimental validation (±5–10%) + pluggable commercial/press comparison harness | Enforces measurable, regression-proof accuracy from commit one. |

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Input["Geometry, Materials & Process Inputs"]
        CAD["CAD Input (OpenUSD / STEP / IGES / STL)"]
        MAT["OPMS Material DB + Curve Fitter + .udb Importer"]
        PROC["Machine & Process Recipe (Profiles, V/P, Valve Gates)"]
    end

    subgraph Pre["Pre-Processing & Meshing (Apache-2.0)"]
        BREP["NVIDIA USD BRep (SMLib) - Healing, Cavity Booleans, Surface Triangulation"]
        BLM["Custom BLM Mesher - Prism Layers + Tet Core + 1D Beams"]
        EXTM["External Mesh Importers (CGNS / VTK / Gmsh .msh / USD)"]
    end

    subgraph Core["OpenMold C++20 / Kokkos / MPI Core Engine"]
        CTRL["Multi-Cycle Process Orchestrator & Machine Controller"]
        FVM["3D Cell-Centered FVM Solver (Flow, VOF/3-Phase, Thermal, Pack, Fibers, Cure, Crystallinity)"]
        COOL["Mold Cooling Engine (3D FVM CHT + FMM/H-Matrix BEM + 1D Pipe Network)"]
        FEM["3D Structural FEM Solver (Thermo-Elastic + Thermoviscoelastic + Nonlinear Buckling)"]
        LIN["From-Scratch GPU/CPU Linear Algebra (PCG, BiCGSTAB, FGMRES, Semi-Coarsened AMG, CPR)"]
    end

    subgraph Output["Outputs, Optimization & Studio"]
        IO["Parallel I/O (HDF5/XDMF, VTU/PVTU, OpenUSD, Parquet)"]
        OPT["Optimization & Reverse-Warpage Tooling (Gate Advisor, Runner Balance, DOE, USD BRep Compensation)"]
        PY["Python SDK (nanobind)"]
        UI["WebGPU Studio UI (Tauri + TypeScript/WebGPU) via gRPC/WS Daemon"]
    end

    CAD --> BREP
    BREP --> BLM
    EXTM --> CTRL
    BLM --> CTRL
    MAT --> CTRL
    PROC --> CTRL

    CTRL --> FVM
    CTRL --> COOL
    CTRL --> FEM
    FVM <--> COOL
    FVM --> FEM
    FVM --> LIN
    COOL --> LIN
    FEM --> LIN

    CTRL --> IO
    IO --> UI
    CTRL --> PY
    PY --> OPT
    OPT --> BREP
    PY --> UI
```

### Core Architectural Invariants
1. **Single Mesh Topology Across Fluid & Structure**: Every 3D FVM control volume (prism, tet, hex, pyramid) shares exact nodal connectivity with the 3D FEM structural element mesh. Cell-centered flow/thermal/fiber/shrinkage state maps directly to element Gauss quadrature points with zero geometric search or interpolation smearing.
2. **Backend-Agnostic Physics Kernels**: All PDE assembly, gradient reconstruction, flux limiters, constitutive evaluations, and linear algebra kernels are written once against `Kokkos::parallel_for` / `Kokkos::parallel_reduce` and `Kokkos::View` memory spaces. No raw vendor-locked CUDA/HIP kernels leak into physics modules.
3. **Zero Implicit State Between Stages**: Every analysis stage (`Cool`, `Fill`, `Pack`, `Warp`, `Shot_k`) exchanges strictly typed, checkpointable `SimulationState` snapshots (serializable to HDF5) enabling deterministic restarts, multi-shot inheritance, and multi-cycle convergence.

---

## 3. Governing Physics & Constitutive Models

### 3.1 Non-Isothermal Compressible Generalized Newtonian Flow (Fill & Pack)

In the cavity (and 3D runner domains), polymer melt flow is governed by compressible conservation of mass, momentum, and energy formulated uniformly across both Filling (nearly incompressible melt + compressible air/gas) and Packing (weakly compressible Tait melt):

$$\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{u}) = 0$$

$$\frac{\partial (\rho \mathbf{u})}{\partial t} + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u}) = -\nabla p + \nabla \cdot \boldsymbol{\tau} + \rho \mathbf{g} + \mathbf{f}_\sigma$$

$$\rho c_p \left(\frac{\partial T}{\partial t} + \mathbf{u} \cdot \nabla T\right) = \nabla \cdot (k \nabla T) + \eta \dot{\gamma}^2 + \beta T \left(\frac{\partial p}{\partial t} + \mathbf{u} \cdot \nabla p\right) + \dot{Q}_{\text{cryst}} + \dot{Q}_{\text{cure}}$$

Where:
- Viscous stress tensor $\boldsymbol{\tau} = \eta(\dot{\gamma}, T, p, \alpha, \chi) \left[\nabla \mathbf{u} + (\nabla \mathbf{u})^T - \frac{2}{3}(\nabla \cdot \mathbf{u})\mathbf{I}\right]$, with generalized shear rate $\dot{\gamma} = \sqrt{2 \mathbf{D} : \mathbf{D}}$, $\mathbf{D} = \frac{1}{2}(\nabla \mathbf{u} + (\nabla \mathbf{u})^T)$.
- $\beta = -\frac{1}{\rho}\left(\frac{\partial \rho}{\partial T}\right)_p$ is the thermal expansion coefficient (captures adiabatic compressive heating during high-pressure packing).
- $\mathbf{f}_\sigma$ is the continuum surface force (CSF) term, active primarily at polymer–gas/water interfaces in gas/water-assist molding.
- Viscous dissipation $\eta \dot{\gamma}^2$ is evaluated explicitly/semi-implicitly using reconstructed face/cell velocity gradients across the boundary-layer prisms to capture sharp shear-heating temperature spikes near the frozen skin.

> [!IMPORTANT]
> **Low-Reynolds Creeping-Flow Conditioning:** Polymer melt viscosities span $10^1$–$10^6\text{ Pa}\cdot\text{s}$ ($\text{Re} \ll 1$, $\text{Pe} \gg 1$, $\text{Br} \sim O(1\text{–}10)$). The viscous stress term dominates momentum; therefore, momentum diffusion is always treated **fully implicitly** (including cross-component coupling when viscosity gradients $\nabla \eta$ are steep near the frozen layer).

### 3.2 Rheology & Viscosity Constitutive Models

1. **Cross-WLF (Thermoplastics Default)**:
   $$\eta(\dot{\gamma}, T, p) = \frac{\eta_0(T, p)}{1 + \left(\frac{\eta_0 \dot{\gamma}}{\tau^*}\right)^{1-n}}, \quad \eta_0(T, p) = D_1 \exp\left[\frac{-A_1 (T - T^*(p))}{A_2(p) + (T - T^*(p))}\right]$$
   with $T^*(p) = D_2 + D_3 p$, $A_2(p) = \tilde{A}_2 + D_3 p$, and numerical viscosity cap $\eta_{\max}$ below the no-flow temperature $T_{\text{nf}}$ to represent the solidified frozen layer cleanly without singular matrices.
2. **Carreau-Yasuda & Power-Law** (for analytical verification and specialized resins).
3. **Castro-Macosko (Thermosets / Reactive Encapsulation)**:
   $$\eta(\dot{\gamma}, T, \alpha) = \frac{\eta_0(T)}{1 + \left(\frac{\eta_0 \dot{\gamma}}{\tau^*}\right)^{1-n}} \left(\frac{\alpha_g}{\alpha_g - \alpha}\right)^{C_1 + C_2 \alpha}, \quad \eta_0(T) = B \exp\left(\frac{T_b}{T}\right)$$
   where $\alpha_g$ is the gelation conversion threshold (viscosity capped smoothly as $\alpha \to \alpha_g^-$).
4. **Crystallinity Viscosity Coupling**: Optional multiplicative solidification factor $f_\chi(\chi)$ for fast-crystallizing semi-crystalline polymers (e.g., PA66, POM, PBT) near $T_c$.

### 3.3 Compressibility & 2-Domain Modified Tait pvT Equation of State

Specific volume $v(T, p) = 1/\rho(T, p)$ follows the industry-standard 2-domain Modified Tait model:

$$v(T, p) = v_0(T)\left[1 - C \ln\left(1 + \frac{p}{B(T)}\right)\right] + v_t(T, p), \quad C = 0.0894$$

- **Melt state** ($T > T_t(p)$): $v_0 = b_{1m} + b_{2m}\bar{T}$, $B(T) = b_{3m} \exp(-b_{4m}\bar{T})$, $v_t = 0$.
- **Solid state** ($T \le T_t(p)$): $v_0 = b_{1s} + b_{2s}\bar{T}$, $B(T) = b_{3s} \exp(-b_{4s}\bar{T})$, $v_t = b_7 \exp(b_8\bar{T} - b_9 p)$ (captures crystalline transition step).
- Transition temperature $T_t(p) = b_5 + b_6 p$, with $\bar{T} = T - b_5$.
- **Thermoset cure shrinkage** and **crystallization-rate shift** add incremental volumetric strain $\Delta \varepsilon_v^{\text{cure}}(\alpha)$ and $\Delta \varepsilon_v^{\text{cryst}}(\chi)$ consistently into both the packing continuity equation and the warpage thermal-shrinkage tensor.
- Local compressibility $\psi = \left(\frac{\partial \rho}{\partial p}\right)_T = \frac{\rho^2 v_0 C}{B(T) + p}$ feeds directly into the pressure-correction equation during packing!

### 3.4 Multiphase Interface Tracking (2-Phase & 3-Phase Gas/Water-Assist)

To unify standard polymer-air filling with **3-phase gas-assist and water-assist injection molding**, we transport $M-1$ conserved volume fractions $\phi_k \in [0, 1]$ ($\sum_{k=1}^M \phi_k = 1$, where $k \in \{\text{polymer}, \text{assist-fluid}, \text{air}\}$):

$$\frac{\partial (\rho_k \phi_k)}{\partial t} + \nabla \cdot (\rho_k \phi_k \mathbf{u}) + \nabla \cdot \left(\rho_k \mathbf{u}_{c,k} \phi_k (1 - \phi_k)\right) = 0$$

- **Sharpening Scheme**: Algebraic compressive VOF (**MULES / HRIC / THINC-QQ**) guarantees strict boundedness $\phi_k \in [0, 1]$ and machine-precision mass conservation across arbitrary prism/tet/polyhedral meshes on GPUs.
- **Coupled Level-Set Re-distancing (CLSVOF)** (activated for gas/water-assist and high-accuracy weld-line tracking): Periodic narrow-band Eikonal re-distancing of a signed distance function $\psi_{\text{LS}}$ from $\phi_k = 0.5$ yields smooth interface normals $\mathbf{n} = \nabla \psi_{\text{LS}} / |\nabla \psi_{\text{LS}}|$ and curvature $\kappa = -\nabla \cdot \mathbf{n}$ for accurate gas-core bubble penetration and surface tension $\mathbf{f}_\sigma = \sigma \kappa \nabla \phi$.
- **Air Venting & Air Traps**: Air phase follows compressible ideal-gas law ($\rho_{\text{air}} = p / R T$) with permeable vent boundary conditions (Darcy/orifice law on parting-line vent patches). Unvented pockets where $p_{\text{air}}$ spikes and $\phi_{\text{air}}$ becomes isolated are automatically flagged as **air traps** with adiabatic compression temperature estimates (diesel-effect burn risk).
- **Weld Lines & Meld Lines**: Tracked continuously by detecting converging melt fronts ($\phi_{\text{poly}}$ crossing $0.5$ from distinct advected flow-front arrival-ID / distance fields) and computing impingement angle $\theta_{\text{weld}}$ ($\theta < 135^\circ \Rightarrow$ weld line; $\theta \ge 135^\circ \Rightarrow$ meld line), local meeting temperature, and packing pressure for strength-index estimation.

### 3.5 Fiber Orientation & Micromechanics

For short and long fiber-reinforced thermoplastics (e.g., PA66-GF30, PP-LGF40), we solve the 3D advection-evolution PDE for the symmetric 2nd-order orientation tensor $\mathbf{A} = \langle \mathbf{p} \otimes \mathbf{p} \rangle$ ($\text{tr}(\mathbf{A}) = 1$, 5 independent scalar components):

$$\frac{D\mathbf{A}}{Dt} = \mathbf{W}\cdot\mathbf{A} - \mathbf{A}\cdot\mathbf{W} + \xi\left(\mathbf{D}\cdot\mathbf{A} + \mathbf{A}\cdot\mathbf{D} - 2\mathbb{A}_4 : \mathbf{D}\right) + 2\dot{\gamma}\left[\mathbf{C}_I(\mathbf{I} - 3\mathbf{A}) \text{ or ARD-RSC term}\right]$$

- **Models**: Folgar-Tucker (short fibers), **RSC** (Reduced Strain Closure — captures slowed orientation kinetics in thin walls), and **ARD-RSC** (Anisotropic Rotary Diffusion — Phelps-Tucker / iARD-RPR for long-fiber core-shell profiles).
- **4th-Order Closure $\mathbb{A}_4$**: **IBOF** (Invariant-Based Optimal Fitting) and **ORW3** (Orthotropic Fitted Closure) to preserve positive-definiteness and avoid unphysical oscillations.
- **Shear-Induced Fiber Concentration & Length Attrition**: Optional Phelps-Tucker fiber-breakage ODE along streamlines and suspension-balance migration hook.
- **Micromechanical Homogenization (Flow $\to$ Warpage)**: At freeze-off, each element's frozen $\mathbf{A}$ and $\mathbb{A}_4$ map isotropic matrix properties $(E_m(T), \nu_m, \alpha_m)$ and transversely isotropic fiber properties $(E_{f1}, E_{f2}, G_{f12}, \alpha_{f1}, \alpha_{f2}, L/D, v_f)$ through **Mori-Tanaka (Eshelby tensor) + Advani-Tucker orientation averaging** to produce the full 21-component anisotropic stiffness tensor $\mathbb{C}^{\text{eff}}$ and 6-component CTE tensor $\boldsymbol{\alpha}^{\text{eff}}$ for FEM warpage.

### 3.6 Reactive Curing (Thermosets) & Semi-Crystalline Kinetics

- **Thermoset Curing (Kamal-Sourour)**:
  $$\frac{\partial \alpha}{\partial t} + \mathbf{u} \cdot \nabla \alpha = \left(K_1(T) + K_2(T)\alpha^m\right)(1 - \alpha)^n, \quad K_i(T) = A_i \exp\left(-\frac{E_i}{R T}\right)$$
  Coupled to energy via exothermic source $\dot{Q}_{\text{cure}} = \rho H_{\text{tot}} \frac{D\alpha}{Dt}$, Castro-Macosko viscosity, and chemical cure shrinkage.
- **Semi-Crystalline Kinetics (Nakamura + Flow-Induced Crystallization)**:
  $$\frac{D \chi_r}{Dt} = n_A K(T, \dot{\gamma})(1 - \chi_r)\left[-\ln(1 - \chi_r)\right]^{\frac{n_A - 1}{n_A}}$$
  where $\chi = \chi_\infty \chi_r$ is absolute crystallinity, $K(T, \dot{\gamma})$ combines Hoffman-Lauritzen quiescent nucleation/growth with a shear-work / dumbbell-stretch FIC enhancement factor, feeding latent heat $\dot{Q}_{\text{cryst}} = \rho \Delta H_f \frac{D\chi}{Dt}$, solid specific volume shift, and crystallinity-dependent modulus $E(\chi, T)$.

### 3.7 Dual Mold Cooling Engine (3D FVM CHT + Accelerated BEM + 1D Pipe Network)

1. **1D Coolant Pipe-Network Solver**:
   - Solves steady or transient 1D incompressible network flow (Kirchhoff nodal pressure balance + Darcy-Weisbach friction + minor elbow/baffle/bubbler losses) to obtain exact flow rates $Q_j$, Reynolds numbers $\text{Re}_j$, and pressure drops across parallel/series circuits, baffles, and bubblers.
   - Solves 1D axial coolant energy advection-conduction with local convective film coefficient $h_c(\text{Re}, \text{Pr})$ via Gnielinski (turbulent) / Shah-London (laminar) correlations.
2. **3D FVM Conjugate Heat Transfer (CHT) Mode**:
   - Solves $\rho_m c_{p,m} \frac{\partial T_m}{\partial t} = \nabla \cdot (k_m \nabla T_m)$ across the 3D mold base, heterogeneous inserts (H13, P20, BeCu, ceramic, plastic inserts), and part cavity simultaneously via implicit harmonic-weighted interface fluxes with configurable thermal contact resistance $R_c$ (air gap formation during shrinkage!).
   - Supports both **cycle-averaged steady CHT** and **full transient mold-wall temperature cycling** (including mold-open convection/radiation phase).
3. **Accelerated Boundary Element Method (BEM) Mode**:
   - For fast cycle-averaged cooling without meshing the 3D steel mold block, solves Laplace's equation $\nabla^2 \bar{T}_m = 0$ on the boundary surfaces (cavity surface, cooling channel walls, mold exterior) via collocation BEM accelerated by **Fast Multipole Method (FMM) / $\mathcal{H}$-matrix** ($O(N \log N)$ complexity instead of dense $O(N^2)$), iterating with the 1D coolant network and cycle-averaged cavity heat flux.

### 3.8 Multi-Shot / Overmolding & Insert Molding

- Supports ordered multi-domain regions $\{\Omega_{\text{insert}}, \Omega_{\text{shot 1}}, \Omega_{\text{shot 2}}, \dots, \Omega_{\text{shot } K}\}$ with distinct materials and process recipes.
- **Thermal Coupling**: Shot $k-1$ cools during transfer/mold-rotation time $t_{\text{transfer}}$, then acts as a live solid CHT subdomain during Shot $k$ filling/packing. Interface cells where $T_{\text{sub}} > T_{\text{melt}, k-1}$ track **remelt depth** (bonding strength indicator).
- **Mechanical Inheritance**: Deformed geometry and frozen-in residual stress tensor $\boldsymbol{\sigma}_0^{(k-1)}$ from Shot $k-1$ transfer cleanly into the combined multi-material FEM assembly for final composite warpage (with tied or cohesive/frictional inter-shot interface options).

### 3.9 Dual-Fidelity Structural Warpage & Residual Stress (FEM)

#### Mode A: Fast Anisotropic Linear Thermo-Elastic Warpage
Computes effective total incompatible strain $\boldsymbol{\varepsilon}^{\text{th+sh}}$ from freeze-off to room temperature $T_{\text{amb}}$ (combining pvT volumetric shrinkage, differential cooling thermal strain $\int \boldsymbol{\alpha}^{\text{eff}} dT$, crystallization shrinkage, and cure shrinkage), then solves static equilibrium with 3-2-1 kinematic stabilization (eliminating rigid-body modes):

$$\int_\Omega \mathbf{B}^T \mathbb{C}^{\text{eff}} \mathbf{B}\, d\Omega \,\mathbf{u} = \int_\Omega \mathbf{B}^T \mathbb{C}^{\text{eff}} \boldsymbol{\varepsilon}^{\text{th+sh}}\, d\Omega$$

#### Mode B: High-Fidelity Thermoviscoelastic In-Mold Residual Stress + Nonlinear Buckling
1. **In-Mold Stress Accumulation** (tracked across Pack + In-Mold Cool in every solidified element):
   - Stress evolves via a hereditary generalized Maxwell Prony series in reduced time $\xi(t) = \int_0^t \frac{ds}{a_T(T(s))}$ (WLF shift factor $a_T$):
     $$\boldsymbol{\sigma}(t) = \int_0^t \mathbb{C}_{\text{relax}}\!\left(\xi(t) - \xi(\tau)\right) : \left(\frac{d\boldsymbol{\varepsilon}}{d\tau} - \frac{d\boldsymbol{\varepsilon}^{\text{th+sh}}}{d\tau}\right) d\tau$$
   - Computed recursively in $O(1)$ memory per Prony branch ($N_p \approx 8\text{–}15$ internal state tensors per Gauss point—no full history storage!).
   - Cavity walls impose unilateral normal contact ($u_n \le 0$ until shrinkage detaches the part from the steel wall) plus hydrostatic packing pressure $-p(t)\mathbf{I}$ prior to solidification.
2. **Post-Ejection Springback & Geometric Nonlinear Buckling**:
   - At ejection time $t_{\text{eject}}$, mold constraints are released and the unbalanced residual stress $\boldsymbol{\sigma}_0$ drives full **Total Lagrangian Geometric Nonlinear FEM** (Green-Lagrange strain $\mathbf{E}$, 2nd Piola-Kirchhoff stress $\mathbf{S}$, tangent stiffness $\mathbf{K}_T = \mathbf{K}_M + \mathbf{K}_G$) solved with Newton-Raphson + Riks arc-length continuation to capture thin-wall buckling, oil-canning, and snap-through warpage accurately!
   - Also supports linearized eigenvalue buckling analysis ($\mathbf{K}_M \boldsymbol{\phi} = -\lambda \mathbf{K}_G \boldsymbol{\phi}$) to report buckling safety factors (matching Moldflow's *Warp Buckling* output).

---

## 4. Numerical Discretization & Coupling Algorithms

### 4.1 Cell-Centered FVM on Hybrid BLM Meshes
- **Supported 3D Cell Types**: Triangular prisms (wedges, for boundary layers), tetrahedra (core), hexahedra, pyramids (prism-to-tet transition), and general convex polyhedra.
- **Gradient Reconstruction**: Weighted Least-Squares (WLSQ) cell-centered gradients with Venkatakrishnan / Barth-Jespersen slope limiters—critical for accuracy on high-aspect-ratio thin-wall prisms where Green-Gauss loses accuracy on skewed faces.
- **Diffusive Fluxes**: Over-relaxed minimum-correction non-orthogonal decomposition $\mathbf{S}_f = \mathbf{\Delta}_f + \mathbf{k}_f$, with implicit orthogonal part and deferred explicit non-orthogonal correction (2–3 inner non-orthogonal correctors).
- **Pressure-Velocity-Density Coupling (Unified Compressible PIMPLE/SIMPLE)**:
  - Rhie-Chow momentum interpolation with consistent viscosity & surface-tension balancing prevents checkerboard pressure oscillations.
  - Pressure equation naturally includes the Tait compressibility term $\frac{\psi}{\Delta t} p^{n+1}$ (reducing smoothly to incompressible $\nabla \cdot \mathbf{u} = 0$ in molten filling regions and becoming a stiff parabolic pressure-diffusion equation during compressible packing!).
- **1D Runner Beam $\leftrightarrow$ 3D Cavity Coupling**:
  - 1D axisymmetric circular/trapezoidal/annular runner elements discretize radial temperature/viscosity across $N_r \approx 10\text{–}16$ concentric radial Gauss-Lobatto shells (capturing frozen runner skin & shear heating accurately!).
  - Gate junction enforces strict mass flow continuity $\dot{m}_{\text{1D}} = \sum_{f \in \Gamma_{\text{gate}}} \dot{m}_f$, pressure equality $p_{\text{1D}} = \bar{p}_{\text{gate}}$, and bulk-enthalpy continuity.

### 4.2 Locking-Free FEM Structural Discretization
Thin-walled injection-molded parts ($t/L \sim 10^{-3}\text{–}10^{-2}$) with near-incompressible rubbery polymers ($\nu \to 0.495$ near $T_g$) suffer catastrophic **shear locking** and **volumetric locking** with standard linear elements. To guarantee accuracy on the exact BLM mesh:
- **Prisms (6-node wedges)**: Use **Enhanced Assumed Strain (EAS)** or **Assumed Natural Strain (ANS) + $\bar{\mathbf{B}}$ selective reduced integration** to eliminate both through-thickness shear locking and near-incompressible volumetric locking.
- **Tetrahedra**: Use **10-node quadratic (P2) tets** (upgraded automatically from P1 mesh via edge mid-nodes for structural solves) OR **nodal-averaged / F-bar P1 tets** in fast mode.
- **Zero-Projection Mapping**: Because structural elements match fluid cells 1-to-1 (with prism layers preserved), cell-averaged temperature history, Tait volumetric shrinkage, crystallinity, cure, and fiber orientation tensors map directly to element Gauss points with exact volume conservation.

### 4.3 Multi-Cycle Convergence & Real-Machine Process Controller

```mermaid
sequenceDiagram
    participant Ctrl as Process Controller
    participant Cool as Mold Cooling (CHT / BEM)
    participant Fill as 3D FVM Filling
    participant Pack as 3D FVM Packing
    participant Warp as 3D FEM Warpage

    Ctrl->>Cool: Initialize mold T0 (cycle 0)
    loop Multi-Cycle Thermal Convergence (until max |dT_mold| < 0.5 C)
        Cool-->>Fill: Map cycle-start mold wall T_w(x)
        loop Filling Timesteps (Adaptive CFL)
            Fill->>Ctrl: Report vol_filled, P_inj, P_sensors, clamp_force, front_arrival
            Ctrl->>Fill: Update ram velocity stage, pressure-limit throttle, sequential valve-gate states
            Note over Ctrl,Fill: Trigger V/P Switchover (vol %, P_sensor, or stroke)
        end
        Fill-->>Pack: Transfer full 3D state (u, p, T, phi, A, alpha, chi)
        loop Packing & In-Mold Cooling Timesteps
            Pack->>Ctrl: Report gate_freeze, P_cavity, clamp_force
            Ctrl->>Pack: Apply multi-stage packing pressure profile
        end
        Pack-->>Cool: Pass time-varying cavity heat flux q_w(x, t)
        Cool->>Cool: Solve mold thermal cycle (closed + open time)
    end
    Pack-->>Warp: Transfer stress/shrinkage history, frozen A, alpha, chi, T_eject
    Warp->>Warp: Release mold constraints -> Nonlinear springback & buckling solve
```

#### Machine Controller Features
- **Multi-Stage Velocity & Packing Profiles**: Piecewise-linear or ramp-limited screw velocity vs. stroke/time and holding pressure vs. time.
- **V/P Switchover Criteria**: First-triggered among `% volume filled`, `injection pressure limit`, `cavity pressure transducer threshold`, `ram position`, or `injection time`.
- **Machine Envelopes**: Automatic velocity throttling when $P_{\text{inj}} \ge P_{\max}$ (pressure-limited fill) and clamping force warning/mold-deflection alert when $F_{\text{clamp}} = \int_{\Gamma_{\text{parting}}} p\, n_{\text{clamp}}\, dA > F_{\max}$.
- **Sequential Hot-Runner Valve Gates**: Per-gate open/close triggers based on elapsed time, melt-front arrival at a virtual sensor node, or local cavity pressure—enabling weld-line elimination in large multi-gated parts.

---

## 5. CAD & Meshing Pipeline (`NVIDIA USD BRep` + Custom BLM)

### 5.1 NVIDIA USD BRep (`SMLib`, Apache-2.0) Integration
Instead of OpenCASCADE, the geometry subsystem builds natively on **NVIDIA `usd-brep` (SMLib, Apache-2.0)**:
- **Exact NURBS B-Rep Operations**: Import OpenUSD (`omniSolid`) natively (plus STEP/IGES/JT via optional modular translation bridges without polluting the core license), perform B-rep healing (stitching gaps, removing sliver faces, fixing orientations), exact face/edge tagging (gate patches, parting faces, inserts, vent edges), and solid Booleans:
  - Automatic **mold block cavity subtraction** ($\Omega_{\text{mold}} = \Omega_{\text{block}} \setminus (\Omega_{\text{part}} \cup \Omega_{\text{runners}} \cup \Omega_{\text{channels}})$).
  - Automatic **multi-shot interface extraction** ($\Gamma_{\text{int}} = \partial\Omega_{\text{shot 1}} \cap \partial\Omega_{\text{shot 2}}$).
- **Curvature-Adaptive Surface Triangulation**: Generate watertight, feature-preserving surface meshes directly from exact NURBS surfaces with controllable chordal error, minimum/maximum edge length, and guaranteed conformal node matching across multi-body CHT interfaces.

### 5.2 Custom Apache-2.0 Boundary-Layer Mesh (BLM) Generator
Accurate thin-wall injection molding requires **3–5 anisotropic layers through each half-thickness** to resolve the sharp parabolic velocity gradient, viscous shear-heating peak, and solidified frozen skin—without wasting tens of millions of isotropic tets.

1. **Medial-Axis / Wall-Thickness Field**: Compute local part thickness $H(\mathbf{x})$ via ray-cast / Voronoi medial-axis estimation on the `usd-brep` surface mesh.
2. **Adaptive Inward Prism Extrusion**:
   - Extrude $N_L = 3\text{–}5$ graded prism layers inward along smoothed surface normals with geometric growth ratio $r \in [1.15, 1.35]$.
   - Automatically cap total prism stack height at $\le 0.35 H(\mathbf{x})$ in ultra-thin ribs, sharp corners, and fillets using local collision detection and smooth **layer pinch-off** (inserting pyramid/tet transitions cleanly rather than creating inverted elements).
3. **Core Tetrahedralization**:
   - Fill the remaining interior cavity (and optional 3D mold block) using an in-house Apache-2.0 constrained Delaunay / advancing-front tetrahedralizer with edge-flip/Laplacian/optimization smoothing to guarantee Jacobian positivity and bounded dihedral angles.
4. **1D Beam Network Generation**:
   - Snap 1D runner and cooling-channel polylines directly to B-rep gate faces and mold-block heat-exchange surfaces.
5. **External Mesh Compatibility**:
   - Decoupled out-of-process/plugin importers for **CGNS**, **VTK/VTU**, **OpenUSD**, and **Gmsh `.msh`** allow power users to bring meshes from any external mesher while keeping the core binary 100% Apache-2.0.

---

## 6. HPC, GPU/Kokkos Data Structures & From-Scratch Linear Algebra

### 6.1 Kokkos Memory Architecture & Parallel Execution
- **Structure-of-Arrays (SoA) Everywhere**: All cell, face, and node fields live in `Kokkos::View<double*>` / `Kokkos::View<double**>` with `LayoutLeft` on GPUs (coalesced warp memory transactions) and `LayoutRight` on CPUs (AVX-512/NEON vectorization).
- **Zero-Race GPU Assembly**:
  - **FVM Face Loops**: Either (a) cell-gather formulation (each GPU thread owns one cell and iterates over its $4\text{–}6$ incident faces—zero atomics, ideal for GPU!) or (b) graph-colored face scatter. Cell-gather is primary for maximum GPU throughput on structured-degree tet/prism meshes.
  - **FEM Element Assembly**: Graph-colored element batches or Kokkos hierarchical team-policy assembly (`TeamPolicy` per element/patch) directly into pre-allocated CSR/BSR sparse matrices.
- **Persistent Device Residency**: During a transient Fill/Pack solve, all field arrays, sparse matrices, AMG hierarchies, and Krylov vectors stay **100% resident in GPU VRAM**. Host transfers occur only for tiny scalar telemetry (pressure, volume filled, V/P triggers) and asynchronous I/O checkpoints.

### 6.2 From-Scratch GPU/CPU Sparse Linear Solver Library (`openmold::linalg`)

| Component | Algorithms Built From Scratch | Purpose & Injection-Molding Tuning |
| :--- | :--- | :--- |
| **Matrix Formats** | CSR, BSR (3x3 block for momentum & structural FEM), SELL-C-$\sigma$ (optional GPU SpMV fast path) | BSR reduces index bandwidth 3x and enables 3x3 block-Jacobi / block-ILU smoothers for coupled velocity & elasticity. |
| **Krylov Solvers** | **PCG** (SPD pressure, thermal, linear elastic FEM), **BiCGSTAB**, **GMRES(m)**, **Flexible GMRES (FGMRES)** | FGMRES enables **mixed-precision preconditioning** (FP32 AMG/smoother inside FP64 outer Krylov) without sacrificing FP64 residual convergence! |
| **Algebraic Multigrid (AMG)** | Unsmoothed & Smoothed Aggregation AMG with **Anisotropic Strength-of-Connection** & **Semi-Coarsening** | **Critical for BLM meshes**: High-aspect-ratio prisms (10:1–50:1) stall standard isotropic AMG; anisotropic strength-of-connection coarsens aggressively across the thin wall first, keeping iteration counts $O(1)$! |
| **Smoothers** | Polynomial Chebyshev (GPU-friendly, zero sequential dependencies), L1-Jacobi, Block-Jacobi, Colored Gauss-Seidel, ILU(0) | Chebyshev & L1-Jacobi achieve peak GPU bandwidth with deterministic convergence across MPI ranks. |
| **Coupled Preconditioners** | **CPR (Constrained Pressure Residual)** (optional fully coupled pressure-velocity mode for stiff packing) | Accelerates strongly coupled compressible packing & high-viscosity-contrast frozen-skin transitions. |
| **Fast BEM Solver** | **FMM / $\mathcal{H}$-Matrix** (ACA low-rank compression + GPU batcheable MatVec) | Compresses dense BEM cooling matrices from $O(N^2)$ to $O(N \log N)$ memory & runtime. |

### 6.3 Multi-GPU MPI Scaling & Memory Budget

- **Domain Decomposition**: Partition the hybrid mesh graph across MPI ranks (via built-in recursive spectral/inertial bisection or optional METIS/ParMETIS plugin) with 1-ring / 2-ring ghost halos.
- **Compute-Communication Overlap**: Split FVM/SpMV execution into interior cells and boundary-halo cells; overlap GPU-Direct MPI (`MPI_Isend`/`MPI_Irecv` on device pointers) with interior kernel execution.
- **Single-GPU Memory Budget Estimate (5M BLM Cells)**:
  - Mesh topology + geometric metrics (FP64): ~2.2 GB
  - Primary FVM fields ($\mathbf{u}, p, T, \rho, \eta, \phi_k, \mathbf{A}, \alpha, \chi$ + old-time copies): ~3.8 GB
  - CSR/BSR matrices + FP32 AMG hierarchy + Krylov workspace: ~6.5 GB
  - **Total VRAM for 5M cells:** **~12.5–15 GB** — fits comfortably inside a single **24 GB consumer/workstation GPU** (RTX 4090/5090), leaving headroom for 10M–20M cells on 48–80 GB GPUs (L40S/A100/H100) and scaling linearly to **50M+ cells** across multi-GPU nodes!

---

## 7. Open Polymer Material Standard (OPMS) & Characterization Toolkit

### 7.1 Versioned Material Schema (`opms.v1`)
Materials are stored as human-readable, schema-validated JSON/YAML files (with Parquet/SQLite binary index for fast querying) strictly in **SI units**:

```json
{
  "schema_version": "opms.v1",
  "metadata": {
    "id": "generic-pa66-gf30-v1",
    "family": "PA66",
    "filler": { "type": "short_glass_fiber", "weight_fraction": 0.30, "aspect_ratio": 25.0 },
    "source": "literature-benchmark",
    "validation_status": "verified"
  },
  "rheology": {
    "model": "cross_wlf",
    "params": { "n": 0.28, "tau_star": 85000.0, "D1": 1.2e11, "D2": 323.15, "D3": 0.0, "A1": 26.5, "A2_tilde": 51.6 },
    "no_flow_temp_K": 518.15
  },
  "pvt": {
    "model": "modified_tait_2domain",
    "params": { "b5": 528.15, "b6": 1.8e-7, "b1m": 8.9e-4, "b2m": 5.8e-7, "b3m": 1.6e8, "b4m": 4.2e-3, "b1s": 8.1e-4, "b2s": 3.1e-7, "b3s": 2.9e8, "b4s": 2.6e-3, "b7": 6.5e-5, "b8": 0.055, "b9": 1.2e-8 }
  },
  "thermal": {
    "cp_table_J_kgK": [[300.0, 1450.0], [530.0, 2650.0], [560.0, 2200.0]],
    "k_table_W_mK": [[300.0, 0.31], [560.0, 0.24]]
  },
  "mechanics": {
    "matrix": { "E_Pa": 2.8e9, "nu": 0.39, "cte_1_K": 8.5e-5 },
    "fiber": { "E1_Pa": 7.2e10, "E2_Pa": 7.2e10, "nu12": 0.22, "cte1_1_K": 5.0e-6, "cte2_1_K": 5.0e-6 },
    "viscoelastic_prony": { "T_ref_K": 333.15, "C1": 17.44, "C2": 51.6, "branches": [] }
  },
  "kinetics": {
    "crystallization": { "model": "nakamura", "chi_inf": 0.38, "delta_Hf_J_kg": 1.9e5 },
    "cure": null
  },
  "processing_window": { "melt_temp_K": [553.15, 578.15], "mold_temp_K": [353.15, 383.15], "eject_temp_K": 463.15 }
}
```

### 7.2 Characterization, Importers & Community Governance
1. **Experimental Curve-Fitting Toolkit (`openmold-fit`)**: Python CLI/library taking raw lab CSV exports (capillary/rotational rheometer $\eta(\dot{\gamma}, T)$, dilatometer pvT $v(T, p)$, DSC heat flow $c_p(T)$ & isothermal crystallization/cure, DMA storage/loss modulus $E'(\omega, T), E''(\omega, T)$) and running bounded multi-start nonlinear least-squares with automatic monotonicity/thermodynamic stability checks and residual fit plots.
2. **Commercial Format Importers**: Parser utilities for user-owned Moldflow `.udb` / `.21000` ASCII/XML material exports (for private/local engineering use without redistributing proprietary data).
3. **Git-Backed Community Resin Registry**: Open repository of literature-verified & manufacturer-contributed resins with CI checks verifying: positive viscosity over $T \in [T_{\text{amb}}, T_{\max}]$, $\partial \eta/\partial \dot{\gamma} \le 0$, $\partial v/\partial p < 0$ (positive bulk modulus), $c_p > 0$, $k > 0$, and positive-definite elasticity tensors.

---

## 8. Studio UI, Python SDK & Optimization / Compensation Tooling

### 8.1 Decoupled Engine Daemon & Open File Formats
- **Headless Engine (`openmold-solver`)**: Runs locally or on remote GPU clusters/HPC queues via JSON/YAML case files or Python SDK (`import openmold`).
- **Job & Streaming Telemetry Daemon (`openmold-server`)**: Lightweight gRPC / WebSocket service streaming live progress (fill %, injection pressure curve, clamp force, live downsampled melt-front isosurface previews) to Studio clients.
- **First-Class Open Outputs**:
  - **Parallel HDF5 + XDMF** and **VTU/PVTU**: Direct zero-conversion loading in **ParaView**.
  - **OpenUSD (`.usd`/`.usdc`)**: Native time-sampled `UsdGeomMesh` + primvars for NVIDIA Omniverse and CAD digital twins.
  - **Apache Parquet**: High-speed columnar time-series for machine traces, sensor curves, and DOE tables.

### 8.2 WebGPU Studio UI (Tauri + TypeScript + WebGPU)
- **Pre-Processing**: Import CAD (via `usd-brep` backend), inspect wall thickness heatmap, click-to-place injection gates & sequential valve gates, sketch/parameterize runner & cooling channel networks, assign OPMS materials, configure press profiles, and inspect BLM mesh cross-sections.
- **Post-Processing**: GPU-accelerated 60 FPS WebGPU rendering for 5M+ cell results—animated melt-front progression, pressure/temperature/shear-rate/frozen-layer cut-planes, highlighted **weld lines** & **air traps**, 3D **fiber orientation tensor glyphs/ellipsoids**, animated **exaggerated warpage** (X/Y/Z/total magnitude) with CAD nominal overlay and flatness/cylindricity tolerance probes.

### 8.3 Built-In Optimization & Reverse-Warpage Mold Compensation
Built on top of the Python SDK (`openmold.opt`):
1. **Gate-Location Advisor**: Fast flow-resistance / geodesic-distance + preliminary FVM pressure-balance sweep producing a visual gate-suitability heatmap across the part surface.
2. **Automated Runner Balancer**: Iterative sensitivity-driven adjustment of 1D runner diameters until multi-cavity fill-time imbalance $< 1\%$ and pressure drop is minimized.
3. **Multi-Objective DOE & Bayesian Optimization**: Latin Hypercube / Sobol sampling + Gaussian Process / NSGA-II Pareto optimization over process variables (melt $T$, mold $T$, fill time, packing profile, V/P switchover) targeting minimum warpage, clamp tonnage, and cycle time.
4. **Reverse-Warpage Mold Compensation**:
   - Computes negated deflection field $\mathbf{d}_{\text{comp}} = -\alpha_{\text{scale}} \mathbf{u}_{\text{warp}}(\mathbf{x})$ with fixed-point iteration (typically 2–3 forward F+P+C+W loops until post-warpage residual deviation meets tolerance!).
   - Exports both **compensated watertight STL/mesh** and **compensated NURBS B-rep CAD** via `usd-brep` control-point/surface morphing with G1/G2 continuity diagnostics.

---

## 9. Three-Tier Verification & Validation (V&V) Framework

Every physics module has mandatory, automated V&V gates before merging:

### Tier 1 — Analytical PDE Verification (Runs on Every CI PR)
| Benchmark | Physics Tested | Acceptance Criterion |
| :--- | :--- | :--- |
| **Power-Law & Cross-WLF Slit / Pipe Poiseuille** | Non-Newtonian momentum & wall shear rate on BLM prisms | Velocity profile & $\Delta p$ within **< 0.5%** of exact analytical solution |
| **Brinkman / Nahme-Griffith Viscous Heating** | Shear heating $\eta\dot{\gamma}^2$ coupled to temperature-dependent $\eta(T)$ | Peak near-wall temperature within **< 1.0%** of semi-analytical ODE solution |
| **Graetz Entry & 1D Stefan Solidification** | Thermal advection-conduction + frozen-layer growth rate | Bulk Nusselt number & frozen thickness within **< 1.0%** |
| **Compressible Tait Cavity Pressurization** | Tait pvT + pressure-density coupling in closed cavity | $p(t)$ & volumetric shrinkage within **< 0.1%** of exact thermodynamic integration |
| **Jeffery / Folgar-Tucker Simple Shear & Planar Elongation** | 3D fiber orientation tensor $\mathbf{A}$ & IBOF closure | Eigenvalues & components within **< 0.5%** of reference ODE integration; $\text{tr}(\mathbf{A}) = 1 \pm 10^{-10}$, positive semidefinite |
| **Kamal-Sourour Cure & Nakamura Crystallization** | Reaction/crystallization ODE + advection + exotherm | $\alpha(t), \chi(t), \Delta T_{\text{adiabatic}}$ within **< 0.5%** of reference |
| **Timoshenko Bimetallic Strip & Anisotropic Plate Bending** | Linear elastic, Prony viscoelastic stress relaxation, & Euler column nonlinear buckling | Tip deflection & critical buckling load $P_{\text{cr}}$ within **< 1.0%** of analytical solution |

### Tier 2 — Conservation, Symmetry & Convergence Verification (Nightly CI)
- **Global Mass Conservation**: $|\Delta m_{\text{cavity}} - \int \dot{m}_{\text{in}}\, dt| / m_{\text{total}} < 10^{-6}$ across Fill and Pack.
- **Global Energy Balance**: Integrated enthalpy change matches boundary heat flux + viscous/compressive/reaction sources within $< 10^{-5}$.
- **Mesh Convergence (GCI)**: Verified $\sim 2^{\text{nd}}$-order spatial convergence on smooth benchmarks and mesh-rotation invariance (axisymmetric disk radial flow circularity error $< 1\%$).
- **GPU vs. CPU Bitwise/Tolerance Parity**: Kokkos CUDA/ROCm outputs match OpenMP CPU baseline within $< 10^{-10}$ (FP64) / $< 10^{-5}$ (mixed-precision preconditioner) on all Tier 1 cases.

### Tier 3 — Experimental & Industrial Benchmarks (Release Gates)
1. **Spiral Flow & Rectangular Plate Short-Shots (ABS, PP, PC)**: Melt-front progression vs. time and injection/cavity pressure transducer curves within **±5–8%** of published experimental data.
2. **Center-Gated Disk & ASTM Tensile Bar (PA66-GF30 / PBT-GF30)**: Through-thickness shell-core-shell fiber orientation tensor $A_{xx}(z), A_{yy}(z), A_{zz}(z)$ matching published micro-CT / elliptical-section measurements within **±0.05–0.08** tensor component error.
3. **Ribbed Plate & L-Bracket Warpage Benchmarks**: Out-of-plane deflection and corner angle springback within **±5–10%** of CMM experimental scans (both unfilled and glass-fiber-filled grades).
4. **Gas-Assist Tubular/Ribbed Channel Core-Out**: Residual wall thickness ratio ($RWT$) vs. delay time and gas pressure matching published experimental cross-sections within **±8%**.
5. **Pluggable Commercial/Press Harness**: Standardized benchmark runner script allowing users with commercial Moldflow/Moldex3D exports or real cavity-transducer press logs to generate automated side-by-side accuracy scorecards.

---

## 10. Monorepo Structure & Phased Engineering Roadmap

### 10.1 Monorepo Layout & Build System
- **Build System**: CMake 3.28+ + Ninja + Kokkos (submodule/FetchContent) + `nanobind` + Catch2/GoogleTest + Pytest.
- **Apache-2.0 Dependency Audit**: Only Apache-2.0 / BSD / MIT libraries linked in core (`Kokkos`, `NVIDIA usd-brep`, `nanobind`, `nlohmann/json`, `HDF5` BSD-like, `fmt`, `spdlog`). External copyleft tools (e.g., Gmsh) are strictly optional out-of-process CLI adapters.

```text
openmold/
├── cmake/                  # Kokkos, USD BRep, MPI, nanobind toolchain configs
├── core/
│   ├── mesh/               # Hybrid 3D cell/face/node + 1D beam SoA Kokkos mesh
│   ├── linalg/             # From-scratch CSR/BSR, PCG/BiCGSTAB/FGMRES, anisotropic AMG, FMM/H-BEM
│   ├── materials/          # OPMS C++ runtime evaluators (Cross-WLF, Tait, Prony, Kamal, Nakamura)
│   ├── fvm/                # Compressible PIMPLE/SIMPLE, MULES/CLSVOF, thermal, fibers, cure, cryst
│   ├── cooling/            # 3D FVM CHT, FMM/H-Matrix BEM, 1D pipe-network coolant solver
│   ├── fem/                # Locking-free prism/tet structural FEM, viscoelasticity, nonlinear buckling
│   ├── process/            # Real-machine controller, V/P switchover, valve gates, multi-cycle loop
│   └── io/                 # Parallel HDF5/XDMF, VTU/PVTU, OpenUSD writers & checkpoints
├── cad/                    # NVIDIA USD BRep (SMLib) wrapper, healing, Booleans, NURBS compensation
├── mesher/                 # Custom Apache-2.0 BLM prism extruder + constrained Delaunay tet mesher
├── python/                 # nanobind SDK (openmold), curve-fitter (openmold-fit), .udb importer, opt/DOE
├── server/                 # Headless gRPC/WebSocket solver daemon
├── studio/                 # Tauri + TypeScript + WebGPU desktop/browser UI
├── materials_db/           # Git-backed Open Polymer Material Standard starter catalog + CI checks
└── vv/                     # Tier 1 (analytical), Tier 2 (conservation/GCI), Tier 3 (experimental) suites
```

### 10.2 Six-Phase Dependency-Ordered Execution Roadmap

```mermaid
flowchart LR
    P0["Phase 0: Foundation, Mesh SoA & GPU Linear Algebra"]
    P1["Phase 1: 3D FVM Fill + Pack + OPMS Core"]
    P2["Phase 2: USD BRep CAD + Custom BLM Mesher + 1D Beams"]
    P3["Phase 3: Dual Mold Cooling (CHT + BEM) & Multi-Cycle Loop"]
    P4["Phase 4: Fiber Orientation + Dual-Fidelity Structural Warpage"]
    P5["Phase 5: Specialty Physics (Overmolding, Thermoset, 3-Phase Gas, Cryst)"]
    P6["Phase 6: WebGPU Studio, Optimization & Reverse-Warpage CAD"]

    P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6
```

| Phase | Core Deliverables | Exit Gate (V&V Milestone) |
| :--- | :--- | :--- |
| **Phase 0: Core Foundation & Linear Algebra** | CMake+Kokkos+MPI+`nanobind` scaffold; Hybrid 3D SoA mesh & ghost-halo exchange; From-scratch CSR/BSR, PCG, BiCGSTAB, FGMRES, **anisotropic semi-coarsened AMG**; HDF5/VTU/USD writers. | GPU/CPU parity $<10^{-10}$; AMG solves 5M-cell 50:1 aspect-ratio anisotropic Poisson problem in $< 20$ iterations on single GPU. |
| **Phase 1: 3D FVM Fill + Pack + OPMS Core** | Non-isothermal compressible PIMPLE/SIMPLE, MULES compressive VOF, Cross-WLF & 2-domain Tait pvT, air-trap & weld-line tracking, machine controller (profiles, V/P switchover, valve gates), OPMS schema + `openmold-fit` + `.udb` importer. | All Tier 1 flow/thermal/packing benchmarks pass ($<0.5\text{–}1\%$); mass conservation $<10^{-6}$; spiral-flow & plate short-shot validation within $\pm 8\%$. |
| **Phase 2: CAD (`USD BRep`) + BLM Mesher + 1D Beams** | NVIDIA `usd-brep` (SMLib) integration (healing, cavity Booleans, surface tessellation); Custom Apache-2.0 BLM prism extruder + constrained Delaunay tet core; 1D beam runner elements + external mesh importers. | End-to-end CAD-to-Fill+Pack on complex ribbed thin-wall industrial part (1M–3M BLM cells) in $< 5$ min on single GPU; zero inverted elements. |
| **Phase 3: Dual Cooling Engine & Multi-Cycle Convergence** | 1D pipe-network coolant solver; 3D FVM CHT (mold + heterogeneous inserts + contact resistance); FMM/$\mathcal{H}$-matrix BEM solver; automated multi-cycle `Cool -> Fill -> Pack -> Cool` convergence loop. | BEM vs. 3D CHT agreement $< 2\%$ on homogeneous mold benchmark; steady cycle convergence within 3–5 iterations; conformal cooling insert validation. |
| **Phase 4: Fiber Orientation & Dual-Fidelity Warpage** | 3D ARD-RSC / Folgar-Tucker + IBOF fiber solver + Mori-Tanaka homogenization; Locking-free prism/tet FEM; Mode A (anisotropic linear elastic) + Mode B (generalized Maxwell/WLF viscoelastic + Total Lagrangian nonlinear buckling). | Tier 1 Jeffery/Timoshenko/Euler-buckling tests pass ($<1\%$); Tier 3 fiber-disk orientation & ribbed-plate/L-bracket warpage within $\pm 5\text{–}10\%$ of experiment. |
| **Phase 5: Specialty Physics Suite** | Multi-shot / overmolding & insert molding (CHT, remelt depth, stress inheritance); Thermoset curing (Kamal-Sourour + Castro-Macosko); 3-phase CLSVOF gas/water-assist; Semi-crystalline Nakamura + FIC kinetics. | Tier 1 cure/crystallization benchmarks pass; Tier 3 gas-assist RWT within $\pm 8\%$; 2-shot overmolded warpage & epoxy IC encapsulation demo validated. |
| **Phase 6: WebGPU Studio, Optimization & Mold Compensation** | gRPC/WS solver daemon; Tauri + TypeScript + WebGPU Studio UI; Gate advisor, runner balancer, multi-objective DOE/Bayesian SDK; iterative reverse-warpage STL + `usd-brep` NURBS compensation export. | Full interactive CAD $\to$ BLM $\to$ F+P+C+W $\to$ Reverse-Warped CAD workflow demonstrated end-to-end; public v1.0 release with full V&V scorecard. |

---

## 11. Key Architectural Risks & Mitigations

> [!WARNING]
> **Top 4 Engineering Failure Modes to Guard Against Early:**
> 1. **AMG Convergence Collapse on High-Aspect-Ratio BLM Prisms:** Thin-wall prisms ($h_\perp \ll h_\parallel$) cause standard algebraic multigrid to stall. *Mitigation:* Build anisotropic strength-of-connection and line/semi-coarsening into `openmold::linalg` in **Phase 0**, tested directly on 50:1 aspect-ratio prism meshes before writing a single FVM flow kernel.
> 2. **Pinch-Off / Inverted Elements in Custom BLM Meshing:** Ribs, bosses, and acute fillets cause colliding extruded prism fronts. *Mitigation:* Enforce medial-axis thickness capping ($\le 0.35 H$) + local layer collapse/pyramid transitions + strict Jacobian verification pass; keep decoupled external mesh importers (CGNS/VTU/Gmsh) active from Phase 0 so solver development is never blocked by mesher edge cases.
> 3. **Shear & Volumetric Locking in Thin-Wall Structural Warpage:** Standard linear prisms/tets wildly under-predict thin-wall bending warpage by 2x–5x. *Mitigation:* Mandate EAS/ANS + $\bar{\mathbf{B}}$ prism formulations and P2 / F-bar tets, validated immediately against the Timoshenko bimetallic strip and thin-plate buckling benchmarks in Phase 4.
> 4. **NVIDIA `usd-brep` Ecosystem Maturity (Released Oct 2026):** `usd-brep` (SMLib) is freshly open-sourced and evolving rapidly. *Mitigation:* Isolate all `usd-brep` API calls behind a narrow `cad::IBRepKernel` C++ interface so upstream `usd-brep` updates (or optional STEP/IGES translation bridges) never ripple into the mesher or physics core.
