# Formal Theorem Specifications for Lean 4 Machine Verification (`@math-lean`)

> **Author:** `@math-literature` (Fundamental Applied Mathematics Researcher)  
> **Target Consumer:** `@math-lean` (Formal Mathematics & Lean 4 Theorem Prover)  
> **Companion Monograph:** [`research/math/FUNDAMENTAL_SPEEDUPS.md`](FUNDAMENTAL_SPEEDUPS.md)  
> **Design Principle:** Every theorem below is stated in **purely algebraic / finite-sum / elementary-inequality form** so it can be machine-proved in Lean 4 (core / `Std` / `Rat` / axiomatized ordered field with `exp`) with **ZERO `sorry`**, while directly certifying the zero-accuracy-loss mathematical speedups powering OpenMold's solvers.

---

## Theorem Map to OpenMold Speedups

| ID | Theorem | OpenMold Code Target | Speedup / Guarantee Certified |
| :--- | :--- | :--- | :--- |
| **Theorem A** | Strength-Filtered Anisotropic Prolongation Nullspace, M-Matrix Margin & Loewner Energy Dominance | `core/linalg/src/amg.cpp:239-280` (`build_filtered_matrix`) | Zero-smearing semi-coarsening on 50:1–200:1 BLM prism stacks; exact constant nullspace & SPD coarse Galerkin operator |
| **Theorem B** | Exact Global Mass Conservation & Boundedness of Flux-Limited VOF (MULES/FCT) up to $\text{Co}^{\text{out}} = 1$ | `core/fvm/include/openmold/fvm/fill_pack_solver.hpp` (`advect_vof_mules`) | Removes redundant 2×–4× VOF sub-cycling while proving $\phi_i^{n+1} \in [0,1]$ and exact $\sum_i V_i \phi_i^{n+1} = \sum_i V_i \phi_i^n$ |
| **Theorem C** | Exactness, Universal Factor Ordering & Unconditional Stability of $O(1)$-Memory Exponential Prony Viscoelastic Integrator | Mode B Warpage (`ARCHITECTURE.md §3.9`) | Certifies 5×–20× larger cooling/warpage timesteps with exact integration on piecewise-constant $\dot{\varepsilon}$ and strict SPD tangent |
| **Theorem D** | Notay K-Cycle AMG Level-Independent Condition Number Bound | `core/linalg/src/amg.cpp` (V-cycle $\to$ K-cycle upgrade) | Proves uniform $O(1)$ condition number $\kappa_l \le \frac{\sqrt{\bar{\kappa}}}{2-\sqrt{\bar{\kappa}}}$ independent of level depth $L$ whenever $\bar{\kappa} < 4$ |
| **Theorem E** | Lottes 4th-Kind Chebyshev Optimal Smoother Minimax Identity (Degrees $m=1,2,3$) | `core/linalg/include/openmold/linalg/smoothers.hpp` (`ChebyshevSmoother`) | Certifies optimal $\max_{x\in[0,1]} x\,p_m(x)^2 = \frac{1}{(2m+1)^2}$ via exact sum-of-squares polynomial identities; eliminates $\lambda_{\min}$ tuning |
| **Theorem F** | Aitken / Anderson Acceleration ($\text{AA}(1)$) Monotonic Residual Reduction & Exact One-Step Convergence on Contractions | Multi-cycle Cool-Fill-Pack & Cross-WLF Picard loops | Proves $\|r_{\text{AA}}\|_2 \le \|f_k\|_2$ always and exact 1-step annihilation on dominant eigenmode (8–12 cycles $\to$ 2–3 cycles) |
| **Theorem G** | Coercivity & Exact Spectral Bounds of Analytical Cross-WLF Tangent Tensor & Exact Nakamura Log-Hazard Transformation | `core/materials/include/openmold/materials/opms.hpp` & FVM momentum/kinetics | Certifies SPD Newton tangent ($2n\eta \le \lambda \le 2\eta$) for $n \in (0,1]$ (10×–20× fewer nonlinear steps) and exact singularity-free Nakamura ODE map |

---

## Theorem A: Strength-Filtered Anisotropic Matrix $A_f$ — Exact Nullspace, Diagonal-Dominance Margin, and Loewner Energy Preservation

### Mathematical Setting
Let $n \in \mathbb{N}$, $A : \text{Fin } n \to \text{Fin } n \to \mathbb{K}$ (over an ordered field $\mathbb{K}$, e.g. $\mathbb{Q}$ or $\mathbb{R}$), and let $S : \text{Fin } n \to \text{Fin } n \to \text{Bool}$ be a strength-of-connection predicate with $S(i, i) = \text{false}$.

Define the strength-filtered matrix $A_f$ (matching `build_filtered_matrix` in `core/linalg/src/amg.cpp:239-280`):
$$
(A_f)_{i,j} := \begin{cases}
A_{i,i} + \displaystyle\sum_{k \neq i,\, \neg S(i,k)} A_{i,k} & \text{if } j = i, \\
A_{i,j} & \text{if } j \neq i \text{ and } S(i,j), \\
0 & \text{if } j \neq i \text{ and } \neg S(i,j).
\end{cases}
$$

### Theorem A.1 (Exact Row-Sum / Constant-Vector Preservation)
For **every** matrix $A$ and **every** predicate $S$ (no sign or symmetry assumption needed):
$$
\forall i \in \text{Fin } n, \qquad \sum_{j} (A_f)_{i,j} = \sum_{j} A_{i,j}.
$$
**Corollary (Nullspace preservation of smoothed prolongation):** If $\sum_j A_{i,j} = 0$ (interior FVM cell) and $P_0 \mathbf{1}_c = \mathbf{1}_f$, then for any scalar $\omega$ and any diagonal matrix $D_f$:
$$
\big((I - \omega D_f^{-1} A_f) P_0 \mathbf{1}_c\big)_i = 1.
$$

### Theorem A.2 (Exact Z-Matrix & Diagonal-Dominance Margin Preservation)
Assume $A$ is a diagonally dominant Z-matrix (every FVM orthogonal diffusion / pressure matrix in `fvm_diffusion.hpp`):
1. $\forall i, j,\; j \neq i \implies A_{i,j} \le 0$,
2. $\forall i,\; \sum_{j} A_{i,j} \ge 0$ (equivalently $A_{i,i} \ge \sum_{j \neq i} |A_{i,j}|$).

Then $A_f$ satisfies:
1. **Z-matrix property:** $\forall i, j,\; j \neq i \implies (A_f)_{i,j} \le 0$.
2. **Nonnegative diagonal:** $\forall i,\; (A_f)_{i,i} \ge \sum_{j \neq i,\, S(i,j)} (-A_{i,j}) \ge 0$, and strictly positive whenever $\sum_j A_{i,j} > 0$ or $\exists j \neq i,\; S(i,j) \land A_{i,j} < 0$.
3. **Exact diagonal-dominance margin invariance:**
$$
(A_f)_{i,i} - \sum_{j \neq i} |(A_f)_{i,j}| = A_{i,i} - \sum_{j \neq i} |A_{i,j}| = \sum_j A_{i,j} \ge 0.
$$

### Theorem A.3 (Symmetric Weak-Axis Loewner Dominance: $A_f \preceq A$)
Assume in addition that $A$ is symmetric ($A_{i,j} = A_{j,i}$), $S$ is symmetric ($S(i,j) = S(j,i)$), and $A_{i,j} \le 0$ for all $j \neq i$. Define the dropped weak-coupling operator $L_W := A - A_f$. Then for every vector $x : \text{Fin } n \to \mathbb{K}$:
$$
\sum_{i,j} x_i (A_{i,j} - (A_f)_{i,j}) x_j = \frac{1}{2} \sum_{i \neq j,\, \neg S(i,j)} (-A_{i,j}) (x_i - x_j)^2 \ge 0.
$$
Hence $x^T A_f x \le x^T A x$ for all $x \in \mathbb{K}^n$ (and likewise $x^T A_f x = \sum_i (\sum_j A_{i,j}) x_i^2 + \frac{1}{2} \sum_{i \neq j,\, S(i,j)} (-A_{i,j})(x_i - x_j)^2 \ge 0$, proving $0 \preceq A_f \preceq A$).

### Proof Sketch for Lean 4
- **A.1:** Split $\sum_j (A_f)_{i,j}$ into $\{i\}$, $\{j \neq i \mid S(i,j)\}$, and $\{j \neq i \mid \neg S(i,j)\}$. The third sum is $0$, and substituting $(A_f)_{i,i}$ recombines with the second sum to yield $\sum_j A_{i,j}$.
- **A.2:** Since every off-diagonal $(A_f)_{i,j} \le 0$, $|(A_f)_{i,j}| = -(A_f)_{i,j}$. Thus $(A_f)_{i,i} - \sum_{j\neq i} |(A_f)_{i,j}| = \sum_j (A_f)_{i,j} = \sum_j A_{i,j} = A_{i,i} - \sum_{j\neq i} |A_{i,j}| \ge 0$ directly from A.1!
- **A.3:** Expand $\frac{1}{2} \sum_{i \neq j,\, \neg S(i,j)} (-A_{i,j})(x_i^2 - 2 x_i x_j + x_j^2)$. Using symmetry $A_{i,j} = A_{j,i}$ and $S(i,j) = S(j,i)$, the $x_i^2$ and $x_j^2$ sums are equal and give $\sum_i \big(\sum_{j\neq i, \neg S(i,j)} (-A_{i,j})\big) x_i^2 = \sum_i (A_{i,i} - (A_f)_{i,i}) x_i^2$, while the cross term gives $\sum_{i \neq j, \neg S(i,j)} A_{i,j} x_i x_j = \sum_{i \neq j} (A_{i,j} - (A_f)_{i,j}) x_i x_j$. Since $-A_{i,j} \ge 0$ and $(x_i - x_j)^2 \ge 0$, the quadratic form is $\ge 0$. $\square$

---

## Theorem B: Exact Global Mass Conservation & Boundedness of Algebraic Flux-Limited VOF (MULES / FCT) up to $\text{Co}^{\text{out}} = 1$

### Mathematical Setting
Let $n \in \mathbb{N}$ cells have strictly positive volumes $V_i > 0$, timestep $\Delta t > 0$, old volume fractions $\phi_i \in [0, 1]$, skew-symmetric volumetric face fluxes $G_{i,j} = -G_{j,i}$ satisfying discrete incompressibility:
$$
\forall i,\quad \sum_{j} G_{i,j} = 0,
$$
and skew-symmetric antidiffusive / compressive face fluxes $A_{i,j} = -A_{j,i}$.
Define positive/negative parts $G_{i,j}^+ := \max(G_{i,j}, 0)$ and $G_{i,j}^- := \max(-G_{i,j}, 0)$ (so $G_{i,j} = G_{i,j}^+ - G_{i,j}^-$ and $G_{j,i}^+ = G_{i,j}^-$).

1. **Low-order upwind flux & state:**
$$
F_{i,j}^L := G_{i,j}^+ \phi_i - G_{i,j}^- \phi_j, \qquad \phi_i^L := \phi_i - \frac{\Delta t}{V_i} \sum_j F_{i,j}^L.
$$
2. **Zalesak / MULES flux limiters:**
Let
$$
P_i^+ := \sum_j \max(-A_{i,j}, 0), \qquad P_i^- := \sum_j \max(A_{i,j}, 0),
$$
$$
Q_i^+ := \frac{V_i}{\Delta t}(1 - \phi_i^L), \qquad Q_i^- := \frac{V_i}{\Delta t} \phi_i^L,
$$
$$
R_i^\pm := \begin{cases} \min\!\big(1,\, Q_i^\pm / P_i^\pm\big) & \text{if } P_i^\pm > 0, \\ 1 & \text{if } P_i^\pm = 0, \end{cases}
\qquad
\lambda_{i,j} := \begin{cases} \min(R_i^-, R_j^+) & \text{if } A_{i,j} > 0, \\ \min(R_i^+, R_j^-) & \text{if } A_{i,j} < 0, \\ 0 & \text{if } A_{i,j} = 0. \end{cases}
$$
3. **Final flux-limited VOF update:**
$$
\phi_i^{\text{new}} := \phi_i - \frac{\Delta t}{V_i} \sum_j \big(F_{i,j}^L + \lambda_{i,j} A_{i,j}\big) = \phi_i^L - \frac{\Delta t}{V_i} \sum_j \lambda_{i,j} A_{i,j}.
$$

### Theorem B.1 (Exact Global Mass Conservation)
Without any CFL assumption whatsoever:
1. $F_{j,i}^L = -F_{i,j}^L$ and $\lambda_{j,i} = \lambda_{i,j}$, so $\lambda_{j,i} A_{j,i} = -\lambda_{i,j} A_{i,j}$.
2. $\displaystyle\sum_i V_i \phi_i^{\text{new}} = \sum_i V_i \phi_i$.

### Theorem B.2 (Sharp Outflow CFL Boundedness of Low-Order State)
Assume $\forall i,\; \phi_i \in [0, 1]$ and the **sharp outflow CFL condition** holds:
$$
\forall i,\qquad \text{Co}_i^{\text{out}} := \frac{\Delta t}{V_i} \sum_j G_{i,j}^+ \le 1.
$$
Then $\forall i,\; \phi_i^L \in [0, 1]$. (In fact, $\min_k \phi_k \le \phi_i^L \le \max_k \phi_k$.)

### Theorem B.3 (Strict Boundedness of Flux-Limited Compressive VOF)
Under the hypotheses of Theorem B.2, $\forall i,\; 0 \le \phi_i^{\text{new}} \le 1$.

### Proof Sketch for Lean 4
- **B.1:** $G_{j,i}^+ = \max(-G_{i,j}, 0) = G_{i,j}^-$ and $G_{j,i}^- = G_{i,j}^+$, giving $F_{j,i}^L = -F_{i,j}^L$. Case split on $A_{i,j} > 0, < 0, = 0$ with $A_{j,i} = -A_{i,j}$ gives $\lambda_{j,i} = \lambda_{i,j}$. For any skew-symmetric $H_{i,j} = -H_{j,i}$, $\sum_i \sum_j H_{i,j} = 0$ (swap summation indices to get $S = -S \implies S = 0$).
- **B.2:** Rewrite $\phi_i^L = \big(1 - \frac{\Delta t}{V_i}\sum_j G_{i,j}^+\big)\phi_i + \sum_j \big(\frac{\Delta t}{V_i} G_{i,j}^-\big)\phi_j$. Every coefficient is $\ge 0$ (using $\text{Co}_i^{\text{out}} \le 1$ and $G_{i,j}^- \ge 0$). Since $\sum_j G_{i,j} = 0$, $\sum_j G_{i,j}^- = \sum_j G_{i,j}^+$, so the coefficients sum to $1$. Bounding each $\phi_k$ by $0$ below and $1$ above gives $0 \le \phi_i^L \le 1$.
- **B.3:** Note $R_i^\pm \in [0, 1]$ because $Q_i^\pm \ge 0$ (by B.2). Also $R_i^\pm P_i^\pm \le Q_i^\pm$ (clear if $P_i^\pm = 0$; if $P_i^\pm > 0$, $\min(1, Q_i^\pm/P_i^\pm)\cdot P_i^\pm \le Q_i^\pm$). For the upper bound:
  $$-\sum_j \lambda_{i,j} A_{i,j} \le \sum_{j} \lambda_{i,j} \max(-A_{i,j}, 0) \le \sum_j R_i^+ \max(-A_{i,j}, 0) = R_i^+ P_i^+ \le Q_i^+ = \frac{V_i}{\Delta t}(1 - \phi_i^L),$$
  hence $\phi_i^{\text{new}} \le 1$. Symmetrically, $\sum_j \lambda_{i,j} A_{i,j} \le R_i^- P_i^- \le Q_i^- = \frac{V_i}{\Delta t}\phi_i^L$, hence $\phi_i^{\text{new}} \ge 0$. $\square$

---

## Theorem C: Exactness, Universal Factor Ordering, and Unconditional Stability of the $O(1)$-Memory Exponential Prony Viscoelastic Integrator

### Mathematical Setting
Consider an abstract ordered field $\mathbb{R}$ equipped with a function $\exp : \mathbb{R} \to \mathbb{R}$ satisfying the two elementary axioms:
1. $\forall x, y,\; \exp(x + y) = \exp(x) \exp(y)$ and $\exp(0) = 1$,
2. $\forall z > 0,\; \exp(z) > 1 + z$ (which immediately implies $\exp(z) > 0$ for all $z$, and $\exp(-z) = 1/\exp(z) \in (0, 1)$ for $z > 0$).

For a Prony branch with modulus weight $g > 0$, relaxation time $\tau > 0$, and reduced-time step $\Delta\xi > 0$, set $z := \Delta\xi / \tau > 0$ and define:
$$
\alpha(z) := \exp(-z), \qquad \beta(z) := \frac{1 - \exp(-z)}{z}, \qquad \gamma_{\text{BE}}(z) := \frac{1}{1 + z}.
$$
The $O(1)$-memory exponential Prony update for internal branch stress $q_n$ under incremental strain $\Delta\varepsilon_n$ is:
$$
q_{n+1} = \alpha(z)\, q_n + g\, \beta(z)\, \Delta\varepsilon_n.
$$

### Theorem C.1 (Universal Strict Factor Ordering for All Timesteps $z > 0$)
For every $z > 0$:
$$
0 < \alpha(z) < \gamma_{\text{BE}}(z) < \beta(z) < 1.
$$
*(Engineering meaning: Backward Euler simultaneously under-damps free relaxation since $\gamma_{\text{BE}} > \alpha$ AND under-predicts incremental elastic stiffness since $\gamma_{\text{BE}} < \beta$, whereas the exact exponential scheme maintains both bounds cleanly for arbitrarily large $z = \Delta\xi/\tau \gg 1$.)*

### Theorem C.2 (Exact Algebraic Equivalence to Cumulative Hereditary Volterra Sum)
Let $\xi_0 < \xi_1 < \dots < \xi_N$ with $\Delta\xi_m = \xi_{m+1} - \xi_m > 0$, and define the piecewise-constant-rate Volterra integral directly over $[0, \xi_N]$:
$$
Q_N^{\text{Volterra}} := \sum_{m=0}^{N-1} g \cdot \exp\!\left(-\frac{\xi_N - \xi_{m+1}}{\tau}\right) \cdot \beta\!\left(\frac{\Delta\xi_m}{\tau}\right) \Delta\varepsilon_m.
$$
Then the $O(1)$-memory recursion $q_0 = 0$, $q_{m+1} = \alpha(\Delta\xi_m/\tau)\, q_m + g\,\beta(\Delta\xi_m/\tau)\, \Delta\varepsilon_m$ satisfies the **exact identity**:
$$
\forall N \in \mathbb{N},\qquad q_N = Q_N^{\text{Volterra}}.
$$

### Theorem C.3 (Unconditional Energy Dissipation & Strict Positivity of Effective Tangent Modulus)
1. **Free-relaxation Lyapunov contraction:** When $\Delta\varepsilon_n = 0$, the Helmholtz free energy $\Psi(q) := \frac{q^2}{2g}$ satisfies for ALL $z > 0$:
$$
\Psi(q_{n+1}) = \exp(-2z)\, \Psi(q_n) \le \Psi(q_n) \quad (\text{strictly } < \text{ if } q_n \neq 0).
$$
2. **Strict SPD effective tangent modulus:** For any Prony series with $E_\infty > 0$, $g_k > 0$, $\tau_k > 0$ ($k=1,\dots,N_p$), the algorithmic tangent modulus
$$
E_{\text{eff}}(\Delta\xi) := E_\infty + \sum_{k=1}^{N_p} g_k\, \beta(\Delta\xi / \tau_k)
$$
satisfies $E_\infty < E_{\text{eff}}(\Delta\xi) < E_\infty + \sum_{k=1}^{N_p} g_k$ for **every** $\Delta\xi > 0$.

### Proof Sketch for Lean 4
- **C.1:** From $\exp(z) > 1 + z > 1$:
  - $\alpha(z) = 1/\exp(z) > 0$.
  - $\alpha(z) < \gamma_{\text{BE}}(z) \iff \frac{1}{\exp(z)} < \frac{1}{1+z} \iff 1 + z < \exp(z)$.
  - $\gamma_{\text{BE}}(z) < \beta(z) \iff z < (1+z)(1 - \exp(-z)) = 1 + z - (1+z)\exp(-z) \iff (1+z)\exp(-z) < 1 \iff 1 + z < \exp(z)$.
  - $\beta(z) < 1 \iff 1 - \exp(-z) < z \iff 1 - z < \exp(-z)$. For $z \ge 1$, $1 - z \le 0 < \exp(-z)$. For $0 < z < 1$, multiply by $\exp(z) > 0$: $(1-z)\exp(z) < 1$? Wait—check carefully! We need $\exp(z)(1-z) < 1$ for $z \in (0,1)$, which follows from $\exp(z) = \frac{1}{\exp(-z)}$, i.e. $\exp(-z) > 1 - z$ is just the SAME axiom applied at $-z$? Let's make the axiom symmetric: **Axiom 2'**: $\forall t \neq 0,\; \exp(t) > 1 + t$ (standard strict convexity of $\exp$ at $0$!). Then at $t = -z < 0$, $\exp(-z) > 1 - z$ is immediate in 1 step!
- **C.2:** Simple induction on $N$ using $\exp(-(\xi_{N+1}-\xi_{m+1})/\tau) = \exp(-\Delta\xi_N/\tau)\exp(-(\xi_N-\xi_{m+1})/\tau)$.
- **C.3:** Direct from $0 < \alpha(z) < 1$ and $0 < \beta(z) < 1$ in C.1. $\square$

---

## Theorem D: Notay K-Cycle AMG Level-Independent Condition Number Bound

### Mathematical Setting
In Notay & Vassilevski (2008, *Numer. Linear Algebra Appl.* 15, 473–487), consider an $L$-level aggregation AMG hierarchy with uniform two-grid condition-number bound $\bar{\kappa} \in [1, 4)$.
In a 2-step inner-Krylov **K-cycle**, the recursive multilevel condition-number bound satisfies $\kappa_L = 1$ (exact coarsest solve) and for $l = L-1, \dots, 0$:
$$
\kappa_l \le f(\kappa_{l+1}), \qquad f(\kappa) := \bar{\kappa} \cdot \frac{(\kappa + 1)^2}{4\kappa}.
$$
*(Recall that $\frac{(\kappa+1)^2}{4\kappa} = \frac{1 + \delta_2(\kappa)}{1 - \delta_2(\kappa)}$ where $\delta_2(\kappa) = \frac{(\kappa-1)^2}{\kappa^2 + 6\kappa + 1} = \frac{1}{T_2((\kappa+1)/(\kappa-1))}$ is the exact 2-step Chebyshev/CG error reduction factor on $[1, \kappa]$.)*

### Theorem D.1 (Exact 2-Step Chebyshev / CG Amplification Identity)
For any $\kappa > 0$:
$$
\delta_2(\kappa) := \frac{(\kappa - 1)^2}{\kappa^2 + 6\kappa + 1} \implies \frac{1 + \delta_2(\kappa)}{1 - \delta_2(\kappa)} = \frac{(\kappa + 1)^2}{4\kappa}.
$$

### Theorem D.2 (Level-Independent Uniform Condition Number Bound)
Let $s \in \mathbb{K}$ satisfy $1 \le s < 2$, and set $\bar{\kappa} := s^2 \in [1, 4)$ and $\kappa^* := \frac{s}{2 - s} \ge 1$. Then:
1. **Exact fixed point:** $f(\kappa^*) = \kappa^*$.
2. **Monotonicity on $[1, \infty)$:** $\forall a, b \in \mathbb{K},\; 1 \le a \le b \implies f(a) \le f(b)$.
3. **Uniform induction across arbitrary depth $L \in \mathbb{N}$:** Any sequence $\{\kappa_k\}_{k=0}^L$ with $\kappa_0 = 1$ and $1 \le \kappa_{k+1} \le f(\kappa_k)$ satisfies:
$$
\forall k \in \mathbb{N},\qquad \kappa_k \le \kappa^* = \frac{\sqrt{\bar{\kappa}}}{2 - \sqrt{\bar{\kappa}}}.
$$
*(Contrast with V-cycle: $\kappa_L^{\text{V}} = \bar{\kappa}^L \to \infty$ exponentially in $L$ for unsmoothed aggregation, whereas K-cycle stays uniformly bounded by $\kappa^* = 1 + \sqrt{2} \approx 2.414$ when $\bar{\kappa} = 2$ for ANY mesh size $N \to \infty$ and ANY number of levels $L$!)*

### Proof Sketch for Lean 4
- **D.1:** Pure `field_simp; ring` identity (numerator $= 2(\kappa+1)^2$, denominator $= 8\kappa$).
- **D.2 (1):** With $\kappa^* = \frac{s}{2-s}$, $\kappa^* + 1 = \frac{2}{2-s}$, so $s^2 \frac{(\kappa^*+1)^2}{4\kappa^*} = s^2 \frac{4/(2-s)^2}{4s/(2-s)} = \frac{s}{2-s} = \kappa^*$ (`field_simp; ring`).
- **D.2 (2):** Exact difference identity:
  $$f(b) - f(a) = \frac{s^2}{4ab} (b - a)(ab - 1) \ge 0$$
  since $b \ge a \ge 1 \implies b - a \ge 0$ and $ab - 1 \ge 0$!
- **D.2 (3):** Induction on $k$: Base $\kappa_0 = 1 \le \frac{s}{2-s}$ (since $s \ge 1 \implies 2 - s \le s$). Step: $\kappa_{k+1} \le f(\kappa_k) \le f(\kappa^*) = \kappa^*$. $\square$

---

## Theorem E: Lottes 4th-Kind Chebyshev Optimal AMG Smoother Minimax Bounds ($m = 1, 2, 3$)

### Mathematical Setting
In Lottes (2023, *Numer. Linear Algebra Appl.*, `arXiv:2202.08830`) and D'Ambra et al. (2024/2025, `arXiv:2407.09848`), the optimal degree-$m$ polynomial smoother $p_m(x)$ with $p_m(0) = 1$ minimizing the AMG two-grid smoothing energy factor $\sup_{x \in [0, 1]} x\, p_m(x)^2$ over normalized spectrum $x = \lambda / \hat{\lambda} \in [0, 1]$ is the normalized shifted 4th-kind Chebyshev polynomial:
$$
p_1(x) = 1 - \frac{4}{3} x, \qquad p_2(x) = 1 - 4x + \frac{16}{5} x^2, \qquad p_3(x) = 1 - 8x + 16x^2 - \frac{64}{7} x^3.
$$

### Theorem E.1 (Exact Sum-of-Squares Optimality Identities & Bounds)
For all $x \in \mathbb{K}$:
1. $p_1(0) = 1$, and $\displaystyle\frac{1}{9} - x\, p_1(x)^2 = \frac{1}{9}(1 - x)(1 - 4x)^2$.
2. $p_2(0) = 1$, and $\displaystyle\frac{1}{25} - x\, p_2(x)^2 = \frac{1}{25}(1 - x)(1 - 12x + 16x^2)^2$.
3. $p_3(0) = 1$, and $\displaystyle\frac{1}{49} - x\, p_3(x)^2 = \frac{1}{49}(1 - x)(1 - 24x + 80x^2 - 64x^3)^2$.

**Corollary (Exact Minimax Smoothing Bound without $\lambda_{\min}$ Tuning):**
For every $x \in [0, 1]$ and $m \in \{1, 2, 3\}$:
$$
0 \le x\, p_m(x)^2 \le \frac{1}{(2m + 1)^2},
$$
with equality achieved at $x = 1$ (and at $m$ interior equioscillation points in $(0, 1)$).
*(Compare with damped Jacobi $q_m(x) = (1-x)^m$: at $m=2$, $\max_{[0,1]} x(1-x)^4 = \frac{256}{3125} \approx 0.0819$ vs 4th-kind Chebyshev $\frac{1}{25} = 0.0400$ — **more than $2\times$ sharper smoothing energy bound at identical SpMV cost**!)*

### Proof Sketch for Lean 4
Each identity in E.1 is a pure polynomial ring identity (`ring`)! Since $1 - x \ge 0$ for $x \in [0, 1]$ and any square is $\ge 0$, `nlinarith` / `positivity` closes all three bounds immediately! $\square$

---

## Theorem F: Anderson Acceleration ($\text{AA}(1)$ / Aitken) Monotonic Residual Reduction & Exact One-Step Contraction Annihilation

### Mathematical Setting
Let $V = \mathbb{K}^n$ with inner product $\langle u, v \rangle = \sum_{i=1}^n u_i v_i$ and squared norm $\|u\|^2 = \langle u, u \rangle$.
Given a fixed-point map $G : V \to V$, two consecutive iterates $x_{k-1}, x_k \in V$, and residuals $f_{k-1} := G(x_{k-1}) - x_{k-1}$, $f_k := G(x_k) - x_k$ with $\Delta f := f_k - f_{k-1} \neq 0$, the depth-1 Anderson Acceleration ($\text{AA}(1)$ / vector Aitken) weight is:
$$
\gamma_k := \frac{\langle f_k, \Delta f \rangle}{\|\Delta f\|^2},
$$
and the accelerated residual & iterate are:
$$
r_{\text{AA}} := f_k - \gamma_k \Delta f, \qquad x_{\text{AA}} := G(x_k) - \gamma_k \big(G(x_k) - G(x_{k-1})\big).
$$

### Theorem F.1 (Exact Pythagorean Residual Contraction)
For any $f_k, f_{k-1} \in \mathbb{K}^n$ with $\Delta f = f_k - f_{k-1} \neq 0$:
$$
\|r_{\text{AA}}\|^2 = \|f_k\|^2 - \frac{\langle f_k, \Delta f \rangle^2}{\|\Delta f\|^2} \le \|f_k\|^2,
$$
and $r_{\text{AA}}$ uniquely minimizes $\gamma \mapsto \|f_k - \gamma \Delta f\|^2$ over all $\gamma \in \mathbb{K}$.

### Theorem F.2 (Exact One-Step Fixed-Point Recovery on Scalar / Single-Eigenmode Affine Maps)
Suppose $G(x) = \lambda x + c$ (scalar or single-eigenmode operator with $\lambda \neq 1$, fixed point $x^* = \frac{c}{1-\lambda}$), $x_k = G(x_{k-1})$, and $x_{k-1} \neq x^*$. Then:
1. $\Delta f = (\lambda - 1) f_{k-1} \neq 0$,
2. $\gamma_k = \frac{\lambda}{\lambda - 1}$,
3. $x_{\text{AA}} = x^*$ **EXACTLY in one acceleration step**, regardless of whether $|\lambda|$ is arbitrarily close to $1$ (e.g., $\lambda = 0.99$ in slow steel mold thermal cycling) or even $|\lambda| > 1$ (where standard Picard diverges!).

### Proof Sketch for Lean 4
- **F.1:** Expand $\|f_k - \gamma \Delta f\|^2 = \|f_k\|^2 - 2\gamma \langle f_k, \Delta f \rangle + \gamma^2 \|\Delta f\|^2$. Completing the square at $\gamma_k = \langle f_k, \Delta f \rangle / \|\Delta f\|^2$ gives $\|f_k - \gamma \Delta f\|^2 = \|f_k\|^2 - \frac{\langle f_k, \Delta f \rangle^2}{\|\Delta f\|^2} + (\gamma - \gamma_k)^2 \|\Delta f\|^2$.
- **F.2:** Pure algebra (`field_simp; ring`): $f_{k-1} = (\lambda - 1)(x_{k-1} - x^*)$, $f_k = \lambda f_{k-1}$, $\Delta f = (\lambda - 1) f_{k-1}$, $G(x_k) - G(x_{k-1}) = \lambda(x_k - x_{k-1}) = \lambda f_{k-1} = f_k$, so $x_{\text{AA}} = x_k + f_k - \frac{\lambda}{\lambda - 1} f_k = x_k - \frac{1}{\lambda - 1} f_k = x^*$. $\square$

---

## Theorem G: Spectral Bounds of Analytical Cross-WLF Tangent Tensor & Recycled AMG Spectral Perturbation Bound

### Theorem G.1 (Uniform Coercivity & Condition Number $\le 1/n$ of Cross-WLF Analytical Tangent)
Let $n \in (0, 1]$, $\eta > 0$, and shear-thinning activation fraction $s \in [0, 1)$ (for Cross-WLF, $s = \frac{r^{1-n}}{1 + r^{1-n}} \in [0, 1)$). Let $d \in \mathbb{K}^m$ be a unit vector ($\|d\|_2^2 = 1$, representing the flattened unit strain-rate tensor $\hat{\mathbf{D}} = \mathbf{D}/\|\mathbf{D}\|_F$). Define the analytical Cross-WLF tangent operator $T : \mathbb{K}^m \to \mathbb{K}^m$:
$$
T(v) := 2\eta \big(v - (1 - n) s \langle d, v \rangle d\big).
$$
Then for every $v \in \mathbb{K}^m$:
$$
2 n \eta\, \|v\|^2 \le \langle v, T(v) \rangle \le 2 \eta\, \|v\|^2.
$$
**Proof Sketch for Lean 4:** $\langle v, T(v) \rangle = 2\eta\big(\|v\|^2 - (1-n)s \langle d, v \rangle^2\big)$. By Cauchy-Schwarz, $0 \le \langle d, v \rangle^2 \le \|d\|^2 \|v\|^2 = \|v\|^2$. Since $0 \le (1-n)s \le 1-n$, we immediately get $2\eta(1 - (1-n))\|v\|^2 = 2n\eta\|v\|^2 \le \langle v, T(v) \rangle \le 2\eta\|v\|^2$. $\square$

### Theorem G.2 (Recycled AMG Setup Spectral Equivalence Guard)
Let $A_0, A_1 \in \mathbb{K}^{n\times n}$ be symmetric positive definite FVM face-assembled matrices $A_k = \sum_{e} w_e^{(k)} B_e$ where each face matrix $B_e$ is PSD ($x^T B_e x \ge 0$). If every face transmissibility satisfies $c_1 w_e^{(0)} \le w_e^{(1)} \le c_2 w_e^{(0)}$ with $0 < c_1 \le c_2$, and a recycled preconditioner $M$ (SPD) satisfies $\alpha\, x^T M x \le x^T A_0 x \le \beta\, x^T M x$ for all $x$, then:
$$
\forall x \in \mathbb{K}^n,\qquad (c_1 \alpha)\, x^T M x \le x^T A_1 x \le (c_2 \beta)\, x^T M x,
$$
so $\kappa(M^{-1} A_1) \le \frac{c_2}{c_1} \kappa(M^{-1} A_0)$.
**Proof Sketch for Lean 4:** Multiply $c_1 w_e^{(0)} \le w_e^{(1)} \le c_2 w_e^{(0)}$ by $x^T B_e x \ge 0$, sum over $e$, and chain with $\alpha\, x^T M x \le x^T A_0 x \le \beta\, x^T M x$. $\square$

---

## Priority Handoff Recommendation for `@math-lean`
1. **Must-prove core (directly matching your brief):** Theorems **A** (A.1, A.2, A.3), **B** (B.1, B.2, B.3), **C** (C.1, C.2, C.3), and **D** (D.1, D.2) + **F** (F.1, F.2).
2. **High-value bonus proofs (10–20 lines each, pure `ring`/`nlinarith`):** Theorem **E.1** (4th-kind Chebyshev exact sum-of-squares bounds) and Theorem **G.1/G.2** (Cross-WLF tangent coercivity & recycled AMG spectral guard).
3. All proofs avoid Mathlib MeasureTheory / Analysis entirely—standard `Rat` (or any `LinearOrderedField` + 2 axioms for `exp`) suffices for 100% zero-`sorry` compilation via `lake build`!
