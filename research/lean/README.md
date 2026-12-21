# OpenMoldLean — Lean 4 Formal Verification Suite for OpenMold

Machine-checked Lean 4 formal proofs (**ZERO `sorry`**, **ZERO custom axioms**, verified by Lean 4.37.1's kernel) certifying the core mathematical speedup, stability, conservation, coercivity, and contraction theorems powering OpenMold's 3D injection molding solvers.

## Toolchain & Verification

- **Toolchain:** `leanprover/lean4:v4.37.1` (zero external dependencies; pure Lean 4 core + `Lean.Grind.Field` / `OrderedRing`, builds from scratch in ~5 seconds)
- **Generality:** Every algebraic theorem is proved universally over any linearly ordered field `R` (covering both exact rationals $\mathbb{Q}$ and real numbers $\mathbb{R}$). Transcendental proofs use the parameterized typeclass `ExpOrderedField R` (4 textbook characterizing properties of $\exp$: `exp 0 = 1`, `exp (a + b) = exp a * exp b`, `0 < exp x`, and strict convexity `x ≠ 0 → 1 + x < exp x`) rather than global `axiom` declarations.

### Build & Kernel Audit Commands

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd /home/antigravity/openmold/research/lean

# Full library build (must pass with 0 errors, 0 warnings)
lake build

# Verify ZERO occurrences of `sorry` or `axiom`
rg -n '\b(sorry|axiom)\b' OpenMoldLean/ OpenMoldLean.lean

# Kernel axiom audit on all 45+ headline theorems (verifies zero sorryAx / zero custom axioms)
lake env lean OpenMoldLean/AxiomAudit.lean
```

---

## Verified Theorem Catalog (Theorems A–G)

| Suite | Lean Module | Key Machine-Proved Theorems | OpenMold Solver Target & Guarantee |
| :--- | :--- | :--- | :--- |
| **Foundations** | [`OpenMoldLean/Field.lean`](OpenMoldLean/Field.lean) | Ordered-field lemmas, `absVal`, exact finite summation `sumFin` (`sumFin_split`, `sumFin_ite_eq`, Fubini `sumFin_swap`), and `ExpOrderedField` | Universal ordered-field & exponential infrastructure with zero global axioms |
| **Theorem A** | [`OpenMoldLean/TheoremA_AMG.lean`](OpenMoldLean/TheoremA_AMG.lean) | `filtered_row_sum_eq`, `filtered_mul_ones_eq`, `filtered_preserves_z_matrix`, `filtered_diag_dominance_exact_surplus`, `filtered_preserves_weak_diag_dom`, `filtered_preserves_strict_diag_dom`, `filtered_energy_diff_eq_weak_laplacian`, `filtered_energy_le`, `filtered_energy_exact_on_weak_const`, `filtered_gershgorin_le_two`, `smoothed_prolongation_preserves_ones`, `galerkin_quadForm`, `galerkin_symmetric`, `galerkin_const_energy_preserved` | `core/linalg/src/amg.cpp` (`build_filtered_matrix`, `smooth_prolongation_matrix`): Exact constant-mode invariance $A_f \mathbf{1} = A \mathbf{1}$, exact M-matrix / diagonal-dominance surplus invariance, Loewner energy dominance $A_f \preceq A$, Gershgorin bound $\lambda_{\max}(D_f^{-1} A_f) \le 2$, and SPD Galerkin coarsening across 50:1–200:1 thin-wall BLM prisms |
| **Theorem B** | [`OpenMoldLean/TheoremB_VOF.lean`](OpenMoldLean/TheoremB_VOF.lean) | `skew_double_sum_zero`, `upwindFlux_skew`, `mulesLimiter_symm`, `vof_exact_mass_conservation`, `vof_low_order_dmp`, `vof_low_order_bounded`, `vof_mules_bounded` | `core/fvm/include/openmold/fvm/fill_pack_solver.hpp` (`advect_vof_mules`): Exact discrete global mass conservation $\sum_i V_i \phi_i^{\text{new}} = \sum_i V_i \phi_i$ (unconditional) + strict boundedness $\phi_i^{\text{new}} \in [0, 1]$ up to the sharp outflow CFL bound $\text{Co}_i^{\text{out}} \le 1$ (eliminating redundant sub-cycling) |
| **Theorem C** | [`OpenMoldLean/TheoremC_Prony.lean`](OpenMoldLean/TheoremC_Prony.lean) | `prony_factor_strict_ordering`, `prony_recursive_eq_volterra`, `prony_free_relaxation_energy_eq`, `prony_free_relaxation_dissipation`, `prony_multibranch_dissipation`, `prony_step_bibo_invariant`, `prony_effective_tangent_bounds` | Mode B thermoviscoelastic warpage (`ARCHITECTURE.md §3.9`): Universal strict ordering $0 < \alpha(z) < \gamma_{\text{BE}}(z) < \beta(z) < 1$, exact $O(1)$-memory recursive equivalence to cumulative Volterra sum, unconditional 2nd-law free-energy Lyapunov decay $\Psi_{n+1} = e^{-2z}\Psi_n$, BIBO stability, and strict SPD tangent $E_\infty < E_{\text{eff}} < E_\infty + \sum g_k$ |
| **Theorem D** | [`OpenMoldLean/TheoremD_KCycle.lean`](OpenMoldLean/TheoremD_KCycle.lean) | `chebyshev2_amplification_identity`, `delta2_lt_sq_one_step`, `kcycle_fixed_point`, `kcycle_step_diff`, `kcycle_step_mono`, `kcycle_level_independent_bound`, `kcycle_uniform_bound_rational`, `kcycle_concrete_kappa_two_bound` | Notay & Vassilevski (2008) K-cycle AMG upgrade for `core/linalg/src/amg.cpp`: Exact 2-step Chebyshev/CG amplification identity $\frac{1+\delta_2}{1-\delta_2} = \frac{(\kappa+1)^2}{4\kappa}$ and uniform level-independent bound $\kappa_l \le \frac{\sqrt{\bar{\kappa}}}{2-\sqrt{\bar{\kappa}}}$ for all depths $L \in \mathbb{N}$ whenever $\bar{\kappa} < 4$ |
| **Theorem E** | [`OpenMoldLean/TheoremE_Chebyshev4.lean`](OpenMoldLean/TheoremE_Chebyshev4.lean) | `cheb4_m1_sos_identity`, `cheb4_m1_minimax_bound`, `cheb4_m2_sos_identity`, `cheb4_m2_minimax_bound`, `cheb4_m3_sos_identity`, `cheb4_m3_minimax_bound`, `cheb4_m2_beats_jacobi_by_2x` | Lottes (2023) 4th-kind Chebyshev optimal smoother for `core/linalg/include/openmold/linalg/smoothers.hpp`: Exact sum-of-squares proofs of $\max_{x \in [0,1]} x p_m(x)^2 = (2m+1)^{-2}$ ($m=1,2,3$) with zero $\lambda_{\min}$ tuning ($> 2\times$ sharper than damped Jacobi at $m=2$) |
| **Theorem F** | [`OpenMoldLean/TheoremF_Anderson.lean`](OpenMoldLean/TheoremF_Anderson.lean) | `anderson_aa1_complete_square`, `anderson_aa1_pythagorean`, `anderson_aa1_global_minimizer`, `anderson_aa1_orthogonality`, `aitken_aa1_exact_one_step_affine`, `aitken_delta2_exact_one_step` | Multi-cycle Cool-Fill-Pack convergence & Cross-WLF Picard acceleration: Exact Pythagorean residual contraction $\|r_{\text{AA}}\|^2 = \|f_k\|^2 - \frac{\langle f_k, \Delta f\rangle^2}{\|\Delta f\|^2} \le \|f_k\|^2$, unique global minimality, orthogonality $\langle r_{\text{AA}}, \Delta f\rangle = 0$, and exact 1-step fixed-point recovery on affine contractions |
| **Theorem G** | [`OpenMoldLean/TheoremG_CrossWLF_RecycledAMG.lean`](OpenMoldLean/TheoremG_CrossWLF_RecycledAMG.lean) | `lagrange_identity`, `cauchy_schwarz`, `crossWLF_tangent_symmetric`, `crossWLF_tangent_coercivity`, `recycled_amg_spectral_equivalence`, `recycled_amg_condition_number_ratio`, `nakamura_unconditional_bounds`, `nakamura_monotone`, `nakamura_zero` | Analytical Cross-WLF Newton tangent SPD coercivity ($2n\eta\|v\|^2 \le \langle v, Tv\rangle \le 2\eta\|v\|^2$, $\kappa \le 1/n$), recycled-AMG spectral perturbation guard $\kappa(M^{-1} A_1) \le (c_2/c_1)\kappa(M^{-1} A_0)$, and exact Nakamura log-hazard boundedness $0 \le \chi_r(u) < 1$ |