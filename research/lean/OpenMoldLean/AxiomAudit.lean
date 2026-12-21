import OpenMoldLean.Field
import OpenMoldLean.TheoremA_AMG
import OpenMoldLean.TheoremB_VOF
import OpenMoldLean.TheoremC_Prony
import OpenMoldLean.TheoremD_KCycle
import OpenMoldLean.TheoremE_Chebyshev4
import OpenMoldLean.TheoremF_Anderson
import OpenMoldLean.TheoremG_CrossWLF_RecycledAMG

/-!
# OpenMoldLean.AxiomAudit

Kernel-level axiom audit verifying that EVERY headline theorem across Theorems A–G
depends ONLY on standard Lean 4 foundational axioms (`propext`, `Quot.sound`,
`Classical.choice`) with **ZERO `sorryAx`** and **ZERO custom axioms**.

Run `lake env lean OpenMoldLean/AxiomAudit.lean` to inspect the full kernel audit.
-/

-- Theorem A: Strength-Filtered Anisotropic AMG
#print axioms OpenMoldLean.AMG.filtered_row_sum_eq
#print axioms OpenMoldLean.AMG.filtered_mul_ones_eq
#print axioms OpenMoldLean.AMG.filtered_preserves_z_matrix
#print axioms OpenMoldLean.AMG.filtered_diag_dominance_exact_surplus
#print axioms OpenMoldLean.AMG.filtered_preserves_weak_diag_dom
#print axioms OpenMoldLean.AMG.filtered_preserves_strict_diag_dom
#print axioms OpenMoldLean.AMG.filtered_energy_diff_eq_weak_laplacian
#print axioms OpenMoldLean.AMG.filtered_energy_le
#print axioms OpenMoldLean.AMG.filtered_energy_exact_on_weak_const
#print axioms OpenMoldLean.AMG.filtered_gershgorin_le_two
#print axioms OpenMoldLean.AMG.smoothed_prolongation_preserves_ones
#print axioms OpenMoldLean.AMG.galerkin_quadForm
#print axioms OpenMoldLean.AMG.galerkin_symmetric
#print axioms OpenMoldLean.AMG.galerkin_const_energy_preserved

-- Theorem B: Flux-Limited Compressive VOF (MULES / FCT)
#print axioms OpenMoldLean.VOF.vof_exact_mass_conservation
#print axioms OpenMoldLean.VOF.vof_low_order_dmp
#print axioms OpenMoldLean.VOF.vof_low_order_bounded
#print axioms OpenMoldLean.VOF.vof_mules_bounded

-- Theorem C: Exact O(1)-Memory Exponential Prony Viscoelastic Integrator
#print axioms OpenMoldLean.Prony.prony_factor_strict_ordering
#print axioms OpenMoldLean.Prony.prony_recursive_eq_volterra
#print axioms OpenMoldLean.Prony.prony_free_relaxation_dissipation
#print axioms OpenMoldLean.Prony.prony_multibranch_dissipation
#print axioms OpenMoldLean.Prony.prony_step_bibo_invariant
#print axioms OpenMoldLean.Prony.prony_effective_tangent_bounds

-- Theorem D: Notay K-Cycle AMG Level-Independent Condition Number Bound
#print axioms OpenMoldLean.KCycle.chebyshev2_amplification_identity
#print axioms OpenMoldLean.KCycle.delta2_lt_sq_one_step
#print axioms OpenMoldLean.KCycle.kcycle_fixed_point
#print axioms OpenMoldLean.KCycle.kcycle_step_mono
#print axioms OpenMoldLean.KCycle.kcycle_level_independent_bound
#print axioms OpenMoldLean.KCycle.kcycle_uniform_bound_rational
#print axioms OpenMoldLean.KCycle.kcycle_concrete_kappa_two_bound

-- Theorem E: Lottes 4th-Kind Chebyshev Optimal Smoother Minimax Bounds
#print axioms OpenMoldLean.Chebyshev4.cheb4_m1_sos_identity
#print axioms OpenMoldLean.Chebyshev4.cheb4_m1_minimax_bound
#print axioms OpenMoldLean.Chebyshev4.cheb4_m2_sos_identity
#print axioms OpenMoldLean.Chebyshev4.cheb4_m2_minimax_bound
#print axioms OpenMoldLean.Chebyshev4.cheb4_m3_sos_identity
#print axioms OpenMoldLean.Chebyshev4.cheb4_m3_minimax_bound
#print axioms OpenMoldLean.Chebyshev4.cheb4_m2_beats_jacobi_by_2x

-- Theorem F: Anderson Acceleration AA(1) & Aitken Δ² Extrapolation
#print axioms OpenMoldLean.Anderson.anderson_aa1_complete_square
#print axioms OpenMoldLean.Anderson.anderson_aa1_pythagorean
#print axioms OpenMoldLean.Anderson.anderson_aa1_global_minimizer
#print axioms OpenMoldLean.Anderson.anderson_aa1_orthogonality
#print axioms OpenMoldLean.Anderson.aitken_aa1_exact_one_step_affine
#print axioms OpenMoldLean.Anderson.aitken_delta2_exact_one_step

-- Theorem G: Cross-WLF Analytical Tangent, Recycled AMG Guard, & Nakamura Log-Hazard
#print axioms OpenMoldLean.CrossWLFRecycled.lagrange_identity
#print axioms OpenMoldLean.CrossWLFRecycled.cauchy_schwarz
#print axioms OpenMoldLean.CrossWLFRecycled.crossWLF_tangent_symmetric
#print axioms OpenMoldLean.CrossWLFRecycled.crossWLF_tangent_coercivity
#print axioms OpenMoldLean.CrossWLFRecycled.recycled_amg_spectral_equivalence
#print axioms OpenMoldLean.CrossWLFRecycled.recycled_amg_condition_number_ratio
#print axioms OpenMoldLean.CrossWLFRecycled.nakamura_unconditional_bounds
#print axioms OpenMoldLean.CrossWLFRecycled.nakamura_monotone
#print axioms OpenMoldLean.CrossWLFRecycled.nakamura_zero
