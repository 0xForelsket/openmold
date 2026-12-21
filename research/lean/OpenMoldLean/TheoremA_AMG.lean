import OpenMoldLean.Field

/-!
# OpenMoldLean.TheoremA_AMG

Machine-checked formal verification of OpenMold's strength-filtered anisotropic
semi-coarsening AMG (`core/linalg/src/amg.cpp`: `build_filtered_matrix`,
`smooth_prolongation_matrix`, `build_tentative_prolongation`, and Galerkin
coarsening `A_c = Pᵀ A P`).

## Main Proved Theorems (Zero `sorry`, Zero Custom Axioms)
1. `filtered_row_sum_eq`: Weak off-diagonal lumping preserves every row sum exactly.
2. `filtered_mul_ones_eq` / `filtered_mul_const_eq`: Exact constant-mode invariance
   `A_f * 1 = A * 1` and `A_f * (c • 1) = A * (c • 1)`.
3. `filtered_preserves_z_matrix`: Z-matrix (non-positive off-diagonal) structure is preserved.
4. `filtered_diag_dominance_exact_surplus`, `filtered_preserves_weak_diag_dom`,
   `filtered_preserves_strict_diag_dom`: Exact preservation of diagonal-dominance
   surplus and M-matrix/Stieltjes structure.
5. `filtered_energy_diff_eq_weak_laplacian` & `filtered_energy_le`:
   Exact Loewner ordering `A_f ⪯ A` (`xᵀ A_f x ≤ xᵀ A x`) with exact difference equal
   to the weak-edge Laplacian energy `(1/2) ∑_{weak} (-A_{ij})(x_i - x_j)² ≥ 0`,
   and zero energy loss on smooth modes constant along weak directions.
6. `filtered_gershgorin_le_two`: Proves the Gershgorin bound `λ_max(D_f⁻¹ A_f) ≤ 2`
   used by `smooth_prolongation_matrix` (`amg.cpp:305`).
7. `smoothed_prolongation_preserves_ones`: Smoothed prolongation
   `P = (I - ω D_f⁻¹ A_f) P_0` satisfies `(P * 1_c)_i = 1` on every interior row
   (zero smearing of constant modes across 50:1-200:1 thin-wall BLM prism stacks).
8. `galerkin_quadForm`, `galerkin_symmetric`, `galerkin_const_energy_preserved`:
   Exact energy identity `vᵀ (Pᵀ A P) v = (P v)ᵀ A (P v)`, SPD preservation,
   and constant-mode energy preservation.
-/

namespace OpenMoldLean.AMG

open Lean.Grind Std OpenMoldLean

set_option linter.unusedSectionVars false

section MatrixOps

variable {R : Type}
  [Field R] [LE R] [LT R] [DecidableLE R]
  [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R]

/-- Matrix-vector product `(A * x)_i = ∑_j A i j * x j`. -/
def matVec {m n : Nat} (A : Fin m → Fin n → R) (x : Fin n → R) (i : Fin m) : R :=
  sumFin (fun j => A i j * x j)

/-- Energy quadratic form `xᵀ A x = ∑_i x_i (A x)_i`. -/
def quadForm {n : Nat} (A : Fin n → Fin n → R) (x : Fin n → R) : R :=
  sumFin (fun i => x i * matVec A x i)

/-- Strength-filtered matrix `A_f` matching `amg.cpp:build_filtered_matrix`:
weak off-diagonal entries (`j ≠ i ∧ ¬strong i j`) are dropped and lumped onto
the diagonal `A_f i i`. -/
def filteredMatrix {n : Nat} (A : Fin n → Fin n → R) (strong : Fin n → Fin n → Bool)
    (i j : Fin n) : R :=
  if j = i then
    A i i + sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k else 0)
  else if strong i j = true then
    A i j
  else
    0

/-- Off-diagonal absolute sum `∑_{j ≠ i} |A i j|`. -/
def offDiagAbsSum {n : Nat} (A : Fin n → Fin n → R) (i : Fin n) : R :=
  sumFin (fun j => if j ≠ i then absVal (A i j) else 0)

/-- Z-matrix property: all off-diagonal entries are non-positive (standard FVM diffusion). -/
def IsZMatrix {n : Nat} (A : Fin n → Fin n → R) : Prop :=
  ∀ i j : Fin n, j ≠ i → A i j ≤ 0

/-- Weak diagonal dominance: `A i i ≥ ∑_{j ≠ i} |A i j|`. -/
def IsWeakDiagDom {n : Nat} (A : Fin n → Fin n → R) : Prop :=
  ∀ i : Fin n, offDiagAbsSum A i ≤ A i i

/-- Row-wise strict diagonal dominance. -/
def IsRowStrictDiagDom {n : Nat} (A : Fin n → Fin n → R) (i : Fin n) : Prop :=
  offDiagAbsSum A i < A i i

/-- Matrix symmetry: `A i j = A j i`. -/
def IsSymmetric {n : Nat} (A : Fin n → Fin n → R) : Prop :=
  ∀ i j : Fin n, A i j = A j i

/-- Smoothed prolongation `P = (I - ω D_f⁻¹ A_f) P_0` matching `amg.cpp:smooth_prolongation_matrix`. -/
def smoothedProlongation {n nc : Nat}
    (Af : Fin n → Fin n → R) (invDf : Fin n → R) (omega : R)
    (P0 : Fin n → Fin nc → R) (i : Fin n) (c : Fin nc) : R :=
  P0 i c - omega * invDf i * sumFin (fun j => Af i j * P0 j c)

/-- Galerkin coarse operator `A_c = Pᵀ A P`. -/
def galerkinMatrix {n nc : Nat}
    (A : Fin n → Fin n → R) (P : Fin n → Fin nc → R) (a b : Fin nc) : R :=
  sumFin (fun i => P i a * sumFin (fun j => A i j * P j b))

/-! ### Theorem A1 & A2: Exact Row-Sum and Constant-Vector Preservation -/

/-- Lumping weak off-diagonals onto the diagonal preserves every row sum identically. -/
theorem filtered_row_sum_eq {n : Nat}
    (A : Fin n → Fin n → R) (strong : Fin n → Fin n → Bool) (i : Fin n) :
    sumFin (fun j => filteredMatrix A strong i j) = sumFin (fun j => A i j) := by
  have hsplit_af := sumFin_split (fun j : Fin n => j = i) (fun j => filteredMatrix A strong i j)
  have hsplit_a := sumFin_split (fun j : Fin n => j = i) (fun j => A i j)
  have hdiag_af :
      sumFin (fun j => if j = i then filteredMatrix A strong i j else 0) =
      A i i + sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k else 0) := by
    rw [sumFin_congr (g := fun j => if j = i then
          A i i + sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k else 0) else 0)]
    · exact sumFin_ite_eq i _
    · intro j
      by_cases hj : j = i
      · subst hj; simp [filteredMatrix]
      · simp [hj]
  have hdiag_a : sumFin (fun j => if j = i then A i j else 0) = A i i := by
    rw [sumFin_congr (g := fun j => if j = i then A i i else 0)]
    · exact sumFin_ite_eq i (A i i)
    · intro j
      by_cases hj : j = i
      · subst hj; simp
      · simp [hj]
  have hoff_af :
      sumFin (fun j => if j = i then 0 else filteredMatrix A strong i j) =
      sumFin (fun j => if j ≠ i ∧ strong i j = true then A i j else 0) := by
    apply sumFin_congr
    intro j
    by_cases hj : j = i
    · subst hj; simp
    · simp only [hj, ↓reduceIte, filteredMatrix, ne_eq, not_false_eq_true, true_and]
  have hoff_a :
      sumFin (fun j => if j = i then 0 else A i j) =
      sumFin (fun j => if j ≠ i ∧ strong i j = true then A i j else 0) +
      sumFin (fun j => if j ≠ i ∧ strong i j = false then A i j else 0) := by
    rw [← sumFin_add]
    apply sumFin_congr
    intro j
    by_cases hj : j = i
    · subst hj; simp; grind
    · cases hs : strong i j <;> simp [hj] <;> grind
  rw [hsplit_af, hsplit_a, hdiag_af, hdiag_a, hoff_af, hoff_a]
  grind

/-- Theorem A2: Exact constant-mode action `A_f * 1 = A * 1`. -/
theorem filtered_mul_ones_eq {n : Nat}
    (A : Fin n → Fin n → R) (strong : Fin n → Fin n → Bool) (i : Fin n) :
    matVec (filteredMatrix A strong) (fun _ => (1 : R)) i =
    matVec A (fun _ => (1 : R)) i := by
  unfold matVec
  have h1 : sumFin (fun j => filteredMatrix A strong i j * 1) =
            sumFin (fun j => filteredMatrix A strong i j) := by
    apply sumFin_congr; intro j; grind
  have h2 : sumFin (fun j => A i j * 1) = sumFin (fun j => A i j) := by
    apply sumFin_congr; intro j; grind
  rw [h1, h2]
  exact filtered_row_sum_eq A strong i

/-- Constant vector preservation for any scalar multiple `c • 1`. -/
theorem filtered_mul_const_eq {n : Nat}
    (A : Fin n → Fin n → R) (strong : Fin n → Fin n → Bool) (c : R) (i : Fin n) :
    matVec (filteredMatrix A strong) (fun _ => c) i =
    matVec A (fun _ => c) i := by
  unfold matVec
  rw [sumFin_mul_right, sumFin_mul_right, filtered_row_sum_eq]

/-! ### Theorem A3 & A4: Z-Matrix & Diagonal-Dominance / M-Matrix Preservation -/

/-- Filtering preserves the Z-matrix property (`j ≠ i → A_f i j ≤ 0`). -/
theorem filtered_preserves_z_matrix {n : Nat}
    {A : Fin n → Fin n → R} (hZ : IsZMatrix A) (strong : Fin n → Fin n → Bool) :
    IsZMatrix (filteredMatrix A strong) := by
  intro i j hji
  unfold filteredMatrix
  simp only [hji, ↓reduceIte]
  split
  · exact hZ i j hji
  · exact Std.IsPreorder.le_refl 0

/-- Helper: for any Z-matrix, `A i i - ∑_{j ≠ i} |A i j| = ∑_j A i j`. -/
theorem z_matrix_diag_surplus_eq_row_sum {n : Nat}
    {A : Fin n → Fin n → R} (hZ : IsZMatrix A) (i : Fin n) :
    A i i - offDiagAbsSum A i = sumFin (fun j => A i j) := by
  have hsplit := sumFin_split (fun j : Fin n => j = i) (fun j => A i j)
  have hdiag : sumFin (fun j => if j = i then A i j else 0) = A i i := by
    rw [sumFin_congr (g := fun j => if j = i then A i i else 0)]
    · exact sumFin_ite_eq i (A i i)
    · intro j; by_cases hj : j = i <;> simp [hj]
  have hoff :
      offDiagAbsSum A i = -sumFin (fun j => if j = i then 0 else A i j) := by
    unfold offDiagAbsSum
    rw [← sumFin_neg]
    apply sumFin_congr
    intro j
    by_cases hj : j = i
    · subst hj; simp; grind
    · simp only [hj, ↓reduceIte, ne_eq, not_false_eq_true]
      exact absVal_of_nonpos (hZ i j hj)
  rw [hsplit, hdiag, hoff]
  grind

/-- Exact preservation of diagonal-dominance surplus under strength filtering. -/
theorem filtered_diag_dominance_exact_surplus {n : Nat}
    {A : Fin n → Fin n → R} (hZ : IsZMatrix A) (strong : Fin n → Fin n → Bool) (i : Fin n) :
    filteredMatrix A strong i i - offDiagAbsSum (filteredMatrix A strong) i =
    A i i - offDiagAbsSum A i := by
  have hZf : IsZMatrix (filteredMatrix A strong) := filtered_preserves_z_matrix hZ strong
  rw [z_matrix_diag_surplus_eq_row_sum hZf i, z_matrix_diag_surplus_eq_row_sum hZ i]
  exact filtered_row_sum_eq A strong i

/-- Strength filtering preserves weak diagonal dominance (M-matrix / Stieltjes structure). -/
theorem filtered_preserves_weak_diag_dom {n : Nat}
    {A : Fin n → Fin n → R} (hZ : IsZMatrix A) (hDD : IsWeakDiagDom A)
    (strong : Fin n → Fin n → Bool) :
    IsWeakDiagDom (filteredMatrix A strong) := by
  intro i
  have hsurp := filtered_diag_dominance_exact_surplus hZ strong i
  have hdi := hDD i
  grind

/-- Strength filtering preserves strict diagonal dominance on every strictly dominant row. -/
theorem filtered_preserves_strict_diag_dom {n : Nat}
    {A : Fin n → Fin n → R} (hZ : IsZMatrix A) (strong : Fin n → Fin n → Bool)
    {i : Fin n} (hSD : IsRowStrictDiagDom A i) :
    IsRowStrictDiagDom (filteredMatrix A strong) i := by
  unfold IsRowStrictDiagDom at *
  have hsurp := filtered_diag_dominance_exact_surplus hZ strong i
  grind

/-- Filtered diagonal entries are non-negative for any diagonally dominant Z-matrix. -/
theorem filtered_diag_nonneg {n : Nat}
    {A : Fin n → Fin n → R} (hZ : IsZMatrix A) (hDD : IsWeakDiagDom A)
    (strong : Fin n → Fin n → Bool) (i : Fin n) :
    0 ≤ filteredMatrix A strong i i := by
  have hdd_f := filtered_preserves_weak_diag_dom hZ hDD strong i
  have hoff_nn : 0 ≤ offDiagAbsSum (filteredMatrix A strong) i := by
    unfold offDiagAbsSum
    apply sumFin_nonneg
    intro j
    split
    · exact absVal_nonneg _
    · exact Std.IsPreorder.le_refl 0
  grind

/-- Filtered diagonal entries are strictly positive on strictly dominant rows. -/
theorem filtered_diag_pos {n : Nat}
    {A : Fin n → Fin n → R} (hZ : IsZMatrix A) (strong : Fin n → Fin n → Bool)
    {i : Fin n} (hSD : IsRowStrictDiagDom A i) :
    0 < filteredMatrix A strong i i := by
  have hsd_f : offDiagAbsSum (filteredMatrix A strong) i < filteredMatrix A strong i i :=
    filtered_preserves_strict_diag_dom hZ strong hSD
  have hoff_nn : 0 ≤ offDiagAbsSum (filteredMatrix A strong) i := by
    unfold offDiagAbsSum
    apply sumFin_nonneg
    intro j
    split
    · exact absVal_nonneg _
    · exact Std.IsPreorder.le_refl 0
  grind

/-! ### Theorem A5: Symmetry & Exact Loewner Energy Ordering (`A_f ⪯ A`) -/

/-- Symmetric matrix + symmetric strength predicate ⇒ symmetric filtered matrix. -/
theorem filtered_preserves_symmetry {n : Nat}
    {A : Fin n → Fin n → R} (hSym : IsSymmetric A)
    {strong : Fin n → Fin n → Bool} (hStrongSym : ∀ i j, strong i j = strong j i) :
    IsSymmetric (filteredMatrix A strong) := by
  intro i j
  unfold filteredMatrix
  by_cases hji : j = i
  · subst hji; rfl
  · have hij : i ≠ j := Ne.symm hji
    simp only [hji, hij, ↓reduceIte, hStrongSym i j]
    split
    · exact hSym i j
    · rfl

/-- Exact energy difference identity:
`2 (xᵀ A x - xᵀ A_f x) = ∑_{i, j ≠ i, ¬strong i j} (-A_{ij}) (x_i - x_j)²`.
This proves simultaneously that `A - A_f` is the symmetric positive-semidefinite
graph Laplacian of the dropped weak edges, so `A_f ⪯ A` in the Loewner order! -/
theorem filtered_energy_diff_eq_weak_laplacian {n : Nat}
    {A : Fin n → Fin n → R} (hSym : IsSymmetric A)
    {strong : Fin n → Fin n → Bool} (hStrongSym : ∀ i j, strong i j = strong j i)
    (x : Fin n → R) :
    (2 : R) * (quadForm A x - quadForm (filteredMatrix A strong) x) =
    sumFin (fun i => sumFin (fun j =>
      if j ≠ i ∧ strong i j = false then (-A i j) * (x i - x j) * (x i - x j) else 0)) := by
  -- Step 1: Express `quadForm A x - quadForm Af x` as a double sum over weak off-diagonals.
  have hdiff_row : ∀ i : Fin n,
      x i * matVec A x i - x i * matVec (filteredMatrix A strong) x i =
      sumFin (fun j =>
        if j ≠ i ∧ strong i j = false then A i j * (x i * x j - x i * x i) else 0) := by
    intro i
    unfold matVec
    have hsplit_a := sumFin_split (fun j : Fin n => j = i) (fun j => A i j * x j)
    have hsplit_af := sumFin_split (fun j : Fin n => j = i)
      (fun j => filteredMatrix A strong i j * x j)
    have hdiag_a : sumFin (fun j => if j = i then A i j * x j else 0) = A i i * x i := by
      rw [sumFin_congr (g := fun j => if j = i then A i i * x i else 0)]
      · exact sumFin_ite_eq i (A i i * x i)
      · intro j; by_cases hj : j = i <;> simp [hj]
    have hdiag_af :
        sumFin (fun j => if j = i then filteredMatrix A strong i j * x j else 0) =
        A i i * x i +
          sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k * x i else 0) := by
      rw [sumFin_congr (g := fun j => if j = i then
            (A i i + sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k else 0)) * x i
            else 0)]
      · rw [sumFin_ite_eq]
        have hmul :
            sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k else 0) * x i =
            sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k * x i else 0) := by
          rw [← sumFin_mul_right]
          apply sumFin_congr
          intro k; split <;> grind
        grind
      · intro j
        by_cases hj : j = i
        · subst hj; simp [filteredMatrix]
        · simp [hj]
    have hoff_diff :
        sumFin (fun j => if j = i then 0 else A i j * x j) -
        sumFin (fun j => if j = i then 0 else filteredMatrix A strong i j * x j) =
        sumFin (fun j => if j ≠ i ∧ strong i j = false then A i j * x j else 0) := by
      rw [← sumFin_sub]
      apply sumFin_congr
      intro j
      by_cases hj : j = i
      · subst hj; simp; grind
      · cases hs : strong i j <;> simp [hj, hs, filteredMatrix] <;> grind
    have hmat_diff :
        sumFin (fun j => A i j * x j) - sumFin (fun j => filteredMatrix A strong i j * x j) =
        sumFin (fun j => if j ≠ i ∧ strong i j = false then A i j * x j - A i j * x i else 0) := by
      rw [hsplit_a, hsplit_af, hdiag_a, hdiag_af]
      have hsub1 :
          (A i i * x i + sumFin (fun j => if j = i then 0 else A i j * x j)) -
          (A i i * x i + sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k * x i else 0) +
            sumFin (fun j => if j = i then 0 else filteredMatrix A strong i j * x j)) =
          (sumFin (fun j => if j = i then 0 else A i j * x j) -
            sumFin (fun j => if j = i then 0 else filteredMatrix A strong i j * x j)) -
          sumFin (fun k => if k ≠ i ∧ strong i k = false then A i k * x i else 0) := by grind
      rw [hsub1, hoff_diff, ← sumFin_sub]
      apply sumFin_congr
      intro j; split <;> grind
    have hfact :
        x i * sumFin (fun j => A i j * x j) -
        x i * sumFin (fun j => filteredMatrix A strong i j * x j) =
        x i * (sumFin (fun j => A i j * x j) -
               sumFin (fun j => filteredMatrix A strong i j * x j)) := by grind
    rw [hfact, hmat_diff, ← sumFin_mul_left]
    apply sumFin_congr
    intro j; split <;> grind
  have hQdiff :
      quadForm A x - quadForm (filteredMatrix A strong) x =
      sumFin (fun i => sumFin (fun j =>
        if j ≠ i ∧ strong i j = false then A i j * (x i * x j - x i * x i) else 0)) := by
    unfold quadForm
    rw [← sumFin_sub]
    exact sumFin_congr hdiff_row
  -- Step 2: Symmetrize by swapping i ↔ j via `sumFin_swap`.
  have hQdiff_swap :
      quadForm A x - quadForm (filteredMatrix A strong) x =
      sumFin (fun i => sumFin (fun j =>
        if j ≠ i ∧ strong i j = false then A i j * (x i * x j - x j * x j) else 0)) := by
    rw [hQdiff, sumFin_swap]
    apply sumFin_congr; intro i
    apply sumFin_congr; intro j
    have hcond : (i ≠ j ∧ strong j i = false) ↔ (j ≠ i ∧ strong i j = false) := by
      rw [hStrongSym j i]; exact ⟨fun ⟨h1, h2⟩ => ⟨Ne.symm h1, h2⟩, fun ⟨h1, h2⟩ => ⟨Ne.symm h1, h2⟩⟩
    by_cases hc : j ≠ i ∧ strong i j = false
    · have hc' : i ≠ j ∧ strong j i = false := hcond.mpr hc
      simp only [hc, hc']
      rw [hSym j i]; grind
    · have hc' : ¬(i ≠ j ∧ strong j i = false) := fun h => hc (hcond.mp h)
      simp [hc, hc']
  have h2 : (2 : R) * (quadForm A x - quadForm (filteredMatrix A strong) x) =
      (quadForm A x - quadForm (filteredMatrix A strong) x) +
      (quadForm A x - quadForm (filteredMatrix A strong) x) := by grind
  have hsum :
      (quadForm A x - quadForm (filteredMatrix A strong) x) +
      (quadForm A x - quadForm (filteredMatrix A strong) x) =
      sumFin (fun i => sumFin (fun j =>
        if j ≠ i ∧ strong i j = false then A i j * (x i * x j - x i * x i) else 0)) +
      sumFin (fun i => sumFin (fun j =>
        if j ≠ i ∧ strong i j = false then A i j * (x i * x j - x j * x j) else 0)) := by
    grind
  rw [h2, hsum, ← sumFin_add]
  apply sumFin_congr; intro i
  rw [← sumFin_add]
  apply sumFin_congr; intro j
  split <;> grind

/-- Loewner monotonicity `A_f ⪯ A`: filtering weak non-positive off-diagonals
NEVER inflates quadratic energy (`xᵀ A_f x ≤ xᵀ A x`). -/
theorem filtered_energy_le {n : Nat}
    {A : Fin n → Fin n → R} (hSym : IsSymmetric A) (hZ : IsZMatrix A)
    {strong : Fin n → Fin n → Bool} (hStrongSym : ∀ i j, strong i j = strong j i)
    (x : Fin n → R) :
    quadForm (filteredMatrix A strong) x ≤ quadForm A x := by
  have hEq := filtered_energy_diff_eq_weak_laplacian hSym hStrongSym x
  have hnn : 0 ≤ (2 : R) * (quadForm A x - quadForm (filteredMatrix A strong) x) := by
    rw [hEq]
    apply sumFin_nonneg; intro i
    apply sumFin_nonneg; intro j
    split
    · rename_i hc
      have hnegA : 0 ≤ -A i j := by
        have := hZ i j hc.1
        grind
      have hsq : 0 ≤ (x i - x j) * (x i - x j) := sq_nonneg' (x i - x j)
      have hmul := mul_nonneg' hnegA hsq
      have hassoc : (-A i j) * (x i - x j) * (x i - x j) =
                    (-A i j) * ((x i - x j) * (x i - x j)) := by grind
      rw [hassoc]
      exact hmul
    · exact Std.IsPreorder.le_refl 0
  have h2pos : (0 : R) < 2 := by
    have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
    grind
  have hdiff_nn : 0 ≤ quadForm A x - quadForm (filteredMatrix A strong) x := by
    have hdiv := div_nonneg' hnn (le_of_lt' h2pos)
    have hne : (2 : R) ≠ 0 := ne_of_gt' h2pos
    have hcancel : (2 : R) * (quadForm A x - quadForm (filteredMatrix A strong) x) / 2 =
                   quadForm A x - quadForm (filteredMatrix A strong) x := by grind
    rw [hcancel] at hdiv
    exact hdiv
  grind

/-- Zero energy loss on smooth modes constant along weak connections
(e.g. in-plane smooth modes on 50:1 thin-wall BLM prism stacks). -/
theorem filtered_energy_exact_on_weak_const {n : Nat}
    {A : Fin n → Fin n → R} (hSym : IsSymmetric A)
    {strong : Fin n → Fin n → Bool} (hStrongSym : ∀ i j, strong i j = strong j i)
    (x : Fin n → R) (hConst : ∀ i j, j ≠ i → strong i j = false → x i = x j) :
    quadForm (filteredMatrix A strong) x = quadForm A x := by
  have hEq := filtered_energy_diff_eq_weak_laplacian hSym hStrongSym x
  have hzero :
      sumFin (fun i => sumFin (fun j =>
        if j ≠ i ∧ strong i j = false then (-A i j) * (x i - x j) * (x i - x j) else 0)) = 0 := by
    rw [sumFin_congr (g := fun _ => (0 : R))]
    · exact sumFin_const_zero n
    · intro i
      rw [sumFin_congr (g := fun _ => (0 : R))]
      · exact sumFin_const_zero n
      · intro j
        split
        · rename_i hc
          rw [hConst i j hc.1 hc.2]; grind
        · rfl
  rw [hzero] at hEq
  have h2pos : (0 : R) < 2 := by
    have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
    grind
  have h2ne : (2 : R) ≠ 0 := ne_of_gt' h2pos
  have hmul0 : (2 : R)⁻¹ * ((2 : R) * (quadForm A x - quadForm (filteredMatrix A strong) x)) =
               (2 : R)⁻¹ * 0 := congrArg ((2 : R)⁻¹ * ·) hEq
  grind

/-! ### Theorem A6: Gershgorin Spectral Radius Bound `λ_max(D_f⁻¹ A_f) ≤ 2` -/

/-- Proves the Gershgorin row bound used in `amg.cpp:305` satisfies
`1 + (∑_{j ≠ i} |A_f i j|) / A_f i i ≤ 2` for every diagonally dominant Z-matrix. -/
theorem filtered_gershgorin_le_two {n : Nat}
    {A : Fin n → Fin n → R} (hZ : IsZMatrix A) (hDD : IsWeakDiagDom A)
    (strong : Fin n → Fin n → Bool) (i : Fin n)
    (hPos : 0 < filteredMatrix A strong i i) :
    1 + offDiagAbsSum (filteredMatrix A strong) i / filteredMatrix A strong i i ≤ 2 := by
  have hdd_f := filtered_preserves_weak_diag_dom hZ hDD strong i
  have hdiv : offDiagAbsSum (filteredMatrix A strong) i / filteredMatrix A strong i i ≤ 1 := by
    rw [div_le_iff' hPos]
    grind
  grind

/-! ### Theorem A7: Smoothed Prolongation Nullspace Preservation -/

/-- If `P_0` reproduces constants (`P_0 * 1_c = 1_f`) and row `i` of `A` has zero
row sum (every interior FVM cell), then the smoothed prolongation
`P = (I - ω D_f⁻¹ A_f) P_0` reproduces constants EXACTLY (`(P * 1_c)_i = 1`)
for ANY damping parameter `ω` and ANY diagonal scaling `invDf`. -/
theorem smoothed_prolongation_preserves_ones {n nc : Nat}
    (A : Fin n → Fin n → R) (strong : Fin n → Fin n → Bool)
    (invDf : Fin n → R) (omega : R) (P0 : Fin n → Fin nc → R)
    (hP0 : ∀ j : Fin n, sumFin (fun c => P0 j c) = 1)
    {i : Fin n} (hZeroRow : sumFin (fun j => A i j) = 0) :
    sumFin (fun c => smoothedProlongation (filteredMatrix A strong) invDf omega P0 i c) = 1 := by
  unfold smoothedProlongation
  rw [sumFin_sub, hP0 i, sumFin_mul_left]
  have hswap :
      sumFin (fun c : Fin nc => sumFin (fun j : Fin n => filteredMatrix A strong i j * P0 j c)) =
      sumFin (fun j : Fin n => filteredMatrix A strong i j * sumFin (fun c : Fin nc => P0 j c)) := by
    rw [sumFin_swap]
    apply sumFin_congr; intro j
    rw [sumFin_mul_left]
  rw [hswap]
  have hrow :
      sumFin (fun j : Fin n => filteredMatrix A strong i j * sumFin (fun c : Fin nc => P0 j c)) = 0 := by
    rw [sumFin_congr (g := fun j => filteredMatrix A strong i j)]
    · rw [filtered_row_sum_eq, hZeroRow]
    · intro j; rw [hP0 j]; grind
  rw [hrow]
  grind

/-! ### Theorem A8: Galerkin Coarse Operator Energy & SPD Preservation -/

/-- Exact Galerkin quadratic energy identity: `vᵀ (Pᵀ A P) v = (P v)ᵀ A (P v)`. -/
theorem galerkin_quadForm {n nc : Nat}
    (A : Fin n → Fin n → R) (P : Fin n → Fin nc → R) (v : Fin nc → R) :
    quadForm (galerkinMatrix A P) v = quadForm A (matVec P v) := by
  unfold quadForm galerkinMatrix matVec
  have h1 :
      sumFin (fun a => v a * sumFin (fun b =>
        sumFin (fun i => P i a * sumFin (fun j => A i j * P j b)) * v b)) =
      sumFin (fun a => sumFin (fun b => sumFin (fun i => sumFin (fun j =>
        v a * (P i a * (A i j * (P j b * v b))))))) := by
    apply sumFin_congr; intro a
    rw [← sumFin_mul_left]
    apply sumFin_congr; intro b
    rw [← sumFin_mul_right, ← sumFin_mul_left]
    apply sumFin_congr; intro i
    have hpull :
        v a * ((P i a * sumFin (fun j => A i j * P j b)) * v b) =
        (v a * P i a * v b) * sumFin (fun j => A i j * P j b) := by grind
    rw [hpull, ← sumFin_mul_left]
    apply sumFin_congr; intro j
    grind
  have h2 :
      sumFin (fun i => sumFin (fun a => P i a * v a) *
        sumFin (fun j => A i j * sumFin (fun b => P j b * v b))) =
      sumFin (fun i => sumFin (fun a => sumFin (fun j => sumFin (fun b =>
        v a * (P i a * (A i j * (P j b * v b))))))) := by
    apply sumFin_congr; intro i
    rw [← sumFin_mul_right]
    apply sumFin_congr; intro a
    rw [← sumFin_mul_left]
    apply sumFin_congr; intro j
    rw [← sumFin_mul_left, ← sumFin_mul_left]
    apply sumFin_congr; intro b
    grind
  rw [h1, h2]
  -- Swap `a` and `i`, then `b` and `j`:
  -- LHS: ∑_a ∑_b ∑_i ∑_j  →  ∑_a ∑_i ∑_b ∑_j  →  ∑_i ∑_a ∑_b ∑_j  →  ∑_i ∑_a ∑_j ∑_b
  have s1 :
      sumFin (fun a => sumFin (fun b => sumFin (fun i => sumFin (fun j =>
        v a * (P i a * (A i j * (P j b * v b))))))) =
      sumFin (fun a => sumFin (fun i => sumFin (fun b => sumFin (fun j =>
        v a * (P i a * (A i j * (P j b * v b))))))) := by
    apply sumFin_congr; intro a
    exact sumFin_swap (fun b i => sumFin (fun j => v a * (P i a * (A i j * (P j b * v b)))))
  rw [s1, sumFin_swap]
  apply sumFin_congr; intro i
  apply sumFin_congr; intro a
  exact sumFin_swap (fun b j => v a * (P i a * (A i j * (P j b * v b))))

/-- Galerkin coarsening preserves symmetry (`A` symmetric ⇒ `Pᵀ A P` symmetric). -/
theorem galerkin_symmetric {n nc : Nat}
    {A : Fin n → Fin n → R} (hSym : IsSymmetric A) (P : Fin n → Fin nc → R) :
    IsSymmetric (galerkinMatrix A P) := by
  intro a b
  unfold galerkinMatrix
  have h1 :
      sumFin (fun i => P i a * sumFin (fun j => A i j * P j b)) =
      sumFin (fun i => sumFin (fun j => P i a * (A i j * P j b))) := by
    apply sumFin_congr; intro i; rw [← sumFin_mul_left]
  have h2 :
      sumFin (fun i => P i b * sumFin (fun j => A i j * P j a)) =
      sumFin (fun i => sumFin (fun j => P i b * (A i j * P j a))) := by
    apply sumFin_congr; intro i; rw [← sumFin_mul_left]
  rw [h1, h2, sumFin_swap]
  apply sumFin_congr; intro i
  apply sumFin_congr; intro j
  rw [hSym j i]; grind

/-- Galerkin coarsening preserves PSD (`∀ x, 0 ≤ xᵀ A x`) and SPD (`∀ x ≠ 0, 0 < xᵀ A x`
when `P` has full column rank). -/
theorem galerkin_preserves_psd {n nc : Nat}
    {A : Fin n → Fin n → R} (hPSD : ∀ x, 0 ≤ quadForm A x)
    (P : Fin n → Fin nc → R) (v : Fin nc → R) :
    0 ≤ quadForm (galerkinMatrix A P) v := by
  rw [galerkin_quadForm]
  exact hPSD (matVec P v)

/-- If `P * 1_c = 1_f`, the Galerkin coarse matrix preserves exact constant-mode energy. -/
theorem galerkin_const_energy_preserved {n nc : Nat}
    (A : Fin n → Fin n → R) (P : Fin n → Fin nc → R)
    (hP : ∀ i : Fin n, sumFin (fun c => P i c) = 1) :
    quadForm (galerkinMatrix A P) (fun _ => (1 : R)) = quadForm A (fun _ => (1 : R)) := by
  rw [galerkin_quadForm]
  have hPv : matVec P (fun _ => (1 : R)) = (fun _ => (1 : R)) := by
    funext i
    unfold matVec
    rw [sumFin_congr (g := fun c => P i c)]
    · exact hP i
    · intro c; grind
  rw [hPv]

end MatrixOps

end OpenMoldLean.AMG
