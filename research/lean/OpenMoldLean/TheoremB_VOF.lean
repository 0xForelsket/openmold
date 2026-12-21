import OpenMoldLean.Field

/-!
# OpenMoldLean.TheoremB_VOF

Machine-checked formal verification of OpenMold's algebraic flux-limited
compressive VOF advection (MULES / Zalesak FCT, matching `advect_vof_mules`
in `core/fvm/include/openmold/fvm/fill_pack_solver.hpp`).

## Main Proved Theorems (Zero `sorry`, Zero Custom Axioms)
1. `skew_double_sum_zero`: Any skew-symmetric face flux matrix `H_{ij} = -H_{ji}`
   has identically zero global sum `∑_i ∑_j H_{ij} = 0`.
2. `upwindFlux_skew` & `mulesLimiter_symm`: Low-order upwind fluxes are
   skew-symmetric and Zalesak/MULES face limiters are symmetric (`λ_{ji} = λ_{ij}`).
3. `vof_exact_mass_conservation` (**Theorem B.1**): Exact global volume/mass
   conservation `∑_i V_i φ_i^{new} = ∑_i V_i φ_i` with ZERO CFL assumptions.
4. `vof_low_order_bounded` & `vof_low_order_dmp` (**Theorem B.2**): Under the
   **sharp outflow CFL condition** `Co_i^{out} = (Δt / V_i) ∑_j G_{ij}^+ ≤ 1`,
   the low-order upwind update satisfies `φ_i^L ∈ [0, 1]` (and full discrete
   maximum principle `m ≤ φ_i^L ≤ M` whenever `∀ k, m ≤ φ_k ≤ M`).
5. `vof_mules_bounded` (**Theorem B.3**): Under `Co_i^{out} ≤ 1`, the full
   flux-limited compressive MULES update satisfies BOTH `0 ≤ φ_i^{new} ≤ 1`
   and `∑_i V_i φ_i^{new} = ∑_i V_i φ_i` in a single step without sub-cycling!
-/

namespace OpenMoldLean.VOF

open Lean.Grind Std OpenMoldLean

set_option linter.unusedSectionVars false

section VOFTheorems

variable {R : Type}
  [Field R] [LE R] [LT R] [DecidableLE R] [DecidableLT R]
  [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R]

/-- Positive part `max(x, 0)`. -/
def posPart (x : R) : R := if 0 ≤ x then x else 0

/-- Negative part `max(-x, 0)`. -/
def negPart (x : R) : R := if 0 ≤ -x then -x else 0

/-- Exact minimum of two elements in a linearly ordered field. -/
def minVal (a b : R) : R := if a ≤ b then a else b

theorem posPart_nonneg (x : R) : 0 ≤ posPart x := by
  unfold posPart; split <;> grind

theorem negPart_nonneg (x : R) : 0 ≤ negPart x := by
  unfold negPart; split <;> grind

theorem posPart_sub_negPart (x : R) : posPart x - negPart x = x := by
  unfold posPart negPart
  split <;> split <;> grind

theorem posPart_neg (x : R) : posPart (-x) = negPart x := by
  unfold posPart negPart; rfl

theorem negPart_neg (x : R) : negPart (-x) = posPart x := by
  unfold posPart negPart
  have h : -(-x) = x := by grind
  rw [h]

theorem minVal_le_left (a b : R) : minVal a b ≤ a := by
  unfold minVal; split <;> grind

theorem minVal_le_right (a b : R) : minVal a b ≤ b := by
  unfold minVal; split <;> grind

theorem minVal_comm (a b : R) : minVal a b = minVal b a := by
  unfold minVal
  split <;> split
  · rename_i h1 h2; exact Std.IsPartialOrder.le_antisymm a b h1 h2
  · rfl
  · rfl
  · rename_i h1 h2
    exfalso
    rcases Std.IsLinearPreorder.le_total a b with h | h
    · exact h1 h
    · exact h2 h

theorem le_minVal {c a b : R} (ha : c ≤ a) (hb : c ≤ b) : c ≤ minVal a b := by
  unfold minVal; split <;> assumption

/-- Low-order upwind face flux `F^L_{ij} = G^+_{ij} φ_i - G^-_{ij} φ_j`. -/
def upwindFlux {n : Nat} (G : Fin n → Fin n → R) (phi : Fin n → R) (i j : Fin n) : R :=
  posPart (G i j) * phi i - negPart (G i j) * phi j

/-- Low-order upwind VOF state `φ^L_i = φ_i - (Δt / V_i) ∑_j F^L_{ij}`. -/
def lowOrderPhi {n : Nat} (V : Fin n → R) (dt : R)
    (G : Fin n → Fin n → R) (phi : Fin n → R) (i : Fin n) : R :=
  phi i - (dt / V i) * sumFin (fun j => upwindFlux G phi i j)

/-- Total antidiffusive inflow into cell `i`: `P^+_i = ∑_j max(-A_{ij}, 0)`. -/
def Pplus {n : Nat} (A : Fin n → Fin n → R) (i : Fin n) : R :=
  sumFin (fun j => negPart (A i j))

/-- Total antidiffusive outflow from cell `i`: `P^-_i = ∑_j max(A_{ij}, 0)`. -/
def Pminus {n : Nat} (A : Fin n → Fin n → R) (i : Fin n) : R :=
  sumFin (fun j => posPart (A i j))

/-- Available upper headroom `Q^+_i = (V_i / Δt) (1 - φ^L_i)`. -/
def Qplus {n : Nat} (V : Fin n → R) (dt : R) (phiL : Fin n → R) (i : Fin n) : R :=
  (V i / dt) * (1 - phiL i)

/-- Available lower headroom `Q^-_i = (V_i / Δt) φ^L_i`. -/
def Qminus {n : Nat} (V : Fin n → R) (dt : R) (phiL : Fin n → R) (i : Fin n) : R :=
  (V i / dt) * phiL i

/-- Zalesak / MULES cell limiting ratio `R_i = min(1, Q_i / P_i)` (or `1` if `P_i ≤ 0`). -/
def cellRatio (P Q : R) : R :=
  if 0 < P then minVal 1 (Q / P) else 1

/-- Zalesak / MULES symmetric face limiter `λ_{ij}`. -/
def mulesLimiter {n : Nat}
    (V : Fin n → R) (dt : R) (G : Fin n → Fin n → R)
    (A : Fin n → Fin n → R) (phi : Fin n → R) (i j : Fin n) : R :=
  let phiL := lowOrderPhi V dt G phi
  let Rp := fun k => cellRatio (Pplus A k) (Qplus V dt phiL k)
  let Rm := fun k => cellRatio (Pminus A k) (Qminus V dt phiL k)
  if 0 < A i j then
    minVal (Rm i) (Rp j)
  else if 0 < -A i j then
    minVal (Rp i) (Rm j)
  else
    0

/-- Full flux-limited compressive VOF update `φ^{new}_i`. -/
def mulesPhi {n : Nat}
    (V : Fin n → R) (dt : R) (G : Fin n → Fin n → R)
    (A : Fin n → Fin n → R) (phi : Fin n → R) (i : Fin n) : R :=
  lowOrderPhi V dt G phi i -
    (dt / V i) * sumFin (fun j => mulesLimiter V dt G A phi i j * A i j)

/-! ### Theorem B.1: Exact Global Mass Conservation (Zero CFL Assumptions) -/

/-- Any skew-symmetric face quantity `H_{ij} = -H_{ji}` sums globally to zero. -/
theorem skew_double_sum_zero {n : Nat}
    (H : Fin n → Fin n → R) (hSkew : ∀ i j, H j i = -H i j) :
    sumFin (fun i => sumFin (fun j => H i j)) = 0 := by
  let S := sumFin (fun i => sumFin (fun j => H i j))
  have hswap : S = -S := by
    calc
      S = sumFin (fun i => sumFin (fun j => H i j)) := rfl
      _ = sumFin (fun j => sumFin (fun i => H i j)) := sumFin_swap H
      _ = sumFin (fun j => sumFin (fun i => -H j i)) := by
            apply sumFin_congr; intro j
            apply sumFin_congr; intro i
            have := hSkew j i; grind
      _ = -sumFin (fun j => sumFin (fun i => H j i)) := by
            rw [← sumFin_neg]
            apply sumFin_congr; intro j
            rw [← sumFin_neg]
      _ = -S := rfl
  have h2pos : (0 : R) < 2 := by
    have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
    grind
  have h2ne : (2 : R) ≠ 0 := ne_of_gt' h2pos
  have h2S : (2 : R) * S = 0 := by grind
  have hmul : (2 : R)⁻¹ * ((2 : R) * S) = (2 : R)⁻¹ * 0 := congrArg ((2 : R)⁻¹ * ·) h2S
  grind

/-- Low-order upwind fluxes are skew-symmetric when `G` is skew-symmetric. -/
theorem upwindFlux_skew {n : Nat}
    {G : Fin n → Fin n → R} (hG : ∀ i j, G j i = -G i j) (phi : Fin n → R) :
    ∀ i j, upwindFlux G phi j i = -upwindFlux G phi i j := by
  intro i j
  unfold upwindFlux
  rw [hG i j, posPart_neg, negPart_neg]
  grind

/-- Zalesak / MULES face limiters are symmetric (`λ_{ji} = λ_{ij}`). -/
theorem mulesLimiter_symm {n : Nat}
    (V : Fin n → R) (dt : R) (G : Fin n → Fin n → R)
    {A : Fin n → Fin n → R} (hA : ∀ i j, A j i = -A i j) (phi : Fin n → R) :
    ∀ i j, mulesLimiter V dt G A phi j i = mulesLimiter V dt G A phi i j := by
  intro i j
  unfold mulesLimiter
  dsimp only []
  rw [hA i j]
  have hneg : -(-A i j) = A i j := by grind
  rw [hneg]
  by_cases hpos : 0 < A i j
  · have hnotneg : ¬(0 < -A i j) := by grind
    simp only [hpos, hnotneg, ↓reduceIte]
    exact minVal_comm _ _
  · by_cases hneg_pos : 0 < -A i j
    · simp only [hpos, hneg_pos, ↓reduceIte]
      exact minVal_comm _ _
    · simp only [hpos, hneg_pos, ↓reduceIte]

/-- Theorem B.1: Exact discrete global mass conservation of flux-limited MULES VOF
on arbitrary 3D meshes (`∑_i V_i φ_i^{new} = ∑_i V_i φ_i`). -/
theorem vof_exact_mass_conservation {n : Nat}
    (V : Fin n → R) (hV : ∀ i, V i ≠ 0) (dt : R)
    (G : Fin n → Fin n → R) (hG : ∀ i j, G j i = -G i j)
    (A : Fin n → Fin n → R) (hA : ∀ i j, A j i = -A i j)
    (phi : Fin n → R) :
    sumFin (fun i => V i * mulesPhi V dt G A phi i) =
    sumFin (fun i => V i * phi i) := by
  have hcell : ∀ i : Fin n,
      V i * mulesPhi V dt G A phi i =
      V i * phi i - dt * sumFin (fun j =>
        upwindFlux G phi i j + mulesLimiter V dt G A phi i j * A i j) := by
    intro i
    unfold mulesPhi lowOrderPhi
    have hVi : V i ≠ 0 := hV i
    rw [sumFin_add]
    have hcancel : V i * (dt / V i) = dt := by grind
    have hlhs :
        V i * (phi i - dt / V i * sumFin (fun j => upwindFlux G phi i j) -
               dt / V i * sumFin (fun j => mulesLimiter V dt G A phi i j * A i j)) =
        V i * phi i - (V i * (dt / V i)) * (sumFin (fun j => upwindFlux G phi i j) +
               sumFin (fun j => mulesLimiter V dt G A phi i j * A i j)) := by grind
    rw [hlhs, hcancel]
  rw [sumFin_congr hcell, sumFin_sub, sumFin_mul_left]
  have hH_skew : ∀ i j : Fin n,
      (upwindFlux G phi j i + mulesLimiter V dt G A phi j i * A j i) =
      -(upwindFlux G phi i j + mulesLimiter V dt G A phi i j * A i j) := by
    intro i j
    rw [upwindFlux_skew hG phi i j, mulesLimiter_symm V dt G hA phi i j, hA i j]
    grind
  rw [skew_double_sum_zero _ hH_skew]
  grind

/-! ### Theorem B.2: Sharp Outflow CFL Boundedness & Discrete Maximum Principle -/

/-- Exact discrete maximum principle for low-order upwind VOF under the sharp
outflow CFL condition `Co_i^{out} = (Δt / V_i) ∑_j G^+_{ij} ≤ 1`:
if `∀ k, lo ≤ φ_k ≤ hi`, then `lo ≤ φ^L_i ≤ hi`. -/
theorem vof_low_order_dmp {n : Nat}
    (V : Fin n → R) (hV : ∀ i, 0 < V i) (dt : R) (hdt : 0 ≤ dt)
    (G : Fin n → Fin n → R) (hDivFree : ∀ i, sumFin (fun j => G i j) = 0)
    (phi : Fin n → R) (lo hi : R)
    (hPhi : ∀ k, lo ≤ phi k ∧ phi k ≤ hi)
    (i : Fin n)
    (hCFL : (dt / V i) * sumFin (fun j => posPart (G i j)) ≤ 1) :
    lo ≤ lowOrderPhi V dt G phi i ∧ lowOrderPhi V dt G phi i ≤ hi := by
  have hdtV_nn : 0 ≤ dt / V i := div_nonneg' hdt (le_of_lt' (hV i))
  -- From ∑_j G_{ij} = 0 and G_{ij} = G^+_{ij} - G^-_{ij}, deduce ∑_j G^-_{ij} = ∑_j G^+_{ij}.
  have hsum_eq : sumFin (fun j => negPart (G i j)) = sumFin (fun j => posPart (G i j)) := by
    have hdiff :
        sumFin (fun j => posPart (G i j)) - sumFin (fun j => negPart (G i j)) = 0 := by
      rw [← sumFin_sub]
      rw [sumFin_congr (g := fun j => G i j)]
      · exact hDivFree i
      · intro j; exact posPart_sub_negPart (G i j)
    grind
  -- Rewrite φ^L_i as a convex combination: (1 - Co) φ_i + ∑_j (dt/V_i * G^-_{ij}) φ_j
  have hconv :
      lowOrderPhi V dt G phi i =
      (1 - (dt / V i) * sumFin (fun j => posPart (G i j))) * phi i +
      (dt / V i) * sumFin (fun j => negPart (G i j) * phi j) := by
    unfold lowOrderPhi upwindFlux
    rw [sumFin_sub, sumFin_mul_right]
    grind
  rw [hconv]
  have h1c_nn : 0 ≤ 1 - (dt / V i) * sumFin (fun j => posPart (G i j)) := by grind
  have hlo_sum :
      lo * sumFin (fun j => negPart (G i j)) ≤
      sumFin (fun j => negPart (G i j) * phi j) := by
    rw [← sumFin_mul_left]
    apply sumFin_le_sumFin; intro j
    have hmul := mul_le_mul_of_nonneg_left (hPhi j).1 (negPart_nonneg (G i j))
    grind
  have hhi_sum :
      sumFin (fun j => negPart (G i j) * phi j) ≤
      hi * sumFin (fun j => negPart (G i j)) := by
    rw [← sumFin_mul_left]
    apply sumFin_le_sumFin; intro j
    have hmul := mul_le_mul_of_nonneg_left (hPhi j).2 (negPart_nonneg (G i j))
    grind
  constructor
  · have h1 := mul_le_mul_of_nonneg_left (hPhi i).1 h1c_nn
    have h2 := mul_le_mul_of_nonneg_left hlo_sum hdtV_nn
    rw [hsum_eq] at h2
    grind
  · have h1 := mul_le_mul_of_nonneg_left (hPhi i).2 h1c_nn
    have h2 := mul_le_mul_of_nonneg_left hhi_sum hdtV_nn
    rw [hsum_eq] at h2
    grind

/-- Theorem B.2: Sharp outflow CFL boundedness (`Co_i^{out} ≤ 1 ⇒ φ^L_i ∈ [0, 1]`). -/
theorem vof_low_order_bounded {n : Nat}
    (V : Fin n → R) (hV : ∀ i, 0 < V i) (dt : R) (hdt : 0 ≤ dt)
    (G : Fin n → Fin n → R) (hDivFree : ∀ i, sumFin (fun j => G i j) = 0)
    (phi : Fin n → R) (hPhi : ∀ k, 0 ≤ phi k ∧ phi k ≤ 1)
    (i : Fin n)
    (hCFL : (dt / V i) * sumFin (fun j => posPart (G i j)) ≤ 1) :
    0 ≤ lowOrderPhi V dt G phi i ∧ lowOrderPhi V dt G phi i ≤ 1 :=
  vof_low_order_dmp V hV dt hdt G hDivFree phi 0 1 hPhi i hCFL

/-! ### Theorem B.3: Strict Boundedness of Full Flux-Limited Compressive VOF (MULES) -/

private theorem cellRatio_nonneg {P Q : R} (hQ : 0 ≤ Q) : 0 ≤ cellRatio P Q := by
  unfold cellRatio
  split
  · rename_i hP
    exact le_minVal (le_of_lt' OrderedRing.zero_lt_one) (div_nonneg' hQ (le_of_lt' hP))
  · exact le_of_lt' OrderedRing.zero_lt_one

private theorem cellRatio_mul_le {P Q : R} (hPnn : 0 ≤ P) (hQnn : 0 ≤ Q) :
    cellRatio P Q * P ≤ Q := by
  unfold cellRatio
  split
  · rename_i hP
    have hle : minVal 1 (Q / P) ≤ Q / P := minVal_le_right 1 (Q / P)
    have hmul := mul_le_mul_of_nonneg_right hle (le_of_lt' hP)
    have hne : P ≠ 0 := ne_of_gt' hP
    have hcancel : Q / P * P = Q := by grind
    rw [hcancel] at hmul
    exact hmul
  · rename_i hnotP
    have hP0 : P = 0 := by
      rcases lt_or_eq_of_le' hPnn with hlt | heq
      · exact False.elim (hnotP hlt)
      · exact heq.symm
    rw [hP0]; grind

private theorem mulesLimiter_nonneg {n : Nat}
    (V : Fin n → R) (hV : ∀ k, 0 < V k) (dt : R) (hdt : 0 < dt)
    (G : Fin n → Fin n → R) (A : Fin n → Fin n → R) (phi : Fin n → R)
    (hLow : ∀ k, 0 ≤ lowOrderPhi V dt G phi k ∧ lowOrderPhi V dt G phi k ≤ 1)
    (i j : Fin n) :
    0 ≤ mulesLimiter V dt G A phi i j := by
  have hQ_p : ∀ k, 0 ≤ Qplus V dt (lowOrderPhi V dt G phi) k := fun k =>
    mul_nonneg' (div_nonneg' (le_of_lt' (hV k)) (le_of_lt' hdt)) (by have := (hLow k).2; grind)
  have hQ_m : ∀ k, 0 ≤ Qminus V dt (lowOrderPhi V dt G phi) k := fun k =>
    mul_nonneg' (div_nonneg' (le_of_lt' (hV k)) (le_of_lt' hdt)) (hLow k).1
  unfold mulesLimiter
  simp only []
  split
  · exact le_minVal (cellRatio_nonneg (hQ_m i)) (cellRatio_nonneg (hQ_p j))
  · split
    · exact le_minVal (cellRatio_nonneg (hQ_p i)) (cellRatio_nonneg (hQ_m j))
    · exact Std.IsPreorder.le_refl 0

/-- Theorem B.3: Under the sharp outflow CFL condition `Co_i^{out} ≤ 1`, the full
flux-limited compressive MULES VOF update guarantees strict boundedness
`0 ≤ φ_i^{new} ≤ 1` for EVERY cell `i` without sub-cycling! -/
theorem vof_mules_bounded {n : Nat}
    (V : Fin n → R) (hV : ∀ k, 0 < V k) (dt : R) (hdt : 0 < dt)
    (G : Fin n → Fin n → R) (hDivFree : ∀ k, sumFin (fun j => G k j) = 0)
    (A : Fin n → Fin n → R)
    (phi : Fin n → R) (hPhi : ∀ k, 0 ≤ phi k ∧ phi k ≤ 1)
    (hCFL : ∀ k, (dt / V k) * sumFin (fun j => posPart (G k j)) ≤ 1)
    (i : Fin n) :
    0 ≤ mulesPhi V dt G A phi i ∧ mulesPhi V dt G A phi i ≤ 1 := by
  have hLow : ∀ k, 0 ≤ lowOrderPhi V dt G phi k ∧ lowOrderPhi V dt G phi k ≤ 1 := fun k =>
    vof_low_order_bounded V hV dt (le_of_lt' hdt) G hDivFree phi hPhi k (hCFL k)
  let phiL := lowOrderPhi V dt G phi
  let Rp := cellRatio (Pplus A i) (Qplus V dt phiL i)
  let Rm := cellRatio (Pminus A i) (Qminus V dt phiL i)
  have hVi : 0 < V i := hV i
  have hdtV_pos : 0 < dt / V i := div_pos' hdt hVi
  have hQp_nn : 0 ≤ Qplus V dt phiL i :=
    mul_nonneg' (div_nonneg' (le_of_lt' hVi) (le_of_lt' hdt)) (by have := (hLow i).2; grind)
  have hQm_nn : 0 ≤ Qminus V dt phiL i :=
    mul_nonneg' (div_nonneg' (le_of_lt' hVi) (le_of_lt' hdt)) (hLow i).1
  have hPp_nn : 0 ≤ Pplus A i := sumFin_nonneg (fun j => negPart_nonneg (A i j))
  have hPm_nn : 0 ≤ Pminus A i := sumFin_nonneg (fun j => posPart_nonneg (A i j))
  -- Lower bound: ∑_j λ_{ij} A_{ij} ≤ R^-_i P^-_i ≤ Q^-_i = (V_i / dt) φ^L_i
  have hupper_flux :
      sumFin (fun j => mulesLimiter V dt G A phi i j * A i j) ≤ Qminus V dt phiL i := by
    have hstep1 :
        sumFin (fun j => mulesLimiter V dt G A phi i j * A i j) ≤
        sumFin (fun j => Rm * posPart (A i j)) := by
      apply sumFin_le_sumFin; intro j
      have hlam_nn := mulesLimiter_nonneg V hV dt hdt G A phi hLow i j
      by_cases hpos : 0 < A i j
      · have hposP : posPart (A i j) = A i j := by
          unfold posPart; split <;> grind
        have hlam_le : mulesLimiter V dt G A phi i j ≤ Rm := by
          unfold mulesLimiter
          simp only [hpos, ↓reduceIte]
          exact minVal_le_left _ _
        rw [hposP]
        exact mul_le_mul_of_nonneg_right hlam_le (le_of_lt' hpos)
      · have hA_le0 : A i j ≤ 0 := by grind
        have hposP : posPart (A i j) = 0 := by
          unfold posPart; split <;> grind
        rw [hposP]
        have hmul_le0 := mul_nonpos_of_nonneg_of_nonpos hlam_nn hA_le0
        grind
    have hstep2 : sumFin (fun j => Rm * posPart (A i j)) = Rm * Pminus A i :=
      sumFin_mul_left Rm (fun j => posPart (A i j))
    have hstep3 : Rm * Pminus A i ≤ Qminus V dt phiL i := cellRatio_mul_le hPm_nn hQm_nn
    grind
  -- Upper bound: -∑_j λ_{ij} A_{ij} ≤ R^+_i P^+_i ≤ Q^+_i = (V_i / dt) (1 - φ^L_i)
  have hlower_flux :
      -sumFin (fun j => mulesLimiter V dt G A phi i j * A i j) ≤ Qplus V dt phiL i := by
    rw [← sumFin_neg]
    have hstep1 :
        sumFin (fun j => -(mulesLimiter V dt G A phi i j * A i j)) ≤
        sumFin (fun j => Rp * negPart (A i j)) := by
      apply sumFin_le_sumFin; intro j
      have hlam_nn := mulesLimiter_nonneg V hV dt hdt G A phi hLow i j
      by_cases hneg : 0 < -A i j
      · have hnotpos : ¬(0 < A i j) := by grind
        have hnegP : negPart (A i j) = -A i j := by
          unfold negPart; split <;> grind
        have hlam_le : mulesLimiter V dt G A phi i j ≤ Rp := by
          unfold mulesLimiter
          simp only [hnotpos, hneg, ↓reduceIte]
          exact minVal_le_left _ _
        rw [hnegP]
        have hmul := mul_le_mul_of_nonneg_right hlam_le (le_of_lt' hneg)
        grind
      · have hA_ge0 : 0 ≤ A i j := by grind
        have hnegP : negPart (A i j) = 0 := by
          unfold negPart; split <;> grind
        rw [hnegP]
        have hmul_ge0 := mul_nonneg' hlam_nn hA_ge0
        grind
    have hstep2 : sumFin (fun j => Rp * negPart (A i j)) = Rp * Pplus A i :=
      sumFin_mul_left Rp (fun j => negPart (A i j))
    have hstep3 : Rp * Pplus A i ≤ Qplus V dt phiL i := cellRatio_mul_le hPp_nn hQp_nn
    grind
  -- Convert flux bounds into `0 ≤ mulesPhi ≤ 1`.
  have hVne : V i ≠ 0 := ne_of_gt' hVi
  have hdtne : dt ≠ 0 := ne_of_gt' hdt
  unfold mulesPhi
  constructor
  · have hmul := mul_le_mul_of_nonneg_left hupper_flux (le_of_lt' hdtV_pos)
    have hcancel : (dt / V i) * Qminus V dt phiL i = phiL i := by
      unfold Qminus; grind
    rw [hcancel] at hmul
    grind
  · have hmul := mul_le_mul_of_nonneg_left hlower_flux (le_of_lt' hdtV_pos)
    have hcancel : (dt / V i) * Qplus V dt phiL i = 1 - phiL i := by
      unfold Qplus; grind
    rw [hcancel] at hmul
    grind

end VOFTheorems

end OpenMoldLean.VOF
