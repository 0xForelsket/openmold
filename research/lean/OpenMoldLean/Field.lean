/-!
# OpenMoldLean.Field

Ordered field foundations, finite summation (`sumFin`) over `Fin n`, and the
characterizing exponential ordered field typeclass (`ExpOrderedField`) used to
machine-verify OpenMold's numerical analysis theorems with zero `sorry` and zero
custom axioms.

Every theorem proved over `[Lean.Grind.Field R] [LE R] [LT R] [DecidableLE R]
[Std.IsLinearOrder R] [Std.LawfulOrderLT R] [Lean.Grind.OrderedRing R]` holds
universally for both exact rationals `ℚ` and real numbers `ℝ`.
-/

namespace OpenMoldLean

open Lean.Grind Std

set_option linter.unusedSectionVars false

section OrderedFieldLemmas

variable {R : Type}
  [Field R] [LE R] [LT R] [DecidableLE R]
  [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R]

theorem lt_of_le_of_ne' {a b : R} (hle : a ≤ b) (hne : a ≠ b) : a < b := by
  rw [Std.LawfulOrderLT.lt_iff]
  exact ⟨hle, fun hba => hne (Std.IsPartialOrder.le_antisymm a b hle hba)⟩

theorem le_of_lt' {a b : R} (hlt : a < b) : a ≤ b :=
  ((Std.LawfulOrderLT.lt_iff a b).mp hlt).1

theorem ne_of_lt' {a b : R} (hlt : a < b) : a ≠ b := by
  intro heq
  subst heq
  exact ((Std.LawfulOrderLT.lt_iff a a).mp hlt).2 (Std.IsPreorder.le_refl a)

theorem ne_of_gt' {a b : R} (hlt : b < a) : a ≠ b :=
  (ne_of_lt' hlt).symm

theorem lt_or_eq_of_le' {a b : R} (hle : a ≤ b) : a < b ∨ a = b := by
  by_cases h : a = b
  · exact Or.inr h
  · exact Or.inl (lt_of_le_of_ne' hle h)

theorem mul_le_mul_of_nonneg_left {a b c : R} (hab : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  rcases lt_or_eq_of_le' hc with hc_pos | hc_zero
  · rcases lt_or_eq_of_le' hab with hab_lt | hab_eq
    · exact le_of_lt' (OrderedRing.mul_lt_mul_of_pos_left hab_lt hc_pos)
    · subst hab_eq; exact Std.IsPreorder.le_refl _
  · rw [← hc_zero]; grind

theorem mul_le_mul_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  have h := mul_le_mul_of_nonneg_left hab hc
  have h1 : c * a = a * c := by grind
  have h2 : c * b = b * c := by grind
  rw [h1, h2] at h
  exact h

theorem mul_nonneg' {a b : R} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have h := mul_le_mul_of_nonneg_left hb ha
  have h0 : a * 0 = 0 := by grind
  rw [h0] at h
  exact h

theorem mul_pos' {a b : R} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h := OrderedRing.mul_lt_mul_of_pos_left hb ha
  have h0 : a * 0 = 0 := by grind
  rw [h0] at h
  exact h

theorem mul_nonpos_of_nonneg_of_nonpos {a b : R} (ha : 0 ≤ a) (hb : b ≤ 0) : a * b ≤ 0 := by
  have h := mul_le_mul_of_nonneg_left hb ha
  have h0 : a * 0 = 0 := by grind
  rw [h0] at h
  exact h

theorem mul_nonpos_of_nonpos_of_nonneg {a b : R} (ha : a ≤ 0) (hb : 0 ≤ b) : a * b ≤ 0 := by
  have h := mul_le_mul_of_nonneg_right ha hb
  have h0 : 0 * b = 0 := by grind
  rw [h0] at h
  exact h

theorem mul_nonneg_of_nonpos_of_nonpos {a b : R} (ha : a ≤ 0) (hb : b ≤ 0) : 0 ≤ a * b := by
  have hna : 0 ≤ -a := by grind
  have hnb : 0 ≤ -b := by grind
  have h := mul_nonneg' hna hnb
  have heq : (-a) * (-b) = a * b := by grind
  rw [heq] at h
  exact h

theorem sq_nonneg' (a : R) : 0 ≤ a * a := by
  rcases Std.IsLinearPreorder.le_total (0 : R) a with ha | ha
  · exact mul_nonneg' ha ha
  · exact mul_nonneg_of_nonpos_of_nonpos ha ha

theorem sq_pos_of_ne_zero {a : R} (ha : a ≠ 0) : 0 < a * a := by
  rcases Std.IsLinearPreorder.le_total (0 : R) a with h | h
  · exact mul_pos' (lt_of_le_of_ne' h ha.symm) (lt_of_le_of_ne' h ha.symm)
  · have hna : 0 < -a := by
      have h1 : 0 ≤ -a := by grind
      have h2 : (0 : R) ≠ -a := by intro heq; apply ha; grind
      exact lt_of_le_of_ne' h1 h2
    have hpos := mul_pos' hna hna
    have heq : (-a) * (-a) = a * a := by grind
    rw [heq] at hpos
    exact hpos

theorem inv_pos' {a : R} (ha : 0 < a) : 0 < a⁻¹ := by
  rcases Std.IsLinearPreorder.le_total a⁻¹ 0 with hle | hge
  · exfalso
    have hmul : a * a⁻¹ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (le_of_lt' ha) hle
    have h1 : a * a⁻¹ = 1 := Field.mul_inv_cancel (ne_of_gt' ha)
    rw [h1] at hmul
    have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
    exact ((Std.LawfulOrderLT.lt_iff (0 : R) 1).mp h01).2 hmul
  · refine lt_of_le_of_ne' hge ?_
    intro hzero
    have h1 : a * a⁻¹ = 1 := Field.mul_inv_cancel (ne_of_gt' ha)
    rw [← hzero] at h1
    have h0 : a * 0 = 0 := by grind
    rw [h0] at h1
    exact Field.zero_ne_one h1

theorem inv_nonneg' {a : R} (ha : 0 ≤ a) : 0 ≤ a⁻¹ := by
  rcases lt_or_eq_of_le' ha with hpos | hzero
  · exact le_of_lt' (inv_pos' hpos)
  · rw [← hzero, Field.inv_zero]; exact Std.IsPreorder.le_refl 0

theorem div_pos' {a b : R} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Field.div_eq_mul_inv]
  exact mul_pos' ha (inv_pos' hb)

theorem div_nonneg' {a b : R} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a / b := by
  rw [Field.div_eq_mul_inv]
  exact mul_nonneg' ha (inv_nonneg' hb)

theorem div_le_iff' {a b c : R} (hb : 0 < b) : a / b ≤ c ↔ a ≤ c * b := by
  constructor
  · intro h
    have hmul := mul_le_mul_of_nonneg_right h (le_of_lt' hb)
    have hcancel : a / b * b = a := by
      have hne : b ≠ 0 := ne_of_gt' hb
      grind
    rw [hcancel] at hmul
    exact hmul
  · intro h
    have hmul := mul_le_mul_of_nonneg_right h (le_of_lt' (inv_pos' hb))
    have hcancel : c * b * b⁻¹ = c := by
      have hne : b ≠ 0 := ne_of_gt' hb
      grind
    rw [hcancel, ← Field.div_eq_mul_inv] at hmul
    exact hmul

theorem le_div_iff' {a b c : R} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  constructor
  · intro h
    have hmul := mul_le_mul_of_nonneg_right h (le_of_lt' hc)
    have hcancel : b / c * c = b := by
      have hne : c ≠ 0 := ne_of_gt' hc
      grind
    rw [hcancel] at hmul
    exact hmul
  · intro h
    have hmul := mul_le_mul_of_nonneg_right h (le_of_lt' (inv_pos' hc))
    have hcancel : a * c * c⁻¹ = a := by
      have hne : c ≠ 0 := ne_of_gt' hc
      grind
    rw [hcancel, ← Field.div_eq_mul_inv] at hmul
    exact hmul

theorem div_lt_iff' {a b c : R} (hb : 0 < b) : a / b < c ↔ a < c * b := by
  constructor
  · intro h
    have hmul := OrderedRing.mul_lt_mul_of_pos_right h hb
    have hcancel : a / b * b = a := by
      have hne : b ≠ 0 := ne_of_gt' hb
      grind
    rw [hcancel] at hmul
    exact hmul
  · intro h
    have hmul := OrderedRing.mul_lt_mul_of_pos_right h (inv_pos' hb)
    have hcancel : c * b * b⁻¹ = c := by
      have hne : b ≠ 0 := ne_of_gt' hb
      grind
    rw [hcancel, ← Field.div_eq_mul_inv] at hmul
    exact hmul

theorem div_le_div_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : 0 ≤ c) : a / c ≤ b / c := by
  rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv]
  exact mul_le_mul_of_nonneg_right hab (inv_nonneg' hc)

theorem one_div_le_one_div_of_le {a b : R} (ha : 0 < a) (hab : a ≤ b) : 1 / b ≤ 1 / a := by
  have hb : 0 < b := by grind
  rw [div_le_iff' hb]
  have hmul := mul_le_mul_of_nonneg_left hab (le_of_lt' (inv_pos' ha))
  have hne : a ≠ 0 := ne_of_gt' ha
  have hl : a⁻¹ * a = 1 := by grind
  have hr : a⁻¹ * b = 1 / a * b := by grind
  rw [hl, hr] at hmul
  exact hmul

/-- Exact absolute value in a linearly ordered field. -/
def absVal (x : R) : R := if 0 ≤ x then x else -x

theorem absVal_nonneg (x : R) : 0 ≤ absVal x := by
  unfold absVal
  split <;> grind

theorem absVal_of_nonneg {x : R} (hx : 0 ≤ x) : absVal x = x := by
  unfold absVal; simp [hx]

theorem absVal_of_nonpos {x : R} (hx : x ≤ 0) : absVal x = -x := by
  unfold absVal
  split
  · rename_i h
    have heq : x = 0 := Std.IsPartialOrder.le_antisymm x 0 hx h
    rw [heq]; grind
  · rfl

theorem absVal_zero : absVal (0 : R) = 0 :=
  absVal_of_nonneg (Std.IsPreorder.le_refl 0)

theorem absVal_neg (x : R) : absVal (-x) = absVal x := by
  rcases Std.IsLinearPreorder.le_total (0 : R) x with hx | hx
  · rw [absVal_of_nonneg hx, absVal_of_nonpos (by grind)]; grind
  · rw [absVal_of_nonpos hx, absVal_of_nonneg (by grind)]

theorem le_absVal_self (x : R) : x ≤ absVal x := by
  unfold absVal; split <;> grind

theorem neg_le_absVal_self (x : R) : -x ≤ absVal x := by
  unfold absVal; split <;> grind

theorem absVal_le {x y : R} : absVal x ≤ y ↔ -y ≤ x ∧ x ≤ y := by
  unfold absVal
  split <;> constructor <;> intro h <;> grind

theorem absVal_add_le (x y : R) : absVal (x + y) ≤ absVal x + absVal y := by
  rw [absVal_le]
  have hx1 := le_absVal_self x
  have hx2 := neg_le_absVal_self x
  have hy1 := le_absVal_self y
  have hy2 := neg_le_absVal_self y
  grind

theorem absVal_mul (x y : R) : absVal (x * y) = absVal x * absVal y := by
  rcases Std.IsLinearPreorder.le_total (0 : R) x with hx | hx <;>
  rcases Std.IsLinearPreorder.le_total (0 : R) y with hy | hy
  · rw [absVal_of_nonneg hx, absVal_of_nonneg hy, absVal_of_nonneg (mul_nonneg' hx hy)]
  · rw [absVal_of_nonneg hx, absVal_of_nonpos hy,
        absVal_of_nonpos (mul_nonpos_of_nonneg_of_nonpos hx hy)]
    grind
  · rw [absVal_of_nonpos hx, absVal_of_nonneg hy,
        absVal_of_nonpos (mul_nonpos_of_nonpos_of_nonneg hx hy)]
    grind
  · rw [absVal_of_nonpos hx, absVal_of_nonpos hy,
        absVal_of_nonneg (mul_nonneg_of_nonpos_of_nonpos hx hy)]
    grind

end OrderedFieldLemmas

/-! ## Exact Finite Summation over `Fin n` -/

section SumFin

variable {R : Type}
  [Field R] [LE R] [LT R] [DecidableLE R]
  [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R]

/-- Finite sum `∑_{i : Fin n} f i` defined recursively by peeling off the last index. -/
def sumFin : {n : Nat} → (Fin n → R) → R
  | 0, _ => 0
  | n + 1, f => sumFin (fun i : Fin n => f i.castSucc) + f (Fin.last n)

@[simp]
theorem sumFin_zero (f : Fin 0 → R) : sumFin f = 0 := rfl

theorem sumFin_succ {n : Nat} (f : Fin (n + 1) → R) :
    sumFin f = sumFin (fun i : Fin n => f i.castSucc) + f (Fin.last n) := rfl

theorem sumFin_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin_succ]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

theorem sumFin_const_zero (n : Nat) : sumFin (fun _ : Fin n => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin_succ]
    rw [ih]; grind

theorem sumFin_add {n : Nat} (f g : Fin n → R) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction n with
  | zero => simp only [sumFin_zero]; grind
  | succ k ih =>
    simp only [sumFin_succ]
    rw [ih]; grind

theorem sumFin_neg {n : Nat} (f : Fin n → R) :
    sumFin (fun i => -f i) = -sumFin f := by
  induction n with
  | zero => simp only [sumFin_zero]; grind
  | succ k ih =>
    simp only [sumFin_succ]
    rw [ih]; grind

theorem sumFin_sub {n : Nat} (f g : Fin n → R) :
    sumFin (fun i => f i - g i) = sumFin f - sumFin g := by
  induction n with
  | zero => simp only [sumFin_zero]; grind
  | succ k ih =>
    simp only [sumFin_succ]
    rw [ih]; grind

theorem sumFin_mul_left {n : Nat} (c : R) (f : Fin n → R) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  induction n with
  | zero => simp only [sumFin_zero]; grind
  | succ k ih =>
    simp only [sumFin_succ]
    rw [ih]; grind

theorem sumFin_mul_right {n : Nat} (f : Fin n → R) (c : R) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  induction n with
  | zero => simp only [sumFin_zero]; grind
  | succ k ih =>
    simp only [sumFin_succ]
    rw [ih]; grind

theorem sumFin_nonneg {n : Nat} {f : Fin n → R} (hf : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin f := by
  induction n with
  | zero => exact Std.IsPreorder.le_refl 0
  | succ k ih =>
    simp only [sumFin_succ]
    have h1 := ih (fun i => hf i.castSucc)
    have h2 := hf (Fin.last k)
    grind

theorem sumFin_le_sumFin {n : Nat} {f g : Fin n → R} (h : ∀ i, f i ≤ g i) :
    sumFin f ≤ sumFin g := by
  induction n with
  | zero => exact Std.IsPreorder.le_refl 0
  | succ k ih =>
    simp only [sumFin_succ]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h (Fin.last k)
    grind

theorem sumFin_abs_le {n : Nat} (f : Fin n → R) :
    absVal (sumFin f) ≤ sumFin (fun i => absVal (f i)) := by
  induction n with
  | zero => simp only [sumFin_zero, absVal_zero]; exact Std.IsPreorder.le_refl 0
  | succ k ih =>
    simp only [sumFin_succ]
    have htri := absVal_add_le (sumFin (fun i : Fin k => f i.castSucc)) (f (Fin.last k))
    have hih := ih (fun i : Fin k => f i.castSucc)
    grind

/-- Partition a finite sum by any decidable predicate `p`. -/
theorem sumFin_split {n : Nat} (p : Fin n → Prop) [DecidablePred p] (f : Fin n → R) :
    sumFin f =
      sumFin (fun i => if p i then f i else 0) +
      sumFin (fun i => if p i then 0 else f i) := by
  rw [← sumFin_add]
  apply sumFin_congr
  intro i
  by_cases hi : p i <;> simp [hi] <;> grind

private theorem fin_castSucc_ne_last {k : Nat} (j : Fin k) : j.castSucc ≠ Fin.last k := by
  intro h
  have hv := congrArg Fin.val h
  simp [Fin.castSucc, Fin.last] at hv
  omega

/-- Kronecker delta summation: summing `if j = i then v else 0` over `j : Fin n` equals `v`. -/
theorem sumFin_ite_eq {n : Nat} (i : Fin n) (v : R) :
    sumFin (fun j : Fin n => if j = i then v else 0) = v := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    simp only [sumFin_succ]
    by_cases hlast : i = Fin.last k
    · subst hlast
      have hzero : sumFin (fun j : Fin k => if j.castSucc = Fin.last k then v else 0) = 0 := by
        rw [sumFin_congr (g := fun _ => (0 : R))]
        · exact sumFin_const_zero k
        · intro j
          have hne : j.castSucc ≠ Fin.last k := fin_castSucc_ne_last j
          simp [hne]
      rw [hzero]
      simp; grind
    · have hi_lt : i.val < k := by
        have hlt := i.isLt
        have hne : i.val ≠ k := fun h => hlast (Fin.ext h)
        omega
      let i' : Fin k := ⟨i.val, hi_lt⟩
      have hi_eq : i = i'.castSucc := Fin.ext rfl
      rw [hi_eq]
      have hcast : ∀ j : Fin k, (j.castSucc = i'.castSucc) ↔ (j = i') := by
        intro j; constructor <;> intro h
        · exact Fin.ext (by simpa [Fin.castSucc] using congrArg Fin.val h)
        · subst h; rfl
      have hne_last : Fin.last k ≠ i'.castSucc := (fin_castSucc_ne_last i').symm
      simp only [hne_last, ↓reduceIte]
      have hcongr :
          sumFin (fun j : Fin k => if j.castSucc = i'.castSucc then v else 0) =
          sumFin (fun j : Fin k => if j = i' then v else 0) := by
        apply sumFin_congr
        intro j
        by_cases hj : j = i'
        · subst hj; simp
        · have hne : j.castSucc ≠ i'.castSucc := fun h => hj ((hcast j).mp h)
          simp [hj, hne]
      rw [hcongr, ih i']
      grind

/-- Kronecker delta summation with reversed equality (`i = j`). -/
theorem sumFin_ite_eq' {n : Nat} (i : Fin n) (v : R) :
    sumFin (fun j : Fin n => if i = j then v else 0) = v := by
  rw [sumFin_congr (g := fun j : Fin n => if j = i then v else 0)]
  · exact sumFin_ite_eq i v
  · intro j
    by_cases h : j = i
    · subst h; simp
    · have h' : i ≠ j := Ne.symm h
      simp [h, h']

/-- Finite Fubini theorem: swapping nested `sumFin` summations. -/
theorem sumFin_swap {m n : Nat} (f : Fin m → Fin n → R) :
    sumFin (fun i : Fin m => sumFin (fun j : Fin n => f i j)) =
    sumFin (fun j : Fin n => sumFin (fun i : Fin m => f i j)) := by
  induction m with
  | zero =>
    simp only [sumFin_zero]
    symm
    exact sumFin_const_zero n
  | succ k ih =>
    simp only [sumFin_succ]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumFin_add]

end SumFin

/-! ## Exponential Ordered Field Typeclass -/

/--
An ordered field equipped with an exponential homomorphism `exp : R → R`
satisfying the four characterizing analytic properties of `ℝ`'s exponential
function:
1. `exp 0 = 1`
2. `exp (a + b) = exp a * exp b` (semigroup / Volterra hereditary identity)
3. `0 < exp x` (strict positivity)
4. `1 + x ≤ exp x` (tangent-line convexity bound)

Note: This is a parameterized typeclass, NOT a global Lean axiom; `#print axioms`
on all downstream theorems uses only standard Lean kernel axioms.
-/
class ExpOrderedField (R : Type)
    [Field R] [LE R] [LT R] [DecidableLE R]
    [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R] where
  exp : R → R
  exp_zero : exp 0 = 1
  exp_add : ∀ a b : R, exp (a + b) = exp a * exp b
  exp_pos : ∀ x : R, 0 < exp x
  one_add_lt_exp : ∀ {x : R}, x ≠ 0 → 1 + x < exp x

section ExpLemmas

variable {R : Type}
  [Field R] [LE R] [LT R] [DecidableLE R]
  [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R]
  [ExpOrderedField R]

open ExpOrderedField

theorem one_add_le_exp (x : R) : 1 + x ≤ exp x := by
  by_cases hx : x = 0
  · subst hx; rw [exp_zero]; grind
  · exact le_of_lt' (one_add_lt_exp hx)

theorem exp_neg (x : R) : exp (-x) = (exp x)⁻¹ := by
  have h1 : exp x * exp (-x) = 1 := by
    rw [← exp_add]
    have h0 : x + -x = 0 := by grind
    rw [h0, exp_zero]
  have hne : exp x ≠ 0 := ne_of_gt' (exp_pos x)
  have h2 : (exp x)⁻¹ * (exp x * exp (-x)) = (exp x)⁻¹ * 1 := congrArg ((exp x)⁻¹ * ·) h1
  grind

theorem exp_sub (a b : R) : exp (a - b) = exp a / exp b := by
  have heq : a - b = a + -b := by grind
  rw [heq, exp_add, exp_neg, Field.div_eq_mul_inv]

theorem one_lt_exp_of_pos {x : R} (hx : 0 < x) : (1 : R) < exp x := by
  have h := one_add_le_exp x
  grind

theorem one_le_exp_of_nonneg {x : R} (hx : 0 ≤ x) : (1 : R) ≤ exp x := by
  have h := one_add_le_exp x
  grind

theorem exp_neg_lt_one {x : R} (hx : 0 < x) : exp (-x) < 1 := by
  rw [exp_neg]
  have hpos : 0 < exp x := exp_pos x
  have hgt : 1 < exp x := one_lt_exp_of_pos hx
  have hdiv : (1 : R) / exp x < 1 := by
    rw [div_lt_iff' hpos]
    grind
  have heq : (exp x)⁻¹ = 1 / exp x := by grind
  rw [heq]
  exact hdiv

theorem exp_neg_le_one {x : R} (hx : 0 ≤ x) : exp (-x) ≤ 1 := by
  rcases lt_or_eq_of_le' hx with hpos | hzero
  · exact le_of_lt' (exp_neg_lt_one hpos)
  · rw [← hzero]
    have h0 : -(0 : R) = 0 := by grind
    rw [h0, exp_zero]
    exact Std.IsPreorder.le_refl 1

theorem exp_neg_pos (x : R) : 0 < exp (-x) := exp_pos (-x)

theorem one_sub_exp_neg_pos {x : R} (hx : 0 < x) : 0 < 1 - exp (-x) := by
  have h := exp_neg_lt_one hx
  grind

theorem one_sub_exp_neg_nonneg {x : R} (hx : 0 ≤ x) : 0 ≤ 1 - exp (-x) := by
  have h := exp_neg_le_one hx
  grind

theorem one_sub_exp_neg_le (x : R) : 1 - exp (-x) ≤ x := by
  have h := one_add_le_exp (-x)
  grind

/-- Exact comparison between exponential decay `exp (-x)` and Backward Euler amplification
`1 / (1 + x)` for all `x ≥ 0`: Backward Euler ALWAYS over-estimates stress retention. -/
theorem exp_neg_le_inv_one_add {x : R} (hx : 0 ≤ x) : exp (-x) ≤ 1 / (1 + x) := by
  have h1x_pos : (0 : R) < 1 + x := by
    have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
    grind
  have hle : 1 + x ≤ exp x := one_add_le_exp x
  have hinv := one_div_le_one_div_of_le h1x_pos hle
  rw [exp_neg]
  have heq : (exp x)⁻¹ = 1 / exp x := by grind
  rw [heq]
  exact hinv

theorem exp_mono {a b : R} (hab : a ≤ b) : exp a ≤ exp b := by
  have hba : 0 ≤ b - a := by grind
  have h1 : 1 ≤ exp (b - a) := one_le_exp_of_nonneg hba
  have hmul := mul_le_mul_of_nonneg_left h1 (le_of_lt' (exp_pos a))
  have hadd : exp a * exp (b - a) = exp b := by
    rw [← exp_add]
    have : a + (b - a) = b := by grind
    rw [this]
  grind

end ExpLemmas

end OpenMoldLean
