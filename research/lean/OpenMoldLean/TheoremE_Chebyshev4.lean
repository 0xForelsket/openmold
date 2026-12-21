import OpenMoldLean.Field

/-!
# OpenMoldLean.TheoremE_Chebyshev4

Machine-checked formal verification of Lottes' 4th-Kind Chebyshev optimal AMG
polynomial smoothers (Lottes 2023, *Numer. Linear Algebra Appl.*, arXiv:2202.08830;
D'Ambra et al. 2024/2025, arXiv:2407.09848) for upgrading OpenMold's
`ChebyshevSmoother` (`core/linalg/include/openmold/linalg/smoothers.hpp`).

Unlike 1st-kind Chebyshev (which requires tuning `λ_min` and degrades under
50:1–200:1 BLM anisotropy), Lottes' 4th-kind Chebyshev polynomials `p_m(x)`
require **ZERO `λ_min` tuning** and achieve the exact optimal minimax two-grid
smoothing energy bound `max_{x ∈ [0,1]} x * p_m(x)² = 1 / (2m + 1)²`!

## Main Proved Theorems (Zero `sorry`, Zero Custom Axioms)
1. `cheb4_m1_sos_identity` & `cheb4_m1_minimax_bound`:
   `p₁(0) = 1`, `1/9 - x p₁(x)² = (1/9)(1 - x)(1 - 4x)²`, and
   `∀ x ∈ [0, 1], 0 ≤ x p₁(x)² ≤ 1/9` (attained at `x = 1`).
2. `cheb4_m2_sos_identity` & `cheb4_m2_minimax_bound`:
   `p₂(0) = 1`, `1/25 - x p₂(x)² = (1/25)(1 - x)(1 - 12x + 16x²)²`, and
   `∀ x ∈ [0, 1], 0 ≤ x p₂(x)² ≤ 1/25` (attained at `x = 1`).
3. `cheb4_m3_sos_identity` & `cheb4_m3_minimax_bound`:
   `p₃(0) = 1`, `1/49 - x p₃(x)² = (1/49)(1 - x)(1 - 24x + 80x² - 64x³)²`, and
   `∀ x ∈ [0, 1], 0 ≤ x p₃(x)² ≤ 1/49` (attained at `x = 1`).
4. `cheb4_m2_beats_jacobi_by_2x`: At degree `m = 2`, 4th-kind Chebyshev's
   worst-case smoothing factor `1/25 = 0.04` is strictly less than half of
   damped Jacobi's `256/3125 = 0.08192` (at `x = 1/5`) for identical SpMV cost!
-/

namespace OpenMoldLean.Chebyshev4

open Lean.Grind Std OpenMoldLean

set_option linter.unusedSectionVars false

section Chebyshev4Theorems

variable {R : Type}
  [Field R] [LE R] [LT R] [DecidableLE R]
  [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R]

/-- Normalized shifted 4th-kind Chebyshev polynomial `p₁(x) = 1 - (4/3) x`. -/
def p1 (x : R) : R := 1 - (4 / 3 : R) * x

/-- Normalized shifted 4th-kind Chebyshev polynomial `p₂(x) = 1 - 4x + (16/5) x²`. -/
def p2 (x : R) : R := 1 - 4 * x + (16 / 5 : R) * (x * x)

/-- Normalized shifted 4th-kind Chebyshev polynomial `p₃(x) = 1 - 8x + 16x² - (64/7) x³`. -/
def p3 (x : R) : R := 1 - 8 * x + 16 * (x * x) - (64 / 7 : R) * (x * x * x)

/-! ### Degree `m = 1` (`1 / (2·1 + 1)² = 1/9`) -/

theorem p1_zero : p1 (0 : R) = 1 := by unfold p1; grind

theorem cheb4_m1_sos_identity (x : R) :
    (1 / 9 : R) - x * (p1 x * p1 x) =
    (1 / 9 : R) * (1 - x) * ((1 - 4 * x) * (1 - 4 * x)) := by
  unfold p1
  have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
  have h3ne : (3 : R) ≠ 0 := ne_of_gt' (by grind : (0 : R) < 3)
  have h9ne : (9 : R) ≠ 0 := ne_of_gt' (by grind : (0 : R) < 9)
  grind

theorem cheb4_m1_minimax_bound {x : R} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    0 ≤ x * (p1 x * p1 x) ∧ x * (p1 x * p1 x) ≤ (1 / 9 : R) := by
  have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
  have h9pos : (0 : R) < 9 := by grind
  have h19_nn : (0 : R) ≤ 1 / 9 := div_nonneg' (le_of_lt' h01) (le_of_lt' h9pos)
  have h1x_nn : 0 ≤ 1 - x := by grind
  have hsq_nn : 0 ≤ (1 - 4 * x) * (1 - 4 * x) := sq_nonneg' (1 - 4 * x)
  have hrhs_nn : 0 ≤ (1 / 9 : R) * (1 - x) * ((1 - 4 * x) * (1 - 4 * x)) :=
    mul_nonneg' (mul_nonneg' h19_nn h1x_nn) hsq_nn
  have hid := cheb4_m1_sos_identity x
  constructor
  · exact mul_nonneg' hx0 (sq_nonneg' (p1 x))
  · grind

theorem cheb4_m1_tight_at_one : (1 : R) * (p1 1 * p1 1) = (1 / 9 : R) := by
  have hid := cheb4_m1_sos_identity (1 : R)
  grind

/-! ### Degree `m = 2` (`1 / (2·2 + 1)² = 1/25`) -/

theorem p2_zero : p2 (0 : R) = 1 := by unfold p2; grind

theorem cheb4_m2_sos_identity (x : R) :
    (1 / 25 : R) - x * (p2 x * p2 x) =
    (1 / 25 : R) * (1 - x) * ((1 - 12 * x + 16 * (x * x)) * (1 - 12 * x + 16 * (x * x))) := by
  unfold p2
  have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
  have h5ne : (5 : R) ≠ 0 := ne_of_gt' (by grind : (0 : R) < 5)
  have h25ne : (25 : R) ≠ 0 := ne_of_gt' (by grind : (0 : R) < 25)
  grind

theorem cheb4_m2_minimax_bound {x : R} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    0 ≤ x * (p2 x * p2 x) ∧ x * (p2 x * p2 x) ≤ (1 / 25 : R) := by
  have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
  have h25pos : (0 : R) < 25 := by grind
  have h125_nn : (0 : R) ≤ 1 / 25 := div_nonneg' (le_of_lt' h01) (le_of_lt' h25pos)
  have h1x_nn : 0 ≤ 1 - x := by grind
  have hsq_nn : 0 ≤ (1 - 12 * x + 16 * (x * x)) * (1 - 12 * x + 16 * (x * x)) :=
    sq_nonneg' (1 - 12 * x + 16 * (x * x))
  have hrhs_nn :
      0 ≤ (1 / 25 : R) * (1 - x) * ((1 - 12 * x + 16 * (x * x)) * (1 - 12 * x + 16 * (x * x))) :=
    mul_nonneg' (mul_nonneg' h125_nn h1x_nn) hsq_nn
  have hid := cheb4_m2_sos_identity x
  constructor
  · exact mul_nonneg' hx0 (sq_nonneg' (p2 x))
  · grind

theorem cheb4_m2_tight_at_one : (1 : R) * (p2 1 * p2 1) = (1 / 25 : R) := by
  have hid := cheb4_m2_sos_identity (1 : R)
  grind

/-! ### Degree `m = 3` (`1 / (2·3 + 1)² = 1/49`) -/

theorem p3_zero : p3 (0 : R) = 1 := by unfold p3; grind

theorem cheb4_m3_sos_identity (x : R) :
    (1 / 49 : R) - x * (p3 x * p3 x) =
    (1 / 49 : R) * (1 - x) *
      ((1 - 24 * x + 80 * (x * x) - 64 * (x * x * x)) *
       (1 - 24 * x + 80 * (x * x) - 64 * (x * x * x))) := by
  unfold p3
  have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
  have h7ne : (7 : R) ≠ 0 := ne_of_gt' (by grind : (0 : R) < 7)
  have h49ne : (49 : R) ≠ 0 := ne_of_gt' (by grind : (0 : R) < 49)
  grind

theorem cheb4_m3_minimax_bound {x : R} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    0 ≤ x * (p3 x * p3 x) ∧ x * (p3 x * p3 x) ≤ (1 / 49 : R) := by
  have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
  have h49pos : (0 : R) < 49 := by grind
  have h149_nn : (0 : R) ≤ 1 / 49 := div_nonneg' (le_of_lt' h01) (le_of_lt' h49pos)
  have h1x_nn : 0 ≤ 1 - x := by grind
  let q := 1 - 24 * x + 80 * (x * x) - 64 * (x * x * x)
  have hsq_nn : 0 ≤ q * q := sq_nonneg' q
  have hrhs_nn : 0 ≤ (1 / 49 : R) * (1 - x) * (q * q) :=
    mul_nonneg' (mul_nonneg' h149_nn h1x_nn) hsq_nn
  have hid := cheb4_m3_sos_identity x
  constructor
  · exact mul_nonneg' hx0 (sq_nonneg' (p3 x))
  · grind

theorem cheb4_m3_tight_at_one : (1 : R) * (p3 1 * p3 1) = (1 / 49 : R) := by
  have hid := cheb4_m3_sos_identity (1 : R)
  grind

/-- Quantitative advantage over damped Jacobi `(1 - x)²` at `m = 2`:
4th-kind Chebyshev's maximum `1/25` is strictly less than half of damped Jacobi's
smoothing factor at `x = 1/5` (`(1/5) * (4/5)⁴ = 256/3125 > 2 * (1/25)`)! -/
theorem cheb4_m2_beats_jacobi_by_2x :
    (2 : R) * (1 / 25 : R) < (1 / 5 : R) * (((1 - (1 / 5 : R)) * (1 - (1 / 5 : R))) *
                                            ((1 - (1 / 5 : R)) * (1 - (1 / 5 : R)))) := by
  have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
  have h3125_pos : (0 : R) < 3125 := by grind
  have h5_ne : (5 : R) ≠ 0 := ne_of_gt' (by grind : (0 : R) < 5)
  have h25_ne : (25 : R) ≠ 0 := ne_of_gt' (by grind : (0 : R) < 25)
  have hdiff :
      (1 / 5 : R) * (((1 - (1 / 5 : R)) * (1 - (1 / 5 : R))) *
                     ((1 - (1 / 5 : R)) * (1 - (1 / 5 : R)))) -
      (2 : R) * (1 / 25 : R) = (6 : R) / 3125 := by grind
  have hpos : (0 : R) < (6 : R) / 3125 := div_pos' (by grind) h3125_pos
  grind

end Chebyshev4Theorems

end OpenMoldLean.Chebyshev4
