import OpenMoldLean.Field

/-!
# OpenMoldLean.TheoremC_Prony

Machine-checked formal verification of OpenMold's exact `O(1)`-memory
exponential Prony viscoelastic stress integrator (`ARCHITECTURE.md §3.9`,
Mode B thermoviscoelastic residual stress & warpage).

## Main Proved Theorems (Zero `sorry`, Zero Custom Axioms)
1. `prony_factor_strict_ordering` (**Theorem C.1**): For every dimensionless step
   `z = Δξ / τ > 0`,
   `0 < α(z) < γ_BE(z) < β(z) < 1`,
   where `α(z) = exp(-z)`, `γ_BE(z) = 1 / (1 + z)` (Backward Euler), and
   `β(z) = (1 - exp(-z)) / z` (exact exponential incremental modulus factor).
2. `prony_recursive_eq_volterra` (**Theorem C.2**): Exact algebraic equivalence
   between the `O(1)`-memory recursion `q_{m+1} = α_m q_m + g β_m Δε_m` and the
   full cumulative hereditary Volterra integral sum over all `N` past steps on
   piecewise-constant strain-rate intervals, for arbitrary nonuniform steps `Δξ_m > 0`.
3. `prony_free_relaxation_dissipation` & `prony_multibranch_dissipation` (**Theorem C.3a**):
   Unconditional thermodynamic 2nd-law Lyapunov decay of Helmholtz free energy
   `Ψ(q_{n+1}) = exp(-2z) Ψ(q_n) ≤ Ψ(q_n)` (strictly `<` for `q_n ≠ 0`) for any
   `Δξ > 0`, and BIBO stability (`|q_n| ≤ M`) independent of step size!
4. `prony_effective_tangent_bounds` (**Theorem C.3b**): Strict SPD algorithmic
   tangent modulus `E_∞ < E_eff(Δξ) < E_∞ + ∑_k g_k` for every `Δξ > 0`.
-/

namespace OpenMoldLean.Prony

open Lean.Grind Std OpenMoldLean ExpOrderedField

set_option linter.unusedSectionVars false

section PronyTheorems

variable {R : Type}
  [Field R] [LE R] [LT R] [DecidableLE R]
  [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R]
  [ExpOrderedField R]

/-- Exponential relaxation decay factor `α(z) = exp(-z)`. -/
def alpha (z : R) : R := exp (-z)

/-- Exact exponential incremental stiffness factor `β(z) = (1 - exp(-z)) / z`. -/
def beta (z : R) : R := (1 - exp (-z)) / z

/-- Backward-Euler amplification factor `γ_BE(z) = 1 / (1 + z)` for comparison. -/
def gammaBE (z : R) : R := 1 / (1 + z)

/-! ### Theorem C.1: Universal Strict Ordering `0 < α(z) < γ_BE(z) < β(z) < 1` -/

/-- Theorem C.1: For EVERY dimensionless timestep `z = Δξ / τ > 0`,
`0 < α(z) < γ_BE(z) < β(z) < 1`. -/
theorem prony_factor_strict_ordering {z : R} (hz : 0 < z) :
    0 < alpha z ∧ alpha z < gammaBE z ∧ gammaBE z < beta z ∧ beta z < 1 := by
  have hz_ne : z ≠ 0 := ne_of_gt' hz
  have hnegz_ne : -z ≠ 0 := by intro h; apply hz_ne; grind
  have h1z_pos : (0 : R) < 1 + z := by
    have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
    grind
  have h1z_ne : 1 + z ≠ 0 := ne_of_gt' h1z_pos
  have hexp_pos : 0 < exp z := exp_pos z
  have hexp_ne : exp z ≠ 0 := ne_of_gt' hexp_pos
  have hexp_gt : 1 + z < exp z := one_add_lt_exp hz_ne
  have hexp_neg_gt : 1 + (-z) < exp (-z) := one_add_lt_exp hnegz_ne
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- 0 < α(z)
    exact exp_pos (-z)
  · -- α(z) < γ_BE(z)  ⟺  1 / exp(z) < 1 / (1 + z)  ⟺  1 + z < exp(z)
    unfold alpha gammaBE
    rw [exp_neg]
    have heq : (exp z)⁻¹ = 1 / exp z := by grind
    rw [heq, div_lt_iff' hexp_pos]
    have hmul := OrderedRing.mul_lt_mul_of_pos_left hexp_gt (inv_pos' h1z_pos)
    have hl : (1 + z)⁻¹ * (1 + z) = 1 := by grind
    have hr : (1 + z)⁻¹ * exp z = 1 / (1 + z) * exp z := by grind
    rw [hl, hr] at hmul
    exact hmul
  · -- γ_BE(z) < β(z)  ⟺  z < (1 + z)(1 - exp(-z))  ⟺  (1 + z) exp(-z) < 1
    unfold gammaBE beta
    rw [div_lt_iff' h1z_pos]
    have hmul1 : (1 + z) * exp (-z) < 1 := by
      rw [exp_neg]
      have hmul := OrderedRing.mul_lt_mul_of_pos_right hexp_gt (inv_pos' hexp_pos)
      have hr : exp z * (exp z)⁻¹ = 1 := Field.mul_inv_cancel hexp_ne
      rw [hr] at hmul
      exact hmul
    have hnum : z < (1 - exp (-z)) * (1 + z) := by grind
    have hdiv := OrderedRing.mul_lt_mul_of_pos_right hnum (inv_pos' hz)
    have hl : z * z⁻¹ = 1 := Field.mul_inv_cancel hz_ne
    have hr : (1 - exp (-z)) * (1 + z) * z⁻¹ = (1 - exp (-z)) / z * (1 + z) := by grind
    rw [hl, hr] at hdiv
    exact hdiv
  · -- β(z) < 1  ⟺  (1 - exp(-z)) / z < 1  ⟺  1 - z < exp(-z)
    unfold beta
    rw [div_lt_iff' hz]
    grind

/-! ### Theorem C.2: Exact `O(1)`-Memory Equivalence to Cumulative Hereditary Volterra Sum -/

/-- `O(1)`-memory recursive internal branch stress `q_N` after `N` steps.
At step `m`, reduced-time increment is `dxi m = xi (m + 1) - xi m` and
incremental strain is `deps m`. -/
def pronyRec (g tau : R) (xi deps : Nat → R) : Nat → R
  | 0 => 0
  | m + 1 =>
    let dz := (xi (m + 1) - xi m) / tau
    alpha dz * pronyRec g tau xi deps m + g * beta dz * deps m

/-- Full `O(N)`-memory cumulative hereditary Volterra integral sum evaluated at `xi N`. -/
def pronyVolterra (g tau : R) (xi deps : Nat → R) (N : Nat) : R :=
  sumFin (fun m : Fin N =>
    let dz := (xi (m.val + 1) - xi m.val) / tau
    g * exp (-((xi N - xi (m.val + 1)) / tau)) * beta dz * deps m.val)

/-- Theorem C.2: Exact algebraic identity `pronyRec = pronyVolterra` for ALL `N`,
ALL arbitrary nonuniform reduced-time meshes `xi`, and ALL strain histories `deps`! -/
theorem prony_recursive_eq_volterra (g tau : R)
    (xi deps : Nat → R) (N : Nat) :
    pronyRec g tau xi deps N = pronyVolterra g tau xi deps N := by
  induction N with
  | zero => rfl
  | succ k ih =>
    unfold pronyRec pronyVolterra
    rw [sumFin_succ, ih]
    unfold pronyVolterra alpha
    -- Last term (m = k): `exp(-((xi(k+1) - xi(k+1)) / tau)) = exp 0 = 1`.
    have hlast :
        g * exp (-((xi (k + 1) - xi ((Fin.last k).val + 1)) / tau)) *
          beta ((xi ((Fin.last k).val + 1) - xi (Fin.last k).val) / tau) *
          deps (Fin.last k).val =
        g * beta ((xi (k + 1) - xi k) / tau) * deps k := by
      simp only [Fin.val_last]
      have h0 : -((xi (k + 1) - xi (k + 1)) / tau) = 0 := by grind
      rw [h0, exp_zero]
      grind
    rw [hlast]
    -- Prefix terms (m < k): semigroup identity `exp(-dz_k) * exp(-(xi_k - xi_{m+1})/tau) = exp(-(xi_{k+1} - xi_{m+1})/tau)`.
    have hpref :
        exp (-((xi (k + 1) - xi k) / tau)) *
          sumFin (fun m : Fin k =>
            g * exp (-((xi k - xi (m.val + 1)) / tau)) *
              beta ((xi (m.val + 1) - xi m.val) / tau) * deps m.val) =
        sumFin (fun m : Fin k =>
          g * exp (-((xi (k + 1) - xi (m.castSucc.val + 1)) / tau)) *
            beta ((xi (m.castSucc.val + 1) - xi m.castSucc.val) / tau) * deps m.castSucc.val) := by
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro m
      simp only [Fin.val_castSucc]
      have hexp_split :
          exp (-((xi (k + 1) - xi k) / tau)) * exp (-((xi k - xi (m.val + 1)) / tau)) =
          exp (-((xi (k + 1) - xi (m.val + 1)) / tau)) := by
        rw [← exp_add]
        congr 1
        grind
      have hrearr :
          exp (-((xi (k + 1) - xi k) / tau)) *
            (g * exp (-((xi k - xi (m.val + 1)) / tau)) *
              beta ((xi (m.val + 1) - xi m.val) / tau) * deps m.val) =
          g * (exp (-((xi (k + 1) - xi k) / tau)) * exp (-((xi k - xi (m.val + 1)) / tau))) *
            beta ((xi (m.val + 1) - xi m.val) / tau) * deps m.val := by grind
      rw [hrearr, hexp_split]
    dsimp only []
    rw [hpref]

/-! ### Theorem C.3: Unconditional Energy Dissipation, BIBO Stability & SPD Effective Tangent -/

/-- Stored Helmholtz free energy `Ψ(q) = q² / (2 g)` of a Maxwell-Prony branch. -/
def helmholtzEnergy (g q : R) : R := (q * q) / (2 * g)

/-- Exact free-relaxation (`Δε = 0`) energy identity:
`Ψ(α(z) q) = exp(-2z) Ψ(q)`. -/
theorem prony_free_relaxation_energy_eq {g q z : R} (hg : g ≠ 0) :
    helmholtzEnergy g (alpha z * q) = exp (-(2 * z)) * helmholtzEnergy g q := by
  unfold helmholtzEnergy alpha
  have hexp2 : exp (-z) * exp (-z) = exp (-(2 * z)) := by
    rw [← exp_add]; congr 1; grind
  have h2pos : (0 : R) < 2 := by
    have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
    grind
  have h2ne : (2 : R) ≠ 0 := ne_of_gt' h2pos
  have h2gne : 2 * g ≠ 0 := by
    intro h
    have h1 : (2 : R)⁻¹ * (2 * g) = (2 : R)⁻¹ * 0 := congrArg ((2 : R)⁻¹ * ·) h
    apply hg; grind
  calc
    (exp (-z) * q) * (exp (-z) * q) / (2 * g)
        = (exp (-z) * exp (-z)) * ((q * q) / (2 * g)) := by grind
    _   = exp (-(2 * z)) * ((q * q) / (2 * g)) := by rw [hexp2]

/-- Theorem C.3a: Unconditional 2nd-Law thermodynamic dissipation `Ψ(q_{n+1}) ≤ Ψ(q_n)`
(strictly `<` whenever `q ≠ 0` and `z > 0`) for ANY timestep `Δξ > 0`! -/
theorem prony_free_relaxation_dissipation {g q z : R} (hg : 0 < g) (hz : 0 < z) :
    helmholtzEnergy g (alpha z * q) ≤ helmholtzEnergy g q ∧
    (q ≠ 0 → helmholtzEnergy g (alpha z * q) < helmholtzEnergy g q) := by
  have hgne : g ≠ 0 := ne_of_gt' hg
  have h2pos : (0 : R) < 2 := by
    have h01 : (0 : R) < 1 := OrderedRing.zero_lt_one
    grind
  have h2z_pos : 0 < 2 * z := mul_pos' h2pos hz
  have hdecay_lt : exp (-(2 * z)) < 1 := exp_neg_lt_one h2z_pos
  have h2g_pos : 0 < 2 * g := mul_pos' h2pos hg
  have hPsi_nn : 0 ≤ helmholtzEnergy g q :=
    div_nonneg' (sq_nonneg' q) (le_of_lt' h2g_pos)
  rw [prony_free_relaxation_energy_eq hgne]
  constructor
  · have hmul := mul_le_mul_of_nonneg_right (le_of_lt' hdecay_lt) hPsi_nn
    grind
  · intro hq
    have hPsi_pos : 0 < helmholtzEnergy g q := div_pos' (sq_pos_of_ne_zero hq) h2g_pos
    have hmul := OrderedRing.mul_lt_mul_of_pos_right hdecay_lt hPsi_pos
    grind

/-- Multi-branch Prony series free-energy dissipation: total stored energy
`∑_k Ψ_k(q_k)` decreases monotonically for arbitrary timestep `dxi > 0`. -/
theorem prony_multibranch_dissipation {M : Nat}
    (g tau q : Fin M → R) (hg : ∀ k, 0 < g k) (htau : ∀ k, 0 < tau k)
    {dxi : R} (hdxi : 0 < dxi) :
    sumFin (fun k => helmholtzEnergy (g k) (alpha (dxi / tau k) * q k)) ≤
    sumFin (fun k => helmholtzEnergy (g k) (q k)) := by
  apply sumFin_le_sumFin; intro k
  exact (prony_free_relaxation_dissipation (hg k) (div_pos' hdxi (htau k))).1

/-- Unconditional BIBO stability of the `O(1)`-memory Prony recursion:
if `|g * tau * epsDot| ≤ B` at every step (i.e. `|g * (deps / dz)| ≤ B`),
then `|q_n| ≤ B` for ALL `n` regardless of arbitrarily large `dz > 0`! -/
theorem prony_step_bibo_invariant {z q g_epsDot B : R}
    (hz : 0 < z) (hq : absVal q ≤ B) (hin : absVal g_epsDot ≤ B) :
    absVal (alpha z * q + (1 - alpha z) * g_epsDot) ≤ B := by
  have hord := prony_factor_strict_ordering hz
  have ha_nn : 0 ≤ alpha z := le_of_lt' hord.1
  have h1a_nn : 0 ≤ 1 - alpha z := by
    have : alpha z < 1 := by grind
    grind
  have htri := absVal_add_le (alpha z * q) ((1 - alpha z) * g_epsDot)
  rw [absVal_mul, absVal_mul, absVal_of_nonneg ha_nn, absVal_of_nonneg h1a_nn] at htri
  have h1 := mul_le_mul_of_nonneg_left hq ha_nn
  have h2 := mul_le_mul_of_nonneg_left hin h1a_nn
  grind

/-- Algorithmic effective tangent modulus of an `M`-branch Prony series:
`E_eff(Δξ) = E_∞ + ∑_k g_k β(Δξ / τ_k)`. -/
def effectiveTangentModulus {M : Nat} (Einf : R) (g tau : Fin M → R) (dxi : R) : R :=
  Einf + sumFin (fun k => g k * beta (dxi / tau k))

/-- Theorem C.3b: Strict SPD bounds on the algorithmic effective tangent modulus:
for any non-empty Prony series (`M = m + 1`) with `g_k > 0, τ_k > 0` and ANY `Δξ > 0`,
`E_∞ < E_eff(Δξ) < E_∞ + ∑_k g_k`! -/
theorem prony_effective_tangent_bounds {m : Nat}
    (Einf : R) (g tau : Fin (m + 1) → R)
    (hg : ∀ k, 0 < g k) (htau : ∀ k, 0 < tau k)
    {dxi : R} (hdxi : 0 < dxi) :
    Einf < effectiveTangentModulus Einf g tau dxi ∧
    effectiveTangentModulus Einf g tau dxi < Einf + sumFin g := by
  unfold effectiveTangentModulus
  have hterm_bounds : ∀ k : Fin (m + 1), 0 < g k * beta (dxi / tau k) ∧ g k * beta (dxi / tau k) < g k := by
    intro k
    have hz : 0 < dxi / tau k := div_pos' hdxi (htau k)
    have hord := prony_factor_strict_ordering hz
    have hb_pos : 0 < beta (dxi / tau k) := by grind
    have hb_lt1 : beta (dxi / tau k) < 1 := hord.2.2.2
    constructor
    · exact mul_pos' (hg k) hb_pos
    · have hmul := OrderedRing.mul_lt_mul_of_pos_left hb_lt1 (hg k)
      grind
  have hsum_pos : 0 < sumFin (fun k : Fin (m + 1) => g k * beta (dxi / tau k)) := by
    rw [sumFin_succ]
    have hpre : 0 ≤ sumFin (fun k : Fin m => g k.castSucc * beta (dxi / tau k.castSucc)) :=
      sumFin_nonneg (fun k => le_of_lt' (hterm_bounds k.castSucc).1)
    have hlast := (hterm_bounds (Fin.last m)).1
    grind
  have hsum_lt : sumFin (fun k : Fin (m + 1) => g k * beta (dxi / tau k)) < sumFin g := by
    rw [sumFin_succ, sumFin_succ]
    have hpre :
        sumFin (fun k : Fin m => g k.castSucc * beta (dxi / tau k.castSucc)) ≤
        sumFin (fun k : Fin m => g k.castSucc) :=
      sumFin_le_sumFin (fun k => le_of_lt' (hterm_bounds k.castSucc).2)
    have hlast := (hterm_bounds (Fin.last m)).2
    grind
  grind

end PronyTheorems

end OpenMoldLean.Prony
