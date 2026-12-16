import FepSketches.finite_probability
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SolEnsembleMusic

open scoped BigOperators

/-- Weighted timing reference on the available voice projections. -/
noncomputable def reference {Player : Type*} [Fintype Player]
    (weights : FEP.FiniteLaw Player) (projection : Player → ℝ) : ℝ :=
  ∑ player, weights player * projection player

/-- If only the observer has a projection, the fallback forecast is the
observer projection, regardless of correction gain or missing partner. -/
theorem observer_only_fallback {Player : Type*} [Fintype Player] [DecidableEq Player]
    (observer : Player) (projection : Player → ℝ) (gain : ℝ) :
    let center := reference (FEP.FiniteLaw.pointMass observer) projection
    center + gain * (center - center) = projection observer := by
  simp [reference, FEP.FiniteLaw.pointMass]

#print axioms observer_only_fallback


/-- Condition on an emitted signal, then advance the two-state chain. The
result is the normalized next-state joint mass, with the same emission
evidence denominator. Advancing first and treating the signal as current
generally gives a different posterior. -/
theorem delayed_update_identity (prior likelihood₀ likelihood₁ stay enter : ℝ) :
    (prior * likelihood₀ / (prior * likelihood₀ + (1 - prior) * likelihood₁)) * stay +
        ((1 - prior) * likelihood₁ / (prior * likelihood₀ + (1 - prior) * likelihood₁)) * enter =
      (prior * likelihood₀ * stay + (1 - prior) * likelihood₁ * enter) /
        (prior * likelihood₀ + (1 - prior) * likelihood₁) := by
  rw [div_mul_eq_mul_div, div_mul_eq_mul_div, add_div]

/-- The shared reference cancels from the out-of-phase difference in an
unclipped, no-delay correction. -/
theorem no_delay_difference (retention gain first second target : ℝ) :
    retention * (first + gain * (target - first)) -
      retention * (second + gain * (target - second)) =
        retention * (1 - gain) * (first - second) := by
  ring

/-- In the noise-free, unclipped, no-delay case a positive gain, at most
one, strictly shrinks every nonzero phase difference for retention in [0,1]. -/
theorem stable_no_delay_contraction (retention gain first second target : ℝ)
    (hRetention : 0 ≤ retention) (hRetentionCap : retention ≤ 1)
    (hGain : 0 < gain) (hGainCap : gain ≤ 1) (hDifferent : first ≠ second) :
    |retention * (first + gain * (target - first)) -
      retention * (second + gain * (target - second))| < |first - second| := by
  rw [no_delay_difference, abs_mul, abs_of_nonneg (mul_nonneg hRetention (by linarith))]
  have hCoeff : retention * (1 - gain) < 1 :=
    calc
      retention * (1 - gain) ≤ 1 * (1 - gain) :=
        mul_le_mul_of_nonneg_right hRetentionCap (by linarith)
      _ < 1 := by linarith
  have hPos : 0 < |first - second| := abs_pos.mpr (sub_ne_zero.mpr hDifferent)
  simpa using mul_lt_mul_of_pos_right hCoeff hPos

#print axioms delayed_update_identity
#print axioms no_delay_difference
#print axioms stable_no_delay_contraction

end SolEnsembleMusic
