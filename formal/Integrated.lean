import DecisionBridge

namespace Integrated.Music

theorem primary_period (fast slow actual : ℝ) (h : fast < slow) :
    |slow-actual| < |fast-actual| ↔ fast+slow < 2*actual :=
  absolute_switch fast slow actual h

theorem primary_zero_bias :
    ((490:ℝ)-500 + (510-500))/2 = 0 ∧ (|(490:ℝ)-500| + |510-500|)/2 = 10 := by
  norm_num

/-- The arithmetic uses signed integers before taking the residue. -/
def semitones (a b : ℤ) : ℤ := |(a-b+6)%12 - 6|
def miss (a b : ℤ) : ℕ := if semitones a b = 0 then 0 else 1

theorem second_classification (a b : ℤ) (ha : 0 ≤ a ∧ a < 12) (hb : 0 ≤ b ∧ b < 12) :
    semitones a b = 0 ↔ a = b := by
  unfold semitones
  rw [abs_eq_zero]
  omega

theorem second_distance_tie :
    miss 0 11 = miss 0 6 ∧ semitones 0 11 = 1 ∧ semitones 0 6 = 6 := by decide

end Integrated.Music
