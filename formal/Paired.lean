import FepSketches.finite_probability
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace MusicPaired

/-- When emission and delivery beats coincide, the age factors coincide. -/
theorem zero_delay_weight (retention : ℝ) (current emission delivery : ℕ)
    (immediate : emission = delivery) :
    retention ^ (current - emission) = retention ^ (current - delivery) := by
  rw [immediate]

/-- Under identical new chord evidence, the difference in key scores is retained in proportion. -/
theorem shared_chord_score_difference (retention left right evidence : ℝ) :
    (retention * left + evidence) - (retention * right + evidence) =
      retention * (left - right) := by
  ring

#print axioms zero_delay_weight
#print axioms shared_chord_score_difference

end MusicPaired
