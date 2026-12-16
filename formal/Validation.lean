import FepSketches.finite_probability
import Mathlib.Tactic.Ring

namespace ValidationMusic

theorem instant_weight (now emitted delay : ℕ) (z : delay = 0) :
    now - (emitted + delay) = now - emitted := by
  simp [z]

#print axioms instant_weight

theorem transposed_interval (pitch tonic shift : ℤ) :
    (pitch + shift - (tonic + shift)) % 12 = (pitch - tonic) % 12 := by
  omega

#print axioms transposed_interval

end ValidationMusic
