import FepSketches.decision_risk
import Mathlib.Tactic.Linarith

/-! Matched policy comparisons for binary experiments in a finite world.
Here a=report channel and b=comparator channel. Both decoders must be the
respective Bayes reversals of their actual channels. -/
namespace PairedRisk
open FEP FEP.FiniteInformation FEP.DecisionRisk
variable {X Y : Type} [Fintype X] [Fintype Y]

/-- Price and gain separate when the decision is terminal and scored in nats. -/
theorem net_contrast (p : FiniteLaw X) (a b : FiniteKernel X Y)
    (fallback : Y → FiniteLaw X) (ca cb : ℝ) :
    (posteriorLogLoss p a (bayesReverse p a fallback) + ca) -
    (posteriorLogLoss p b (bayesReverse p b fallback) + cb) =
    mutualInformation (b.joint p) - mutualInformation (a.joint p) + (ca - cb) := by
  rw [posteriorLogLoss_bayesReverse, posteriorLogLoss_bayesReverse]
  ring

/-- Exact decision boundary, with no gain at equal net value. -/
theorem cheaper_iff (p : FiniteLaw X) (a b : FiniteKernel X Y)
    (fallback : Y → FiniteLaw X) (ca cb : ℝ) :
    posteriorLogLoss p a (bayesReverse p a fallback) + ca <
    posteriorLogLoss p b (bayesReverse p b fallback) + cb ↔
    ca - cb < mutualInformation (a.joint p) - mutualInformation (b.joint p) := by
  have h := net_contrast p a b fallback ca cb
  constructor <;> intro h' <;> linarith

#print axioms net_contrast
#print axioms cheaper_iff

/-- Any normalized weighting of the same seed labels respects paired subtraction. -/
theorem paired_shift (weights : FiniteLaw X) (stress mechanism : X → ℝ) :
    (∑ i, weights i * (stress i - mechanism i)) =
    (∑ i, weights i * stress i) - (∑ i, weights i * mechanism i) := by
  simp only [mul_sub, Finset.sum_sub_distrib]

/-- Changing a policy-independent offset in both arms cannot change the contrast. -/
theorem shift_offset (a b c d m s : ℝ) :
    ((a + s) - (b + s)) - ((c + m) - (d + m)) = (a - b) - (c - d) := by
  ring

/-- The two Bernoulli stages define a probability vector over win, tie and loss. -/
theorem predictive_simplex (d q : ℝ) (hd : d ∈ Set.Icc (0 : ℝ) 1)
    (hq : q ∈ Set.Icc (0 : ℝ) 1) :
    0 ≤ d*q ∧ 0 ≤ 1-d ∧ 0 ≤ d*(1-q) ∧ d*q + (1-d) + d*(1-q) = 1 := by
  exact ⟨mul_nonneg hd.1 hq.1, sub_nonneg.mpr hd.2,
    mul_nonneg hd.1 (sub_nonneg.mpr hq.2), by ring⟩

/-- If there are no decisive observations the symmetric conditional mean stays one half. -/
theorem tied_prior (a : ℝ) (positive : 0 < a) :
    (0+a)/((0+a)+(0+a)) = (1:ℝ)/2 := by
  apply (div_eq_div_iff (by linarith : (0+a)+(0+a) ≠ 0) (by norm_num : (2:ℝ) ≠ 0)).mpr
  ring

#print axioms paired_shift
#print axioms shift_offset
#print axioms predictive_simplex
#print axioms tied_prior

end PairedRisk
