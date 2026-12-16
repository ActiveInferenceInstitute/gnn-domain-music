import FepSketches.decision_risk
import FepSketches.policy_tree
import Mathlib.Tactic.Linarith

/- Exact finite-law statements. No floating-point or domain-performance claims. -/
namespace PaidRead
open FEP FEP.FiniteInformation FEP.DecisionRisk FEP.PolicyTrees
open scoped BigOperators
variable {X Y : Type} [Fintype X] [Fintype Y]

/-- The reduction in Bayes risk net of the last fee is mutual information less fee.
The fallback decoder only applies on reports of zero probability. -/
theorem netGain (p : FiniteLaw X) (K : FiniteKernel X Y)
    (fallback : Y → FiniteLaw X) (fee : ℝ) :
    entropy p - (fee + posteriorLogLoss p K (bayesReverse p K fallback)) =
      mutualInformation (K.joint p) - fee := by
  rw [posteriorLogLoss_bayesReverse]
  linarith

/-- A strict comparison leaves ties with the no-purchase alternative. -/
theorem lastRead (p : FiniteLaw X) (K : FiniteKernel X Y)
    (b : Y → FiniteLaw X)
    (hb : ∀ y x, K.predictive p y * b y x = p x * K x y) (fee : ℝ) :
    fee + ∑ y, K.predictive p y * entropy (b y) < entropy p ↔
      fee < mutualInformation (K.joint p) := by
  rw [information_eq_entropy_sub_sensed_mean p K b hb]
  exact (lt_sub_iff_add_lt).symm

theorem tie (p : FiniteLaw X) (K : FiniteKernel X Y)
    (b : Y → FiniteLaw X)
    (hb : ∀ y x, K.predictive p y * b y x = p x * K x y) :
    mutualInformation (K.joint p) + ∑ y, K.predictive p y * entropy (b y) =
      entropy p := by
  rw [information_eq_entropy_sub_sensed_mean p K b hb, sub_add_cancel]

/-- At every finite horizon, the optimum cannot cost more than a fixed schedule. -/
theorem adaptiveSaving {B A O : Type} [Fintype B] [Fintype A] [Fintype O]
    [Nonempty A] (m : PolicyTreeModel B A O) {n : ℕ}
    (fixed : OpenLoopPlan A n) (b : B) :
    0 ≤ openLoopValue m fixed b - optimalTreeValue m n b :=
  sub_nonneg.mpr (optimalTree_le_openLoop m fixed b)
#print axioms netGain
#print axioms lastRead
#print axioms tie
#print axioms adaptiveSaving
end PaidRead
