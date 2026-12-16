import FepSketches.decision_risk
import Mathlib.Tactic.Linarith

/- A priced experiment and a possibly miscalibrated report after a stochastic
   transformation. All prices are additive and in nats. -/
namespace ReportMarket
open FEP FEP.FiniteInformation FEP.DecisionRisk
variable {X Y Z : Type} [Fintype X] [Fintype Y] [Fintype Z]

/-- Discount needed to compensate for postprocessing and a specified decoder. -/
noncomputable def threshold (p : FiniteLaw X) (K : FiniteKernel X Y)
    (G : FiniteKernel Y Z) (D : FiniteKernel Z X) (g : Z → FiniteLaw X) : ℝ :=
  (mutualInformation (K.joint p) - mutualInformation ((G.comp K).joint p)) +
    conditionalKL ((G.comp K).predictive p) (bayesReverse p (G.comp K) g) D

theorem difference (p : FiniteLaw X) (K : FiniteKernel X Y)
    (G : FiniteKernel Y Z) (D : FiniteKernel Z X) (hs : DecoderSupport p (G.comp K) D)
    (f : Y → FiniteLaw X) (g : Z → FiniteLaw X) (fine coarse : ℝ) :
    (coarse + posteriorLogLoss p (G.comp K) D) -
      (fine + posteriorLogLoss p K (bayesReverse p K f)) =
      threshold p K G D g - (fine - coarse) := by
  unfold threshold
  rw [← garbledLogLoss_gap p K G D hs f g]
  ring

theorem preferCoarse (p : FiniteLaw X) (K : FiniteKernel X Y)
    (G : FiniteKernel Y Z) (D : FiniteKernel Z X) (hs : DecoderSupport p (G.comp K) D)
    (f : Y → FiniteLaw X) (g : Z → FiniteLaw X) (fine coarse : ℝ) :
    coarse + posteriorLogLoss p (G.comp K) D <
      fine + posteriorLogLoss p K (bayesReverse p K f) ↔
      threshold p K G D g < fine - coarse := by
  have h := difference p K G D hs f g fine coarse
  constructor <;> intro hlt <;> linarith

theorem fairPrice (p : FiniteLaw X) (K : FiniteKernel X Y)
    (G : FiniteKernel Y Z) (D : FiniteKernel Z X) (hs : DecoderSupport p (G.comp K) D)
    (f : Y → FiniteLaw X) (g : Z → FiniteLaw X) (fine coarse : ℝ) :
    coarse + posteriorLogLoss p (G.comp K) D =
      fine + posteriorLogLoss p K (bayesReverse p K f) ↔
      threshold p K G D g = fine - coarse := by
  rw [← sub_eq_zero, difference p K G D hs f g, sub_eq_zero]

/-- Recalibration at the coarse experiment removes exactly the decoder term. -/
theorem calibrated (p : FiniteLaw X) (K : FiniteKernel X Y)
    (G : FiniteKernel Y Z) (g : Z → FiniteLaw X) :
    threshold p K G (bayesReverse p (G.comp K) g) g =
      mutualInformation (K.joint p) - mutualInformation ((G.comp K).joint p) := by
  have h := garbledLogLoss_gap p K G _ (bayesReverse_decoderSupport p (G.comp K) g)
    (fun _ => p) g
  rw [posteriorLogLoss_bayesReverse, posteriorLogLoss_bayesReverse] at h
  unfold threshold
  rw [← h]
  ring

theorem noDiscount (p : FiniteLaw X) (K : FiniteKernel X Y)
    (G : FiniteKernel Y Z) (D : FiniteKernel Z X) (hs : DecoderSupport p (G.comp K) D)
    (f : Y → FiniteLaw X) (g : Z → FiniteLaw X) :
    threshold p K G D g = 0 ↔ (∃ R, RecoversExperiment p K G R) ∧
      ∀ z, 0 < (G.comp K).predictive p z → D.row z = (bayesReverse p (G.comp K) g).row z := by
  unfold threshold
  rw [← garbledLogLoss_gap p K G D hs f g, sub_eq_zero]
  exact garbledLogLoss_eq_iff p K G D hs f g

/-- Recalibration cannot make the required discount larger. -/
theorem priceFloor (p : FiniteLaw X) (K : FiniteKernel X Y)
    (G : FiniteKernel Y Z) (D : FiniteKernel Z X) (g : Z → FiniteLaw X) :
    0 ≤ threshold p K G (bayesReverse p (G.comp K) g) g ∧
    threshold p K G (bayesReverse p (G.comp K) g) g ≤ threshold p K G D g := by
  rw [calibrated]
  exact ⟨(conditionalKL_nonneg _ _ _).trans
    (garbling_recovery_le_information_loss p K G (fun _ => K.predictive p)),
    le_add_of_nonneg_right (conditionalKL_nonneg _ _ _)⟩

/-- A cheaper report may beat a fine one even though skipping both is better.
The second inequality independently excludes that possibility. -/
theorem buyCoarse (p : FiniteLaw X) (K : FiniteKernel X Y)
    (G : FiniteKernel Y Z) (D : FiniteKernel Z X) (hs : DecoderSupport p (G.comp K) D)
    (f : Y → FiniteLaw X) (g : Z → FiniteLaw X) (fine coarse : ℝ) :
    coarse + posteriorLogLoss p (G.comp K) D <
      min (fine + posteriorLogLoss p K (bayesReverse p K f)) (entropy p) ↔
      threshold p K G D g < fine - coarse ∧
      coarse + threshold p K G D g < mutualInformation (K.joint p) := by
  rw [lt_min_iff, preferCoarse p K G D hs f g]
  apply and_congr_right
  intro _
  have h := difference p K G D hs f g fine coarse
  rw [posteriorLogLoss_bayesReverse] at h
  constructor <;> intro <;> linarith

#print axioms priceFloor
#print axioms buyCoarse

#print axioms difference
#print axioms preferCoarse
#print axioms fairPrice
#print axioms calibrated
#print axioms noDiscount
end ReportMarket
