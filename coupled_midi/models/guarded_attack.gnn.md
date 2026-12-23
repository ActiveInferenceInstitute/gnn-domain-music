# Anchored duration and conservative note onset decisions

## GNNSection
GuardedDurationDecision

## GNNVersionAndFlags
GNN v1

## ModelName
Anchored duration and conservative note onset decisions

## ModelAnnotation
The native duration-aware coupled note posterior supplies active and attack
probabilities. Silence competes with active notes in each masked cell.
A visible active state on the left or a visible sustain on the right gives
a decaying continuity reward. Without this evidence, an inserted onset
must overcome the higher onset cost.

## StateSpaceBlock
posterior[2048,256,type=float]
cue[2048,256,type=int]
decision[2048,256,type=int]

## Connections
posterior>decision
cue>decision

## InitialParameterization
activity_threshold=0.53
attack_threshold=0.28
attack_weight=1.25
new_onset_cost=0.33
reattack_cost=0.09
continuation_bonus=0.24
low_attack_probability=0.25
low_attack_cost=0.08

## Equations
anchor[t,l] = max(left_active[l] / left_distance[t,l], right_sustain[l] / right_distance[t,l])
active_utility[t,l] = p_active[t,l] - activity_threshold + continuation_bonus * anchor[t,l]
attack_utility[t,l] = active_utility[t,l] + attack_weight * (p_attack[t,l] - attack_threshold) - onset_cost[t,l]
decision[l] = argmax_path(sum_t guarded_cell_utility[t,l])

## Time
Dynamic
DiscreteTime
TimeUnit=sixteenth_note
ModelTimeHorizon=2048

## Footer
Use the refined attack/sustain GNN and RxInfer worker unchanged. For each
masked run, distances are one-based cell distances to its immediately
adjacent visible cues. The left anchor is one for an attack or sustain,
and the right anchor is one only for a sustain. An unavailable anchor has
weight zero. The maximum decay is used so coincident anchors do not double
the utility. Silence has zero utility. The onset cost is new_onset_cost
following silence and reattack_cost otherwise, plus low_attack_cost
when the attack marginal is below low_attack_probability. Visible states
are fixed with zero utility; a sustain cannot follow silence across a
masked boundary. Tie-breaking uses state order. The refined tempo
re-entry GNN is unchanged.
