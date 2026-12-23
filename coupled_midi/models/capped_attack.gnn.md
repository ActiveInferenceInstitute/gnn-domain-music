# Published-onset admissibility and anchored sustain

## GNNSection
CappedDurationDecision

## GNNVersionAndFlags
GNN v1

## ModelName
Published-onset admissibility and anchored sustain

## ModelAnnotation
RxInfer supplies duration-aware note marginals for each witnessed lane.
The published coupled score supplies an admissible set of attack times:
an attack can be removed or kept, but not inserted at a different masked
time. The active-state decision can alter sustain duration. This makes
the masked attack set a subset of the published rendered attack set.

## StateSpaceBlock
posterior[2048,256,type=float]
published[2048,256,type=int]
cue[2048,256,type=int]
decision[2048,256,type=int]

## Connections
posterior>decision
published>decision
cue>decision

## InitialParameterization
activity_threshold=0.47
attack_threshold=0.17
attack_weight=1.25
new_onset_cost=0.08
reattack_cost=0.06
continuation_bonus=0.30

## Equations
anchor[t,l] = max(left_active[l] / left_distance[t,l], right_sustain[l] / right_distance[t,l])
active_utility[t,l] = p_active[t,l] - activity_threshold + continuation_bonus * anchor[t,l]
attack_utility[t,l] = active_utility[t,l] + attack_weight * (p_attack[t,l] - attack_threshold) - onset_cost[t,l]
admissible_attack[t,l] = published_rendered_attack[t,l]
decision[l] = argmax_admissible_path(sum_t capped_cell_utility[t,l])

## Time
Dynamic
DiscreteTime
TimeUnit=sixteenth_note
ModelTimeHorizon=2048

## Footer
Use the refined note and tempo GNNs and their native RxInfer graphs.
Compute zero utility for silence. Visible states are fixed and have
zero utility. A masked sustain cannot follow silence; a visible sustain
may follow a masked silence so an uncertain discontinuity need not
force a speculative attack. Use one-based distances to the adjacent
visible cue, as in guarded_attack.gnn.md. Use new_onset_cost after silence
and reattack_cost after an active state. An attack on a masked cell is
only admissible if it exists on that cell in the realized published MIDI.
Tie-breaking uses state order.
