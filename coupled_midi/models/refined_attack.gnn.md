# Duration-aware coupled note recovery

## GNNSection
DurationAwareAttackChain

## GNNVersionAndFlags
GNN v1

## ModelName
Duration-aware coupled note recovery

## ModelAnnotation
The published coupled note graph provides own-note, peer onset and
repetitive-motif evidence. Each lane uses a separate transition table
estimated from visible adjacent state pairs. A pooled distribution across
witnessed lanes regularizes sparse lane estimates.

## StateSpaceBlock
state[2048,256,type=int]
own[2048,256,type=int]
peer[2048,256,type=int]
motif[2048,256,type=float]
decision[2048,256,type=int]

## Connections
state>state
state>own
state>peer
motif>state
state>decision

## InitialParameterization
pool_prior_count=64.0
lane_prior_count=32.0
attack_gain=[0.70,3.8]
activity_threshold=0.42
attack_threshold=0.20
attack_weight=1.25
new_onset_cost=0.04
reattack_cost=0.08

## Equations
population_transition = normalize_columns(pool_prior_count * base_transition + visible_population_counts)
lane_transition[l] = normalize_columns(lane_prior_count * population_transition + visible_lane_counts[l])
state[1,l] ~ Categorical(refined_note_regime_prior)
state[t,l] ~ DiscreteTransition(state[t-1,l], refined_note_regime_transition[l])
likelihood[t,l] = published_attack_likelihood[t,l]
decision[l] = argmax_path(sum_t posterior_cell_utility[t,l])

## Time
Dynamic
DiscreteTime
TimeUnit=sixteenth_note
ModelTimeHorizon=2048

## Footer
Load the base polyphonic transition and the published coupled attack graph
from their GNN documents. Count adjacent state pairs only when both cues
are visible. Use the base transition as the pooled pseudocount
distribution, then the pooled transition as each lane's pseudocount
distribution. Replace the published attack gain with attack_gain;
normalize the note distributions over silent, attack and sustain for each
destination regime and predecessor, then multiply by the published regime
probability. The resulting Cartesian chain is solved in RxInfer.

Decision utilities are zero for silence and p_active minus activity_threshold
for either active state. Add attack_weight times (p_attack minus
attack_threshold) for an attack. Subtract new_onset_cost after silence and
reattack_cost after a previous active cell. Sum over masked cells;
visible note cells are clamped and have zero utility. A sustain cannot
follow silence across a masked boundary, so a run admitted from silence
must pay an explicit onset cost. A visible initial sustain may represent
a note begun before the excerpt. Break equal-score paths by the declared
state order (silent, attack, sustain). Pitches without any visible
positive cue are outside the recoverable lane set.
