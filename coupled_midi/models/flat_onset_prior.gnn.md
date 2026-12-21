# Flat onset prior with zero-leakage contextual symbolic evidence

## GNNSection
FlatOnsetPriorSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Flat-prior contextual

## ModelAnnotation
Replaces the geometric onset hazard (1 - q)^t with an exact telescoping
time-inhomogeneous hazard A_t that yields a uniform prior P(onset = t) = 1 / |S|
across admissible eight-bar starts, so visible symbolic cues can be evaluated
without survival-bias dominance.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
hazard_schedule[1024,type=float]
attack_feature[1024,type=float]
bass_feature[1024,type=float]
harmonic_feature[1024,type=float]
phrase_feature[1024,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
hazard_schedule>state
attack_feature>state
bass_feature>state
harmonic_feature>state
phrase_feature>state
state>cut

## InitialParameterization
attack_weight=0.35
bass_weight=0.35
harmonic_weight=0.45
phrase_weight=0.35
window_pulses=4
max_log_odds=1.5
entry_state_index=3

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], hazard_transition[t-1])
hazard[t] = (t in S) ? 1 / remaining_count(t, S) : 0
context_factor[t] = exp(clip(sum_f(w_f * z_f[t]), -max_log_odds, max_log_odds))
likelihood[t] = eight_bar_likelihood[t] * context_factor[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=1024

## Footer
Executes through the zero-preserving time-inhomogeneous RxInfer worker
semi_markov_infer.jl. Features are extracted strictly from visible capped note
observations without reading hidden tempo or meter truth.
