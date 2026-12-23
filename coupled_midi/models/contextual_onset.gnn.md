# Contextual symbolic onset scoring

## GNNSection
ContextualOnsetSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Contextual symbolic

## ModelAnnotation
Scores surviving eight-bar onset aliases using only visible symbolic
score features (attack density, bass motion, harmonic arrival, and
phrase repetition) without adding extra hard zeros or reading hidden
tempo or meter truth.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
attack_feature[1024,type=float]
bass_feature[1024,type=float]
harmonic_feature[1024,type=float]
phrase_feature[1024,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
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
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
context_factor[t] = exp(clip(sum_f(w_f * z_f[t]), -max_log_odds, max_log_odds))
likelihood[t] = eight_bar_likelihood[t] * context_factor[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Executes through the zero-preserving RxInfer worker eight_bar_infer.jl.
All features are derived strictly from visible capped note observations
and standardized across the surviving eight-bar support set. Evaluated
with full, leave-one-family-out, and single-family ablations alongside
a hazard-neutral Bayes-factor diagnostic.
