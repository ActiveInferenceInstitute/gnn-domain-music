# Calibrated uncertain intermediate dwell branching chain

## GNNSection
CalibratedDwellTempoSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Calibrated uncertain dwell

## ModelAnnotation
Evaluates a 2x2 branching uncertain-dwell ablation crossing onset prior
(geometric vs exact flat telescoping hazard) with metric-aligned dwell priors
and visible symbolic exit-boundary likelihoods on the shared exit change state.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell_branch[8,type=int]
hazard_schedule[1024,type=float]
exit_feature[1024,type=float]
onset[1,type=int]
exit[1,type=int]

## Connections
state>state
state>rate
dwell_branch>state
hazard_schedule>state
exit_feature>state
state>onset
state>exit

## InitialParameterization
advance_probability=0.14
attack_gain=0.18
max_branch_count=6
bar_multiple_bonus=2.0
half_bar_bonus=1.5
quarter_bonus=1.2
exit_attack_weight=0.35
exit_bass_weight=0.35
exit_harmonic_weight=0.45
exit_phrase_weight=0.35
window_pulses=4
max_log_odds=1.5

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], branching_hazard_transition[t-1])
likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * entry_support[t] * exit_context_factor[t]
dwell_posterior[b] = sum_t(P(entry_change_b[t]))
onset = first_posterior_median(onset_cdf)
exit = first_posterior_median(exit_cdf)

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=1024

## Footer
Executes through semi_markov_infer.jl. All symbolic exit-boundary features are
computed strictly from visible capped note observations without reading hidden
tempo or meter truth.
