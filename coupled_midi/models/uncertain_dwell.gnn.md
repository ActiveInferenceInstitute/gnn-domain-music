# Uncertain intermediate dwell branching chain

## GNNSection
UncertainDwellTempoSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Uncertain dwell

## ModelAnnotation
Replaces a single fixed intermediate dwell with a finite branching
duration chain over declared candidate dwells, yielding joint posterior
marginals over onset pulse, intermediate dwell duration, and exit pulse.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell_branch[8,type=int]
onset[1,type=int]
exit[1,type=int]

## Connections
state>state
state>rate
dwell_branch>state
state>onset
state>exit

## InitialParameterization
advance_probability=0.14
attack_gain=0.18
max_branch_count=6
dwell_prior_shape="uniform"

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], branching_dwell_transition)
likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * entry_support[t]
dwell_posterior[b] = sum_t(P(entry_change_b[t]))
onset = first_posterior_median(onset_cdf)
exit = first_posterior_median(exit_cdf)

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Executes through the zero-preserving RxInfer worker eight_bar_infer.jl.
Compares fixed-dwell decoding against uncertain-dwell inference on
return-tempo, multi-rate, and adjacent same-rate stress cases while
keeping capped note and meter events identical.
