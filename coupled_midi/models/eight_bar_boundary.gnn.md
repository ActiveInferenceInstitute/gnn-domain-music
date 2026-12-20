# Eight-bar boundary and abstention model

## GNNSection
EightBarBoundarySequence

## GNNVersionAndFlags
GNN v1

## ModelName
Eight-bar boundary

## ModelAnnotation
Extends the eight-bar tempo chain to report surviving eight-bar aliases
and separate onset choice from structural or confidence abstention.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
eight_bar_phase[1,type=float]
eight_bar_period[1,type=float]
abstention_flag[1,type=int]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
eight_bar_phase>state
eight_bar_period>state
state>abstention_flag
state>cut

## InitialParameterization
eight_bar_period_bars=8
entry_state_index=3
abstention_min_support=2
abstention_confidence_threshold=0.85

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
likelihood[t] = four_bar_likelihood[t] * eight_bar_entry_support[t]
abstained = (support_count >= abstention_min_support) or (top_mode_mass < abstention_confidence_threshold)
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Executes through the zero-preserving RxInfer worker eight_bar_infer.jl.
Records entry_zero_rules for every candidate pulse and evaluates no-cue
and mismatched-meter negative controls against the identical four-bar
comparator packet.
