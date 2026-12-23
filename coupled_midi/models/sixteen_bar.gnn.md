# Sixteen-bar score-clock control

## GNNSection
SixteenBarTempoSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Sixteen-bar control

## ModelAnnotation
Adds one additional publisher score-clock bit (residue modulo sixteen
bars) as an interpretable score-information control over eight-bar
support. Kept distinct from contextual symbolic inference.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
eight_bar_phase[1,type=float]
sixteen_bar_phase[1,type=float]
sixteen_bar_period[1,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
eight_bar_phase>state
sixteen_bar_phase>state
sixteen_bar_period>state
state>cut

## InitialParameterization
sixteen_bar_period_bars=16
entry_state_index=3

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
likelihood[t] = eight_bar_likelihood[t] * sixteen_bar_entry_support[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Executes through the zero-preserving RxInfer worker eight_bar_infer.jl.
This is a score-information control supplying an extra publisher
coordinate bit, not a contextual inference improvement.
