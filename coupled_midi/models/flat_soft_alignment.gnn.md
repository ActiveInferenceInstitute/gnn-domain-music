# Flat onset prior with conservative soft alignment kernel

## GNNSection
FlatSoftAlignmentSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Flat-prior soft alignment

## ModelAnnotation
Combines an exact uniform telescoping onset prior over all bracket candidate
pulses with a conservative Gaussian-plus-floor phase-alignment kernel so origin
jitter and sub-grid pickups preserve true-onset mass without geometric survival
decay pulling mass to the left bracket edge.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
hazard_schedule[1024,type=float]
eight_bar_phase[1,type=float]
phase_distance[1024,type=float]
fallback_flag[1,type=int]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
hazard_schedule>state
eight_bar_phase>state
phase_distance>state
fallback_flag>state
state>cut

## InitialParameterization
eight_bar_period_bars=8
sigma_pulses=1.0
floor_mass=0.05
entry_state_index=3

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], hazard_transition[t-1])
kernel[t] = floor_mass + (1 - floor_mass) * exp(-0.5 * (dist[t] / sigma_pulses)^2)
likelihood[t] = bracket_likelihood[t] * (meter_valid ? kernel[t] : 1.0)
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=1024

## Footer
Executes through semi_markov_infer.jl. Explicitly falls back to uniform
support when the witnessed meter disagrees or changes inside the bracket.
