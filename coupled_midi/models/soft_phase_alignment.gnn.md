# Conservative soft phase-alignment kernel

## GNNSection
SoftPhaseAlignmentSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Soft eight-bar alignment

## ModelAnnotation
Replaces hard zeroing of incompatible eight-bar starts with a
conservative Gaussian-plus-floor entry kernel so uncertain score-to-MIDI
origin offsets and pickups preserve posterior mass on alternatives, with
explicit uniform fallback on meter witness failure or change.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
eight_bar_phase[1,type=float]
phase_distance[1024,type=float]
fallback_flag[1,type=int]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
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
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
kernel[t] = floor_mass + (1 - floor_mass) * exp(-0.5 * (dist[t] / sigma_pulses)^2)
likelihood[t] = four_bar_likelihood[t] * (meter_valid ? kernel[t] : 1.0)
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Executes through the zero-preserving RxInfer worker eight_bar_infer.jl.
Evaluates origin jitter, omitted pickups, bracket meter changes, and
meter denominator mismatches against hard eight-bar zeroing.
