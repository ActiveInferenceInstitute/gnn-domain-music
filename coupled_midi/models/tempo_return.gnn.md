# Return-to-tempo recovery from ordered publisher cues

## GNNSection
ReturnTempoChain

## GNNVersionAndFlags
GNN v1

## ModelName
Tempo excursion with return

## ModelAnnotation
The authoring source supplies an ordered base, excursion, base tempo
triple without positions or durations. Equal witnessed MIDI tempi and
matching visible meter bracket the missing interval. Initial and returned
states have the same tempo value but different positions in the sequence.

## StateSpaceBlock
state[1024,type=int]
tempo[1024,type=float]
meter[1024,type=int]
order[3,type=float]
attack[1024,type=float]
cut[2,type=int]

## Connections
state>state
state>tempo
meter>order
order>state
attack>state
state>cut

## InitialParameterization
advance_probability=0.24
attack_gain=0.20
minimum_step_bpm=5
left_anchor_count=2
minimum_gap_pulses=2

## Equations
state[1] ~ Categorical(left_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], ordered_transition)
likelihood[t] = bracket_support[t] * attack_boundary_factor[t]
cut = first_posterior_median(stage_crossing_probability)

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Admit a single masked gap with at least minimum_gap_pulses hidden cells.
Require left_anchor_count consecutive visible left tempo cells and the
first following visible right cell to agree exactly in MIDI
microseconds per quarter. Meter must be visible and agree at those
cells. Select a unique consecutive publisher triple (A, B, A) whose
endpoints agree with the visible base rate to MIDI rounding precision.
The absolute difference between A and B must be at least
minimum_step_bpm. If the monotone plateau graph is active, retain it.
Without a unique qualified gap and intermediate rate, reuse the
previous graph and reconstruction.

Use the six-stage/regime states, transition, attack feature,
boundary support and posterior median decoder of tempo_plateau.gnn.md
with the parameters declared here. The tempo labels identify initial
base, excursion and returned base. A next-stage transition advances
through this order, regardless of the numeric direction of the tempo.
The initial base and returned base are separate native states. Keep
only the stage changes and tempo map correction inside the missing
window. Return to the exact witnessed base MIDI value. Notes, meter
and already recovered material outside the gap carry through.
