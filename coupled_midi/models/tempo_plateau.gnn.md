# Ordered tempo plateaus from unplaced publisher cues

## GNNSection
OrderedTempoPlateauChain

## GNNVersionAndFlags
GNN v1

## ModelName
Ordered tempo plateaus

## ModelAnnotation
A missing tempo window can contain two tempo changes. A consecutive
publisher playback triple supplies the left, intermediate and right
rates without their locations. Stable MIDI and meter observations
bracket the gap. Only visible MIDI note cues enter the rhythmic feature.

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
The six states are ordered as left steady/change, middle steady/change,
right steady/change. Enter a new plateau in its change state. At each
transition the chain either stays at its current tempo and becomes
steady or advances by one plateau with the declared advance probability.
The right plateau is absorbing after its one-pulse change state.
The left change state has no incoming transitions.

Let attack_fraction be the proportion of visible track/channel/pitch
cells in the first sixteenth of the current pulse that are attacks.
With no exposed note cells use zero. Multiply change-state likelihoods
by one plus attack_gain times attack_fraction. This is weak timing
evidence and does not supply tempo values.

Allow only the left steady state before the masked gap, only the
right steady state from the first visible right tempo onward, and
require a right stage by the last hidden cell. Interior gap cells
admit all stages. This conditions both inferred changes to the missing
interval. A stage crossing is the first pulse at or beyond that stage.
Use the first pulse where its native marginal probability reaches one
half. Enforce distinct ordered cuts using the earlier pulse for the
first cut if a numerical tie puts both medians at one pulse.

Use this chain only for a unique compatible, strictly monotone triple
with both adjacent steps at least minimum_step_bpm. Require the
specified consecutive tempo anchors on the left and equal visible
meter at those anchors and at the immediate right tempo cue. Require
at least minimum_gap_pulses masked pulses. Leave the previous tempo
take unchanged elsewhere. Multiple eligible gaps or ambiguous middle
rates leave the previous take intact. No score timing or masked MIDI
rates enter the native packet.
