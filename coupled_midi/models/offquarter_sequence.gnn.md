# Placement of ordered, multistep tempo sequences

## GNNSection
OrderedScorePhaseSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Ordered score phase sequence

## ModelAnnotation
The publisher supplies an unplaced clock-rate sequence with explicit
intermediate durations. The first and last rates are also witnessed in
MIDI. Score phase optionally constrains where that sequence can start.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
phase[1,type=float]
attack[1024,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
phase>state
attack>state
state>cut

## InitialParameterization
advance_probability=0.24
attack_gain=0.20
quarter_onset_gain=1.0
maximum_dwell_pulses=16
left_anchor_count=2

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * onset_support[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Use the stable visible clock and meter bracket. Both consecutive
left anchors match the first rate. The first following clock anchor
matches the last rate. Their visible meter must agree. Require exactly
one possible hidden window. Intermediate score durations must be
positive integer numbers of pulses and all cuts must fit in the gap.

Order states as initial base, one stage per intermediate dwell pulse,
and final tempo. Each stage has steady and change regimes. The
initial stage stays or advances with the declared probability.
Intermediate dwell pulses advance deterministically. The first pulse
of every new tempo is a change state. Enter the final stage in change
and stay steady. A reversible sequence is a special case in which
the first and last rates coincide.

Support only initial steady before the gap and only final steady at
and after the right anchor. At the last hidden pulse require the final
stage. Use the weak visible note-attack factor from the existing
duration model. The comparison arm retains its soft quarter-grid
onset preference. When the publisher phase separates multiple candidate
onsets, the phase arm replaces that preference with exact fractional
quarter-phase support on the first entry state. Keep all other
transition and emission parameters identical. Use the first posterior
median onset and the declared dwell offsets to realize every cut.
Preserve the notes, meter and tempo outside the masked bracket.
