# Resolving shared quarter-phase placements with the score's bar cycle

## GNNSection
ScoreBarPhaseSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Score bar-phase sequence

## ModelAnnotation
An ordered tempo sequence has known rates and intermediate dwell.
Several feasible starts can share the publisher's quarter-note phase.
The publisher also supplies an entry residue in the known meter cycle.
The MIDI clock bracket and note evidence remain the same.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
quarter_phase[1,type=float]
bar_cycle[1,type=float]
bar_phase[1,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
quarter_phase>state
bar_cycle>state
bar_phase>state
state>cut

## InitialParameterization
bar_support=1

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
likelihood[t] = quarter_phase_likelihood[t] * bar_entry_support[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Inherit the ordered dwell chain and quarter-phase baseline from
offquarter_sequence.gnn.md. Use the registered cycle length, four
times the meter numerator divided by its denominator in quarter
notes. Require the same visible meter at both stable left clock
anchors and the first right clock anchor. Transform the original
MIDI excerpt offset to the same cycle using exact rational units.

The source adapter verifies a literal playback voice prefix, its
registered preroll, and any preceding literal voices in the declared
composition order. Retain only its phase within the cycle. Keep the
quarter-phase candidate start set and require entry at the verified
bar residue. Apply this constraint only if it retains some but removes
other legal quarter-phase starts. The comparison and phase arm share
a native transition, dwells, surviving note observations and all
non-entry likelihoods. Keep the quarter-phase result when the
constraint is redundant or incompatible. Preserve capped notes, meter
and the tempo outside the masked bracket.
