# Four-bar score-clock support for tempo placement

## GNNSection
FourBarTempoSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Four-bar timing

## ModelAnnotation
Two legal starts can be separated by two complete bars and share
the previous score-cycle phase. A verified score-clock remainder
modulo four bars can distinguish those starts.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
cycle_phase[1,type=float]
four_bar_phase[1,type=float]
four_bar_period[1,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
cycle_phase>state
four_bar_phase>state
four_bar_period>state
state>cut

## InitialParameterization
four_bar_period_bars=4

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
likelihood[t] = two_bar_likelihood[t] * four_bar_entry_support[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Inherit the two-bar support of score_cycle.gnn.md. Verify the
publisher playback prefix and preroll, then discard all complete
four-bar cycles. Check its remainder is congruent with the older
two-bar remainder. Translate the retained score-clock residue into
the local excerpt coordinate using the registered MIDI origin.

Require the same witnessed meter at both stable visible left tempo
anchors and at the visible right tempo anchor. Keep only the
two-bar-legal first entries congruent with the longer period.
Change the first entry state likelihood only, and only if the
verified cue removes some but not all previous starts. Preserve
the complete earlier transition, ordered rates, dwell stages,
non-entry evidence and capped notes and meter. The period is a
declared coordinate, not a phrase or perceived metrical hierarchy.
Starts four bars apart can remain aliased.
