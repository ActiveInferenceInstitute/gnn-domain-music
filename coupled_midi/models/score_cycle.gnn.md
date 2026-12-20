# Two-bar score support for tempo-sequence placement

## GNNSection
ScoreCycleTempoSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Score cycle timing

## ModelAnnotation
The one-bar residue can leave candidate entrances exactly one bar
apart. A publisher-derived MIDI-clock residue modulo two registered
bars distinguishes alternating positions in that longer cycle.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
bar_phase[1,type=float]
cycle_phase[1,type=float]
cycle_period[1,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
bar_phase>state
cycle_phase>state
cycle_period>state
state>cut

## InitialParameterization
cycle_bars=2

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
likelihood[t] = bar_phase_likelihood[t] * cycle_entry_support[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Inherit the registered bar bracket and native duration chain from
bar_phase.gnn.md. The period is twice the witnessed bar duration.
Validate the publisher playback prefix and preroll, retaining only
its residue in the two-bar MIDI-clock coordinate. This residue must
reduce to the registered bar phase modulo one bar. Subtract the
excerpt origin modulo the period before comparing with local pulses.

Start from the exact bar-compatible candidate set. Multiply only the
entry state likelihood by an exact residue indicator when it leaves
a proper nonempty subset. Preserve the previous native packet when
the bar support is incompatible or the longer residue is redundant.
Rates, dwells, transitions, note evidence and meter are shared by the
paired arms. Neither the bar number nor the absolute source onset is
a model input. The two-bar period is declared, with no interpretation
of perceptual grouping, and candidates two bars apart can remain
compatible. Render the onset median and the fixed dwell offsets.
