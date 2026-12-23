# Eight-bar score-clock support for tempo placement

## GNNSection
EightBarTempoSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Eight-bar timing

## ModelAnnotation
An ordered tempo sequence can have legal starts four bars apart.
A verified publisher playback-clock residue modulo eight bars can
distinguish the two placements.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
four_bar_phase[1,type=float]
eight_bar_phase[1,type=float]
eight_bar_period[1,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
four_bar_phase>state
eight_bar_phase>state
eight_bar_period>state
state>cut

## InitialParameterization
eight_bar_period_bars=8
entry_state_index=3

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)
likelihood[t] = four_bar_likelihood[t] * eight_bar_entry_support[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Inherit four_bar.gnn.md, including its ordered rates and dwell
states. The absolute publisher playback offset is used only to
verify the eight-bar residue and is discarded before inference.
Subtract the excerpt origin modulo the period. Witness the registered
meter at the same visible anchor pulses used by the parent model.
The entry factor is one throughout except on first-entry state 3
at incompatible starts. Apply it only if the four-bar support is
valid and the new residue removes some but leaves at least one
legal entry. The prior, transitions, other likelihoods, note
events, and meter remain those of the paired baseline. Starts
eight bars apart can still share phase. This is a supplied timing
coordinate over the registered meter.

The native execution uses known-matrix categorical message rules
and a categorical product that preserve structural zeros. The same
rules execute both arms without changing the specified prior,
transition, or likelihood values.
