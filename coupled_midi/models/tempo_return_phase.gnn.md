# Score-phase conditioning for reversible tempo changes

## GNNSection
ScorePhaseTempoReturn

## GNNVersionAndFlags
GNN v1

## ModelName
Score-phase conditioned return timing

## ModelAnnotation
The ordered publisher rates and duration establish a reversible tempo
excursion. A verified score playback voice supplies the fractional
quarter-note onset phase, including its pickup and preroll. Whole
quarters are discarded. The native graph chooses placement within
the masked MIDI bracket.

## StateSpaceBlock
state[1024,type=int]
tempo[1024,type=float]
duration[1,type=int]
phase[1,type=float]
attack[1024,type=float]
cut[2,type=int]

## Connections
state>state
state>tempo
duration>state
phase>state
attack>state
state>cut

## InitialParameterization
phase_period_quarters=1

## Equations
state[1] ~ Categorical(initial_base_prior)
state[t] ~ DiscreteTransition(state[t-1], duration_transition)
likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * score_phase_support[t]
onset = first_posterior_median(excursion_crossing_probability)
return_cut = onset + excursion_pulses

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Inherit the active ordered duration model from
tempo_return_timing.gnn.md, with the same stage state space, native
transition, attacks and boundary support. Replace its soft quarter
preference with a support indicator at excursion entry. The entry
change state is allowed only when the fractional score pulse position
equals the verified score phase. This does not alter the allowed
duration or stage order. Use exact rational units for source and
grid phase. Excerpts must begin on the original MIDI quarter grid.

The source adapter reads explicit skips in a registered playback
voice prefix up to the excursion directive, includes an explicitly
registered preroll and keeps only the remainder modulo one quarter.
Include the duration of a pickup skip exactly once. A source line
locates evidence for audit but does not enter the graph. Apply a
single compatible phase only when it admits some but excludes other
feasible onset pulses. If phase is unavailable, incompatible or
redundant, retain the previous timing result. Preserve the tempo map
outside the admitted window, all capped note events and the meter.
