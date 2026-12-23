# Duration-conditioned timing of a reversible tempo change

## GNNSection
DurationConditionedTempoReturn

## GNNVersionAndFlags
GNN v1

## ModelName
Duration-conditioned tempo return

## ModelAnnotation
A qualified publisher playback excerpt supplies the excursion duration
and the unplaced ordered rates. The observed tempo and meter bracket
and surviving note evidence constrain the candidate placements. The
score offset of neither cut enters the graph.

## StateSpaceBlock
state[1024,type=int]
tempo[1024,type=float]
duration[1,type=int]
order[3,type=float]
attack[1024,type=float]
grid[1024,type=int]
cut[2,type=int]

## Connections
state>state
state>tempo
order>state
duration>state
attack>state
grid>state
state>cut

## InitialParameterization
advance_probability=0.24
attack_gain=0.20
quarter_onset_gain=1.0
maximum_excursion_pulses=16

## Equations
state[1] ~ Categorical(initial_base_prior)
state[t] ~ DiscreteTransition(state[t-1], duration_transition)
likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * quarter_onset_factor[t]
onset = first_posterior_median(excursion_crossing_probability)
return_cut = onset + excursion_pulses

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Inherit admission and the exact witnessed base rate from
tempo_return.gnn.md. Use exactly one compatible validated excursion
length. Convert the score length in quarter notes to integer
model pulses. Require the excursion and the subsequent return to
fit wholly inside the hidden window. Preserve the previous graph
when the score duration is absent, incompatible or cannot fit.

The stages are initial base, one stage per excursion pulse and
returned base. Each stage has steady/change states. The initial
base stays steady or enters excursion pulse one in its change
state with advance_probability. Each successive excursion pulse
is deterministic. Enter subsequent excursion stages steady, then
enter the returned base in its change state and stay steady.
Before the gap only the initial steady state is allowed. From the
first witnessed right cue only the returned steady state is
allowed. On the last masked pulse only the returned stage is allowed.

Apply the visible attack factor from tempo_plateau.gnn.md. At
the excursion entry multiply its change-state likelihood by
one plus quarter_onset_gain when the score pulse lies on an integer
quarter-note grid position. This soft prior leaves off-quarter
starts possible. Evaluate only quarter-aligned excerpts. Compute
the native median of the onset marginal. Use the fixed excursion
duration for the corresponding return. Patch only the inferred
tempo map in the qualified window and preserve the capped notes,
meter and previous gains.
