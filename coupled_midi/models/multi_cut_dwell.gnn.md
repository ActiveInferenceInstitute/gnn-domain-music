# Multi-cut uncertain-dwell semi-Markov state graph

## GNNSection
MultiCutDwellTempoSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Multi-cut uncertain dwell

## ModelAnnotation
Generalizes the 2-cut calibrated dwell graph to ordered tempo excursions
with three or more cuts and an uncertain intermediate dwell per stage. Each
intermediate stage branches once into candidate dwell subgraphs, so state
count grows linearly in stages and candidate durations instead of as a
Cartesian product across stages. Flat telescoping onset hazards preserve a
uniform prior over admissible eight-bar starts.

## StateSpaceBlock
state[4096,type=int]
rate[32,type=float]
dwell_branch[32,type=int]
hazard_schedule[1024,type=float]
onset[1,type=int]
cut[32,type=int]

## Connections
state>state
state>rate
dwell_branch>state
hazard_schedule>state
state>onset
state>cut

## InitialParameterization
advance_probability=0.14
attack_gain=0.18
bar_multiple_bonus=2.0
half_bar_bonus=1.5
quarter_bonus=1.2

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], multi_cut_transition[t-1])
likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * entry_support[t]
dwell_posterior[j][b] = sum_t(P(entry_change_stage_j_b[t]))
cut[0] = first_posterior_median(onset_cdf)
cut[i] = first_posterior_median(stage_entry_cdf[i])
cut[m] = first_posterior_median(exit_cdf)

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=1024

## Footer
Executes through semi_markov_infer.jl with zero-preserving message rules.
Stage j branches over its declared candidate dwells; deterministic dwell
chains advance to the next stage's branch entries weighted by the declared
per-stage dwell prior (uniform or metric-aligned). No Cartesian product of
all stage dwells is materialized, and all features read only visible cues.
