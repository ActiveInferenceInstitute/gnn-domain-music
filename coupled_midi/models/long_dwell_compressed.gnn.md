# Long-dwell compressed semi-Markov state graph

## GNNSection
LongDwellCompressedSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Long-dwell compressed ordered tempo sequence

## ModelAnnotation
Compresses long intermediate dwells (>32 pulses and arbitrary length) into
duration-run-length segment states indexed by admissible eight-bar onset.
Instead of two states per dwell pulse, one state per onset per ordered stage
run is kept; time-inhomogeneous sparse hazard transitions switch segment only
at scheduled cut frames, preserving exact flat telescoping onset priors.

## StateSpaceBlock
state[4096,type=int]
rate[32,type=float]
dwell[32,type=int]
hazard_schedule[2048,type=float]
onset[8,type=int]
cut[32,type=int]

## Connections
state>state
rate>state
dwell>state
hazard_schedule>state
state>onset
state>cut

## InitialParameterization
attack_gain=0.18
max_support_onsets=8
compression="duration_run_length_sparse_hazard"
entry_state_index=0

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], sparse_run_length_transition[t-1])
hazard[t] = (t in S) ? 1 / remaining_count(t, S) : 0
run_start[onset_id][j] = cumulative_published_dwells[j]
segment[onset_id][j] advances to j+1 exactly at frame onset_id + run_start[onset_id][j+1]
likelihood[t] = bracket_support[t] * attack_boundary_factor[t]
onset = first_posterior_median(onset_probability)
cut[j] = onset + cumulative_published_dwells[j]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=2048

## Footer
Executes through semi_markov_infer.jl. Run-length segment states replace
per-pulse dwell expansion; only a sparse set of scheduled cut frames carries
change-boundary transitions/attack evidence. State count is
1 + |S| * (number of ordered stages), independent of dwell length. All cues
are visible note observations only.
