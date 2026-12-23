# Onset-conditioned sparse multi-cut dwell state graph

## GNNSection
OnsetConditionedDwellSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Onset-conditioned sparse multi-cut dwell

## ModelAnnotation
Fixes the multi-cut path-prior dilution negative result. Admissible onset
probabilities are exact uniform 1/|S| under flat telescoping hazards, and
dwell combinations are normalized per onset over combinations that fit inside
the masked bracket. States are sparse run-length segments keyed by
(onset, stage, cumulative offset, branch), so state count does not scale with
dwell pulse length or the Cartesian product of stage paths.

## StateSpaceBlock
state[4096,type=int]
rate[32,type=float]
dwell_branch[64,type=int]
hazard_schedule[2048,type=float]
onset[8,type=int]
cut[32,type=int]

## Connections
state>state
rate>state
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
max_states=512

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], conditioned_sparse_transition[t-1])
hazard[t] = (t in S) ? 1 / remaining_count(t, S) : 0
P(onset = s) = 1 / |S|
P(branch_path | onset = s) = prod_j pi_j(b_j) / Z(s) for feasible paths with s + sum_j d_j <= end - 1
run[onset_id][stage] advances only at frame onset_id + cumulative_dwell
likelihood[t] = bracket_support[t] * attack_boundary_factor[t]
onset = first_posterior_median(onset_cdf)
cut[j] = first_posterior_median(stage_entry_cdf[j])

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=2048

## Footer
Executes through semi_markov_infer.jl. Feasible branch paths and per-onset
normalizers Z(s) are computed in Python before graph construction; each state
is a sparse run-length segment, never a per-pulse expansion. All features read
only visible note observations.
