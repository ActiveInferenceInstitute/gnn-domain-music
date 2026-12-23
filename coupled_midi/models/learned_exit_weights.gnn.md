# Cross-validated nonnegative symbolic exit-cue weights for calibrated dwell

## GNNSection
LearnedExitWeightsDwellSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Learned calibrated exit dwell

## ModelAnnotation
Same 2-cut flat telescoping branching dwell graph as CalibratedDwellTempoSequence,
with the exit-boundary symbolic feature weights fitted by L2-regularized
conditional logit over valid (onset, dwell) pairs on training works and
constrained nonnegative. Leave-one-work-out folds keep each held-out work out
of weight fitting.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell_branch[8,type=int]
hazard_schedule[1024,type=float]
exit_feature[1024,type=float]
onset[1,type=int]
exit[1,type=int]

## Connections
state>state
state>rate
dwell_branch>state
hazard_schedule>state
exit_feature>state
state>onset
state>exit

## InitialParameterization
attack_gain=0.18
bar_multiple_bonus=2.0
half_bar_bonus=1.5
quarter_bonus=1.2
l2_penalty=1.0
nonnegative=true
max_log_odds=1.5
window_pulses=4
calibration_folds="leave_one_work_out"

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], branching_hazard_transition[t-1])
likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * entry_support[t] * exit_context_factor[t]
exit_context_factor[e] = exp(clip(sum_f(w_f * z_f[e]), -max_log_odds, max_log_odds))
w_f = argmin_{w >= 0 or w free} mean_masks[-log softmax(base_pair_mask + clip(dot(w, z_exit)))[true_pair]] + 0.5 * l2_penalty * ||w||^2
dwell_posterior[b] = sum_t(P(entry_change_b[t]))
onset = first_posterior_median(onset_cdf)
exit = first_posterior_median(exit_cdf)

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=1024

## Footer
Executes through semi_markov_infer.jl. Base pair log-weights contain only
visible attack-boundary factors and the declared dwell prior; features read
only visible capped note observations. Signed free weights are reported only
as a negative ablation.
