# Extended multi-scale symbolic exit-cue weights for calibrated dwell

## GNNSection
ExtendedExitCuesDwellSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Extended multi-scale calibrated exit dwell

## ModelAnnotation
Extends the 4-family calibrated dwell exit cues with six prospective
multi-scale visible features (active-density contrast over 4 pulses,
attack-density contrast over 8 and 16 pulses, pitch-class novelty over 8 and
16 pulses, and active-lane presence contrast over 4 pulses). All features use
visible capped note observations only. Weights are fitted by L2-regularized
nonnegative conditional logit over valid (onset, dwell) pairs in
leave-one-work-out folds; signed weights are a negative ablation.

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
extended_windows=[2,4,8,16]
calibration_folds="leave_one_work_out"

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], branching_hazard_transition[t-1])
likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * entry_support[t] * exit_context_factor[t]
exit_context_factor[e] = exp(clip(sum_f(w_f * z_f[e]), -max_log_odds, max_log_odds))
w_f = argmin_{w >= 0 or w free} mean_masks[-log softmax(base_pair_mask + clip(dot(w, z_exit)))[true_pair]] + 0.5 * l2_penalty * ||w||^2
features = {attack, bass, harmonic, phrase, act4, atk8, atk16, pc8, pc16, rest4}
dwell_posterior[b] = sum_t(P(entry_change_b[t]))
onset = first_posterior_median(onset_cdf)
exit = first_posterior_median(exit_cdf)

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=1024

## Footer
Executes through semi_markov_infer.jl with the calibrated dwell state layout.
The stage builder recomputes extended exit weights from visible notes only;
the four original families are reused verbatim so setting the six new weights
to zero reproduces the original calibrated dwell packet exactly.
