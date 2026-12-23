# Cross-validated nonnegative symbolic context weights for flat onset priors

## GNNSection
LearnedContextWeightsSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Learned flat-prior contextual

## ModelAnnotation
Same flat telescoping eight-bar onset chain as FlatOnsetPriorSequence, but
the four symbolic feature weights are fitted by L2-regularized conditional
logit on training-work masks and constrained nonnegative. Primary evaluation
uses leave-one-work-out folds with historical extended-bracket comparators
kept separate from fresh-corpus training and summaries.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
hazard_schedule[1024,type=float]
attack_feature[1024,type=float]
bass_feature[1024,type=float]
harmonic_feature[1024,type=float]
phrase_feature[1024,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
hazard_schedule>state
attack_feature>state
bass_feature>state
harmonic_feature>state
phrase_feature>state
state>cut

## InitialParameterization
l2_penalty=1.0
nonnegative=true
max_log_odds=1.5
window_pulses=4
entry_state_index=3
calibration_folds="leave_one_work_out"

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], hazard_transition[t-1])
hazard[t] = (t in S) ? 1 / remaining_count(t, S) : 0
context_factor[t] = exp(clip(sum_f(w_f * z_f[t]), -max_log_odds, max_log_odds))
w_f = argmin_{w >= 0 or w free} mean_masks[-log softmax(base_mask + clip(dot(w, z)))[true]] + 0.5 * l2_penalty * ||w||^2
likelihood[t] = eight_bar_likelihood[t] * context_factor[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=1024

## Footer
Executes through semi_markov_infer.jl. Fold weights are emitted as a JSON
receipt for every held-out work; features read only visible capped note cues
and never hidden tempo or meter truth. Signed free weights are reported only
as a negative ablation.
