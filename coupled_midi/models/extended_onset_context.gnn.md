# Extended multi-scale onset context weights (nested sparse selection)

## GNNSection
ExtendedOnsetContextSequence

## GNNVersionAndFlags
GNN v1

## ModelName
Extended multi-scale flat onset context

## ModelAnnotation
Uses the same flat telescoping onset state chain as FlatOnsetPriorSequence and
LongDwellCompressedSequence, with entry context weights over ten visible
features (four original plus six prospective multi-scale features). Primary
calibration performs nested leave-one-work-out single-feature selection over
the six prospective features inside each training fold only; historical
extended comparators and long-dwell works are evaluated externally with
fresh-trained weights and never enter training.

## StateSpaceBlock
state[1024,type=int]
rate[32,type=float]
dwell[32,type=int]
hazard_schedule[1024,type=float]
attack_feature[1024,type=float]
act4_feature[1024,type=float]
atk8_feature[1024,type=float]
atk16_feature[1024,type=float]
pc8_feature[1024,type=float]
pc16_feature[1024,type=float]
rest4_feature[1024,type=float]
cut[32,type=int]

## Connections
state>state
state>rate
dwell>state
hazard_schedule>state
attack_feature>state
act4_feature>state
atk8_feature>state
atk16_feature>state
pc8_feature>state
pc16_feature>state
rest4_feature>state
state>cut

## InitialParameterization
l2_penalty=1.0
nonnegative=true
max_log_odds=1.5
window_pulses=4
candidate_features=["act4","atk8","atk16","pc8","pc16","rest4"]
entry_state_index=3
calibration_folds="nested_leave_one_work_out"

## Equations
state[1] ~ Categorical(initial_steady_prior)
state[t] ~ ExactMatrixTransition(state[t-1], hazard_transition[t-1])
hazard[t] = (t in S) ? 1 / remaining_count(t, S) : 0
context_factor[t] = exp(clip(sum_f(w_f * z_f[t]), -max_log_odds, max_log_odds))
w_f = argmin_{w >= 0} mean_masks[-log softmax(base_mask + clip(dot(w, z)))[true]] + 0.5 * l2_penalty * ||w||^2
f* = argmax_f inner_LOO_exact_then_mean_p(f) over candidate feature families
likelihood[t] = eight_bar_likelihood[t] * context_factor[t]
onset = first_posterior_median(first_crossing_probability)
cut[i] = onset + prefix_sum(dwell)[i]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_or_sixteenth_note
ModelTimeHorizon=1024

## Footer
Executes through semi_markov_infer.jl. The long-dwell compressed graph shares
the same entry-context factor applied to the sparse run-length onset segment.
Features read only visible capped note cues; no hidden tempo or meter truth.
