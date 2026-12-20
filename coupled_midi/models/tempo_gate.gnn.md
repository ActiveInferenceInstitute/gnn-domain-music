# Meter-gated tempo re-entry

## GNNSection
MeterGatedTempoChain

## GNNVersionAndFlags
GNN v1

## ModelName
Meter-gated tempo re-entry

## ModelAnnotation
A witnessed rest-to-attack re-entry can localize a tempo change when the
surrounding meter is stable. A difference or ambiguity between witnessed
meter anchors leaves the existing meter-informed tempo likelihood intact.
The note attack cap and sustain decisions are unchanged.

## StateSpaceBlock
state[1024,type=int]
tempo[1024,type=float]
boundary[1024,type=float]
meter[1024,type=int]
reentry[1024,type=int]
gate[1024,type=int]

## Connections
state>state
state>tempo
state>boundary
state>reentry
meter>gate
gate>reentry

## InitialParameterization
meter_anchor_count=2
meter_anchor_radius_pulses=4

## Equations
state[1] ~ Categorical(tempo_regime_prior)
state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)
tempo[t] ~ NormalMeanVariance(log(bpm[rate(state[t])]), cue_log_variance)
boundary[t] ~ Bernoulli(boundary_emission_probability[regime(state[t])])
gate[t] = stable_visible_meter_anchors(masked_tempo_run[t])
reentry[t] ~ Bernoulli(reentry_emission_probability[regime(state[t])])
likelihood[t] = published_tempo_likelihood[t] * gated_reentry_likelihood[t]

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Start from tempo_boundary.gnn.md and refined_tempo.gnn.md. Keep their
priors, destination-regime transition, visible tempo anchors, and
boundary evidence. Determine the gate once per maximal masked tempo run.
Read the nearest meter_anchor_count visible meter samples on each side
within meter_anchor_radius_pulses of that side. Each side must agree
internally, and the two side signatures must agree. Do not read an
unavailable meter sample. Missing, conflicting, or changing meter anchors
make the re-entry factor neutral throughout the run and at the first
following visible tempo pulse. In a supported run, apply the positive
re-entry factor only where the prior witnessed-rest and stable-tempo
conditions are met. The visible tempo event map remains exact outside
declared gaps. The dashboard exposes the fixed native transition,
the two-row native emission matrix at each pulse, and the native
rate-by-regime posterior. Its cue-weighted transition is a derived
column-normalized view, not a second inferred transition model.
