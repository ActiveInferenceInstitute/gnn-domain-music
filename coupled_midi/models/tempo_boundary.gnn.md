# Coupled tempo and change regime

## GNNSection
CoupledTempoBoundaryChain

## GNNVersionAndFlags
GNN v1

## ModelName
Coupled tempo and change regime

## ModelAnnotation
A joint state combines log BPM with a steady or change regime.
Evidence for the change regime comes from changes in the first-stage
meter posterior, and from contrast in witnessed polyphonic onset
density. Visible tempo measurements supply the same log-BPM cue
model as in the published baseline.

## StateSpaceBlock
state[1024,type=int]
tempo[1024,type=float]
boundary[1024,type=float]

## Connections
state>state
state>tempo
state>boundary

## InitialParameterization
regime_labels=["steady","change"]
regime_prior=[0.94,0.06]
regime_transition=[[0.955,0.82],[0.045,0.18]]
steady_identity=0.97
steady_log_sd=0.025
change_log_sd=0.13
change_jump_fraction=0.72
meter_boundary_gain=0.82
density_boundary_gain=0.38
density_lookaround_pulses=4
cue_log_sd=0.027
likelihood_floor=1e-14
max_tempo_states=48
strong_anchor_log_span=0.24
anchor_stability_log_tolerance=0.055
boundary_emission_probability=[0.16,0.78]
boundary_soft_floor=0.35
plateau_change_probability=0.08

## Equations
state[1] ~ Categorical(tempo_regime_prior)
state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)
tempo[t] ~ NormalMeanVariance(log(bpm[rate(state[t])]), cue_log_variance)
boundary[t] ~ Bernoulli(boundary_emission_probability[regime(state[t])])

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Use the published tempo GNN prior and candidate range. Add exact visible
BPM anchors to that candidate set; retain frequent anchors first if the
set reaches max_tempo_states. In the steady regime, stay with
steady_identity or take a narrow Gaussian step in log BPM. The change
regime mixes a wider centered Gaussian step and a uniform jump.
Multiply each destination rate distribution by the probability of the
destination regime given the previous regime.

The soft boundary cue combines adjacent meter-marginal total variation
with relative contrast of visible note-attack density across its left
and right windows. Do not use hidden tempo, missingness edge locations,
or source annotations inside a gap as observations. Both rate and
regime posteriors are solved by the same categorical RxInfer chain.

Decode to the visible tempo map outside gaps and to the posterior
log-tempo mean inside gaps. If the audited chain supports a single
abrupt change between two stable visible plateaus, project that gap
onto the two plateau rates, separated at the strongest posterior
change-regime pulse. A plateau uses two adjacent measurements within
anchor_stability_log_tolerance, and the plateaus must differ by
strong_anchor_log_span in log BPM. Require the change marginal at the cut to exceed
plateau_change_probability. Store the selected cut and the
marginal change probability in the receipt.
