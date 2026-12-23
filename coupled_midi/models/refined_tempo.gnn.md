# Tempo regime with witnessed score re-entry

## GNNSection
RefinedTempoBoundaryChain

## GNNVersionAndFlags
GNN v1

## ModelName
Tempo regime with witnessed score re-entry

## ModelAnnotation
This graph extends the published tempo and change regime graph with a
positive-only observation of a visible attack after a visible rest.
A score re-entry can mark an abrupt tempo change even when the meter
stays the same. Missing notes are unknown rather than silent.

## StateSpaceBlock
state[1024,type=int]
tempo[1024,type=float]
boundary[1024,type=float]
reentry[1024,type=int]

## Connections
state>state
state>tempo
state>boundary
state>reentry

## InitialParameterization
reentry_emission_probability=[0.12,0.82]
minimum_rest_pulses=2
minimum_rest_coverage=0.25

## Equations
state[1] ~ Categorical(tempo_regime_prior)
state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)
tempo[t] ~ NormalMeanVariance(log(bpm[rate(state[t])]), cue_log_variance)
boundary[t] ~ Bernoulli(boundary_emission_probability[regime(state[t])])
reentry[t] ~ Bernoulli(reentry_emission_probability[regime(state[t])])

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Import the prior, transition, tempo and boundary probabilities, state
order, and plateau decoder unchanged from tempo_boundary.gnn.md.
A rest pulse has no witnessed attack or sustain in any note-grid cell,
and each cell has at least minimum_rest_coverage of the witnessed pitch
lanes observed. Consecutive rest pulses accumulate a count, reset by
a sounding pulse or insufficient coverage. The first pulse with a
witnessed attack after minimum_rest_pulses supports a boundary.
Apply the new likelihood only inside an eligible tempo gap, including
its first newly visible pulse. Eligibility uses the published plateau
decoder's stable and separated visible endpoint tests. A pulse without
this positive observation has likelihood one in both regimes.
Use only native RxInfer marginals in the published plateau decoder.
