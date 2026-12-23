# Boundary-aware recovery of masked tempo changes

## GNNSection
BoundaryAwareTempoChain

## GNNVersionAndFlags
GNN v1

## ModelName
Boundary-aware recovery of masked tempo changes

## ModelAnnotation
The meter-gated tempo graph distinguishes a witnessed onset during a
masked run from a witnessed onset at its first newly visible sample.
The latter is weak temporal evidence about the hidden interval. When
two stable, distinct tempo plateaus bracket a gap in stable meter and
there is no admitted interior witness, decode an interior cut from the
native change posterior rather than using the first reobserved tempo
sample as an exact cut time.

## StateSpaceBlock
state[1024,type=int]
tempo[1024,type=float]
reentry[1024,type=int]
gate[1024,type=int]
edge[1024,type=int]
cut[1024,type=int]

## Connections
state>state
state>tempo
state>reentry
gate>reentry
edge>reentry
edge>state
state>cut

## InitialParameterization
terminal_change_weight=0.15
interior_uniform_fraction=0.25

## Equations
state[1] ~ Categorical(tempo_regime_prior)
state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)
likelihood[t] = published_tempo_likelihood[t] * admitted_reentry_likelihood[t] * terminal_change_likelihood[t]
cut[run] = weighted_median(interior_change_posterior[run])

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Use the published tempo, refined re-entry, and meter gate GNNs. A stable,
well-anchored tempo plateau gap is a maximal missing-tempo run that
satisfies the refined tempo plateau check and has stable meter anchors
under tempo_gate.gnn.md. If the gate admits an interior re-entry, use the
existing model and decoder for that run. Otherwise censor re-entry
evidence at the first observed right-hand pulse. At that pulse multiply
the published change-state likelihood by terminal_change_weight. The
steady-state likelihood remains unchanged. This is a relative likelihood
factor and does not change the transition matrix. The first right-hand
sample remains visible at its original measured tempo.

Normalize the native change-regime posterior over interior grid pulses.
Mix with a uniform interior distribution by interior_uniform_fraction
and choose the first pulse whose cumulative probability reaches 0.5.
This minimizes the posterior expected absolute pulse error under the
declared mixture. Decode one step from the exact left anchor rate to the
exact right anchor rate at the chosen pulse. Leave other tempo runs,
visible tempo events, capped notes and meter events unchanged. A step
can be recovered to within the benchmark tolerance without its inferred
pulse being equal to the exact original MIDI tick.
