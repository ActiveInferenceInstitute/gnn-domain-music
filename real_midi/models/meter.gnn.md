# Meter and position in measure

## GNNSection
CyclicMeterChain

## GNNVersionAndFlags
GNN v1

## ModelName
Meter and position in measure

## ModelAnnotation
A state is a pair of time signature and phase within its measure, in
eighth-note units. A score may change signature at a measure boundary
or enter a new phase-zero state between normal boundaries. Polyphonic
onset density gives an uncertain rhythmic cue without revealing hidden
MIDI meter events or ground-truth note onsets.

## StateSpaceBlock
state[1024,type=int]
signature[1024,type=int]
accent[1024,type=int]

## Connections
state>state
state>signature
state>accent

## InitialParameterization
signatures=[[2,4],[3,4],[4,4],[2,2],[3,2],[3,8],[6,8],[9,8],[12,8],[5,4],[7,8]]
stay_probability=0.96
interior_change_probability=0.002
transition_floor=0.0000000001
signature_reliability=0.98
accent_probability=[0.57,0.42,0.26]
accent_min_attacks=2
steps_per_quarter=2
max_frames=1024

## Equations
state[1] ~ Categorical(uniform_signature_phase_prior)
state[t] ~ DiscreteTransition(state[t-1], cyclic_meter_transition)
signature[t] ~ Categorical(signature_confusion[state[t]])
accent[t] ~ Bernoulli(accent_probability[phase_class(state[t])])

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Uniform prior over signatures and then phases. Within a signature,
advance one phase modulo its length. At wrap, use stay_probability;
else use one minus interior_change_probability. Distribute remaining
mass over phase zero of other signatures. Add transition_floor and
renormalize. Signature confusion is uniform over other signatures.
Accent classes are phase zero, other denominator beats, and subdivisions.
At each pulse, accent is present when at least accent_min_attacks
visible note attacks occur during the pulse. If any attack-cell cue in the
pulse is masked, a subthreshold attack count is unknown. The signature
and accent likelihoods multiply. Decode a meter by summing over phases
before choosing its highest posterior mass.
