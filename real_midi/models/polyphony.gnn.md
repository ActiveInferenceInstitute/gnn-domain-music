# Polyphonic onset and sustain

## GNNSection
PolyphonicFactorialChain

## GNNVersionAndFlags
GNN v1

## ModelName
Polyphonic onset and sustain

## ModelAnnotation
Each audible pitched MIDI track, channel and pitch forms a separate
three-state chain on a sixteenth-note grid. Simultaneous active lanes
yield polyphony. Lanes are selected from surviving cues, never from
hidden reference events. Repeated observed onsets retrigger the note.

## StateSpaceBlock
state[2048,256,type=int]
cue[2048,256,type=int]
context[2048,256,type=float]

## Connections
state>state
state>cue
context>state

## InitialParameterization
labels=["silent","attack","sustain"]
prior=[0.93,0.06,0.01]
transition=[[0.971,0.08,0.25],[0.028,0.02,0.025],[0.001,0.90,0.725]]
emission=[[0.99,0.006,0.008],[0.005,0.988,0.004],[0.005,0.006,0.988]]
steps_per_quarter=4
max_frames=2048
max_lanes=256
register_octave_weight=2.2
repetition_weight=2.1

## Equations
state[1,l] ~ Categorical(prior)
state[t,l] ~ DiscreteTransition(state[t-1,l], transition)
cue[t,l] ~ DiscreteTransition(state[t,l], emission)
likelihood[t,l] = observed_emission[t,l] * missing_context_likelihood[t,l]

## Time
Dynamic
DiscreteTime
TimeUnit=sixteenth_note
ModelTimeHorizon=2048

## Footer
Matrices are column-stochastic. The likelihood is the observed
categorical emission when a cue exists, or one when absent. Only on
missing cells, multiply the active states by register_octave_weight
when an observed note of the same pitch class in the same track and
channel is active. Multiply an active state by repetition_weight for a
matching visible active state one observed measure ahead or behind.
The measure length comes from the nearest preceding visible meter cue,
or 4/4 before one exists. Normalize virtual evidence only up to a common
positive factor. Sample the score on the closest grid boundary; note
durations have at least one cell. If source events share a lane, attack
takes precedence over sustain. Decode per-cell marginal modes where
evidence is masked and use the exact visible cell labels elsewhere.
