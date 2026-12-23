# Local score tempo

## GNNSection
TempoChain

## GNNVersionAndFlags
GNN v1

## ModelName
Local score tempo

## ModelAnnotation
Native MIDI tempo annotations provide noisy Gaussian evidence in log
beats per minute. Tempo states are categorical and persistent, with a
local-neighbor component and a global jump component for abrupt changes.

## StateSpaceBlock
state[1024,type=int]
cue[1024,type=float]

## Connections
state>state
state>cue

## InitialParameterization
bpm=[24,28,30,33,36,40,45,50,55,60,66,72,80,88,96,104,112,120,132,144,160,176,192,208,224,240,264,288,300,336,384]
prior_center_bpm=104
prior_log_sd=0.5
likelihood_floor=1e-20
observation_log_sd=0.035
stay_probability=0.92
jump_fraction=0.20
local_log_sd=0.10
steps_per_quarter=2
max_frames=1024

## Equations
state[1] ~ Categorical(log_tempo_prior)
state[t] ~ DiscreteTransition(state[t-1], sticky_tempo_transition)
cue[t] ~ NormalMeanVariance(log(bpm[state[t]]), observation_log_variance)

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
The prior is a Gaussian density on the log BPM candidate values,
normalized to a mass function. A transition is a mixture of staying,
a log-BPM Gaussian centered on the current candidate, and uniform
jumps. jump_fraction is the share of non-stay mass assigned uniformly.
Relative Gaussian weights are floored at likelihood_floor for native
numerical stability. Missing tempo cues contribute constant likelihood. Exact visible MIDI
tempo events are retained; inferred events use the grid and candidate
BPM values, converted back to microseconds per quarter note.
