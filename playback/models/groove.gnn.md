# Pocket and Swing

## GNNSection
HiddenMarkovModel

## GNNVersionAndFlags
GNN v1

## ModelName
Pocket and Swing

## ModelAnnotation
Each bar has a latent straight, swinging, or laid-back pocket. A timing
cue classifies a bar into one of the same three states with confusion.
Transition columns index the previous pocket and emission columns index
the latent pocket. This factor graph is independent of the harmony graph.

## StateSpaceBlock
x[16,type=int]
y[16,type=int]

## Connections
x>x
x>y

## InitialParameterization
labels=["straight","swing","laid-back"]
prior=[0.90,0.07,0.03]
transition=[[0.77,0.09,0.26],[0.18,0.82,0.10],[0.05,0.09,0.64]]
emission=[[0.81,0.13,0.08],[0.14,0.79,0.10],[0.05,0.08,0.82]]

## Equations
x[1] ~ Categorical(prior)
x[t] ~ DiscreteTransition(x[t-1], transition)
y[t] ~ DiscreteTransition(x[t], emission)

## Time
Dynamic
DiscreteTime
TimeUnit=bar
ModelTimeHorizon=16

## MIDIPlayback
offbeat_shift_ticks=[0,75,34]
clock_shift_ticks=[0,0,33]
velocity_offset=[0,8,-10]
drum_pattern=[[0,36,108,79],[480,38,105,75],[960,36,108,72],[1440,38,105,79],[0,42,74,60],[240,42,62,43],[480,42,74,62],[720,42,62,44],[960,42,74,59],[1200,42,62,43],[1440,42,74,61],[1680,46,89,52]]

## ExecutionBounds
max_bars=64


## Footer
At t=2 through 16 apply the transition. Use constant likelihood over states when the
cue is missing. Add the bar-level clock shift to every onset, plus the
offbeat shift at ticks congruent to half a beat. Add the velocity offset
and clamp to 1–127. Drum entries are [tick, GM note, duration ticks,
base velocity] on MIDI channel 10. A missing groove cue silences drums
and applies zero shift and zero velocity offset to bass and keys.
