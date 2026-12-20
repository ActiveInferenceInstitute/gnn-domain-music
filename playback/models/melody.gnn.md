# Lead-note contour

## GNNSection
HiddenMarkovModel

## GNNVersionAndFlags
GNN v1

## ModelName
Lead-note contour

## ModelAnnotation
A lead voice uses one note class per bar. Nearby pitches are relatively
likely to follow each other. The cue channel reports a possibly corrupted
lead note in the same ordered vocabulary.

## StateSpaceBlock
x[16,type=int]
y[16,type=int]

## Connections
x>x
x>y

## InitialParameterization
labels=["E4","G4","A4","B4","C5","D5"]
prior=[0.38,0.31,0.10,0.06,0.12,0.03]
transition=[[0.20,0.22,0.08,0.04,0.08,0.05],[0.48,0.20,0.24,0.12,0.11,0.06],[0.14,0.32,0.20,0.24,0.17,0.12],[0.06,0.14,0.22,0.22,0.23,0.19],[0.09,0.08,0.19,0.28,0.24,0.36],[0.03,0.04,0.07,0.10,0.17,0.22]]
emission=[[0.80,0.10,0.03,0.01,0.01,0.01],[0.12,0.76,0.10,0.03,0.02,0.01],[0.04,0.10,0.74,0.11,0.05,0.02],[0.02,0.02,0.09,0.73,0.12,0.05],[0.01,0.01,0.03,0.10,0.73,0.13],[0.01,0.01,0.01,0.02,0.07,0.78]]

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
program=73
pitches=[64,67,69,71,72,74]
pattern=[[480,528,92],[1200,150,72],[1440,288,87]]

## ExecutionBounds
max_bars=64


## Footer
At t=2 through 16 apply the transition. A missing observation contributes
constant likelihood. Each event is [tick, duration ticks, velocity] on the
lead channel. All events in the bar play the selected absolute MIDI pitch
and receive the same clock, offbeat and velocity rules as other voices.
