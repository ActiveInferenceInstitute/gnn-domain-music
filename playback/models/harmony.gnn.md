# Four-Chord Harmony

## GNNSection
HiddenMarkovModel

## GNNVersionAndFlags
GNN v1

## ModelName
Four-Chord Harmony

## ModelAnnotation
One chord per bar. A chord label can be unavailable or mistaken.
The state and cue share the same ordered vocabulary. Transition columns
index the previous chord and emission columns index the latent chord.

## StateSpaceBlock
x[16,type=int]
y[16,type=int]

## Connections
x>x
x>y

## InitialParameterization
labels=["Cmaj7","Am7","Fmaj7","G7"]
prior=[0.94,0.02,0.02,0.02]
transition=[[0.11,0.03,0.04,0.86],[0.81,0.14,0.03,0.04],[0.04,0.80,0.12,0.04],[0.04,0.03,0.81,0.06]]
emission=[[0.80,0.12,0.03,0.05],[0.12,0.80,0.05,0.03],[0.03,0.05,0.80,0.12],[0.05,0.03,0.12,0.80]]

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
ppq=480
tempo_us_per_quarter=555556
beats_per_bar=4
bass_program=33
keys_program=4
bass_pitches=[[36,43,48],[33,40,45],[41,48,53],[43,50,55]]
key_pitches=[[55,59,60,64],[55,57,60,64],[53,57,60,64],[53,55,59,62]]
bass_pattern=[[0,0,360,84],[960,1,170,71],[1440,2,220,77]]
key_pattern=[[0,0,800,60],[0,1,800,62],[0,2,650,65],[240,3,460,72],[720,2,180,58],[960,1,580,59],[1200,3,330,70],[1680,2,195,60]]

## ExecutionBounds
max_bars=64


## Footer
At t=2 through 16 apply the transition. Use constant likelihood over states when the
cue is missing. Three musical realizations use cue symbols, posterior
marginal modes, and a seeded joint generative sample respectively.
Bass and keys patterns each contain [tick, voicing index (zero-based),
duration ticks, base velocity]. A missing harmony cue silences both parts.
