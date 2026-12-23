# Chord and lead-note compatibility

## GNNSection
CoupledHiddenMarkovModel

## GNNVersionAndFlags
GNN v1

## ModelName
Chord and lead-note compatibility

## ModelAnnotation
The Cartesian state is ordered by harmony first, then melody. These two
bar-level variables use the priors, transition matrices and independent
cue channels in harmony.gnn.md and melody.gnn.md. The weights below
favor chord tones while leaving positive probability for passing tones.

## StateSpaceBlock
x[16,type=int]
y_harmony[16,type=int]
y_melody[16,type=int]

## Connections
x>x
x>y_harmony
x>y_melody

## InitialParameterization
harmony_labels=["Cmaj7","Am7","Fmaj7","G7"]
melody_labels=["E4","G4","A4","B4","C5","D5"]
compatibility=[[3.2,2.8,0.9,2.2,3.4,0.8],[2.6,2.2,3.1,0.8,3.0,0.8],[2.8,0.85,3.4,0.55,3.3,0.9],[0.7,3.4,0.92,3.2,0.55,3.1]]

## Equations
prior_joint[h,m] = normalize(prior_harmony[h] * prior_melody[m] * compatibility[h,m])
transition_joint[h,m,h0,m0] = normalize(transition_harmony[h,h0] * transition_melody[m,m0] * compatibility[h,m])
x[1] ~ Categorical(prior_joint)
x[t] ~ DiscreteTransition(x[t-1], transition_joint)
y_harmony[t] ~ Categorical(emission_harmony[:,h(x[t])])
y_melody[t] ~ Categorical(emission_melody[:,m(x[t])])

## Time
Dynamic
DiscreteTime
TimeUnit=bar
ModelTimeHorizon=16

## ExecutionBounds
max_bars=64


## Footer
Normalize the prior across (h,m) and each transition independently across
(h,m) for its fixed predecessor (h0,m0). Multiply their two likelihoods
for a bar; each missing cue contributes a factor of one. The groove
graph remains probabilistically independent. For the filtered and smoothed
auditions, select the maximum-probability pair for each bar, then play its
two indices. The individual probabilities in the receipt sum out the other
component and their marginal modes can differ from those paired choices.
