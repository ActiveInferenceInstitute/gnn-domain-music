# Harmonic inference after modulation

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Harmonic inference after modulation

## ModelAnnotation
Can discounting old pitch-class evidence improve tonal-center estimates after unannounced modulation? Discount older diatonic compatibility evidence to adapt to a modulation. Each node carries one structured episode. The score node is restricted to evaluation.

## StateSpaceBlock
tonal_center[1,type=float]
pitch_classes[1,type=float]
key_estimate[1,type=float]
outcome[1,type=float]

## Connections
tonal_center>pitch_classes
pitch_classes>key_estimate
key_estimate>outcome
tonal_center>outcome

## InitialParameterization
bars=36
modulation=17
relative_move=0.72
tonic_rate=0.4
note_error=0.13
detection=0.93
retention=0.76

## Equations
pitch_classes=observe(tonal_center)
key_estimate=decide(pitch_classes)
outcome=score(tonal_center,key_estimate)

## Time
Dynamic
DiscreteTime
ModelTimeHorizon=1

## ActInfOntologyAnnotation
tonal_center=HiddenState
pitch_classes=Observation
key_estimate=Action
outcome=Outcome

## Footer
The episode unfolds inside the declared operators. This graph describes the information available at their boundaries.
