# Tempo forecasting under delayed and missing cues

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Tempo forecasting under delayed and missing cues

## ModelAnnotation
Does emission-aware cue weighting improve period forecasts across delay, cue loss and tempo shocks? Discount a delivered cue by elapsed beats since its emission instead of its delivery. Each node carries one structured episode. The score node is restricted to evaluation.

## StateSpaceBlock
beat_period[1,type=float]
period_reports[1,type=float]
period_forecast[1,type=float]
outcome[1,type=float]

## Connections
beat_period>period_reports
period_reports>period_forecast
period_forecast>outcome
beat_period>outcome

## InitialParameterization
beats=32
shock_beat=13
nominal=500
shock=55
drift=3.0
jitter=15.0
late_delay=5
cue_loss=0.42
decay=0.65
prior_weight=0.24

## Equations
period_reports=observe(beat_period)
period_forecast=decide(period_reports)
outcome=score(beat_period,period_forecast)

## Time
Dynamic
DiscreteTime
ModelTimeHorizon=1

## ActInfOntologyAnnotation
beat_period=HiddenState
period_reports=Observation
period_forecast=Action
outcome=Outcome

## Footer
The episode unfolds inside the declared operators. This graph describes the information available at their boundaries.
