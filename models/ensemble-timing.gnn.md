# Online timing in delayed musical ensembles

## GNNSection
Dynamic multi-agent generative process

## GNNVersionAndFlags
GNN v1
Project-specific procedural bindings

## ModelName
Online timing in delayed musical ensembles

## ModelAnnotation
The duet and quartet each play a sequence of score-aligned notes. The continuous oscillator phases, the scheduled score pulse and the categorical leader are evaluator state. Local clocks and delayed partner onsets are admissible forecast inputs. Acoustic cue symbols are imperfect indicators and can be masked. Axis sizes below record the largest fixture ensemble.

## StateSpaceBlock
pulse[32,type=float]
leader[32,type=int]
phase[32,4,type=float]
onset[32,4,type=float]
cue[32,4,type=int]
delivery[32,4,type=float]
local_period[31,4,type=float]
role[31,4,4,type=float]
prediction[31,4,4,type=float]
cost[31,4,type=float]
recovery[1,type=int]

## Connections
pulse>onset
leader>phase
leader>cue
phase>onset
onset>delivery
delivery>local_period
delivery>role
cue>role
local_period>prediction
role>prediction
prediction>cost
onset>recovery

## AxisBindings
beat=32:Config.beats
forecast=31:Config.beats-1
player=4:Config.voices
policy=3:Filter

## FactorBindings
pulse=score_clock
leader=generate_playback
phase=generate_playback
onset=Playback.onsets_ms
cue=Playback.cues
delivery=observations
local_period=Forecast.period_ms
role=History._roles
prediction=History.step
cost=Forecast.correction_ms
recovery=timing

## InitialParameterization
ensemble_sizes=[2,4]
period_ms=500.0
new_period_ms=470.0
switch_beat=17
impulse_beat=12
impulse_player=1
impulse_ms=60.0
phase_retention=0.65
innovation_bound_ms=2.0
leader_phase_ms=-6.0
delay_ms=120.0
leader_cue_probability=0.7
follower_cue_probability=0.18
period_gain=0.25
phase_gain=0.6
role_hazard=0.06
role_timing_scale_ms=24.0
recovery_limit_ms=20.0
recovery_run=3
start_ms=0.0
role_prior=uniform

## PriorBindings
role_prior=uniform_role
period_ms=Config.period_ms

## ActionSpace
fixed
symmetric
switching

## Equations
clock[b] = clock[b-1] + period[b]
phase[b,i] = retention*phase[b-1,i] + (1-retention)*role_offset[b,i] + impulse[b,i] + innovation[b,i]
onset[b,i] = clock[b] + phase[b,i]
delivery[b,i] = onset[b,i] + delay_ms
period[b,i] = period[b-1,i] + period_gain*(onset[b,i]-onset[b-1,i]-period[b-1,i])
prior[b] = (1-role_hazard)*role[b-1] + role_hazard*uniform(player)
role[b] = normalize(prior[b]*cue_and_timing_weights)
project[b,j] = latest_time[j] + (b+1-latest_beat[j])*period[b,i]
prediction[b,i,j] = project[b,j] + phase_gain*(phase_reference[b,i]-project[b,j])
cost[b,i] = mean_j(abs(prediction[b,i,j]-project[b,j]))
spread[b] = max_i(onset[b,i])-min_i(onset[b,i])

## Time
DiscreteScore
ContinuousOnsets
ModelTimeHorizon=32
TimeUnit=ms

## Footer
An observer never forecasts its own onset. Missing partner projections inherit the admissible reference, and the diagonal of the prediction matrix is absent. Forecast and recovery metrology are calculated after the immutable playback. Policy enumerates alternative decision records with shared observations and identical target axes.
