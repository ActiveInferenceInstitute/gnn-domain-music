# Coupled polyphonic attack and onset opportunity

## GNNSection
CoupledAttackChain

## GNNVersionAndFlags
GNN v1

## ModelName
Coupled polyphonic attack and onset opportunity

## ModelAnnotation
Each witnessed pitched lane has a six-state Cartesian chain
(silent, attack, sustain) by (quiet, opportunity). Other lanes supply
observations of shared onset opportunities. A lane can attack without a
peer, and a peer attack need not trigger this lane.

## StateSpaceBlock
state[2048,256,type=int]
own[2048,256,type=int]
peer[2048,256,type=int]
motif[2048,256,type=float]

## Connections
state>state
state>own
state>peer
motif>state

## InitialParameterization
note_labels=["silent","attack","sustain"]
regime_labels=["quiet","opportunity"]
regime_prior=[0.83,0.17]
regime_transition=[[0.86,0.65],[0.14,0.35]]
attack_gain=[0.55,5.5]
peer_cue_probability=[0.15,0.86]
coattack_min_examples=2
attack_rate_pseudocount=[1.0,1.0]
coattack_prior_exposure=10
coattack_max_gain=4.0
repeat_attack_gain=2.6
repeat_lags_measures=[1,2]
decision_attack_probability=0.18
decision_likelihood_ratio=0.48

## Equations
state[1,l] ~ Categorical(note_regime_prior)
state[t,l] ~ DiscreteTransition(state[t-1,l], note_regime_transition)
own[t,l] ~ Categorical(note_emission[note(state[t,l])])
peer[t,l] ~ Bernoulli(peer_cue_probability[regime(state[t,l])])
likelihood[t,l] = own_likelihood[t,l] * peer_likelihood[t,l] * motif_likelihood[t,l]

## Time
Dynamic
DiscreteTime
TimeUnit=sixteenth_note
ModelTimeHorizon=2048

## Footer
Use the published polyphony GNN for the note prior, note transition,
and own cue channel. For each current regime, multiply the destination
attack component by attack_gain and renormalize each note distribution.
Multiply by the destination regime probability given the previous regime
to obtain a column of the joint transition. The prior is constructed in
the same way. A peer cue is an attack in another observed lane. Peer
absence is only known when at least one other lane is visible.

On masked own cells only, multiply the attack likelihood by the strongest
supported peer coattack lift and by repeat_attack_gain if a visible
same-lane attack is one configured measure offset away. The coattack
lift uses the same piece's paired visible cells, with a pseudocount
mean equal to the lane's visible attack rate. Require the configured
number of coattacks. Use the most likely meter from the first-stage
meter GNN to set the measure length. The support window can use past
and future visible cues; no hidden cell contributes to any feature.

For a masked note, favor an attack when its marginal probability exceeds
decision_attack_probability and its ratio to the strongest alternative
exceeds decision_likelihood_ratio. Otherwise use the marginal mode.
Visible note cells remain fixed in both compared systems.
