# Tempo recovery with one observed terminal anchor

## GNNSection
TerminalAnchorTempoChain

## GNNVersionAndFlags
GNN v1

## ModelName
Tempo recovery with one observed terminal anchor

## ModelAnnotation
An excerpt can end immediately after the first visible tempo sample
following a masked interval. Two consistent visible tempo and meter
samples on the left and one matching-meter sample at the right provide
a bounded case for the boundary-aware step decision. The score does not
supply evidence about meter or tempo beyond the excerpt.

## StateSpaceBlock
state[1024,type=int]
tempo[1024,type=float]
meter[1024,type=int]
edge[1024,type=int]
cut[1024,type=int]

## Connections
state>state
state>tempo
meter>edge
edge>state
state>cut

## InitialParameterization
left_anchor_count=2
right_terminal_anchor_count=1

## Equations
state[1] ~ Categorical(tempo_regime_prior)
state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)
terminal_support[run] = one_visible_terminal_tempo(run) * stable_left_tempo(run) * equal_visible_meter(run)
likelihood[t] = boundary_recovery_likelihood[t] * terminal_anchor_factor[t]
cut[run] = weighted_median(interior_change_posterior[run])

## Time
Dynamic
DiscreteTime
TimeUnit=eighth_note
ModelTimeHorizon=1024

## Footer
Add an interior recovery run only if its first following visible tempo
sample is also the final sample. Its value must differ from the mean
regime on the left by the strong anchor condition in tempo_boundary.gnn.md,
computed against the nearest left visible tempo. Require two
consecutive visible left tempo samples with the existing stability
tolerance. Require the two left meter samples and the terminal right
meter sample all to be visible and equal. If no right tempo sample is
visible, do not infer an anchored step. A singleton tempo between
missing intervals does not count as a terminal anchor.

Use tempo_recovery.gnn.md for the same transition and virtual evidence
factors. At the visible terminal sample, keep its tempo cue, downweight
the change regime by the declared terminal change weight, and choose
the existing native posterior median over the hidden interior. The
metrical gate, active-note take, and previous decisions outside the
added run stay unchanged.
