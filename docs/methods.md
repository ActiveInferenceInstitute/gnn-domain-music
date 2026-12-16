# Delayed ensemble timing methods

The fixture `fixtures/small.json` runs the duet followed by the quartet, each with 32 score beats. Player IDs are zero-based. Beat labels are one-based. Times, onset differences, period estimates and correction costs use milliseconds. The first score pulse is at 0 ms. The clock advances by 500 ms per beat until the advance into beat 17, when the new period is 470 ms and leadership switches from player 0 to player 1. One player receives a 60 ms impulse at beat 12.

## World and event sequence

1. For each beat, advance the score clock if needed, set the categorical role, update every oscillator phase and emit one onset and one cue per player. For residual phase, compute `retention * previous_phase + (1 - retention) * role_offset + innovation + impulse`. The onset is pulse plus phase. The follower offset is zero and the leader offset is -6 ms.
2. Require the last onset of a beat to be strictly earlier than the first onset of the next beat. This structural precondition keeps the forecast origin earlier than all targets, including with user-supplied configurations. A violation fails replay.
3. Queue partner events for delivery at onset plus the configured delay. At each own onset, admit events from that beat or earlier with delivery time at or before the observer time. Order observers by onset and then by player ID. Order deliveries by delivery time, then score beat, then player ID. A delivery exactly at the observer time is eligible. Deliver each event at most once to a given observer.
4. Form an immutable observer view containing own onset, score index and eligible newly delivered events. At this point both the leader state and subsequent onsets remain outside the filter interface. Cue symbols can be masked without changing the timing stream. No forecast is generated at beat 32.
5. Update the observer's period estimate and categorical role weights using its own history and newly delivered events. Project each known voice into the next beat using the observer's period. Apply each filter's reference weights and correction gain. A fixed filter without player 0's history uses the observer's projection. Symmetric and switching filters normalize weights over currently projected voices. Missing targets are predicted at the reference until an onset arrives. Equal role evidence retains equal weights; there is no random tie break or role argmax.
6. Record the pre-action view, all forecast decisions and the mean absolute correction of each decision. After replay, score decisions against evaluator onsets. Compute recovery independently from playback spread using the earliest run of three consecutive beats at or below 20 ms, starting at or after the impulse. The latency measures the start of the run and the evaluator separately records the beat when the run was confirmed. Censor episodes without a complete run.

Adding one constant to all onsets and pulses translates forecasts while preserving relative timing and forecast errors, up to floating-point rounding. Changing valid future onset or cue rows leaves the previous prediction prefix identical. Partner timestamps are aligned by their score index, never interpolated. The default world supplies every player with a complete score sequence. Missing observations in the filter mean that an eligible partner event has yet to arrive. A delayed event can contribute role evidence even if a newer event has already supplied that player's latest projection.

## Code and numerical evidence

- `clock.py` validates the fixture, advances the score pulse and addresses per-event random streams.
- `onset.py` generates playback and derives views. `coupling.py` computes the reference rules and forecast corrections.
- `simulation.py` scores absolute next-onset error and computes recovery. `tests/test_domain.py` contains a separate scorer with explicit score-index arithmetic and a hand-computed example.
- `models/ensemble-timing.gnn.md` documents the factors, axes, time conventions, priors and decisions. The offline binding check matches these sections and fixture values using callable bindings. It checks the project's procedural specification.
- `evidence/pilot.json` supplies development summaries and raw matched values. It includes seed 17 replay results as a separate example. Run `python3 scripts/paper_data.py` to regenerate the evidence from local code.

The synthetic playback is exogenous to the three predictors. The correction cost measures the size of a forecast adjustment and supplies no physical control input. Tempo changes, lead handovers, and cue symbols arise from the fixture parameters. The matched no-impulse replay perturbs one residual term while reusing every sampled innovation and cue. This isolates the impulse within the synthetic generator. In a human performance, a score or an onset timestamp alone does not identify causal leadership. The current development pilot supplies no human-performance estimates. Its descriptive ranges do not provide statistical intervals.

A next independent task is to preserve the causal view while specifying masked-part forecasts and freezing evaluation splits by performance. To compare recovery under actions, first define a separate closed-loop oscillator scenario and its matched actuator budgets.

## Independent GNN reader check

For the source check, set `GNN` to the standalone Generalized Notation Notation checkout at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`. Run `python3 -I bind.py "$GNN"` for the original v1 control and `python3 -I scripts/verify_model.py "$GNN"` for the new domain declaration. Each command authenticates the parser files against the repository pin before loading them. The domain record in `models/domain-reader.json` captures source digest, declared axes, parameter names and connection count. Parsing establishes the declared graph structure. Tests and independent calculations separately exercise the executable semantics.

## Information and action in the two models

The [generic model](../models/reference.gnn.md) filters a binary tempo state from late and aligned readings. The [ensemble model](../models/ensemble-timing.gnn.md) tracks categorical leadership while each observer estimates a continuous period from its own onsets. Neither a late entry nor a high leader weight directly specifies the next onset. The correction gain links a weighted projection to an individual timing decision.

Run `python3 scripts/model_study.py` for the [gain sweep](../evidence/model-study.json). The script fixes playback within each performance, reissues the forecasts with cues visible or masked and checks that gain changes never change the framewise role losses. Brier scores sum over voices before averaging over observer beats. Onset losses first take the performance median across directed forecasts. The comparison units are paired performances. Repeated gain settings do not add independent observations.

## Optional sensing and the domain experiment

The two readings concern a slowing beat. Neither identifies the leader, and the binary model cannot measure the magnitude of an onset error in milliseconds. The reference emission channel is offered once on either side of its state transition. Each observation has an illustrative base fee of 0.05 nats. A skipped read leaves the belief unchanged at that instant.

[The model](../models/acquisition.gnn.md) extends the [frozen control](../models/reference.gnn.md). Its reader receipt records the graph variables and edges. [The executable solver](../scripts/acquisition.py) evaluates all 6 deterministic policies, including schedules that ignore the first outcome. It checks the optimum against a separate recursion. The input prior and observation parameters come from the source-bound reference record. Each loss combines terminal log loss and read fees in nats. A positive saving measures the value of waiting for information before committing to a second purchase.

| Multiplier | Early fee | Late fee | Fixed loss | Conditional loss | Saving |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 0.0000 | 0.325908 | 0.325908 | 0.000000 |
| 0.5 | 0.0250 | 0.0250 | 0.375908 | 0.375908 | 0.000000 |
| 1 | 0.0500 | 0.0500 | 0.425908 | 0.425908 | 0.000000 |
| 2 | 0.1000 | 0.1000 | 0.503551 | 0.503551 | 0.000000 |
| 4 | 0.2000 | 0.2000 | 0.603551 | 0.603551 | 0.000000 |
| 8 | 0.4000 | 0.4000 | 0.631310 | 0.631310 | 0.000000 |

At the base fees the best fixed schedule scored 0.425908 nats and the conditional rule scored 0.425908 nats. No grid point gave a measurable reduction from conditioning the last purchase on the first outcome. The [branch probabilities and latent-path scores](../evidence/acquisition.json) are reproducible with `python3 scripts/acquisition.py`. Check the regression against the v1 likelihoods in [the reduction test](../tests/test_acquisition.py). The model comparison uses exact enumeration, so the fee grid has no sampling error. Its conclusions depend on the stated channels and prices.
