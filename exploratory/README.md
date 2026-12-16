# Exploratory sensitivity to a second assumption

This exercise reuses the 512 recorded labels for each study. We chose the alternative settings after the original analyses. These comparisons give no new independent replication or empirical validation. All parameters outside the two named controls remain at their registered stress values. Each row reports the average paired gain and its standard error. Positive gain favors the proposal. The interaction is the change in gain from the first row to the last under the alternative assumption minus the same change under the original assumption. We form both differences within each label before taking their mean and standard error.

Run from a trusted domain checkout with Python 3.14 or 3.15. Each command replays both contexts, compares the two original endpoint ledgers exactly and checks the complete exploratory output.

```sh
python3.15 -I -B exploratory/sensitivity.py . primary --check exploratory/primary.json
python3.15 -I -B exploratory/sensitivity.py . second --check exploratory/second.json
python3.15 -I -B exploratory/test_sensitivity.py
```

The diagnostic counts exact changes in generated state, released observation, the pair of complete policy outputs, the pair of scores and the oriented gain. A policy output may include probabilities, timing or an internal record alongside a physical decision. A matched label reuses the random stream, while a changed generator parameter can change which events consume it. The two contexts share labels, so subtracting marginal standard errors is invalid. The tables are descriptive. We made no correction for inspecting multiple cells.

## Study I

Does restoring cues matter when delayed cues arrive after only two beats?

The proposal `emission_recency` competes with `delivery_recency`. Gain is measured in milliseconds of next beat period error. The two columns vary `late_delay`.

| `cue_loss` | Original 7, gain (SE) | Alternative 2, gain (SE) |
| --- | --- | --- |
| 0.6 | 0.7376 (0.025395) | 0.11379 (0.0087142) |
| 0.555 | 0.74709 (0.025329) | 0.1114 (0.0084282) |
| 0.51 | 0.76208 (0.025273) | 0.1127 (0.0082873) |
| 0.465 | 0.77532 (0.024915) | 0.11303 (0.0082572) |
| 0.42 | 0.78669 (0.024795) | 0.1139 (0.0081208) |

The original endpoint change was 0.04909 (0.011071). The alternative change was 0.00011545 (0.0044735). Their paired interaction was **-0.048975 (0.011873)** in the same units.

| Original context, first versus last row | Generated state | Observation | Policy output | Score | Gain | Strict preference reversal |
| --- | --- | --- | --- | --- | --- | --- |
| Labels changed out of 512 | 512 | 512 | 512 | 512 | 512 | 29 |

Shortening the delay bound from seven beats to two nearly removes the benefit of restoring lost cues. The remaining gain from weighting by emission time is positive at every tested setting. A listening experiment would need distinct emission and arrival timestamps to identify this interaction.

[Machine-readable grid](primary.json) · [Original protocol](../studies/primary/protocol.json) · [Source model](../studies/primary/operators.py) · [Independent generator and scoring](../studies/primary/validation.py)

## Study II

Do cleaner notes still help when older harmony has more weight?

The proposal `adaptive_key` competes with `cumulative_key`. Gain is measured in fraction of chord events assigned the wrong tonal center. The two columns vary `retention`.

| `note_error` | Original 0.76, gain (SE) | Alternative 0.93, gain (SE) |
| --- | --- | --- |
| 0.23 | 0.10026 (0.0086846) | 0.12619 (0.0058854) |
| 0.205 | 0.12381 (0.0085868) | 0.14019 (0.0058163) |
| 0.18 | 0.14567 (0.0085305) | 0.15278 (0.0059574) |
| 0.155 | 0.16802 (0.0085656) | 0.15853 (0.0061393) |
| 0.13 | 0.1932 (0.0079362) | 0.16428 (0.0057149) |

The original endpoint change was 0.092936 (0.0072807). The alternative change was 0.038086 (0.0060076). Their paired interaction was **-0.05485 (0.0059153)** in the same units.

| Original context, first versus last row | Generated state | Observation | Policy output | Score | Gain | Strict preference reversal |
| --- | --- | --- | --- | --- | --- | --- |
| Labels changed out of 512 | 512 | 512 | 509 | 502 | 492 | 95 |

Reducing pitch error favors the adaptive rule throughout the sampled grid. Stronger retention narrows its improvement from cleaner observations. The two retention settings change order as noise falls. Estimate persistence using transitions as well as stationary passages.

[Machine-readable grid](second.json) · [Original protocol](../studies/second/protocol.json) · [Source model](../studies/second/operators.py) · [Independent generator and scoring](../studies/second/validation.py)
