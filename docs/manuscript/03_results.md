# Results

## Inference and actuation under different packet clocks

The last column compares emission-dated and receipt-dated spread, subtracting receipt from emission. Parentheses give the paired standard error.

| Regime | Runs | Fixed | Receipt | Emission | Change (SE) |
|---|---:|---:|---:|---:|---:|
| Delayed duet | 64 | 10.825 | 5.605 | 5.407 | −0.198 (0.020) |
| Lossy quartet | 128 | 12.771 | 9.513 | 9.497 | −0.016 (0.012) |

Spread is in milliseconds. In the duet, average recovery latencies were 6.97, 2.83 and 2.66 beats for fixed playback, receipt dating and emission dating. In the quartet they were 7.63, 4.30 and 4.59 beats. There were no censored recoveries. The joint state log loss fell from 1.145 to 0.904 nats in duets and from 2.521 to 1.753 nats in quartets under emission dating. The conditional-mean period forecast nevertheless had higher mean absolute error in both comparisons. Better probabilistic state reconstruction did not ensure a better point forecast under absolute loss or shorter recovery under delayed correction.

In the delayed-filter microcase a likelihood ratio of four gives posterior 0.8 at emission from a uniform prior. One uniform refresh with probability 0.25 lowers the next state probability to 0.725. Treating the signal as current leaves it at 0.8. In the clean two-player control the initial spread is 20 ms. With gain 0.25 and retention 0.8 the spread contracts to 12 ms.

## Earlier fixed-playback diagnostics

## Prediction and correction

The matched development pilot used seeds 0 through 9. Each filter made 62 directed forecasts per duet performance and 372 per quartet performance. The number of forecasts is $(B-1)N(N-1)$. We computed the median absolute onset error separately for each seed and summarized the resulting performance-level medians.

| Ensemble | Fixed leader (ms) | Symmetric (ms) | Switching (ms) | Paired switching minus symmetric (ms) |
|:---------|------------------:|---------------:|---------------:|--------------------------------------:|
| Duet     | 4.47 | 3.97 | 3.78 | $-0.36$ |
| Quartet  | 4.04 | 3.33 | 3.44 | $+0.09$ |

The final column takes the median after subtracting the symmetric error from the switching error within each performance. The ten individual differences ranged from $-1.13$ to $+0.43$ ms in duets and from $-0.36$ to $+0.71$ ms in quartets. These observed ranges describe heterogeneity across development seeds. The mean absolute correction was 3.62 ms for switching and 3.25 ms for symmetric in duets, and 3.01 ms for switching and 2.31 ms for symmetric in quartets.

## Role cues

With cues visible, switching assigned mean probabilities of 0.772 and 0.702 to the simulated role for duets and quartets, respectively. With cue symbols masked, the corresponding means were 0.536 and 0.364. These averages use the same hidden roles and performance events in both conditions. The visible cues improved the role diagnostic more clearly than the choice between symmetric and switching references changed the median onset error.

| Ensemble | Role gains | Lower error with cues | Cue error change (ms) | One-seed omission range (ms) |
|:---------|-----------:|----------------------:|----------------------:|:----------------------------|
| Duet | 10/10 | 7/10 | $-0.107$ | $-0.109$ to $-0.104$ |
| Quartet | 10/10 | 1/10 | $+0.265$ | $+0.261$ to $+0.269$ |

Cue visibility raises the leader probability in every performance, but its median timing effect has opposite signs at the two sizes and survives every individual seed omission. The quartet's median switching-minus-symmetric error changes from $-0.156$ ms with cues masked to $+0.088$ ms with cues. The duet median contrasts are $-0.047$ and $-0.364$ ms, respectively. These are medians of different within-performance contrasts. The difference between two contrast medians need not equal the median cue effect.

## Dependence on the correction gain

The visible condition lowered Brier loss in all twenty performances. The mean paired differences were $-0.334$ for duets and $-0.383$ for quartets. The timing contrast depended on how much of each partner's projection was replaced by the common reference.

| Correction gain | Duet change (ms) | Quartet change (ms) |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0.30 | $-0.063$ | $+0.022$ |
| 0.60 | $-0.107$ | $+0.265$ |
| 1 | $+0.466$ | $+0.703$ |

Each entry is the median paired change in timing error with cues visible. Full correction erased the duet advantage and increased error in both sizes. With zero correction the paired predictions agreed despite a difference in role tracking.

## Matched recovery

At the treated onset, quartet spread increased by 58.46 ms on average relative to matched no-impulse playback. The increases at beats 14 and 17 were 23.73 ms and 2.09 ms. The struck voice itself moves exactly 60 ms at beat 12 in the model, while the spread depends on which voices occupy the earliest and latest positions. The median recovery latency was four beats for both ensemble sizes, with a range of three to five. Every no-impulse performance qualified immediately, and the pilot produced no censored performances. The seed 17 replay also recovered after four beats for both sizes, with the qualifying run confirmed at beat 18.



## Optional sensing control

At the base fees the best fixed schedule scored 0.425908 nats and the conditional rule scored 0.425908 nats. No grid point gave a measurable reduction from conditioning the last purchase on the first outcome. These scores concern prediction of the binary state under the specified channels. They cannot be converted to the domain outcome.

![Masking cues improved the quartet's median paired timing contrast with the symmetric filter.](figures/panel-5.png){#fig:panel5 width=94% fig-alt="Error vs symmetric (ms). Duet visible −0.364, Duet masked −0.047, Quartet visible 0.088, Quartet masked −0.156."}

## Accurate role estimates can worsen the timing forecast

| Voices | Target (ms) | Brier change | Onset change (ms) | 95% interval (ms) |
|---:|---:|---:|---:|:---|
| 2 | −6 | −0.273 | −0.036 | $[-0.104, +0.041]$ |
| 2 | 0 | −0.502 | −0.116 | $[-0.203, -0.029]$ |
| 2 | +6 | −0.702 | −0.293 | $[-0.403, -0.175]$ |
| 4 | −6 | −0.344 | −0.078 | $[-0.125, -0.031]$ |
| 4 | 0 | −0.515 | +0.090 | $[+0.026, +0.151]$ |
| 4 | +6 | −0.657 | +1.015 | $[+0.909, +1.119]$ |

The target is the leader phase. Onset change measures the difference in mean absolute onset error. The final column gives a paired bootstrap interval. The table uses the paired contrast in [@def:cue-effect]. The late-minus-early cue effect was +1.092 ms for quartets (interval +0.981 to +1.199 ms) and −0.258 ms for duets (interval −0.329 to −0.190 ms). In quartets with a late leader, cues increased the mean error by 2.216 ms at forecast origins around handover. They improved whole-performance role loss in all 32 late-leader quartets and improved mean onset error in zero of them. The symmetric and fixed forecasts were invariant to cue masking in every replay. This extension's mean-error endpoint averages over all forecasts within each performance. The earlier gain sweep uses the per-performance median on different seeds, which explains why the numerical results at the default early offset need to be interpreted alongside the chosen score. Matched forecasts and score summaries (`evidence/extension.json`) report the whole-performance and handover contrasts.

![Visible minus masked cue error. Labels show the phase target of the generated leader relative to followers. Positive values indicate higher error with cues.](figures/panel-6.png){#fig:panel6 width=94% fig-alt="mean difference in absolute error (ms). -6 ms −0.077558, +0 ms 0.089679, +6 ms 1.0148."}

## Cues under longer partner delay

The last two columns give cue effects on Brier loss and mean onset error.

| Voices | Delay (ms) | Brier change | Onset change (ms) |
|--:|--:|--:|--:|
| 2 | 120 | −0.327 | −0.043 |
| 2 | 500 | −0.321 | −0.034 |
| 2 | 1200 | −0.313 | −0.016 |
| 2 | 20000 | 0 | 0 |
| 4 | 120 | −0.405 | −0.035 |
| 4 | 500 | −0.384 | −0.113 |
| 4 | 1200 | −0.362 | −0.162 |
| 4 | 20000 | 0 | 0 |

Each entry is the mean of per-performance visible-minus-masked contrasts. Relative to the 120 ms condition, 1200 ms moved the mean cue effect on absolute onset error by +0.027 ms in duets (paired SE 0.020 ms) and −0.127 ms in quartets (paired SE 0.016 ms). The no-delivery control returned identical predictions and role probabilities in both cue settings. Delays govern the timing and cue contents together. The contrasts estimate a cue effect at each packet delay and the change in that effect across delays.
