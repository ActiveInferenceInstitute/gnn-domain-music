# Results {#sec:results}

All results below come from seeded synthetic simulations; no human performance data are analyzed. The preregistered primary estimate in each linked study is the mean paired gain under the stress setting, oriented so positive values favor the proposed policy. In the 512-label prospective replication, the primary stress gain was 0.7376 ms of next-beat period error for emission-dated weighting (paired SE 0.02539; 470 wins, 42 losses, 0 ties) and 0.1003 of chord events for adaptive tonal inference (paired SE 0.008685; 351 wins, 19 ties, 142 losses). Independent validation on separate 512-label samples reproduced the direction (stress gains 0.6524 ms, paired SE 0.02364; and 0.09489, paired SE 0.009469). The remaining subsections report the original development control, the initial paired studies, the closed-loop generative validation, posterior and independent-validation summaries, the prospective replication, and post hoc exploratory sensitivity analyses.

## Original development control

### Next-onset prediction and leadership

The matched development pilot used seeds 0 through 9. Each filter made 62 directed forecasts per duet performance and 372 per quartet performance. The number of forecasts is $(B-1)N(N-1)$ for the 32-beat fixture in [@eq:oscillator-playback]. We computed the median absolute onset error separately for each seed and summarized the resulting performance-level medians. [@fig:panel1] and [@fig:panel2] show the ten individual duet and quartet performance medians behind the group summaries in [@tbl:pilot-filters].

| Ensemble | Fixed leader (ms) | Symmetric (ms) | Switching (ms) | Paired switching minus symmetric (ms) |
|:---------|------------------:|---------------:|---------------:|--------------------------------------:|
| Duet     | 4.47 | 3.97 | 3.78 | $-0.36$ |
| Quartet  | 4.04 | 3.33 | 3.44 | $+0.09$ |

: Median absolute next-onset error in milliseconds for the original development pilot by ensemble size and filter. Values are medians of ten performance medians; the final column is the median paired switching-minus-symmetric difference, negative favoring switching. {#tbl:pilot-filters}

The final column of [@tbl:pilot-filters] takes the median after subtracting the symmetric error from the switching error within each performance. The ten individual differences ranged from $-1.13$ to $+0.43$ ms in duets and from $-0.36$ to $+0.71$ ms in quartets. These observed ranges describe heterogeneity across development seeds. The mean absolute correction was 3.62 ms for switching and 3.25 ms for symmetric in duets, and 3.01 ms for switching and 2.31 ms for symmetric in quartets. Switching therefore did not produce a consistent median benefit over symmetric correction in this development pilot, even though both improved on the fixed leader reference.

### Role cues and the limits of role inference

With cues visible, switching assigned mean probabilities of 0.772 and 0.702 to the simulated role for duets and quartets, respectively. With cue symbols masked, the corresponding means were 0.536 and 0.364. These averages use the same hidden roles and performance events in both conditions. The visible cues improved the role diagnostic more clearly than the choice between symmetric and switching references changed the median onset error. [@fig:panel3] shows the matched performance-level probabilities.

| Ensemble | Role gains | Lower error with cues | Cue error change (ms) | One-seed omission range (ms) |
|:---------|-----------:|----------------------:|----------------------:|:----------------------------|
| Duet | 10/10 | 7/10 | $-0.107$ | $-0.109$ to $-0.104$ |
| Quartet | 10/10 | 1/10 | $+0.265$ | $+0.261$ to $+0.269$ |

: Cue visibility effects in the matched development pilot. Role gains count performances in which the true-leader probability increased with cues; lower error counts performances in which the median paired timing error decreased. The final column gives the range of the cue timing median after omitting each seed in turn. {#tbl:cue-role}

Cue visibility raises the leader probability in every performance, but its median timing effect has opposite signs at the two sizes and survives every individual seed omission, as shown in [@tbl:cue-role]. The quartet's median switching-minus-symmetric error changes from $-0.156$ ms with cues masked to $+0.088$ ms with cues. The duet median contrasts are $-0.047$ and $-0.364$ ms, respectively. These are medians of different within-performance contrasts; the difference between two contrast medians need not equal the median cue effect estimated by the paired contrast in [@def:cue-effect]. [@fig:panel5] displays the individual matched performance contrasts behind these medians together with the win counts.

![Median paired switching-minus-symmetric onset error in milliseconds across 10 matched duet and 10 matched quartet performances, with cues visible or masked. Negative values favor switching. Thin lines join each performance's matched conditions and large markers show the medians; cue visibility lowered timing error in 7 of 10 duets and 1 of 10 quartets while raising true-leader probability in 10 of 10 at both sizes.](figures/panel-5.png){#fig:panel5 width=94% fig-alt="Paired line and median plot of switching-minus-symmetric onset error in milliseconds for duets and quartets with cues visible versus masked. Duet medians are -0.047 ms masked and -0.364 ms visible; quartet medians are -0.156 ms masked and +0.088 ms visible; 7 of 10 duets and 1 of 10 quartets improved with cues."}

The timing contrast depended on how much of each partner's projection was replaced by the common reference. The visible condition lowered Brier loss on [@eq:role-brier] in all twenty performances. The mean paired differences were $-0.334$ for duets and $-0.383$ for quartets. [@tbl:gain-sweep] reports the median paired timing change across correction gains.

| Correction gain | Duet change (ms) | Quartet change (ms) |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0.30 | $-0.063$ | $+0.022$ |
| 0.60 | $-0.107$ | $+0.265$ |
| 1 | $+0.466$ | $+0.703$ |

: Median paired change in timing error with cues visible relative to cues masked, by correction gain and ensemble size in the development pilot. Negative values favor cue visibility. {#tbl:gain-sweep}

Each entry in [@tbl:gain-sweep] is the median paired change in timing error with cues visible. Full correction erased the duet advantage and increased error in both sizes. With zero correction the paired predictions agreed despite a difference in role tracking, exactly the boundary described by [@prop:cue-projection]. The gain sweep therefore separates two routes by which accurate role inference can fail to improve or can worsen timing: a small correction gain leaves forecasts close to each partner's own projection, while a large gain pulls every partner toward a reference displaced by role evidence.

At the treated onset, quartet spread increased by 58.46 ms on average relative to matched no-impulse playback. The increases at beats 14 and 17 were 23.73 ms and 2.09 ms. The struck voice itself moves exactly 60 ms at beat 12 in the model, while the spread depends on which voices occupy the earliest and latest positions. The median recovery latency was four beats for both ensemble sizes, with a range of three to five. Every no-impulse performance qualified immediately, and the pilot produced no censored performances. The seed 17 replay also recovered after four beats for both sizes, with the qualifying run confirmed at beat 18. [@fig:panel4] plots the mean quartet spread increase and the individual paired trajectories over the seven beats around the impulse.

### Optional sensing control

At the base fees the best fixed schedule scored 0.425908 nats and the conditional rule scored 0.425908 nats under [@eq:optional-reading-value]. No grid point gave a measurable reduction from conditioning the last purchase on the first outcome. These scores concern prediction of the binary state under the specified channels and cannot be converted to the domain outcome. The exact enumeration has no sampling error; its conclusions depend on the stated channels and prices.

## Closed-loop generative validation

The last column of [@tbl:generative] compares emission-dated and receipt-dated spread, subtracting receipt from emission. Parentheses give the paired standard error.

| Regime | Runs | Fixed | Receipt | Emission | Change (SE) |
|---|---:|---:|---:|---:|---:|
| Delayed duet | 64 | 10.825 | 5.605 | 5.407 | −0.198 (0.020) |
| Lossy quartet | 128 | 12.771 | 9.513 | 9.497 | −0.016 (0.012) |

: Mean within-beat spread in milliseconds across matched synthetic worlds for fixed playback, receipt-dated delivery control, and emission-dated control. The final column is the paired emission-minus-receipt difference with paired standard error. {#tbl:generative}

Spread in [@tbl:generative] is in milliseconds. In the duet, average recovery latencies were 6.97, 2.83, and 2.66 beats for fixed playback, receipt dating, and emission dating. In the quartet they were 7.63, 4.30, and 4.59 beats. There were no censored recoveries. The joint state log loss fell from 1.145 to 0.904 nats in duets and from 2.521 to 1.753 nats in quartets under emission dating. The conditional-mean period forecast nevertheless had higher mean absolute error in both comparisons. Better probabilistic state reconstruction did not ensure a better point forecast under absolute loss or shorter recovery under delayed correction. The held-out comparison and its figure [@fig:panel7] are described in the Reproducibility chapter.

::: {.example #ex:delayed-filter-microcase title="Delayed-filter microcase"}
In the delayed-filter microcase a likelihood ratio of four gives posterior 0.8 at emission from a uniform prior. One uniform refresh with probability 0.25 lowers the next state probability to 0.725, whereas treating the signal as current leaves it at 0.8. In the clean two-player control the initial spread is 20 ms; with gain 0.25 and retention 0.8 the spread contracts to 12 ms, matching the zero-delay contraction bound of [@prop:ensemble-delayed-contraction].
:::

The arithmetic in [@ex:delayed-filter-microcase] separates normalization at emission from treatment of a delayed signal as current. The same identity underlies the delayed-update proof in `formal/Domain.lean` and the closed-loop comparison in [@tbl:generative].

## Leader phase and packet delay

The extension's mean-error endpoint averages over all forecasts within each performance. [@tbl:phase-offset] reports the paired cue contrast in [@def:cue-effect] at three generative leader phase targets: the difference in mean absolute onset error (visible minus masked), the paired bootstrap interval, and the Brier change.

| Voices | Target (ms) | Brier change | Onset change (ms) | 95% interval (ms) |
|---:|---:|---:|---:|---:|
| 2 | −6 | −0.273 | −0.036 | $[-0.104, +0.041]$ |
| 2 | 0 | −0.502 | −0.116 | $[-0.203, -0.029]$ |
| 2 | +6 | −0.702 | −0.293 | $[-0.403, -0.175]$ |
| 4 | −6 | −0.344 | −0.078 | $[-0.125, -0.031]$ |
| 4 | 0 | −0.515 | +0.090 | $[+0.026, +0.151]$ |
| 4 | +6 | −0.657 | +1.015 | $[+0.909, +1.119]$ |

: Paired cue-visible minus cue-masked changes in role Brier loss and mean absolute onset error across leader phase targets, over 32 synthetic performances per ensemble size and target. Negative onset changes favor cue visibility. {#tbl:phase-offset}

The target in [@tbl:phase-offset] is the leader phase relative to followers. Onset change measures the difference in mean absolute onset error; the final column gives a paired bootstrap interval. The table uses the paired contrast in [@def:cue-effect]. The late-minus-early cue effect was +1.092 ms for quartets (interval +0.981 to +1.199 ms) and −0.258 ms for duets (interval −0.329 to −0.190 ms). In quartets with a late leader, cues increased the mean error by 2.216 ms at forecast origins around handover. They improved whole-performance role loss in all 32 late-leader quartets and improved mean onset error in zero of them. The symmetric and fixed forecasts were invariant to cue masking in every replay, as required by [@prop:cue-projection]. The earlier gain sweep uses the per-performance median on different seeds, which explains why numerical results at the default early offset need to be interpreted alongside the chosen score. [@fig:panel6] plots the quartet timing contrasts with their paired bootstrap intervals.

![Visible-minus-masked mean absolute onset error in milliseconds for quartets at leader phase targets of -6, 0 and +6 ms. Points are mean paired differences over 32 synthetic quartet performances per phase and whiskers show 95% paired bootstrap intervals; positive values indicate higher error with cues. Role loss improved in 32 of 32 performances at every phase, whereas timing improved in 21, 11 and 0 of 32 performances respectively.](figures/panel-6.png){#fig:panel6 width=94% fig-alt="Horizontal interval plot of mean visible-minus-masked absolute onset error in milliseconds for quartets at leader phase targets -6, 0 and +6 ms. Values are -0.078 ms with 95% interval -0.125 to -0.031, +0.090 ms with interval +0.026 to +0.151, and +1.015 ms with interval +0.909 to +1.119; positive means higher error with cues."}

The packet-delay replay varied the entire partner-packet delay while preserving playback and cue draws. The last two columns of [@tbl:delay] give cue effects on Brier loss and mean onset error.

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

: Mean visible-minus-masked cue effects on role Brier loss and mean absolute onset error in milliseconds across partner-packet delays, over 32 matched performances per ensemble size and delay. The 20000 ms arm delivers no packets during the forecast horizon. {#tbl:delay}

Each entry in [@tbl:delay] is the mean of per-performance visible-minus-masked contrasts. Relative to the 120 ms condition, 1200 ms moved the mean cue effect on absolute onset error by +0.027 ms in duets (paired SE 0.020 ms) and −0.127 ms in quartets (paired SE 0.016 ms). The no-delivery control returned identical predictions and role probabilities in both cue settings, as predicted by [@prop:observer-only-reference]. Delays govern the timing and cue contents together; the contrasts estimate a cue effect at each packet delay and the change in that effect across delays, not an isolated effect of cue lateness.

## Initial paired studies

The first linked experiment isolates a mechanism in the original problem. The second asks a distinct question with a new observation and decision model. Both use synthetic worlds. The development sample comprises 64 seeds; two held-out settings reuse 128 new seeds, so estimates across these settings are dependent. Each contrast uses a single paired difference per world; a world containing multiple agents, events, or factorial cells contributes one observation. In [@tbl:initial-timing] and [@tbl:initial-harmony], the score is the study's error measure (lower preferred), the difference subtracts the comparator from the proposed rule, and the last column counts identical scores. Negative differences therefore favor the proposed rule; the later oriented gain definitions in [@eq:gain-estimand] use the opposite sign so positive values favor the proposal.

| Setting | Worlds | Comparator | Proposed | Difference | Paired SE | Ties |
|:---|---:|---:|---:|---:|---:|---:|
| Development | 64 | 6.366 | 6.279 | -0.08635 | 0.03062 | 0 |
| Mechanism | 128 | 7.571 | 7.284 | -0.2877 | 0.03298 | 0 |
| Stress | 128 | 9.945 | 9.2 | -0.7448 | 0.05132 | 0 |

: Initial paired tempo-forecasting study (Study I): mean next-beat period error in milliseconds for delivery-recency comparator and emission-recency proposal, paired difference, paired standard error, and tie count. Negative differences favor emission recency. {#tbl:initial-timing}

| Setting | Worlds | Comparator | Proposed | Difference | Paired SE | Ties |
|:---|---:|---:|---:|---:|---:|---:|
| Development | 64 | 0.5269 | 0.2405 | -0.2865 | 0.01795 | 0 |
| Mechanism | 128 | 0.5095 | 0.3053 | -0.2042 | 0.01483 | 4 |
| Stress | 128 | 0.5673 | 0.459 | -0.1083 | 0.019 | 4 |

: Initial paired harmonic-inference study (Study II): mean fraction of chord events assigned the wrong tonal center for cumulative-key comparator and adaptive-key proposal, paired difference, paired standard error, and tie count. Negative differences favor adaptive key. {#tbl:initial-harmony}

In [@tbl:initial-timing], the comparator is delivery recency and the proposed rule is emission recency. Under stress the mean favors the proposed rule, which improves the score in 117 stress worlds and worsens it in 11. Stored decision records differ in 128 worlds. The recovery measure is mean absolute next-period error for six forecasts targeting the post-checkpoint beats; its stress means are 26.51 for the comparator and 23.95 for the proposal. The update rule is [@eq:period-update] with the two definitions in [@def:emission-recency].

In [@tbl:initial-harmony], the comparator is cumulative key and the proposed rule is adaptive key. Under stress the mean favors the proposed rule, which improves the score in 88 stress worlds and worsens it in 36. Stored decision records differ in 128 worlds. The recovery measure is key misclassification fraction during the first eight chords after the modulation; its stress means are 0.8379 for the comparator and 0.5254 for the proposal. The accumulator and tie rule are defined in [@def:key-evidence] and [@eq:key-evidence-update]. Major triads and unordered pitch classes simplify harmonic function and tonal ambiguity.

## Posterior summaries for the initial paired studies

A score improvement counts as a win. For the initial paired studies we estimate the chance of a decisive pair and, conditional on a difference, the chance of a win. Both probabilities have independent symmetric beta priors with half-unit shapes. [@tbl:posterior-win] gives the posterior predictive probability of a win in a fresh simulation under each setting. When every pair ties, the conditional win probability stays at its prior.

For the magnitude comparison we orient each score difference $g$ so positive favors the proposal. We keep the same seed label $i$ across the two settings and calculate

$$
s_i=g_{i,\mathrm{stress}}-g_{i,\mathrm{mechanism}}.
$$ {#eq:stress-shift}

Shift is the mean of the changes in [@eq:stress-shift] in each study's own score units. SD is the posterior standard deviation of the mean under uniform simplex weights on the observed seed labels. It describes sensitivity to their relative weights and cannot capture outcomes absent from the simulations.

| Study | Mechanism | Stress | Shift | SD |
|:---|---:|---:|---:|---:|
| Timing | 0.7992 | 0.9073 | 0.4571 | 0.03066 |
| Harmony | 0.8532 | 0.6833 | −0.09592 | 0.01857 |

: Posterior predictive win probabilities under mechanism and stress settings for the initial paired studies, with the mean paired shift and its posterior standard deviation under uniform simplex weights on seed labels. {#tbl:posterior-win}

The advantage of timing correction grows under stress, while the gain in tonal inference contracts, as summarized in [@tbl:posterior-win] and formalized linearly by [@prop:paired-contrast-linearity]. This is consistent with a difference between a delayed cue whose arrival is recorded and a chord compatible with several keys. JAX computes the paired moments and predictive probabilities [@jaxteam]. RxInfer independently fits both probability factors [@bagaev2023]. Both use the same outcome records; agreement checks the computations, while the simulation assumptions require separate validation.

## Independent validation

Dating cues by emission helped under delay. Shorter tonal memory helped less when modulation was harder to distinguish from pitch noise. In [@tbl:validation], Study I measures milliseconds of period error and Study II measures tonal classification error. A positive gain favors the proposed policy. Each row has 512 paired comparisons; SE denotes the Monte Carlo standard error.

| Study and setting | Gain | SE | Wins | Ties | Losses |
|:---|---:|---:|---:|---:|---:|
| I · mechanism | 0.2778 | 0.01616 | 398 | 0 | 114 |
| I · stress | 0.6524 | 0.02364 | 460 | 0 | 52 |
| II · mechanism | 0.2255 | 0.007315 | 445 | 14 | 53 |
| II · stress | 0.09489 | 0.009469 | 350 | 13 | 149 |

: Independent validation on 512 fresh paired labels per study and setting. Gains are oriented so positive values favor the proposed policy in each study's own units: milliseconds of next-beat period error for Study I and wrong-key chord fraction for Study II. {#tbl:validation}

In Study I, stress changed the mean gain by 0.3746 (paired SE 0.02793). Actions changed in 512 mechanism worlds and 512 stress worlds, and the complete policy outputs differed in 512 mechanism worlds and 512 stress worlds. The recovery endpoint was mean absolute next-period error for six forecasts targeting the post-checkpoint beats; its proposed-minus-comparator contrast was −1.396 under mechanism and −2.216 under stress. In Study II, stress changed the mean gain by −0.1306 (paired SE 0.008917); actions and complete policy outputs differed in 512 worlds in each setting. Its recovery endpoint was key misclassification fraction during the first eight chords after modulation, with proposed-minus-comparator contrast −0.4858 under mechanism and −0.2815 under stress. Changing the symmetric beta shape from one half to one changed the predicted probability of a stress win from 0.8968 to 0.8951 in Study I and from 0.6826 to 0.6815 in Study II. The independent generator, evaluator, and instantaneous-delivery check are described in the Methods; the two validation ledgers are retained separately from the initial and prospective samples. [@fig:paired] compares the initial and validation estimates directly.

## Preregistered prospective replication

We committed each protocol and the executable scoring rules to the public repository before drawing any labels for this replication. We used 512 fresh labels per study. Each label defines a matched comparison under mechanism and stress, and a diagnostic run restores one factor in the stress setting to its mechanism value. The diagnostic shares that label and contributes no extra independent observation. The primary estimate is the mean gain under stress; positive values favor the proposed policy in the study's own units. Parentheses give paired standard errors. A tie means equal utility on one label; the last column counts ties on which the full reference outputs differ, including differences in reported probabilities. The restoration contrast and its standard error are computed as in [@eq:pairedrestore].

### Tempo forecasting under delayed and missing cues

Can recovering dropped cues compensate for delayed evidence under a tempo shock? The diagnostic changes `cue_loss` from 0.6 to 0.42. We measure gain in milliseconds of next-beat period error.

| Setting | Gain (SE) | Wins | Ties | Losses | Changed ties |
|:---|---:|---:|---:|---:|---:|
| Mechanism | 0.3104 (0.01568) | 412 | 0 | 100 | 0 |
| Stress | 0.7376 (0.02539) | 470 | 0 | 42 | 0 |
| Restored | 0.7867 (0.02479) | 477 | 0 | 35 | 0 |

: Preregistered prospective replication for Study I (tempo forecasting) on 512 paired labels per setting. Gain is milliseconds of next-beat period error avoided; positive values favor emission recency. {#tbl:restoration-timing}

Stress minus mechanism was 0.4272 (0.02877), and restoration minus stress was 0.04909 (0.01107) in [@tbl:restoration-timing]. The recovery endpoint was mean absolute next-period error for six forecasts targeting the post-checkpoint beats; its stress difference, proposed minus baseline, was −2.292 (0.06326). Reducing cue loss barely moved the advantage of weighting by emission time. Reports still arrived late, which leaves the timing of surviving reports as a separate explanation for the forecasting difference. The primary stress estimate and its denominator are displayed with the harmony estimate in [@fig:replication]. For the decision boundary, two ordered period forecasts have the longer forecast reducing absolute error exactly when the realized next period exceeds their midpoint; opposite signed errors can cancel in the bias while absolute loss remains positive.

### Harmonic inference after modulation

Does cleaner pitch evidence change the benefit of discounting older notes? The diagnostic changes `note_error` from 0.23 to 0.13. We measure gain in fraction of chord events assigned the wrong tonal center.

| Setting | Gain (SE) | Wins | Ties | Losses | Changed ties |
|:---|---:|---:|---:|---:|---:|
| Mechanism | 0.2394 (0.007327) | 459 | 11 | 42 | 11 |
| Stress | 0.1003 (0.008685) | 351 | 19 | 142 | 19 |
| Restored | 0.1932 (0.007936) | 426 | 21 | 65 | 21 |

: Preregistered prospective replication for Study II (harmonic inference) on 512 paired labels per setting. Gain is fraction of chord events assigned the wrong tonal center avoided; positive values favor adaptive key. {#tbl:restoration-harmony}

Stress minus mechanism was −0.1391 (0.008748), and restoration minus stress was 0.09294 (0.007281) in [@tbl:restoration-harmony]. The recovery endpoint was key misclassification fraction during the first eight chords after the modulation; its stress difference, proposed minus baseline, was −0.3296 (0.0161). Reducing note corruption nearly doubled the gain from adaptive key inference in this setting. Accurate recent notes make it easier to distinguish a modulation from an isolated outlier. For the classification boundary, tonics encoded from zero through eleven have circular distance vanishing exactly on a correct label; one-semitone and six-semitone errors incur the same classification loss despite their different pitch distances, as proved in `formal/Integrated.lean`.

The two studies use different labels. The three settings within a study reuse labels, and the paired errors preserve this dependence. The restoration changes one parameter at the stressed values of all others, so its effect can differ at another point in the model. The Lean results establish conditional statements; the matching executable checks test their boundaries on constructed examples; neither step establishes that the assumed data-generating process holds in the field.

![Prospective replication summary for Study I (tempo forecasting, top) and Study II (harmonic inference, bottom) on 512 paired labels per setting. Points show paired gains under mechanism, stress and restored settings with 1.96 paired standard errors; direct labels give gains, win-tie-loss counts and the posterior predictive stress win probability. Positive gains favor the proposed policy in each study's units.](figures/replication.png){#fig:replication width=100% fig-alt="Two-panel forest plot of preregistered prospective replication gains on 512 paired labels per setting. Study I period error avoided is 0.3104 ms under mechanism, 0.7376 ms under stress and 0.7867 ms restored; Study II wrong-key fraction avoided is 0.2394, 0.1003 and 0.1932; whiskers show 1.96 paired standard errors and text gives wins, ties and losses."}

## Exploratory sensitivity of the comparisons

We chose the following diagnostics after examining the registered outcomes. All calculations reuse the public labels and supply no independent replication. The interaction in [@eq:twofactors] has the units of gain; we average it over 512 labels and calculate the standard error from the paired interactions. A small interaction can coexist with different gains throughout the grid. In a sequential simulation the same random stream can yield a different event sequence after the first parameter change.

### Period error avoided across cue loss and late delay

Does restoring cues matter when delayed cues arrive after only two beats? The proposal `emission_recency` competes with `delivery_recency`; gain is measured in milliseconds of next beat period error. The two gain columns in [@tbl:exploratory-timing] vary `late_delay`.

| Cue loss | Original 7, gain (SE) | Alternate 2, gain (SE) |
| --- | --- | --- |
| 0.6 | 0.7376 (0.025395) | 0.11379 (0.0087142) |
| 0.555 | 0.74709 (0.025329) | 0.1114 (0.0084282) |
| 0.51 | 0.76208 (0.025273) | 0.1127 (0.0082873) |
| 0.465 | 0.77532 (0.024915) | 0.11303 (0.0082572) |
| 0.42 | 0.78669 (0.024795) | 0.1139 (0.0081208) |

: Exploratory grid of paired gains for emission-recency weighting across cue loss at the original late-delay setting of 7 beats and the alternative of 2 beats, reusing 512 public labels. Positive gain favors emission recency. {#tbl:exploratory-timing}

The original endpoint change in [@tbl:exploratory-timing] was 0.04909 (0.011071). The alternative change was 0.00011545 (0.0044735). Their paired interaction in [@eq:twofactors] was **−0.048975 (0.011873)** in the same units. At the original setting of the second parameter, moving between endpoints changed the released observations for 512 labels, the pair of policy outputs for 512, and the pair of scores for 512. The gain changed for 512 labels, and the winning policy switched strictly for 29. A policy output can include a probability even when the terminal action stays the same. Shortening the delay bound from seven beats to two nearly removes the benefit of restoring lost cues; the remaining gain from weighting by emission time is positive at every tested setting. A listening experiment would need distinct emission and arrival timestamps to identify this interaction.

### Tonal error avoided across note error and retention

Do cleaner notes still help when older harmony has more weight? The proposal `adaptive_key` competes with `cumulative_key`; gain is measured in fraction of chord events assigned the wrong tonal center. The two gain columns in [@tbl:exploratory-tonal] vary `retention`.

| Note error | Original 0.76, gain (SE) | Alternate 0.93, gain (SE) |
| --- | --- | --- |
| 0.23 | 0.10026 (0.0086846) | 0.12619 (0.0058854) |
| 0.205 | 0.12381 (0.0085868) | 0.14019 (0.0058163) |
| 0.18 | 0.14567 (0.0085305) | 0.15278 (0.0059574) |
| 0.155 | 0.16802 (0.0085656) | 0.15853 (0.0061393) |
| 0.13 | 0.1932 (0.0079362) | 0.16428 (0.0057149) |

: Exploratory grid of paired gains for adaptive-key inference across note error at the original retention of 0.76 and the alternative of 0.93, reusing 512 public labels. Positive gain favors adaptive key. {#tbl:exploratory-tonal}

The original endpoint change in [@tbl:exploratory-tonal] was 0.092936 (0.0072807). The alternative change was 0.038086 (0.0060076). Their paired interaction in [@eq:twofactors] was **−0.05485 (0.0059153)** in the same units. At the original setting of the second parameter, moving between endpoints changed the released observations for 512 labels, the pair of policy outputs for 509, and the pair of scores for 502. The gain changed for 492 labels, and the winning policy switched strictly for 95. Reducing pitch error favors the adaptive rule throughout the sampled grid. Stronger retention narrows its improvement from cleaner observations, and the two retention settings change order as noise falls. Estimate persistence using transitions as well as stationary passages. [@fig:sensitivity] displays both exploratory grids with paired standard error bars.

![Exploratory two-factor sensitivity grids reusing the 512 public labels. (A) Tempo-forecasting gain in milliseconds of next-beat period error across cue loss at late delay 7 and 2 beats; (B) harmonic-inference gain as wrong-key chord fraction avoided across note error at retention 0.76 and 0.93. Points show paired cell gains and whiskers one paired standard error; lines join evaluated settings only as a visual guide, not an interpolation law. Positive values favor the proposed policy.](figures/sensitivity.png){#fig:sensitivity width=100% fig-alt="Two-panel line and error-bar grid of exploratory paired gains on 512 shared public labels. Left: Study I period error avoided rises from 0.7376 to 0.7867 ms as cue loss falls at late delay 7 versus a nearly flat 0.1138 to 0.1139 ms at delay 2, with interaction -0.048975 ms. Right: Study II wrong-key fraction avoided rises from 0.10026 to 0.1932 at retention 0.76 and from 0.12619 to 0.16428 at retention 0.93, with interaction -0.05485."}

### What is recovery worth?

Let $g$ denote mean gain and $r$ the proposed policy's mean recovery loss minus the baseline's. A nonnegative weight $t$ converts recovery units into score units. For this hypothetical tradeoff,

$$
U(t)=g-tr,\qquad
(\forall t\geq 0,\ U(t)>0)\ \Longleftrightarrow\ (g>0\ \land\ r\leq 0).
$$ {#eq:recoverysign}

The equivalence in [@eq:recoverysign] follows by testing zero and allowing arbitrarily large weights. Recovery may already contribute to the primary score. The weight measures an additional preference and needs a separate justification before practical use.

### How concentrated is a strict lead?

Orient individual contributions $x_i$ toward the leading arm. For any threshold $z\geq 0$, removing a set $D$ of at most $k$ labels discards a total bounded by

$$
\sum_{i\in D} x_i\ \leq\ kz+\sum_i\max(0,x_i-z).
$$ {#eq:omitpairs}

Each term is at most its capped part plus the positive excess. Sorting contributions from largest to smallest attains the worst removal. We report the smallest prefix that can erase the lead while retaining at least one label; a zero denotes an initial tie, and if every pair favors one policy no such prefix exists. The bound in [@eq:omitpairs] holds regardless of the probability that a particular pair goes missing. [@tbl:omissions] reports the targeted omission counts.

| Setting | Study I omissions | Study II omissions |
|:---|---:|---:|
| Mechanism | 283 | 402 |
| Stress | 394 | 162 |
| Restored | 415 | 332 |

: Smallest number of targeted label omissions that erases the paired lead while retaining at least one label, by study and setting. A zero would denote an initial tie. {#tbl:omissions}

In the mechanism setting, erasing the period forecast advantage requires 283 targeted omissions, compared with 402 for the tonal center advantage. Under stress these counts become 394 and 162. The stronger dependence of the latter result on particular sequences would be lost in a comparison of mean gains alone. The accompanying Lean development proves the conditional inequalities and checks recorded comparisons; the proofs do not establish field validity or the appropriateness of any recovery weight.

## What the evidence supports—and what it does not

**Primary findings.** Under the preregistered stress settings, both proposed rules reduce error relative to their comparators on fresh paired worlds: emission-dated cue weighting reduces next-beat period error by 0.7376 ms (paired SE 0.02539; 470 wins, 42 losses, 0 ties), and leaky tonal evidence reduces the fraction of wrong-key chord events by 0.1003 (paired SE 0.008685; 351 wins, 19 ties, 142 losses). The initial paired studies, the independent validation, and the prospective replication agree in direction for both studies, and the single-factor restorations show that the timing gain is largely unchanged by cue-loss restoration (0.04909, SE 0.01107) while the tonal gain grows when note error is restored (0.09294, SE 0.007281).

**Secondary findings.** Mechanism gains are smaller than stress gains for tempo forecasting (0.3104 ms, SE 0.01568, versus 0.7376 ms under stress) but larger for harmonic inference (0.2394, SE 0.007327, versus 0.1003 under stress). Recovery contrasts favour the proposed rules under the specified endpoints (stress proposed-minus-baseline −2.292 ms for timing and −0.3296 for harmony), while posterior win probabilities change only slightly when the symmetric beta prior shape moves from one half to one. The cross-study pattern is therefore a genuine interaction with the stress settings, not a uniform increase in every advantage.

**Exploratory findings.** The two-factor grids are descriptive and reuse the same public labels. Shortening the late-delay bound from 7 to 2 beats nearly removes the benefit of restoring lost cues (interaction −0.048975 ms, SE 0.011873), whereas cleaner pitch evidence raises the tonal gain and interacts with retention (−0.05485, SE 0.0059153). Targeted-omission counts show that the timing advantage is less concentrated in a few labels under stress (394) than the tonal advantage (162), reversing the mechanism-setting ordering (283 versus 402). These analyses were chosen after examining the registered outcomes and receive no multiplicity correction.

**Negative and null results.** In the original control, cue visibility reliably improved role probabilities but did not reliably reduce next-onset error; switching-minus-symmetric timing contrasts were small and opposite in sign across ensemble sizes, and at a late quartet leader phase cues increased mean error by 1.015 ms with zero of 32 quartets improving. The gain sweep shows that larger correction gains can erase or reverse the duet advantage, and zero gain makes cue conditions coincide. In the closed-loop held-out comparison, emission-dated control changed mean spread by only −0.01579 ms (paired SE 0.01222, compatible with zero), did not shorten mean recovery latency, and did not improve the conditional-mean period forecast under absolute error despite better joint latent log loss. The optional sensing control found no gain from conditioning the second reading, and the 20000 ms delay arm produced identical cue arms. Null contrasts do not establish equivalence.

**What is not established.** None of the evidence concerns human performers, real ensembles, or the QUARTET recordings. Role labels are simulator states, not causal leadership attributions; cue effects depend on the specified phase target, correction gain, and packet delay because delay changes timing evidence and cue content together. The Lean results are conditional statements about the specified models and inequalities, and the simulator evidence does not establish that the assumed data-generating processes hold in the field or that stale, clipped closed-loop feedback is stable.
