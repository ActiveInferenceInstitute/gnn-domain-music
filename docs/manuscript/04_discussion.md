# Interpretation of the original control

The main comparison gives the two controllers identical exogenous signals, packet clocks and actuator bounds while allowing their onset vectors to diverge. It measures the causal effect of the controller inside this generator. The duet shows a sharper spread reduction with emission dating than the quartet. Quartets also have more delay and loss, so the experiment cannot attribute that difference to instrument count alone. More accurate state probabilities do not ensure lower absolute error for a conditional-mean period estimate. In the held-out quartet, better probability scores accompanied slightly smaller average spread and slower mean post-impulse recovery.

For empirical validation, freeze partitions by performance and ensemble before evaluating the filter. Collect score-aligned onsets and measured delay between emission and receipt. Record leader annotations from multiple raters, with disagreements retained. First compare causal forecasts on unchanged playback by masking packets from recorded streams. Testing recovery under correction requires an independently timed intervention, matched actuator limits and separate logging of when corrections were applied. Report performer- or performance-level paired uncertainty, including performances that do not recover during the observation window. The current contraction result motivates a boundary check on such a replay and does not establish closed-loop stability under stale or clipped feedback.

## Scope of the earlier controls

Cue visibility improved role probabilities across the phase-offset comparisons. The timing benefit depended on how the weighted reference moved relative to the future target. A late leader generated the largest quartet error increase with cues in the phase experiment. Increasing the delay from 120 to 1200 ms weakened the role-score benefit at both sizes, while the onset-error benefit diminished in the duet and increased in the quartet. These paired effects concern the specified phase target, gains and delayed observations. Delay changes when both timing and cue evidence arrive, so the contrast does not isolate lateness of the cue from staleness of the onset.

The gain manipulation and no-delivery control address distinct routes by which role information can fail to affect forecasts. Zero correction gain preserves an observed partner's own projection. A missing partner instead receives the common reference at any gain. With no partner projections, that reference reduces to the observer's forecast, so both cue arms coincide. This is a property of the forecast calculation under missing observations.

The exogenous simulator measures recovery of playback after a timing impulse. Its decay follows the phase-retention parameter, with ensemble spread depending on whether the perturbed player lies at an extreme. Predictions never feed into this trajectory. The leader handover and tempo change coincide, so forecasting error near the transition cannot identify their individual contributions. The categorical state specifies a phase target and cue rate. Human leadership can involve shaping phrasing, entrances and adaptation in ways these variables omit. Testing forecasts on aligned recordings such as QUARTET would require a definition of role labels and a declared observation-delay protocol [@mtgquartet]. A closed-loop intervention would answer a separate recovery question.

# Two linked experiments

The first experiment isolates a mechanism in the original problem. The second asks a distinct question with a new observation and decision model. Both use synthetic worlds. The development sample comprises 64 seeds. Two held-out settings reuse 128 new seeds, so estimates across these settings are dependent. Each contrast uses a single paired difference per world. A world containing multiple agents, events or factorial cells contributes one observation.

## Cue delay, cue loss and tempo shock in ensemble forecasting

String quartet onset studies motivate models with feedback correction [@wing2014], and delayed coupling provides a way to describe the timing of interpersonal coordination [@demos2019]. Here we ask whether the age of the underlying cue improves forecasts of an externally evolving beat period when reports arrive late, are absent, or straddle a sudden tempo change. The model isolates forecast error before attributing any effect to the musicians' corrections.

A target beat period drifts gradually and may undergo a step change of random sign. Three sources issue noisy period reports per beat, and reports are independently subject to delivery delay and loss. Each report includes its emission beat. Both policies receive it at its delivery beat and use only reports delivered before issuing each forecast. The distinction is whether the elapsed beat count starts at delivery or emission. For delivered period estimates $r_j$, timestamp $s_j$, retention factor $\lambda$, and weight $\eta$ on the preceding forecast, the update is

$$
\widehat P_{t+1}=\frac{\eta\widehat P_t+\sum_{j:d_j\leq t}\lambda^{t-s_j}r_j}{\eta+\sum_{j:d_j\leq t}\lambda^{t-s_j}}.
$$ {#eq:m451aa9d264e9}

Delay, loss and shock are crossed within each matched seed. Each cell shares the period drift and report noise realizations, and missing reports contribute no term. The endpoint is absolute error for the next period, with early recovery averaged across six forecast targets starting at the shock or sham beat. The two weights coincide with immediate delivery. We expect the largest emission-aware advantage when delayed pre-shock reports compete with fresher post-shock reports. If loss eliminates fresh reports, the previous forecast may dominate and prolong the error.

Periods are synthetic, the sources share one target pulse, and forecasts never alter note onset. Validation would use the QUARTET performance dataset to estimate report noise and candidate smooth periods from annotated performances [@mtgquartet]. A controlled replay would independently impose auditory cue withholding, delivery delay and instructed accelerations or decelerations. Forecasts would be locked before the next target beat across held-out performances, and onset synchronization would be measured as a separate outcome if human performers acted on the feedback.

### Paired estimates

The comparator is delivery recency. The proposed rule is emission recency. The score measures milliseconds of next beat period error, with lower scores preferred. The difference subtracts the comparator from the proposed rule. The last column counts identical scores.

| Setting | Worlds | Comparator | Proposed | Difference | Paired SE | Ties |
|:---|---:|---:|---:|---:|---:|---:|
| Development | 64 | 6.366 | 6.279 | -0.08635 | 0.03062 | 0 |
| Mechanism | 128 | 7.571 | 7.284 | -0.2877 | 0.03298 | 0 |
| Stress | 128 | 9.945 | 9.2 | -0.7448 | 0.05132 | 0 |

Under stress the mean favors the proposed rule. The proposed rule improves the score in 117 stress worlds and worsens it in 11. Stored decision records differ in 128 worlds. The recovery measure is defined as follows. Mean absolute next-period error for six forecasts targeting the post-checkpoint beats. Its stress means are 26.51 for the comparator and 23.95 for the proposal.

A shared external pulse and period cues model forecasting rather than closed-loop synchronization.

## Harmonic inference after an unannounced modulation

An ensemble member who joins an ongoing phrase may have to infer its tonal center from chords that fit several keys. Evidence accumulated before a modulation can then favor the old key even as the new one gains support. We compare cumulative evidence with a leaky accumulator to ask when a shorter memory improves tonal-center identification. This cognitive task uses pitch content and locally inferred harmony, independent of the timing forecast in the preceding study.

The latent tonal center begins in one of twelve major keys. At an unannounced point it moves by a fourth, fifth or whole tone in either direction, according to the specified interval mixture. The model samples a diatonic triad at each chord event, giving the tonic its own probability. The resulting pitches can be dropped or shifted by a semitone. Both policies observe only the current and earlier pitch-class sets. They score an observed set $X_t$ by rewarding pitches in each candidate major scale, penalizing pitches outside it and adding support for an exact tonic triad. With compatibility score $c$, the update is

$$
E_t(k)=\lambda E_{t-1}(k)+c(X_t,k).
$$ {#eq:m147cfb28a930}

The long-memory comparator uses $\lambda=1$. The adaptive policy uses $\lambda<1$. Each selects the highest-scoring key, retaining the previous key at a tie if it is among the candidates. We pair the policies on identical pitch observations and evaluate classification error over the full trial and over the first eight chords after modulation. Discounting should help when direct tonic evidence for the new key arrives after a lengthy opening in the old key. Severe corruption can make short-term evidence unstable and lead to premature reassignment.

This stimulus model excludes minor keys, voice leading, bass roles and expressive timing. For empirical validation, independent analysts would annotate key transitions and ambiguous spans in held-out ensemble passages. Performers would mark their perceived key at prespecified chord boundaries during a separate listening experiment with graded note masking. Comparison with those judgments would test whether an empirically estimated retention factor tracks adaptation latency and whether chord-order cues add predictive value beyond pitch-class compatibility.

### Paired estimates

The comparator is cumulative key. The proposed rule is adaptive key. The score measures fraction of chord events assigned the wrong tonal center, with lower scores preferred. The difference subtracts the comparator from the proposed rule. The last column counts identical scores.

| Setting | Worlds | Comparator | Proposed | Difference | Paired SE | Ties |
|:---|---:|---:|---:|---:|---:|---:|
| Development | 64 | 0.5269 | 0.2405 | -0.2865 | 0.01795 | 0 |
| Mechanism | 128 | 0.5095 | 0.3053 | -0.2042 | 0.01483 | 4 |
| Stress | 128 | 0.5673 | 0.459 | -0.1083 | 0.019 | 4 |

Under stress the mean favors the proposed rule. The proposed rule improves the score in 88 stress worlds and worsens it in 36. Stored decision records differ in 128 worlds. The recovery measure is defined as follows. Key misclassification fraction during the first eight chords after the modulation. Its stress means are 0.8379 for the comparator and 0.5254 for the proposal.

Major triads and unordered pitch classes simplify harmonic function and tonal ambiguity.

## Interpreting the contrasts

In [@fig:paired], a positive value favors the proposed policy after orienting each outcome to its preferred direction. Intervals describe Monte Carlo uncertainty under each specified generator. Reusing a seed across settings need not preserve every draw when program branches change. The intervals do not address model misspecification, repeated comparisons or uncertainty about real population parameters. A tie in a finite simulation leaves open differences on other histories.

![Squares show the original 128 pairs and circles the 512 new pairs. Whiskers extend 1.96 paired standard errors either side of each mean. Panels use different units.](figures/paired.png){#fig:paired width=100% fig-alt="Original and independently generated estimates under mechanism and stress. Positive differences favor the proposed rule."}

## How the advantage changes under stress

A score improvement counts as a win. We estimate the chance of a decisive pair and, conditional on a difference, the chance of a win. Both probabilities have independent symmetric beta priors with half-unit shapes. The table gives the posterior predictive probability of a win in a fresh simulation under each setting. When every pair ties, the conditional win probability stays at its prior.

For the magnitude comparison we orient each score difference $g$ so positive favors the proposal. We keep the same seed label $i$ across the two settings and calculate

$$
s_i=g_{i,\mathrm{stress}}-g_{i,\mathrm{mechanism}}.
$$ {#eq:md0883ca386be}

Shift is the mean of these changes in each study’s own score units. SD is the posterior standard deviation of the mean under uniform simplex weights on the observed seed labels. It describes sensitivity to their relative weights and cannot capture outcomes absent from the simulations.

| Study | Mechanism | Stress | Shift | SD |
|:---|---:|---:|---:|---:|
| Timing | 0.7992 | 0.9073 | 0.4571 | 0.03066 |
| Harmony | 0.8532 | 0.6833 | −0.09592 | 0.01857 |

The advantage of timing correction grows under stress, while the gain in tonal inference contracts. This is consistent with a difference between a delayed cue whose arrival is recorded and a chord compatible with several keys. A test on performances would need synchronized arrival times and annotations of ambiguous harmony, with complete works held out.

JAX computes the paired moments and predictive probabilities [@jaxteam]. RxInfer independently fits both probability factors [@bagaev2023]. Both use the same outcome records. Agreement checks the computations, while the simulation assumptions require separate validation.

# Independent validation

Dating cues by emission helped under delay. Shorter tonal memory helped less when modulation was harder to distinguish from pitch noise. In the following table, study I measures milliseconds of period error and study II measures tonal classification error. A positive gain favors the proposed policy. Each row has 512 paired comparisons. SE denotes the Monte Carlo standard error.

| Study and setting | Gain | SE | Wins | Ties | Losses |
|:---|---:|---:|---:|---:|---:|
| I · mechanism | 0.2778 | 0.01616 | 398 | 0 | 114 |
| I · stress | 0.6524 | 0.02364 | 460 | 0 | 52 |
| II · mechanism | 0.2255 | 0.007315 | 445 | 14 | 53 |
| II · stress | 0.09489 | 0.009469 | 350 | 13 | 149 |

## Study I. Tempo forecasting under delayed and missing cues

Wing and colleagues estimated how players corrected timing differences during repeated string quartet performances [@wing2014]. In the present comparison, an external pulse evolves independently of the predictions. Any change in next-period error therefore measures the handling of cue age before mutual timing correction enters the problem.

The independent cue generator schedules reports as events on a delivery calendar. Matched versions of an event share the emission time, noise and potential delay even if its message is suppressed in the loss condition. The final interval has no subsequent forecast to inform. The scoring pass indexes forecasts by their target beat, so the first forecast in the recovery window is made before the altered period becomes available. Signed error is recorded separately to expose persistent acceleration or deceleration bias.

A development check crosses latency, missing reports and tempo change. When delivery is instantaneous, the two clocks coincide and the entire sequence of predictions must agree. For the delayed condition, an independent calculation decays the accumulated weight and weighted sum once per beat, then credits each arriving cue according to its age at delivery. This tests the contribution of late messages without revisiting the past stream.

To validate the timing mechanism, an ensemble could follow a common pulse while an experimental monitor varies cue latency and omission independently. Reserve complete performances for prediction and compare forecast error against a synchronized reference clock. A separate unpaced condition would test whether mutual correction changes the ranking.

Stress changed the mean gain by 0.3746 (paired SE 0.02793). The complete policy outputs differed in 512 mechanism worlds and 512 stress worlds. The recovery endpoint was mean absolute next-period error for six forecasts targeting the post-checkpoint beats. Its proposed-minus-comparator contrast was -1.396 under the mechanism and -2.216 under stress.

Changing the symmetric beta shape from one half to one changed the predicted probability of a stress win from 0.8968 to 0.8951.

## Study II. Harmonic inference after modulation

Krumhansl and Kessler used probe-tone ratings after successive chords to follow changes in perceived key across modulating sequences [@krumhansl1982dynamic]. A profile of ratings can support several tonal interpretations simultaneously. Scoring a single estimated tonic against the generating key discards this ambiguity, so recovery here measures classification of a simulated sequence.

The independent harmonic generator builds triads by taking alternate degrees of the major scale. Roots are limited to the first six degrees, so the diminished leading-tone triad is absent. A separate noise process can shift a heard pitch by a semitone. Sorting distinct pitch classes removes octave, voicing and doubling information. For each estimate the evaluator records both an incorrect-key indicator and the shortest distance between estimated and generating tonics around the chromatic circle.

Development cases isolate whole-tone moves from fourths and fifths and vary corruption within each group. A second calculation counts observed pitches outside each candidate scale and applies the tonic bonus. Transposing the observation must rotate all twelve compatibility scores by the same interval. A unique maximum then rotates with the data. Ties can retain an earlier estimate or favor a lower numerical label, so the final decisions need not respect this symmetry.

A prospective listening test would compare listener judgments with annotations by independent musicians on held-out compositions. Report ambiguous passages and disagreement explicitly. The first eight post-change chords define the recovery window even when the listener continues to hear a plausible alternative tonal center.

Stress changed the mean gain by -0.1306 (paired SE 0.008917). The complete policy outputs differed in 512 mechanism worlds and 512 stress worlds. The recovery endpoint was key misclassification fraction during the first eight chords after the modulation. Its proposed-minus-comparator contrast was -0.4858 under the mechanism and -0.2815 under stress.

Changing the symmetric beta shape from one half to one changed the predicted probability of a stress win from 0.6826 to 0.6815.

# Prospective replication and sensitivity

We committed each protocol and the executable scoring rules to the public repository before drawing any labels for this replication. We used 512 fresh labels per study. Each label defines a matched comparison under the mechanism and stress settings. A diagnostic run restores one factor in the stress setting to its mechanism value. It shares that label and contributes no extra independent observation.

The primary estimate is the mean gain under stress. A positive gain favors the proposed policy in the study’s own units. Write $g_i(s)$ for the signed gain on label $i$ in setting $s$. If $r$ restores a single factor of the stress setting $s$, the paired sensitivity estimate and its Monte Carlo standard error are

$$
d_i = g_i(r)-g_i(s), \qquad
\bar d=\frac{1}{n}\sum_i d_i, \qquad
\mathrm{SE}(\bar d)=\sqrt{\frac{\sum_i(d_i-\bar d)^2}{n(n-1)}}.
$$ {#eq:pairedrestore}

The effect in [@eq:pairedrestore] measures how the policy comparison changes. A positive value can arise even when both policies deteriorate. Parentheses below give paired standard errors. A tie means equal utility on one label. The last column counts ties on which the full reference outputs differ, including differences in reported probabilities.

## Tempo forecasting under delayed and missing cues

Can recovering dropped cues compensate for delayed evidence under a tempo shock? The diagnostic changes `cue_loss` from 0.6 to 0.42. We measure gain in milliseconds of next beat period error.

| Setting | Gain (SE) | Wins | Ties | Losses | Changed ties |
|:---|---:|---:|---:|---:|---:|
| Mechanism | 0.3104 (0.01568) | 412 | 0 | 100 | 0 |
| Stress | 0.7376 (0.02539) | 470 | 0 | 42 | 0 |
| Restored | 0.7867 (0.02479) | 477 | 0 | 35 | 0 |

Stress minus mechanism was 0.4272 (0.02877). Restoration minus stress was 0.04909 (0.01107). The recovery endpoint was mean absolute next-period error for six forecasts targeting the post-checkpoint beats. Its stress difference, proposed minus baseline, was −2.292 (0.06326).

Reducing cue loss barely moved the advantage of weighting by emission time. Reports still arrived late. This leaves the timing of surviving reports as a separate explanation for the forecasting difference.

**Decision boundary.** For two ordered period forecasts, the longer forecast reduces absolute error exactly when the realized next period exceeds their midpoint. Opposite signed errors can cancel in the bias while absolute loss remains positive.

## Harmonic inference after modulation

Does cleaner pitch evidence change the benefit of discounting older notes? The diagnostic changes `note_error` from 0.23 to 0.13. We measure gain in fraction of chord events assigned the wrong tonal center.

| Setting | Gain (SE) | Wins | Ties | Losses | Changed ties |
|:---|---:|---:|---:|---:|---:|
| Mechanism | 0.2394 (0.007327) | 459 | 11 | 42 | 11 |
| Stress | 0.1003 (0.008685) | 351 | 19 | 142 | 19 |
| Restored | 0.1932 (0.007936) | 426 | 21 | 65 | 21 |

Stress minus mechanism was −0.1391 (0.008748). Restoration minus stress was 0.09294 (0.007281). The recovery endpoint was key misclassification fraction during the first eight chords after the modulation. Its stress difference, proposed minus baseline, was −0.3296 (0.0161).

Reducing note corruption nearly doubled the gain from adaptive key inference in this setting. Accurate recent notes make it easier to distinguish a modulation from an isolated outlier.

**Decision boundary.** For tonics encoded from zero through eleven, circular distance vanishes exactly on a correct label. One-semitone and six-semitone errors incur the same classification loss despite their different pitch distances.

## Limits of the comparison

The two studies use different labels. The three settings within a study reuse labels, and the paired errors preserve this dependence. The restoration changes one parameter at the stressed values of all others. Its effect can differ at another point in the model. The Lean results establish conditional statements. The matching executable checks test their boundaries on constructed examples. Neither step establishes that the assumed data-generating process holds in the field.


# Exploratory sensitivity of the comparisons

We chose the following diagnostics after examining the registered outcomes. All calculations reuse the public labels. The comparisons describe what happens inside the simulators and supply no independent replication.

## Changing two assumptions together

Write $g_i(a,b)$ for the oriented gain on label $i$. The registered parameter moves from the stressed value $a_0$ to the restored value $a_1$. We repeat that comparison after changing a second parameter from $b_0$ to $b_1$. For each label we calculate

$$
I_i = [g_i(a_1,b_1)-g_i(a_0,b_1)]-[g_i(a_1,b_0)-g_i(a_0,b_0)].
$$ {#eq:twofactors}

The interaction in [@eq:twofactors] has the units of gain. We average it over 512 labels and calculate the standard error from the paired interactions. A small interaction can coexist with different gains throughout the grid. In a sequential simulation the same random stream can yield a different event sequence after the first parameter change.

## Period error avoided

Does restoring cues matter when delayed cues arrive after only two beats?

The proposal `emission_recency` competes with `delivery_recency`. Gain is measured in milliseconds of next beat period error. The two gain columns vary `late_delay`.

| Cue loss | Original 7, gain (SE) | Alternate 2, gain (SE) |
| --- | --- | --- |
| 0.6 | 0.7376 (0.025395) | 0.11379 (0.0087142) |
| 0.555 | 0.74709 (0.025329) | 0.1114 (0.0084282) |
| 0.51 | 0.76208 (0.025273) | 0.1127 (0.0082873) |
| 0.465 | 0.77532 (0.024915) | 0.11303 (0.0082572) |
| 0.42 | 0.78669 (0.024795) | 0.1139 (0.0081208) |

The original endpoint change was 0.04909 (0.011071). The alternative change was 0.00011545 (0.0044735). Their paired interaction was **-0.048975 (0.011873)** in the same units.

At the original setting of the second parameter, moving between endpoints changed the released observations for 512 labels, the pair of policy outputs for 512 and the pair of scores for 512. The gain changed for 512 labels. The winning policy switched strictly for 29. A policy output can include a probability even when the terminal action stays the same.

Shortening the delay bound from seven beats to two nearly removes the benefit of restoring lost cues. The remaining gain from weighting by emission time is positive at every tested setting. A listening experiment would need distinct emission and arrival timestamps to identify this interaction.

## Tonal error avoided

Do cleaner notes still help when older harmony has more weight?

The proposal `adaptive_key` competes with `cumulative_key`. Gain is measured in fraction of chord events assigned the wrong tonal center. The two gain columns vary `retention`.

| Note error | Original 0.76, gain (SE) | Alternate 0.93, gain (SE) |
| --- | --- | --- |
| 0.23 | 0.10026 (0.0086846) | 0.12619 (0.0058854) |
| 0.205 | 0.12381 (0.0085868) | 0.14019 (0.0058163) |
| 0.18 | 0.14567 (0.0085305) | 0.15278 (0.0059574) |
| 0.155 | 0.16802 (0.0085656) | 0.15853 (0.0061393) |
| 0.13 | 0.1932 (0.0079362) | 0.16428 (0.0057149) |

The original endpoint change was 0.092936 (0.0072807). The alternative change was 0.038086 (0.0060076). Their paired interaction was **-0.05485 (0.0059153)** in the same units.

At the original setting of the second parameter, moving between endpoints changed the released observations for 512 labels, the pair of policy outputs for 509 and the pair of scores for 502. The gain changed for 492 labels. The winning policy switched strictly for 95. A policy output can include a probability even when the terminal action stays the same.

Reducing pitch error favors the adaptive rule throughout the sampled grid. Stronger retention narrows its improvement from cleaner observations. The two retention settings change order as noise falls. Estimate persistence using transitions as well as stationary passages.

The two cover panels show these gains in their respective units. Bars represent one paired standard error within a cell. A line joins evaluated settings to guide the eye. It does not specify an interpolation law.

## What is recovery worth?

Let $g$ denote mean gain and $r$ the proposed policy’s mean recovery loss minus the baseline’s. A nonnegative weight $t$ converts recovery units into score units. For this hypothetical tradeoff,

$$
U(t)=g-tr,\qquad
(\forall t\geq 0,\ U(t)>0)\ \Longleftrightarrow\ (g>0\ \land\ r\leq 0).
$$ {#eq:recoverysign}

The equivalence in [@eq:recoverysign] follows by testing zero and allowing arbitrarily large weights. Recovery may already contribute to the primary score. The weight measures an additional preference and needs a separate justification before practical use.

## How concentrated is a strict lead?

Orient individual contributions $x_i$ toward the leading arm. For any threshold $z\geq 0$, removing a set $D$ of at most $k$ labels discards a total bounded by

$$
\sum_{i\in D} x_i\ \leq\ kz+\sum_i\max(0,x_i-z).
$$ {#eq:omitpairs}

Each term is at most its capped part plus the positive excess. Sorting contributions from largest to smallest attains the worst removal. We report the smallest prefix that can erase the lead while retaining at least one label. A zero denotes an initial tie. If every pair favors one policy, no such prefix exists. The bound in [@eq:omitpairs] holds regardless of the probability that a particular pair goes missing.

| Setting | Study I omissions | Study II omissions |
|:---|---:|---:|
| Mechanism | 283 | 402 |
| Stress | 394 | 162 |
| Restored | 415 | 332 |

In the mechanism setting, erasing the period forecast advantage requires 283 targeted omissions, compared with 402 for the tonal center advantage. Under stress these counts become 394 and 162. The stronger dependence of the latter result on particular sequences would be lost in a comparison of mean gains alone.

The accompanying Lean development proves the conditional inequalities and checks recorded comparisons. The proofs do not establish field validity or the appropriateness of any recovery weight.

## Does the listener recover a clock or follow a leader?

Wing and colleagues estimated how players corrected timing relative to one another and found different correction patterns in two quartets [@wing2014]. That distinction matters for interpreting delayed cues. A player who follows one reliable partner can appear to discount old messages if that partner also tends to arrive first. The period error alone cannot distinguish those strategies.

A prospective listening study could replay the same performances with cue delays assigned separately from instrument identity. Preserve original onset times, record the delivered audio times, and compare a partner-specific correction model with the age-sensitive predictor. Hold out entire ensembles and evaluate forecasts before each next onset. A gain confined to one leader assignment would weaken the explanation based on cue age. Period prediction and the spread of performed onsets should be reported separately because correcting phase can narrow that spread even when a period estimate is inaccurate.

For tonal inference, annotate modulation boundaries independently of the model and retain disagreements between annotators. Pair each transition with a passage containing a brief chromatic departure that returns to the original key. Measure detection delay on sustained changes and false changes on returning passages. An apparent reduction in delay bought entirely by extra false changes would support a lower switching threshold as a competing explanation. Compare models at matched false-change rates on scores withheld by composition.
