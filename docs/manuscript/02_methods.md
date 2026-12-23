# Methods {#sec:methods}

## Design at a glance

The paper combines a development control for delayed ensemble timing with two linked, preregistered inference studies and a closed-loop generative validation. The control and the linked studies use different observation models and outcome units, so they are not pooled. [@tbl:design] summarizes the questions, units, policies, information boundaries, pairings, sample sizes, and uncertainty calculations; the sections that follow give the generators, rules, and protocols in full. [@fig:design] maps the evidence layers to the analyses reported below.

| Design element | Original development control | Study I: tempo forecasting | Study II: harmonic inference |
|:---|:---|:---|:---|
| Question | Does a switching leadership model with role cues improve delayed duet and quartet forecasts? | Does emission-aware cue weighting improve period forecasts across delay, cue loss and tempo shock? | Can discounting old pitch-class evidence improve tonal-center estimates after unannounced modulation? |
| Unit of analysis | One seeded synthetic performance at a fixed ensemble size (2 or 4 voices; 32 beats). | One paired synthetic world label; one paired difference per world. | One paired synthetic world label; one paired difference per world. |
| Arms and policies | Fixed, symmetric and switching filters; cue visible vs masked; correction gains 0, 0.3, 0.6 and 1; phase targets −6, 0, +6 ms; packet delays 120, 500, 1200 and 20000 ms. | `delivery_recency` comparator vs `emission_recency` proposal; mechanism, stress and restored settings. | `cumulative_key` comparator vs `adaptive_key` proposal; mechanism, stress and restored settings. |
| Information boundary | Observer uses its own onset and delivered partner events only; hidden leader state, future onsets and masked cues are excluded. | Only reports delivered before the forecast are used; emission recency counts elapsed beats from emission, delivery recency from delivery. | Only current and earlier pitch-class sets are observed; future chords, key label and modulation time are hidden. |
| Primary outcome | Median absolute next-onset error (ms, lower preferred); role probability and Brier loss as role diagnostics. | Next-beat period error (ms, lower preferred); paired gain positive favors emission recency. | Fraction of chord events assigned the wrong tonal center (lower preferred); paired gain positive favors adaptive key. |
| Pairing and dependence | Cue-visible and cue-masked scores paired within performance; seeds 0–9 shared across filters and sizes. | Mechanism, stress and restored settings reuse 128 initial labels and 512 prospective labels, respectively. | Mechanism, stress and restored settings reuse 128 initial labels and 512 prospective labels, respectively. |
| Sample sizes | 10 performances per ensemble size (20 total); 62 duet and 372 quartet directed forecasts per performance; phase extension 32 performances per size and phase; delay check 32 seeds per size and delay. | Initial paired study 64 development, 128 mechanism and 128 stress worlds; independent validation 512 fresh labels; prospective replication 512 fresh labels; exploratory grids reuse prospective labels. | Initial paired study 64 development, 128 mechanism and 128 stress worlds; independent validation 512 fresh labels; prospective replication 512 fresh labels; exploratory grids reuse prospective labels. |
| Uncertainty | Median of ten performance medians; paired seed ranges; 95% paired bootstrap intervals for phase comparisons. | Paired standard errors across worlds; 1.96 paired SE whiskers; beta-prior predictive probabilities at half-unit and unit shapes. | Paired standard errors across worlds; 1.96 paired SE whiskers; beta-prior predictive probabilities at half-unit and unit shapes. |

: Design summary for the original development control, Study I (tempo forecasting), and Study II (harmonic inference). Paired gains are oriented so positive values favor the proposed policy; all observations are synthetic. {#tbl:design}

![Design and evidence flow across the original control, the two linked studies, independent validation, prospective replication, and exploratory analyses. Boxes show each layer's question, unit, sample size and role in the argument; arrows trace which evidence informs confirmatory, secondary, and post hoc claims.](figures/design-flow.png){#fig:design width=100% fig-alt="Flow diagram linking the original synthetic control, initial paired studies, independent validation, preregistered prospective replication, and exploratory sensitivity grids. The control compares fixed, symmetric and switching filters in 20 matched performances; Study I compares delivery and emission recency for period error in milliseconds and Study II compares cumulative and adaptive key scores for wrong-key fraction; validation and prospective replication use 512 fresh labels per study; exploratory grids reuse the 512 prospective labels."}

## Original control: exogenous playback and admissible observations

### Exogenous oscillator playback

Let $b=1,\ldots,B$ index score beats and $j=0,\ldots,N-1$ index performers. The fixture has $B=32$ and runs with $N=2$ and $N=4$. A score clock $c_b$ starts at zero and advances by $T_b=500$ ms before beat 17 and by $T_b=470$ ms from beat 17 onward. The simulated leader $L_b$ is performer zero through beat 16 and performer one thereafter. For each voice we update a continuous residual $z_{bj}$ and emit an onset $x_{bj}$:

$$
\begin{aligned}
z_{bj} &= \rho z_{b-1,j}+(1-\rho)\mu_{bj}+\epsilon_{bj}+I_{bj},\\
x_{bj} &= c_b+z_{bj},\\
\mu_{bj} &= -6\,\mathrm{ms}\;\mathbf{1}\{j=L_b\}.
\end{aligned}
$$ {#eq:oscillator-playback}

The residuals begin at zero, $\rho=0.65$, and innovations are independent uniform draws from $[-2,2]$ ms. An impulse $I_{12,1}=60$ ms is the only nonzero intervention term. It directly changes a single onset and persists in the struck oscillator through the residual recursion, as summarized by [@eq:oscillator-playback]. The common clock drives all voices, and no oscillator reads another voice's phase. A binary cue accompanies each onset with probability 0.70 for the leader and 0.18 for a follower. Independent per-event streams keyed by seed, component, beat, and player align matched simulations even when the number of voices or the impulse changes. Playback is exogenous to the three predictors: forecasts are scored against these onsets but never alter them.

::: {.definition #def:admissible-history title="Admissible observation history"}
At an observer's own onset $x_{bi}$, the admissible history contains that own onset together with each partner event $(k,j)$ whose score beat satisfies $k\le b$ and which has been delivered to the observer at most once before the forecast is issued. In the replay conditions the delivery rule requires $x_{kj}+120\,\mathrm{ms}\le x_{bi}$, with simultaneous eligible deliveries ordered by delivery timestamp, score index, and performer. The hidden leader state, future onsets, and masked cue symbols are never part of the admissible history, and no forecast is issued after the final beat.
:::

The boundary in [@def:admissible-history] is what makes the development control a forecasting test rather than a smoothing calculation. Partner timestamps are aligned by score index and never interpolated. The observer's view can be masked without changing onset or delivery times, so cue-visible and cue-masked arms share the same timing stream. In the cue ablation, the partner event's cue field is replaced with a missing value while every event time is preserved.

### Forecasting rules and role weighting

Each observer begins with a period estimate of 500 ms and updates it from differences of successive own onsets with gain $\alpha=0.25$. Let $\widehat T_{bi}$ be this estimate, and let voice $j$'s latest eligible onset be $x_{kj}$. The local projection is $p_j=x_{kj}+(b+1-k)\widehat T_{bi}$. The fixed filter places full weight on voice zero when its projection is available and uses the observer's own projection at startup otherwise. The symmetric filter distributes weight equally among the available projections. The switching filter uses a categorical vector $q$ over all voices, initialized uniformly. Before incorporating cues, $q$ mixes with the uniform distribution with weight 0.06. Each newly arrived partner event adds a clipped log-weight proportional to the negative same-score onset offset relative to the observer. A 24 ms timing scale and clipping at two log units bound this term. An available cue multiplies the emitting voice's weight by its Bernoulli likelihood ratio under leader versus follower probabilities. Multiple deliveries contribute separately. The normalized categorical weights are restricted and renormalized over voices with available projections before forming the reference.

For normalized reference weights $w_j$ and available projections $p_j$, the common reference and partner forecasts are

$$
m=\sum_j w_j p_j,\qquad
\widehat x_{b+1,j}=p_j+\gamma(m-p_j),
$$ {#eq:reference-forecast}

with correction gain $\gamma=0.60$. A partner with no history is forecast at $m$, so [@eq:reference-forecast] assigns the reference to a missing target. The predicted onsets exclude the observer's own onset. The correction cost is the mean absolute adjustment $\lvert\gamma(m-p_j)\rvert$ across partner forecasts, in milliseconds; it charges zero for missing partners whose fallback already equals the reference. The fixed and symmetric filters always produce the same result whether cue symbols are visible or masked. The switching filter's role weights affect timing only through $m$; that dependence is the subject of the cue propositions below.

### Pilot metrics, role loss, and cue contrasts

For each seed and ensemble size, onset error is the median absolute error over directed observer-to-partner forecasts. The development summary takes a median of those performance medians and reports paired differences at the seed level within each ensemble size. Categorical tracking is the mean probability assigned to the true leader at the current observer beat. We also evaluate the entire categorical vector $q_{bi}$ with a Brier loss at each observer's forecast time. With $F$ the set of observer and beat pairs, the performance score is

$$
B_{\mathrm{role}}=\frac{1}{\lvert F\rvert}\sum_{(b,i)\in F}
\sum_{j=0}^{N-1}\left(q_{bi,j}-\mathbf{1}\{L_b=j\}\right)^2.
$$ {#eq:role-brier}

Lower scores on [@eq:role-brier] reward placing mass on the current leader. We vary the forecast gain over zero, 0.30, 0.60, and one, using identical playback and checking that each cue condition retains its framewise role scores. We first subtract masked from visible scores within performance. We then average paired Brier differences and take the median paired onset difference within each size. The latter need not scale linearly with gain because target positions and absolute errors differ across forecasts. The fixed and symmetric forecasts are checked for exact equality within every cue pair.

For the cue sensitivity, subtract each cue-masked switching score from the cue-visible score within the same seed and ensemble size. A positive probability difference means the cues improve role tracking. A negative onset-error difference means the cues improve median timing error in milliseconds. Count the signs and take the median paired timing difference within each size. Verify that the symmetric score is unchanged when cues are masked and use it as the common control for both timing contrasts. Recompute the cue timing median after omitting each seed in turn as an influence check. Omissions do not train or select a model, and their range is descriptive.

::: {.definition #def:cue-effect title="Paired cue effect"}
On a fixed generated performance, subtract the cue-masked loss from the cue-visible loss. Compute one contrast for the average categorical Brier score over observer beats and another for the mean absolute onset error over directed forecasts, in milliseconds.
:::

For fixed playback and delivery lag, write $a_k$ for the projected time of voice $k$, $p_k$ and $q_k$ for the normalized reference weights with and without cues, and $g$ for the phase gain. Then the cue perturbation of the timing reference is

$$
\Delta m=\sum_k (p_k-q_k)a_k .
$$ {#eq:cue-reference}

::: {.proposition #prop:cue-projection title="Cue transmission through the timing reference"}
For a target with an observed projection, the visible-minus-masked forecast equals $g\Delta m$ in [@eq:cue-reference]. For an unseen target the difference is $\Delta m$. If projected times coincide, changing the weights has no effect on timing at that frame.
:::

To prove [@prop:cue-projection], compare the two predictions $(1-g)a_j+gm$ from [@eq:reference-forecast]. The timing observations and the period estimate match, leaving only the difference in $m$ in [@eq:cue-reference]. For missing projections, the reference itself supplies the forecast. Finally, the normalized weights each sum to one, so their difference sums to zero. With two projected times 0 and 10 ms, for example, let the cue raise the weight on the first voice from 0.5 to 0.9. If the first voice is the leader, this improves Brier loss. With $g=0.6$, the second voice's forecast shifts from 7.0 ms to 4.6 ms. If its realized time is 8 ms, its absolute error rises from 1.0 to 3.4 ms. The proposition therefore explains why accurate role evidence can still worsen timing error: the weighted reference moves, and the sign of the resulting absolute-error change depends on where the future target lies.

The matched no-impulse world uses the same seed and dynamics and sets $I_{12,1}=0$. Define spread $S_b=\max_j x_{bj}-\min_j x_{bj}$. Recovery is the first run starting at or after the impulse with three consecutive values of $S_b$ at most 20 ms. We report the run's starting beat minus the impulse beat. A performance with no qualifying run by the end is right-censored. All episode scores and recovery measurements are in `evidence/pilot.json`.

### Phase-target and packet-delay interventions

To vary role structure without changing the observation clock, we generated 32 new paired performances of each size at each leader phase target (−6, 0, and +6 ms relative to the followers' target). We held the tempo sequence, role labels, cue draws, timing innovation streams, partner delay at 120 ms, and forecast gain at 0.60. This retains the same potential cue sequence across phase offsets. A change in onsets can still change exactly when a delayed cue enters a view. Within each phase condition, revealing or masking the cue symbols keeps the onset and delivery times fixed. The phase target is a parameter of the generator. The forecasting rule continues to treat earlier partners as stronger timing evidence for leadership. We scored the four forecast origins from immediately before through two beats after handover as a local diagnostic. Intervals resample 32 whole matched performances 2,000 times within each size and phase condition. Interactions pair the late and early contrasts at the same seed before resampling.

With the nominal early leader phase fixed, a separate replay generated each performance once and replayed partner-packet delays of 120, 500, 1200, and 20000 ms. We used 32 new seeds at each ensemble size and retained both cue conditions for every delay. A packet contains the partner onset and the optional cue for its score position; masking removes only the cue. The fixed and symmetric forecasts are checked for exact equality within every cue pair. The 20000 ms arm exceeds the entire forecast horizon and controls for a cue flag leaking into the timing filter without any received event. We count delivered packets and changed forecast frames and summarize visible-minus-masked losses across seeds. For 1200 minus 120 ms, we compute the paired change in that cue effect and its standard error across complete performances.

::: {.proposition #prop:observer-only-reference title="Fallback with only the observer projection"}
If the normalized timing weights put all mass on the observer because no partner projection is available, the reference in [@eq:reference-forecast] equals the observer projection. Every missing-partner forecast equals that projection at any phase-correction gain.
:::

By [@prop:observer-only-reference], changing role weights can affect the timing branch only after at least one partner projection is available. The fallback assigns the reference to a missing target, so phase correction multiplies a zero difference. In the no-delivery arm, no role cues can alter the categorical update either. The Lean module `formal/Domain.lean` verifies the timing fallback using a finite point mass. The replay in `evidence/domain-check.json` checks both kinds of loss and the observation boundary.

### Closed-loop generative validation

The closed-loop study separates delayed filtering from physical timing control. It uses a 36-beat process with independent categorical tempo and leadership transitions. Each keeps its state or redraws from a uniform prior with probability 0.16 for tempo or 0.24 for leadership. Tempo determines a 500- or 465-ms score period. Each beat emits a noisy tempo indicator and a noisy leader indicator, both tagged by emission beat. The tempo packet carries the measured onset vector for that beat. Report noises, packet delays, and losses use independent, seed-addressed streams. The development duet delivers timing packets with a delay of zero to one beat and cues after one to three beats. The held-out quartet uses one to three beats for timing and two to five beats for cues, with higher loss rates. All arms share the score, hidden states, disturbances, and packet clocks; the measured onset vector can change under actuation.

For a binary projection of the filter, let $p$ be the emission-beat prior, $\ell_0,\ell_1$ the received likelihood factors, and $b_{00},b_{10}$ the transition probabilities into state zero from states zero and one. After conditioning and one prediction the probability is

$$
\Pr(X_{t+1}=0\mid y_t)=
\frac{p\ell_0 b_{00}+(1-p)\ell_1b_{10}}{p\ell_0+(1-p)\ell_1}.
$$ {#eq:ensemble-emission-update}

Delayed observations insert their likelihoods at their own score beats and recompute the affected forward suffix. The receipt-dated controller uses the same likelihood law but inserts every report at receipt. Each policy forms a predicted period from its filtered tempo state. The closed-loop actuator moves toward the leader-weighted onset of the newest available timing packet, with exponential age attenuation and a maximum move of 15 ms at the 500-ms reference period, scaled in proportion to the predicted beat period. Fixed playback computes forecasts with zero moves. The correction affects the next oscillator state. Recovery starts at a 65-ms impulse on beat index 12 and requires three beats in succession with spread at most 18 ms. The latency is the start of that run; censoring means that no such run was completed during the score.

::: {.proposition #prop:ensemble-delayed-contraction title="Delayed filtering and stable zero-delay correction"}
Equation [@eq:ensemble-emission-update] normalizes at the emission beat before pushing mass through the transition. In the no-delay, noise-free, unclipped case with common target and gain $g$, multiplying by phase retention $\rho$ scales each signed pairwise phase difference by $\rho(1-g)$. If $0\le\rho\le1$, $0<g\le1$, and the difference is nonzero, its magnitude strictly contracts. The exact Lean claims in `formal/Domain.lean` do not cover stale or clipped corrections.
:::

The contraction claim in [@prop:ensemble-delayed-contraction] motivates the closed-loop comparison but is not a stability proof for the implemented stale-packet controller. The generative evidence file records the matched ensembles, recovery counts, and diagnostics; the example in [@ex:delayed-filter-microcase] shows the arithmetic of emission dating on a single delayed signal.

### Optional sensing control

The two readings in the optional sensing control concern a slowing beat. Neither identifies the leader, and the binary model cannot measure the magnitude of an onset error in milliseconds. We use this auxiliary model to separate the value of deciding *when* to read from the value of a particular domain policy. The reference emission channel is offered once on either side of its state transition. Each observation has an illustrative base fee of 0.05 nats. A skipped read leaves the belief unchanged at that instant. Let $b$ be the predicted probability of the first state at the final opportunity, $H$ binary entropy in nats, and $c$ the price of the final reading. If $b_y$ denotes the posterior after observing $y$, the minimum expected terminal loss is

$$
V(b)=\min\left\{H(b),\ c+\sum_{y:\,p(y)>0}p(y)H(b_y)\right\}.
$$ {#eq:optional-reading-value}

We compare buying the first reading with skipping it. Buying incurs the first fee only on purchase; each possible report is propagated through the transition before [@eq:optional-reading-value] is evaluated and the results are averaged over reports. Skipping leaves the belief unchanged at the first opportunity and evaluates the same final value from the propagated belief. A fixed schedule commits to both decisions at the outset. Independent enumeration of hidden paths checks the solution for every fee pair. Both fees scale together from zero through eight times their base values.

The separate report-market comparison in `evidence/report-market.json` prices a degraded report for logarithmic prediction in nats, with classification reported as probability of error. Its scenarios vary the postprocessing kernel and decoder calibration; the Lean modules `formal/ReportMarket.lean` and `formal/PaidRead.lean` treat supported decoders under a finite prior [@blackwell1953].

## Two linked studies: models and estimands

The first linked experiment isolates a timing mechanism in the original problem. The second asks a distinct question with a new observation and decision model. Both use synthetic worlds. The development sample comprises 64 seeds. Two held-out settings reuse 128 new seeds, so estimates across these settings are dependent. Each contrast uses a single paired difference per world; a world containing multiple agents, events, or factorial cells contributes one observation. Independent validation and the preregistered prospective replication each draw 512 fresh labels per study, separate from the development and initial held-out seeds.

### Tempo forecasting under delayed and missing cues

A target beat period drifts gradually and may undergo a step change of random sign. Three sources issue noisy period reports per beat, and reports are independently subject to delivery delay and loss. Each report includes its emission beat. Both policies receive a report at its delivery beat and use only reports delivered before issuing each forecast. The distinction is whether the elapsed beat count starts at delivery or emission. For delivered period estimates $r_j$, emission beat $s_j$, delivery beat $d_j$, retention factor $\lambda$, and weight $\eta$ on the preceding forecast, the shared update form is

$$
\widehat P_{t+1}=\frac{\eta\widehat P_t+\sum_{j:d_j\leq t}\lambda^{t-e_j}r_j}{\eta+\sum_{j:d_j\leq t}\lambda^{t-e_j}},
$$ {#eq:period-update}

where [@eq:period-update] uses $e_j=s_j$ under emission recency and $e_j=d_j$ under delivery recency.

::: {.definition #def:emission-recency title="Emission-dated and delivery-dated period weighting"}
Let $\mathcal{D}_t=\{j:d_j\le t\}$ be the reports delivered by forecast beat $t$, with emission beat $s_j$, delivery beat $d_j$, and period estimate $r_j$. The emission-dated forecast uses age $t-s_j$ in [@eq:period-update]; the delivery-dated forecast uses age $t-d_j$ with the same prior weight $\eta$ and retention $\lambda$. Reports not in $\mathcal{D}_t$ contribute no term.
:::

::: {.proposition #prop:immediate-delivery-equivalence title="Immediate-delivery equivalence"}
If every delivered report satisfies $d_j=s_j$, then for every $\lambda$ and every forecast beat $t$ the emission-dated and delivery-dated weights agree, $\lambda^{t-s_j}=\lambda^{t-d_j}$. With identical initialization and report streams, the two policies in [@def:emission-recency] therefore produce identical period forecasts. The Lean theorem `MusicPaired.zero_delay_weight` in `formal/Paired.lean` records this identity.
:::

Delay, loss, and shock are crossed within each matched seed, and missing reports contribute no term to [@eq:period-update]. The endpoint is absolute error for the next period, with early recovery averaged across six forecast targets starting at the shock or sham beat. The two weights coincide with immediate delivery as stated in [@prop:immediate-delivery-equivalence]. We expect the largest emission-aware advantage when delayed pre-shock reports compete with fresher post-shock reports. If loss eliminates fresh reports, the previous forecast may dominate and prolong the error. Periods are synthetic, the sources share one target pulse, and forecasts never alter note onset. Validation would use the QUARTET performance dataset to estimate report noise and candidate smooth periods from annotated performances [@mtgquartet]. A controlled replay would independently impose auditory cue withholding, delivery delay, and instructed accelerations or decelerations. Forecasts would be locked before the next target beat across held-out performances, and onset synchronization would be measured as a separate outcome if human performers acted on the feedback.

### Harmonic inference after an unannounced modulation

An ensemble member who joins an ongoing phrase may have to infer its tonal center from chords that fit several keys. Evidence accumulated before a modulation can then favor the old key even as the new one gains support. We compare cumulative evidence with a leaky accumulator to ask when a shorter memory improves tonal-center identification. This cognitive task uses pitch content and locally inferred harmony, independent of the timing forecast in the preceding study.

The latent tonal center begins in one of twelve major keys. At an unannounced point it moves by a fourth, fifth, or whole tone in either direction, according to the specified interval mixture. The model samples a diatonic triad at each chord event, giving the tonic its own probability. The resulting pitches can be dropped or shifted by a semitone. Both policies observe only the current and earlier pitch-class sets. They score an observed set $X_t$ by rewarding pitches in each candidate major scale, penalizing pitches outside it, and adding support for an exact tonic triad. With compatibility score $c$, the update is

$$
E_t(k)=\lambda E_{t-1}(k)+c(X_t,k).
$$ {#eq:key-evidence-update}

::: {.definition #def:key-evidence title="Leaky tonal evidence and tie-retaining decision rule"}
For each of the twelve candidate major keys $k$, let $c(X_t,k)$ be the compatibility score of the observed pitch-class set $X_t$ with key $k$, and let $\lambda\in(0,1]$ be the retention factor. Evidence evolves by [@eq:key-evidence-update] from a common initial vector. The decision rule selects a key maximizing $E_t(k)$ and retains the previous key at a tie if it is among the maximizers. The cumulative comparator uses $\lambda=1$; the adaptive policy uses $\lambda<1$.
:::

The long-memory comparator uses $\lambda=1$, while the adaptive policy in [@def:key-evidence] uses $\lambda<1$. Each selects the highest-scoring key, retaining the previous key at a tie if it is among the candidates. We pair the policies on identical pitch observations and evaluate classification error over the full trial and over the first eight chords after modulation. Discounting should help when direct tonic evidence for the new key arrives after a lengthy opening in the old key. Severe corruption can make short-term evidence unstable and lead to premature reassignment. This stimulus model excludes minor keys, voice leading, bass roles, and expressive timing. For empirical validation, independent analysts would annotate key transitions and ambiguous spans in held-out ensemble passages. Performers would mark their perceived key at prespecified chord boundaries during a separate listening experiment with graded note masking. Comparison with those judgments would test whether an empirically estimated retention factor tracks adaptation latency and whether chord-order cues add predictive value beyond pitch-class compatibility.

### Paired estimands and uncertainty

Let $L_i(a;s)$ be the score of policy $a$ in world $i$ under setting $s$, with lower scores preferred in both linked studies. The oriented paired gain is

$$
g_i(s)=L_i(\text{baseline};s)-L_i(\text{proposal};s),
$$ {#eq:gain-estimand}

so positive values in [@eq:gain-estimand] favor the proposed policy in that study's own units. The preregistered primary estimate is the mean gain under stress. Write $g_i(s)$ for the signed gain on label $i$ in setting $s$. A comparison between settings reuses the same label $i$. For $n=512$ we estimate the change in effect and its Monte Carlo variance by

$$
d_i = g_{i,S}-g_{i,M}, \qquad
\widehat{\Delta}=\frac{1}{n}\sum_{i=1}^{n}d_i, \qquad
\widehat{\mathrm{Var}}(\widehat{\Delta}) =
\frac{\sum_{i=1}^{n}(d_i-\widehat{\Delta})^2}{n(n-1)}.
$$ {#eq:paired-variance-estimator}

The estimator in [@eq:paired-variance-estimator] retains within-label dependence. Differences between settings can combine several changes to the world law. Sensitivity checks using development labels isolate particular changes. Uncertainty about a real population or a misspecified simulator is outside this calculation. In the initial paired studies, standard errors use the same world-level differences; in independent validation and prospective replication, the unit remains the paired world label.

### Single-factor restoration and exploratory interactions

In the prospective replication, a diagnostic run restores one factor in the stress setting to its mechanism value. It shares the label and contributes no extra independent observation. If $r$ restores a single factor of the stress setting $s$, the paired sensitivity estimate and its Monte Carlo standard error are

$$
d_i = g_i(r)-g_i(s), \qquad
\bar d=\frac{1}{n}\sum_i d_i, \qquad
\mathrm{SE}(\bar d)=\sqrt{\frac{\sum_i(d_i-\bar d)^2}{n(n-1)}}.
$$ {#eq:pairedrestore}

The effect in [@eq:pairedrestore] measures how the policy comparison changes. A positive value can arise even when both policies deteriorate. A tie means equal utility on one label. We also count ties on which the full reference outputs differ, including differences in reported probabilities, and ties in which the winning policy switches strictly.

The exploratory grids, chosen after examining the registered outcomes, reuse the 512 public labels and add no independent replication. Write $g_i(a,b)$ for the oriented gain on label $i$. The registered parameter moves from the stressed value $a_0$ to the restored value $a_1$. We repeat that comparison after changing a second parameter from $b_0$ to $b_1$. For each label we calculate

$$
I_i = [g_i(a_1,b_1)-g_i(a_0,b_1)]-[g_i(a_1,b_0)-g_i(a_0,b_0)].
$$ {#eq:twofactors}

The interaction in [@eq:twofactors] has the units of gain. We average it over 512 labels and calculate the standard error from the paired interactions. A small interaction can coexist with different gains throughout the grid. In a sequential simulation the same random stream can yield a different event sequence after the first parameter change. The two exploratory grids vary cue loss against late delay for Study I and note error against retention for Study II, as reported in the Results.

## Independent validation, replication, and formal scope

The validation protocol separates aims, data-generating mechanisms, estimands, methods, and performance measures [@morris2019simulation]. A second implementation draws each world. Both policies receive the same admissible observations, and a second evaluator reconstructs charges and recovery from the realized decisions. The experiment shares model assumptions and policy definitions with the earlier study. Study I's independent cue generator schedules reports as events on a delivery calendar. Matched versions of an event share emission time, noise, and potential delay even if its message is suppressed in the loss condition. The final interval has no subsequent forecast to inform. The scoring pass indexes forecasts by their target beat, so the first forecast in the recovery window is made before the altered period becomes available. Signed error is recorded separately to expose persistent acceleration or deceleration bias. A development check crosses latency, missing reports, and tempo change. When delivery is instantaneous, the two clocks coincide and the entire sequence of predictions must agree, as required by [@prop:immediate-delivery-equivalence]. For the delayed condition, an independent calculation decays the accumulated weight and weighted sum once per beat, then credits each arriving cue according to its age at delivery. This tests the contribution of late messages without revisiting the past stream.

Study II's independent harmonic generator builds triads by taking alternate degrees of the major scale. Roots are limited to the first six degrees, so the diminished leading-tone triad is absent. A separate noise process can shift a heard pitch by a semitone. Sorting distinct pitch classes removes octave, voicing, and doubling information. For each estimate the evaluator records both an incorrect-key indicator and the shortest distance between estimated and generating tonics around the chromatic circle. Development cases isolate whole-tone moves from fourths and fifths and vary corruption within each group. A second calculation counts observed pitches outside each candidate scale and applies the tonic bonus. Transposing the observation must rotate all twelve compatibility scores by the same interval; the Lean module `formal/Validation.lean` records the transposed-interval identity. A unique maximum then rotates with the data. Ties can retain an earlier estimate or favor a lower numerical label, so the final decisions need not respect this symmetry.

The preregistered prospective replication committed each protocol and the executable scoring rules to the public repository before drawing labels. We used 512 fresh labels per study; each label defines a matched comparison under mechanism and stress, and the restoration diagnostic restores one stress factor to its mechanism value. For Study I the diagnostic changes `cue_loss` from 0.6 to 0.42; for Study II it changes `note_error` from 0.23 to 0.13. The two studies use different labels. The three settings within a study reuse labels, and the paired errors preserve this dependence. The restoration changes one parameter at the stressed values of all others, so its effect can differ at another point in the model.

The Lean results establish conditional statements about the specified models and inequalities. `formal/Domain.lean` proves the observer-only fallback in [@prop:observer-only-reference], the delayed update identity behind [@eq:ensemble-emission-update], and the zero-delay contraction in [@prop:ensemble-delayed-contraction]. `formal/Paired.lean` records the immediate-delivery weight identity of [@prop:immediate-delivery-equivalence] and the shared-evidence score difference for a leaky accumulator. `formal/PairedRisk.lean` proves that normalized label weights preserve paired subtraction and that policy-independent offsets cancel, which motivates the weighted contrast summaries below; `formal/Integrated.lean` proves the two-forecast absolute-loss switching condition and the circular tonal-distance classification boundary. `formal/PaidRead.lean` and `formal/ReportMarket.lean` cover the optional sensing and report-pricing comparisons. Matching executable checks test boundaries on constructed examples; neither step establishes that the assumed data-generating process holds in the field.

::: {.proposition #prop:paired-contrast-linearity title="Linear paired contrasts under label weights"}
For matched labels $i$ with oriented gains $g_i(s)$ and nonnegative weights $w_i$ summing to one, a weighted mean of paired differences equals the difference of weighted means,
$\sum_i w_i[g_i(S)-g_i(M)]=\sum_i w_i g_i(S)-\sum_i w_i g_i(M)$,
and adding a policy-independent offset to both arms cancels from any paired contrast. These identities are the `paired_shift` and `shift_offset` theorems in `formal/PairedRisk.lean`.
:::
