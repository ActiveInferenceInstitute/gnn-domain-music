# Methods

## Separate clocks for generation and observation

The 36-beat process has independent categorical tempo and leader transitions. Each keeps its state or redraws from a uniform prior with probability 0.16 for tempo or 0.24 for leadership. Tempo determines a 500- or 465-ms score period. Each beat emits a noisy tempo indicator and a noisy leader indicator, both tagged by emission beat. The tempo packet carries the measured onset vector for that beat. Report noises, packet delays and losses use independent, seed-addressed streams. The development duet delivers timing packets with a delay of zero to one beat and cues after one to three beats. The held-out quartet uses one to three beats for timing and two to five beats for cues, with higher loss rates. All arms share the score, hidden states, disturbances and packet clocks. The measured onset vector can change under actuation.

For a binary projection of the filter, let $p$ be the emission-beat prior, $\ell_0,\ell_1$ the received likelihood factors and $b_{00},b_{10}$ the probabilities of the next state being zero. After conditioning and one prediction the probability is

$$
\Pr(X_{t+1}=0\mid y_t)=
\frac{p\ell_0 b_{00}+(1-p)\ell_1b_{10}}{p\ell_0+(1-p)\ell_1}.
$$ {#eq:ensemble-emission-update}

Delayed observations insert their likelihoods at their own score beats and recompute the affected forward suffix. The receipt-dated controller uses the same likelihood law but inserts every report at receipt. Each policy forms a predicted period from its filtered tempo state. The closed-loop actuator moves toward the leader-weighted onset of the newest available timing packet, with exponential age attenuation and a 15-ms maximum move scaled by the predicted beat period. Fixed playback computes forecasts with zero moves. The correction affects the next oscillator state. Recovery starts at a 65-ms impulse on beat index 12 and requires three beats in succession with spread at most 18 ms. The latency is the start of that run. Censoring means that no such run was completed during the score.

::: {#prop:ensemble-delayed-contraction .proposition title="Delayed filtering and stable zero-delay correction"}
Equation [@eq:ensemble-emission-update] normalizes at the emission beat before pushing mass through the transition. In the no-delay, noise-free, unclipped case with common target and gain $g$, multiplying by phase retention $\rho$ scales each signed pairwise phase difference by $\rho(1-g)$. If $0\leq\rho\leq1$, $0<g\leq1$ and the difference is nonzero, its magnitude strictly contracts. The exact Lean claims do not cover stale or clipped corrections.
:::

## Details of the earlier synthetic controls

## Exogenous oscillator playback

Let $b=1,\ldots,B$ index score beats and $j=0,\ldots,N-1$ index performers. The fixture has $B=32$ and runs with $N=2$ and $N=4$. A score clock $c_b$ starts at zero and advances by $T_b=500$ ms before beat 17 and by $T_b=470$ ms from beat 17 onward. The simulated leader $L_b$ is performer zero through beat 16 and performer one thereafter. For each voice we update a continuous residual $z_{bj}$ and emit an onset $x_{bj}$:

$$
\begin{aligned}
z_{bj} &= \rho z_{b-1,j}+(1-\rho)\mu_{bj}+\epsilon_{bj}+I_{bj},\\
x_{bj} &= c_b+z_{bj},\\
\mu_{bj} &= -6\,\mathrm{ms}\;\mathbf{1}\{j=L_b\}.
\end{aligned}
$$ {#eq:md894671ad875}

The residuals begin at zero, $\rho=0.65$, and innovations are independent uniform draws from $[-2,2]$ ms. An impulse $I_{12,1}=60$ ms is the only nonzero intervention term. It directly changes a single onset and persists in the struck oscillator through the residual recursion. The common clock drives all voices, and no oscillator reads another voice's phase. A binary cue accompanies each onset with probability 0.70 for the leader and 0.18 for a follower. Independent per-event streams keyed by seed, component, beat and player align matched simulations even when the number of voices or the impulse changes.

## Admissible observations

Observer $i$ forecasts immediately at $x_{bi}$. A partner event emitted at $x_{kj}$ with score index $k\le b$ is eligible once $x_{kj}+120\,\mathrm{ms}\le x_{bi}$. The observer sees its own current onset plus each newly delivered partner event once. Simultaneous eligible deliveries are sorted by timestamp, score index and performer. No interpolation is required. Playback requires each beat to finish before any onset of the following beat, ensuring every next-beat prediction precedes its target. The evaluator retains the full onset matrix, clock, leader and cue rows. In the cue ablation, the partner event's cue field is replaced with a missing value and all event times are preserved.

## Forecasting

Each observer begins with a period estimate of 500 ms and updates it from differences of successive own onsets with gain $\alpha=0.25$. Let $\widehat T_{bi}$ be this estimate, and let voice $j$'s latest eligible onset be $x_{kj}$. The local projection is $p_j=x_{kj}+(b+1-k)\widehat T_{bi}$. The fixed filter places full weight on voice zero when its projection is available and uses the observer's own projection at startup otherwise. The symmetric filter distributes weight equally among the available projections. The switching filter uses a categorical vector $q$ over all voices, initialized uniformly. Before incorporating cues, $q$ mixes with the uniform distribution with weight 0.06. Each newly arrived partner event adds a clipped log-weight proportional to the negative same-score onset offset relative to the observer. A 24 ms timing scale and clipping at two log units bound this term. An available cue multiplies the emitting voice's weight by its Bernoulli likelihood ratio under leader versus follower probabilities. Multiple deliveries contribute separately. The normalized categorical weights are restricted and renormalized over voices with available projections before forming the reference.

For normalized reference weights $w_j$, the common reference is $m=\sum_j w_j p_j$. A partner forecast is $\widehat x_{b+1,j}=p_j+\gamma(m-p_j)$ with correction gain $\gamma=0.60$. A partner with no history is forecast at $m$. The predicted onsets exclude the observer's own onset. The correction cost is the mean absolute adjustment across partner forecasts and has units of milliseconds. It charges zero for missing partners whose fallback already equals the reference. The fixed and symmetric filters always produce the same result whether cue symbols are visible or masked.

## Pilot metrics

For each seed and ensemble size, onset error is the median absolute error over directed observer-to-partner forecasts. The development summary takes a median of those performance medians and reports paired differences at the seed level within each ensemble size. Categorical tracking is the mean probability assigned to the true leader at the current observer beat. Its role probabilities are used for a diagnostic comparison between cue conditions.

For the cue sensitivity, subtract each cue-masked switching score from the cue-visible score within the same seed and ensemble size. A positive probability difference means the cues improve role tracking. A negative onset-error difference means the cues improve median timing error in milliseconds. Count the signs and take the median paired timing difference within each size. Verify that the symmetric score is unchanged when cues are masked and use it as the common control for both timing contrasts. Recompute the cue timing median after omitting each seed in turn as an influence check. Omissions do not train or select a model, and their range is descriptive.

Define spread $S_b=\max_j x_{bj}-\min_j x_{bj}$. Recovery is the first run starting at or after the impulse with three consecutive values of $S_b$ at most 20 ms. We report the run's starting beat minus the impulse beat. A performance with no qualifying run by the end is right-censored. The matched no-impulse world uses the same seed and dynamics and sets $I_{12,1}=0$. All episode scores and recovery measurements are in `evidence/pilot.json`.

## Separating role inference from its use

The probability on the true leader ignores how the remaining mass is distributed. We therefore evaluate the entire categorical vector $q_{bi}$ with a Brier loss at each observer's forecast time. With $F$ the set of observer and beat pairs, the performance score is

$$
B_{\mathrm{role}}=\frac{1}{\lvert F\rvert}\sum_{(b,i)\in F}
\sum_{j=0}^{N-1}\left(q_{bi,j}-\mathbf{1}\{L_b=j\}\right)^2.
$$ {#eq:mcd7afecac12a}

Lower scores reward placing mass on the current leader. We vary the forecast gain over zero, 0.30, 0.60 and one, using identical playback and checking that each cue condition retains its framewise role scores. We first subtract masked from visible scores within performance. We then average paired Brier differences and take the median paired onset difference within each size. The latter need not scale linearly with gain because target positions and absolute errors differ across forecasts.

## What is a second measurement worth?

The two readings concern a slowing beat. Neither identifies the leader, and the binary model cannot measure the magnitude of an onset error in milliseconds.

We use an auxiliary binary model to separate the value of deciding *when* to read from the value of a particular domain policy. The reference emission channel is offered once on either side of its state transition. Each observation has an illustrative base fee of 0.05 nats. A skipped read leaves the belief unchanged at that instant. Let $b$ be the predicted probability of the first state at the final opportunity, $H$ binary entropy in nats and $c$ the price of the final reading. If $b_y$ denotes the posterior after observing $y$, the minimum expected terminal loss is

$$
V(b)=\min\left\{H(b),\ c+\sum_{y:\,p(y)>0}p(y)H(b_y)\right\}.
$$ {#eq:m8f4953e2faf6}

We compare buying the first reading with skipping it, adding the first fee only on purchase. We integrate over all possible reports and propagate each posterior through the transition before evaluating $V$. A fixed schedule commits to both decisions at the outset. Independent enumeration of hidden paths checks the solution for every fee pair. Both fees scale together from zero through eight times their base values.

## Cue information under different leader phases

::: {#def:cue-effect .definition title="Paired cue effect"}
On a fixed generated performance, subtract cue-masked loss from cue-visible loss. Compute one contrast for the average categorical Brier score over observer beats and another for the mean absolute onset error over directed forecasts, in milliseconds.
:::

For fixed playback and delivery lag, write $a_k$ for the projected time of voice $k$, $p_k$ and $q_k$ for the normalized reference weights with and without cues, and $g$ for the phase gain. Then the cue perturbation of the timing reference is

$$
\Delta m=\sum_k (p_k-q_k)a_k .
$$ {#eq:cue-reference}

::: {#prop:cue-projection .proposition title="Cue transmission through the timing reference"}
For a target with an observed projection, masking cues shifts the visible-minus-masked forecast by $g\Delta m$. For an unseen target the shift is $\Delta m$. If projected times coincide, changing the weights has no effect on timing at that frame.
:::

To prove [@prop:cue-projection], compare the two predictions $(1-g)a_j+gm$ for a target with projection $a_j$. The timing observations and the period estimate match, leaving only the difference in $m$ in [@eq:cue-reference]. For missing projections, the reference itself supplies the forecast. Finally, the normalized weights each sum to one, so their difference sums to zero. With two projected times 0 and 10 ms, for example, let the cue raise the weight on the first voice from 0.5 to 0.9. If the first voice is the leader, this improves Brier loss. With $g=0.6$, the second voice's forecast shifts from 7.0 ms to 4.6 ms. If its realized time is 8 ms, its absolute error rises from 1.0 to 3.4 ms.

We generated 32 new paired performances of each size at each leader phase target (−6, 0 and +6 ms relative to the followers' target). We held the tempo sequence, role labels, cue draws, timing innovation streams, partner delay at 120 ms and forecast gain at 0.60. This retains the same potential cue sequence across phase offsets. A change in onsets can still change exactly when a delayed cue enters a view. Within each phase condition, revealing or masking the cue symbols keeps the onset and delivery times fixed. The phase target is a parameter of the generator. The forecasting rule continues to treat earlier partners as stronger timing evidence for leadership. We scored the four forecast origins from immediately before through two beats after handover as a local diagnostic. Intervals resample 32 whole matched performances 2,000 times within each size and phase condition. Interactions pair the late and early contrasts at the same seed before resampling.

## When delay prevents role information from arriving

With the nominal early leader phase fixed, generate each performance once and replay partner-packet delays of 120, 500, 1200 and 20000 ms. Use 32 new seeds at each ensemble size and retain both cue conditions for every delay. A packet contains the partner onset and the optional cue for its score position. Masking removes only the cue. The fixed and symmetric forecasts are checked for exact equality within every cue pair. The 20000 ms arm exceeds the entire forecast horizon and controls for a cue flag leaking into the timing filter without any received event. We count delivered packets and changed forecast frames and summarize visible-minus-masked losses across seeds. For 1200 minus 120 ms, we compute the paired change in that cue effect and its standard error across complete performances.

::: {#prop:observer-only-reference .proposition title="Fallback with only the observer projection"}
If the normalized timing weights put all mass on the observer because no partner projection is available, the reference equals the observer projection. Every missing-partner forecast equals that projection at any phase-correction gain.
:::

By [@prop:observer-only-reference], changing role weights can affect the timing branch only after at least one partner projection is available. The fallback assigns the reference to a missing target, so phase correction multiplies a zero difference. In the no-delivery arm, no role cues can alter the categorical update either. The Lean module verifies the timing fallback using a finite point mass. The replay checks both kinds of loss and the observation boundary.

## Independent simulation protocol

The validation protocol separates the aims, data-generating mechanisms, estimands, methods and performance measures [@morris2019simulation]. A second implementation draws each world. Both policies receive the same admissible observations. A second evaluator reconstructs charges and recovery from the realized decisions. The experiment shares model assumptions and policy definitions with the earlier study.

Let $g_{ic}$ be the score gain for world $i$ in condition $c$, oriented so a benefit is positive. Each label is reused across the mechanism and stress conditions. The unit of uncertainty is the paired world. For $n=512$ we estimate the change in effect and its Monte Carlo variance by

$$
d_i = g_{i,S}-g_{i,M}, \qquad
\widehat{\Delta}=\frac{1}{n}\sum_{i=1}^{n}d_i, \qquad
\widehat{\mathrm{Var}}(\widehat{\Delta}) =
\frac{\sum_{i=1}^{n}(d_i-\widehat{\Delta})^2}{n(n-1)}.
$$ {#eq:m5e24285ad9e2}

This estimator retains within-label dependence. Differences between settings can combine several changes to the world law. Sensitivity checks using development labels isolate particular changes. Uncertainty about a real population or a misspecified simulator is outside this calculation.
