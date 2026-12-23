# Formal setting and notation {#sec:formal}

We index score pulses by integers $t=0,\ldots,T-1$ on the coarsest grid that contains all admissible cuts, and express durations in quarter notes. For a given work and mask, let $S=\{s_1<\cdots<s_K\}\subseteq\{1,\ldots,T-1\}$ be the admissible onset support after applying the registered meter, bar, two-bar, four-bar and eight-bar phase constraints. Hidden tempo and meter truth are not observed by any inference component; the only inputs are visible capped note lanes, the mask, and the score timing bracket.

::: {.axiom #ax:visible-cues title="Visible-cue sufficiency"}
All features, onset hazards, dwell-path priors, and model-selection scores are functions of visible note cues, the registered mask, and the fixed score timing bracket. Hidden tempo and meter truth, hidden note entries, and future lane content are never inputs to inference, calibration, or selection.
:::

## Onset hazards and exact compression

::: {.definition #def:telescoping title="Admissible support and flat telescoping hazard"}
Let $S=\{s_1<\cdots<s_K\}$ and let $k(t)=\lvert\{s\in S:s\ge t\}\rvert$ be the remaining support count at pulse $t$. The flat telescoping onset hazard from the initial state into the onset-entry state is
$$
h_t=
\begin{cases}
1/k(t), & t\in S,\\
0, & t\notin S,
\end{cases}
$$ {#eq:flat-hazard}
with initial-state self-loop probability $1-h_t$. Every non-initial scheduled dwell transition is deterministic between segment states, so the hazard is the only stochastic entry mechanism into the onset support.
:::

::: {.proposition #prop:uniform title="Flat telescoping hazards yield a uniform support prior"}
Under [@def:telescoping], the probability that the chain enters the onset state at support point $s_i$ is
$$
\Pr(T=s_i)=\frac{1}{K-i+1}\prod_{j=0}^{i-2}\left(1-\frac{1}{K-j}\right)
=\frac{1}{K}=\frac{1}{\lvert S\rvert}
$$ {#eq:uniform-onset}
for every $i=1,\ldots,K$. Entry is therefore uniform over the admissible support and does not add any publisher coordinate bit beyond $S$.
:::

**Proof.** Entry at $s_i$ requires survival through $s_1,\ldots,s_{i-1}$ and entry hazard $h_{s_i}=1/(K-i+1)$ at $s_i$. The product in [@eq:uniform-onset] telescopes because $1-1/(K-j)=(K-j-1)/(K-j)$; its numerator and denominator cancel to leave $1/K$. The implementation realizes the same hazard on paired parity states in `coupled_midi/flat_prior.py`, and the reference recursion verifies the uniform marginal on every study packet. $\square$

::: {.definition #def:run-length title="Run-length semi-Markov graph"}
Let $R$ ordered tempo rates $r_0,\ldots,r_{R-1}$ define $D=R-2$ ordered dwell intervals with positive pulse lengths $L_1,\ldots,L_D$. For each admissible onset $s\in S$, define offsets $o_0=0$ and $o_j=\sum_{i=1}^{j}L_i$ for $j=1,\ldots,D$, and one segment state $(s,j)$ for each $j=0,\ldots,D$. The segment $(s,j)$ is active from pulse $s+o_j$ until the scheduled cut at $s+o_{j+1}$ (or the final regime for $j=D$); transitions advance deterministically from $(s,j)$ to $(s,j+1)$ only at pulse $t=s+o_{j+1}$, and otherwise remain in the same segment state. The initial state enters $(s,0)$ at pulse $s$ with the telescoping hazard [@eq:flat-hazard].
:::

::: {.proposition #prop:state-count title="State count is independent of dwell pulse length"}
The run-length graph of [@def:run-length] has
$$
N_{\mathrm{run}}=1+\lvert S\rvert(R-1)
$$ {#eq:state-count}
states, independent of the dwell pulse lengths $L_1,\ldots,L_D$. For the single-dwell ordered sequence ($R=3$, $D=1$, length $L$) used in the long-dwell study, the expanded per-pulse flat graph has $N_{\mathrm{exp}}=2L+4$ states, so the compression ratio is $(2L+4)/(1+2\lvert S\rvert)$.
:::

**Proof.** The initial state contributes one state. For each of the $\lvert S\rvert$ admissible onsets, there is one segment state for each of the $D+1=R-1$ segments $(s,0),\ldots,(s,D)$; hence $N_{\mathrm{run}}=1+\lvert S\rvert(R-1)$. The single-dwell expanded graph uses two parity states per dwell pulse and four boundary states, giving $2L+4$; neither count depends on $L$ for the run-length graph. Substituting the long-dwell corpus values reproduces the reported counts 660 and 564 expanded states versus five run-length states. $\square$

::: {.proposition #prop:compression-equivalence title="Run-length marginalization preserves exact onset posteriors"}
Suppose that for every admissible onset $s$, expanded per-pulse dwell states map onto the segment states of [@def:run-length] by a deterministic path bijection, and that emissions are constant within each segment except possibly at scheduled cut frames where the attack factor depends only on the pulse index. Then summing path likelihoods over the expanded per-pulse states that map to each segment state $(s,j)$ yields the same complete-path likelihood and the same onset marginal posterior as the expanded graph.
:::

**Proof sketch.** Each expanded path from onset $s$ visits the segments in the same order and crosses each scheduled cut at the same pulse as the corresponding run-length path. Because the transition is deterministic inside a segment, the product of expanded emissions along a segment equals the single segment emission (or differs only by the same scheduled cut factors included in both graphs). Summing over the states that share a segment therefore multiplies each path likelihood by one, and normalization over complete paths is unchanged. Consequently the sum of posterior mass over paths with onset $s$ is identical in both graphs. Computational audits across seven prior works report a maximum absolute onset-posterior difference of 1.67e-16, and the property is asserted by the unit tests for the compressed graph. $\square$

## Multi-cut dwell paths and conditioning

::: {.definition #def:conditioned-prior title="Onset-conditioned feasible-path prior"}
Let $R\ge4$ ordered rates define $m=R-2$ intermediate stages, with candidate dwell sets $D_j$ (positive pulse counts) and proper branch weights $\pi_j(b)$ summing to one over $D_j$ for each stage $j=1,\ldots,m$. For onset $s\in S$ and bracket end $E$, a branch path $b=(b_1,\ldots,b_m)$ is feasible when
$$
s+\sum_{j=1}^{m} d_{j,b_j}\le E-1.
$$ {#eq:feasibility}
Define the per-onset normalizer $Z(s)=\sum_{b\ \mathrm{feasible}}\prod_{j=1}^{m}\pi_j(b_j)$ and the onset-conditioned prior
$$
\Pr(T=s,B=b)=\frac{1}{\lvert S\rvert}\frac{\prod_{j=1}^{m}\pi_j(b_j)}{Z(s)}
\,\mathbf{1}\!\left\{s+\sum_{j=1}^{m}d_{j,b_j}\le E-1\right\}
$$ {#eq:conditioned-prior}
for feasible pairs $(s,b)$, and zero otherwise. The onset marginal is uniform $1/\lvert S\rvert$ and the conditional branch distribution sums to one for every onset by construction.
:::

::: {.proposition #prop:path-dilution title="Path-count dilution under an unconditioned path-indexed prior"}
Suppose an unconditioned shared-prefix graph assigns every feasible complete path $(s,b)$ equal prior weight, or equivalently normalizes path weights globally rather than per onset, so that onset $s$ admits $F(s)$ feasible branch paths. Then the induced onset marginal is
$$
\Pr(T=s)=\frac{F(s)}{\sum_{s'\in S}F(s')}.
$$ {#eq:path-dilution}
Whenever an early alias $s_{\mathrm{alias}}$ admits more feasible paths than a late true onset $s_{\mathrm{true}}$, $F(s_{\mathrm{alias}})>F(s_{\mathrm{true}})$, the induced prior favors the alias by the ratio $F(s_{\mathrm{alias}})/F(s_{\mathrm{true}})$ even when onset-level emissions are equal.
:::

**Proof.** Summing equal path weights over the $F(s)$ feasible paths beginning at $s$ gives onset mass proportional to $F(s)$; dividing by the total number of feasible paths gives [@eq:path-dilution]. In [@def:conditioned-prior], by contrast, the factor $1/\lvert S\rvert$ is assigned before conditioning and $Z(s)$ normalizes within each onset, so summing [@eq:conditioned-prior] over feasible $b$ gives exactly $1/\lvert S\rvert$ for every $s$. $\square$

The distinction between [@eq:path-dilution] and [@eq:conditioned-prior] explains the multi-cut negative and its repair. In the preceding shared-prefix graph, early aliases combined with all dwell hypotheses while late true onsets near the bracket end fitted far fewer paths; flat arms consequently showed mean true-cut probabilities 0.123–0.301 and geometric arms near 0.000. Replacing the global path prior by [@eq:conditioned-prior] raised Chopin mean true-onset probability from 0.251–0.253 to 0.492 and Schumann to 0.508, while the seed-47 Chopin alias near-tie at 0.480 remained recorded.

## Calibrated visible features

::: {.definition #def:conditional-logit title="Regularized conditional-logit cue model"}
For a candidate set $C$ (admissible onsets or onset–exit pairs) and a standardized visible feature vector $z_c\in\mathbb{R}^F$ computed from masked note cues, let $\log b_c$ be the baseline log weight from the flat prior and attack factors, let $\beta\in\mathbb{R}^F$ be feature weights (with $\beta_f\ge0$ in the primary nonnegative policy), and let $c>0$ be a log-odds cap. The conditional probability of candidate $c$ given mask $M$ is
$$
p_\beta(c\mid M)=\frac{\exp\!\left(\log b_c+\operatorname{clip}(\beta^{\top}z_c,-c,c)\right)}
{\sum_{c'\in C}\exp\!\left(\log b_{c'}+\operatorname{clip}(\beta^{\top}z_{c'},-c,c)\right)},
$$ {#eq:condlogit}
and weights minimize the L2-regularized objective
$$
\widehat{\beta}=\arg\min_{\beta\ge0}
\left\{-\frac{1}{N}\sum_{i=1}^{N}\log p_\beta(c_i^{*}\mid M_i)
+\frac{\lambda}{2}\lVert\beta\rVert_2^2\right\}.
$$ {#eq:condlogit-objective}
The primary onset policy performs nested leave-one-work-out selection over candidate single features inside each training fold, maximizing inner exact count and then mean true-onset probability; the selected feature is refitted by [@eq:condlogit-objective] on training masks only.
:::

::: {.proposition #prop:zero-nesting title="Zero prospective weights recover the nested baseline"}
Setting $\beta_f=0$ for every prospective multi-scale feature $f\in\{\mathrm{act4},\mathrm{atk8},\mathrm{atk16},\mathrm{pc8},\mathrm{pc16},\mathrm{rest4}\}$ makes every context factor $\exp(\operatorname{clip}(0,-c,c))=1$, so [@eq:condlogit] reduces exactly to the baseline flat-onset or calibrated-dwell posterior. A sparse single-feature fit is the restriction of [@eq:condlogit-objective] to one nonzero coordinate.
:::

**Proof.** With all prospective coordinates zero, the clipped linear term is zero and $\exp(0)=1$, leaving the baseline softmax weights $b_c/\sum_{c'}b_{c'}$; setting all but one coordinate to zero yields the corresponding single-feature restriction. Unit tests verify that zero-weight extended arms reproduce the original calibrated-dwell packet exactly. $\square$

## Frozen evidence and meter-proof certificates

::: {.definition #def:frozen-receipt title="Frozen protocol and audit receipt"}
A study receipt is frozen when (i) SHA-256 digests of source code, GNN model, protocol, and regression inputs are recorded before execution; (ii) an independent truth-poisoned packet in which hidden tempo and meter truth are replaced by `None` reproduces the packet bit-identically; (iii) every native RxInfer posterior agrees with an independent Python forward–backward recursion within tolerance `1e-6`; and (iv) outputs are byte-identical across Python 3.14 and 3.15, including rendered waveform and MIDI bytes where present.
:::

::: {.definition #def:meter-proof title="Meter-change-aware LilyPond clock proof"}
A clock proof for a Mutopia edition is a certificate containing the locked LilyPond source SHA-256, literal source line numbers and tokens, parsed playback segments with rational quarter-note durations, a declared meter timeline with bar checks validated against each meter segment, the computed tempo-event sequence in score quarters and beats per minute, and the corresponding publisher MIDI `set_tempo` clock. A proof is registered only when every source, meter, duration, and tempo check passes; otherwise the entry remains explicitly `still_unsupported_no_registered_proof` with a concrete blocker.
:::

::: {.proposition #prop:proof-soundness title="Source-bound proof soundness"}
If a clock-proof certificate passes its source SHA-256 and literal-line checks, every declared meter segment sums to whole bars of its declared meter length, and its computed tempo-event sequence equals the publisher MIDI `set_tempo` sequence at every tempo change, then on the registered score span the source-derived clock and the publisher MIDI clock agree at every change. Failure of any check blocks registration.
:::

**Proof sketch.** The SHA-256 check binds the parsed text to the registered edition; literal line checks ensure the documented tokens are present at the recorded locations. Rational duration summation computes score positions independently of playback speed, and meter bar checks verify that the linear voice is consistent with the declared meter segments. Tempo events read from the verified score span are then compared tuple-by-tuple with the publisher MIDI tempo events; equality at every change establishes clock agreement on the registered span, and any failed precondition invalidates the certificate. $\square$

::: {.definition #def:grace-certificate title="Grace-aware clock certificate"}
A grace-aware clock certificate extends [@def:meter-proof] by recording when an active tempo directive immediately precedes a grace note with no intervening note event. Let $p_{\mathrm{main}}$ be the notated main-beat position in quarters, let $g$ be the grace note's actual notated duration under the enclosing tuplet scaling, and let $\lambda$ be LilyPond's MIDI grace-length factor. The certificate records $p_{\mathrm{grace}}$, $g$, $\lambda$, the source lines proving adjacency, and the publisher MIDI event matched at $p_{\mathrm{grace}}$; all other tempo events use direct notated positions.
:::

::: {.proposition #prop:grace-offset title="Performed position of a grace-attached tempo event"}
Under [@def:grace-certificate] and LilyPond's documented MIDI grace rule $\lambda=1/4$, the performed tempo position is
$$
p_{\mathrm{grace}}=p_{\mathrm{main}}-\lambda g,
$$ {#eq:grace-offset}
with $g=1/3$ quarter for a carried eighth note under a 2/3 tuplet, so $p_{\mathrm{grace}}=806/3-1/12=3223/12$ quarters for the Chopin Op. 25/2 event. A certificate is compatible with the publisher clock when the event position and rate lie within the declared cross-check tolerance.
:::

**Proof sketch.** LilyPond grace notes occupy no logical score time but are rendered in MIDI with length $\lambda$ times their notated duration. Because the tempo directive precedes the grace note with no intervening note, its performed onset is shifted earlier by exactly $\lambda g$ from the following main beat; substituting the registered rational durations gives the claimed position and reduces agreement to the existing tolerance check. $\square$

::: {.definition #def:extension-layer title="Additive proof-extension layer"}
An additive proof-extension layer $L_k$ is a hash-pinned registry and verifier that leaves every prior registry and proof engine byte-identical, partitions new entries by explicit proof status, and records which prior diagnostic probes (if any) are superseded. The combined verified set is the union of parent and layer-verified entries; diagnostic probes are never counted as proofs unless re-registered as verified entries in a later layer.
:::

::: {.proposition #prop:split-witness title="Split-witness soundness for constant-meter clocks"}
Suppose a certificate supplies (i) score/bar witness voices that validate the declared constant meter over whole bars, and (ii) a tempo-control witness voice whose parsed directive positions, together with any declared initial tempo, match the publisher MIDI tempo sequence at every change within tolerance. Then the source-bound clock is certified on the declared score span even when the tempo-control witness is not itself bar-aligned, provided the witness is explicitly labelled as a control voice and its events lie within the score span.
:::

**Proof sketch.** The score/bar witnesses establish the meter timeline and total score span independently of the control voice. The control witness is used only to locate tempo directives; exact cross-checking against the publisher MIDI sequence establishes clock agreement at every change on that span, and any missing or out-of-span event invalidates the certificate. $\square$

::: {.proposition #prop:extension-union title="Monotonic count accounting across additive layers"}
If layers $L_1,\ldots,L_m$ each preserve their parent registry hashes and report disjoint verified work identifiers, then screening verification counts add by layer, blocked counts are the screening total minus verified screening entries, and no prior verified entry can be lost by adding a layer.
:::

**Proof.** Each layer verifies its parent hash and evaluates its own entries against locked sources; by disjointness the verified identifier sets are pairwise disjoint, so cardinalities add. A previously verified entry belongs to the parent set and remains verified because the parent registry is immutable, and blocked count is the complement in the fixed screening roster. $\square$

::: {.remark #rem:scope title="Scope of formal versus computational claims"}
The numbered propositions state structural properties of the implemented transition geometries or deterministic reductions. Numerical bounds such as the compression difference 1.67e-16 and native audit maximum 1.44e-15 are empirical floating-point results attached to frozen receipts, not universal guarantees for arbitrary precision or other implementations.
:::
