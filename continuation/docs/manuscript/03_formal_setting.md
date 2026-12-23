# Formal setting and notation {#sec:formal}

We index score pulses by integers $t=0,\ldots,T-1$ on the coarsest grid that contains all admissible cuts, and express durations in quarter notes. For a given work and mask, let $S=\{s_1<\cdots<s_K\}\subseteq\{1,\ldots,T-1\}$ be the admissible onset support after applying the registered meter, bar, two-bar, four-bar and eight-bar phase constraints. Hidden tempo and meter truth are not observed by any inference component; the only inputs are visible capped note lanes, the mask, and the score timing bracket. Every number appearing in the empirical summaries is either a typed fact extracted from the frozen JSON evidence or an explicit entry of the claim ledger, as formalised in [@def:evidence-registry].

::: {.axiom #ax:visible-cues title="Visible-cue sufficiency"}
All features, onset hazards, dwell-path priors, and model-selection scores are functions of visible note cues, the registered mask, and the fixed score timing bracket. Hidden tempo and meter truth, hidden note entries, and future lane content are never inputs to inference, calibration, or selection.
:::

## Onset hazards, exact compression, and the visible-cue axiom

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

The telescoping identity that drives the uniform prior is worth isolating because it reappears in the closed-form dilution divergence below.

::: {.lemma #lem:telescoping title="Telescoping survival identity"}
For integers $1\le i\le K$,
$$
\prod_{j=0}^{i-2}\left(1-\frac{1}{K-j}\right)=\frac{K-i+1}{K}.
$$ {#eq:telescoping-identity}
:::

**Proof.** Each factor equals $(K-j-1)/(K-j)$; canceling numerators against denominators across consecutive factors leaves $(K-i+1)/K$. $\square$

::: {.proposition #prop:uniform title="Flat telescoping hazards yield a uniform support prior"}
Under [@def:telescoping], the probability that the chain enters the onset state at support point $s_i$ is
$$
\Pr(T=s_i)=\frac{1}{K-i+1}\prod_{j=0}^{i-2}\left(1-\frac{1}{K-j}\right)
=\frac{1}{K}=\frac{1}{\lvert S\rvert}
$$ {#eq:uniform-onset}
for every $i=1,\ldots,K$. Entry is therefore uniform over the admissible support and does not add any publisher coordinate bit beyond $S$.
:::

**Proof.** Entry at $s_i$ requires survival through $s_1,\ldots,s_{i-1}$ and entry hazard $h_{s_i}=1/(K-i+1)$ at $s_i$. Substituting [@lem:telescoping] into the product in [@eq:uniform-onset] leaves $1/(K-i+1)\cdot(K-i+1)/K=1/K$. The implementation realizes the same hazard on paired parity states in `coupled_midi/flat_prior.py`, and the reference recursion verifies the uniform marginal on every study packet. $\square$

::: {.definition #def:run-length title="Run-length semi-Markov graph"}
Let $R$ ordered tempo rates $r_0,\ldots,r_{R-1}$ define $D=R-2$ ordered dwell intervals with positive pulse lengths $L_1,\ldots,L_D$. For each admissible onset $s\in S$, define offsets $o_0=0$ and $o_j=\sum_{i=1}^{j}L_i$ for $j=1,\ldots,D$, and one segment state $(s,j)$ for each $j=0,\ldots,D$. The segment $(s,j)$ is active from pulse $s+o_j$ until the scheduled cut at $s+o_{j+1}$ (or the final regime for $j=D$); transitions advance deterministically from $(s,j)$ to $(s,j+1)$ only at pulse $t=s+o_{j+1}$, and otherwise remain in the same segment state. The initial state enters $(s,0)$ at pulse $s$ with the telescoping hazard [@eq:flat-hazard].
:::

::: {.proposition #prop:state-count title="State count is independent of dwell pulse length"}
The run-length graph of [@def:run-length] has
$$
N_{\mathrm{run}}=1+\lvert S\rvert(R-1)
$$ {#eq:state-count}
states, independent of the dwell pulse lengths $L_1,\ldots,L_D$. For the single-dwell ordered sequence ($R=3$, $D=1$, length $L$) used in the long-dwell study, the expanded per-pulse flat graph has $N_{\mathrm{exp}}=2L+4$ states, so the compression ratio is
$$
\rho(L)=\frac{N_{\mathrm{exp}}}{N_{\mathrm{run}}}=\frac{2L+4}{1+2\lvert S\rvert}.
$$ {#eq:compression-ratio}
:::

**Proof.** The initial state contributes one state. For each of the $\lvert S\rvert$ admissible onsets, there is one segment state for each of the $D+1=R-1$ segments $(s,0),\ldots,(s,D)$; hence $N_{\mathrm{run}}=1+\lvert S\rvert(R-1)$. The single-dwell expanded graph uses two parity states per dwell pulse and four boundary states, giving $2L+4$; neither count depends on $L$ for the run-length graph. Substituting the long-dwell corpus values reproduces the reported counts 660 and 564 expanded states versus five run-length states. $\square$

::: {.corollary #cor:compression-regime title="Compression threshold and linear growth"}
For the single-dwell sequence of [@prop:state-count] with support size $K=\lvert S\rvert$ and integer dwell length $L\ge1$, the run-length graph has strictly fewer states than the expanded graph exactly when $L\ge\max(1,K-1)$. For fixed $K$, the ratio $\rho(L)$ of [@eq:compression-ratio] is affine and strictly increasing in $L$.
:::

**Proof.** By [@eq:state-count], $N_{\mathrm{run}}<N_{\mathrm{exp}}$ is equivalent to $1+2K<2L+4$, or $L>K-3/2$. For integer $L\ge1$ this is $L\ge\max(1,K-1)$. The derivative of $\rho(L)$ with respect to $L$ is $2/(1+2K)>0$, and $\rho$ is affine. $\square$

::: {.proposition #prop:compression-equivalence title="Run-length marginalization preserves exact onset posteriors"}
Suppose that for every admissible onset $s$, the map from expanded per-pulse paths starting at $s$ to segment paths of [@def:run-length] is a weight-preserving bijection: each expanded path visits the segment states in the same order as its image, matched paths carry equal prior probability, and every emission factor depends only on the pulse index and the segment state, including any scheduled cut-frame attack factor. Then summing path likelihoods over the expanded paths that map to each segment path yields the same complete-path likelihoods, the same normalizing constant and the same onset marginal posterior as the expanded graph.
:::

**Proof.** Fix an onset $s$ and a visible observation sequence. By the bijection hypothesis, for each segment path $\sigma$ beginning at onset $s$ there is exactly one expanded path $z(\sigma)$ with the same prior probability and the same product of emission factors. Hence the unnormalized posterior weight of $\sigma$ in the compressed graph equals $\sum_{z:\,\pi(z)=\sigma} p(z,y)$ in the expanded graph, term by term. Summing over all paths with onset $s$ gives identical onset likelihoods; dividing by the common sum over $s\in S$ gives identical onset marginals. Computational audits across seven prior works report a maximum absolute onset-posterior difference of 1.67e-16, and the property is asserted by the unit tests for the compressed graph. $\square$

## Multi-cut dwell paths, feasibility, and dilution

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

The next lemma makes explicit a monotonicity that is implicit in [@eq:feasibility]: moving an onset later can only shrink its feasible completion set.

::: {.lemma #lem:feasibility-monotone title="Feasibility sets are nested in the onset"}
Let $s<t$ be support points in $S$, and let $B_{\mathrm{feas}}(s)$ and $B_{\mathrm{feas}}(t)$ be the branch paths satisfying [@eq:feasibility] at onsets $s$ and $t$ respectively. Then
$$
B_{\mathrm{feas}}(t)\subseteq B_{\mathrm{feas}}(s),\qquad F(t)\le F(s),\qquad Z(t)\le Z(s)
$$ {#eq:feasible-inclusion}
for nonnegative branch weights, with strict inequality in $Z$ whenever some positive-weight path is feasible at $s$ but not at $t$.
:::

**Proof.** If $b\in B_{\mathrm{feas}}(t)$ then $t+\sum_j d_{j,b_j}\le E-1$. Since $s<t$, also $s+\sum_j d_{j,b_j}<t+\sum_j d_{j,b_j}\le E-1$, so $b\in B_{\mathrm{feas}}(s)$. Counting the finite set $B_{\mathrm{feas}}$ gives $F(t)\le F(s)$, and summing nonnegative weights over the nested sets gives $Z(t)\le Z(s)$; a positive-weight path in $B_{\mathrm{feas}}(s)\setminus B_{\mathrm{feas}}(t)$ adds strictly to $Z(s)$. $\square$

::: {.proposition #prop:path-dilution title="Path-count dilution under an unconditioned path-indexed prior"}
Suppose an unconditioned shared-prefix graph assigns every feasible complete path $(s,b)$ equal prior weight, or equivalently normalizes path weights globally rather than per onset, so that onset $s$ admits $F(s)$ feasible branch paths. Then the induced onset marginal is
$$
\Pr(T=s)=\frac{F(s)}{\sum_{s'\in S}F(s')}.
$$ {#eq:path-dilution}
Whenever an early alias $s_{\mathrm{alias}}$ precedes a late true onset $s_{\mathrm{true}}$ and $F(s_{\mathrm{alias}})>F(s_{\mathrm{true}})$, the induced prior favors the alias by the ratio $F(s_{\mathrm{alias}})/F(s_{\mathrm{true}})$ even when onset-level emissions are equal. By [@lem:feasibility-monotone], strict favoritism arises automatically whenever the late onset loses at least one positive-weight feasible path to the bracket boundary.
:::

**Proof.** Summing equal path weights over the $F(s)$ feasible paths beginning at $s$ gives onset mass proportional to $F(s)$; dividing by the total number of feasible paths gives [@eq:path-dilution]. In [@def:conditioned-prior], by contrast, the factor $1/\lvert S\rvert$ is assigned before conditioning and $Z(s)$ normalizes within each onset, so summing [@eq:conditioned-prior] over feasible $b$ gives exactly $1/\lvert S\rvert$ for every $s$. The ratio statement and its automatic occurrence follow from [@lem:feasibility-monotone]. $\square$

::: {.corollary #cor:dilution-kl title="Divergence from uniform measures path-count dilution"}
Assume $F(s)>0$ for every $s\in S$, let $K=\lvert S\rvert$, and let $A(F)=\frac{1}{K}\sum_{s\in S}F(s)$ and $G(F)=\left(\prod_{s\in S}F(s)\right)^{1/K}$ be the arithmetic and geometric means of the feasible-path counts. Then the Kullback–Leibler divergence of the unconditioned onset marginal $p_F$ from the uniform prior is
$$
D_{\mathrm{KL}}(\mathrm{Unif}_K\,\|\,p_F)
=\sum_{s\in S}\frac{1}{K}\log\frac{1/K}{F(s)/\sum_{s'}F(s')}
=\log\frac{A(F)}{G(F)}\ge 0,
$$ {#eq:dilution-kl}
with equality if and only if $F$ is constant on $S$.
:::

**Proof.** Substituting $p_F(s)=F(s)/\sum_{s'}F(s')$ and $\sum_{s'}F(s')=KA(F)$ gives $\frac{1}{K}\sum_s\log(A(F)/F(s))=\log A(F)-\frac{1}{K}\sum_s\log F(s)=\log(A(F)/G(F))$. The arithmetic–geometric mean inequality gives nonnegativity with equality if and only if all $F(s)$ coincide [@cover2006]. $\square$

::: {.example #ex:dilution-mini title="Two-onset dilution"}
If $S=\{s_1,s_2\}$ with $F(s_1)=2$ and $F(s_2)=1$, the unconditioned path-indexed prior of [@prop:path-dilution] assigns onset probabilities $2/3$ and $1/3$, whereas the feasibility-conditioned prior of [@def:conditioned-prior] assigns $1/2$ to each onset. The $2:1$ ratio is pure path-count bias, independent of visible evidence.
:::

::: {.remark #rem:conditioning-scope title="What feasibility conditioning changes"}
Feasibility conditioning changes only how path prior mass is allocated across completing branches within each onset; it leaves the onset marginal uniform at $1/\lvert S\rvert$ and does not add visible evidence. Likelihood ratios from visible cues can therefore still favor an early alias, as the preserved seed-47 near-tie in the results shows.
:::

The distinction between [@eq:path-dilution] and [@eq:conditioned-prior] explains the multi-cut negative and its repair. In the preceding shared-prefix graph, early aliases combined with all dwell hypotheses while late true onsets near the bracket end fitted far fewer paths; flat arms consequently showed mean true-cut probabilities 0.123–0.301 and geometric arms near 0.000. Replacing the global path prior by [@eq:conditioned-prior] raised Chopin mean true-onset probability from 0.251–0.253 to 0.492 and Schumann to 0.508, while the seed-47 Chopin alias near-tie at 0.480 remained recorded. [@fig:hazardgeometry] visualizes the hazard, geometric-collapse and conditioning contrasts.

![Hazard geometry, geometric survival bias, and feasibility conditioning. **A:** Entry mass over an admissible support under a flat telescoping hazard (uniform $1/\lvert S\rvert$) versus a constant geometric hazard, which decays toward the right edge. **B:** Frozen long-dwell study means on a logarithmic scale: flat compressed onset probability 0.498 for both Grieg Op. 65/6 and Naujalis Op. 7 versus geometric compressed probabilities 0.0079 and 0.0001. **C:** Frozen multi-cut means before and after feasibility conditioning for Chopin Op. 28/4 and Schumann Op. 48/5; bars show mean true-onset posterior over three seeds and horizontal marks show mean posterior mass on true cuts.](figures/hazard-dilution-geometry.png){#fig:hazardgeometry width=100% fig-alt="Three-panel figure. Panel A shows a uniform bar of entry mass across six support points for the flat telescoping hazard and a decaying curve for the geometric hazard. Panel B shows log-scale bars of true-onset posterior: flat compressed 0.498 versus geometric compressed 0.0079 for Grieg Op. 65/6 and 0.498 versus 0.0001 for Naujalis Op. 7. Panel C shows grouped bars for old path prior and conditioned flat prior on Chopin Op. 28/4 (0.253 to 0.492) and Schumann Op. 48/5 (0.499 to 0.508), with true-cut posterior markers."}

## Calibrated visible features and bounded evidence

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

::: {.proposition #prop:odds-cap title="Clipping bounds the calibration odds shift"}
For any candidate pair $c,c'\in C$ and any weight vector $\beta\in\mathbb{R}^F$, the conditional-logit model of [@def:conditional-logit] satisfies
$$
e^{-2c}\le
\frac{p_\beta(c\mid M)\,/\,p_\beta(c'\mid M)}{b_c\,/\,b_{c'}}
\le e^{2c}.
$$ {#eq:odds-bound}
:::

**Proof.** Dividing [@eq:condlogit] for $c$ by the same expression for $c'$ gives $(b_c/b_{c'})\exp(\operatorname{clip}(\beta^{\top}z_c,-c,c)-\operatorname{clip}(\beta^{\top}z_{c'},-c,c))$. Each clipped term lies in $[-c,c]$, so their difference lies in $[-2c,2c]$ and its exponential in $[e^{-2c},e^{2c}]$. $\square$

## Decision rules for cut posteriors

A posterior over complete paths induces a distribution over cut configurations, and different quadratic or point estimators of that posterior need not agree. The following formalisation explains why the study reports path-MAP, marginal-median and exact-cut recovery separately.

::: {.definition #def:decoders title="Cut-event indicators, path-MAP, and marginal-median decoders"}
Let $\mathcal{E}$ be a finite family of binary cut events (for example, for each ordered cut index and grid threshold, the event that the cut lies at or before that threshold), and let $X\in\{0,1\}^{\mathcal{E}}$ collect their indicators. A complete hypothesis $\xi$ induces an indicator vector $X(\xi)$ and has posterior probability $p(\xi\mid M)$; let $p(x\mid M)=\sum_{\xi:\,X(\xi)=x}p(\xi\mid M)$ be the induced posterior on indicator vectors, and write $p_e=\Pr(X_e=1\mid M)$ for the marginal of event $e$. The path-MAP decoder returns a posterior-mode hypothesis $\xi^{\mathrm{MAP}}\in\arg\max_\xi p(\xi\mid M)$ together with its configuration $X(\xi^{\mathrm{MAP}})$; the marginal-median decoder returns $x^{\mathrm{MM}}_e=1$ if $p_e>1/2$, $0$ if $p_e<1/2$, and any tie choice when $p_e=1/2$.
:::

::: {.proposition #prop:hamming-optimal title="Marginal-median decoding minimizes expected Hamming cut loss"}
For the cut-event posterior of [@def:decoders] and any deterministic configuration $x\in\{0,1\}^{\mathcal{E}}$, the expected Hamming loss $L_{\mathrm{H}}(x,X)=\sum_{e\in\mathcal{E}}\lvert x_e-X_e\rvert$ is
$$
\mathbb{E}[L_{\mathrm{H}}(x,X)\mid M]
=\sum_{e\in\mathcal{E}}\left[x_e(1-p_e)+(1-x_e)p_e\right]
=\sum_{e\in\mathcal{E}}p_e+\sum_{e\in\mathcal{E}}x_e(1-2p_e).
$$ {#eq:hamming-risk}
The marginal-median decoder of [@def:decoders] minimizes this expected loss coordinate by coordinate, with minimum value $\sum_e\min(p_e,1-p_e)$. Path-MAP maximizes the joint posterior mass $p(\xi\mid M)$ over complete hypotheses instead and therefore need not minimize expected Hamming loss; the two decoders can select different configurations.
:::

**Proof.** Linearity of expectation gives the first two equalities in [@eq:hamming-risk]. Each term depends on a single coordinate $x_e$: setting $x_e=1$ contributes $1-p_e$ and setting $x_e=0$ contributes $p_e$, so the minimum is attained at $x_e=1$ when $p_e>1/2$, at $x_e=0$ when $p_e<1/2$, and ties are immaterial; summing gives $\sum_e\min(p_e,1-p_e)$. Path-MAP optimizes the joint objective $\max_\xi p(\xi\mid M)$, which is not separable across cut events and has no reason to agree with the coordinate-wise optimum; [@ex:decoder-gap] exhibits a disagreement in which both a hypothesis-level mode and its induced indicator configuration differ from the marginal-median vector. $\square$

::: {.example #ex:decoder-gap title="Path-MAP and marginal-median decoders can disagree"}
Let three binary cut events have positive posterior mass only on configurations $100$, $011$, and $111$, with weights proportional to $4$, $3$, and $2$. The probabilities are $4/9$, $3/9$, and $2/9$; the coordinate marginals are $6/9$ (for the first coordinate, from $100$ and $111$) and $5/9$ (for each of the second and third, from $011$ and $111$). Every marginal exceeds $1/2$, so the marginal-median decoder returns $111$ with posterior mass $2/9$, whereas the path-MAP decoder returns $100$ with posterior mass $4/9$. The two decoders therefore disagree, and each is optimal for its own loss.
:::

## Frozen evidence, truth-poisoning invariance, and the claim ledger

::: {.definition #def:frozen-receipt title="Frozen protocol and audit receipt"}
A study receipt is frozen when (i) SHA-256 digests of source code, GNN model, protocol, and regression inputs are recorded before execution; (ii) an independent truth-poisoned packet in which hidden tempo and meter truth are replaced by `None` reproduces the packet bit-identically; (iii) every native RxInfer posterior agrees with an independent Python forward–backward recursion within tolerance `1e-6`; and (iv) outputs are byte-identical across Python 3.14 and 3.15, including rendered waveform and MIDI bytes where present.
:::

::: {.proposition #prop:truth-poisoning title="Truth-poisoning invariance under visible-cue sufficiency"}
Suppose an inference study constructs each native packet through a function $I(M,B,P)$ of the mask $M$, the score timing bracket $B$, and frozen protocol constants $P$ alone, and let $H$ denote hidden tempo and meter truth. Replacing every field of $H$ by `None` leaves the transition matrices, emission rows and every posterior marginal of [@ax:visible-cues] unchanged. Consequently, if the truth-poisoned packet reconstruction is bit-identical to the original packet, the implementation's packet constructor does not depend on the poisoned truth fields.
:::

**Proof.** Under [@ax:visible-cues], the constructor $I$ does not take $H$ as an argument. Substituting `None` for every field of $H$ therefore leaves every transition matrix $A_t$ and emission row $\ell_t$ identical term by term, and exact message passing on identical factors returns identical posterior distributions. Bit-identity of reconstructed packet bytes for the two inputs is the direct observational consequence at the packet boundary. $\square$

::: {.remark #rem:poisoning-scope title="What truth poisoning does and does not certify"}
A bit-identical truth-poisoned packet certifies non-dependence of the audited packet constructor on the poisoned hidden-truth fields; it is not a proof that no downstream analysis script reads hidden truth. The full audit chain therefore pairs truth poisoning with frozen source hashes, isolated external comparators, and independent forward–backward recomputation.
:::

::: {.definition #def:evidence-registry title="Evidence registry and claim ledger"}
An evidence registry maps every numeric token in manuscript prose, tables, captions, and figure alternative text to either (i) a typed fact extracted from a frozen artifact under `data/evidence/` or project configuration, or (ii) an explicit claim-ledger entry whose declared artifact path exists inside the project and whose value or bounded rounded variant matches the token. Validation passes only when every token resolves, every declared source path exists, and no strict-zone token is unresolved.
:::

## Meter-proof certificates and additive proof layers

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

::: {.example #ex:grace-op25 title="Worked grace-aware event for Chopin Op. 25/2"}
The carried eighth-note grace has actual duration $g=(1/2)(2/3)=1/3$ quarter after the 2/3 tuplet ratio; its MIDI grace length is $\lambda g=(1/4)(1/3)=1/12$ quarter. From main beat $p_{\mathrm{main}}=806/3$ quarters, [@eq:grace-offset] gives $p_{\mathrm{grace}}=3223/12$ quarters; the publisher MIDI event at $268.578125$ quarters differs by $0.005208$ quarter, inside the $0.06$-quarter tolerance.
:::

::: {.definition #def:extension-layer title="Additive proof-extension layer"}
An additive proof-extension layer $L_k$ is a hash-pinned registry and verifier that leaves every prior registry and proof engine byte-identical, partitions new entries by explicit proof status, and records which prior diagnostic probes (if any) are superseded. The combined verified set is the union of parent and layer-verified entries; diagnostic probes are never counted as proofs unless re-registered as verified entries in a later layer.
:::

::: {.proposition #prop:split-witness title="Split-witness soundness for constant-meter clocks"}
Suppose a certificate supplies (i) score/bar witness voices that validate the declared constant meter over whole bars, and (ii) a tempo-control witness voice whose parsed directive positions, together with any declared initial tempo, match the publisher MIDI tempo sequence at every change within tolerance. Then the source-bound clock is certified on the declared score span even when the tempo-control witness is not itself bar-aligned, provided the witness is explicitly labelled as a control voice and its events lie within the score span.
:::

**Proof sketch.** The score/bar witnesses establish the meter timeline and total score span independently of the control voice. The control witness is used only to locate tempo directives; exact cross-checking against the publisher MIDI sequence establishes clock agreement at every change on that span, and any missing or out-of-span event invalidates the certificate. $\square$

::: {.example #ex:split-op10 title="Worked split-witness account for Chopin Op. 10/5"}
Both editions have score witnesses $166+4=170$ quarters ($85$ bars of 2/4) and a tempo-control witness with $40$ visibility-preserving directives plus an initial $116$ BPM MIDI-block directive. Matching all $41$ publisher MIDI events establishes clock soundness under [@prop:split-witness] while the control voice remains explicitly non-bar-aligned.
:::

::: {.proposition #prop:extension-union title="Monotonic count accounting across additive layers"}
If layers $L_1,\ldots,L_m$ each preserve their parent registry hashes and report disjoint verified work identifiers, then screening verification counts add by layer, blocked counts are the screening total minus verified screening entries, and no prior verified entry can be lost by adding a layer.
:::

**Proof.** Each layer verifies its parent hash and evaluates its own entries against locked sources; by disjointness the verified identifier sets are pairwise disjoint, so cardinalities add. A previously verified entry belongs to the parent set and remains verified because the parent registry is immutable, and blocked count is the complement in the fixed screening roster. $\square$

::: {.theorem #thm:layered-soundness title="Soundness and monotonic accounting of layered proof extensions"}
Suppose layers $L_1,\ldots,L_m$ preserve every parent registry and engine hash; every verified entry in each layer satisfies either direct source-bound soundness [@prop:proof-soundness] or split-witness soundness [@prop:split-witness]; and the verified work identifiers are disjoint across layers. If layer $k$ verifies $V^{\mathrm{scr}}_k$ screening entries and $V^{\mathrm{trk}}_k$ tracked additional entries, then the union of layer-verified entries is sound on its declared spans, the combined screening count is
$$
V_{\mathrm{screen}}=\sum_{k=1}^{m} V^{\mathrm{scr}}_k,\qquad
V_{\mathrm{tracked}}=\sum_{k=1}^{m} V^{\mathrm{trk}}_k,
$$ {#eq:layer-counts}
and the blocked screening count is the nonnegative complement $B_{\mathrm{screen}}=12-V_{\mathrm{screen}}$ in the fixed screening roster.
:::

**Proof.** Each layer's verified entries are sound on their spans by the corresponding local soundness proposition; disjointness of work identifiers makes the union cardinality additive, giving [@eq:layer-counts] separately for the screening and tracked partitions. Immutability of parent registries prevents retraction of prior verified entries, so the blocked set is the fixed screening roster minus the union of verified screening entries and [@prop:extension-union] applies. Any parent-hash change or overlapping conflicting identifier fails the registry check. $\square$

::: {.corollary #cor:grace-tolerance title="Tolerance acceptance of a grace-aware clock certificate"}
If a grace-aware certificate satisfies [@def:grace-certificate] with performed position $p_{\mathrm{grace}}$ satisfying $\lvert p_{\mathrm{grace}}-p_{\mathrm{MIDI}}\rvert\le\varepsilon$ and rate difference at most $\eta$, and all direct events satisfy the same bounds, then the source-bound clock is accepted under the declared tolerances $\varepsilon$ and $\eta$.
:::

**Proof.** By [@prop:grace-offset], the performed position is the only non-direct event; applying the declared position and rate bounds to it and to every direct event verifies every change of the publisher MIDI sequence, so [@prop:proof-soundness] accepts the certificate. $\square$

| Formal result | Statement | Mechanized or empirical witness |
|---------------|-----------|--------------------------------|
| [@ax:visible-cues; @prop:truth-poisoning; @rem:poisoning-scope] | Visible cues suffice for packet construction; truth poisoning leaves packets invariant under the visibility interface | Truth-poisoned packet reconstructions and frozen source hashes |
| [@def:telescoping; @lem:telescoping; @prop:uniform] | Flat telescoping hazards induce a uniform support prior | Unit tests and flat-prior study receipts |
| [@def:run-length; @prop:state-count; @cor:compression-regime; @prop:compression-equivalence] | Run-length compression preserves onset posteriors with state count independent of dwell length | Long-dwell 660/564-to-5 state audit and equivalence receipts |
| [@def:conditioned-prior; @lem:feasibility-monotone; @prop:path-dilution; @cor:dilution-kl; @ex:dilution-mini] | Feasibility sets are nested and feasibility normalization removes shared-prefix path dilution | Multi-cut and onset-conditioned study comparisons |
| [@def:conditional-logit; @prop:zero-nesting; @prop:odds-cap] | Regularized conditional logits nest the baseline and clip log-odds shifts by the declared cap | Extended exit/onset nesting tests and ablation receipts |
| [@def:decoders; @prop:hamming-optimal; @ex:decoder-gap] | Marginal-median decoding minimizes expected Hamming cut loss while path-MAP optimizes joint posterior mass | Reported decoder disagreement across conditioned and exit studies |
| [@def:meter-proof; @prop:proof-soundness; @def:grace-certificate; @prop:grace-offset; @prop:split-witness; @ex:grace-op25; @ex:split-op10] | Source-bound, grace-aware, and split-witness clock certificates agree with publisher MIDI | Proof registries, MIDI cross-checks, and protocol digests |
| [@def:extension-layer; @prop:extension-union; @thm:layered-soundness; @cor:grace-tolerance] | Additive layers preserve prior proofs and add sound verified entries | Extension I-III registries, tests, and preflights |
| [@def:frozen-receipt; @def:evidence-registry] | Frozen receipts and registry-backed numeric claims ensure traceability | Evidence registry and release-package validation |

: Map from formal results to their computational or empirical witnesses. All formal blocks are auto-numbered by label; citations resolve to the same frozen source or artifact families. {#tbl:formal-map}

::: {.remark #rem:scope title="Scope of formal versus computational claims"}
The numbered statements are structural properties of the implemented transition geometries, deterministic reductions, or declared decision rules; they are not claims about human musical perception. Numerical bounds such as the compression difference 1.67e-16 and native audit maximum 1.44e-15 are empirical floating-point results attached to frozen receipts, not universal guarantees for arbitrary precision or other implementations.
:::

![Formal architecture and witness map of the continuation manuscript. Auto-numbered axioms, definitions, lemmas, propositions, corollaries, theorem, examples, remarks and equations are grouped by logical layer and linked to the frozen computational witnesses that test or exercise them. Counts are computed from the manuscript source and frozen evidence when the figure is regenerated.](figures/formal-witness-map.png){#fig:formalmap width=100% fig-alt="Four-card diagram of the formal architecture with a traceability strip. The state-space and hazard core connects to feasibility conditioning and calibration, decision rules, proof certificates with additive layers, and the audit and evidence registry. Each card lists its auto-numbered formal blocks and its computational witness; bottom strip shows frozen JSON evidence to claim ledger to formal blocks to pinned-template render to validation receipts."}
