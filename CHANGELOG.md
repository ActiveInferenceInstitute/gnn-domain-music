# 2026.12.23.1 · Upgraded manuscript and published release

Publishes the upgraded manuscript, formalisms, figures and graphical abstract as the 2026.12.23.1 preprint with version DOI 10.5281/zenodo.25580694 (concept DOI 10.5281/zenodo.25247866). The GitHub source release is v2026.12.23.1 and the Zenodo record is 25580694. The prior 2026.12.16 release and its DOI 10.5281/zenodo.25247867 remain available at tag v2026.12.16.

# 2026.12.23 · Published continuation edition — distinct cover/graphical abstract, exact statistics, Zenodo DOI

Publishes the continuation manuscript as a 42-page template-rendered edition with a distinct editorial cover illustration and a comprehensive seven-panel graphical abstract (replacing the previous near-duplicate cover/graphical-abstract cards). Adds exact three-seed statistics (95% Clopper–Pearson intervals, paired seed-level trajectories, exact two-sided sign-flip randomization p-values, derived deterministically into `data/evidence/derived-statistics/derived-statistics.json` by `scripts/build_derived_statistics.py`), two methods equations, a nine-column effects table, and the `statistical-rigor` figure. Final counts: 36 auto-numbered formal blocks across eight kinds, 19 numbered equations, 9 tables, 16 registered figures, 44 cited verified references; 100,468 evidence-registry facts, zero unsupported tokens, 9/9 template validation checks. Published on Zenodo with DOI `10.5281/zenodo.25579147` and on GitHub as release `v2026.12.23`; frozen protocols, registries, engines, negative findings, blocked entries, original DOI and tag `v2026.12.16` remain unchanged.

# 2026.12.23 · Formal architecture, scholarship, and visualization edition (unreleased)

Expands the continuation manuscript to a 39-page template-rendered edition with 36 auto-numbered formal blocks across eight kinds (10 definitions, 12 propositions, 1 theorem, 2 lemmas, 3 corollaries, 1 axiom, 4 examples, 3 remarks), 17 numbered equations, 8 tables, 15 registered figures, and 44 cited verified references. Adds new formal results and proofs (telescoping survival identity, compression threshold, feasibility-set monotonicity, dilution KL identity, calibration odds cap, Hamming risk of marginal-median versus path-MAP decoding, decoder-gap example, truth-poisoning invariance, layered soundness theorem), an auto-numbered formal witness map, a hazard/dilution geometry figure, a cross-study audit map, a comprehensive additive-layer proof atlas, a decoder-divergence figure, a comparative related-work table, and a threats-to-validity analysis. The figure generator now synchronizes `figure_registry.json` from manuscript captions and alternative text. All negative findings, blocked proof entries, frozen protocols, prior registries/engines, the original DOI and tag `v2026.12.16` remain unchanged; no new DOI, release or tag was created.

# 2026.12.23 · Proof extension III and expanded formal/scholarly edition (unreleased)

Promotes both Chopin Op. 10/5 editions (PID 926) with split witnesses: 2/4 global and combined note voices validate 85 full bars (170 quarters), while the MIDIdynamik control voice supplies 40 tempo directives matching all 41 publisher MIDI tempo events (max quarter error 0.0, max BPM error 0.0002). Combined proof boundary: 10/12 screening entries verified, 2/12 blocked (Saint-Saens Op. 94, Schubert D. 965), plus tracked D. 828 verified. Expands the continuation manuscript to 8 definitions, 9 propositions, 10 auto-numbered equations, 11 registered figures (adding grace-aware clock and proof-boundary visualizations), and additional verified references on Bayesian tempo tracking, metric structure, score alignment, LilyPond grace-note MIDI semantics and MIDI. Frozen prior registries/engines unchanged; no new DOI, release or tag change.

# 2026.12.23 · Proof extension II (unreleased)

Promotes all four Chopin Op. 25/2 editions (PID 757) with an additive grace-aware MIDI clock model: constant 2/2, one-quarter pickup, 69 full bars, 277 quarters per edition with every linear voice measuring 277q, and 16/16 publisher-MIDI tempo events matched (max quarter error 0.005208, max BPM error 0.0006). LilyPond's documented MIDI grace rule (grace length = 1/4 actual duration) places the grace-attached 2=10 event at 3223/12q, resolving extension I's 0.088542q offset. Combined screening result: 8/12 verified, 4/12 blocked (Chopin Op. 10/5 x2, Saint-Saens Op. 94, Schubert D. 965), plus tracked D. 828 verified. Parent and extension I registries/engines unchanged; no new DOI, release or tag change.

# 2026.12.23 · Proof extension I (unreleased)

Adds an additive meter-change proof extension that promotes tracked Schubert D. 828 (PID 1549) with an exact publisher-MIDI clock match (60 → 120 → 90 BPM at 0 → 3 → 561 quarters, total 567 quarters) using an Italian/German/Scheme/tremolo-aware measurer while keeping the frozen parent registry, proof engine and source measurer byte-identical. Parent screening result remains 4/12 verified and 8/12 blocked. Four Chopin Op. 25/2 parser probes now parse all linear voices to 277 quarters but remain blocked because the publisher MIDI `2=10` event is offset by 0.088542q from the source-modeled position (above the 0.06q tolerance). No new DOI, release or tag change.

# 2026.12.23 · Continuation manuscript revision (unreleased)

Revises the continuation manuscript through the pinned docxology/template pipeline into a 24-page paper with numbered related work and formal setting (6 definitions, 6 propositions, 1 axiom, 1 remark, 8 numbered equations), 26 cited verified references, 5 tables, 9 registered figures and deterministic matplotlib figure generation from frozen evidence. Preserves all negative findings, 8 blocked LilyPond entries plus tracked D. 828, and the unchanged `v2026.12.16` tag and original DOI. No new DOI or GitHub release was created.

# 2026.12.22 · Continuation program (unreleased)

Adds six continuation studies on the continuation stack: cross-validated learned onset and exit weights, multi-cut and onset-conditioned uncertain-dwell graphs, meter-change-aware LilyPond proofs (4/12 remaining entries verified, 8 blocked), long-dwell sparse-hazard compression, and extended multi-scale exit/onset context. The continuation manuscript (`paper/continuation/continuation-manuscript.pdf` and self-contained HTML) is rendered through the pinned docxology/template tree with a template-rendered cover page, complete author block, three graphical/frontmatter plates, three tables, references, an evidence registry with zero unsupported tokens, and 9/9 passing validation checks. All 429 fresh native RxInfer chains and preserved negative findings remain bounded by their frozen receipts. No new DOI has been assigned.

# 2026.12.16 · Public preprint

This release adds the two-factor sensitivity study, formal bounds for recovery weights and selective omission, primary-source comparisons, a cover based on the reported evidence and a versioned citation. The registered simulations and all earlier evidence remain unchanged. The new analysis reuses the public labels.

## Historical integration snapshot

The preceding snapshot introduced public registrations, matched interventions and independent native checks.

# Version 2026.12.15.dev9

Add separately registered independent validation, two fresh 512-world comparisons per study, paired Monte Carlo error, native backend checks and a revised manuscript. The 128-world ledgers are retained.

# Inference edition

Version 2026.12.15.dev8 adds paired outcome inference and covariance estimates for changes across shared seeds. The distribution includes JAX policy replays and independent RxInfer checks of the probability models. The two earlier study ledgers and membership of each phase are unchanged.

# Domain edition

Version 2026.12.15.dev7 adds the new registry, shared methods and two operator-based experiments.

# Change log

## 2026.12.15.dev3 · Publication review

Cues reduced categorical Brier loss in 20 of 20 performances. With correction disabled the paired onset differences vanished at both sizes.

The cover now shows correspondence details and DOI status. Display equations use automatic numbers in print and offline HTML. The original pilot and first follow-up remain reproducible.

## 2026.12.15.dev2 · Extended analysis

Cues raised true-leader probability in all 20 performances, but lowered timing error in 7 of 10 duets and 1 of 10 quartets.

The added comparison has a separate evidence record and executable checks. The first edition’s pilot remains unchanged.

## 2026.12.15.dev1 · Local research candidate

Can a changing leadership model improve the prediction of delayed ensemble onsets?

Cue symbols improved leader probabilities, while switching had similar next-onset error to symmetric correction in this matched development pilot. The forecasts never modify simulated playback and the pilot contains no human performance data.

Adds the standalone experiment or evaluation workflow, executable checks, evidence-producing scripts, graphical abstracts and an independent manuscript build.

## 2026.12.14.dev0 · Initial handoff

Restorable synthetic baseline and original task specification on `main`. The v1 numerical interface remains available.
