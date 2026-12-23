# Discussion

## What the continuation establishes

Three previously preserved failures now have reproducible, protocol-frozen fixes. Nested sparse selection of an 8-pulse attack-density contrast recovers Schumann Op. 48/5 3/3 without pooling historical works; extending exit cues with multi-scale attack and pitch-class novelty restores Chopin Op. 28/4 return timing 3/3; and externally trained onset context breaks the long-dwell alias tie on five-state compressed graphs for Grieg Op. 65/6 and Naujalis Op. 7. Conditioning multi-cut dwell priors on bracket feasibility removes the specific dilution mechanism that made early aliases dominate late true onsets, restoring balanced onset marginals and exact path-MAP recovery on Schumann under metric dwell.

## Preserved negatives and tradeoffs

The fixes are not universal. Joint ten-feature onset weights overfit or learn conflicting signs, regressing Chopin Op. 28/4 to 1/3 and Schumann Op. 48/5 to 2/3; sparse training-only selection, not unconstrained expansion, is the win. Under the uniform dwell prior, extended exit cues trade one exact Bach BWV 847 seed for two gains (BWV 651 and Chopin return); the metric extended variant recovers BWV 847 3/3 but loses a BWV 651 seed. Pair-MAP and marginal-median decoders disagree on Chopin and Schumann, so both must be reported. Chopin seed 47 still narrowly favors the eight-bar alias at 0.480 under conditioned flat priors, and geometric onset hazards remain biased everywhere they are tested. The base long-dwell flat model without context remains a 0/3 negative and is retained alongside the context fix.

## Proof boundary and limitations

The LilyPond proof registry now verifies four of twelve remaining screening entries and blocks the other eight explicitly. Saint-Saëns Op. 94 and Chopin editions present dense multi-voice, multi-section or substitution-block structures whose linear clock proofs are not yet registered; Schubert D. 965 has nine tempo macros across multi-staff voices and meter changes. Advancing those requires edition-specific linear voice proofs or a richer macro-expansion engine; no unproven entry was promoted. The long-dwell context weight was selected only from fresh prior works and applied externally; long-dwell labels never entered selection or fitting. All evaluations remain synthetic missingness on fixed public-domain excerpts with three seeds per work; seeds repeat the same score and are not independent musical works.

## Availability and next steps

The verified claims are bounded by the supplied protocols, source digests, native chains, and audits. Next steps with the highest expected value are edition-specific proofs for the eight blocked works, broader prospective corpora with work-level cross-validation, and interactive listening studies that test whether the recovered clock and attack changes are perceptually preferred [@friedman2026gnnmusic; @gnnmusicsoftware]. The local-only continuation manuscript is rendered with the pinned docxology/template infrastructure, including its cover page, author block, graphical abstract and frontmatter plates [@friedman2026template].
