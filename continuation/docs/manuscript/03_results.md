# Results

## Learned weights and the original negative findings

The learned-weight study executed 189 native chains (105 onset, 84 exit/dwell) with maximum forward–backward error `7.772e-16` and closed-form to native posterior error `3.331e-16`. Fresh-only leave-one-work-out nonnegative weights kept `bach-bwv651` and `chopin-op28-4` at 3/3 and lifted the historical external comparator `schubert-d328*` from hand-tuned 0/3 to 3/3 (mean true-onset probability 0.643) without pooling historical data into fresh training or summaries. The preserved negative was `schumann-op48-5` at 1/3: its true-onset visible attack contrast inverted in seeds 29 and 47, and signed weights overfit and regressed `chopin-op28-4` to 1/3. On calibrated dwell, old four-family exit weights broke `chopin-op28-4-return` (0/3 exact cuts versus 3/3 for flat attack) because the true return exit had negative attack z-scores while Bach works required positive weights.

## Multi-cut state graph and path dilution

The shared-prefix multi-cut graph executed 24 native chains. State counts were 52 for three-cut Schumann Op. 48/5 and 40 for four-cut Chopin Op. 28/4 (linear in stages and candidate dwells, no Cartesian product). Fixed published dwells recovered Schumann 3/3 and Chopin seed 11. The preserved negative was path dilution: uncertain per-stage dwells gave early aliases all combinations while late true onsets fit fewer, yielding mean true-cut probabilities 0.123–0.301 for flat arms and 0.000 for geometric arms across works.

## Meter-change-aware LilyPond proofs

Of the twelve remaining screening entries, four received verified meter-change-aware proofs and matched the publisher MIDI tempo clocks exactly at every change (Table 1). Grieg Op. 65/6 (PID 781) verifies elapsed 224 quarters, dwell 164 quarters and rates 120/90/120 with a `4/4 -> 2/4 -> 4/4` meter timeline. Naujalis Op. 7 (PID 970) verifies elapsed 152 quarters, dwell 140 quarters, rates 70/100/70, total 336 quarters and a five-state meter timeline at 0, 78, 87, 95 and 104 quarters. Schubert D. 210 (PID 1579) verifies the silent lead-in at 2 quarters, TEMPOBASE 8=60 at 30 BPM, TEMPOFIN 8=30 at 15 BPM, and dwell 40 quarters. Carcassi Method Preludes (PID 2209) verifies sixteen prelude blocks and sixteen tempo events over 636 quarters with distinct tempo changes matching the MIDI clock at quarters 0, 36, 167, 218, 317, 383, 462, 516 and 570.

| Verified proof | PID | Elapsed / return (q) | Dwell (q) | Rates (BPM) |
|----------------|-----:|---------------------|---------|------------|
| Grieg Op. 65/6 | 781 | 224 -> 388 | 164 | 120, 90, 120 |
| Naujalis Op. 7 | 970 | 152 -> 292 (total 336) | 140 | 70, 100, 70 |
| Schubert D. 210 | 1579 | 2 -> 42 (total 44) | 40 | 60, 30, 15 |
| Carcassi Preludes | 2209 | 16 tempo events over 636 | per prelude | 90, 60, 72, 120, 90 |

: Verified meter-change-aware LilyPond proofs with exact publisher MIDI clock cross-checks. {#tbl:proofs}

Eight of twelve entries remain explicitly blocked: Chopin Op. 10/5 (two edition entries, PID 926, 40 tempo directives interleaved with spacers in a dense multi-voice source), Chopin Op. 25/2 (four edition entries, PID 757, 16 mid-piece tempo marks with partial pickup, grace/no-midi substitution blocks and custom macros), Saint-Saëns Op. 94 (PID 27, concatenated multi-section score with section ordering differing from definition order and nested simultaneous voices), and Schubert D. 965 (PID 1554, nine tempo macros and `3/4 -> 2/1 -> 2/4` meter changes across a dense song voice). Schubert D. 828 (PID 1549) is tracked separately for long dwell and tremolo macros.

## Long-dwell compression and proof-bound enrollment

The long-dwell study verified exact equivalence to expanded flat onset posteriors on seven prior works (maximum difference `1.67e-16`) and enrolled Grieg Op. 65/6 (328-pulse dwell) and Naujalis Op. 7 (280-pulse dwell) through the verified LilyPond proofs. Flat compressed graphs used five run-length segment states versus 660 and 564 expanded states, ratios 132.0 and 112.8 times. In the first native benchmark both works remained 0/3 exact because the flat posterior placed approximately 0.498 probability on the true onset versus 0.502 on the earlier alias, so median decoding selected the alias. Geometric hazards collapsed true-onset probability to 0.0001–0.008, confirming survival bias. The native benchmark produced 12 chains with maximum forward–backward error `1.443e-15` and audible MIDI/WAV demonstrations.

## Onset-conditioned sparse multi-cut dwell

The onset-conditioned graph executed 36 native chains with maximum error `8.327e-16` and path-posterior versus native onset marginal error `3.331e-16`. Conditioning removed path dilution: Chopin mean true-onset probability rose from 0.251–0.253 under the old path prior to 0.492, and Schumann was 0.508. Path-MAP onset exactness rose from 0/3 to 3/3 on both works; exact cut recovery was 2/3 for Chopin with uniform dwell and 3/3 for Schumann with metric dwell. Preserved negatives remained: Chopin seed 47 still narrowly favored the alias at 0.480, marginal-median decoding split Schumann stage dwells, and the metric prior helped Schumann while over-smoothing Chopin to 0/3 path-MAP.

## Extended multi-scale exit cues

The extended exit-cue study executed 72 native chains with maximum error `6.106e-16` and closed-form versus native pair-posterior error `3.331e-16`. The six prospective multi-scale features were added to the four original exit families; setting new weights to zero reproduced the original calibrated-dwell packet exactly in unit tests. Old four-family weights reproduced the Chopin Op. 28/4 return failure (0/3 exact cuts, 0/3 pair-MAP, mean error 0.25 quarters). Extended nonnegative leave-one-work-out weights restored Chopin Op. 28/4 return to 3/3 exact cuts with zero mean error and lifted `bach-bwv651` from 0/3 to 3/3 (mean true-pair probability 0.607); `schumann-op48-5` pair-MAP rose from 0/3 to 3/3 (mean 0.214; metric 0.317). Preserved negatives: under the uniform primary, `bach-bwv847` exact cuts slipped from 2/3 to 1/3 (pair-MAP 3/3 to 2/3); signed ablation dropped it to 0/3; the metric extended variant recovered BWV 847 3/3 but lost one BWV 651 seed; pair-MAP and marginal-median decoders disagreed on Chopin and Schumann. No single arm won all four works.

## Extended onset context and long-dwell alias resolution

The extended onset-context study executed 96 native chains (84 prior onset and 12 long-dwell) with maximum error `7.772e-16` and closed-form to native error `3.331e-16`. Nested training-only selection chose `atk8` in every fresh fold with weights 0.520, 0.516 and 0.524 and external all-fresh weight 0.5199. All five informative prior works and both historical external comparators reached 3/3 exact under nested sparse selection, including `schumann-op48-5` at 3/3 with true-onset probability 0.742–0.753 (versus old four-family 1/3 and joint ten-feature 2/3). Applied externally to long-dwell works, the selected `atk8` context lifted true-onset probability from about 0.498 to 0.737 and recovered 3/3 exact cuts on both Grieg and Naujalis on five-state graphs, preserving 132.0 and 112.8 times compression (Table 2). Recovered seed-11 MIDI files were exported for both works.

| Work | Arm | Exact cuts | Mean p(true onset) | Mean abs error (q) | States / ratio |
|-------------|---------------------------|----------:|--------------:|-------------:|-------------|
| Grieg Op. 65/6 | flat_base | 0/3 | 0.498 | 16.0 | 5 / 132.0x |
| Grieg Op. 65/6 | context_nested_sparse_external | 3/3 | 0.737 | 0.0 | 5 / 132.0x |
| Naujalis Op. 7 | flat_base | 0/3 | 0.498 | 32.0 | 5 / 112.8x |
| Naujalis Op. 7 | context_nested_sparse_external | 3/3 | 0.737 | 0.0 | 5 / 112.8x |

: External multi-scale onset context resolves the long-dwell alias negative without refitting on long-dwell labels. {#tbl:longdwell}

Joint ten-feature onset weights remained a preserved negative, regressing Chopin Op. 28/4 to 1/3 and Schumann Op. 48/5 to 2/3. Table 3 summarizes the native evidence footprint of all six new studies.

| Study | Native chains | Max FB error | Closed-form / native | Unit tests both Pythons |
|----------------------|-------------:|------------:|--------------------:|------------------:|
| Learned weights | 189 | 7.772e-16 | 3.331e-16 | 10/10 |
| Multi-cut dwell | 24 | 7.772e-16 | — | 10/10 |
| Long-dwell compression | 12 | 1.443e-15 | — | 5/5 |
| Onset-conditioned dwell | 36 | 8.327e-16 | 3.331e-16 | 6/6 |
| Extended exit cues | 72 | 6.106e-16 | 3.331e-16 | 5/5 |
| Extended onset context | 96 | 7.772e-16 | 3.331e-16 | 7/7 |

: Native RxInfer evidence and audit summary for the continuation studies. Unit-test counts are the paired-module or study-specific unittest receipts recorded in each verification.json; the long-dwell, conditioned-dwell, extended-exit and extended-onset receipts additionally record full coupled_midi suite counts of 132/132, 138/138, 143/143 and 150/150. {#tbl:footprint}
