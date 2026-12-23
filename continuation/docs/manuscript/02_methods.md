# Methods

## GNN state spaces and native execution

Every model is declared in a GNN Markdown file under `coupled_midi/models/` with explicit state, parameter and equation sections. Two native workers execute the models as exact categorical chains in Julia 1.13.4 with RxInfer 6.2.0. The original `eight_bar_infer.jl` and `playback/infer.jl` workers remain untouched; `semi_markov_infer.jl` implements zero-preserving categorical products and exact matrix transition messages for both homogeneous and time-inhomogeneous transitions [@rxinfer2023]. Each native posterior is checked against an independent Python forward–backward recursion. Reported frozen runs require maximum error below `1e-6`; observed maxima across the new studies are at or below `1.44e-15`.

## Flat telescoping hazards and sparse dwell compression

Geometric onset hazards place probability `q(1-q)^t` on entry at pulse `t`, causing an exponential survival bias toward the left bracket edge. The flat-prior model replaces that hazard on admissible onset support `S` with the exact telescoping schedule `A_t[3,0] = 1 / k(t)` where `k(t)` is the remaining support count. The resulting onset prior is uniform `1/|S|`, without adding any publisher coordinate bit.

Long intermediate dwells would require two states per dwell pulse in the expanded flat graph: 660 states for the 164-quarter Grieg Op. 65/6 dwell and 564 states for the 140-quarter Naujalis Op. 7 dwell at two pulses per quarter. The compressed graph keeps one run-length segment state per admissible onset per ordered stage run, giving state count `1 + |S|(len(rates)-1)`, independent of dwell length. Sparse time-inhomogeneous hazards advance segments only at scheduled cut frames. Unit tests confirm that compressed flat onset posteriors match expanded flat posteriors to `1.67e-16` across seven prior works.

## Onset-conditioned multi-cut dwells

The shared-prefix multi-cut graph represents each intermediate stage as candidate dwell subgraphs and branches deterministically between stages. In that model, every early alias onset can combine with all `|D|^m` dwell hypotheses, while a late true onset fits far fewer combinations before the bracket end; flat path priors therefore dilute late true onsets. The onset-conditioned graph preserves the uniform `1/|S|` onset marginal and conditions the dwell-path prior on bracket feasibility per onset: feasible branch paths satisfy `s + sum_j d_j <= end - 1` and are normalized by `Z(s)`. States are sparse run-length segments keyed by onset, stage, cumulative offset and branch, sharing prefixes with equal cumulative offset. An exact joint path posterior over complete `(onset, branch-path)` hypotheses is computed from the sparse emissions and compared with native onset marginals.

## Multi-scale visible features and nested selection

Symbolic features use only visible capped note cues and never hidden tempo or meter truth. Four original families (`attack`, `bass`, `harmonic`, `phrase`) use 4-pulse before/after windows. Six prospective multi-scale families add active-note density contrast over 4 pulses (`act4`), attack-density contrast over 8 and 16 pulses (`atk8`, `atk16`), pitch-class Jaccard novelty over 8 and 16 pulses (`pc8`, `pc16`), and active-lane presence contrast over 4 pulses (`rest4`). Weights minimize an L2-regularized conditional-logit objective over exact flat-onset or calibrated-dwell pair posteriors. Primary weight policies are nonnegative; signed weights are negative ablations.

With only seven candidate works and three seeds, joint fitting of ten features overfits or learns conflicting signs. The primary onset protocol therefore performs nested sparse single-feature selection inside each fresh training fold: each candidate prospective feature is scored by inner leave-one-work-out exact count and mean true-onset probability, ties breaking by declared candidate order, and the chosen feature is fitted by nonnegative conditional logit on training masks only. Historical extended comparators (`schumann-op25-24*`, `schubert-d328*`) and long-dwell works never enter training or selection; they are evaluated externally with fresh-trained weights. The same external `atk8` weight is applied to compressed long-dwell stages as an entry-context factor on the sparse onset segment.

## Meter-change-aware LilyPond proofs

The pure-stdlib score-clock engine sums literal LilyPond note, rest, spacer and chord durations with duration carry, dotted values, simultaneous first-voice duration, `times` and `tuplet` ratios, breve/longa/maxima values, repeat unfolding, partial pickups, score tempo settings and inline overrides. Each verified proof locks the Mutopia source SHA-256, checks literal source line numbers and tokens, validates bar checks against each declared meter segment, and compares computed rates, dwells and cut positions with the publisher MIDI tempo clock [@mutopia; @lilypond]. Registries account for every remaining screening entry; unverified entries remain explicitly `still_unsupported_no_registered_proof` with concrete blockers.

## Masking, truth poisoning and local-only qualification

Every benchmark uses fixed public-domain Mutopia excerpts and registered synthetic masks across seeds 11, 29 and 47. Independent audit scripts rebuild each packet from a truth-poisoned case whose hidden tempo and meter values are replaced by `None`; packets must be identical. Required protocols freeze source, model and protocol digests. All studies are executed on Python 3.14 and 3.15 and must be byte-identical under recursive diff, including rendered WAV and MIDI bytes. Local main fast-forwards through the stacked branches; nothing is pushed to the remote.
