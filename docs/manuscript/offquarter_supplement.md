# Recovering tempo cuts off the quarter grid

This companion study tests the publisher-phase constraint on two previously
unused public-domain MIDI editions. It keeps the existing return, plateau,
and meter graphs in place. The native ordered timing chain extends the
score-conditioned dwell model to both a sequence that returns to its
starting tempo and a sequence that ends at a different tempo.

## Experimental design

- BWV 582 supplies the 72 → 64 → 15 → 72 BPM sequence with two half-quarter
  dwells. D. 744 supplies the 27 → 7 → 30 BPM MIDI sequence with one
  half-quarter dwell. D. 744's LilyPond directives use 27.5 and 7.5 BPM,
  with integer tempo values in the corresponding publisher MIDI.
- Two stable visible tempo samples on the left and one visible sample on
  the right bracket the gap. The source parser checks ordered rates,
  exact relative dwells, and the fractional phase of the playback prefix.
  It supplies no absolute cut location.
- In both arms the native ordered chain has the same transition, dwell,
  attack evidence and visible bracket. The baseline uses soft integer-quarter
  onset preference. The phase arm restricts entry to the source remainder
  modulo a quarter, while keeping probability mass at compatible positions.
- Six prospective masks cover two works and five unique reference cuts.
  The analysis reports signed errors in quarter notes, matched and exact
  counts, matching denominators, temporal paired errors, work-level means,
  all-cuts-exact masks and onset-CDF scores. Masks are repeated measurements
  of the same passages.

In this cohort the phase cue leaves one possible placement in every mask.
The study measures phase ablation under that identifiable geometry.
It does not test which of several same-phase placements can be inferred.

## Reproduction

Run the [frozen score benchmark](../../coupled_midi/offquarter-protocol.json)
from the repository root with Mido, Julia and RxInfer available.

```sh
python -m coupled_midi.offquarter_benchmark /tmp/offquarter-fresh
python -m coupled_midi.offquarter_statistics \
  /tmp/offquarter-fresh/benchmark.json /tmp/offquarter-fresh
```

The playable dashboard exports timing and phase MIDI, exact native matrix
traces, and synchronized A/B audio. The manuscript bundle includes figures
derived directly from the benchmark, editable HTML source, and cut-level CSV.

## References

- [LilyPond notation and MIDI tempo](https://lilypond.org/doc/v2.24/Documentation/snippets/rhythms).
- [BWV 582, publisher metadata and engraving](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=741).
- [D. 744, publisher metadata and engraving](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1586).
- [Bagaev and de Vries, Reactive Message Passing for Scalable Bayesian Inference](https://doi.org/10.1155/2023/6601690).
- [Kschischang, Frey and Loeliger, Factor Graphs and the Sum-Product Algorithm](https://doi.org/10.1109/18.910572).
- [Raffel et al., mir_eval](https://archives.ismir.net/ismir2014/paper/000320.pdf).
- [Field and Welsh, Bootstrapping Clustered Data](https://doi.org/10.1111/j.1467-9868.2007.00593.x).
