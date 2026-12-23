# Timing aliases two bars apart

A score coordinate modulo two bars admits starts that differ by two
complete bars. This study holds the two-bar support fixed and tests
whether an extra repeating score-clock cue resolves those placements
in two new publisher editions.

## Evidence and inference

The [four-bar GNN](../../coupled_midi/models/four_bar.gnn.md) uses the
same capped notes, meter, rate order, dwell lengths, native transition
and observed MIDI in both arms. The new arm also receives the
publisher playback position modulo four bars. Its residue must agree
with the preceding cue modulo two bars. The excerpt's MIDI origin
translates that coordinate to the inference grid. Only first-entry
likelihood support changes.

The proof is restricted to audited publisher syntax. Mozart K. 265
Variation V uses consecutively numbered LilyPond bar checks between
explicit tempo directives. Schubert D. 706 uses counted literal
spacers, including explicit tuplet groups and the preroll. Rates and
dwell durations are checked separately. Neither an absolute score
entrance nor a bar index appears in the native packet.

The two pieces use four-bar periods of eight and sixteen quarter
notes. A verified four-bar position distinguishes candidates two bars
apart. A structural unit test checks that starts four bars apart can
still share both cues. The study treats the period as a coordinate
in the publisher MIDI clock. Musical phrasing and perceptual
hypermeter would require other evidence.

## Frozen benchmark and native audition

The [fresh corpus](../../real_midi/four_bar_challenge/README.md) has
six pre-registered masks, each with at least two valid two-bar starts
separated by two bars. The [freeze](../../coupled_midi/four-bar-protocol.json)
pins both edition files, the proof, GNN and runner before scored
inference. The comparison uses ordered cut errors for every reference
event. It also reports the earlier match count under a one-quarter
tolerance separately. This exposes aliases that fall outside that
tolerance. Masks repeat fixed source passages.

```sh
python -m coupled_midi.four_bar_benchmark /tmp/music-four-bar-check --preflight
python -m coupled_midi.four_bar_benchmark /tmp/music-four-bar-fresh
python -m coupled_midi.score_cycle_statistics /tmp/music-four-bar-fresh/benchmark.json /tmp/music-four-bar-fresh
```

Open `listen.html` and compare **Two-bar timing** and **Four-bar timing**.
The full artifact bundle adds a clickable support view, ordinal errors,
native posteriors and synchronized audio. Each take has editable MIDI.

- [LilyPond notational support for MIDI](https://lilypond.org/doc/v2.25/Documentation/notation/supported-notation-for-midi).
- [LilyPond bar checks](https://lilypond.org/doc/v2.26/Documentation/learning/bar-checks).
- [RxInfer reactive message passing](https://doi.org/10.1155/2023/6601690).
- [Factor graphs and sum-product](https://doi.org/10.1109/18.910572).
- [Dependence in repeated score-level measurements](https://doi.org/10.1111/j.1467-9868.2007.00593.x).
