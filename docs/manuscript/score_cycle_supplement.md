# Timing aliases one full bar apart

A one-bar score phase repeats at every bar. In the earlier bar-phase
benchmark, the chosen masks ended before another start could have
the same residue. This study deliberately retains starts a whole
bar apart, then compares the preceding model with a two-bar cue.

## Coordinate and native comparison

A verified publisher playback prefix gives a time on the edition's
MIDI clock. The score adapter validates its literal tempo commands,
spacer durations, composition order and preroll. It passes only the
remainder modulo twice the witnessed bar length. The native graph
uses the excerpt's corresponding origin residue and retains entry
states compatible with that repeating coordinate. Whole-bar
alternatives can then differ even though their previous bar phase
was identical.

The [score-cycle GNN](../../coupled_midi/models/score_cycle.gnn.md)
preserves the one-bar-conditioned tempo sequence, transition, dwell
and MIDI evidence. It adds an entry-likelihood factor only when
there is a proper nonempty subset of the bar-phase starts. The
RxInfer posterior establishes the timing output on the score pulse
grid. Both native arms keep the same capped notes and meter. The
period is declared as two bars in the experiment, and the cue is
score-clock parity. Musical accent, phrasing and perceptual
hypermeter would need different evidence.

## Frozen benchmark

The [fresh public-domain corpus](../../real_midi/score_cycle_challenge/README.md)
contains Schubert D. 296 in 3/4 and D. 882 in 4/4. Their two-bar cycle
lengths are six and eight quarter notes. The six prospective masks
retain two or three viable bar-phase starts. Each exposes a pair
one entire bar apart, and the declared cycle leaves one compatible
placement. The [protocol](../../coupled_midi/score-cycle-protocol.json)
pins source bytes, model parameters, cohort and masks.

Ordered-cut timing is evaluated by score-sequence index, so a cut
shifted by a full bar remains in the error denominator. The earlier
event metric, with a one-quarter-note matching tolerance, remains
available separately. Masks within each work are repeated observations.
Candidates two bars apart can still share the longer cue. A
structural unit test exercises that remaining ambiguity.

## Reproduce and audition

Use the [playable environment](../../playback/README.md) with Mido.

```sh
python -m coupled_midi.score_cycle_benchmark /tmp/music-cycle-check --preflight
python -m coupled_midi.score_cycle_benchmark /tmp/music-cycle-fresh
python -m coupled_midi.score_cycle_statistics /tmp/music-cycle-fresh/benchmark.json /tmp/music-cycle-fresh
```

Open `listen.html`. Select **Bar-phase timing** and **Two-bar timing**
to compare the aligned audio. The score view displays the publisher
cycle residue, exact matrix emissions and RxInfer posterior. Every
take has editable MIDI.

- [LilyPond notation and publisher MIDI output](https://lilypond.org/doc/v2.25/Documentation/notation/supported-notation-for-midi).
- [RxInfer reactive message passing](https://doi.org/10.1155/2023/6601690).
- [Factor graphs and sum-product](https://doi.org/10.1109/18.910572).
- [Patterning beyond hypermeter](https://symposium.music.org/32/articles/patterning-beyond-hypermeter).
- [Repeated observations and clustered data](https://doi.org/10.1111/j.1467-9868.2007.00593.x).
