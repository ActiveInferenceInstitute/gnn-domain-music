# Recover a temporary tempo excursion and return

*An den Mond*, D. 259, briefly moves from 60 to 36 BPM and returns to
60 BPM. Under the challenge masks, the earlier pipeline observes the
same tempo on both sides of the gap. The
[return-tempo GNN](models/tempo_return.gnn.md) consumes the publisher’s
ordered playback rates and infers when the two changes occur.

## Inference

1. Require two consecutive left observations and the first right
   observation to share the exact MIDI tempo and visible meter. The
   edition’s LilyPond playback instructions must supply one compatible
   base → excursion → base sequence. The adapter discards cue positions
   and durations. This mode is intended for score-assisted reconstruction
   of an excerpt corresponding to that sequence.
2. Use the [ordered tempo chain](models/tempo_plateau.gnn.md) with
   distinct base-before, excursion and base-after stages. Each stage
   has a steady and change state. The two base stages share the same
   BPM. Native transition probabilities depend on stage rather than BPM
   ordering.
3. Use the visible bracket and weak note-attack evidence in the binary
   emission. RxInfer computes posteriors over stage and regime at each
   eighth-note pulse. The score tick for each boundary comes from the
   first posterior median crossing. The two cuts must be inside the
   missing interval and ordered.
4. Render the two inferred tempo events through the ordinary MIDI
   writer. The right rate is the exact witnessed microseconds per
   quarter. Keep the capped MIDI note events and metrical gate result.
   If an existing monotone plateau is active, keep its entire result.

## Benchmark and audition

The [fresh challenge](../real_midi/return_challenge/README.md) registers
three Mutopia works with nine different masked windows. The plateau
and return arms receive the same masked MIDI and unplaced publisher
cues. Prior plateau masks
and the D. 935 No. 2 replay check that the extension preserves those
results. See the [freeze](tempo-return-protocol.json) for input hashes.

Use the [playable environment](../playback/README.md) with Mido and run
from the repository root.

```sh
python -m coupled_midi.tempo_return_benchmark /tmp/music-return-fresh
python -m coupled_midi.tempo_return_benchmark /tmp/music-return-prior \
  --development --corpus real_midi/plateau_challenge
```

Open `listen.html` in either output. In the score view, choose
**Return-tempo recovery** and scrub the note schematic. The score cue
shows the order 60 → 36 → 60, while the native state labels distinguish
the two base stages. Switch to **Intermediate-tempo recovery** for
audible A/B at the same score pulse. Every take has editable MIDI and
the corresponding native transition, emission and posterior traces.
