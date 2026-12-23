# Recover the timing of a tempo excursion

In one D. 259 mask, the return model placed both tempo cuts one
eighth note early. The [duration-conditioned GNN](models/tempo_return_timing.gnn.md)
uses the length between the publisher’s two playback directives.
An RxInfer chain chooses where the excursion begins inside the gap
and places its return after the specified duration.

## Evidence and model

- A registered publisher source line identifies the excursion
  directive for audit. The adapter checks the rate order and sums
  explicit spacer durations until the return directive in the pinned
  LilyPond file. It supplies the rates and duration to the graph while
  leaving both cut locations to inference. D. 259 specifies one
  quarter note between the 36 BPM and 60 BPM directives.
- The previous [return stage](models/tempo_return.gnn.md) must admit
  the gap. The duration must map exactly to the eighth-note grid and
  both cuts must fit inside the missing interval. The earlier native
  result is reused when timing evidence is unavailable or incompatible.
- The excursion duration expands into deterministic dwell stages
  within the native transition. Visible note attacks contribute a
  weak emission factor. A soft quarter-grid onset prior favors an
  integer quarter-note position while allowing off-quarter changes.
  The benchmark verifies that each excerpt with a timing cue starts
  on the MIDI quarter grid.
- The output uses the first posterior median onset. The return is
  exactly the declared duration later. The MIDI patch preserves the
  witnessed base tempo, capped note events and metrical gate result.

## Benchmark and playback

The [fresh challenge](../real_midi/return_timing_challenge/README.md)
contains three public-domain works with excursion lengths of 1.5, 3
and 5 quarter notes. The registered 5-quarter passage starts off the
quarter grid. Each case compares the same MIDI mask against the
return graph. The timing stage additionally receives the verified
unplaced duration. The benchmark reports exact cuts, matches within
one quarter and timing error on common matched targets. See the
[frozen input inventory](tempo-return-timing-protocol.json).

Use the [playable environment](../playback/README.md) with Mido and
run from the repository root.

```sh
python -m coupled_midi.tempo_return_timing_benchmark /tmp/music-timing-fresh
python -m coupled_midi.tempo_return_timing_benchmark /tmp/music-timing-d259 \
  --development --corpus real_midi/return_timing_development
```

Open `listen.html` in either output. Compare **Return-tempo recovery**
and **Return timing** at the same score pulse. The score view displays
the duration cue separately from the observed MIDI. The matrix view
shows the native dwell states, transition, pulse emissions and
smoothed posterior. Every take has editable MIDI.
