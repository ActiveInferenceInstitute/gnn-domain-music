# Recover intermediate tempo in a masked passage

In the D. 935 No. 2 finale, both adjacent tempo events were masked.
The previous anchor graph linked 80 BPM directly to 40 BPM. The new
[ordered tempo GNN](models/tempo_plateau.gnn.md) accepts an intermediate
rate from the edition’s LilyPond playback instructions and uses RxInfer
to infer the two cut positions. It can run with three rates in
strictly ascending or descending order.

## Evidence and inference

- The left and right rates also need visible MIDI support. Two
  consecutive left tempo samples must agree. The meter at these
  samples and at the right tempo sample must be visible and equal.
  An ambiguous intermediate rate, an insufficient bracket or a
  reversible rate sequence leaves the anchor result in place.
- The adapter reads explicit LilyPond `\tempo` directives and the
  pinned editions’ simple tempo macros. It converts half-, quarter-
  and eighth-note metronome units to quarter-note BPM. It sends the
  ordered rates without their LilyPond positions or durations.
  The printed edition provides the notation view. Its text and page
  images do not enter inference.
- The six latent states pair the three ordered rates with steady and
  change regimes. The fixed transition allows one forward step at a
  time. At an eighth-note pulse, a binary virtual emission carries
  the bracket constraints and a weak factor from visible note attacks.
  The decoder takes the first posterior median for each stage crossing.
- The tempo patch is confined to the admitted bracket. It uses the
  exact observed right-hand rate in MIDI microseconds per quarter and
  keeps the previously inferred note tracks and meter map. The
  benchmark checks the capped note cells, meter trace and editable
  MIDI events across stages.

The original seed-47 mask and the previously missed cut are pinned in
[the development replay](../real_midi/plateau_development/provenance.json).
The [fresh cohort](../real_midi/plateau_challenge/README.md) contains two
monotone score passages and one reversible control. Both benchmark arms
receive the same masked MIDI. The new arm additionally receives the
score's unplaced rate list. Results therefore measure score-assisted
timing and do not estimate MIDI-only recovery.

## Replay and listen

Use the [playable environment](../playback/README.md), including Mido.

```sh
python -m coupled_midi.tempo_plateau_benchmark /tmp/music-plateau-fresh
python -m coupled_midi.tempo_plateau_benchmark /tmp/music-plateau-development \
  --development --corpus real_midi/plateau_development --seeds 47
```

The benchmark writes `listen.html`, aligned WAV and editable MIDI for
each take, plus the exact native matrices. In the score view, select
**Intermediate-tempo recovery** to see the publisher rate order next
to the masked MIDI cues. Scrub the engraving-aligned note schematic
to see the actual note evidence slice, the fixed transition, the
pulse-specific emission and RxInfer's posterior. Switch between
**Anchor-cell recovery** and **Intermediate-tempo recovery** to compare
audibly at the same score pulse.
