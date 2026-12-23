# Place a tempo excursion on its verified score phase

Two D. 777 masks shifted both tempo cuts by an eighth note. The
duration-conditioned graph favored quarter-grid entrances, while the
score playback voice starts with an eighth-note pickup. The new
[phase-conditioned GNN](models/tempo_return_phase.gnn.md) places the
excursion on the score's fractional quarter phase and retains its
five-quarter duration.

## Evidence and inference

The source adapter verifies a registered LilyPond playback voice
prefix in the pinned source. It sums explicit spacer durations,
includes a registered MIDI preroll, and keeps only the remainder
modulo one quarter note. The pickup skip counts once. The source line
numbers are provenance. The native packet receives relative rate
order, excursion duration and repeating phase. The benchmark uses
excerpts that start on whole quarters in the publisher MIDI.

The new phase support changes the likelihood of the first excursion
state in the existing duration-conditioned transition. This replaces
the soft quarter preference. A phase of one half permits entries
halfway between integer quarter ticks. Later stages retain the
declared excursion length. RxInfer smooths the native posterior on
the full masked excerpt. The event writer keeps the prior notes and
meter, and uses the previously validated right-hand base tempo.

In a bracket with more than one start matching the same phase, the
native chain still estimates among those starts. The phase stage reuses
timing recovery when phase is absent or when phase removes none or all
of the feasible candidates. A supplied score registration that disagrees
with its source is rejected.

## Replay and listen

[Fresh on-quarter controls](../real_midi/return_phase_challenge/README.md)
compare timing with phase conditioning on the same MIDI masks.
[Development D. 777 and D. 259](../real_midi/return_phase_development/provenance.json)
preserve their earlier masks. Install the
[playable environment](../playback/README.md) with Mido and run from the
repository root.

```sh
python -m coupled_midi.tempo_return_phase_benchmark /tmp/music-phase-fresh
python -m coupled_midi.tempo_return_phase_benchmark /tmp/music-phase-development \
  --development --corpus real_midi/return_phase_development
```

Open `listen.html`. Select **Score-phase timing** and scrub the note
schematic to inspect the publisher phase alongside the actual native
emission and posterior. Switch to **Return timing** to compare the
earlier audible take at the same score position. Every take has editable MIDI.
