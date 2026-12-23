# Recover tempo when an excerpt has one right-hand cue

The [terminal-anchor GNN](models/tempo_anchor.gnn.md) extends the
[boundary-aware graph](models/tempo_recovery.gnn.md). It requires two
consecutive, stable left tempo cues, one visible cue at the final
pulse, a substantial log-rate difference, and matching visible meter
on both sides. It retains the tempo evidence at the final sample and
downweights the change regime there. RxInfer returns the tempo–regime
posterior at each pulse. The decoder uses the existing posterior
median decision across the missing interior. The capped note tracks
and meter map are carried through unchanged.

The [frozen benchmark](tempo-anchor-protocol.json) uses nine paired
masks across three [public-domain Schubert works](../real_midi/anchor_challenge/README.md).
Registration used only source metadata and visible cue structure.
Scoring uses exact score ticks, with the registered one-quarter-note
tolerance and agreement on both rates. The control without a terminal
cue checks that neither the graph nor the output changes.

## Follow the score into the matrices

1. Open the publisher’s engraving or score source from the dashboard.
   Mutopia supplies the engraving and MIDI from the same LilyPond
   source. The local note schematic uses the published MIDI.
2. Scrub by score pulse while listening. MIDI ticks divided by the
   file's PPQ give quarter-note position. The model samples notes
   every sixteenth and tempo and meter every eighth. A note lane is
   identified by track, channel and pitch. Its observed cells use
   `0` for rest, `1` for attack, `2` for sustain, and a missing
   value when masked.
3. Visible tempo contributes a log-BPM likelihood, visible meter
   constrains the gate, and surviving lane activity supplies local
   attack cues. The tempo states pair a candidate BPM with either
   the steady or change regime.
4. The dashboard shows the fixed GNN transition matrix and the
   pulse-specific two-row virtual emission matrix and RxInfer posterior.
   For normalized relative likelihood `L` in a state, the native
   emission column is `[L/2, 1 - L/2]`, with outcome zero observed.
   The cue-weighted transition display is a derived view.

For the second historical Schubert D.935/1 miss, the mask extends until
the end of the publisher MIDI. A separate development A/B supplies
the final 60 BPM playback setting from the pinned `dynMidiECom`
voice in the public LilyPond file as a terminal rate cue. The model
receives the rate at the last pulse. The published change position
and masked MIDI remain withheld. The cue comes from the edition’s
MIDI playback instructions. The engraving depicts the musical notes.

## Reproduce

Install the [playable environment](../playback/README.md), including
Mido. Run the following from the repository root.

```sh
python -m coupled_midi.tempo_anchor_benchmark /tmp/music-anchor-fresh
python -m coupled_midi.tempo_anchor_benchmark /tmp/music-anchor-edge \
  --development --corpus real_midi/recovery_challenge
python -m coupled_midi.score_anchor_demo /tmp/music-anchor-score-assisted
python -m coupled_midi.score_translation /tmp/music-anchor-fresh
```

The benchmarks export editable MIDI, rendered WAV, exact native
matrix traces, and per-trial comparisons. The edge and score-assisted
runs are development checks, with a separate report for each.
