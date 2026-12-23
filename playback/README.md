# Playable GNN state-space models

Give the runner a symbolic cue sequence or a score-aligned MIDI file. It
infers the chord, lead note and rhythmic pocket in each bar and writes
editable MIDI arrangements. The listening page lets you switch takes at the
same playback position and see the cue and posterior for the selected bar.
This follows the model, fixture, native execution and evidence pattern from
the healthcare and phenotype domains.

| Take | What you hear |
| --- | --- |
| `observed` | The cues played directly. A missing chord silences bass and keys, a missing lead cue silences the lead, and a missing groove silences drums and leaves the other parts on the grid. |
| `filtered` | A causal estimate using cues through the bar being played. |
| `posterior` | A smoothed estimate using the complete cue sequence, including later bars. |
| `posterior_sample` | A coherent trajectory sampled from the posterior, retaining uncertainty in the transitions. |
| `generated` | A fresh seeded trajectory drawn from the generative prior. |

Each file contains a tempo map and separate bass, keys, lead if configured,
and General MIDI percussion tracks. WAV previews synthesize the same
pitches, starts, durations and velocities. The inference receipt records
both the states played and the full probabilities behind them.

## Run the song and compare the takes

Use Python 3.14 or 3.15 and Julia 1.13.4. From the repository root:

```sh
julia --startup-file=no --project=vendor/gnn_research/rx -e 'using Pkg; Pkg.instantiate()'
python3.15 playback/run.py output/after-the-downbeat --observations playback/song.json
python3.15 playback/listen.py output/after-the-downbeat --embed
```

In the standalone source bundle, use `--project=playback/rx` in the
installation command. Open `listen.html` in a browser. Without `--embed`,
keep the media next to the page. The bundled page already embeds the audio
and MIDI. The player checks the receipt hashes before using any assets.
MIDI-only reruns can leave older audio on disk. The listener skips audio
that does not belong to the new receipt.

The earlier two-model cue fixture remains the default if you omit the input
flag. `--seed` changes the generated and sampled takes. `--uncoupled` makes
harmony and lead inference independent. `--without-melody` omits the lead.
`--midi-only` skips WAV synthesis. `--models` points to another directory
with the same GNN bindings.

## Infer from MIDI

Install the optional MIDI reader in your Python environment and run:

```sh
python3.15 -m pip install -r playback/requirements-midi.txt
python3.15 playback/run.py output/from-midi --midi output/after-the-downbeat/observed.mid
```

The adapter reads Standard MIDI File type 0 or 1 with ticks per quarter note,
a fixed quarter-note meter, and the first bar starting at tick zero. Use
channels 1 and 2 for bass and keys, 3 for the lead, and 10 for percussion.
The supplied models use 4/4 with 1–64 bars per file. Export tempo comes from
the selected harmony GNN. The adapter reads note onsets for cue extraction
and the renderer creates a new performance from templates.

The recognizers compare bass and keys pitch classes with the GNN voicings,
percussion timing with the drum template, and lead pitches with the note
vocabulary. Ties and absent cues become missing observations. The supported
input is a score aligned to this vocabulary and channel layout. This does
not provide audio transcription, general-purpose chord recognition,
arbitrary meter tracking, or preservation of source orchestration and
tempo automation.

## Model and verification

- [Harmony](models/harmony.gnn.md) defines chord priors and transitions,
  cue emissions, bass and keys voicings, meter, tempo, and accompaniment patterns.
- [Groove](models/groove.gnn.md) defines pocket dynamics and cue emissions,
  drum hits, and how pocket shifts timing and changes velocity.
- [Melody](models/melody.gnn.md) defines absolute lead pitches, note
  transitions, cue emissions, and the lead pattern.
- [Coupling](models/coupling.gnn.md) defines the compatibility factor
  over the harmony–melody Cartesian state. The combined transition
  normalizes over all destination pairs for each predecessor. The
  two cue likelihoods multiply and missing evidence contributes one.
  Groove is inferred independently and joins the other parts at rendering.

RxInfer runs a categorical chain for smoothing and single-bar updates
for causal filtering. The posterior sample uses the filtered beliefs and
transition probabilities to draw backward from the final bar. In coupled
mode the per-bar audible point estimate uses the maximum joint state.
The independent per-part marginals remain available in `inference.json`.
The runner stops if a native probability differs from the independent
forward–backward calculation by more than `1e-10`.

## Reproduce the synthetic benchmark

```sh
python3.15 -m unittest discover -s playback -v
python3.15 playback/evaluate.py output/recovery.json --coupling --worlds 32
```

The study scores hidden trajectories under clean cues, wrong labels, random
gaps and burst gaps. It uses accuracy, Brier score and log loss, and
bootstraps paired differences by world. The coupling comparison contains
both a compatible data generator and an independent negative control.
This is evidence about recovery under specified synthetic conditions.
It does not establish accuracy on recordings, real performances or
arbitrary MIDI libraries.

[RxInfer batch inference](https://docs.rxinfer.com/stable/manuals/inference/static/)
· [Mido Standard MIDI Files](https://mido.readthedocs.io/en/latest/files/midi.html)
