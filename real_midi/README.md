# Recovering public-domain polyphonic MIDI

This example uses three publisher-provided Mutopia transcriptions with
overlapping piano notes and genuine score changes. The untouched full MIDI
files, hashes, edition credits, and default excerpt bounds are in
[the corpus](corpus/provenance.json).

| Transcription | Excerpt evidence |
| --- | --- |
| Beethoven, *Pathétique*, first movement | The Grave to Allegro boundary changes both tempo and time signature. |
| Bach, Toccata in F-sharp minor, BWV 910 | A 4/4 to 6/8 boundary. |
| Schumann, *Träumerei* | Expressive tempo annotations around a ritardando. |

Mutopia labels all three editions Public Domain and describes that label
as a contributor dedication. The source MIDI files are symbolic score
transcriptions. [Mutopia licensing](https://www.mutopiaproject.org/legal.html)

## GNN state-space models

- [Polyphony](models/polyphony.gnn.md) uses a silent, attack, or sustain
  state per pitched track, channel, and pitch on a sixteenth-note grid.
  Visible octave activity and neighboring observed measures supply soft
  evidence for missing cells. Chords are concurrent active lanes.
- [Tempo](models/tempo.gnn.md) uses a sticky categorical log-BPM chain with
  local and global jumps, and noisy evidence from MIDI tempo annotations
  on an eighth-note grid.
- [Meter](models/meter.gnn.md) infers a time signature and cyclic measure
  phase on the eighth-note grid. Visible time signatures and evidence of
  concurrent note attacks update the signature–phase posterior.

The runner compiles probabilities and relative cue weights from the GNN
parameters into finite chains. Gaussian and accent cue likelihoods are
compiled into categorical virtual evidence, which preserves their relative
values across hidden states. RxInfer runs batch smoothing, with results
checked against an independent forward–backward recursion. Each reported
native probability is within the public-score audit threshold of 1e-6.

## Score new numeric traces

Use [the pulse scorer](scoring.py) for new analyses. It assigns each tempo
or meter change to the first scheduled sample at or after the source tick,
capped at the final frame. At 384 ticks per quarter and two samples per
quarter, a change at tick 3168 uses the visibility flag at 3264. Its
matching window and tick error still use 3168.

Each scored change carries its zero-based `reference_frame`. The paired
statistics use this index directly because the displayed tick may be rounded.
Archived trials without a frame index retain their original scoring convention.

From the repository root, run `python3.15 -m real_midi.scoring < trial.json`.
The input is a single JSON object with `detail`, `targets` and `ppq`, as in
[the synthetic examples](test_scoring.py). Supply `steps_per_quarter` if
the pulse grid differs from the published two samples per quarter. The
command reads numeric frames and prints the two sets of metrics and
single-trial counts. For paired analyses, import `metrics`, `target_recovery`
and `pooled` from `real_midi.scoring`. Keep trials from different profiles
separate when pooling.

The reproduction command below and the registered coupled benchmarks pin
the original [study scorer](study.py). It uses the preceding frame for
off-grid changes. Its mask counts and reference grid ticks can therefore
differ from the new scorer. Preserve the archived reports and label any
rescoring separately. A summary without the original frame masks cannot
establish corrected counts.

## Reproduce the study

Use Python 3.14 or 3.15, Mido 1.3.3, and Julia 1.13.4. From the repository root:

```sh
python3.15 -m pip install -r playback/requirements-midi.txt
julia --startup-file=no --project=vendor/gnn_research/rx -e 'using Pkg; Pkg.instantiate()'
python3.15 real_midi/corpus/fetch.py --check
python3.15 real_midi/study.py output/public-midi
```

In the standalone bundle, install Julia dependencies with
`--project=playback/rx`. Open `output/public-midi/listen.html` after the run.
Each work has the source excerpt, degraded input, and recovered MIDI,
along with audio and a grid-level trace. The renderer follows each take's
own tempo map and uses the same built-in piano timbre. Both degraded and
recovered note tracks use the same quantized rendering and
visible-evidence velocity estimates.

The benchmark applies two types of missingness to the same source
excerpts. Dropout independently removes cells. Change gaps hide blocks of
tempo or meter evidence around pinned source changes and mask selected
note lanes. The degraded baseline treats missing note cells as silence and
uses the most recent visible tempo or meter. Scores focus on masked cells.
They include note attack and active-frame F1, onset timing for matched
attacks, tempo MAE, exact meter accuracy, and source-change matches within
one quarter note. Mask seeds repeat each excerpt. These are matched tests
of synthetic missingness applied to real MIDI, with three fixed excerpts.

## Repair another source

Create a JSON gap map using half-open intervals in the input file's ticks.
Only include intervals for data known to be missing.

```json
{"notes": [[4608, 4992]], "tempo": [[4224, 4992]], "meter": [[4224, 4992]]}
```

```sh
python3.15 real_midi/repair.py input.mid gaps.json output/repaired
```

This mode accepts synchronous type 0 or 1 PPQ MIDI. Missing notes can be
estimated for pitches with surviving evidence in their track and channel.
The repair command retains exact source note timing, velocity and clock
events outside the marked gaps. Reconstructed notes use the sixteenth-note
grid and reconstructed clock cues use the eighth-note grid. The mark's
boundaries also delimit which reconstructed events the exporter inserts.
Pedals, controller gestures, percussion repair, and arbitrary program
automation are outside these models. The input adapter preserves
simultaneous voices and each take is an editable type-1 Standard MIDI File.
Clips must fit the GNN's declared frame and lane limits.

[RxInfer static inference](https://docs.rxinfer.com/stable/manuals/inference/static/)
· [Standard MIDI Files](https://mido.readthedocs.io/en/latest/files/midi.html)
