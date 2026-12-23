# Meter-gated tempo recovery and matrix dashboard

The rest-to-attack cue corrected a known tempo error in Schubert's D. 935/4
development excerpt. In the earlier D. 899/4 audit, a rest-induced cue
competed with the meter evidence and delayed the tempo change. The
[meter-gated GNN](models/tempo_gate.gnn.md) admits the cue only when both
edges of the hidden tempo run have two internally consistent visible
meter samples, and the signatures at those edges agree. A genuine change
or uncertain meter keeps the published tempo likelihood. The gate uses
witnessed score data. It leaves the capped note state path, pitches,
start and stop ticks, velocities, and meter events intact.

## Reproduce

From the repository root, with Python 3.14 or 3.15 and Julia 1.13.4:

```sh
python3.15 -m pip install -r playback/requirements-midi.txt
julia --startup-file=no --project=vendor/gnn_research/rx -e 'using Pkg; Pkg.instantiate()'
python3.15 real_midi/tempo_holdout/fetch.py --check
python3.15 -m coupled_midi.tempo_gate_benchmark output/tempo-gate
```

From the standalone bundle, use `--project=playback/rx` to install Julia
packages. The benchmark writes `listen.html`, five editable MIDI and WAV
takes per work, and the matrix evidence. The dashboard and its local
media run offline. Use `--midi-only` to skip audio synthesis.

The [frozen protocol](tempo-gate-protocol.json) pins code, model files,
source MIDI, and three seeds. The fresh public-domain Mutopia pieces
are distinct from all earlier cohorts. Each model sees the same
asymmetric masks. Repeated seeds are matched masks on each score, so
they are not independent musical works.

## Inspect the matrices while listening

Choose a work and take, then play, seek, or step through score pulses.
Each take has its own exact mapping from score ticks to playback time,
computed from its exported MIDI tempo map. Switching takes preserves
the score location. The matrix panel always shows the **meter-gated
model's** native graph.

| Matrix view | Values |
| --- | --- |
| Transition | The fixed native transition matrix, with previous states in columns and destination states in rows. |
| Emission | The actual two-row virtual-evidence matrix at the current pulse. The observed row supplies the score evidence. |
| Posterior | The native smoothed state probabilities, arranged as regime rows and tempo columns. |
| Cue-weighted transition | A derived view that multiplies each destination row of the native transition by the observed emission probability, then normalizes each column. |

The emissions and posteriors change with the pulse. The cue-weighted view
shows how local evidence tilts the fixed transition. Use the row inspector
or download the selected matrix for exact values. Each work also has its
full `matrix_trace.json` and `trace.json` next to the audio and MIDI.
Unchanged graphs reuse their already computed native RxInfer posterior
after an exact packet comparison. All reported native marginals are
checked with the same independent forward–backward oracle.

[RxInfer static inference](https://docs.rxinfer.com/stable/manuals/inference/static/)
· [Mutopia public-domain terms](https://www.mutopiaproject.org/legal.html)
