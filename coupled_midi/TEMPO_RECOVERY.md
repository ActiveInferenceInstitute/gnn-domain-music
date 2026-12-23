# Recover masked tempo cuts and audition the matrices

The [boundary-aware tempo GNN](models/tempo_recovery.gnn.md) handles
a strong tempo difference between two witnessed plateaus. For a stable
meter with no admitted re-entry inside the gap, it treats the first
visible tempo pulse as rate evidence. A change at that pulse receives
less likelihood weight and any witness at that pulse is censored as a
timing cue. The decision uses the median of native change mass over
interior pulses, mixed with a uniform interior prior. Meter-change
windows and stable windows with an admitted interior cue retain the
previous gate's decisions.

The same capped MIDI notes and meter are reused. The displayed
transition matrix stays fixed. The actual virtual-emission and
posterior matrices can change on each pulse. In the dashboard,
play either tempo rendition and switch between the Meter gate and
Tempo recovery matrices. Each MIDI take has its own mapping from score
pulse to audio time. Selecting a matrix alone leaves the audio in place.

## Reproduce on public-domain publisher MIDI

Install Mido 1.3.3 with `playback/requirements-midi.txt` and instantiate
the pinned Julia 1.13.4 / RxInfer environment. In a standalone bundle,
use `julia --project=playback/rx -e 'using Pkg; Pkg.instantiate()'`.
In the repository, use `--project=vendor/gnn_research/rx`.

```sh
python3.15 real_midi/gate_challenge/fetch.py --check
python3.15 -m coupled_midi.tempo_recovery_benchmark output/gate-challenge
```

The gate challenge uses independent publisher transcriptions enrolled
before inference because their *visible masked cues* trigger gate
suppression. Benchmark activation additionally requires changed
likelihood rows and a native posterior difference over 1e-8 relative
to the capped model. The report separately records terminal-recovery
changes relative to the previous gate. Seeds repeat each excerpt; gate
activation enrichment intentionally targets this mechanism.

Run the separate prospectively activated edge cohort to exercise new
terminal-evidence packets relative to the previous meter gate:

```sh
python3.15 real_midi/recovery_challenge/fetch.py --check
python3.15 -m coupled_midi.tempo_edge_challenge output/edge-challenge
```

The edge runner checks the frozen corpus before inference and publishes
a result only when a changed terminal likelihood produces a distinct
native tempo posterior. The two fresh challenges measure different
mechanisms. Meter suppression is measured against capped re-entry;
terminal evidence is measured against the previous meter gate.

The prior Tempest and Chopin misses are development regressions. To
reproduce the actual listening takes and matrices for the missed masks:

```sh
python3.15 -m coupled_midi.tempo_recovery_benchmark output/tempest   --development --corpus real_midi/tempo_holdout --only-work tempest-1 --seeds 47
python3.15 -m coupled_midi.tempo_recovery_benchmark output/chopin   --development --corpus real_midi/tempo_holdout --only-work chopin-66 --seeds 29
```

To add a capped matrix sidecar for the gate challenge, using the exact
registered score masks and Julia environment:

```sh
python3.15 -m coupled_midi.capped_matrix_export output/gate-challenge \
  --corpus real_midi/gate_challenge
```

Open each output's `listen.html`, or use the bundled dashboard with
matching local audio and MIDI. Every score position in the graph uses
the same eighth-note axis as its output MIDI maps. Raw `matrix_*.json`
files expose actual native transition, emission, and rate-by-regime
posterior matrices for reproducible inspection. The cue-weighted
transition is a derived visualization.

[Mutopia public-domain terms](https://www.mutopiaproject.org/legal.html)
· [RxInfer static inference](https://docs.rxinfer.com/stable/manuals/inference/static/)
