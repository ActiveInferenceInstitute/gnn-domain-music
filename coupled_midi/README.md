# Coupled recovery of missing note attacks and tempo changes

The earlier public-MIDI benchmark found that independent pitch lanes could
bridge sustained notes but missed attacks in long gaps. Its tempo chain
also missed several abrupt changes. This example compares the published
baseline with two coupled state-space models on four held-out Mutopia MIDI
files.

## GNN models and RxInfer execution

- [Coupled attack](models/attack.gnn.md) augments each pitched lane's
  silent, attack, and sustain states with a quiet or onset-opportunity
  state. Peer-lane attacks supply a cue for that opportunity. On masked
  cells, coattacks estimated from paired visible cells and repetitions
  at the estimated measure period supply additional evidence. The
  attack decoder makes its miss/false-positive tradeoff explicit.
- [Coupled tempo boundary](models/tempo_boundary.gnn.md) augments
  log-BPM states with a steady or change regime. The meter-posterior
  change and a contrast of visible onset density inform that regime.
  Exact visible tempo anchors join the initial candidate set. The decoder
  uses the native change posterior to place an abrupt step between
  stable observed rates. Other gaps use the posterior log-tempo mean.

Both stages run categorical RxInfer chains. The published meter inference
runs first and supplies distributions to the two coupled chains. Pitch
lanes share visible evidence and a meter estimate. Their hidden note
posteriors do not feed back into other lanes or into the meter. Every
native marginal is audited against independent forward–backward
recursion. Time-signature estimates use the same first-stage result in
both systems.

## Run

Install the optional MIDI reader and the pinned Julia environment first.
From the repository root:

```sh
python3.15 -m pip install -r playback/requirements-midi.txt
julia --startup-file=no --project=vendor/gnn_research/rx -e 'using Pkg; Pkg.instantiate()'
python3.15 real_midi/heldout/fetch.py --check
python3.15 -m coupled_midi.benchmark output/coupled-heldout
```

In the standalone bundle, use `--project=playback/rx` in the Julia
installation command. Open the result's `listen.html` next to its
media. Compare the source, same corrupted input, published-baseline
reconstruction, and coupled reconstruction. Use `--midi-only` to skip
WAV rendering.

For an incoming MIDI file with gaps marked in source ticks, the existing
repair command offers the same coupled inference:

```sh
python3.15 -m real_midi.repair input.mid gaps.json output/coupled-repair --coupled
```

## Held-out protocol

The comparison uses revision `456b91195d31ec897d4fdd4a36e68c0b8a22f8af`
as its baseline. A preliminary run used only the earlier Beethoven,
Bach and Schumann excerpts. The new corpus consists of four different
works by Mozart, Lutkin and Schubert. The [source registration](../real_midi/heldout/README.md)
records the selection and exact publisher files. The
[freeze record](protocol.json) binds the GNN and evaluation source bytes
used for the held-out run.

Both systems see the same masked data. Two-quarter windows hide source
changes, with centers shifted by a quarter or half quarter. Clock
annotations and note lanes outside the masks remain evidence. Changes are
scored against the original event ticks, including off-grid events, with
one quarter-note tolerance and compatibility at each side of the change.
The scorecard also includes masked attack and active-note F1, BPM MAE,
and unmatched tempo jumps of at least 5 BPM. This is a fixed-excerpt
comparison over three masks per work using synthetic missingness on real
MIDI. Seeds do not provide independent musical works.

Both reconstructed MIDI versions use the same grid and synth. Note attacks
and tempo are audible. Meter changes remain editable in the MIDI tempo
track and are included in the scoring receipts.

[RxInfer batch inference](https://docs.rxinfer.com/stable/manuals/inference/static/)
· [Mutopia public-domain terms](https://www.mutopiaproject.org/legal.html)
