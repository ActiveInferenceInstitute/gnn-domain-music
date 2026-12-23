# Duration-aware refinement and witnessed tempo re-entry

The refined model keeps the published coupled GNN as a comparison and
changes two parts of the inference and rendering pipeline.

- [Duration-aware attack and sustain](models/refined_attack.gnn.md)
  estimates a pooled transition prior and per-pitch transitions from
  adjacent *visible* cue pairs. RxInfer computes the note–opportunity
  marginals. A path decision values active cells and attacks separately,
  charges for unnecessary onsets and reattacks, and requires a note that
  starts in a gap to begin with a real attack state. It retains visible
  notes and can bridge a sustained note across missing cells.
- [Tempo re-entry](models/refined_tempo.gnn.md) gives the native tempo
  change regime positive evidence when visible voices re-enter after
  at least two observed rest pulses. The cue applies only inside a
  gap with stable, distinct visible tempo rates on either side. A rest
  pulse must have adequate lane coverage throughout. Missing cells
  alone do not establish silence.

Schubert's D.935/4 from the previous evaluation is a development
regression. The earlier model sometimes put the fast tempo on the last
eighth-note pulse before the visible re-entry. The refined model uses
the observed rest and attack to move the change when the evidence
supports it. The tempo graph, rather than an output-time timestamp
override, changes the posterior used to choose the boundary.

## Fresh evaluation

The [fresh corpus](../real_midi/fresh/README.md) contains four distinct
publisher MIDI editions excluded from both previous studies. The
[freeze manifest](refined-protocol.json) pins the score bytes, model
specifications, code, and seed list before scoring. All three methods
receive the same partial note-lane masks and asymmetric gap locations.
The fresh study reports attack precision, recall and F1, the count of
false attacks, active-note F1, tempo MAE, and recovery of real annotated
tempo changes. Three masks per score give matched stress cases on four
performances. The MP3 comparisons use a shared synth for all takes.

Run from the repository or standalone bundle root after installing
the dependencies described in [the coupled example](README.md).

```sh
python3.15 real_midi/fresh/fetch.py --check
python3.15 -m coupled_midi.refined_benchmark output/refined-fresh
```

For a reproduction of the known Schubert case:

```sh
python3.15 -m coupled_midi.refined_benchmark output/refined-schubert \
  --development --corpus real_midi/heldout --only-work schubert-d935-4
```

For score-aligned MIDI with explicitly marked missing data:

```sh
python3.15 -m real_midi.repair input.mid gaps.json output/refined --refined
```

## Conservative onset follow-up

The first fresh test retained attack gains and introduced extra false
attacks. The follow-up leaves the native duration and tempo inference in
place and adds a [guarded note decision](models/guarded_attack.gnn.md).
It charges more for starting a pitch in silence and rewards sustain
continuity only where visible boundary cues support it. It uses a
[separately frozen reserve cohort](../real_midi/reserve/README.md).
The first fresh corpus was available during guard calibration, so the
reserve supplies the independent measurement for that policy.

```sh
python3.15 real_midi/reserve/fetch.py --check
python3.15 -m coupled_midi.guarded_benchmark output/guarded-reserve
python3.15 -m real_midi.repair input.mid gaps.json output/guarded --guarded
```

## Published-onset cap

The [capped decision](models/capped_attack.gnn.md) keeps only masked
attack locations admitted by the published, rendered MIDI. It can reject
published proposals and alter sustain durations. A post-export check
verifies that the reimported candidate MIDI has no new masked attack cells.
This bounds false attacks by construction and can also remove true attacks;
measure both effects on the independently frozen
[audit cohort](../real_midi/audit/README.md).

```sh
python3.15 real_midi/audit/fetch.py --check
python3.15 -m coupled_midi.capped_benchmark output/capped-audit
python3.15 -m real_midi.repair input.mid gaps.json output/capped --capped
```

[RxInfer batch inference](https://docs.rxinfer.com/stable/manuals/inference/static/)
· [Mutopia public-domain terms](https://www.mutopiaproject.org/legal.html)
