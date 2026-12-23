# Timing and tonal inference in changing musical ensembles

[Read the paper](paper/gnn-domain-music.pdf) · [Manuscript source](docs/manuscript/) · [Reproduce the work](docs/release.md) · [Evidence](evidence/) · [Contribute](docs/HANDOFF.md) · [Source on main](https://github.com/ActiveInferenceInstitute/gnn-domain-music/tree/main)

Daniel Ari Friedman · Active Inference Institute · [daniel@activeinference.institute](mailto:daniel@activeinference.institute)

**Preprint** · [DOI 10.5281/zenodo.25580694](https://doi.org/10.5281/zenodo.25580694) · [Concept DOI 10.5281/zenodo.25247866](https://doi.org/10.5281/zenodo.25247866) · [Source release v2026.12.23.1](https://github.com/ActiveInferenceInstitute/gnn-domain-music/tree/v2026.12.23.1) · [Zenodo record 25580694](https://zenodo.org/records/25580694) · [alphaXiv AI Track discussion](https://www.alphaxiv.org/abs/2612.timing-tonal-inference-musical-ensembles) · [Exploratory analysis](exploratory/) · [Offline HTML](paper/gnn-domain-music.html)

For software citations, use the [GNN release index](https://github.com/ActiveInferenceInstitute/.github/blob/main/standards/gnn-releases.md) and the [core archive](https://doi.org/10.5281/zenodo.25306355). For an exact replay, follow the original engine revisions recorded with each result. The calendar date groups releases and does not override those pins.

## Continuation manuscript

[Hearable State-Space Music Inference in RxInfer.jl](paper/continuation/continuation-manuscript.pdf) · [Offline HTML](paper/continuation/continuation-manuscript.html) · [Manuscript source](continuation/) · [Study summary, negatives and blockers](docs/continuation.md)

Six continuation studies add learned symbolic onset/exit weights, multi-cut and onset-conditioned dwell graphs, meter-change-aware LilyPond proofs, long-dwell state compression, and extended multi-scale exit/onset context (429 fresh native RxInfer.jl chains). The published continuation manuscript (42 pages) develops 36 auto-numbered formal blocks across eight kinds (10 definitions, 12 propositions, 1 theorem, 2 lemmas, 3 corollaries, 1 axiom, 4 examples, 3 remarks), 19 numbered equations, 9 tables, 16 registered figures, and 44 cited verified references. It adds a distinct editorial cover illustration, a comprehensive seven-panel graphical abstract, a comparative related-work synthesis, formal decoder analysis with empirical divergence evidence, hazard/dilution geometry, a cross-study audit map, exact three-seed statistics (Clopper–Pearson intervals and paired sign-flip randomization tests), and a threats-to-validity analysis. The version of record is archived on Zenodo at [DOI 10.5281/zenodo.25579147](https://doi.org/10.5281/zenodo.25579147) and attached to [GitHub release v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-music/releases/tag/v2026.12.23). Additive proof extension I promotes tracked Schubert D. 828, extension II promotes all four Chopin Op. 25/2 editions via a grace-aware MIDI clock model, and extension III promotes both Chopin Op. 10/5 editions via split meter/tempo witnesses, bringing the combined proof layer to 10/12 screening entries verified and 2 blocked plus D. 828 verified while keeping frozen prior registries/engines unchanged.

## Listen to state-space inference

[Run the playable models](playback/README.md) to infer chords, lead notes, and rhythmic pocket from cue sequences or score-aligned MIDI. Compare five playable takes in an offline listening page, export editable Standard MIDI, and reproduce the synthetic recovery study.

## Recover public-domain polyphonic MIDI

[Run the public-score example](real_midi/README.md) to infer missing polyphonic notes, tempo, and meter on publisher-supplied Mutopia MIDI. Compare the source, degraded input, and recovered performance and export editable MIDI.

## Compare coupled recovery on held-out scores

[Run the coupled benchmark](coupled_midi/README.md) to measure missing note attacks and tempo changes against the published public-MIDI baseline on four different works. Listen to four matched takes per excerpt and download their editable MIDI files.

## Refine note duration and tempo re-entry

[Run the fresh held-out comparison](coupled_midi/REFINED.md) to benchmark duration-aware note decisions and witnessed-rest tempo cues against both published models.

## Listen to tempo inference and inspect the matrices

[Run the meter-gated comparison](coupled_midi/TEMPO_GATE.md) for synchronized MIDI-derived audio, editable exports, and a time-varying RxInfer matrix dashboard.

## Recover tempo at the edge of a missing interval

[Run the gate-activation challenge](coupled_midi/TEMPO_RECOVERY.md) to compare native tempo inference and audible MIDI recovery on fresh, prospectively selected public-domain scores.

[Inspect single-anchor tempo recovery](coupled_midi/TEMPO_ANCHOR.md) to trace an engraved score through MIDI note cells and the pulse-specific GNN and RxInfer matrices.

[Recover an intermediate tempo plateau](coupled_midi/TEMPO_PLATEAU.md) with ordered publisher playback cues and RxInfer change-time estimates.

[Recover a temporary tempo change and return](coupled_midi/TEMPO_RETURN.md) from an unplaced publisher tempo sequence and matched MIDI evidence.

[Place a tempo excursion using its score duration](coupled_midi/TEMPO_RETURN_TIMING.md) and compare synchronized MIDI takes with the native timing matrices.

[Recover off-quarter tempo changes](coupled_midi/TEMPO_RETURN_PHASE.md) from verified score phase and show the exact native A/B matrices.

[Evaluate off-quarter phase on fresh scores](docs/manuscript/offquarter_supplement.md) with an ordered native dwell model and an illustrated evidence companion.

[Disambiguate starts that share quarter phase](docs/manuscript/bar_phase_supplement.md) with a verified longer score cycle and native matrix A/B.

[Resolve tempo starts a whole bar apart](docs/manuscript/score_cycle_supplement.md) with a verified two-bar score coordinate and playable native A/B.

[Resolve tempo starts two bars apart](docs/manuscript/four_bar_supplement.md) with a verified longer score-clock residue and native A/B.

[Resolve tempo starts four bars apart](docs/manuscript/eight_bar_handoff.md) with an eight-bar score cue, zero-preserving RxInfer message passing and an offline score-to-matrix A/B.

## Tempo forecasting under delayed and missing cues

Does emission-aware cue weighting improve period forecasts across delay, cue loss and tempo shocks?

Discount a delivered cue by elapsed beats since its emission instead of its delivery. The score measures the error in the predicted next beat period in milliseconds. Lower raw scores are better.

[Design](studies/primary/discussion.md) · [GNN model](studies/primary/model.gnn.md) · [Operators](studies/primary/operators.py) · [Settings](settings/primary.json) · [Earlier results](evidence/primary.json) · [Validation results](evidence/validation-primary.json)

## Harmonic inference after modulation

Can discounting old pitch-class evidence improve tonal-center estimates after unannounced modulation?

Discount older diatonic compatibility evidence to adapt to a modulation. The score measures the fraction of chord events assigned the wrong tonal center. Lower raw scores are better.

[Design](studies/second/discussion.md) · [GNN model](studies/second/model.gnn.md) · [Operators](studies/second/operators.py) · [Settings](settings/second.json) · [Earlier results](evidence/second.json) · [Validation results](evidence/validation-second.json)

Both studies use paired synthetic worlds. Keep their units separate. Each policy acts on the observations it can access by the decision deadline. The evaluator can use hidden states when scoring those choices. A tied score can arise even when the actions differ.

[Research context](studies/synthesis.md) · [Formal assumptions](formal/README.md) · [Shared methods](https://github.com/ActiveInferenceInstitute/gnn-research) · [Independent checks](https://github.com/ActiveInferenceInstitute/gnn-benchmarks)

## Run the offline checks

Use Python 3.14 or 3.15, Git and a POSIX shell. Run the commands from the repository root. Only execute trusted local study components.

```sh
export PYTHON=python3.15
sh run.sh quick
sh run.sh check
PYTHON=python3.14 sh run.sh check
```

## Compare the same sample across engines

Choose `primary` or `second` and specify the sample explicitly. The `historical` ledgers contain the original study runs. The `validation` ledgers use an independent generator and evaluator. The `registered` sample belongs to the subsequent public protocol. Run its full verification after the corresponding draw and evidence have been committed.

```sh
PYTHON=python3.15 sh run.sh round verify --all
sh run.sh inference primary --sample registered --backend reference
sh run.sh inference second --sample validation --backend reference
sh run.sh inference primary --sample historical --backend reference
```

For the optional native checks, keep the same study and sample. Use a configured CPU JAX environment with 64-bit precision. RxInfer requires Julia and its pinned project dependencies. Install them before an offline run.

```sh
PYTHON=/path/to/jax/bin/python sh run.sh inference primary --sample registered --backend jax
PYTHON=python3.15 sh run.sh inference primary --sample registered --backend rxinfer
```

Compare only estimates that share the same labels, observation rules and prior. The two settings within a sample reuse worlds. Compute the change within each matched world before estimating its uncertainty. These simulations require separate empirical validation.

## Replay the earlier studies

```sh
sh run.sh study plan second
sh run.sh study verify primary
sh run.sh validate --all --quick
sh run.sh full
python3.15 examples/trace.py second
```

The earlier paired studies each use 64 development worlds and 128 worlds in each of two evaluation settings. The [validation summary](evidence/validation-summary.json) covers 512 fresh labels per study under each setting. Preserve the old ledgers when comparing new implementations.

## Earlier controls and reproduction notes

[Study protocol](docs/generative.md) · [Shared methodology](vendor/gnn_research/METHODS.md) · [Claims](docs/claims.md) · [Build the paper](docs/manuscript/README.md) · [License](LICENSE)

The original controls retain their historical model names and file identifiers. The new study protocols use separate records. The [developer guide](docs/README.md) covers the original fixtures.

**Who leads when the tempo changes?**

Forecast the next onset of each partner in a simulated duet, then a quartet. Three filters use the same score-indexed stream of own onsets and delayed partner observations. A separate evaluator measures onset error and recovery from a single-player timing impulse.

[Experiment methods](docs/methods.md) · [Developer guide](docs/README.md) · [Domain GNN model](models/ensemble-timing.gnn.md) · [Implementation handoff](docs/HANDOFF.md)

Run `python3 scripts/model_study.py` to [isolate the effect of forecast gain](evidence/model-study.json). Cues improve the categorical role score in each simulated performance, yet full reliance on the shared reference reverses the observed duet timing benefit.

### Replay the ensemble experiment

```sh
sh run.sh
python3 experiment.py --config fixtures/small.json --seed 17 --output output/run-17.json
```

Use Python 3.14 or newer from the Git checkout. The [fixture](fixtures/small.json) runs 32 beats at each ensemble size. It injects 60 ms of phase delay on beat 12 and changes the leader and score tempo at beat 17. The public JSON records the local views and forecasts. The sibling `output/run-17.evaluator.json` holds playback and scores. Use `--without-cues` with a distinct output path for the matched cue ablation.

The [development pilot](evidence/pilot.json) contains results for seeds 0–9. Regenerate it with `python3 scripts/paper_data.py`. Forecasts leave the simulated playback intact, so recovery measures the oscillator world. The project uses synthetic timing and has no recorded performance data.

### Replay the v1 control

```sh
python3 reference.py
```

The original two-step passive filter checks the [v1 GNN digest](models/reference.gnn.md) against its stored parser record and emits one `gnn-research/reference-v1` JSON object. The [expected reference output](tests/expected.json) follows from enumerating four latent paths for late and then aligned entries.

[Agent instructions](AGENTS.md) · [Citation](CITATION.cff) · [License](LICENSE)

### Follow-up analysis

Do informative role cues consistently reduce next-onset prediction error?

Cues raised true-leader probability in all 20 performances, but lowered timing error in 7 of 10 duets and 1 of 10 quartets. The matched seeds share a synthetic clock, role switch, and delay design.

Regenerate just this [analysis](evidence/robustness.json) with `sh run.sh robustness`. The [calculation](scripts/robustness.py) and [tests](tests/test_robustness.py) accompany the results. Run `sh run.sh evidence` for both the original pilot and the follow-up. Use `git diff --exit-code -- evidence` to check the regenerated records.

Reproduce the model comparison with `sh run.sh model`. Use `sh run.sh robustness` for sensitivity analysis. The [extension](evidence/extension.json), [integration checks](evidence/integration.json) and [assumption checks](evidence/domain-check.json) record different parts of the audit. Read the [public baseline and citation notes](docs/release.md) before interpreting them.
