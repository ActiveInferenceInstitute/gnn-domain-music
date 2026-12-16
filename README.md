# Timing and tonal inference in changing musical ensembles

**gnn-domain-music** · 10.5281/zenodo.25247867 (reserved) · daniel@activeinference.institute

[Manuscript source](docs/manuscript/) · [Reproduction](docs/release.md) · [Evidence](evidence/) · [Methods hub](https://github.com/ActiveInferenceInstitute/gnn-research)

This public baseline preserves the earlier synthetic experiments. Use `PYTHON=python3.15 sh run.sh check` from this directory. The same checks support Python 3.14. Numerical replay and full Lean verification have separate dependency requirements.

## Historical results and design notes

Earlier names and branch identifiers describe the original controls. Current work uses [main](https://github.com/ActiveInferenceInstitute/gnn-domain-music) and the [contribution guide](docs/HANDOFF.md).


## Independent validation

Edition 9 retains the earlier studies and adds independent generation and evaluation. The [summary](evidence/validation-summary.json) lists every new estimate and the source ledgers. Each stress observation shares a random label with its mechanism observation. All evidence is synthetic. The PDF identifiers remain reserved and unpublished.

~~~sh
PYTHON=python3.15 sh run.sh validate --all --quick
PYTHON=python3.14 sh run.sh validate --all
PYTHON=python3.15 sh run.sh study primary --backend reference
PYTHON=/path/to/jax/python sh run.sh study second --backend jax
PYTHON=python3.15 sh run.sh inference primary --backend rxinfer --prior 1
~~~

The last two commands use separately installed CPU JAX and Julia runtimes. RxInfer fits the validation counts. It runs additional controlled state filters for the applicable channels. Neither engine certifies the simulator. For the original sample use `sh run.sh study verify primary` or `sh run.sh inference primary --check`. See [proof obligations](formal/obligations.json), [the first validation study](studies/primary/validation.md) and [the second](studies/second/validation.md).


## Inference edition

[Posterior and shift estimates](evidence/inference.json) · [Shared method](vendor/gnn_research/METHODS.md)

Run the paired outcome model on each bound study. Use `--check` with the default half-shape priors. The final command needs a local CPU installation of JAX with float64 support.

```sh
PYTHON=python3.15 sh run.sh inference primary --check
PYTHON=python3.14 sh run.sh inference second --check
PYTHON=python3.15 sh run.sh inference second --prior 1
PYTHON=/path/to/jax/python sh run.sh inference primary --backend jax
```

## Domain edition

### Tempo forecasting under delayed and missing cues

Does emission-aware cue weighting improve period forecasts across delay, cue loss and tempo shocks?

[Design](studies/primary/discussion.md) · [Model](studies/primary/model.gnn.md) · [Operators](studies/primary/operators.py) · [Settings](settings/primary.json) · [Results](evidence/primary.json)

### Harmonic inference after modulation

Can discounting old pitch-class evidence improve tonal-center estimates after unannounced modulation?

[Design](studies/second/discussion.md) · [Model](studies/second/model.gnn.md) · [Operators](studies/second/operators.py) · [Settings](settings/second.json) · [Results](evidence/second.json)

## Reproduce locally

Use Python 3.14 or 3.15 and Git. Run only trusted repositories. The study runner imports the local Python components. Each study has its own controls and units.

```sh
export PYTHON=python3.15
sh run.sh quick
sh run.sh check
sh run.sh full
sh run.sh study plan second
sh run.sh study verify primary
python3.15 examples/trace.py second
```

Quick verifies the ledgers and samples endpoints. Full runs all 640 new matched worlds and the earlier ledger. `sh run.sh study run primary --receipt output.json` writes a new receipt. The GNN graph specifies hidden episodes, observations, decisions and evaluator scores. Some operators implement conditional release inside the policy. Review that code to check which observations are visible. Mechanism and stress share seeds.

[Manuscript](docs/manuscript/README.md) · [Paired theorems](formal/Paired.lean) · [Research context](studies/synthesis.md) · [Identity](domain.json)

The vendored executor extends the Apache-2.0 gnn-execute release at `65fb8f3da3825cd998daac574016e7ea00710b6d`. Shared research methods come from gnn-research. Rebuild records with the companion compiler and the pinned Core reader. Outcome is an application evaluator extension.

## Earlier controls and provenance

The following historical descriptions retain initial study identifiers and proposals. No publication or remote deployment is implied.

Ensemble music and conducting

## Generative edition

Read the [study protocol](docs/generative.md) and [shared methods](vendor/gnn_research/METHODS.md). Run `sh run.sh quick` for a local integrity check and two replays. Use `sh run.sh evidence` for the full experiment and tests on Python 3.14 or 3.15. The independent study, reserved DOI and synthetic evidence are unpublished. The earlier controls below remain available.


**Who leads when the tempo changes?**

Forecast the next onset of each partner in a simulated duet, then a quartet. Three filters use the same score-indexed stream of own onsets and delayed partner observations. A separate evaluator measures onset error and recovery from a single-player timing impulse.

[Experiment methods](docs/methods.md) · [Developer guide](docs/README.md) · [Domain GNN model](models/ensemble-timing.gnn.md) · [Implementation handoff](docs/HANDOFF.md)

Run `python3 scripts/model_study.py` to [isolate the effect of forecast gain](evidence/model-study.json). Cues improve the categorical role score in each simulated performance, yet full reliance on the shared reference reverses the observed duet timing benefit.

## Replay the ensemble experiment

```sh
sh run.sh
python3 experiment.py --config fixtures/small.json --seed 17 --output output/run-17.json
```

Use Python 3.14 or newer from the Git checkout. The [fixture](fixtures/small.json) runs 32 beats at each ensemble size. It injects 60 ms of phase delay on beat 12 and changes the leader and score tempo at beat 17. The public JSON records the local views and forecasts. The sibling `output/run-17.evaluator.json` holds playback and scores. Use `--without-cues` with a distinct output path for the matched cue ablation.

The [development pilot](evidence/pilot.json) contains results for seeds 0–9. Regenerate it with `python3 scripts/paper_data.py`. Forecasts leave the simulated playback intact, so recovery measures the oscillator world. The project uses synthetic timing and has no recorded performance data.

## Replay the v1 control

```sh
python3 reference.py
```

The original two-step passive filter checks the [v1 GNN digest](models/reference.gnn.md) against its stored parser record and emits one `gnn-research/reference-v1` JSON object. The [expected reference output](tests/expected.json) follows from enumerating four latent paths for late and then aligned entries.

[Agent instructions](AGENTS.md) · [Citation](CITATION.cff) · [License](LICENSE)

## Follow-up analysis

Do informative role cues consistently reduce next-onset prediction error?

Cues raised true-leader probability in all 20 performances, but lowered timing error in 7 of 10 duets and 1 of 10 quartets. The matched seeds share a synthetic clock, role switch, and delay design.

Regenerate just this [analysis](evidence/robustness.json) with `sh run.sh robustness`. The [calculation](scripts/robustness.py) and [tests](tests/test_robustness.py) accompany the results. Run `sh run.sh evidence` for both the original pilot and the follow-up. Use `git diff --exit-code -- evidence` to check the regenerated records.

## Independent research edition

**Forecasting Onsets and Leadership in Delayed Musical Ensembles**

Cue symbols improved leader probabilities, while switching had similar next-onset error to symmetric correction in this matched development pilot. The forecasts never modify simulated playback and the pilot contains no human performance data.

[Methods](docs/methods.md) · [Read or build the manuscript](docs/manuscript/README.md) · [Measured inputs](evidence/pilot.json) · [Future deposit](docs/release.md)

```sh
mkdir -p output
sh run.sh check
sh run.sh experiment --config fixtures/small.json --seed 17 --output output/run-17.json
sh run.sh evidence
# After setting up the pinned renderer
sh run.sh paper
```

This is a local draft. Organization links to planned projects describe destinations. No sibling checkout is required for the local study.

## Publication review

[Manuscript source and build](docs/manuscript/README.md) · [Model experiment](scripts/model_study.py) · [Detailed results](evidence/model-study.json)

Can cues improve role estimates without improving the forecasts they inform?

Cues reduced categorical Brier loss in 20 of 20 performances. With correction disabled the paired onset differences vanished at both sizes. Only the forecast gain changed. Playback, cue probabilities and delay are fixed.

Regenerate the model analysis with `sh run.sh model`. Run `sh run.sh evidence` to rebuild the study records and `sh run.sh check` for the independent checks. Both reading editions use the same numbered displays. See [release notes](docs/release.md) before citing this unreleased draft.

## Publication edition and independent checks

The additional experiment is **Quartet onset error under cue visibility**. [Read the claim register](docs/claims.md) alongside the [machine-readable measurements](evidence/extension.json). The sixth figure displays this comparison. Use the following commands from the repository root with Python 3.14 or 3.15.

```sh
python3 scripts/extension.py
python3 -I -S scripts/integration.py
PYTHON=python3 sh run.sh check
```

[Integration evidence](evidence/integration.json) is derived from the [locked extracts](integration/sources.json). The included sources and licenses permit the numerical checks without a network connection. The original v1 measurements continue to use their frozen reader. The publication checks apply a separate, explicit annotation overlay. Unmapped local roles stay visible. The program’s separate Lean package documents the exact statements, dependency setup and proof audit.

Equations use stable labels, and the renderer assigns numbers to labeled definitions, propositions and examples. Refer to their labels in prose. The PDF and portable HTML are checked together before delivery. All images originate from the study's drawing code on white canvases.

### Rebuilding the validated renderer

Use a dedicated checkout of docxology/template at `12312ca8697d00a375b902d3e7a8867c4e3e3781`. Before running the render commands, apply `scripts/validation.patch` from this repository with `git apply --index` in that checkout and commit the staged changes locally. The paper builder checks for source tree `a926c272c2ecc1e93a66f886ad8de2033c505ce7`. The patch adds exact numbered-block lookup and retains the sign of typographical minus characters during evidence checks. This copy is sufficient regardless of upstream acceptance. Never apply this patch to the study itself.

## Domain assumptions and independent checks

Run `python3 scripts/domain_check.py` to regenerate [the domain study](evidence/domain-check.json). Read [the proof notes](formal/README.md) with [the claim register](docs/claims.md). Run `sh run.sh evidence` to recompute the full set of reports, run the tests and compare the working tree with the stored evidence using `git diff --exit-code -- evidence`.

Run `python3 -I -S scripts/report_market.py` to compare a final observation with a corrupted copy. The [finite comparisons](evidence/report-market.json) give exact decision errors and witnesses for the channel comparison. Logarithmic losses use floating point. See the manuscript for the assumptions that separate this exercise from the main comparison.
