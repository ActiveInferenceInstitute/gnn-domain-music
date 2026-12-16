# Developer guide

[Project entry](../README.md) · [Model and event order](methods.md) · [Contribute](HANDOFF.md) · [Working agreement](../AGENTS.md)

Run the offline checks from the root with `PYTHON=python3.15 sh run.sh check` and `PYTHON=python3.14 sh run.sh check`. Git and a POSIX shell are required. The reference path works from this checkout alone. See [the paper](../paper/gnn-domain-music.pdf) and [the build guide](manuscript/README.md) for the separate rendering prerequisites. The [study descriptions](../studies/synthesis.md) explain the paired comparisons. Use `--sample` to select the dataset independently of the backend. The original control and its fixtures are documented below.

Verify the domain specification with `python3 experiment.py --check-model`. Generate the public and evaluator traces with `python3 experiment.py --config fixtures/small.json --seed 17 --output output/run-17.json`. Keep the two trace files paired when evaluating forecasts. Their shared model and configuration digests describe the experiment, and the evaluator's public hash identifies the corresponding output after the execution field is removed.

Run `python3 scripts/paper_data.py` from the root to regenerate the deterministic pilot. The restricted development seed set and the independent seed 17 replay have separate fields in the evidence. The old [reference control](../tests/expected.json) remains a distinct fixture.

## Reproduction and publication

[Study methods](methods.md) · [Paper and build instructions](manuscript/README.md) · [Release checklist](release.md) · [Pilot data](../evidence/pilot.json) · [Change log](../CHANGELOG.md)
