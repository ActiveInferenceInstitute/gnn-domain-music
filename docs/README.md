# Developer guide

[Project entry](../README.md) · [Model and event order](methods.md) · [Implementation handoff](HANDOFF.md) · [Working agreement](../AGENTS.md)

Run the offline gate with `PYTHON=python3.12 sh run.sh` and `PYTHON=python3.13 sh run.sh`. The gate discovers both the v1 controls and domain tests. No dependencies, setup credentials, sibling clones or recorded performances are required.

Verify the domain specification with `python3 experiment.py --check-model`. Generate the public and evaluator traces with `python3 experiment.py --config fixtures/small.json --seed 17 --output output/run-17.json`. Keep the two trace files paired when evaluating forecasts. Their shared model and configuration digests describe the experiment, and the evaluator's public hash identifies the corresponding output after the execution field is removed.

Run `python3 scripts/paper_data.py` from the root to regenerate the deterministic pilot. The restricted development seed set and the independent seed 17 replay have separate fields in the evidence. The old [reference control](../tests/expected.json) remains a distinct fixture.

## Reproduction and publication

[Study methods](methods.md) · [Paper and build instructions](manuscript/README.md) · [Release checklist](release.md) · [Pilot data](../evidence/pilot.json) · [Change log](../CHANGELOG.md)
