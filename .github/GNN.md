# Generalized Notation Notation

The [reader pin](gnn-pin.json) in `.github/gnn-pin.json` targets [v6.0.0](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/574a43ed25670d52e1e6c0a8418ab25cb2f47041) at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`. The local module hashes in [binding.json](../models/binding.json) cover the parser subset used here.

From this repository with the exact upstream checkout available, run

```sh
python3 -I bind.py ../Generalized_Notation_Notation
```

For an intentional parameter edit, run the same command with `--write`, inspect the [record](../models/record.json) diff and recompute the independent expected values before editing tests. The `reference` job in `.github/workflows/ci.yml` exercises offline replay, not the upstream parser. A parsed equation is documentation until a tested adapter implements it. The complete pipeline and other backends have separate qualification requirements.
