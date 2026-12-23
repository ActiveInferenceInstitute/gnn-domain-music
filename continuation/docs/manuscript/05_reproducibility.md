# Reproducibility and local-only qualification

## Frozen revisions and runtime

The continuation stack is linear on local `main` at commit `05909237a0dce3aba199961c0a29e9146a211803` (tree `751e62ad68547d2b1e3509e05a60484cb00b23e3`), fast-forwarded from `3612552`, with branch layers `b3c648c` (learned weights), `98b288f` (multi-cut), `5fe8e80` (meter-change proofs), `3612552` (long-dwell), `7266b61` (onset-conditioned), `807982f` (extended exit) and `0590923` (extended onset context). The native runtime is Julia 1.13.4 with RxInfer 6.2.0. Protocols freeze source, model and regression inputs by SHA-256: learned-weights (`6c5a753c…`), multi-cut (`0fd876a0…`), long-dwell (`360a206c…`), conditioned-dwell (`1323b1dc…`), extended-exit-cues (`d888479c…`) and extended-onset-context (`4e6116ef…`), alongside untouched parent protocols for flat-prior, eight-bar and beyond-eight-bar studies.

## Local CI and byte identity

On final local `main`, `run.sh check` passed on Python 3.14 and 3.15; the full `coupled_midi` unittest discovery passed 150 of 150 tests on both Pythons; all six study preflights and meter-change proof registry verification passed on both Pythons (14 of 14 final readiness checks). Every follow-up study produced zero differences under recursive cross-Python diff, including rendered WAV and MIDI bytes in the long-dwell study. Independent audit receipts reproduce truth-poisoned packets, refit weights to zero delta, and bound native posterior errors.

## Artifacts and commands

Study directories under the workspace outputs tree carry `RESULTS.md`, frozen protocol JSON, `benchmark.json`, `statistics.json`, `native-audit.json`, `qualification.json` and `verification.json`; the continuation manuscript bundle adds illustrated HTML/PDF, portable ZIP archives and a SHA-256 manifest. Reproduction commands are recorded in each `RESULTS.md`. In brief, export `JULIA=/Volumes/GitVault/Local/tools/julia-1.13.4/bin/julia`, `JULIA_DEPOT_PATH=/Volumes/GitVault/Local/caches/julia-depot`, and `PYTHONPATH="$PWD/vendor:$PWD"`, then run each `python -m coupled_midi.<study>_benchmark` on Python 3.15 and 3.14, compare outputs with `diff -rq`, and run the matching audit script. The docxology/template renderer was built from pinned Template commit `0fe518f39b79bd35e257d4f6ff518053d563a88a` (tree `30248e8722ff73227b3c090829a57e913ef517f6`) [@friedman2026template].

Nothing was pushed to the remote; local `main` remains ahead of `origin/main` by 24 commits.
