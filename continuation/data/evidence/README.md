# Frozen study evidence

These JSON artifacts are byte-identical copies of the frozen continuation
study outputs from the workspace `outputs/` tree dated 2026-12-22. They are
placeholder-free source records used by the docxology/template evidence
registry to validate numeric claims in `docs/manuscript/`.

| Copied directory | Workspace source |
| --- | --- |
| `learned-weights-study/` | `outputs/learned-weights-study/*.json` |
| `multi-cut-dwell-study/` | `outputs/multi-cut-dwell-study/*.json` |
| `meter-change-proofs/` | `outputs/meter-change-proofs/*.json` |
| `long-dwell-study/` | `outputs/long-dwell-study/*.json` |
| `conditioned-dwell-study/` | `outputs/conditioned-dwell-study/*.json` |
| `extended-exit-cues-study/` | `outputs/extended-exit-cues-study/*.json` |
| `extended-onset-context-study/` | `outputs/extended-onset-context-study/*.json` |
| `stack-qualification/` | `outputs/stack-qualification/*.json` |

All 63 copied files matched the workspace originals by SHA-256 at copy time.
The two `meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.{json,md}` files retain
the read-only diagnostic audit of the eight blocked screening entries plus
tracked Schubert D. 828. The `meter-change-proof-extension/` directory adds
the additive proof extension I receipts: tracked D. 828 is promoted with an
exact publisher-MIDI clock match while the frozen parent registry and proof
engine remain unchanged, and four Chopin Op. 25/2 parser probes were narrowed
to a publisher-MIDI tempo-event mismatch. The `meter-change-proof-extension-ii/`
directory adds extension II receipts promoting all four Chopin Op. 25/2
editions via the grace-aware MIDI clock model while preserving parent and
extension I registries/engines byte-identically. The
`meter-change-proof-extension-iii/` directory adds extension III receipts
promoting both Chopin Op. 10/5 editions via split meter/tempo witnesses while
preserving all prior registries/engines byte-identically.
`data/claim_ledger.yaml` registers manuscript-facing numeric tokens that are
string-encoded in those artifacts (Mutopia PIDs, work catalog numbers,
LilyPond clock totals), interpreter versions, or derived totals; each entry
names the exact local artifact and field provenance.

## Derived statistics artifact

`derived-statistics/derived-statistics.json` is generated deterministically by
`scripts/build_derived_statistics.py` from the frozen benchmark rows (its
`source_files` block records their SHA-256 digests). It contains exact 95%
Clopper–Pearson intervals for three-seed recovery counts, paired seed-level
mean differences, and exact two-sided sign-flip randomization p-values. It is
a derived audit artifact rather than a new experiment and reproduces
byte-for-byte on Python 3.14 and 3.15.
