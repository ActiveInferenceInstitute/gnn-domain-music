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

All 50 copied files matched the workspace originals by SHA-256 at copy time.
The two `meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.{json,md}` files retain
the read-only diagnostic audit of the eight blocked screening entries plus
tracked Schubert D. 828; the frozen registry and proof engine are unchanged.
`data/claim_ledger.yaml` registers manuscript-facing numeric tokens that are
string-encoded in those artifacts (Mutopia PIDs, work catalog numbers,
LilyPond clock totals), interpreter versions, or derived totals; each entry
names the exact local artifact and field provenance.
