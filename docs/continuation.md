# Continuation program and manuscript

**Hearable State-Space Music Inference in RxInfer.jl**

Daniel Ari Friedman · Active Inference Institute · [ORCID 0000-0001-6232-9096](https://orcid.org/0000-0001-6232-9096) · [daniel@activeinference.institute](mailto:daniel@activeinference.institute)

[Read the continuation manuscript](../paper/continuation/continuation-manuscript.pdf) · [Offline HTML](../paper/continuation/continuation-manuscript.html) · [Manuscript source](../continuation/) · [Build receipt](../paper/continuation/receipt.json) · [Blocked-entry diagnostics](continuation-blockers.md)

This local continuation extends the published program with six fresh native RxInfer.jl studies (429 fresh native chains total) and a standalone template-rendered manuscript. The continuation is local-only on `main`; no new DOI has been assigned yet, and the released preprint DOI [10.5281/zenodo.25247867](https://doi.org/10.5281/zenodo.25247867) remains tied to the original paper.

## Continuation studies

| Layer | Branch commit | Study directory / code | Native chains | Key result |
| --- | --- | --- | ---: | --- |
| Learned weights | `b3c648c` | `coupled_midi/learned_weights*.py` | 189 | LOO nonnegative weights fix `schubert-d328*` 0/3→3/3; `schumann-op48-5` stays 1/3 |
| Multi-cut dwell | `98b288f` | `coupled_midi/multi_cut_dwell*.py` | 24 | 3-cut 52-state / 4-cut 40-state graphs; fixed dwell Schumann 3/3; path-dilution negative preserved |
| Meter-change proofs | `5fe8e80` | `coupled_midi/meter_change_*.py`, `real_midi/meter_change_proofs/` | — | 4/12 remaining LilyPond proofs verified with exact publisher MIDI clocks; 8 blocked |
| Long-dwell compression | `3612552` | `coupled_midi/long_dwell*.py`, `real_midi/long_dwell_challenge/` | 12 | 660→5 / 564→5 states (132×/112.8×); alias negative preserved |
| Onset-conditioned dwell | `7266b61` | `coupled_midi/conditioned_dwell*.py` | 36 | Path dilution fixed (Chopin p(true) 0.253→0.492); Schumann metric path-MAP 3/3; Chopin uniform 2/3 |
| Extended exit cues | `807982f` | `coupled_midi/extended_exit_cues*.py` | 72 | `chopin-op28-4-return` 0/3→3/3; `bach-bwv651` 0/3→3/3; `bach-bwv847` tradeoff preserved |
| Extended onset context | `0590923` | `coupled_midi/extended_onset_context*.py` | 96 | Nested sparse `atk8` fixes `schumann-op48-5` 1/3→3/3 and long-dwell Grieg/Naujalis 0/3→3/3 |

`main` is 24 commits ahead of `origin/main` at `05909237a0dce3aba199961c0a29e9146a211803` (tree `751e62ad68547d2b1e3509e05a60484cb00b23e3`); nothing in this stack has been pushed. Each study's frozen verification receipt is in the workspace release packet (`outputs/`).

## Preserved negatives and bounded claims

- Joint ten-feature onset weights regress `chopin-op28-4` to 1/3 and `schumann-op48-5` to 2/3; sparse training-only nested selection is the win.
- Under the uniform dwell prior, extended exit weights trade one `bach-bwv847` seed for two gains; the metric extended arm recovers BWV 847 3/3 but loses one BWV 651 seed; no single arm wins all four calibrated works.
- Pair-MAP and marginal-median decoders disagree on Chopin and Schumann.
- Conditioned multi-cut dwell still leaves Chopin seed 47 favoring the alias (`p=0.480`) under flat priors; metric prior over-smooths Chopin path-MAP to 0/3.
- Geometric onset hazards remain biased; flat telescoping hazards are required.
- Long-dwell base flat posterior near-tie is only resolved by externally trained `atk8` context; base flat remains a 0/3 negative.
- Eight of twelve LilyPond screening entries remain explicitly blocked (`still_unsupported_no_registered_proof`); see [the diagnostic attempt report](continuation-blockers.md). Schubert D. 828 is tracked separately as a 12/8 tremolo blocker.
- All evaluations use synthetic missingness on fixed public-domain excerpts with three seeds per work; seeds repeat a score and are not independent musical works. No recorded human performance data are used.

## Manuscript and verification

The manuscript source lives under [`continuation/`](../continuation/), with frozen study JSON evidence under `continuation/data/evidence/` and an explicit numeric claim ledger at `continuation/data/claim_ledger.yaml`. It was rendered with the pinned docxology/template commit `0fe518f39b79bd35e257d4f6ff518053d563a88a` (tree `30248e8722ff73227b3c090829a57e913ef517f6`).

- `paper/continuation/continuation-manuscript.pdf` — 11 pages: cover page with title, subtitle, complete author block, date and cover artwork; three frontmatter plates (graphical abstract, targeted negative fixes, long-dwell state compression); abstract, introduction, methods, results with three tables, discussion, reproducibility, references.
- `paper/continuation/continuation-manuscript.html` — self-contained offline edition derived from the template HTML with embedded images, full author block, and no scripts.
- Validation: all 9 stage-04 checks PASS (PDF, transmission bookends, enabled outputs, Markdown, output structure, figure registry, evidence registry, project design overlays, artifact manifest). Evidence registry: 86,529 facts, zero unsupported manuscript tokens.

Reproduce the render from a clean committed revision with a pinned Template checkout as `TEMPLATE_ROOT`:

```sh
export PYTHON=python3.15
sh run.sh check
TEMPLATE_ROOT=/absolute/path/to/dedicated/template sh scripts/render-continuation.sh
```

The render writes to `continuation/output/` (ignored by Git); refresh the tracked `paper/continuation/` copies and receipt only after reviewing the validation and provenance reports. A newer Template-derived PDF should be published only together with the correct assigned DOI metadata.
