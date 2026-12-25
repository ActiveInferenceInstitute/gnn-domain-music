# Continuation program and manuscript

**Hearable State-Space Music Inference in RxInfer.jl**

Daniel Ari Friedman · Active Inference Institute · [ORCID 0000-0001-6232-9096](https://orcid.org/0000-0001-6232-9096) · [daniel@activeinference.institute](mailto:daniel@activeinference.institute)

[Read the continuation manuscript](../paper/continuation/continuation-manuscript.pdf) · [Offline HTML](../paper/continuation/continuation-manuscript.html) · [Manuscript source](../continuation/) · [Build receipt](../paper/continuation/receipt.json) · [Blocked-entry diagnostics](continuation-blockers.md)

This continuation extends the published program with six fresh native RxInfer.jl studies (429 fresh native chains total) and a standalone template-rendered manuscript. The continuation program and additive proof extensions I–III were integrated without force-push through PR #5 (`10937cef6f373c706039249b14928bcca1634b88`), PR #4 (`930ee7567be1aa5139d3fab3f191f08d0a327acb`), PR #6 (`463ad295d30098ea84552643f05b1bbfb015c67c`), PR #7 (`932898a5cb93d9552b23d69273b5e09ad167dde9`), PR #8 (`45e65f5dc70315471bf7eb28198bc2d6992ef146`) and PR #10 (`3a6a22d57408f1584784b86edf84d17b7e5a7770`, tree `6643ee962cda6532934b8a326a92dfb79a18e19f`). The published continuation edition is archived on Zenodo at [DOI 10.5281/zenodo.25579147](https://doi.org/10.5281/zenodo.25579147) (concept record 25579146) and attached to [GitHub release v2026.12.23](https://github.com/ActiveInferenceInstitute/gnn-domain-music/releases/tag/v2026.12.23). The original paper DOI [10.5281/zenodo.25247867](https://doi.org/10.5281/zenodo.25247867) and tag `v2026.12.16` remain tied to the earlier publication.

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

The frozen study stack was qualified at `05909237a0dce3aba199961c0a29e9146a211803` (tree `751e62ad68547d2b1e3509e05a60484cb00b23e3`) before non-force integration; all continuation files are present on current `main`. Each study's frozen verification receipt remains in the workspace release packet (`outputs/`).

## Proof extensions I–III (2026-12-23)

Additive proof extension I promotes the separately tracked Schubert D. 828 (PID 1549) with an exact publisher MIDI clock match (60 → 120 → 90 BPM at 0 → 3 → 561 quarters, total 567 quarters; 94 full 12/8 body bars and a 3-quarter silent pickup) while leaving the frozen parent registry and proof engine unchanged.

Additive proof extension II promotes all four Chopin Op. 25/2 editions (PID 757): each is constant 2/2 with a 1-quarter pickup and 69 full bars (277 quarters total), all linear voices measure 277 quarters, and the grace-attached `2=10` tempo event is modeled by LilyPond's documented MIDI grace rule (grace MIDI length = 1/4 of actual duration; actual grace = 1/3q under 2/3 tuplet; MIDI length = 1/12q), giving performed position `806/3 - 1/12 = 3223/12q`, within 0.005208q of publisher MIDI 268.578125q. All 16 tempo events per edition match within tolerance.

Additive proof extension III promotes both Chopin Op. 10/5 editions (PID 926) with split witnesses: the 2/4 global and combined note voices validate 85 full bars (170q), while the `MIDIdynamik` control voice supplies 40 tempo directives matching all 41 publisher MIDI tempo events (max quarter error 0.0, max BPM error 0.0002).

Combined result: **10/12 screening entries verified, 2/12 blocked** (Saint-Saëns Op. 94, Schubert D. 965), plus tracked Schubert D. 828 verified; **11 total verified proof entries**. Parent and extensions I/II/III registries and engines remain byte-identical. See `continuation/real_midi/meter_change_proofs_extension_iii/`, `continuation/coupled_midi/meter_change_extension3.py`, and release-packet `meter-change-proof-extension-iii/` receipts.

## Preserved negatives and bounded claims

- Joint ten-feature onset weights regress `chopin-op28-4` to 1/3 and `schumann-op48-5` to 2/3; sparse training-only nested selection is the win.
- Under the uniform dwell prior, extended exit weights trade one `bach-bwv847` seed for two gains; the metric extended arm recovers BWV 847 3/3 but loses one BWV 651 seed; no single arm wins all four calibrated works.
- Pair-MAP and marginal-median decoders disagree on Chopin and Schumann.
- Conditioned multi-cut dwell still leaves Chopin seed 47 favoring the alias (`p=0.480`) under flat priors; metric prior over-smooths Chopin path-MAP to 0/3.
- Geometric onset hazards remain biased; flat telescoping hazards are required.
- Long-dwell base flat posterior near-tie is only resolved by externally trained `atk8` context; base flat remains a 0/3 negative.
- Two of twelve LilyPond screening entries remain explicitly blocked (`still_unsupported_no_registered_proof`): Saint-Saëns Op. 94 and Schubert D. 965, now recorded as explicit out-of-scope research limitations in the [blocker table](continuation-blockers.md#blocker-table-final-212-screening-entries), each with its exact unsupported metric/tempo construct and [structured diagnostic](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.md) ([JSON](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.json)). Additive proof extension I verifies tracked Schubert D. 828, extension II verifies all four Chopin Op. 25/2 editions via the grace-aware MIDI clock model, and extension III verifies both Chopin Op. 10/5 editions via split meter/tempo witnesses, leaving all prior registries and engines unchanged.
- All evaluations use synthetic missingness on fixed public-domain excerpts with three seeds per work; seeds repeat a score and are not independent musical works. No recorded human performance data are used.

## Manuscript and verification

The manuscript source lives under [`continuation/`](../continuation/), with frozen study JSON evidence under `continuation/data/evidence/`, deterministic derived statistics in `continuation/scripts/build_derived_statistics.py` (writing `data/evidence/derived-statistics/derived-statistics.json`), deterministic figure generation in `continuation/scripts/build_paper_figures_v2.py`, and an explicit numeric claim ledger at `continuation/data/claim_ledger.yaml`. The published edition was rendered with the pinned docxology/template commit `0fe518f39b79bd35e257d4f6ff518053d563a88a` (tree `30248e8722ff73227b3c090829a57e913ef517f6`).

- `paper/continuation/continuation-manuscript.pdf` — 42 pages: cover page with title, subtitle, complete author block, date and a distinct dark editorial cover illustration; page 2 a comprehensive seven-panel graphical abstract; three frontmatter plates including targeted negative fixes and long-dwell state compression; abstract; numbered related work with a comparative positioning table; formal setting with 36 auto-numbered formal blocks across eight kinds (10 definitions, 12 propositions, 1 theorem, 2 lemmas, 3 corollaries, 1 axiom, 4 examples, 3 remarks), 19 numbered equations and a formal witness table and map; methods with a study-design matrix, a six-study audit map and exact three-seed uncertainty equations; results with 9 tables and 16 registered figures, including paired seed-level statistics, exact Clopper–Pearson intervals, an eight-panel additive-layer proof atlas and decoder-divergence evidence; discussion with a four-threat validity analysis; reproducibility and repository integration; and 44 cited verified references.
- `paper/continuation/continuation-manuscript.html` — self-contained offline edition derived from the template HTML with embedded images, full author block, and no scripts.
- Validation: all 9 stage-04 checks PASS (PDF, transmission bookends, enabled outputs, Markdown, output structure, figure registry, evidence registry, project design overlays, artifact manifest). Evidence registry: 100,468 facts, zero unsupported manuscript tokens. The figure generator also synchronizes `figure_registry.json` from manuscript captions and alternative text.

Reproduce the render from a clean committed revision with a pinned Template checkout as `TEMPLATE_ROOT`:

```sh
export PYTHON=python3.15
sh run.sh check
TEMPLATE_ROOT=/absolute/path/to/dedicated/template sh scripts/render-continuation.sh
```

The render writes to `continuation/output/` (ignored by Git); refresh the tracked `paper/continuation/` copies and receipt only after reviewing the validation and provenance reports. This edition is published on Zenodo with DOI `10.5281/zenodo.25579147` and on GitHub as release `v2026.12.23`; the original paper DOI and `v2026.12.16` tag remain unchanged.
