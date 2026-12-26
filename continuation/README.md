# Hearable State-Space Music Inference in RxInfer.jl — continuation manuscript

Standalone manuscript project rendered with the pinned
[docxology/template](https://github.com/docxology/template) tree:
commit `0fe518f39b79bd35e257d4f6ff518053d563a88a`, tree
`30248e8722ff73227b3c090829a57e913ef517f6`.

This expanded continuation edition adds a complete auto-numbered formal
architecture (36 formal blocks across eight kinds and 19 numbered equations),
a comparative related-work synthesis, a threats-to-validity analysis, decoder
analysis with an empirical divergence figure, a hazard/dilution geometry
figure, a cross-study audit map, a comprehensive additive-layer proof atlas,
and a deterministic figure-registry synchronizer. Every negative finding and
blocked LilyPond entry is preserved. Published with Zenodo DOI `10.5281/zenodo.25579147` and GitHub release `v2026.12.23`.

## Manuscript source

- `docs/manuscript/config.yaml` — title, subtitle, date, cover image/alt,
  frontmatter plates, full author block (name, affiliation, email, ORCID),
  publication metadata, keywords, and enabled PDF + HTML formats.
- `docs/manuscript/00_abstract.md` — abstract.
- `docs/manuscript/00a_plate.md`, `00b_plate.md`, `00c_plate.md` — graphical
  abstract, targeted negative fixes, and long-dwell state compression plates.
- `docs/manuscript/01_introduction.md` … `07_reproducibility.md` — numbered
  body sections (Introduction; Related work; Formal setting and notation;
  Methods; Results; Discussion; Reproducibility and repository integration).
- `docs/manuscript/99_references.md`, `references.bib` — 44 cited verified
  references drawn from 45 BibTeX entries (one legacy entry is uncited).
- `docs/manuscript/figures/` — sixteen deterministic registered PNG artworks
  (three frontmatter plates, two formal-section figures, two methods figures,
  and eight results figures) plus `cover.png` and `figure_registry.json`,
  which is synchronized from manuscript caption and alternative-text
  declarations by the figure script.
- `scripts/build_paper_figures_v2.py` — deterministic matplotlib generator
  reading frozen JSON evidence and manuscript source; it writes every figure
  and `figure_registry.json`.
- `scripts/build_derived_statistics.py` — deterministic standard-library
  derivation of exact Clopper–Pearson intervals, paired seed differences and
  sign-flip randomization p-values into `data/evidence/derived-statistics/`.
- `data/evidence/` — byte-identical frozen JSON artifacts from the eight
  continuation study output directories, including blocked-entry diagnostics
  and additive meter-change proof extension I/II/III receipts
  (`meter-change-proof-extension/`, `meter-change-proof-extension-ii/`,
  `meter-change-proof-extension-iii/`).
- `data/claim_ledger.yaml` — provenance for derived totals, Python versions,
  work catalog numbers, Mutopia PIDs, test-suite counts, and string-encoded
  clock quantities.

The manuscript contains 10 Definitions, 12 Propositions, 1 Theorem,
2 Lemmas, 3 Corollaries, 1 Axiom, 4 Examples, 3 Remarks, 19 numbered
equations, 9 tables and 16 registered figures (plus the cover).

## Render and validate

From a clean checkout of the pinned Template tree, link this project under
`projects/working/gnn-domain-music-continuation`, then run stage 03 and stage 04:
```bash
export ENABLE_PDF=1 ENABLE_HTML=1 ENABLE_SLIDES=0 ENABLE_DOCX=0 ENABLE_EPUB=0
export SOURCE_DATE_EPOCH=$(git -C /path/to/gnn-domain-music-continuation log -1 --format=%ct)
python scripts/pipeline/stage_03_render.py --project working/gnn-domain-music-continuation --skip-manuscript-hydration
python scripts/pipeline/stage_04_validate.py --project working/gnn-domain-music-continuation
```

All nine validation checks must pass: PDF validation, Transmission bookends,
Enabled render outputs, Markdown validation, Output structure, Figure
registry, Evidence registry, Project design overlays, and Artifact manifest.
Outputs:

- `output/pdf/gnn-domain-music-continuation_combined.pdf` — cover page with
  title, subtitle, complete author block, date, and embedded cover artwork;
  three full-width frontmatter plates; abstract, numbered body sections,
  auto-numbered formal blocks, equations, body figures, nine tables and
  references. The tracked manuscript copy is
  `paper/continuation/continuation-manuscript.pdf`.
- `output/web/index.html` — combined HTML plus split section pages.
- `output/reports/` — validation report, rendered provenance receipt,
  artifact manifest, evidence registry summary, composition manifest.

## Repository integration

The source lives in the parent repository at `continuation/`; rendered
artifacts live at `paper/continuation/`. The initial continuation integration
was merged through PR #5 (`10937cef6f373c706039249b14928bcca1634b88`) and green
PR #4 (`930ee7567be1aa5139d3fab3f191f08d0a327acb`); subsequent manuscript and
proof-extension integrations reached public `main` at
`3a6a22d57408f1584784b86edf84d17b7e5a7770` (tree
`6643ee962cda6532934b8a326a92dfb79a18e19f`) through PRs #6, #7, #8 and #10.
Use the parent wrapper from a clean committed revision:

```bash
export TEMPLATE_ROOT=/absolute/path/to/pinned/template
sh scripts/render-continuation.sh
```

The wrapper registers this directory as Template project
`working/gnn-domain-music-continuation`, writes outputs under
`continuation/output/` (ignored by Git), and runs both stage 03 render and
stage 04 validation.

This continuation edition is published on Zenodo with DOI
`10.5281/zenodo.25579147` and on GitHub as release `v2026.12.23`. Existing
tag `v2026.12.16` and the original paper DOI remain unchanged.
