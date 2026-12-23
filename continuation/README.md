# Hearable State-Space Music Inference in RxInfer.jl — continuation manuscript

Standalone manuscript project rendered with the pinned
[docxology/template](https://github.com/docxology/template) tree:
commit `0fe518f39b79bd35e257d4f6ff518053d563a88a`, tree
`30248e8722ff73227b3c090829a57e913ef517f6`.

## Manuscript source

- `docs/manuscript/config.yaml` — title, subtitle, date, cover image/alt,
  frontmatter plates, full author block (name, affiliation, email, ORCID),
  publication metadata, keywords, and enabled PDF + HTML formats.
- `docs/manuscript/00_abstract.md` — abstract.
- `docs/manuscript/00a_plate.md`, `00b_plate.md`, `00c_plate.md` — graphical
  abstract, targeted negative fixes, and long-dwell state compression plates.
- `docs/manuscript/01_introduction.md` … `05_reproducibility.md` — body.
- `docs/manuscript/99_references.md`, `references.bib` — references.
- `docs/manuscript/figures/` — four 2112×1120 PNG artworks, figure registry.
- `data/evidence/` — byte-identical frozen JSON artifacts from the eight
  continuation study output directories.
- `data/claim_ledger.yaml` — provenance for derived totals, Python versions,
  work catalog numbers, Mutopia PIDs, and string-encoded clock quantities.

## Render and validate

From a clean checkout of the pinned Template tree, link this project under
`projects/working/continuation-paper`, then run stage 03 and stage 04:

```bash
export ENABLE_PDF=1 ENABLE_HTML=1 ENABLE_SLIDES=0 ENABLE_DOCX=0 ENABLE_EPUB=0
export SOURCE_DATE_EPOCH=$(git -C /path/to/continuation-paper log -1 --format=%ct)
python scripts/pipeline/stage_03_render.py --project working/continuation-paper --skip-manuscript-hydration
python scripts/pipeline/stage_04_validate.py --project working/continuation-paper
```

The final validation passed all 9 checks: PDF validation, Transmission
bookends, Enabled render outputs, Markdown validation, Output structure,
Figure registry, Evidence registry, Project design overlays, and Artifact
manifest. Outputs:

- `output/pdf/continuation-paper_combined.pdf` — 11 pages: cover page with
  title, subtitle, complete author block, date, and embedded cover artwork;
  three full-width frontmatter plates; abstract, introduction, methods,
  results with three tables, discussion, reproducibility, references.
- `output/web/index.html` — combined HTML plus ten split section pages.
- `output/reports/` — validation report, rendered provenance receipt,
  artifact manifest, evidence registry summary, composition manifest.

All work is local-only; nothing was pushed to any remote.

## Repository layout and render script

In the parent repository this source lives at `continuation/`; use the parent
wrapper from a clean committed revision:

```bash
export TEMPLATE_ROOT=/absolute/path/to/pinned/template
# Optional when the locked renderer lives in another environment:
# export TEMPLATE_PYTHON=/absolute/path/to/template/.venv/bin/python
sh scripts/render-continuation.sh
```

The wrapper registers this directory as Template project
`working/gnn-domain-music-continuation`, writes outputs under
`continuation/output/` (ignored by Git), and runs both stage 03 render and
stage 04 validation. After review, copy the final PDF and portable HTML to
`paper/continuation/` and update `paper/continuation/receipt.json`.
