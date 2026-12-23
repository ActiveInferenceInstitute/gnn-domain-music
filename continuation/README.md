# Hearable State-Space Music Inference in RxInfer.jl — continuation manuscript

Standalone manuscript project rendered with the pinned
[docxology/template](https://github.com/docxology/template) tree:
commit `0fe518f39b79bd35e257d4f6ff518053d563a88a`, tree
`30248e8722ff73227b3c090829a57e913ef517f6`.

The revised continuation manuscript adds numbered definitions, propositions,
equations, tables and cross-format figures; 26 cited verified references; and
operational details of the repository integration while preserving every
negative finding and blocked LilyPond entry. No new DOI or GitHub release was
created.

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
- `docs/manuscript/99_references.md`, `references.bib` — references.
- `docs/manuscript/figures/` — ten deterministic PNG artworks (cover, three
  frontmatter plates and six body figures) plus `figure_registry.json`.
- `scripts/build_paper_figures_v2.py` — deterministic matplotlib generator
  reading frozen JSON evidence and writing the manuscript figures.
- `data/evidence/` — byte-identical frozen JSON artifacts from the eight
  continuation study output directories, including blocked-entry diagnostics.
- `data/claim_ledger.yaml` — provenance for derived totals, Python versions,
  work catalog numbers, Mutopia PIDs, and string-encoded clock quantities.

The manuscript contains 6 Definitions, 6 Propositions, 1 Axiom, 1 Remark, 8
numbered equations, 5 tables and 9 registered figures (plus the cover).

## Render and validate

From a clean committed revision in the repository root, use the wrapper with a
pinned Template checkout:

```bash
export TEMPLATE_ROOT=/absolute/path/to/pinned/template
# Optional when the locked renderer lives in another environment:
# export TEMPLATE_PYTHON=/absolute/path/to/template/.venv/bin/python
sh scripts/render-continuation.sh
```

The wrapper registers this directory as Template project
`working/gnn-domain-music-continuation`, copies figures to
`continuation/output/figures/`, writes rendered outputs under
`continuation/output/` (ignored by Git), and runs both stage 03 render and
stage 04 validation.

The final validation passed all 9 checks: PDF validation, Transmission
bookends, Enabled render outputs, Markdown validation, Output structure,
Figure registry, Evidence registry, Project design overlays, and Artifact
manifest. Outputs:

- `output/pdf/gnn-domain-music-continuation_combined.pdf` — 24 pages: cover
  page with title, subtitle, complete author block, date, and embedded cover
  artwork; three full-width frontmatter plates; abstract, numbered body
  sections, formal blocks, equations, six body figures, five tables and
  references.
- `output/web/index.html` — combined HTML plus twelve split section pages.
- `output/reports/` — validation report, rendered provenance receipt,
  artifact manifest, evidence registry summary, composition manifest.

After review, copy the final PDF and portable self-contained HTML to
`paper/continuation/` and update `paper/continuation/receipt.json`.

Tag `v2026.12.16` and the original paper DOI remain unchanged; no DOI or
release was assigned to this continuation.
