# Continuation manuscript source

Rendered with the pinned docxology/template standalone manuscript contract
(commit `0fe518f`, tree `30248e8…`). The configuration defines the paper cover,
author block, frontmatter plates, keywords and formats. Figures live in
`figures/` with a registry record and are generated deterministically by
`scripts/build_paper_figures_v2.py` from frozen JSON under `data/evidence/`.
`data/claim_ledger.yaml` records provenance for derived totals, catalog
identifiers, interpreter versions and string-encoded clock quantities.

The manuscript is composed of `00_abstract.md`, three frontmatter plates
(`00a_plate.md`, `00b_plate.md`, `00c_plate.md`), seven numbered body sections
(`01_introduction.md` through `07_reproducibility.md`), and
`99_references.md` with `references.bib`. It contains 6 definitions, 6
propositions, 1 axiom, 1 remark, 8 numbered equations, 5 tables and 9
registered figures in addition to the cover artwork.

Build from the pinned Template checkout by linking this project under
`projects/working/continuation-paper` and running stage 03 render and stage 04
validation with PDF and HTML enabled. Copy `figures/*.png` and
`figure_registry.json` to `output/figures/` before rendering (the repository
wrapper `scripts/render-continuation.sh` performs this copy automatically).
