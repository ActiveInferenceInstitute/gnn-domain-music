# Continuation manuscript source

Rendered with the pinned docxology/template standalone manuscript contract
(commit `0fe518f`, tree `30248e8…`). The configuration defines the paper cover,
author block, frontmatter plates, keywords and formats. Figures live in
`figures/` with a registry record and are generated deterministically by
`scripts/build_paper_figures_v2.py` from frozen JSON under `data/evidence/`
and manuscript source; the script also writes `figure_registry.json`.
`data/claim_ledger.yaml` records provenance for derived totals, catalog
identifiers, interpreter versions, test-suite counts and string-encoded clock
quantities.

The manuscript is composed of `00_abstract.md`, three frontmatter plates
(`00a_plate.md`, `00b_plate.md`, `00c_plate.md`), seven numbered body sections
(`01_introduction.md` through `07_reproducibility.md`), and
`99_references.md` with `references.bib`. It contains 36 auto-numbered formal
blocks (10 Definitions, 12 Propositions, 1 Theorem, 2 Lemmas, 3 Corollaries,
1 Axiom, 4 Examples, 3 Remarks), 17 numbered equations, 8 tables and 15
registered figures in addition to the cover artwork. All formal blocks are
authored as labelled fenced Divs and referenced by label; never write a
formal, equation, figure or table number by hand.

Build from the pinned Template checkout by linking this project under
`projects/working/continuation-paper` and running stage 03 render and stage 04
validation with PDF and HTML enabled. Copy `figures/*.png` and
`figure_registry.json` to `output/figures/` before rendering (the repository
wrapper `scripts/render-continuation.sh` performs this copy automatically).
