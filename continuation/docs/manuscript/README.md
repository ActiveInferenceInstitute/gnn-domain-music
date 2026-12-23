# Continuation manuscript source

Rendered with the pinned docxology/template standalone manuscript contract.
The configuration defines the paper cover, author block, frontmatter plates,
keywords and formats. Figures live in `figures/` with a registry record.
Frozen study JSON evidence is copied byte-identically under `data/evidence/`,
and `data/claim_ledger.yaml` records provenance for derived totals, catalog
identifiers, interpreter versions and string-encoded clock quantities.

Build from the pinned Template checkout (commit `0fe518f`, tree `30248e8…`) by
registering this project under `projects/working/` and running stage 03 render
and stage 04 validation with PDF and HTML enabled.
