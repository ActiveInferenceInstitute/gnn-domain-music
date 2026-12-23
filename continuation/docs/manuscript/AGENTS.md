# Manuscript editing rules

Keep claims aligned with the frozen benchmark, audit and verification receipts.
Preserve negative findings and blocked proof entries. Use Pandoc citations only;
every citation key must resolve in `references.bib`. Do not fabricate metrics,
DOIs or output hashes. Render through the pinned Template checkout and keep the
validation reports with the outputs. Numeric claims in prose must remain
supported by `data/evidence/` and `data/claim_ledger.yaml` (pinned by SHA-256
in the workspace manifest); update the ledger when adding a new number.
