# Manuscript editing rules

Keep claims aligned with the frozen benchmark, audit and verification receipts.
Preserve negative findings and blocked proof entries. Use Pandoc citations only;
every citation key must resolve in `references.bib`. Do not fabricate metrics,
DOIs or output hashes. Render through the pinned Template checkout and keep the
validation reports with the outputs. Numeric claims in prose, captions and
figure alternative text must remain supported by `data/evidence/` and
`data/claim_ledger.yaml`; update the ledger when adding a new derived number.
Author formal blocks only as labelled fenced Divs (`.definition`,
`.proposition`, `.theorem`, `.lemma`, `.corollary`, `.axiom`, `.example`,
`.remark`) and reference them with `[@kind:label]`; never hand-number
definitions, propositions, equations, figures or tables. Regenerate derived statistics with `scripts/build_derived_statistics.py` after any benchmark change, and regenerate figures and `figures/figure_registry.json` with `scripts/build_paper_figures_v2.py` after any caption or alternative-text edit.
