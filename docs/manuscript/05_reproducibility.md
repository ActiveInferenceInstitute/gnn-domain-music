# Reproducibility, provenance, and disclosure {#sec:reproducibility}

## Held-out comparison

The preassigned contrast in [@fig:panel7] subtracts the mean for `delivery_control` from the mean for `emission_control` within matched worlds. The endpoints measure milliseconds of mean within-beat spread and recovery latency in beats. The ordered ledgers retain ties and the scores of the alternative policies. Apparent differences across the opening figures and this comparison may reflect different environments or different outcome definitions.

![Held-out comparison across 128 matched synthetic worlds (lossy quartet): (A) mean within-beat spread in milliseconds and (B) mean recovery latency in beats for fixed playback, receipt-dated delivery control and emission-dated control. Bars show ±1.96 standard errors; the paired emission-minus-delivery contrast in spread is −0.01579 ms (paired SE 0.01222; 65 favorable, 49 adverse, 14 ties). Lower values are preferred.](figures/panel-7.png){#fig:panel7 width=94% fig-alt="Two-panel held-out comparison over 128 matched worlds. Panel A shows mean within-beat spread of 12.771 ms for fixed playback, 9.513 ms for receipt-dated delivery control and 9.497 ms for emission-dated control, with paired emission-minus-delivery difference -0.01579 ms (SE 0.01222; 65 favorable, 49 adverse, 14 ties). Panel B shows mean recovery latency of 7.625, 4.297 and 4.594 beats for the same arms."}

## Evidence and proof scope

Use Python 3.14 or 3.15 from the repository root. Run `sh run.sh quick` for receipt integrity and two world replays. Run `sh run.sh evidence` to evaluate both environments and the earlier controls. The independent examples and proposed field checks are documented in `docs/generative.md`. The paired contrasts and their denominators are stored in `evidence/generative.json`. Join the two trial files on phase and seed. Each scenario defines a controlled population. The results cannot estimate variability across choices of simulator.

The versioned GNN reader [@gnnsoftware], ontology export [@ontologyvfive] and finite-law routines [@fepsoftware] are authenticated locally. The round-trip check binds the numerical settings and declared roles in `models/v2.gnn.md` to the experiment. A valid graph can still omit a causal dependency. The Lean module `formal/Domain.lean` states the assumptions of the mathematical results. Its proofs cover the stated identities and implications. Simulation accuracy, implementation fidelity and correspondence with observations require separate checks.

The separate comparison of experiments [@blackwell1953] prices a degraded report for logarithmic prediction. Its units are nats. Policy rankings under other losses require their own evaluation. The companion guide gives the derivations and the separate proofs. The implementation of each control remains in this repository. A local rendering environment and the separate proof environment are required only for those additional checks.

## Evidence file map

[@tbl:evidence-map] maps the principal evidence records to the analyses and manuscript sections that consume them. The original controls, initial paired studies, independent validation, prospective replication, and exploratory grids have separate draw records and must be analyzed separately.

| Evidence record | Role in the manuscript | Generator or check |
|:---|:---|:---|
| `evidence/pilot.json` | Original development pilot, role probabilities, paired recovery and plates | `scripts/paper_data.py`; `run.sh evidence` |
| `evidence/robustness.json` | Matched cue sensitivity, seed omissions and cue win counts | `scripts/robustness.py` |
| `evidence/model-study.json` | Correction-gain sweep and Brier diagnostics | `scripts/model_study.py` |
| `evidence/extension.json` | Leader phase-target extension and bootstrap intervals | `scripts/extension.py` |
| `evidence/domain-check.json` | Packet-delay replay and no-delivery control | `scripts/domain_check.py` |
| `evidence/generative.json` | Held-out closed-loop comparison and microcase | `scripts/generative.py` |
| `evidence/report-market.json` | Priced degraded-report comparison | `scripts/report_market.py` |
| `evidence/acquisition.json` | Optional sensing control | `scripts/acquisition.py` |
| `evidence/primary.json`, `evidence/second.json` | Initial paired studies and posterior summaries | `sh run.sh study primary` and `sh run.sh study second`; `evidence/inference.json` |
| `evidence/validation-primary.json`, `evidence/validation-second.json` | Independent validation ledgers | `sh run.sh validate --all`; summary in `evidence/validation-summary.json` |
| `evidence/public-primary.json`, `evidence/public-second.json`, `evidence/public-summary.json` | Preregistered prospective replication ledgers and summaries | `sh run.sh round verify --all` |
| `exploratory/primary.json`, `exploratory/second.json`, `exploratory/margins.json` | Post hoc exploratory grids and omission counts | `exploratory/sensitivity.py`; `scripts/register.py` binds the records |

: Evidence records, their role in the manuscript, and the generator or verification command. All records are synthetic research fixtures; no human performance data are included. {#tbl:evidence-map}

## Replaying the paired studies

The GNN graph binds parameters and routes observations. Python operators implement the dynamics. For potential future readings, the policy enforces timed access. A valid graph alone cannot establish that timing is correct.

Run `sh run.sh full` to replay the controls and both studies. The identities in `formal/Paired.lean` have a separate Lean check. Implementation fidelity and empirical validity require additional evidence.

## Posterior replay

The paired inference record (`evidence/inference.json`) preserves the arm order, phase counts, predictive probabilities and seed-level shift summaries. The shared implementation uses the Python standard library. The distribution includes separately audited JAX and RxInfer runs, together with their software versions and numerical tolerances. Run `sh run.sh inference primary --sample historical` and repeat with `second`.

## Reproducing the independent comparison

Run the two independent experiments with `sh run.sh validate --all`. Use `sh run.sh study primary --backend jax` for a batched policy replay or `sh run.sh inference second --sample validation --backend rxinfer` for a fresh factor-graph fit. The study folders contain the protocol and random draw. The two validation ledgers and development diagnostics are stored separately. Mathematical obligations and their assumptions are indexed in `formal/obligations.json`.

The additional Lean checks address instant weight and transposed interval. The ontology bridge resolves the hidden state, observation and action roles. Outcome denotes the evaluator output in the executable study graph. The ontology bridge leaves that role undeclared.

## Public protocol and evidence

Access the [public repository](https://github.com/ActiveInferenceInstitute/gnn-domain-music). The paper uses simulated observations. The original controls, independent validation and prospective replication have different draw records and must be analyzed separately. Results include ties and adverse comparisons. The DOI on the cover identifies this preprint. The public repository retains a dated copy of the original reservation.

The [registration commit](https://github.com/ActiveInferenceInstitute/gnn-domain-music/tree/1ead0fabe0277023c367a506633330f7583f801e) fixes both protocols. Run `sh run.sh round verify --all` to regenerate the public paired ledgers. Select `--sample registered` for posterior inference. A separate JAX replay checks actions against the reference policy. RxInfer fits the decisive and conditional rates for each setting. A conditional rate with no decisive outcomes retains its prior.

## Sensitivity analysis and source access

Use [the versioned source](https://github.com/ActiveInferenceInstitute/gnn-domain-music/tree/v2026.12.23.1) to reproduce the figures. The `exploratory` directory records the additional analysis. The [formal checks](https://github.com/ActiveInferenceInstitute/gnn-research/tree/v2026.12.23.1/formal/recovery-check) separate calculations on recorded scores from conditional statements proved in Lean. The earlier experiments retain their own labels, protocols and numerical checks.

The registered figure inventory is `docs/manuscript/figures/figure_registry.json`; every figure is generated from the local evidence JSON by `scripts/illustrate.py` and checked for a white background, exact alternate text, and cross-format numbering by the offline audit. Display equations and formal blocks are labelled in source and numbered automatically by the renderer; the rendered PDF, web HTML, and offline HTML share the same numbering.

## Authorship and AI assistance

Daniel Ari Friedman is the named author. Codex and Sol assisted with code, numerical analysis, formalization, literature review, figures and writing. This is a preprint. The computational checks do not constitute independent peer review.
