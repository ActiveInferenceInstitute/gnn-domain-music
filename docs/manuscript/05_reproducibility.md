# Reproduction and interpretation

## Held-out comparison

The preassigned contrast in [@fig:panel7] subtracts the mean for `delivery_control` from the mean for `emission_control` within matched worlds. The endpoints measure milliseconds of mean within-beat spread. The ordered ledgers retain ties and the scores of the alternative policies. Apparent differences across the opening figures and this comparison may reflect different environments or different outcome definitions.

![Mean milliseconds of mean within-beat spread across the held-out worlds. Lower values are preferred. The first two rows form the paired comparison.](figures/panel-7.png){#fig:panel7 width=94% fig-alt="milliseconds of mean within-beat spread. delivery control 9.5127, emission control 9.4969, fixed playback 12.771."}

## Evidence and proof scope

Use Python 3.14 or 3.15 from the repository root. Run `sh run.sh quick` for receipt integrity and two world replays. Run `sh run.sh evidence` to evaluate both environments and the earlier controls. The independent examples and proposed field checks are documented in `docs/generative.md`. The paired contrasts and their denominators are stored in `evidence/generative.json`. Join the two trial files on phase and seed. Each scenario defines a controlled population. The results cannot estimate variability across choices of simulator.

The versioned GNN reader [@gnnsoftware], ontology export [@ontologyvfive] and finite-law routines [@fepsoftware] are authenticated locally. The round-trip check binds the numerical settings and declared roles in `models/v2.gnn.md` to the experiment. A valid graph can still omit a causal dependency. The Lean module `formal/Domain.lean` states the assumptions of the mathematical results. Its proofs cover the stated identities and implications. Simulation accuracy, implementation fidelity and correspondence with observations require separate checks.

The separate comparison of experiments [@blackwell1953] prices a degraded report for logarithmic prediction. Its units are nats. Policy rankings under other losses require their own evaluation. The companion guide gives the derivations and the separate proofs. The implementation of each control remains in this repository. A local rendering environment and the separate proof environment are required only for those additional checks.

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

Use [the versioned source](https://github.com/ActiveInferenceInstitute/gnn-domain-music/tree/v2026.12.16) to reproduce the figures. The `exploratory` directory records the additional analysis. The [formal checks](https://github.com/ActiveInferenceInstitute/gnn-research/tree/v2026.12.16/formal/recovery-check) separate calculations on recorded scores from conditional statements proved in Lean. The earlier experiments retain their own labels, protocols and numerical checks.

## Authorship and AI assistance

Daniel Ari Friedman is the named author. Codex and Sol assisted with code, numerical analysis, formalization, literature review, figures and writing. This is a preprint. The computational checks do not constitute independent peer review.
