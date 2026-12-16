# Shared generative methods 2.0.0

The canonical implementation lives under gnn-research/packages. A consumer carries a source snapshot under vendor, including the same contract tests. The lock lists every file digest and two shared Lean sources. Edit the canonical implementation and use its release tool to export a new snapshot. A matching digest establishes byte identity. External review is still needed to assess scientific adequacy and common authorship.

## Run locally

Use Python 3.14 or 3.15 and a POSIX shell. The core has no third-party Python dependency. Select the executable with PYTHON=python3.15. No command needs a network connection. From a repository root run

    sh run.sh quick
    sh run.sh simulate
    sh run.sh evidence
    sh run.sh profile

The quick path checks local content locks, every trial key, paired summaries, a hand-checkable example and the first world in each environment. The simulation path reruns both environments. The evidence path repeats the earlier controls and executes the full tests. Lean and typesetting prerequisites are described separately. The profile path prints wall and process seconds, peak resident bytes and evidence size. Python 3.15 sampling can also be run with

    export PYTHONPATH="$PWD/packages:$PWD/vendor:$PWD"
    python3.15 -m profiling.sampling run --mode cpu --collapsed -o /tmp/gnn-sample.txt -m gnn_research.profiling

## Compose a study

1. Provide SPEC, world(seed, scenario) and microcase() in scripts/generative.py. The Design validator requires a named baseline, comparison, optimization direction, estimand, unit, limitation, two regimes and numerical parameters. A declared exhaustive seed roster disables sampling errors.
2. Use runtime.rng(seed, process, clock, entity) for each environmental stream. Index stochastic opportunities by physical identity. A policy consuming a different number of draws must leave other policies' worlds unchanged. An available_at time controls access. Unreleased events cannot update policy state.
3. Finite Kernel rows are distributions conditional on the current state. The inference module predicts then conditions on symbols dated to their emission time. Replay handles late arrivals. Missing at random is encoded by None. Informative missingness must be an explicit symbol. Gaussian updates take variances.
4. The decision module offers finite-horizon, without-replacement experiment planning with an explicit stopping action. Costs and losses use the same units. Tie-breaking favors stopping, then lexical order. The separate epistemic objective uses cost minus weighted expected information gain in nats. It equals a log-risk reduction only for calibrated inference and commensurate units. Domain-specific utility may select a different action.
5. Return scores and recovery measurements alongside separate public and truth records. These are post-run audit records. Code separation and leakage tests determine what an action could use. Neither a public key name nor a valid parser run proves an information boundary.
6. Declare application parameters and roles in models/v2.gnn.md and integration/annotations.json. The authenticated GNN reader, serializer and ontology bridge check round trips, axes, parameter dictionaries and term resolution. Domain code owns transition and emission semantics.
7. To create reviewed inputs, set PYTHONPATH as above, run python3.15 -I -S scripts/integration.py --record, then python3.15 -m gnn_research.simulation --record. Inspect changes before accepting them. The default replay refuses to rewrite observations. A SHA-256 transport digest is a content check, never an independent estimator.

## Interpretation

The standard allocation uses seeds 1000–1063 for development and 50000–50127 for shifted evaluation. Each difference is proposal minus baseline on one matched world. Standard errors use the sample standard deviation of these differences divided by the square root of the number of worlds. The unit is the independent world. Within-world passengers, steps or workers are dependent. Save rows to eleven significant digits and summarize those values. Exact ties refer to those retained values. A held-out scenario tests transport to one specified environment. No population sampling, prospective registration or empirical calibration is implied.

The evidence directory contains generative.json (contract and summaries), trials.jsonl (public record) and evaluator.jsonl (hidden state and losses). Join the two ordered ledgers on phase and seed. Use docs/generative.md for the study-specific interpretation, assumptions and scope. The shared finite-channel comparisons under integration and report_market import the pinned upstream FEP Formal routines. Mathematical results use exact real arithmetic. Their assumptions need separate verification in each application.

## Inference across paired conditions

In the newer studies the development seeds are 10000 through 10063. Both mechanism and stress use 60000 through 60127. Keep one paired vector per seed. Its first coordinate is the proposed score minus the baseline score, negated for minimization tasks. Positive means better. The second coordinate is the raw proposed recovery value minus baseline. Interpret its sign using the domain's definition.

The probability model separates the chance of a decisive comparison from the chance that the proposal wins given a decisive comparison. The two Bernoulli probabilities have independent symmetric beta priors. Supply a positive shape with `--prior` to examine sensitivity. All ties leave the second posterior unchanged. Predictive probabilities refer to a fresh draw from the stipulated simulation regime. They cannot establish a population effect.

`paired_inference.py` calculates moments of the Bayesian bootstrap for score and recovery jointly. A Dirichlet vector of unit shapes reweights the seed labels. Subtract conditions within seed before computing moments. This retains covariance without combining unrelated units across studies. The conditional distribution on observed labels cannot assign mass to unseen rare outcomes. A constant sample gives zero dispersion even when the generating law might permit other values.

The default implementation uses the standard library. `jax_paired.py` performs the same updates and joint moments with JIT-compiled vectorized float64 CPU operations. Select either implementation explicitly. The separate RxInfer worker fits the two probability factors and checks their parameters, independently of magnitude estimation. The complete GNN model continues to use the domain's observation rules and clocks.
