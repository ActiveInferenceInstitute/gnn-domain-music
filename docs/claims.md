# Claim trace for the role-offset extension

- Timmers et al. (2014), abstract and General Discussion, analyze bow motion at initial onset and interval coupling across repeated quartet performances. They observe different dependency patterns across these measurements. The introduction uses that distinction to motivate separate role and forecasting losses. [Full article](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.00645/full)
- The forecast identity follows the normalized projections in [coupling.py](../src/gnn_ensemble_music/coupling.py). [onset.py](../src/gnn_ensemble_music/onset.py) implements role-dependent phase offsets and independently addressed cue and phase streams. [extension.py](../scripts/extension.py) couples the same streams across offsets and verifies that fixed and symmetric forecasts are invariant within each cue mask pair.
- The phase-by-size comparison, handover diagnostic, 32-performance win counts and intervals come from [extension.json](../evidence/extension.json) under `series` and `interactions`. The older results use the per-performance median and separate development seeds in [model-study.json](../evidence/model-study.json).
- [test_extension.py](../tests/test_extension.py) checks masked relabeling, continuity of the cue draws across the phase intervention, and the known phase increment on the first beat. Causal leadership between musicians, the effect of forecast actions on playback, and generalization to human performances remain unverified.

## Cue delivery over a finite forecast horizon

- The [paired latency replay](../scripts/domain_check.py) changes packet delay while preserving the same playback and cue draws. The [record](../evidence/domain-check.json) retains seed-level visible-minus-masked contrasts in role Brier score and onset error, the 1200-minus-120 ms contrast, and the no-delivery control. The [tests](../tests/test_domain_check.py) verify delivery ordering and equality of cue arms when delivery is absent.
- [The Lean module](../formal/Domain.lean) proves the observer-only fallback using the upstream finite point mass. The proof covers the forecast calculation given singleton projection support.

## Binding the formal and numerical controls

Read [the exact domain statements](../formal/Domain.lean) alongside [the domain experiment](../evidence/domain-check.json), its [implementation](../scripts/domain_check.py) and [tests](../tests/test_domain_check.py). The proof obligation and the reproducible numerical comparison have different scopes.

The [price and classification comparison](../evidence/report-market.json) comes from [the finite experiment](../scripts/report_market.py), with [negative controls](../tests/test_report_market.py). [ReportMarket.lean](../formal/ReportMarket.lean) treats supported decoders under a finite prior. [PaidRead.lean](../formal/PaidRead.lean) handles the single reading and the inclusion of fixed plans. [Blackwell (1953)](https://doi.org/10.1214/aoms/1177729032) supplies the comparison-of-experiments context. The publication metadata and DOI were cross-checked against the local benchmark bibliography and the FEP Formal bibliography. The particular swap kernel, price rule and measurements are local derivations.

## Generative study

Does dating observations at their emission beat improve bounded ensemble correction?

The [study protocol](generative.md) specifies the estimand and an independent small example. The [matched results](../evidence/generative.json) bind the settings, implementation, two ledgers and split-level summaries. The contrast is emission control minus delivery control. Synthetic score-aligned ensemble with independent tempo and leader chains and idealized broadcast observations.
