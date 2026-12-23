"""Deterministically derive exact small-sample statistics from frozen benchmark JSON.

Reads only frozen benchmark rows under data/evidence/ and writes
data/evidence/derived-statistics/derived-statistics.json. The derived artifact
records source SHA-256 digests, exact Clopper-Pearson 95% binomial intervals
for three-seed recovery counts, paired seed-level mean differences, and exact
two-sided sign-flip randomization p-values over the 2^3 sign assignments.

The script uses only the Python standard library so it reproduces identically
across Python 3.14 and 3.15.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "data" / "evidence"
OUT = EVID / "derived-statistics" / "derived-statistics.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binom_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(binom_pmf(i, n, p) for i in range(0, k + 1))


def binom_tail_ge(k: int, n: int, p: float) -> float:
    return sum(binom_pmf(i, n, p) for i in range(k, n + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1-alpha) Clopper-Pearson interval via bisection."""
    if k == 0:
        lower = 0.0
    else:
        target = alpha / 2.0
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if binom_tail_ge(k, n, mid) < target:
                lo = mid
            else:
                hi = mid
        lower = 0.5 * (lo + hi)
    if k == n:
        upper = 1.0
    else:
        target = alpha / 2.0
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if binom_cdf(k, n, mid) < target:
                hi = mid
            else:
                lo = mid
        upper = 0.5 * (lo + hi)
    return lower, upper


def sign_flip_p(deltas: list[float]) -> float:
    """Exact two-sided paired sign-flip randomization p-value over 2^n signs."""
    n = len(deltas)
    observed = abs(sum(deltas))
    count = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        total += 1
        if abs(sum(s * d for s, d in zip(signs, deltas))) >= observed - 1e-15:
            count += 1
    return count / total


def rows_for(path: str, filt, key: str = "rows") -> list[dict]:
    data = json.loads((EVID / path).read_text(encoding="utf-8"))
    return [r for r in data[key] if filt(r)]


def compare(
    *,
    comparison_id: str,
    label: str,
    work: str,
    before_arm: str,
    after_arm: str,
    metric: str,
    before_rows: list[dict],
    after_rows: list[dict],
    p_before_key: str,
    p_after_key: str,
    exact_before_key: str = "exact",
    exact_after_key: str = "exact",
) -> dict:
    before = {r["seed"]: r for r in before_rows}
    after = {r["seed"]: r for r in after_rows}
    seeds = sorted(before)
    if seeds != sorted(after):
        raise ValueError(f"seed mismatch for {comparison_id}")
    per_seed = []
    for seed in seeds:
        b, a = before[seed], after[seed]
        pb, pa = float(b[p_before_key]), float(a[p_after_key])
        per_seed.append(
            {
                "seed": seed,
                "before": pb,
                "after": pa,
                "delta": pa - pb,
                "before_exact": bool(b[exact_before_key]),
                "after_exact": bool(a[exact_after_key]),
            }
        )
    deltas = [row["delta"] for row in per_seed]
    mean_before = sum(row["before"] for row in per_seed) / len(per_seed)
    mean_after = sum(row["after"] for row in per_seed) / len(per_seed)
    exact_before = sum(1 for row in per_seed if row["before_exact"])
    exact_after = sum(1 for row in per_seed if row["after_exact"])
    lower = sum(1 for d in deltas if d > 1e-12)
    upper = sum(1 for d in deltas if d < -1e-12)
    ties = len(deltas) - lower - upper
    cp_lower, cp_upper = clopper_pearson(exact_after, len(per_seed))
    return {
        "id": comparison_id,
        "label": label,
        "work": work,
        "metric": metric,
        "before_arm": before_arm,
        "after_arm": after_arm,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "exact_before": exact_before,
        "exact_after": exact_after,
        "mean_p_before": mean_before,
        "mean_p_after": mean_after,
        "mean_delta": mean_after - mean_before,
        "min_delta": min(deltas),
        "max_delta": max(deltas),
        "wins": lower,
        "ties": ties,
        "losses": upper,
        "sign_flip_p": sign_flip_p(deltas),
        "cp95_after_lower": cp_lower,
        "cp95_after_upper": cp_upper,
        "per_seed": per_seed,
    }


def main() -> None:
    lw = "learned-weights-study/benchmark.json"
    eo = "extended-onset-context-study/benchmark.json"
    ee = "extended-exit-cues-study/benchmark.json"
    cd = "conditioned-dwell-study/benchmark.json"

    def onset_rows(arm: str, work: str, data=lw):
        key = "onset_rows" if data == lw else "prior_rows"
        return rows_for(data, lambda r: r.get("arm") == arm and r.get("work") == work and "p_true" in r, key)

    def exit_rows(arm: str, work: str):
        return rows_for(ee, lambda r: r.get("arm") == arm and r.get("work") == work and "p_true_pair" in r)

    def long_rows(arm: str, work: str):
        return rows_for(eo, lambda r: r.get("arm") == arm and r.get("work") == work and "prob_true_onset" in r, "long_dwell_rows")

    def cond_rows(arm: str, work: str):
        return rows_for(cd, lambda r: r.get("arm") == arm and r.get("work") == work and "prob_true_onset" in r)

    comparisons = [
        compare(
            comparison_id="d328_onset",
            label="Schubert D.328* onset",
            work="schubert-d328",
            before_arm="hand_full",
            after_arm="learned_nonneg_loo",
            metric="mean true-onset posterior",
            before_rows=onset_rows("hand_full", "schubert-d328"),
            after_rows=onset_rows("learned_nonneg_loo", "schubert-d328"),
            p_before_key="p_true",
            p_after_key="p_true",
        ),
        compare(
            comparison_id="schumann_onset",
            label="Schumann Op. 48/5 onset",
            work="schumann-op48-5",
            before_arm="old4_nonneg_loo",
            after_arm="nested_sparse_single_loo",
            metric="mean true-onset posterior",
            before_rows=onset_rows("old4_nonneg_loo", "schumann-op48-5", eo),
            after_rows=onset_rows("nested_sparse_single_loo", "schumann-op48-5", eo),
            p_before_key="p_true",
            p_after_key="p_true",
        ),
        compare(
            comparison_id="chopin_return",
            label="Chopin Op. 28/4 return",
            work="chopin-op28-4-return",
            before_arm="old4_nonneg_loo",
            after_arm="extended10_nonneg_loo",
            metric="mean true-pair posterior",
            before_rows=exit_rows("old4_nonneg_loo", "chopin-op28-4-return"),
            after_rows=exit_rows("extended10_nonneg_loo", "chopin-op28-4-return"),
            p_before_key="p_true_pair",
            p_after_key="p_true_pair",
        ),
        compare(
            comparison_id="grieg_long_dwell",
            label="Grieg Op. 65/6 long dwell",
            work="grieg-op65-6",
            before_arm="flat_base",
            after_arm="context_nested_sparse_external",
            metric="mean true-onset posterior",
            before_rows=long_rows("flat_base", "grieg-op65-6"),
            after_rows=long_rows("context_nested_sparse_external", "grieg-op65-6"),
            p_before_key="prob_true_onset",
            p_after_key="prob_true_onset",
        ),
        compare(
            comparison_id="naujalis_long_dwell",
            label="Naujalis Op. 7 long dwell",
            work="naujalis-op7-popule",
            before_arm="flat_base",
            after_arm="context_nested_sparse_external",
            metric="mean true-onset posterior",
            before_rows=long_rows("flat_base", "naujalis-op7-popule"),
            after_rows=long_rows("context_nested_sparse_external", "naujalis-op7-popule"),
            p_before_key="prob_true_onset",
            p_after_key="prob_true_onset",
        ),
        compare(
            comparison_id="chopin_conditioned_onset",
            label="Chopin Op. 28/4 conditioned onset",
            work="chopin-op28-4",
            before_arm="old_path_prior_uniform",
            after_arm="conditioned_flat_uniform",
            metric="mean true-onset posterior",
            before_rows=cond_rows("old_path_prior_uniform", "chopin-op28-4"),
            after_rows=cond_rows("conditioned_flat_uniform", "chopin-op28-4"),
            p_before_key="prob_true_onset",
            p_after_key="prob_true_onset",
            exact_before_key="median_exact",
            exact_after_key="median_exact",
        ),
        compare(
            comparison_id="schumann_conditioned_onset",
            label="Schumann Op. 48/5 conditioned onset",
            work="schumann-op48-5",
            before_arm="old_path_prior_uniform",
            after_arm="conditioned_flat_uniform",
            metric="mean true-onset posterior",
            before_rows=cond_rows("old_path_prior_uniform", "schumann-op48-5"),
            after_rows=cond_rows("conditioned_flat_uniform", "schumann-op48-5"),
            p_before_key="prob_true_onset",
            p_after_key="prob_true_onset",
            exact_before_key="median_exact",
            exact_after_key="median_exact",
        ),
    ]

    cp = {}
    for k in range(0, 4):
        lo, hi = clopper_pearson(k, 3)
        cp[f"{k}/3"] = {"count": k, "n": 3, "lower": lo, "upper": hi}

    payload = {
        "schema": "gnn-domain-music/derived-statistics-v1",
        "generated_by": "scripts/build_derived_statistics.py",
        "source_files": {
            lw: sha256(EVID / lw),
            eo: sha256(EVID / eo),
            ee: sha256(EVID / ee),
            cd: sha256(EVID / cd),
        },
        "method": (
            "Exact two-sided 95% Clopper-Pearson binomial intervals for k/3 counts; "
            "paired seed-level differences after minus before; exact two-sided sign-flip "
            "randomization p-value over all 2^3 sign assignments of the three paired deltas."
        ),
        "confidence_level": 0.95,
        "n_seeds": 3,
        "min_two_sided_sign_flip_p": 0.25,
        "clopper_pearson_95": cp,
        "comparisons": comparisons,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(comparisons)} comparisons)")
    for c in comparisons:
        print(
            f"{c['id']}: exact {c['exact_before']}/3->{c['exact_after']}/3 meanp {c['mean_p_before']:.4f}->{c['mean_p_after']:.4f} "
            f"delta {c['mean_delta']:+.4f} [{c['min_delta']:+.4f},{c['max_delta']:+.4f}] W/T/L {c['wins']}/{c['ties']}/{c['losses']} p={c['sign_flip_p']:.3f} "
            f"CPafter [{c['cp95_after_lower']:.4f},{c['cp95_after_upper']:.4f}]"
        )


if __name__ == "__main__":
    main()
