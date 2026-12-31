"""Topic 2 — NAS multi-objective Pareto selection + training-budget
reliability diagnostic.

Ported (verbatim algorithmic logic) from
``topic2-nas-edge-compression/experiments/code/evolutionary_search.py``
(Pareto-front selection, real/executed, used throughout the paper's
Sections VII-A/VII-D) and ``reanalyze_paired.py`` (the corrected
paired/blocked-by-seed statistical methodology, generalized here from 3 to
N candidates). This is the method behind the paper's real finding:
candidate architectures under a common "compressed training budget" NAS
shortcut (e.g. 4,000 images / 8 epochs) can have accuracy noise standard
deviation of 2.1-5.4 percentage points — enough that the whole candidate
set is statistically indistinguishable (Friedman p=0.165) — and that
architectures selected onto the Pareto front by such a noisy estimate have
their accuracy systematically overestimated by 7.4-11.7 percentage points
(a genuine order-statistics selection-bias effect, not measurement error).
See ``final_report/report.md`` Section 3.2.

This module's job is deliberately narrower than "run a NAS search": it is
the diagnostic a researcher runs BEFORE trusting any compressed-budget NAS
ranking — "how noisy is my accuracy estimator at this training budget, and
is that noise small enough to reliably rank my candidates?" Requires
``scipy`` (statistics only; no torch dependency).
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

__all__ = [
    "Objectives",
    "dominates",
    "pareto_front",
    "training_budget_reliability_check",
]


@dataclass
class Objectives:
    """NAS objectives to minimize (accuracy stored as its negative so every
    field follows a consistent "lower is better" convention)."""

    neg_accuracy: float
    latency_ms: float
    energy_mj: float


def dominates(a: Objectives, b: Objectives) -> bool:
    vals_a = (a.neg_accuracy, a.latency_ms, a.energy_mj)
    vals_b = (b.neg_accuracy, b.latency_ms, b.energy_mj)
    not_worse = all(x <= y for x, y in zip(vals_a, vals_b))
    strictly_better = any(x < y for x, y in zip(vals_a, vals_b))
    return not_worse and strictly_better


def pareto_front(pop):
    """Standard non-dominated-sort Pareto front (a simplified NSGA-II
    front-extraction step, not a full reference implementation — sufficient
    for, and used as-is throughout, this project's NAS search).
    ``pop`` is a list of ``(candidate, Objectives)`` pairs; any candidate is
    fine as long as it is paired with an ``Objectives`` instance.
    """
    front = []
    for cand, obj in pop:
        dominated = any(dominates(other_obj, obj) for _, other_obj in pop if other_obj is not obj)
        if not dominated:
            front.append((cand, obj))
    return front


def _holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down correction across a family of pairwise
    comparisons. Returns adjusted p-values in the same order as input."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    corrected = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        adj = (m - rank) * pvals[i]
        running_max = max(running_max, adj)
        corrected[i] = min(running_max, 1.0)
    return corrected


def _cohens_dz(a: list[float], b: list[float]) -> float:
    """Paired effect size: mean of paired differences / stdev of those
    differences. The correct effect-size measure for a seed-blocked
    (paired, not independent-groups) design."""
    diffs = [x - y for x, y in zip(a, b)]
    if statistics.stdev(diffs) == 0:
        return float("inf") if statistics.mean(diffs) != 0 else 0.0
    return statistics.mean(diffs) / statistics.stdev(diffs)


def training_budget_reliability_check(
    candidate_repeated_accuracies: dict[str, list[float]],
    alpha: float = 0.05,
) -> dict:
    """Given each candidate architecture's accuracy measured at several
    independent seeds (the SAME seeds re-used across candidates — a
    blocked/paired design, since candidates trained under the same seed
    typically share the same data subset/init noise draw), diagnose whether
    the current training budget can reliably rank the candidates.

    Returns a dict with:
      - ``per_candidate``: name -> {mean, std} across seeds.
      - ``friedman_chi2`` / ``friedman_p``: omnibus rank-based test across
        all candidates (robust to non-normality/heteroscedasticity, the
        statistically correct choice for a paired/blocked design — replaces
        a one-way ANOVA, which wrongly assumes independent groups).
      - ``pairwise_paired_t_p_holm``: Holm-Bonferroni-corrected paired
        t-test p-value for every candidate pair.
      - ``pairwise_cohens_dz``: paired effect size for every candidate pair.
      - ``reliable_at_this_budget``: True iff the Friedman omnibus test is
        significant at ``alpha`` — i.e. the training budget is (at least)
        large enough to detect *some* real ranking signal among candidates.
        False means the noise floor swamps the candidate differences at
        this budget (the paper's actual finding at the original 4,000-image
        / 8-epoch budget: Friedman p=0.165, budget needed scaling up ~10x
        to reach p=0.022).

    Requires >=3 candidates (scipy's Friedman test is undefined below 3
    treatments), each with the same number of seeds (>=2).
    """
    from scipy import stats

    names = list(candidate_repeated_accuracies.keys())
    if len(names) < 3:
        raise ValueError("need at least 3 candidates for the Friedman omnibus test")
    groups = [candidate_repeated_accuracies[n] for n in names]
    n_seeds = len(groups[0])
    if any(len(g) != n_seeds for g in groups):
        raise ValueError("all candidates must have the same number of repeated-seed measurements")
    if n_seeds < 2:
        raise ValueError("need at least 2 seeds per candidate")

    per_candidate = {
        n: {"mean": statistics.mean(g), "std": statistics.stdev(g) if len(g) > 1 else 0.0}
        for n, g in zip(names, groups)
    }

    friedman = stats.friedmanchisquare(*groups)

    pair_keys = []
    pair_p_raw = []
    pair_dz = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            key = f"{names[i]}_vs_{names[j]}"
            pair_keys.append(key)
            pair_p_raw.append(stats.ttest_rel(groups[i], groups[j]).pvalue)
            pair_dz[key] = _cohens_dz(groups[i], groups[j])
    pair_p_holm = dict(zip(pair_keys, _holm(pair_p_raw)))

    return {
        "per_candidate": per_candidate,
        "friedman_chi2": friedman.statistic,
        "friedman_p": friedman.pvalue,
        "pairwise_paired_t_p_raw": dict(zip(pair_keys, pair_p_raw)),
        "pairwise_paired_t_p_holm": pair_p_holm,
        "pairwise_cohens_dz": pair_dz,
        "reliable_at_this_budget": bool(friedman.pvalue < alpha),
        "alpha": alpha,
    }
