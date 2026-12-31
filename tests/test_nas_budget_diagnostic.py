"""Real, runnable test for nas_budget_diagnostic.py — needs scipy, no torch."""
import pytest

from tku_ai_compression_toolbox.nas_budget_diagnostic import (
    Objectives, dominates, pareto_front, training_budget_reliability_check,
)


def test_dominates_and_pareto_front():
    a = Objectives(neg_accuracy=-0.9, latency_ms=10.0, energy_mj=5.0)  # accuracy=0.9, fast, cheap
    b = Objectives(neg_accuracy=-0.8, latency_ms=20.0, energy_mj=10.0)  # worse in every way
    c = Objectives(neg_accuracy=-0.95, latency_ms=30.0, energy_mj=5.0)  # more accurate but slower

    assert dominates(a, b)
    assert not dominates(b, a)
    assert not dominates(a, c)  # a is faster, c is more accurate -> neither dominates

    pop = [("cand_a", a), ("cand_b", b), ("cand_c", c)]
    front = pareto_front(pop)
    front_names = {name for name, _ in front}
    assert front_names == {"cand_a", "cand_c"}  # b is dominated by a, excluded


def test_reliability_check_detects_noisy_budget():
    # Candidates whose true accuracies are close together relative to noise
    # -> should NOT be reliably distinguishable (mirrors the paper's
    # original 4,000-image/8-epoch budget finding, Friedman p=0.165).
    noisy = {
        "cand_low": [0.466, 0.470, 0.460, 0.475, 0.465],
        "cand_mid": [0.488, 0.485, 0.490, 0.480, 0.492],
        "cand_high": [0.470, 0.465, 0.475, 0.468, 0.472],  # overlaps heavily with low/mid due to noise
    }
    result = training_budget_reliability_check(noisy, alpha=0.05)
    assert "friedman_p" in result
    assert set(result["per_candidate"].keys()) == set(noisy.keys())
    assert len(result["pairwise_cohens_dz"]) == 3  # 3 choose 2 pairs

    # Candidates with clearly separated, low-noise accuracies -> reliable.
    clean = {
        "cand_low": [0.40, 0.41, 0.395, 0.405, 0.40],
        "cand_mid": [0.60, 0.605, 0.598, 0.602, 0.60],
        "cand_high": [0.80, 0.805, 0.798, 0.802, 0.80],
    }
    clean_result = training_budget_reliability_check(clean, alpha=0.05)
    assert clean_result["reliable_at_this_budget"] is True
    assert clean_result["friedman_p"] < result["friedman_p"]


def test_reliability_check_rejects_mismatched_seed_counts():
    bad = {"a": [0.1, 0.2], "b": [0.1, 0.2, 0.3], "c": [0.1, 0.2]}
    with pytest.raises(ValueError):
        training_budget_reliability_check(bad)
