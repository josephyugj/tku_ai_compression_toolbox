"""Real, runnable smoke test for energy_estimator.py — pure Python, no torch needed."""
from tku_ai_compression_toolbox.energy_estimator import (
    CalibratedRooflineEstimator, Fidelity, build_estimation_matrix, summarize_by_fidelity,
    MODEL_FAMILIES, BIT_WIDTHS, PRUNING_SPARSITIES, DISTILL_ILLUSTRATIVE_STUDENT_FRACTIONS,
)


def test_structured_vs_unstructured_pruning_matches_paper_finding():
    est = CalibratedRooflineEstimator()
    baseline = est.estimate(model_family="resnet", param_count=25_000_000, bit_width=8,
                             is_structured_pruning=False, sparsity_ratio=0.0, is_distilled=False, device="agx_orin")
    structured_75 = est.estimate(model_family="resnet", param_count=25_000_000, bit_width=8,
                                  is_structured_pruning=True, sparsity_ratio=0.75, is_distilled=False, device="agx_orin")
    unstructured_75 = est.estimate(model_family="resnet", param_count=25_000_000, bit_width=8,
                                    is_structured_pruning=False, sparsity_ratio=0.75, is_distilled=False, device="agx_orin")

    # Structured pruning at 75% sparsity -> latency drops ~75% (paper's headline RQ1 result).
    reduction = 1.0 - (structured_75.latency_ms / baseline.latency_ms)
    assert abs(reduction - 0.75) < 1e-9, reduction

    # Unstructured pruning -> 0% latency change under this dense-GEMM roofline model.
    assert abs(unstructured_75.latency_ms - baseline.latency_ms) < 1e-9


def test_fidelity_tags_present_and_never_silently_upgraded():
    est = CalibratedRooflineEstimator()
    cnn_estimate = est.estimate(model_family="resnet", param_count=25_000_000, bit_width=8,
                                 is_structured_pruning=False, sparsity_ratio=0.0, is_distilled=False, device="agx_orin")
    assert cnn_estimate.fidelity == Fidelity.ASSUMED  # no CNN-on-Orin anchor exists

    exact_anchor = est.estimate(model_family="llm", param_count=int(7e9), bit_width=2,
                                 is_structured_pruning=False, sparsity_ratio=0.0, is_distilled=False, device="agx_orin")
    assert exact_anchor.fidelity == Fidelity.ESTIMATED  # never promoted to CALIBRATED, per Section III-C


def test_build_estimation_matrix_full_grid():
    rows = build_estimation_matrix()
    expected_rows_per_family = len(BIT_WIDTHS) + 2 * len(PRUNING_SPARSITIES) + len(DISTILL_ILLUSTRATIVE_STUDENT_FRACTIONS)
    assert len(rows) == expected_rows_per_family * len(MODEL_FAMILIES), len(rows)

    counts = summarize_by_fidelity(rows)
    assert sum(counts.values()) == len(rows)
    assert counts["ASSUMED"] > 0  # documented known gap: most cells are ASSUMED tier


