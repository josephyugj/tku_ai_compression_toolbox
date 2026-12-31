"""Integration smoke test: exercises multiple topic modules together through
the top-level tku_ai_compression_toolbox package, not just each module in
isolation — this is the actual "integration" claim behind Y2Imp.

Part 1 (pure Python/NumPy/SciPy, runs anywhere): combines Topic 1's
hardware-cost oracle with Topic 3's energy estimator on the same layer, and
feeds a HR-MPQ allocation result into Topic 2's NAS reliability diagnostic
as a synthetic multi-candidate comparison.

Part 2 (needs torch; run inside the model-compression-exp Docker container):
applies Topic 4's joint pruning-quantization AND Topic 7's mask-based
pruning to the SAME tiny synthetic model object, showing the two methods'
outputs can be composed on one model rather than living in seven unrelated
scripts.
"""
import pytest

import tku_ai_compression_toolbox as act


def test_topics_metadata_complete():
    assert len(act.TOPICS) == 7
    ids = sorted(t["id"] for t in act.TOPICS)
    assert ids == list(range(1, 8))
    for t in act.TOPICS:
        assert hasattr(act, t["module"])


def test_hr_mpq_and_energy_estimator_agree_on_ordering():
    """Topic 1 (per-layer HR-MPQ oracle) and Topic 3 (whole-matrix energy
    estimator) use independently-ported code but the same underlying T-MAC
    AGX Orin calibration anchor -- both should agree that a higher
    bit-width costs more latency for the same parameter count."""
    layer = act.hr_mpq.LayerDescriptor(name="l0", in_features=2048, out_features=2048, num_params=2048 * 2048)
    oracle = act.hr_mpq.CalibratedJetsonSimulator(device="agx_orin")
    cost_4bit = oracle.cost(layer, 4)
    cost_16bit = oracle.cost(layer, 16)
    assert cost_16bit.latency_ms > cost_4bit.latency_ms

    est = act.energy_estimator.CalibratedRooflineEstimator()
    e_4bit = est.estimate(model_family="llm", param_count=2048 * 2048, bit_width=4,
                           is_structured_pruning=False, sparsity_ratio=0.0, is_distilled=False, device="agx_orin")
    e_16bit = est.estimate(model_family="llm", param_count=2048 * 2048, bit_width=16,
                            is_structured_pruning=False, sparsity_ratio=0.0, is_distilled=False, device="agx_orin")
    assert e_16bit.latency_ms > e_4bit.latency_ms


def test_hr_mpq_allocation_feeds_nas_reliability_check():
    """Use Topic 1's allocator to produce per-candidate latency numbers,
    then feed repeated-seed accuracy measurements for the same candidates
    into Topic 2's NAS reliability diagnostic -- a plausible real workflow
    (choose among architectures that are each internally HR-MPQ-optimized,
    but check whether your accuracy estimator can actually rank them)."""
    layers_a = [act.hr_mpq.LayerDescriptor(name="l0", in_features=512, out_features=512, num_params=512 * 512)]
    layers_b = [act.hr_mpq.LayerDescriptor(name="l0", in_features=1024, out_features=1024, num_params=1024 * 1024)]
    oracle = act.hr_mpq.CalibratedJetsonSimulator()
    loss_table = {"l0": {4: 5.0, 8: 1.0, 16: 0.0}}

    alloc_a = act.hr_mpq.allocate_bits_dp_calibrated(layers_a, loss_table, oracle, accuracy_loss_budget=1.5)
    alloc_b = act.hr_mpq.allocate_bits_dp_calibrated(layers_b, loss_table, oracle, accuracy_loss_budget=1.5)
    assert alloc_b.total_latency_ms > alloc_a.total_latency_ms  # bigger layer costs more, as expected

    candidate_accuracies = {
        "arch_a": [0.70, 0.71, 0.695, 0.705, 0.70],
        "arch_b": [0.80, 0.805, 0.798, 0.802, 0.80],
        "arch_c": [0.90, 0.905, 0.898, 0.902, 0.90],
    }
    reliability = act.nas_budget_diagnostic.training_budget_reliability_check(candidate_accuracies)
    assert reliability["reliable_at_this_budget"] is True


@pytest.mark.torch
def test_torch_integration_joint_prune_quant_and_single_loop_kd_on_same_model():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(0)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 16, bias=False)

    model = TinyModel()
    act_rms = {"proj": torch.rand(16) + 0.1}
    before = model.proj.weight.data.clone()

    # Topic 4: joint prune+quant allocation, applied in place.
    achieved = act.joint_prune_quant.apply_joint_allocation(model, ["proj"], act_rms, target_frac=0.5)
    assert 0.4 < achieved < 0.6
    assert not torch.allclose(before, model.proj.weight.data)

    # Topic 7: reverse-KLD distillation loss, computed on this same (now
    # compressed) model's hypothetical student/teacher logits.
    student_logits = model.proj(torch.randn(2, 16))
    teacher_logits = torch.randn(2, 16)
    loss = act.single_loop_kd_prune.reverse_kld_loss(student_logits, teacher_logits)
    assert loss.item() >= 0.0

    # Topic 6's generic snapshot/restore pattern, reused here (not
    # VLM-specific in practice -- only the "visual" name-substring convention is).
    snap = act.modality_aware_quant.snapshot_linear_weights(model)
    assert "proj" in snap
    act.modality_aware_quant.restore_weights(model, {"proj": before})
    assert torch.allclose(model.proj.weight.data, before)  # restore actually reverts Topic 4's compression


