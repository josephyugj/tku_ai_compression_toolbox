"""Real, runnable test for joint_prune_quant.py — needs torch (run inside
the model-compression-exp Docker container: no real transformer model
download needed, only tiny synthetic nn.Linear layers)."""
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from tku_ai_compression_toolbox.joint_prune_quant import (
    wanda_score, quant_error_proxy, fake_quantize, apply_joint_allocation,
)

pytestmark = pytest.mark.torch


def test_fake_quantize_is_lossless_at_high_precision_and_bounded_error():
    torch.manual_seed(0)
    W = torch.randn(8, 16)
    q16 = fake_quantize(W, 16)
    assert torch.allclose(q16, W, atol=1e-2)  # 16-bit should be nearly lossless
    q4 = fake_quantize(W, 4)
    assert not torch.allclose(q4, W, atol=1e-2)  # 4-bit must actually change the weights
    assert (q4 - W).abs().max() < W.abs().max() * 2  # bounded, not exploding


def test_wanda_and_quant_error_scores_are_nonnegative():
    torch.manual_seed(1)
    W = torch.randn(4, 8)
    act_rms = torch.rand(8) + 0.1
    ws = wanda_score(W, act_rms)
    qe = quant_error_proxy(W, act_rms, 4)
    assert (ws >= 0).all()
    assert (qe >= 0).all()


def test_apply_joint_allocation_hits_compression_budget_on_synthetic_model():
    torch.manual_seed(2)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer0 = nn.Linear(32, 32, bias=False)
            self.layer1 = nn.Linear(32, 32, bias=False)

    model = TinyModel()
    target_names = ["layer0", "layer1"]
    act_rms_map = {name: torch.rand(32) + 0.1 for name in target_names}

    before = {name: dict(model.named_modules())[name].weight.data.clone() for name in target_names}

    achieved_frac = apply_joint_allocation(model, target_names, act_rms_map, target_frac=0.5)

    # Budget of 0.5 * 16-bit baseline = 8 bits/weight average; achieved should be close (within one weight's worth).
    assert 0.4 < achieved_frac < 0.6, achieved_frac

    # Some weights must have actually changed (pruned or quantized).
    after = dict(model.named_modules())
    changed = any(not torch.allclose(before[name], after[name].weight.data) for name in target_names)
    assert changed

    # At an aggressive-enough budget, some weights should be exactly zero (pruned).
    achieved_frac_aggressive = apply_joint_allocation(model, target_names, act_rms_map, target_frac=0.1)
    any_zero = any((after[name].weight.data == 0).any() for name in target_names)
    assert achieved_frac_aggressive < achieved_frac
    assert any_zero


