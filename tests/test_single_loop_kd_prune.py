"""Tests for single_loop_kd_prune.py. reg_weight_at is pure Python; the
rest need torch (MaskedFFN additionally needs a real PEFT model with named
transformer layers, so it is exercised via a tiny synthetic stand-in with
the exact expected module-name pattern, not a real LLM download)."""
import pytest

from tku_ai_compression_toolbox.single_loop_kd_prune import reg_weight_at, REG_WEIGHT_START, REG_WEIGHT_END


def test_reg_weight_ramp():
    assert reg_weight_at(0, 100) == REG_WEIGHT_START
    assert reg_weight_at(100, 100) == REG_WEIGHT_END
    assert reg_weight_at(200, 100) == REG_WEIGHT_END  # held constant past ramp_len
    mid = reg_weight_at(50, 100)
    assert REG_WEIGHT_START < mid < REG_WEIGHT_END


@pytest.mark.torch
def test_torch_dependent_functions():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from tku_ai_compression_toolbox.single_loop_kd_prune import reverse_kld_loss, mask_flip_rate, MaskedFFN

    torch.manual_seed(0)

    # reverse_kld_loss: identical distributions -> ~0 divergence.
    logits = torch.randn(4, 10)
    zero_div = reverse_kld_loss(logits, logits)
    assert zero_div.item() < 1e-4, zero_div.item()

    student = torch.randn(4, 10)
    teacher = torch.randn(4, 10) * 3.0  # sharper distribution
    nonzero_div = reverse_kld_loss(student, teacher)
    assert nonzero_div.item() > zero_div.item()

    # mask_flip_rate
    prev = torch.tensor([1.0, 0.0, 1.0, 0.0])
    cur = torch.tensor([1.0, 1.0, 1.0, 0.0])
    assert abs(mask_flip_rate(prev, cur) - 0.25) < 1e-9

    # MaskedFFN: build a tiny synthetic PEFT-shaped model with the exact
    # module-name pattern MaskedFFN expects, so the real hook-registration
    # and gating logic (not the real LLM) is exercised end to end.
    class DownProj(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.linear = nn.Linear(dim, dim, bias=False)

        def forward(self, x):
            return self.linear(x)

    class FakePeftModel(nn.Module):
        def __init__(self, n_layers, dim):
            super().__init__()
            layers = nn.ModuleList([DownProj(dim) for _ in range(n_layers)])
            base_model = nn.Module()
            model_inner = nn.Module()
            model_inner.layers = layers
            base_model.model = model_inner
            wrapper = nn.Module()
            wrapper.model = base_model
            self.base_model = wrapper

        def named_modules(self, *a, **kw):
            # Reproduce the exact dotted path MaskedFFN looks up:
            # "base_model.model.model.layers.{i}.mlp.down_proj"
            for i, layer in enumerate(self.base_model.model.model.layers):
                yield f"base_model.model.model.layers.{i}.mlp.down_proj", layer

    n_layers, dim = 2, 8
    model = FakePeftModel(n_layers, dim)
    x = torch.randn(1, dim)
    # Ground truth: the layer's own (un-hooked) transform, computed before any mask is installed.
    unhooked_output = model.base_model.model.model.layers[0](x)

    mask = MaskedFFN(model, intermediate_size=dim, n_layers=n_layers, device="cpu")

    out_soft = model.base_model.model.model.layers[0](x)
    assert out_soft.shape == x.shape  # forward-pre-hook applied without shape change
    # Gate logits start at 4.0 -> sigmoid(4.0) ~= 0.982, so soft-gated output should be
    # very close to (but not exactly) the unhooked transform.
    assert torch.allclose(out_soft, unhooked_output, atol=1e-1)

    mask.set_hard_eval(True)
    out_hard = model.base_model.model.model.layers[0](x)
    assert out_hard.shape == x.shape
    assert torch.allclose(out_hard, unhooked_output)  # gate=1.0 exactly (sigmoid(4.0)>0.5) -> passthrough

    sp = mask.sparsity().item()
    assert 0.0 <= sp <= 1.0

    mask.remove()  # must not raise, and must actually detach hooks
    out_after_remove = model.base_model.model.model.layers[0](x)
    assert torch.allclose(out_after_remove, unhooked_output)  # hook gone -> back to the raw transform


