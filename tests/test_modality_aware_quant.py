"""Tests for modality_aware_quant.py. round_to_native/harm/search_min_size
are pure Python (run anywhere); the rest need torch (Docker container)."""
import pytest

from tku_ai_compression_toolbox.modality_aware_quant import round_to_native, harm, search_min_size, NATIVE_BITS


def test_round_to_native():
    assert round_to_native(5) == 4
    assert round_to_native(7) == 8
    assert round_to_native(15) == 16


def test_harm_zero_at_full_precision():
    assert harm(16, 16, 1.0, 1.0) == 0.0


def test_harm_increases_with_sensitivity_and_bit_reduction():
    low = harm(8, 16, 1.0, 1.0)
    high = harm(4, 16, 1.0, 1.0)
    assert high > low


def test_search_min_size_finds_pareto_optimal_asymmetric_allocation():
    # Language much more sensitive than vision -> optimal search should
    # favor keeping language bits high and vision bits low, matching the
    # paper's real finding (16-bit language / 4-bit vision).
    result = search_min_size(
        lang_sens_for_harm=4.0, vis_sens_for_harm=1.0,
        harm_budget=40.0, lang_params=1_000_000_000, vis_params=300_000_000,
        grid=NATIVE_BITS,
    )
    assert result is not None
    assert result["language_bits"] >= result["vision_bits"], result
    assert result["harm"] <= 40.0 + 1e-9


def test_search_min_size_infeasible_budget_returns_none():
    # Minimum possible harm (at 16/16-bit, i.e. no compression) is 0; a
    # strictly negative budget makes every grid point infeasible.
    result = search_min_size(
        lang_sens_for_harm=100.0, vis_sens_for_harm=100.0,
        harm_budget=-1.0, lang_params=1000, vis_params=1000,
        grid=NATIVE_BITS,
    )
    assert result is None, result


@pytest.mark.torch
def test_torch_dependent_functions():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from tku_ai_compression_toolbox.modality_aware_quant import (
        fake_quantize, apply_allocation, snapshot_linear_weights, restore_weights,
    )

    torch.manual_seed(0)

    class TinyVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_proj = nn.Linear(16, 16, bias=False)
            self.visual_tower_proj = nn.Linear(16, 16, bias=False)

    model = TinyVLM()
    orig = snapshot_linear_weights(model)
    assert set(orig.keys()) == {"language_proj", "visual_tower_proj"}

    apply_allocation(model, orig, language_bits=16, vision_bits=4)
    # Language layer at 16-bit should be nearly unchanged; vision layer at 4-bit should differ.
    assert torch.allclose(model.language_proj.weight.data, orig["language_proj"], atol=1e-3)
    assert not torch.allclose(model.visual_tower_proj.weight.data, orig["visual_tower_proj"], atol=1e-3)

    restore_weights(model, orig)
    assert torch.allclose(model.visual_tower_proj.weight.data, orig["visual_tower_proj"])


