"""Tests for federated_adapter_compression.py. dirichlet_label_split tests
are pure NumPy (run anywhere); the rest need torch (Docker container)."""
import numpy as np
import pytest

from tku_ai_compression_toolbox.federated_adapter_compression import dirichlet_label_split, summarize_split_skew


def test_dirichlet_split_covers_all_examples_exactly_once():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, size=1000)
    splits = dirichlet_label_split(labels, n_clients=8, alpha=0.5, seed=1, n_classes=4)
    all_idx = sorted(i for client in splits for i in client)
    assert all_idx == list(range(1000))


def test_low_alpha_produces_more_skew_than_high_alpha():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 4, size=2000)

    def max_single_class_fraction(alpha):
        splits = dirichlet_label_split(labels, n_clients=8, alpha=alpha, seed=3, n_classes=4)
        table = summarize_split_skew(splits, labels)
        fracs = []
        for ci, counts in table.items():
            total = sum(counts.values())
            if total == 0:
                continue
            fracs.append(max(counts.values()) / total)
        return sum(fracs) / len(fracs)

    skew_low_alpha = max_single_class_fraction(0.1)   # highly skewed
    skew_high_alpha = max_single_class_fraction(10.0)  # nearly uniform
    assert skew_low_alpha > skew_high_alpha, (skew_low_alpha, skew_high_alpha)


@pytest.mark.torch
def test_torch_dependent_functions():
    torch = pytest.importorskip("torch")
    from tku_ai_compression_toolbox.federated_adapter_compression import (
        rank_truncate, reconstruct_full_rank, quantize_update, sparsify_update, dense_bytes,
    )

    torch.manual_seed(0)
    r, in_dim, out_dim = 8, 32, 16
    state = {
        "layer0.lora_A": torch.randn(r, in_dim),
        "layer0.lora_B": torch.randn(out_dim, r),
    }

    base_bytes = dense_bytes(state)
    assert base_bytes > 0

    truncated, meta = rank_truncate(state, target_rank=4)
    assert truncated["layer0.lora_A"].shape[0] == 4
    reconstructed = reconstruct_full_rank(truncated, meta)
    assert reconstructed["layer0.lora_A"].shape[0] == r  # zero-padded back to original rank

    q_state, q_bytes = quantize_update(state, bits=8)
    assert q_bytes < base_bytes  # 8-bit halves the ~16-bit dense baseline (roughly)
    assert not torch.allclose(q_state["layer0.lora_A"], state["layer0.lora_A"])  # actually quantized

    s_state, s_bytes = sparsify_update(state, keep_frac=0.25)
    n_nonzero = (s_state["layer0.lora_A"] != 0).sum().item() + (s_state["layer0.lora_B"] != 0).sum().item()
    n_total = state["layer0.lora_A"].numel() + state["layer0.lora_B"].numel()
    assert n_nonzero <= int(n_total * 0.25) + 2  # roughly keep_frac survive (per-tensor top-k)
    # Reproduces the paper's finding: sparsification's index overhead can exceed quantization's cost.
    assert s_bytes > q_bytes, (s_bytes, q_bytes)


