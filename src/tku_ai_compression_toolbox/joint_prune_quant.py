"""Topic 4 — Unified weight-sensitivity joint pruning-quantization.

Ported (verbatim algorithmic logic) from
``topic4-llm-quant-prune-fusion/experiments/code/full_matrix_v2.py`` (the
real, executed script — the design-skeleton files ``unified_sensitivity.py``
and ``joint_allocation.py`` in that same topic's directory were never
executed and are NOT the source for this module; every function body there
raises ``NotImplementedError``). This is the method that produced the
paper's real results (25% compression: perplexity -51.0~51.9%,
p=1.8e-11/2.3e-11 — see ``final_report/report.md`` Section 3.4).

Combines Wanda's pruning-sensitivity metric (|weight| * ||activation||) with
a first-order quantization-error proxy into a single per-weight score, so
pruning and quantization decisions are solved jointly in one pass instead of
sequentially (Wanda-then-GPTQ or GPTQ-then-Wanda, both included as baselines
in the original paper).

Requires ``torch`` (not a dependency of the rest of this toolbox — imported
lazily inside each function so this module can still be imported, and its
docstrings/constants inspected, in a torch-less environment).
"""
from __future__ import annotations

__all__ = [
    "CANDIDATE_BITS",
    "wanda_score",
    "quant_error_proxy",
    "fake_quantize",
    "apply_joint_allocation",
]

CANDIDATE_BITS = [4, 8, 16]


def wanda_score(weight: "torch.Tensor", act_rms: "torch.Tensor") -> "torch.Tensor":
    """Wanda's per-weight pruning importance: |W_ij| * ||X_j||_2, where
    act_rms is the per-input-channel activation RMS over a calibration set.
    Lower score = safer to prune.
    """
    return weight.abs() * act_rms.unsqueeze(0)


def quant_error_proxy(weight: "torch.Tensor", act_rms: "torch.Tensor", bits: int) -> "torch.Tensor":
    """First-order per-weight quantization-error proxy at a candidate
    bit-width, weighted by the same activation RMS used by ``wanda_score``
    so pruning and quantization scores are directly comparable.
    """
    w_range = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    step = w_range / (2 ** bits)
    return (step / 2) * act_rms.unsqueeze(0)


def fake_quantize(weight: "torch.Tensor", bits: int) -> "torch.Tensor":
    """Symmetric per-row fake quantization (round-trip through an integer
    grid, dequantized back to float) — used to actually apply a chosen
    bit-width to a weight tensor in-place-equivalent form."""
    import torch  # noqa: F401  (imported for side effect of ensuring torch ops below work under lazy-import convention)

    scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / (2 ** (bits - 1) - 1)
    q = torch.clamp(torch.round(weight / scale), -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1)
    return q * scale


def apply_joint_allocation(model, target_names, act_rms_map, target_frac):
    """Jointly decide, per weight, whether to prune (zero) or quantize to
    4/8 bits, to hit an average-bits-per-weight budget of
    ``target_frac * 16`` across ``target_names`` layers of ``model``
    (any ``torch.nn.Module`` with ``named_modules()`` — not LLM-specific).

    For each weight, compares its Wanda pruning score against its 4-bit
    quantization-error proxy and takes the smaller (arg-min joint
    comparison, the paper's core "jointness" claim — verified in Section
    3.4 to actually drive the improvement, not merely having two action
    types available). Weights are then ranked by that joint score and the
    most aggressive action (prune or 4-bit) is greedily assigned starting
    from the least-harmful weights until the compression budget is met;
    all remaining weights default to 8-bit.

    Mutates ``model``'s weights in place and returns the achieved average
    bits/weight fraction (relative to a 16-bit dense baseline).
    """
    import torch

    name_to_module = dict(model.named_modules())
    total_original_bits = 0
    total_new_bits = 0
    for name in target_names:
        module = name_to_module[name]
        W = module.weight.data
        act_rms = act_rms_map[name].to(W.device)
        prune_term = wanda_score(W, act_rms)
        q_errors = {b: quant_error_proxy(W, act_rms, b) for b in CANDIDATE_BITS}

        n = W.numel()
        flat_prune = prune_term.reshape(-1)
        flat_q4 = q_errors[4].reshape(-1)

        best_action = torch.where(flat_prune <= flat_q4, torch.zeros_like(flat_prune), torch.ones_like(flat_prune))
        best_score = torch.minimum(flat_prune, flat_q4)

        original_bits = n * 16
        budget_bits = target_frac * original_bits
        default_bits = 8
        bits_if_aggressive = torch.where(best_action == 0, torch.zeros_like(best_score), torch.full_like(best_score, 4.0))
        order = torch.argsort(best_score)
        savings_per_weight = default_bits - bits_if_aggressive[order]
        cum_savings = torch.cumsum(savings_per_weight, dim=0)
        total_bits_if_none_aggressive = default_bits * n
        needed_savings = total_bits_if_none_aggressive - budget_bits
        if needed_savings <= 0:
            n_aggressive = 0
        else:
            n_aggressive = int(torch.searchsorted(cum_savings, torch.tensor(needed_savings, device=cum_savings.device)).item()) + 1
            n_aggressive = min(n_aggressive, n)

        assigned_bits = torch.full((n,), float(default_bits), device=W.device)
        agg_idx = order[:n_aggressive]
        assigned_bits[agg_idx] = bits_if_aggressive[agg_idx]

        achieved_bits_this_layer = assigned_bits.sum().item()
        total_original_bits += original_bits
        total_new_bits += achieved_bits_this_layer

        assigned_bits_2d = assigned_bits.reshape(W.shape).to(W.device)
        new_W = W.clone()
        prune_mask = assigned_bits_2d == 0
        q4_mask = assigned_bits_2d == 4
        q8_mask = assigned_bits_2d == default_bits
        if q4_mask.any():
            q4_full = fake_quantize(W, 4)
            new_W = torch.where(q4_mask, q4_full, new_W)
        if q8_mask.any():
            q8_full = fake_quantize(W, 8)
            new_W = torch.where(q8_mask, q8_full, new_W)
        new_W = torch.where(prune_mask, torch.zeros_like(W), new_W)
        module.weight.data.copy_(new_W)

    return total_new_bits / total_original_bits
