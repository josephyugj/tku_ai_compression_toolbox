"""Topic 6 — Modality-aware mixed-precision quantization for vision-language
models (MBQ-style harm-ratio search), hardware-realizable variant.

Ported (verbatim algorithmic logic) from
``topic6-multimodal-mixed-precision-quant/experiments/code/run_full_experiment_v3.py``
(the real, executed script). This is the method behind the paper's real
result (language/vision sensitivity ratio 3.1-4.4x on a real 2B-parameter
VLM, Qwen2-VL-2B-Instruct; selected 16-bit language / 4-bit vision
configuration confirmed Pareto-optimal — see ``final_report/report.md``
Section 3.6).

``harm``/``round_to_native``/``search_min_size`` are pure Python (no torch).
``fake_quantize``/``apply_allocation``/snapshot-restore require torch and a
real model with ``named_modules()`` (any ``torch.nn.Module``, not
VLM-specific — the language/vision split is driven purely by whether
``"visual"`` appears in a module's name, matching this project's VLM
convention).
"""
from __future__ import annotations

NATIVE_BITS: list[int] = [4, 8, 16]

__all__ = [
    "NATIVE_BITS",
    "round_to_native",
    "harm",
    "search_min_size",
    "fake_quantize",
    "apply_allocation",
    "snapshot_linear_weights",
    "restore_weights",
]


def round_to_native(bits: int, native: list[int] = NATIVE_BITS) -> int:
    """Round a continuous/fine-grained bit-width to the nearest
    hardware-native value (same hardware-realizability constraint as
    Topic 1's HR-MPQ)."""
    return min(native, key=lambda b: abs(b - bits))


def harm(lang_bits: int, vis_bits: int, lang_sens: float, vis_sens: float) -> float:
    """Modality-weighted precision-loss proxy: higher per-modality
    sensitivity * more bits removed (relative to fp16) = more harm. Both
    sensitivity magnitudes should come from real measured gradients (this
    paper: full backward-pass gradient norms over all 56 layers), not
    assumed values."""
    return lang_sens * (16 - lang_bits) + vis_sens * (16 - vis_bits)


def search_min_size(
    lang_sens_for_harm: float,
    vis_sens_for_harm: float,
    harm_budget: float,
    lang_params: int,
    vis_params: int,
    grid: list[int] = NATIVE_BITS,
) -> dict:
    """Real greedy grid search: among all (lang_bits, vis_bits) pairs in
    grid x grid whose ``harm(...) <= harm_budget``, return the one with the
    smallest real model size (bytes). This is the search that identified
    the paper's Pareto-optimal 16-bit language / 4-bit vision
    configuration.
    """
    best = None
    for lb in grid:
        for vb in grid:
            h = harm(lb, vb, lang_sens_for_harm, vis_sens_for_harm)
            if h > harm_budget + 1e-12:
                continue
            size = lang_params * lb / 8 + vis_params * vb / 8
            if best is None or size < best["size_bytes"]:
                best = {"language_bits": lb, "vision_bits": vb, "size_bytes": size, "harm": h}
    return best


def fake_quantize(weight, bits: int):
    """Symmetric per-row fake quantization, identical convention to
    Topics 1/4/7 for cross-topic consistency. Requires torch."""
    import torch

    if bits >= 16:
        return weight.clone()
    scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / (2 ** (bits - 1) - 1)
    q = torch.clamp(torch.round(weight / scale), -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1)
    return q * scale


def apply_allocation(model, orig_weights: dict, language_bits: int, vision_bits: int) -> None:
    """In-place fake-quantize every Linear layer's weight: vision-tower
    layers (name contains "visual") at ``vision_bits``, everything else at
    ``language_bits``. ``orig_weights`` must already contain a clone of
    every touched parameter — see ``snapshot_linear_weights``/
    ``restore_weights`` below for the paired snapshot/restore pattern used
    to test many allocations against the same base model without
    re-downloading it each time.
    """
    import torch

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name not in orig_weights:
            continue
        bits = vision_bits if "visual" in name else language_bits
        with torch.no_grad():
            module.weight.data.copy_(fake_quantize(orig_weights[name], bits))


def snapshot_linear_weights(model) -> dict:
    import torch

    return {
        name: module.weight.data.clone()
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }


def restore_weights(model, orig_weights: dict) -> None:
    import torch

    for name, module in model.named_modules():
        if name in orig_weights:
            with torch.no_grad():
                module.weight.data.copy_(orig_weights[name])
