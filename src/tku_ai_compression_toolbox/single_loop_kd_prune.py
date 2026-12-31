"""Topic 7 — Single-loop pruning-aware distillation with reverse-KLD and
PEFT (LoRA) recovery.

Ported (verbatim algorithmic logic, including the critical 2026-08-03 bug
fix — hard-thresholded mask gating before perplexity evaluation, not the
soft training-time gate; an earlier version evaluated the wrong,
effectively-unpruned model and reported perplexity errors up to 92%,
caught only by a fully independent three-role review — see
``topic7-kd-peft-llm-fusion/paper/supplementary_material.tex``) from
``topic7-kd-peft-llm-fusion/experiments/code/full_run_v3_flops_matched.py``
(the real, executed script — the design-skeleton files
``lora_pruning_mask.py``, ``reverse_kld_loss.py``, ``joint_training_loop.py``
in that topic's directory were never executed; every function body there
raises ``NotImplementedError``).

This is the method behind the paper's real, control-variable-dependent
finding (Section 3.7 of ``final_report/report.md``): whether single-loop
joint pruning+distillation beats a sequential prune-then-distill baseline
on training cost depends on which resource (total optimizer steps vs.
teacher forward-pass calls) is held fixed as the fairness control variable
— a genuine methodological finding about compression research itself, not
just about this one method.

Requires ``torch`` and (for ``MaskedFFN``) a PEFT-wrapped
``transformers`` causal-LM model.
"""
from __future__ import annotations

__all__ = [
    "REG_WEIGHT_START",
    "REG_WEIGHT_END",
    "MaskedFFN",
    "reverse_kld_loss",
    "mask_flip_rate",
    "reg_weight_at",
]

REG_WEIGHT_START = 1.0
REG_WEIGHT_END = 30.0


class MaskedFFN:
    """Learnable per-layer FFN-intermediate-channel gate, installed via
    forward-pre-hooks on each transformer layer's ``mlp.down_proj`` input.
    Two gating modes:

    - Soft (``hard_eval=False``, the default, used during training): a
      differentiable sigmoid gate, so the pruning decision itself is
      trainable jointly with the LoRA adapters and the distillation loss.
    - Hard (``hard_eval=True``, set via ``set_hard_eval(True)`` before
      evaluation): a thresholded 0/1 gate at 0.5, so perplexity is measured
      on the model a real deployment would actually run — channels below
      threshold are genuinely zeroed, not merely down-weighted. This
      distinction is the exact fix for the mask-removal-order bug described
      in the module docstring above; always call ``set_hard_eval(True)``
      before computing perplexity on a "pruned" model with this class.
    """

    def __init__(self, peft_model, intermediate_size: int, n_layers: int, device):
        import torch
        import torch.nn as nn

        self.logits = nn.Parameter(torch.full((n_layers, intermediate_size), 4.0, device=device))
        self.handles = []
        self.hard_eval = False
        name_to_module = dict(peft_model.named_modules())
        for i in range(n_layers):
            mod = name_to_module[f"base_model.model.model.layers.{i}.mlp.down_proj"]
            self.handles.append(mod.register_forward_pre_hook(self._make_hook(i)))

    def _make_hook(self, layer_idx):
        import torch

        def hook(module, args):
            x = args[0]
            if self.hard_eval:
                gate = (torch.sigmoid(self.logits[layer_idx]) > 0.5).to(x.dtype)
            else:
                gate = torch.sigmoid(self.logits[layer_idx]).to(x.dtype)
            return (x * gate,)

        return hook

    def set_hard_eval(self, hard: bool) -> None:
        self.hard_eval = hard

    def sparsity(self):
        import torch

        return 1.0 - torch.sigmoid(self.logits).mean()

    def remove(self):
        """IMPORTANT: only call this AFTER any perplexity/accuracy
        evaluation you intend to report as "the pruned model's" result —
        removing the hooks restores the full, unpruned forward pass. This
        ordering is exactly what the 2026-08-03 bug got wrong."""
        for h in self.handles:
            h.remove()


def reverse_kld_loss(student_logits, teacher_logits):
    """Reverse KL divergence D_KL(student || teacher), the mode-seeking
    distillation loss used in this paper (MiniLLM-style) instead of
    forward KLD — mean-reduced over the batch."""
    import torch.nn.functional as F

    student_logp = F.log_softmax(student_logits.float(), dim=-1)
    teacher_logp = F.log_softmax(teacher_logits.float(), dim=-1)
    student_p = student_logp.exp()
    kld = (student_p * (student_logp - teacher_logp)).sum(dim=-1)
    return kld.mean()


def mask_flip_rate(prev_hard, cur_hard) -> float:
    """Fraction of hard-gate decisions that changed between two snapshots
    — a mask-convergence diagnostic (high flip rate late in training
    indicates the pruning decision has not stabilized)."""
    return (prev_hard != cur_hard).float().mean().item()


def reg_weight_at(step: int, ramp_len: int) -> float:
    """Linear ramp of the sparsity-regularization weight from
    ``REG_WEIGHT_START`` to ``REG_WEIGHT_END`` over the first ``ramp_len``
    steps, then held constant — avoids collapsing all channels to zero
    before the LoRA adapters have learned anything useful."""
    frac = min(1.0, step / max(1, ramp_len))
    return REG_WEIGHT_START + (REG_WEIGHT_END - REG_WEIGHT_START) * frac
