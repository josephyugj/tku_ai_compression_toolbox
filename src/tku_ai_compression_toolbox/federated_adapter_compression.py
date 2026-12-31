"""Topic 5 — Federated LoRA adapter communication-compression comparison:
quantization vs. sparsification.

Ported (verbatim algorithmic logic) from
``topic5-federated-peft-llm/experiments/code/full_matrix_v3_dirichlet.py``
(the real, executed script, including its 2026-08-02 bug fixes — the
design-skeleton files ``adapter_compression.py``, ``federated_simulator.py``,
``heterogeneous_lora.py``, ``non_iid_split.py`` in that topic's directory
were never executed). This is the method behind the paper's real result
(8-bit quantization halves upload size — 70.35MB vs. 140.57MB — at 0.001
nats loss difference; Top-25% sparsification is worse on both loss AND
bandwidth — see ``final_report/report.md`` Section 3.5).

``dirichlet_label_split`` is pure NumPy (no torch); the update-transform
functions (``rank_truncate``, ``quantize_update``, ``sparsify_update``,
``dense_bytes``) operate on LoRA adapter state dicts and require torch.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "dirichlet_label_split",
    "summarize_split_skew",
    "rank_truncate",
    "reconstruct_full_rank",
    "quantize_update",
    "sparsify_update",
    "dense_bytes",
]


def dirichlet_label_split(labels: np.ndarray, n_clients: int, alpha: float, seed: int,
                           n_classes: int | None = None) -> list[list[int]]:
    """Standard Dirichlet(alpha) label-skew federated split. For each class,
    draw a proportion vector ~ Dirichlet([alpha]*n_clients) and assign that
    class's example indices to clients accordingly. Lower alpha -> more
    skewed (non-IID) split; alpha=0.1 vs 1.0 are the paper's two settings.

    Includes the 2026-08-02 fix: the per-client index list is genuinely
    shuffled in place (an earlier version shuffled a throwaway copy and
    discarded the result, silently defeating the shuffle).
    """
    n_classes = n_classes if n_classes is not None else int(labels.max()) + 1
    rng = np.random.default_rng(seed)
    client_indices: list[list[int]] = [[] for _ in range(n_clients)]
    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet([alpha] * n_clients)
        split_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        splits = np.split(idx_c, split_points)
        for ci, s in enumerate(splits):
            client_indices[ci].extend(s.tolist())
    for ci in range(n_clients):
        if client_indices[ci]:
            idx_arr = np.array(client_indices[ci])
            rng.shuffle(idx_arr)
            client_indices[ci] = idx_arr.tolist()
    return client_indices


def summarize_split_skew(client_indices: list[list[int]], labels: np.ndarray) -> dict:
    """Per-client class-count table, to verify a Dirichlet split actually
    produced the intended skew."""
    table = {}
    for ci, idxs in enumerate(client_indices):
        counts: dict[int, int] = {}
        for i in idxs:
            c = int(labels[i])
            counts[c] = counts.get(c, 0) + 1
        table[ci] = counts
    return table


def rank_truncate(state, target_rank: int):
    """Real LoRA-rank truncation for communication compression: returns
    genuinely smaller A/B tensors (top-`target_rank` rows/columns by
    combined Frobenius norm), plus metadata to reconstruct the full rank
    for FedAvg aggregation. Requires torch (state values are tensors)."""
    import torch

    out = {}
    meta = {}
    pairs: dict[str, dict] = {}
    for n, t in state.items():
        base = n.replace("lora_A", "LORA").replace("lora_B", "LORA")
        pairs.setdefault(base, {})["A" if "lora_A" in n else "B"] = (n, t)
    for base, d in pairs.items():
        if "A" not in d or "B" not in d:
            for n, t in d.values():
                out[n] = t
            continue
        (nA, A), (nB, B) = d["A"], d["B"]
        r = A.shape[0]
        keep = min(target_rank, r)
        if keep == r:
            out[nA], out[nB] = A.clone(), B.clone()
            meta[base] = {"nA": nA, "nB": nB, "top_idx": None, "orig_r": r}
            continue
        row_norms = A.float().pow(2).sum(dim=1) + B.float().pow(2).sum(dim=0)
        top_idx = torch.argsort(row_norms, descending=True)[:keep]
        out[nA] = A[top_idx].clone()
        out[nB] = B[:, top_idx].clone()
        meta[base] = {"nA": nA, "nB": nB, "top_idx": top_idx, "orig_r": r}
    return out, meta


def reconstruct_full_rank(state, meta: dict):
    """Zero-pad a rank-truncated (and possibly quantized/sparsified) update
    back to its pre-truncation rank immediately before FedAvg combination —
    padding happens after receipt, so it does not add communication cost."""
    import torch

    out = dict(state)
    for base, m in meta.items():
        if m["top_idx"] is None:
            continue
        nA, nB, top_idx, r = m["nA"], m["nB"], m["top_idx"], m["orig_r"]
        smallA, smallB = state[nA], state[nB]
        fullA = torch.zeros(r, smallA.shape[1], dtype=smallA.dtype, device=smallA.device)
        fullB = torch.zeros(smallB.shape[0], r, dtype=smallB.dtype, device=smallB.device)
        fullA[top_idx] = smallA
        fullB[:, top_idx] = smallB
        out[nA], out[nB] = fullA, fullB
    return out


def quantize_update(state, bits):
    """Symmetric per-tensor quantization of a full LoRA adapter update
    (uploaded from client to server). Returns the dequantized state (for
    continued training use) and the real transmitted byte count."""
    import torch

    out = {}
    total_bits = 0
    for n, t in state.items():
        scale = t.abs().max().clamp(min=1e-8) / (2 ** (bits - 1) - 1)
        q = torch.clamp(torch.round(t / scale), -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1)
        out[n] = q * scale
        total_bits += t.numel() * bits + 32  # + one fp32 scale per tensor
    return out, total_bits // 8


def sparsify_update(state, keep_frac):
    """Top-k magnitude sparsification of a LoRA update. Note: byte
    accounting includes both the kept values (16-bit) AND their indices
    (32-bit each) — this is exactly what reproduces the paper's finding
    that sparsification can *increase* total communication cost despite
    transmitting fewer nonzero values."""
    import torch

    out = {}
    total_bits = 0
    for n, t in state.items():
        flat = t.reshape(-1)
        k = max(1, int(flat.numel() * keep_frac))
        topk = torch.topk(flat.abs(), k)
        mask = torch.zeros_like(flat, dtype=torch.bool)
        mask[topk.indices] = True
        new_flat = torch.where(mask, flat, torch.zeros_like(flat))
        out[n] = new_flat.reshape(t.shape)
        total_bits += k * (16 + 32)  # value bits + index bits per kept entry
    return out, total_bits // 8


def dense_bytes(state) -> int:
    """Uncompressed (fp16) transmission size of a LoRA update — the
    'no compression' baseline for comparison."""
    return sum(t.numel() * 16 for t in state.values()) // 8
