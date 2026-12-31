"""AI Model Compression Toolbox (NSTC 114WFD0410469, work items Y1Imp/Y2Imp).

Integrates the validated, real-executed core algorithms from this project's
seven research topics into one importable library. Every function/class in
this package is a faithful port of the exact code that produced each
topic's published numbers (see ``final_report/report.md`` and each
submodule's docstring for provenance and the specific paper result it is
tied to) — not a reimplementation from scratch, and not the never-executed
design-skeleton files that exist alongside the real scripts in some
topics' ``experiments/code/`` directories (see e.g. ``joint_prune_quant``'s
module docstring for a concrete example of that distinction).

Submodules (topic -> module -> target journal):
  1. hr_mpq                        - HR-MPQ mixed-precision quant.         IEEE TC
  2. nas_budget_diagnostic         - NAS training-budget reliability.      IEEE TEVC
  3. energy_estimator               - 3-tier fidelity roofline estimator.  IEEE TSUSC
  4. joint_prune_quant              - unified prune+quant sensitivity.     IEEE TNNLS
  5. federated_adapter_compression  - federated LoRA quant vs. sparsify.   IEEE IoT-J
  6. modality_aware_quant           - VLM modality-aware quantization.     IEEE TC
  7. single_loop_kd_prune           - single-loop pruning-aware KD.        IEEE TAI

Dependency tiers (see README.md for the full table):
  - Pure Python / NumPy / SciPy only, runs anywhere: hr_mpq, energy_estimator,
    nas_budget_diagnostic, plus the non-torch functions of modules 4-7.
  - Requires torch (CPU or GPU): the tensor-level functions of modules
    4-7 (wanda_score, rank_truncate, harm-based search's quantize/allocate
    steps, MaskedFFN, reverse_kld_loss, etc.) — none of these require a
    real downloaded LLM checkpoint, only ``torch.nn.Module`` objects with
    the right shapes/names, so they run on CPU in seconds.
  - Requires torch + transformers + peft + a real model checkpoint: only
    the *topics' own* full experiment scripts (unchanged, still living in
    each ``topicN.../experiments/code/`` directory) — this toolbox
    re-exports their validated algorithmic core, not their end-to-end
    training loops.
"""
from __future__ import annotations

__version__ = "0.1.0"

from . import hr_mpq
from . import nas_budget_diagnostic
from . import energy_estimator
from . import joint_prune_quant
from . import federated_adapter_compression
from . import modality_aware_quant
from . import single_loop_kd_prune

__all__ = [
    "__version__",
    "hr_mpq",
    "nas_budget_diagnostic",
    "energy_estimator",
    "joint_prune_quant",
    "federated_adapter_compression",
    "modality_aware_quant",
    "single_loop_kd_prune",
    "TOPICS",
]

TOPICS: list[dict] = [
    {
        "id": 1, "module": "hr_mpq", "work_item": "Y1S1/Y1S2",
        "title": "邊緣裝置硬體可實現之混合精度量化技術", "journal": "IEEE Transactions on Computers",
        "requires_torch": False,
    },
    {
        "id": 2, "module": "nas_budget_diagnostic", "work_item": "Y1S3",
        "title": "演化式邊緣硬體感知神經架構搜索中訓練雜訊之量化與所需規模校準方法論",
        "journal": "IEEE Transactions on Evolutionary Computation", "requires_torch": False,
    },
    {
        "id": 3, "module": "energy_estimator", "work_item": "Y1S4",
        "title": "基於有限校準錨點的壓縮技術能耗估計方法論",
        "journal": "IEEE Transactions on Sustainable Computing", "requires_torch": False,
    },
    {
        "id": 4, "module": "joint_prune_quant", "work_item": "Y2S1",
        "title": "統一權重敏感度準則之聯合剪枝—量化 LLM 壓縮",
        "journal": "IEEE Transactions on Neural Networks and Learning Systems", "requires_torch": True,
    },
    {
        "id": 5, "module": "federated_adapter_compression", "work_item": "Y2S2",
        "title": "Adapter 更新量化 vs. 稀疏化之聯邦 LoRA 通訊壓縮比較",
        "journal": "IEEE Internet of Things Journal", "requires_torch": "partial",
    },
    {
        "id": 6, "module": "modality_aware_quant", "work_item": "Y2S3",
        "title": "MBQ 式模態感知量化之邊緣硬體可實現性驗證",
        "journal": "IEEE Transactions on Computers", "requires_torch": "partial",
    },
    {
        "id": 7, "module": "single_loop_kd_prune", "work_item": "Y2S4",
        "title": "單迴圈剪枝感知蒸餾與參數高效恢復",
        "journal": "IEEE Transactions on Artificial Intelligence", "requires_torch": "partial",
    },
]
