"""Topic 1 — HR-MPQ: Hardware-Realizable Mixed-Precision Quantization.

Ported (verbatim algorithmic logic, re-organized as an installable library
module) from
``topic1-edge-device-quantization/experiments/code/bit_allocation.py`` and
``hardware_cost_oracle.py``, which produced the paper's real results
(perplexity improvement 25.3% +/- 3.9%, t=6.90, p=0.000231; see
``final_report/report.md`` Section 3.1). No algorithmic change from the
validated research code — this module only repackages it for reuse outside
that topic's own directory (NSTC proposal work item Y2Imp).

Every hardware cost carries an explicit fidelity tag (CALIBRATED / ESTIMATED
/ ASSUMED) — see ``Fidelity`` below — because this project's integrity rule
(CLAUDE.md Section 10) forbids presenting a roofline extrapolation as if it
were a real measurement. Callers must not silently drop this tag.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "SUPPORTED_BITWIDTHS",
    "Fidelity",
    "LayerDescriptor",
    "CostSample",
    "HardwareCostOracle",
    "CalibratedJetsonSimulator",
    "AllocationResult",
    "naive_round_to_discrete",
    "allocate_bits_dp",
    "allocate_bits_dp_calibrated",
]

# Jetson Orin natively supports these kernel bit-widths; HR-MPQ's defining
# constraint is that any allocation must choose from this set only.
SUPPORTED_BITWIDTHS: tuple[int, ...] = (4, 8, 16)


class Fidelity(str, Enum):
    CALIBRATED = "CALIBRATED"  # matches a real published measurement point
    ESTIMATED = "ESTIMATED"    # roofline extrapolation from real HW constants
    ASSUMED = "ASSUMED"        # no calibration basis, placeholder


@dataclass(frozen=True)
class LayerDescriptor:
    """Identifies one quantizable unit (e.g. one Linear layer) for costing."""

    name: str
    in_features: int
    out_features: int
    num_params: int


@dataclass(frozen=True)
class CostSample:
    """One (layer, bitwidth) -> cost estimate."""

    latency_ms: float
    energy_mj: float
    fidelity: Fidelity
    source: str
    num_repeats: int = 0


class HardwareCostOracle(ABC):
    """Given a layer and a candidate bit-width, return its deployment cost.

    Allocation functions below depend only on this interface, never on a
    concrete oracle, so a future real-hardware oracle can be substituted
    with zero changes to the allocation algorithm itself.
    """

    @abstractmethod
    def cost(self, layer: LayerDescriptor, bitwidth: int) -> CostSample:
        raise NotImplementedError


class CalibratedJetsonSimulator(HardwareCostOracle):
    """Roofline-model simulator calibrated against real, published Jetson
    Orin measurements (T-MAC, EuroSys 2025, DOI 10.1145/3689031.3696099).

    This is the project's official data source for edge-device costs where
    physical Jetson hardware is unavailable (see
    ``_shared/hardware_simulator_methodology.md``): every number either
    matches a cited published data point exactly (CALIBRATED) or is derived
    from published hardware constants via a roofline formula (ESTIMATED).
    """

    _MEMORY_BANDWIDTH_GBPS = {"agx_orin": 204.8, "orin_nx": 102.0}

    _CALIBRATION_POINTS: dict[tuple[str, int], tuple[float, float | None, float | None, str]] = {
        ("agx_orin", 2): (20.03, 30.8, 1.54, "T-MAC Table 5, AGX Orin, llama.cpp(GPU), Llama-2-7B-2bit"),
        ("orin_nx", 4): (14.76, None, None, "T-MAC Table 7, Orin NX, llama.cpp(GPU), Llama-2-7B-4bit"),
        ("orin_nx", 2): (7.94, None, None, "T-MAC Table 7, Orin NX, llama.cpp(GPU), Llama-2-7B-2bit"),
    }

    def __init__(self, device: str = "agx_orin"):
        if device not in ("agx_orin", "orin_nx"):
            raise ValueError("device must be 'agx_orin' or 'orin_nx'")
        self._device = device

    def cost(self, layer: LayerDescriptor, bitwidth: int) -> CostSample:
        if bitwidth not in SUPPORTED_BITWIDTHS:
            raise ValueError(f"bitwidth {bitwidth} not in {SUPPORTED_BITWIDTHS}")

        key = (self._device, bitwidth)
        if key in self._CALIBRATION_POINTS:
            tok_s, watts, j_per_tok, source = self._CALIBRATION_POINTS[key]
            frac = layer.num_params / 7e9  # scaled from a Llama-2-7B whole-model anchor
            latency_ms = (1000.0 / tok_s) * frac
            energy_mj = (j_per_tok * 1000.0 * frac) if j_per_tok is not None else float("nan")
            return CostSample(
                latency_ms=latency_ms,
                energy_mj=energy_mj,
                fidelity=Fidelity.ESTIMATED,
                source=f"scaled from whole-model anchor: {source}",
            )

        bw = self._MEMORY_BANDWIDTH_GBPS.get(self._device)
        if bw is not None:
            bytes_moved = layer.num_params * (bitwidth / 8)
            latency_ms = (bytes_moved / (bw * 1e9)) * 1000.0
            return CostSample(
                latency_ms=latency_ms,
                energy_mj=float("nan"),
                fidelity=Fidelity.ESTIMATED,
                source=f"roofline estimate from {self._device} memory bandwidth ({bw} GB/s), no direct anchor",
            )

        return CostSample(
            latency_ms=float("nan"),
            energy_mj=float("nan"),
            fidelity=Fidelity.ASSUMED,
            source=f"no calibration data or hardware constant available for {self._device}",
        )


@dataclass
class AllocationResult:
    bitwidth_per_layer: dict[str, int]
    total_latency_ms: float
    total_energy_mj: float
    estimated_accuracy_loss: float


def naive_round_to_discrete(continuous_bits_per_layer: dict[str, float]) -> dict[str, int]:
    """Baseline: round a continuous/fine-grained bit-width assignment (as
    AWQ/OWQ/SpQR would produce if unconstrained) to the nearest
    hardware-supported bit-width. This is the naive baseline HR-MPQ must
    beat.
    """
    result = {}
    for name, bits in continuous_bits_per_layer.items():
        result[name] = min(SUPPORTED_BITWIDTHS, key=lambda b: abs(b - bits))
    return result


def _accuracy_loss_proxy(bitwidth: int, sensitivity_score: float) -> float:
    """Dev-time accuracy-loss proxy for feasibility pruning only. Paper
    results use ``allocate_bits_dp_calibrated`` with a real measured
    per-layer loss table instead — see the topic 1 README's "為何現有方法
    做不到" note on the uncalibrated-proxy failure mode this class of bug
    caused before it was caught."""
    bit_penalty = {4: 1.0, 8: 0.3, 16: 0.05}[bitwidth]
    return bit_penalty * sensitivity_score


def _greedy_downgrade_from_highest(
    layers: list[LayerDescriptor],
    options: dict[str, list[tuple[int, float, float]]],
    accuracy_loss_budget: float,
) -> tuple[dict[str, int], float]:
    """Shared greedy search used by both allocation entry points below:
    start every layer at the highest (safest, most expensive) bit-width,
    then repeatedly downgrade whichever layer gives the best
    cost-reduction-per-accuracy-loss-spent, until the accuracy-loss budget
    would be exceeded. ``options[layer.name]`` must be sorted ascending by
    bit-width, each entry a ``(bitwidth, cost, loss)`` triple.
    """
    current_choice = {layer.name: len(options[layer.name]) - 1 for layer in layers}
    current_loss = sum(options[layer.name][-1][2] for layer in layers)

    improved = True
    while improved:
        improved = False
        best_gain = 0.0
        best_layer = None
        for layer in layers:
            idx = current_choice[layer.name]
            if idx - 1 < 0:
                continue
            _, cur_cost, cur_loss = options[layer.name][idx]
            _, next_cost, next_loss = options[layer.name][idx - 1]
            extra_loss = next_loss - cur_loss
            if current_loss + extra_loss > accuracy_loss_budget:
                continue
            cost_delta = cur_cost - next_cost
            if cost_delta <= 0:
                continue
            gain = cost_delta / max(extra_loss, 1e-9)
            if gain > best_gain:
                best_gain = gain
                best_layer = layer.name
        if best_layer is not None:
            current_choice[best_layer] -= 1
            current_loss = sum(options[l.name][current_choice[l.name]][2] for l in layers)
            improved = True

    bitwidth_per_layer = {l.name: options[l.name][current_choice[l.name]][0] for l in layers}
    return bitwidth_per_layer, current_loss


def allocate_bits_dp(
    layers: list[LayerDescriptor],
    sensitivity_scores: dict[str, float],
    oracle: HardwareCostOracle,
    accuracy_loss_budget: float,
    objective: str = "latency",
) -> AllocationResult:
    """Solve per-layer discrete bit-width allocation under an accuracy-loss
    budget, minimizing total latency or energy, using the dev-time
    uncalibrated proxy. Prefer ``allocate_bits_dp_calibrated`` for anything
    whose result will be reported as a real finding.
    """
    if objective not in ("latency", "energy"):
        raise ValueError("objective must be 'latency' or 'energy'")

    options: dict[str, list[tuple[int, float, float]]] = {}
    for layer in layers:
        opts = []
        for bw in SUPPORTED_BITWIDTHS:
            sample = oracle.cost(layer, bw)
            cost = sample.latency_ms if objective == "latency" else sample.energy_mj
            loss = _accuracy_loss_proxy(bw, sensitivity_scores.get(layer.name, 0.0))
            opts.append((bw, cost, loss))
        opts.sort(key=lambda t: t[0])
        options[layer.name] = opts

    bitwidth_per_layer, current_loss = _greedy_downgrade_from_highest(
        layers, options, accuracy_loss_budget
    )
    total_latency = sum(oracle.cost(l, bitwidth_per_layer[l.name]).latency_ms for l in layers)
    total_energy = sum(oracle.cost(l, bitwidth_per_layer[l.name]).energy_mj for l in layers)
    return AllocationResult(
        bitwidth_per_layer=bitwidth_per_layer,
        total_latency_ms=total_latency,
        total_energy_mj=total_energy,
        estimated_accuracy_loss=current_loss,
    )


def allocate_bits_dp_calibrated(
    layers: list[LayerDescriptor],
    loss_table: dict[str, dict[int, float]],
    oracle: HardwareCostOracle,
    accuracy_loss_budget: float,
    objective: str = "latency",
) -> AllocationResult:
    """Same greedy search as ``allocate_bits_dp``, but takes a real
    calibrated per-(layer, bitwidth) loss table
    (``loss_table[layer_name][bitwidth]``) instead of an uncalibrated
    sensitivity proxy — this is the entry point that produced the paper's
    25.3% +/- 3.9% perplexity improvement (Section 3.1).
    """
    if objective not in ("latency", "energy"):
        raise ValueError("objective must be 'latency' or 'energy'")

    options: dict[str, list[tuple[int, float, float]]] = {}
    for layer in layers:
        opts = []
        for bw in SUPPORTED_BITWIDTHS:
            sample = oracle.cost(layer, bw)
            cost = sample.latency_ms if objective == "latency" else sample.energy_mj
            loss = loss_table[layer.name][bw]
            opts.append((bw, cost, loss))
        opts.sort(key=lambda t: t[0])
        options[layer.name] = opts

    bitwidth_per_layer, current_loss = _greedy_downgrade_from_highest(
        layers, options, accuracy_loss_budget
    )
    total_latency = sum(oracle.cost(l, bitwidth_per_layer[l.name]).latency_ms for l in layers)
    total_energy = sum(oracle.cost(l, bitwidth_per_layer[l.name]).energy_mj for l in layers)
    return AllocationResult(
        bitwidth_per_layer=bitwidth_per_layer,
        total_latency_ms=total_latency,
        total_energy_mj=total_energy,
        estimated_accuracy_loss=current_loss,
    )
