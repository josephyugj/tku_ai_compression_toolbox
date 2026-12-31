"""Topic 3 — 3-tier fidelity (CALIBRATED / ESTIMATED / ASSUMED) roofline
energy and latency estimator for compressed models on edge hardware.

Ported (verbatim algorithmic logic) from
``topic3-compression-energy-tradeoff/experiments/code/energy_measurement.py``
and ``compression_variants.py``'s estimation-matrix builder, which produced
the paper's real findings (structured pruning at 75% sparsity -> -75%
latency; unstructured pruning -> 0% change; roofline formula underestimates
true latency by 2.0-18.2x — see ``final_report/report.md`` Section 3.3).

This estimator is deliberately NOT a physical measurement device: every
number either matches a cited published data point (still tagged ESTIMATED,
never CALIBRATED — see Section III-C of the topic 3 paper for why even the
exact-anchor match is not promoted to CALIBRATED) or is derived via a
roofline formula from published hardware constants. Any caller presenting
these numbers as measurements violates this project's integrity rule
(CLAUDE.md Section 10).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Fidelity",
    "EnergyEstimate",
    "CalibratedRooflineEstimator",
    "MODEL_FAMILIES",
    "BIT_WIDTHS",
    "MatrixRow",
    "build_estimation_matrix",
    "summarize_by_fidelity",
]


class Fidelity(str, Enum):
    CALIBRATED = "CALIBRATED"
    ESTIMATED = "ESTIMATED"
    ASSUMED = "ASSUMED"


@dataclass
class EnergyEstimate:
    mean_joules_per_inference: float
    latency_ms: float
    fidelity: Fidelity
    source: str


# Real, published calibration anchor: T-MAC, EuroSys 2025,
# DOI 10.1145/3689031.3696099, Table 5 (AGX Orin, Llama-2-7B, 2-bit).
_AGX_ORIN_2BIT_ANCHOR = {
    "llama.cpp_cpu": (7.08, 15.0, 2.12),
    "llama.cpp_gpu": (20.03, 30.8, 1.54),
    "tmac_cpu": (15.62, 10.4, 0.66),
}
_AGX_ORIN_MEMORY_BW_GBPS = 204.8  # T-MAC Table 2
_LLAMA2_7B_PARAMS = 7e9


class CalibratedRooflineEstimator:
    """Roofline-model energy/latency estimator, calibrated against the
    single real anchor above. See the topic 3 README for the documented
    limitation this exposed: with only one calibration anchor, 32 of 40
    matrix cells fall in the ASSUMED tier and may carry similar-magnitude
    underestimation error.
    """

    def estimate(
        self,
        *,
        model_family: str,
        param_count: int,
        bit_width: int,
        is_structured_pruning: bool | None,
        sparsity_ratio: float,
        is_distilled: bool,
        device: str,
    ) -> EnergyEstimate:
        if device != "agx_orin":
            return EnergyEstimate(
                mean_joules_per_inference=float("nan"),
                latency_ms=float("nan"),
                fidelity=Fidelity.ASSUMED,
                source=f"no calibration data for device={device!r} in this estimator",
            )

        is_llm_scale_2bit = (
            model_family.lower() in ("llm", "transformer", "llama")
            and bit_width == 2
            and not is_structured_pruning
            and sparsity_ratio == 0.0
            and not is_distilled
        )
        if is_llm_scale_2bit:
            tok_s, watts, j_per_tok = _AGX_ORIN_2BIT_ANCHOR["llama.cpp_gpu"]
            frac = param_count / _LLAMA2_7B_PARAMS
            return EnergyEstimate(
                mean_joules_per_inference=j_per_tok * frac,
                latency_ms=(1000.0 / tok_s) * frac,
                fidelity=Fidelity.ESTIMATED,
                source="scaled from T-MAC Table 5 (AGX Orin, Llama-2-7B, 2-bit, llama.cpp GPU)",
            )

        pruning_frac, pruning_note = self._pruning_memory_reduction(is_structured_pruning, sparsity_ratio)

        if model_family.lower() in ("cnn", "resnet", "mobilenet", "efficientnet"):
            bytes_moved = param_count * (bit_width / 8) * pruning_frac
            latency_ms = (bytes_moved / (_AGX_ORIN_MEMORY_BW_GBPS * 1e9)) * 1000.0
            return EnergyEstimate(
                mean_joules_per_inference=float("nan"),
                latency_ms=latency_ms,
                fidelity=Fidelity.ASSUMED,
                source=(
                    "roofline extrapolation from AGX Orin memory bandwidth only "
                    "(204.8 GB/s, T-MAC Table 2); no CNN-on-Orin energy anchor exists" + pruning_note
                ),
            )

        bytes_moved = param_count * (bit_width / 8) * pruning_frac
        latency_ms = (bytes_moved / (_AGX_ORIN_MEMORY_BW_GBPS * 1e9)) * 1000.0
        base_fidelity = Fidelity.ESTIMATED if bit_width in (4, 8, 16) else Fidelity.ASSUMED
        fidelity = Fidelity.ASSUMED if (sparsity_ratio > 0.0 and not is_structured_pruning) else base_fidelity
        return EnergyEstimate(
            mean_joules_per_inference=float("nan"),
            latency_ms=latency_ms,
            fidelity=fidelity,
            source="roofline extrapolation from AGX Orin memory bandwidth, no power anchor for this setting"
            + pruning_note,
        )

    @staticmethod
    def _pruning_memory_reduction(is_structured_pruning: bool | None, sparsity_ratio: float) -> tuple[float, str]:
        """Structured pruning shrinks the dense tensor, so memory traffic
        drops proportionally. Unstructured pruning does NOT reduce bytes
        moved under a dense-GEMM roofline model, because NVIDIA Ampere
        Tensor Cores only accelerate structured 2:4 sparsity — this is the
        paper's core RQ1 finding (structured -75% latency vs. unstructured
        0% change at 75% sparsity).
        """
        if sparsity_ratio <= 0.0:
            return 1.0, ""
        if is_structured_pruning:
            return (1.0 - sparsity_ratio), (
                f"; structured pruning at sparsity={sparsity_ratio:.2f} assumed to reduce "
                "bytes moved proportionally (whole channels/filters removed -> smaller dense tensor)"
            )
        return 1.0, (
            f"; unstructured pruning at sparsity={sparsity_ratio:.2f} assumed to give ZERO "
            "latency/memory-traffic reduction under dense GEMM inference kernels"
        )


MODEL_FAMILIES: list[tuple[str, int]] = [
    ("resnet", 25_000_000),
    ("mobilenet", 5_000_000),
    ("efficientnet", 5_300_000),
    ("llm", 1_500_000_000),
]
BIT_WIDTHS = (16, 8, 4, 2)
DEVICES = ("agx_orin",)
PRUNING_BIT_WIDTH = 8
PRUNING_SPARSITIES = (0.5, 0.75)
DISTILL_ILLUSTRATIVE_STUDENT_FRACTIONS = (0.5, 0.25)


@dataclass
class MatrixRow:
    model_family: str
    param_count: int
    bit_width: int
    device: str
    setting: str
    estimate: EnergyEstimate


def build_estimation_matrix() -> list[MatrixRow]:
    """Run CalibratedRooflineEstimator over the full (model x setting x
    device) grid and return every row with its fidelity tag attached —
    reproduces the exact matrix behind Section 3.3's headline numbers.
    """
    estimator = CalibratedRooflineEstimator()
    rows: list[MatrixRow] = []
    for family, params in MODEL_FAMILIES:
        for device in DEVICES:
            for bw in BIT_WIDTHS:
                est = estimator.estimate(
                    model_family=family, param_count=params, bit_width=bw,
                    is_structured_pruning=False, sparsity_ratio=0.0,
                    is_distilled=False, device=device,
                )
                rows.append(MatrixRow(family, params, bw, device, f"baseline_{bw}bit", est))

            for structured in (True, False):
                for sparsity in PRUNING_SPARSITIES:
                    est = estimator.estimate(
                        model_family=family, param_count=params, bit_width=PRUNING_BIT_WIDTH,
                        is_structured_pruning=structured, sparsity_ratio=sparsity,
                        is_distilled=False, device=device,
                    )
                    kind = "structured" if structured else "unstructured"
                    rows.append(MatrixRow(family, params, PRUNING_BIT_WIDTH, device, f"prune_{kind}_{sparsity:.2f}", est))

            for frac in DISTILL_ILLUSTRATIVE_STUDENT_FRACTIONS:
                student_params = int(params * frac)
                est = estimator.estimate(
                    model_family=family, param_count=student_params, bit_width=PRUNING_BIT_WIDTH,
                    is_structured_pruning=False, sparsity_ratio=0.0,
                    is_distilled=True, device=device,
                )
                rows.append(MatrixRow(family, student_params, PRUNING_BIT_WIDTH, device, f"distill_illustrative_{frac:.2f}x", est))
    return rows


def summarize_by_fidelity(rows: list[MatrixRow]) -> dict[str, int]:
    counts = {f.value: 0 for f in Fidelity}
    for row in rows:
        counts[row.estimate.fidelity.value] += 1
    return counts
