"""Real, runnable smoke test for hr_mpq.py — pure Python, no torch needed."""
from tku_ai_compression_toolbox.hr_mpq import (
    LayerDescriptor,
    CalibratedJetsonSimulator,
    allocate_bits_dp,
    allocate_bits_dp_calibrated,
    naive_round_to_discrete,
    Fidelity,
)


def test_naive_round_to_discrete():
    result = naive_round_to_discrete({"a": 6.5, "b": 15.9, "c": 3.1})
    assert result == {"a": 8, "b": 16, "c": 4}, result


def test_calibrated_jetson_simulator_fidelity_tags():
    oracle = CalibratedJetsonSimulator(device="agx_orin")
    layer = LayerDescriptor(name="l0", in_features=1024, out_features=1024, num_params=1024 * 1024)
    sample_2bit_like = oracle.cost(layer, 16)  # no direct anchor at 16-bit -> ESTIMATED via roofline
    assert sample_2bit_like.fidelity == Fidelity.ESTIMATED, sample_2bit_like

    oracle_nx = CalibratedJetsonSimulator(device="orin_nx")
    sample_anchor = oracle_nx.cost(layer, 4)  # direct anchor exists
    assert sample_anchor.fidelity == Fidelity.ESTIMATED  # scaled from anchor, still tagged ESTIMATED
    assert sample_anchor.latency_ms > 0


def test_allocate_bits_dp_respects_budget_and_beats_all_high():
    layers = [
        LayerDescriptor(name=f"layer_{i}", in_features=1024, out_features=1024, num_params=1024 * 1024)
        for i in range(8)
    ]
    sensitivity = {l.name: 0.1 * (i % 3) for i, l in enumerate(layers)}
    oracle = CalibratedJetsonSimulator()

    all_high = allocate_bits_dp(layers, sensitivity, oracle, accuracy_loss_budget=0.0, objective="latency")
    assert all(bw == 16 for bw in all_high.bitwidth_per_layer.values()), all_high

    budgeted = allocate_bits_dp(layers, sensitivity, oracle, accuracy_loss_budget=2.0, objective="latency")
    assert budgeted.estimated_accuracy_loss <= 2.0 + 1e-9
    assert budgeted.total_latency_ms <= all_high.total_latency_ms


def test_allocate_bits_dp_calibrated_uses_real_loss_table():
    layers = [LayerDescriptor(name="l0", in_features=512, out_features=512, num_params=512 * 512)]
    # A real per-layer calibrated loss table (e.g. from single-layer ablation).
    loss_table = {"l0": {4: 5.0, 8: 1.0, 16: 0.0}}
    oracle = CalibratedJetsonSimulator()

    result = allocate_bits_dp_calibrated(layers, loss_table, oracle, accuracy_loss_budget=1.5, objective="latency")
    assert result.bitwidth_per_layer["l0"] == 8, result  # budget allows downgrade to 8 (loss=1.0) but not 4 (loss=5.0)
    assert result.estimated_accuracy_loss == 1.0


