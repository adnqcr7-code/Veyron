"""
Regression test for the fused-QKV naming bug found via real-model blind
testing (GPT-2's c_attn convention was not recognized), plus a smoke
test of the full blind-scoring pipeline against a synthetic ground truth.
"""
from __future__ import annotations
from veyron.checkpoint import TensorRecord
from veyron.structure import infer_architecture
from veyron.hypotheses import generate_hypotheses
from veyron.blind_score import build_scorecard
from veyron.ground_truth import ground_truth_unavailable


def _fake_record(name, shape):
    return TensorRecord(
        name=name, shape=shape, dtype="float32",
        numel=1, stats={"mean": 0.0, "std": 1.0, "sparsity": 0.0},
        fingerprint="x",
    )


def test_fused_qkv_naming_detected():
    """GPT-2-style fused QKV (c_attn) must be detected as attention,
    not just split-QKV (q_proj/k_proj/v_proj) naming."""
    records = [
        _fake_record("transformer.h.0.attn.c_attn.weight", (768, 2304)),
        _fake_record("transformer.h.0.mlp.c_fc.weight", (768, 3072)),
        _fake_record("transformer.h.0.ln_1.weight", (768,)),
    ]
    findings = infer_architecture(records)
    types = {f["type"] for f in findings}
    assert "attention" in types
    assert "feed_forward" in types
    assert "architecture_family" in types


def test_split_qkv_naming_still_detected():
    """Don't regress the original Llama-style split QKV detection."""
    records = [
        _fake_record("model.layers.0.self_attn.q_proj.weight", (768, 768)),
        _fake_record("model.layers.0.self_attn.k_proj.weight", (768, 768)),
        _fake_record("model.layers.0.mlp.gate_proj.weight", (768, 3072)),
    ]
    findings = infer_architecture(records)
    types = {f["type"] for f in findings}
    assert "attention" in types
    assert "feed_forward" in types


def test_training_objective_hypothesis_fires_on_fused_qkv():
    records = [_fake_record("transformer.h.0.attn.c_attn.weight", (768, 2304))]
    hyps = generate_hypotheses(records)
    assert any(h["type"] == "training_objective_clue" for h in hyps)


def test_insufficient_evidence_when_no_ground_truth():
    scorecard = build_scorecard([], [], ground_truth_unavailable("no config"))
    assert scorecard["architecture"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert scorecard["data"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert scorecard["lineage"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert scorecard["overall_forensic_reliability"] is None
