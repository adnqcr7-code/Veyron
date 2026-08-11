from veyron.checkpoint import TensorRecord
from veyron.structure import infer_architecture


def record(name, shape):
    return TensorRecord(name, shape, "float32", 1, {"mean": 0.0, "std": 1.0, "sparsity": 0.0}, "x")


def test_fused_qkv_geometry_and_gated_ffn_are_reported():
    records = [
        record("model.layers.0.self_attn.qkv.weight", (2304, 768)),
        record("model.layers.0.mlp.gate_proj.weight", (3072, 768)),
        record("model.layers.0.mlp.down_proj.weight", (768, 3072)),
    ]
    findings = {item["type"]: item for item in infer_architecture(records)}
    assert findings["attention_layout"]["value"] == "fused-qkv-like"
    assert findings["feed_forward_layout"]["value"]["gated"] is True
    assert findings["hidden_size_clue"]["value"] == 768
