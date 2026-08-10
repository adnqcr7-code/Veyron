from __future__ import annotations
from pathlib import Path
import json, tempfile

def _make_state_dict(torch, kind="base"):
    torch.manual_seed(7 if kind == "base" else 13)
    d = 32
    v = 64
    layers = 3
    state = {
        "model.embed_tokens.weight": torch.randn(v, d) * 0.02,
        "model.norm.weight": torch.ones(d),
        "lm_head.weight": torch.randn(v, d) * 0.02,
    }
    for i in range(layers):
        prefix = f"model.layers.{i}"
        state[f"{prefix}.self_attn.q_proj.weight"] = torch.randn(d, d) * 0.02
        state[f"{prefix}.self_attn.k_proj.weight"] = torch.randn(d, d) * 0.02
        state[f"{prefix}.self_attn.v_proj.weight"] = torch.randn(d, d) * 0.02
        state[f"{prefix}.self_attn.o_proj.weight"] = torch.randn(d, d) * 0.02
        state[f"{prefix}.mlp.gate_proj.weight"] = torch.randn(d*4, d) * 0.02
        state[f"{prefix}.mlp.up_proj.weight"] = torch.randn(d*4, d) * 0.02
        state[f"{prefix}.mlp.down_proj.weight"] = torch.randn(d, d*4) * 0.02
        state[f"{prefix}.input_layernorm.weight"] = torch.ones(d)
        state[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(d)
    return state

def run_benchmark():
    import torch
    from .checkpoint import load_checkpoint
    from .structure import infer_architecture

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "synthetic.pt"
        truth = {
            "architecture_family": "transformer-like",
            "layers": 3,
            "hidden_size": 32,
            "parameter_count": sum(v.numel() for v in _make_state_dict(torch).values())
        }
        torch.save(_make_state_dict(torch), path)
        records = load_checkpoint(path)
        findings = infer_architecture(records)
        values = {f["type"]: f["value"] for f in findings}
        checks = {
            "architecture_family": values.get("architecture_family") == truth["architecture_family"],
            "layers": values.get("layer_count_estimate") == truth["layers"],
            "hidden_size": values.get("hidden_size_clue") == truth["hidden_size"],
        }
        score = sum(checks.values()) / len(checks)
        result = {
            "benchmark": "Veyron synthetic weight-only benchmark v1",
            "ground_truth": truth,
            "checks": checks,
            "accuracy": score,
        }
        return result

if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
