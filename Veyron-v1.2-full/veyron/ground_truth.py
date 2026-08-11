"""
Ground truth resolution for real-model blind testing.

This module NEVER touches the analyzer. It fetches the model's own
published config (config.json) so the benchmark has real facts to
score Veyron's blind guesses against. If no config is available,
fields are left as None ("unknown") rather than guessed.
"""
from __future__ import annotations
import json
import re
from pathlib import Path


# Common HF config key -> our normalized field name
_LAYER_KEYS = ["num_hidden_layers", "n_layer", "num_layers"]
_HIDDEN_KEYS = ["hidden_size", "n_embd", "d_model"]
_HEAD_KEYS = ["num_attention_heads", "n_head"]
_MODEL_TYPE_KEYS = ["model_type", "architectures"]


def ground_truth_from_config(config_path) -> dict:
    """Parse a real config.json into a normalized ground-truth dict.
    Only fields we can actually check against Veyron's findings are populated.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        return {"available": False, "reason": f"No config found at {config_path}"}

    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as e:
        return {"available": False, "reason": f"Could not parse config: {e}"}

    def first(keys):
        for k in keys:
            if k in cfg and cfg[k] is not None:
                return cfg[k]
        return None

    layers = first(_LAYER_KEYS)
    hidden = first(_HIDDEN_KEYS)
    heads = first(_HEAD_KEYS)
    model_type = cfg.get("model_type")
    architectures = cfg.get("architectures")

    is_causal_lm = False
    if architectures:
        is_causal_lm = any(
            re.search(r"(CausalLM|LMHeadModel|ForCausalLM|GPT|Llama|Mistral|Qwen)", a, re.I)
            for a in architectures
        )

    transformer_keys = {"hidden_size", "n_embd", "d_model", "num_hidden_layers", "n_layer", "num_layers"}
    return {
        "available": True,
        "source": str(config_path),
        "architecture_family": "transformer-like" if transformer_keys & set(cfg) else None,
        "layers": layers,
        "hidden_size": hidden,
        "attention_heads": heads,
        "model_type": model_type,
        "architectures": architectures,
        "is_causal_lm": is_causal_lm,
    }


def ground_truth_unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}
