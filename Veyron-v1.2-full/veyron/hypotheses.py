from __future__ import annotations
import re

def generate_hypotheses(records):
    names = " ".join(r.name.lower() for r in records)
    findings = []

    if any(x in names for x in ("q_proj", "k_proj", "v_proj", "c_attn", "in_proj", "w_qkv")):
        findings.append({
            "type": "training_objective_clue",
            "value": "causal-language-model-like architecture",
            "confidence": 0.58,
            "evidence": "Decoder-style attention projection naming is compatible with causal LM architectures.",
            "warning": "Architecture alone cannot prove the training objective."
        })

    adapter = any(x in names for x in ("lora", "lora_a", "lora_b", "adapter"))
    if adapter:
        findings.append({
            "type": "adaptation_clue",
            "value": "adapter/LoRA-related tensors present",
            "confidence": 0.98,
            "evidence": "Adapter-like tensor names were found."
        })

    merged = any(x in names for x in ("merged", "merge", "delta"))
    if merged:
        findings.append({
            "type": "merge_clue",
            "value": "possible merged/delta checkpoint",
            "confidence": 0.55,
            "evidence": "Merge/delta naming clues were found.",
            "warning": "Naming is not proof of a merge."
        })

    return findings

def caution():
    return {
        "exact_training_code_recovery": False,
        "exact_dataset_recovery": False,
        "reason": "Final weights are not a unique encoding of the original pipeline."
    }
