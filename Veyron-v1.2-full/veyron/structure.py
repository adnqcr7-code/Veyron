"""Conservative structural inference from checkpoint names and geometry.

Every finding carries its evidence.  This module intentionally describes
compatible structures, never an asserted model identity or training history.
"""
from __future__ import annotations

import re
from collections import Counter


def has(records, pattern):
    rx = re.compile(pattern, re.I)
    return any(rx.search(r.name) for r in records)


def infer_layers(records):
    indices = []
    patterns = [
        re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)", re.I),
        re.compile(r"(?:^|_)(?:layer|block)[._]?(\d+)(?:_|\.|$)", re.I),
    ]
    for record in records:
        for rx in patterns:
            match = rx.search(record.name)
            if match:
                indices.append(int(match.group(1)))
                break
    if not indices:
        return None
    unique = sorted(set(indices))
    contiguous = unique == list(range(unique[-1] + 1))
    return {
        "value": unique[-1] + 1,
        "confidence": 0.96 if contiguous else 0.72,
        "evidence": f"Detected {len(unique)} layer indices from {unique[0]} to {unique[-1]}."
                    + (" Indices are contiguous." if contiguous else " Indices have gaps."),
    }


def infer_hidden_size(records):
    candidates = []
    for record in records:
        if len(record.shape) != 2:
            continue
        a, b = record.shape
        name = record.name.lower()
        if any(k in name for k in ("c_attn", "w_qkv", "qkv", "in_proj")):
            # Fused QKV has one dimension near 3×width; width is the smaller one.
            candidates.append(min(a, b))
        elif any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj")):
            candidates.extend(x for x in (a, b) if 32 <= x <= 32768 and x <= min(a, b) * 3)
        elif any(k in name for k in ("embed", "embedding", "wte", "word_embeddings")):
            candidates.append(min(a, b))
    if not candidates:
        candidates = [r.shape[0] for r in records if len(r.shape) == 2 and r.shape[0] == r.shape[1]
                      and 32 <= r.shape[0] <= 32768]
    if not candidates:
        return None
    value, count = Counter(candidates).most_common(1)[0]
    return {"value": value, "confidence": min(0.97, 0.60 + 0.06 * count),
            "evidence": f"Model-width candidate {value} recurs in {count} projection/embedding tensors."}


def _attention_layout(records):
    fused, split = [], []
    for record in records:
        if len(record.shape) != 2:
            continue
        name, shape = record.name.lower(), record.shape
        if any(token in name for token in ("c_attn", "w_qkv", "qkv", "in_proj")):
            fused.append(shape)
        elif any(token in name for token in ("q_proj", "k_proj", "v_proj", "query", "key", "value")):
            split.append(shape)
    if fused:
        thirds = sum(1 for a, b in fused if a == 3 * b or b == 3 * a)
        return {"type": "attention_layout", "value": "fused-qkv-like", "confidence": 0.93 if thirds else 0.74,
                "evidence": f"Found {len(fused)} fused-QKV-named matrices; {thirds} have 3× geometry."}
    if split:
        return {"type": "attention_layout", "value": "split-qkv-like", "confidence": 0.90,
                "evidence": f"Found {len(split)} split Q/K/V-named projection matrices."}
    return None


def _mlp_layout(records, hidden):
    ratios, gated = [], 0
    for record in records:
        if len(record.shape) != 2:
            continue
        name = record.name.lower()
        if not any(token in name for token in ("mlp", "ffn", "fc1", "c_fc", "up_proj", "gate_proj", "down_proj")):
            continue
        if "gate" in name:
            gated += 1
        if hidden and hidden["value"] in record.shape:
            other = max(record.shape)
            ratios.append(round(other / hidden["value"], 3))
    if not ratios:
        return None
    ratio = Counter(ratios).most_common(1)[0][0]
    return {"type": "feed_forward_layout", "value": {"expansion_ratio": ratio, "gated": gated > 0},
            "confidence": 0.88 if len(ratios) >= 2 else 0.68,
            "evidence": f"{len(ratios)} FFN matrices support an approximate {ratio}× expansion"
                        + (" and gate projections are present." if gated else ".")}


def infer_architecture(records):
    findings = []
    qkv = has(records, r"(q_proj|k_proj|v_proj|qkv|query|key|value|c_attn|w_qkv|in_proj)")
    mlp = has(records, r"(mlp|ffn|gate_proj|up_proj|down_proj|fc1|fc2|c_fc|c_proj)")
    norm = has(records, r"(norm|layernorm|ln_)")
    emb = has(records, r"(embed|embedding|wte|word_embeddings)")
    out = has(records, r"(lm_head|output|classifier)")
    if qkv and mlp:
        findings.append(("architecture_family", "transformer-like", 0.90,
                         "Attention and feed-forward projections co-occur across the tensor inventory."))
    if qkv:
        findings.append(("attention", "attention projections detected", 0.93,
                         "Query/key/value-like tensor names detected."))
    if mlp:
        findings.append(("feed_forward", "MLP/FFN detected", 0.92, "Feed-forward projection tensor names detected."))
    if norm:
        findings.append(("normalization", "normalization detected", 0.88, "Normalization-like tensor names detected."))
    if emb:
        findings.append(("embedding", "input embedding detected", 0.86, "Embedding-like tensor names detected."))
    if out:
        findings.append(("output_head", "output head detected", 0.72, "Output-head-like tensor names detected."))
    layer, hidden = infer_layers(records), infer_hidden_size(records)
    for extra in (_attention_layout(records), _mlp_layout(records, hidden)):
        if extra:
            findings.append(extra)
    if layer:
        findings.append(("layer_count_estimate", layer["value"], layer["confidence"], layer["evidence"]))
    if hidden:
        findings.append(("hidden_size_clue", hidden["value"], hidden["confidence"], hidden["evidence"]))
    normalized = []
    for finding in findings:
        if isinstance(finding, dict):
            normalized.append(finding)
        else:
            kind, value, confidence, evidence = finding
            normalized.append({"type": kind, "value": value, "confidence": confidence, "evidence": evidence})
    return normalized


def structure_summary(records):
    total = sum(r.numel for r in records)
    return {"parameter_count": total, "parameter_count_billions": total / 1e9,
            "tensor_count": len(records), "dtype_counts": dict(Counter(r.dtype for r in records))}
