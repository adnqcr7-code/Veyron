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
    for r in records:
        for rx in patterns:
            m = rx.search(r.name)
            if m:
                indices.append(int(m.group(1)))
                break
    if not indices:
        return None
    return {
        "value": max(indices) + 1,
        "confidence": 0.92,
        "evidence": f"Layer indices 0..{max(indices)} were detected."
    }

def infer_hidden_size(records):
    # Prefer dimensions that repeatedly occur as attention/embedding model width.
    candidates = []
    for r in records:
        if len(r.shape) != 2:
            continue
        a, b = r.shape
        name = r.name.lower()
        if any(k in name for k in ("embed", "embedding", "q_proj", "k_proj", "v_proj", "o_proj", "norm")):
            candidates.extend([x for x in (a, b) if 32 <= x <= 32768])
    if not candidates:
        # Fall back to repeated square matrix dimensions.
        for r in records:
            if len(r.shape) == 2 and r.shape[0] == r.shape[1] and 32 <= r.shape[0] <= 32768:
                candidates.append(r.shape[0])
    if not candidates:
        return None
    from collections import Counter
    counts = Counter(candidates)
    value, count = counts.most_common(1)[0]
    return {"value": value, "confidence": min(0.97, 0.60 + 0.06 * count)}

def infer_architecture(records):
    findings = []
    qkv = has(records, r"(q_proj|k_proj|v_proj|qkv|query|key|value|c_attn|w_qkv|in_proj)")
    mlp = has(records, r"(mlp|ffn|gate_proj|up_proj|down_proj|fc1|fc2|c_fc|c_proj)")
    norm = has(records, r"(norm|layernorm|ln_)")
    emb = has(records, r"(embed|embedding|wte|word_embeddings)")
    out = has(records, r"(lm_head|output|classifier)")

    if qkv and mlp:
        findings.append(("architecture_family", "transformer-like", 0.94,
                         "Attention and feed-forward projection tensors detected."))
    if qkv:
        findings.append(("attention", "attention projections detected", 0.96,
                         "Query/key/value-like tensors detected."))
    if mlp:
        findings.append(("feed_forward", "MLP/FFN detected", 0.95,
                         "Feed-forward projection tensors detected."))
    if norm:
        findings.append(("normalization", "normalization detected", 0.93,
                         "Normalization-like tensors detected."))
    if emb:
        findings.append(("embedding", "input embedding detected", 0.92,
                         "Embedding-like tensors detected."))
    if out:
        findings.append(("output_head", "output head detected", 0.78,
                         "Output-head-like tensors detected."))
    layer = infer_layers(records)
    if layer:
        findings.append(("layer_count_estimate", layer["value"], layer["confidence"], layer["evidence"]))
    hidden = infer_hidden_size(records)
    if hidden:
        findings.append(("hidden_size_clue", hidden["value"], hidden["confidence"],
                         "Repeated tensor geometry suggests this hidden dimension."))

    return [
        {"type": a, "value": b, "confidence": c, "evidence": d}
        for a, b, c, d in findings
    ]

def structure_summary(records):
    total = sum(r.numel for r in records)
    return {
        "parameter_count": total,
        "parameter_count_billions": total / 1e9,
        "tensor_count": len(records),
        "dtype_counts": dict(Counter(r.dtype for r in records)),
    }
