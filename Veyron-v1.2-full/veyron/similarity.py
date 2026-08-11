from __future__ import annotations
import math

def _vector(records):
    vals = []
    for r in sorted(records, key=lambda x: x.name):
        s = r.stats
        vals.extend([
            float(s.get("mean") or 0),
            float(s.get("std") or 0),
            float(s.get("sparsity") or 0),
        ])
    return vals

def cosine(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    a, b = a[:n], b[:n]
    dot = sum(x*y for x,y in zip(a,b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    return dot/(na*nb) if na and nb else 0.0

def compare(records_a, records_b):
    by_a = {r.name: r for r in records_a}
    by_b = {r.name: r for r in records_b}
    names_a, names_b = set(by_a), set(by_b)
    overlap = len(names_a & names_b) / max(1, len(names_a | names_b))
    aligned = [name for name in sorted(names_a & names_b) if by_a[name].shape == by_b[name].shape]
    deltas = []
    for name in aligned:
        a, b = by_a[name].stats, by_b[name].stats
        scale = max(abs(float(a.get("std") or 0)), abs(float(b.get("std") or 0)), 1e-12)
        deltas.append(abs(float(a.get("mean") or 0) - float(b.get("mean") or 0)) / scale)
    return {
        "tensor_name_jaccard": overlap,
        "shape_aligned_tensor_coverage": len(aligned) / max(1, len(names_a | names_b)),
        "aligned_mean_normalized_delta": sum(deltas) / len(deltas) if deltas else None,
        "interpretation": "similarity evidence, not proof of shared training lineage"
    }
