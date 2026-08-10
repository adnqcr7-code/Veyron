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
    names_a = {r.name for r in records_a}
    names_b = {r.name for r in records_b}
    overlap = len(names_a & names_b) / max(1, len(names_a | names_b))
    return {
        "tensor_name_jaccard": overlap,
        "statistical_cosine": cosine(_vector(records_a), _vector(records_b)),
        "interpretation": "similarity evidence, not proof of shared training lineage"
    }
