from __future__ import annotations
import hashlib, json, math
from collections import defaultdict

def _round(x):
    return None if x is None else round(float(x), 8)

def tensor_signature(record):
    s = record.stats
    return {
        "name": record.name,
        "shape": list(record.shape),
        "dtype": record.dtype,
        "numel": record.numel,
        "mean": _round(s.get("mean")),
        "std": _round(s.get("std")),
        "l1": _round(s.get("l1")),
        "l2": _round(s.get("l2")),
        "sparsity": _round(s.get("sparsity")),
        "spectrum": record.spectrum,
    }

def model_fingerprint(records):
    payload = []
    for r in sorted(records, key=lambda x: x.name):
        payload.append(tensor_signature(r))
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()

def aggregate_profile(records):
    means = [r.stats["mean"] for r in records if r.stats.get("mean") is not None]
    stds = [r.stats["std"] for r in records if r.stats.get("std") is not None]
    sparsity = [r.stats["sparsity"] for r in records if r.stats.get("sparsity") is not None]
    return {
        "tensor_mean_average": sum(means) / len(means) if means else None,
        "tensor_std_average": sum(stds) / len(stds) if stds else None,
        "tensor_sparsity_average": sum(sparsity) / len(sparsity) if sparsity else None,
        "tensor_count": len(records),
    }

def layer_profiles(records):
    buckets = defaultdict(list)
    for r in records:
        parts = r.name.replace("_", ".").split(".")
        for i, part in enumerate(parts[:-1]):
            if part.isdigit() and i > 0:
                buckets[int(part)].append(r)
                break
    out = {}
    for idx, rs in sorted(buckets.items()):
        p = aggregate_profile(rs)
        out[str(idx)] = p
    return out
