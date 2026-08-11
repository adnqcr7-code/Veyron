from __future__ import annotations
import json
from pathlib import Path
from .checkpoint import checkpoint_sha256
from .fingerprint import model_fingerprint, aggregate_profile, layer_profiles, tensor_signature
from .structure import infer_architecture, structure_summary
from .hypotheses import generate_hypotheses, caution

def build_report(path, records):
    return {
        "veyron_version": "1.2.0",
        "checkpoint": {
            "path": str(Path(path).resolve()),
            "sha256": checkpoint_sha256(path),
        },
        "scope": {
            "input": "model checkpoint weights",
            "method": "weight-only forensic analysis",
            "claims_are_probabilistic": True,
            "analysis_limits": {
                "statistics": "deterministic bounded sampling for very large tensors",
                "spectra": "deterministic bounded matrix sampling",
                "identity": "not inferred from weights alone",
            },
        },
        "structure": structure_summary(records),
        "fingerprint": model_fingerprint(records),
        "aggregate_profile": aggregate_profile(records),
        "layer_profiles": layer_profiles(records),
        "findings": infer_architecture(records),
        "hypotheses": generate_hypotheses(records),
        "limitations": caution(),
        "tensors": [tensor_signature(r) for r in records],
    }

def print_summary(report):
    s = report["structure"]
    print("VEYRON v1")
    print("="*60)
    print(f"Parameters : {s['parameter_count']:,} ({s['parameter_count_billions']:.4f}B)")
    print(f"Tensors    : {s['tensor_count']:,}")
    print(f"Fingerprint: {report['fingerprint'][:32]}...")
    print("\nFindings:")
    for f in report["findings"]:
        print(f"  [{f['confidence']:.0%}] {f['type']}: {f['value']}")
    print("\nHypotheses:")
    for f in report["hypotheses"]:
        print(f"  [{f['confidence']:.0%}] {f['type']}: {f['value']}")
    print("\nBoundary:")
    print("  Exact training script: NOT CLAIMED")
    print("  Exact dataset:        NOT CLAIMED")

def save_json(report, path):
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
