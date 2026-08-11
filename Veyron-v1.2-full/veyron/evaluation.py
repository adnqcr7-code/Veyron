"""Repeatable local evaluation from a declarative manifest.

The manifest contains only checkpoint paths and independently supplied facts;
the analyzer never reads the expected fields while producing findings.
"""
from __future__ import annotations

import json
from pathlib import Path

from .checkpoint import load_checkpoint
from .structure import infer_architecture
from .hypotheses import generate_hypotheses
from .blind_score import build_scorecard


def run_evaluation(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Evaluation manifest must contain a non-empty 'cases' array.")
    results = []
    for case in cases:
        checkpoint = Path(case["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = manifest_path.parent / checkpoint
        records = load_checkpoint(checkpoint)
        scorecard = build_scorecard(infer_architecture(records), generate_hypotheses(records), case["ground_truth"])
        results.append({"id": case.get("id", str(checkpoint)), "scorecard": scorecard})
    scored = [r["scorecard"]["overall_forensic_reliability"] for r in results
              if r["scorecard"]["overall_forensic_reliability"] is not None]
    return {"suite": manifest.get("name", manifest_path.stem), "cases": results,
            "mean_scored_reliability": sum(scored) / len(scored) if scored else None,
            "scored_case_count": len(scored), "case_count": len(results)}
