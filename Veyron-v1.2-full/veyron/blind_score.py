"""
Blind scoring: compares Veyron's weight-only findings against real
ground truth (from the model's own published config), and produces
an honest forensic reliability report.

Design rule: a category only gets a numeric score if it is actually
checkable from what we have. Categories without verifiable ground
truth are marked INSUFFICIENT_EVIDENCE, not guessed.
"""
from __future__ import annotations


def _find(findings, ftype):
    for f in findings:
        if f["type"] == ftype:
            return f
    return None


def _find_hyp(hypotheses, htype):
    for h in hypotheses:
        if h["type"] == htype:
            return h
    return None


def score_architecture(findings, gt) -> dict:
    """Architecture is checkable: family, layer count, hidden size are all
    in the model's real config.json."""
    if not gt.get("available"):
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": gt.get("reason", "no ground truth")}

    checks = []
    detail = []

    fam = _find(findings, "architecture_family")
    fam_guess = fam["value"] if fam else None
    if gt.get("architecture_family") is not None:
        fam_correct = fam_guess == gt.get("architecture_family")
        checks.append(fam_correct)
        detail.append({"field": "architecture_family", "guess": fam_guess,
                        "truth": gt.get("architecture_family"), "correct": fam_correct})

    layer_f = _find(findings, "layer_count_estimate")
    layer_guess = layer_f["value"] if layer_f else None
    layer_truth = gt.get("layers")
    if layer_truth is not None:
        layer_correct = layer_guess is not None and int(layer_guess) == int(layer_truth)
        checks.append(layer_correct)
        detail.append({"field": "layers", "guess": layer_guess, "truth": layer_truth, "correct": layer_correct})

    hidden_f = _find(findings, "hidden_size_clue")
    hidden_guess = hidden_f["value"] if hidden_f else None
    hidden_truth = gt.get("hidden_size")
    if hidden_truth is not None:
        hidden_correct = hidden_guess is not None and int(hidden_guess) == int(hidden_truth)
        checks.append(hidden_correct)
        detail.append({"field": "hidden_size", "guess": hidden_guess, "truth": hidden_truth, "correct": hidden_correct})

    if not checks:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "No comparable fields between findings and config"}

    accuracy = sum(1 for c in checks if c) / len(checks)
    return {"status": "SCORED", "accuracy": accuracy, "checks": detail, "n_checks": len(checks)}


def score_training_objective(hypotheses, gt) -> dict:
    """Training objective can ONLY be weakly checked: does the causal-LM
    naming clue agree with what the config actually declares as its
    architecture class? This is still an indirect, low-confidence check --
    Veyron cannot verify the actual training objective/loss used."""
    if not gt.get("available") or gt.get("is_causal_lm") is None:
        return {"status": "INSUFFICIENT_EVIDENCE",
                "reason": "Config does not declare a checkable training-objective class"}

    hyp = _find_hyp(hypotheses, "training_objective_clue")
    guessed_causal = hyp is not None
    truth_causal = bool(gt.get("is_causal_lm"))
    correct = guessed_causal == truth_causal
    return {
        "status": "SCORED",
        "accuracy": 1.0 if correct else 0.0,
        "n_checks": 1,
        "checks": [{"field": "is_causal_lm", "guess": guessed_causal, "truth": truth_causal, "correct": correct}],
        "note": "Weak signal only: naming convention agreement, not a verified training objective.",
    }


def score_data_domain(candidate_corpus_result) -> dict:
    """Data-domain attribution requires a candidate corpus to compare
    against. Without one supplied by the user, there is nothing to
    verify against and Veyron correctly claims no data-domain knowledge."""
    if candidate_corpus_result is None:
        return {"status": "INSUFFICIENT_EVIDENCE",
                "reason": "No candidate corpus supplied -- data-domain attribution is unverifiable from weights alone"}
    return candidate_corpus_result


def score_lineage(comparison_result) -> dict:
    """Lineage requires a second checkpoint to compare against. Without
    one, there is no lineage claim to make or score."""
    if comparison_result is None:
        return {"status": "INSUFFICIENT_EVIDENCE",
                "reason": "No second checkpoint supplied -- lineage/similarity is unverifiable from a single model"}
    return comparison_result


def evidence_coverage(*category_results) -> float:
    """Fraction of categories that had enough evidence to be scored at all."""
    scored = [c for c in category_results if c.get("status") == "SCORED"]
    return len(scored) / len(category_results) if category_results else 0.0


def high_confidence_claim_rate(findings, hypotheses, threshold=0.85) -> float:
    """Fraction of ALL findings+hypotheses Veyron emitted that it labeled
    with confidence >= threshold. This reflects Veyron's own self-reported
    certainty distribution, not correctness."""
    all_items = list(findings) + list(hypotheses)
    if not all_items:
        return 0.0
    high = sum(1 for i in all_items if i.get("confidence", 0) >= threshold)
    return high / len(all_items)


def build_scorecard(findings, hypotheses, gt, comparison_result=None, candidate_corpus_result=None) -> dict:
    arch = score_architecture(findings, gt)
    train = score_training_objective(hypotheses, gt)
    data = score_data_domain(candidate_corpus_result)
    lineage = score_lineage(comparison_result)

    overall_scored = [c["accuracy"] for c in (arch, train, data, lineage) if c.get("status") == "SCORED"]
    overall = sum(overall_scored) / len(overall_scored) if overall_scored else None

    return {
        "architecture": arch,
        "training": train,
        "data": data,
        "lineage": lineage,
        "overall_forensic_reliability": overall,
        "evidence_coverage": evidence_coverage(arch, train, data, lineage),
        "high_confidence_claim_rate": high_confidence_claim_rate(findings, hypotheses),
    }
