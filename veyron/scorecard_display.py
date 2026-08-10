from __future__ import annotations

BAR_WIDTH = 20


def _bar(fraction, width=BAR_WIDTH):
    filled = int(round(fraction * width))
    return "\u2588" * filled + "\u2591" * (width - filled)


def _dashed_bar(width=BAR_WIDTH):
    return "\u2591" * width  # empty/hollow bar -- no evidence


def render_scorecard(scorecard: dict, model_name: str = "") -> str:
    lines = []
    title = "MODEL FORENSICS BENCHMARK"
    if model_name:
        title += f" -- {model_name}"
    lines.append(title)
    lines.append("\u2500" * 60)
    lines.append("")

    labels = [
        ("architecture", "Architecture"),
        ("training", "Training    "),
        ("data", "Data        "),
        ("lineage", "Lineage     "),
    ]

    for key, label in labels:
        cat = scorecard[key]
        if cat.get("status") == "SCORED":
            pct = cat["accuracy"] * 100
            lines.append(f"  {label}  {_bar(cat['accuracy'])}  {pct:5.1f}%   ({cat['n_checks']} checkable field(s))")
        else:
            lines.append(f"  {label}  {_dashed_bar()}  INSUFFICIENT EVIDENCE")
            lines.append(f"  {' ' * len(label)}  -> {cat.get('reason', 'not verifiable from this input')}")

    lines.append("")
    overall = scorecard["overall_forensic_reliability"]
    if overall is not None:
        lines.append(f"  Overall forensic reliability  {_bar(overall)}  {overall*100:5.1f}%")
    else:
        lines.append("  Overall forensic reliability  " + _dashed_bar() + "  NO SCORABLE CATEGORIES")
    lines.append("")
    lines.append(f"  Evidence coverage        : {scorecard['evidence_coverage']*100:.0f}%"
                  f"  ({sum(1 for k,_ in labels if scorecard[k]['status']=='SCORED')}/4 categories had real ground truth)")
    lines.append(f"  High-confidence claims   : {scorecard['high_confidence_claim_rate']*100:.0f}%"
                  f"  (share of Veyron's own findings rated \u226585% confidence)")
    lines.append("")
    lines.append("  NOTE: 'High-confidence claims' reflects Veyron's self-reported")
    lines.append("  certainty, not verified accuracy. Only categories marked SCORED")
    lines.append("  above were checked against the model's real published config.")

    return "\n".join(lines)
