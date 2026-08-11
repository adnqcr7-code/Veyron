"""
Veyron Blind Test -- real-model benchmark runner.

Workflow:
  1. Take a HF repo URL / git link (or local folder) from the user.
  2. Download/copy the FULL repo into a "vault" folder (hidden from analyzer).
  3. Copy ONLY the weight file(s) into a bare "blind" folder -- strip
     config.json, README, model card, tokenizer files, everything that
     would leak the answer.
  4. Run Veyron's normal analysis pipeline against the blind folder only.
  5. AFTER Veyron has produced its findings, reveal the real config.json
     from the vault and score Veyron's guesses against it.
  6. Print the forensic scorecard.

This ordering matters: Veyron's code path never sees ground truth until
after it has committed to an answer, so the benchmark is a genuine blind
test, not a leak-and-check.
"""
from __future__ import annotations
import json
import os
import shutil
import sys
from urllib.parse import urlparse
from pathlib import Path

from .checkpoint import load_checkpoint
from .structure import infer_architecture, structure_summary
from .hypotheses import generate_hypotheses
from .fingerprint import model_fingerprint
from .ground_truth import ground_truth_from_config, ground_truth_unavailable
from .blind_score import build_scorecard
from .scorecard_display import render_scorecard

WEIGHT_SUFFIXES = {".safetensors", ".pt", ".pth", ".bin"}
CONFIG_NAME = "config.json"

# Only fetch what forensics actually needs -- skip tokenizer/vocab/merges,
# redundant weight formats, and other repo bloat. Big speed win on its own.
ALLOW_PATTERNS = ["*.safetensors", "*.safetensors.index.json", "config.json"]

# Enable HF's Rust-backed parallel chunked downloader if installed.
# 2-5x faster than the default downloader on most connections.
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def _is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def _hf_transfer_available() -> bool:
    try:
        import hf_transfer  # noqa: F401
        return True
    except ImportError:
        return False


def fetch_repo(source: str, vault_dir: Path, prefer_safetensors_only: bool = True) -> Path:
    """Fetch a model repo into vault_dir. Supports:
      - a local directory path (copied as-is)
      - a Hugging Face repo URL (downloaded via huggingface_hub, if network allows)
    Raises a clear error if network access to the source is unavailable --
    never fabricates a result.

    Speed optimizations applied:
      - allow_patterns filters out tokenizer/vocab/redundant .bin weights
        when a .safetensors file exists, so only what's needed is pulled.
      - hf_transfer (if installed) is used automatically for parallel
        chunked downloads.
    """
    vault_dir.mkdir(parents=True, exist_ok=True)

    if not _is_url(source):
        src = Path(source)
        if not src.exists():
            raise FileNotFoundError(f"Local path does not exist: {src}")
        if src.is_dir():
            shutil.copytree(src, vault_dir, dirs_exist_ok=True)
        else:
            shutil.copy2(src, vault_dir / src.name)
        return vault_dir

    # HF-style URL: https://huggingface.co/<org>/<repo>
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError(
            "huggingface_hub is required to fetch from a URL. "
            "Install with: pip install huggingface_hub"
        ) from e

    parsed = urlparse(source)
    if parsed.netloc not in {"huggingface.co", "www.huggingface.co"}:
        raise ValueError(f"Unrecognized model URL: {source}")
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 1:
        raise ValueError(f"Unrecognized model URL: {source}")
    # HF supports both /org/repo and /org/repo/tree/<revision> URLs.
    tree_index = parts.index("tree") if "tree" in parts else None
    repo_parts = parts[:tree_index] if tree_index is not None else parts
    if len(repo_parts) not in {1, 2}:
        raise ValueError(f"Unrecognized model URL: {source}")
    repo_id = "/".join(repo_parts)
    revision = "/".join(parts[tree_index + 1:]) if tree_index is not None else None
    if tree_index is not None and not revision:
        raise ValueError(f"Missing revision in model URL: {source}")

    if not _hf_transfer_available():
        print("      [speed] hf_transfer not installed -- using default downloader.")
        print("      [speed] For 2-5x faster downloads: pip install hf_transfer")

    patterns = ALLOW_PATTERNS if prefer_safetensors_only else None

    try:
        downloaded = snapshot_download(
            repo_id=repo_id,
            local_dir=str(vault_dir),
            allow_patterns=patterns,
            max_workers=8,
            revision=revision,
        )
    except Exception as e:
        # Some repos ship weights ONLY as .bin (no safetensors) -- retry
        # without the safetensors-only filter instead of failing outright.
        if patterns is not None:
            print("      [fallback] No .safetensors found with filtered fetch, retrying full weight set...")
            try:
                downloaded = snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(vault_dir),
                    allow_patterns=["*.bin", "*.pt", "*.pth", "config.json"],
                    max_workers=8,
                    revision=revision,
                )
            except Exception as e2:
                raise RuntimeError(
                    f"Could not download '{repo_id}'. Check your network connection "
                    f"and that the repo is public. Original error: {e2}"
                ) from e2
        else:
            raise RuntimeError(
                f"Could not download '{repo_id}'. Check your network connection "
                f"and that the repo is public. Original error: {e}"
            ) from e
    return Path(downloaded)


def make_blind_copy(vault_dir: Path, blind_dir: Path) -> Path:
    """Copy ONLY weight files into blind_dir. No config, no README, no
    tokenizer, no model card -- Veyron must guess from tensors alone."""
    blind_dir.mkdir(parents=True, exist_ok=True)
    found = []
    for f in vault_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in WEIGHT_SUFFIXES:
            # Preserve relative layout: shards can share generic filenames.
            dest = blind_dir / f.relative_to(vault_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            found.append(dest)
    for index in vault_dir.rglob("*.safetensors.index.json"):
        dest = blind_dir / index.relative_to(vault_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(index, dest)
    if not found:
        raise FileNotFoundError(
            f"No weight files ({', '.join(WEIGHT_SUFFIXES)}) found in {vault_dir}"
        )
    indexes = list(blind_dir.rglob("*.safetensors.index.json"))
    return indexes[0] if indexes else found[0]


def _true_claims_only(findings, hypotheses, scorecard) -> dict:
    """Extract only what Veyron actually got right, per the scorecard.
    This is Veyron's own record of 'what I claimed and turned out true' --
    not a dump of every finding, and not the ground truth itself."""
    correct_fields = set()
    for cat in ("architecture", "training"):
        cat_result = scorecard.get(cat, {})
        if cat_result.get("status") == "SCORED":
            for check in cat_result.get("checks", []):
                if check.get("correct"):
                    correct_fields.add(check["field"])

    # Map scored field names back to the finding/hypothesis types that produced them
    field_to_types = {
        "architecture_family": {"architecture_family"},
        "layers": {"layer_count_estimate"},
        "hidden_size": {"hidden_size_clue"},
        "is_causal_lm": {"training_objective_clue"},
    }
    confirmed_types = set()
    for field in correct_fields:
        confirmed_types |= field_to_types.get(field, set())

    true_findings = [f for f in findings if f["type"] in confirmed_types]
    true_hypotheses = [h for h in hypotheses if h["type"] in confirmed_types]

    return {
        "confirmed_findings": true_findings,
        "confirmed_hypotheses": true_hypotheses,
        "confirmed_field_count": len(correct_fields),
        "note": "Only findings/hypotheses that were checked against real ground "
                "truth and scored correct are included here. Unverified or "
                "incorrect claims are excluded -- see the full report for those.",
    }


def _save_run_folder(result: dict, runs_root: Path, model_name: str, source: str) -> Path:
    import re
    from datetime import datetime, timezone

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    label = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name or source).strip("_")[:60] or "run"
    run_dir = runs_root / f"{ts}_{label}"
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "report.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )

    true_claims = _true_claims_only(result["findings"], result["hypotheses"], result["scorecard"])
    (run_dir / "true_findings.json").write_text(
        json.dumps(true_claims, indent=2, default=str), encoding="utf-8"
    )

    (run_dir / "scorecard.txt").write_text(result["report_text"], encoding="utf-8")

    return run_dir


def run_blind_test(source: str, workdir: str = "./veyron_blind_test", model_name: str = "",
                    save_run: bool = True, runs_dir: str = "./veyron_runs") -> dict:
    workdir = Path(workdir)
    vault_dir = workdir / "vault"       # hidden from analyzer -- has the real answer
    blind_dir = workdir / "blind"       # what Veyron actually sees
    if workdir.exists():
        shutil.rmtree(workdir)

    print(f"[1/5] Fetching source into vault (hidden): {source}")
    fetch_repo(source, vault_dir)

    print("[2/5] Building blind copy (weights only, config/README stripped)...")
    weight_path = make_blind_copy(vault_dir, blind_dir)
    print(f"      Blind checkpoint: {weight_path.name}")

    print("[3/5] Running Veyron analysis -- NO ground truth visible at this stage...")
    records = load_checkpoint(weight_path)
    findings = infer_architecture(records)
    hypotheses = generate_hypotheses(records)
    fp = model_fingerprint(records)
    summary = structure_summary(records)

    print("[4/5] Revealing ground truth from vault and scoring...")
    config_path = vault_dir / CONFIG_NAME
    if config_path.exists():
        gt = ground_truth_from_config(config_path)
    else:
        # search subdirs in case snapshot_download nested it
        candidates = list(vault_dir.rglob(CONFIG_NAME))
        gt = ground_truth_from_config(candidates[0]) if candidates else ground_truth_unavailable(
            f"No {CONFIG_NAME} found anywhere in fetched repo"
        )

    scorecard = build_scorecard(findings, hypotheses, gt)

    print("[5/5] Done.\n")
    report_text = render_scorecard(scorecard, model_name=model_name or source)
    print(report_text)

    result = {
        "source": source,
        "fingerprint": fp,
        "structure_summary": summary,
        "findings": findings,
        "hypotheses": hypotheses,
        "ground_truth": gt,
        "scorecard": scorecard,
        "report_text": report_text,
    }

    if save_run:
        run_dir = _save_run_folder(result, Path(runs_dir), model_name, source)
        result["run_dir"] = str(run_dir)
        print(f"\nSaved run: {run_dir}")
        print(f"  - report.json         full results")
        print(f"  - true_findings.json  only claims confirmed correct against ground truth")
        print(f"  - scorecard.txt       the printed scorecard above")

    return result


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m veyron.blind_test <hf-url-or-local-path> [model_name]")
        sys.exit(1)
    source = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else ""
    run_blind_test(source, model_name=name)


if __name__ == "__main__":
    main()
