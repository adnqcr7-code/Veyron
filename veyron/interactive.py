"""
Interactive launcher for Veyron's real-model blind test.
Prompts for a Hugging Face repo URL (or local checkpoint folder),
runs the full fetch -> blind copy -> analyze -> reveal -> score
pipeline, prints the forensic scorecard, and optionally saves JSON.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

from .blind_test import run_blind_test


def main():
    print("=" * 60)
    print(" VEYRON -- Model Forensics Blind Test")
    print("=" * 60)
    print()
    print("Paste a Hugging Face model URL (e.g. https://huggingface.co/gpt2)")
    print("or a local path to a folder containing model weights + config.json.")
    print()
    source = input("Model link or path: ").strip()
    if not source:
        print("No input given, exiting.")
        sys.exit(1)

    name = input("Optional label for this run (press Enter to skip): ").strip()

    try:
        result = run_blind_test(source, model_name=name)
    except Exception as e:
        print()
        print(f"FAILED: {e}")
        print()
        print("This is a real error, not a fake result -- Veyron does not")
        print("fabricate a scorecard when it cannot actually fetch or read")
        print("the checkpoint.")
        sys.exit(1)

    print()
    save = input("Save full JSON report? [y/N]: ").strip().lower()
    if save == "y":
        out_path = Path("./veyron_blind_test/report.json")
        serializable = {k: v for k, v in result.items()}
        out_path.write_text(json.dumps(serializable, indent=2, default=str), encoding="utf-8")
        print(f"Saved: {out_path.resolve()}")

    print()
    input("Press Enter to close...")


if __name__ == "__main__":
    main()
