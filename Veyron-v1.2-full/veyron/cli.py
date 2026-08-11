from __future__ import annotations
import argparse, json
from .checkpoint import load_checkpoint, CheckpointError
from .report import build_report, print_summary, save_json
from .similarity import compare
from .benchmark import run_benchmark
from .evaluation import run_evaluation

def main():
    p = argparse.ArgumentParser(prog="veyron")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze")
    a.add_argument("checkpoint")
    a.add_argument("--out")
    a.add_argument("--allow-unsafe-pickle", action="store_true",
                   help="allow legacy pickle loading for a checkpoint you trust")

    c = sub.add_parser("compare")
    c.add_argument("model_a")
    c.add_argument("model_b")

    sub.add_parser("benchmark")
    e = sub.add_parser("evaluate", help="score a local manifest of independently labelled checkpoints")
    e.add_argument("manifest")

    args = p.parse_args()
    try:
        if args.command == "analyze":
            records = load_checkpoint(args.checkpoint, allow_unsafe_pickle=args.allow_unsafe_pickle)
            report = build_report(args.checkpoint, records)
            print_summary(report)
            if args.out:
                save_json(report, args.out)
                print(f"\nReport: {args.out}")

        elif args.command == "compare":
            a_records = load_checkpoint(args.model_a)
            b_records = load_checkpoint(args.model_b)
            print(json.dumps(compare(a_records, b_records), indent=2))

        elif args.command == "benchmark":
            print(json.dumps(run_benchmark(), indent=2))

        elif args.command == "evaluate":
            print(json.dumps(run_evaluation(args.manifest), indent=2))

    except CheckpointError as e:
        p.error(str(e))
