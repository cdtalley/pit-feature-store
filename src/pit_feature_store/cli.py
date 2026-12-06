"""Command line entry point: ``pit-feature-store demo``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .demo import run_demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pit-feature-store",
        description="Point-in-time-correct feature retrieval and skew detection.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run the naive-vs-point-in-time churn experiment")
    demo.add_argument("--out", default="docs", help="directory for results.json, charts, report")
    demo.add_argument("--customers", type=int, default=3000, help="synthetic customers per seed")
    demo.add_argument("--seeds", type=int, default=5, help="number of seeds (0..N-1)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        results = run_demo(args.out, n_customers=args.customers, seeds=tuple(range(args.seeds)))
        print(
            f"Synthetic churn data: {results['prediction_rows']:,} prediction rows, "
            f"{results['n_customers']:,} customers, {len(results['seeds'])} seeds\n"
        )
        print(f"{'method':<22}{'offline AUC':>12}{'production AUC':>16}{'inflation':>11}")
        for name, s in results["summary"].items():
            print(
                f"{name:<22}{s['offline_auc_mean']:>12.3f}{s['production_auc_mean']:>16.3f}"
                f"{s['inflation_mean']:>11.3f}"
            )
        skew = results["skew"]
        print(
            f"\nSkew check on {skew['rows_compared']:,} served rows: "
            f"healthy flagged {len(skew['healthy_flagged'])}, "
            f"faulty flagged {len(skew['faulty_flagged'])} "
            f"(missed {len(skew['missed'])}, false alarms {len(skew['false_alarms'])})"
        )
        print(f"Artifacts written to {args.out}/")
    return 0
