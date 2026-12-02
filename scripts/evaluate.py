#!/usr/bin/env python3
"""Evaluate a predictions file (.parquet or .csv) on the Naiad I2M2 Challenge test set."""

from __future__ import annotations

import argparse

from naiad_challenge.evaluate import dump_report, evaluate_predictions, format_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Path to predictions (.parquet or .csv) with event_id and pred.")
    parser.add_argument("--data-dir", default="data", help="Path to downloaded HF dataset.")
    parser.add_argument("--compare", default=None, help="Optional baseline predictions path for paired CI.")
    parser.add_argument("--output-json", default=None, help="Optional JSON report destination.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Station-bootstrap resamples.")
    args = parser.parse_args()

    report = evaluate_predictions(
        args.predictions,
        data_dir=args.data_dir,
        compare_path=args.compare,
        n_boot=args.n_boot,
    )
    print(format_report(report))
    if args.output_json:
        dump_report(report, args.output_json)


if __name__ == "__main__":
    main()
