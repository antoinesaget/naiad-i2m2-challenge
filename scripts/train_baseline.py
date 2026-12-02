#!/usr/bin/env python3
"""Train the Nov 25 strong baseline (5-metric LightGBM + SEEE 1.0.6 formula) and evaluate."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from naiad_challenge.baseline import (
    SEED,
    run_train_cv_seee,
    train_and_predict_direct,
    train_and_predict_seee,
)
from naiad_challenge.evaluate import compute_metrics, dump_report, evaluate_predictions, format_report
from naiad_challenge.features import build_all_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="Path to downloaded HF dataset.")
    parser.add_argument("--cache-dir", default="artifacts/features", help="Feature cache directory.")
    parser.add_argument("--output-dir", default="artifacts/baseline", help="Directory for predictions & metrics.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=4, help="Feature pipeline threads.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="LightGBM threads.")
    parser.add_argument("--run-cv", action="store_true", help="Also run 4-fold station CV on train.")
    parser.add_argument("--also-direct", action="store_true", help="Also fit direct-I2M2 LightGBM reference.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "splits/train.parquet")
    test_df = pd.read_parquet(data_dir / "splits/test.parquet")
    x_train, x_test = build_all_features(data_dir=data_dir, cache_dir=args.cache_dir, threads=args.threads)

    if args.run_cv:
        t0 = time.perf_counter()
        print("Running 4-fold station CV on train (2008-2021)...", flush=True)
        oof = run_train_cv_seee(train_df, x_train, data_dir=data_dir, seed=args.seed, n_jobs=args.n_jobs)
        merged = train_df.merge(oof[["event_id", "pred"]], on="event_id", validate="one_to_one")
        valid = merged["i2m2_eco"].notna()
        cv_m = compute_metrics(
            merged.loc[valid, "i2m2_eco"].to_numpy(),
            merged.loc[valid, "pred"].to_numpy(),
            merged.loc[valid, "station"].to_numpy(),
            n_boot=500,
        )
        print(
            f"Train 4-fold station CV (n={cv_m['n_events']:,}): "
            f"RMSE={cv_m['rmse']:.4f}, MAE={cv_m['mae']:.4f}, R²={cv_m['r2']:.4f} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        oof.to_parquet(out_dir / "train_oof_seee.parquet", index=False)

    t0 = time.perf_counter()
    print("Training 5-metric LightGBM + SEEE 1.0.6 formula on full train...", flush=True)
    preds = train_and_predict_seee(
        train_df, x_train, test_df, x_test, data_dir=data_dir, seed=args.seed, n_jobs=args.n_jobs
    )
    pred_path = out_dir / "baseline_seee_predictions.parquet"
    preds.to_parquet(pred_path, index=False)
    print(f"Saved test predictions to {pred_path} ({time.perf_counter() - t0:.1f}s)", flush=True)

    report = evaluate_predictions(pred_path, data_dir=data_dir)
    dump_report(report, out_dir / "baseline_seee_metrics.json")
    print(format_report(report))

    if args.also_direct:
        t0 = time.perf_counter()
        print("\nTraining direct-target LightGBM reference...", flush=True)
        direct_preds = train_and_predict_direct(
            train_df, x_train, test_df, x_test, seed=args.seed, n_jobs=args.n_jobs
        )
        direct_path = out_dir / "baseline_direct_predictions.parquet"
        direct_preds.to_parquet(direct_path, index=False)
        direct_report = evaluate_predictions(direct_path, data_dir=data_dir, compare_path=pred_path)
        dump_report(direct_report, out_dir / "baseline_direct_metrics.json")
        print(f"Direct LightGBM finished in {time.perf_counter() - t0:.1f}s")
        print(format_report(direct_report))


if __name__ == "__main__":
    main()
