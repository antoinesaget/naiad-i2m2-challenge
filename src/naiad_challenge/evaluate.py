"""Official evaluation module for the Naiad I2M2 Challenge.

Evaluates a predictions file (`event_id`, `pred`) against `splits/test_labels.parquet`
with station-clustered 95% bootstrap confidence intervals, persistent station-bias
variance decomposition, ecological status class accuracy, and optional paired
comparison against a baseline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

from .seee import ecological_class


def _station_bootstrap_rmse(
    err: np.ndarray,
    stations: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261202,
) -> tuple[float, tuple[float, float]]:
    df = pd.DataFrame({"sq": err**2, "n": 1.0, "s": stations}).groupby("s").sum().to_numpy()
    point = float(np.sqrt(df[:, 0].sum() / df[:, 1].sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(df), size=(n_boot, len(df)))
    boot = df[idx].sum(axis=1)
    vals = np.sqrt(boot[:, 0] / boot[:, 1])
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return point, (float(lo), float(hi))


def _station_variance_components(err: np.ndarray, stations: np.ndarray) -> dict[str, float]:
    """Decompose error variance into persistent station bias vs within-station visit noise."""
    s = pd.Series(err).groupby(stations).agg(["size", "mean", "var"])
    revisited = s[s["size"] >= 2]
    if len(revisited) < 2:
        return {"n_revisited_stations": int(len(revisited)), "var_station_bias": float("nan"), "var_visit": float("nan")}
    var_visit = float(np.average(revisited["var"], weights=revisited["size"] - 1))
    var_station_bias = float(revisited["mean"].var() - var_visit * (1.0 / revisited["size"]).mean())
    return {
        "n_revisited_stations": int(len(revisited)),
        "var_station_bias": var_station_bias,
        "var_visit": var_visit,
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    stations: np.ndarray,
    *,
    n_boot: int = 2000,
) -> dict:
    err = y_pred - y_true
    rmse, (rmse_lo, rmse_hi) = _station_bootstrap_rmse(err, stations, n_boot=n_boot)
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    cls_true = ecological_class(y_true)
    cls_pred = ecological_class(y_pred)
    exact_acc = float(np.mean(cls_true == cls_pred))
    within1_acc = float(np.mean(np.abs(cls_true - cls_pred) <= 1))
    qwk = float(cohen_kappa_score(cls_true, cls_pred, weights="quadratic"))
    good_bal_acc = float(balanced_accuracy_score(cls_true <= 1, cls_pred <= 1))

    var_parts = _station_variance_components(err, stations)
    return {
        "n_events": int(len(y_true)),
        "n_stations": int(pd.Series(stations).nunique()),
        "rmse": rmse,
        "rmse_ci95": [rmse_lo, rmse_hi],
        "mae": mae,
        "bias": bias,
        "r2": r2,
        "class_exact_acc": exact_acc,
        "class_within1_acc": within1_acc,
        "class_qwk": qwk,
        "good_status_bal_acc": good_bal_acc,
        **var_parts,
    }


def _load_predictions(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported predictions format: {path.suffix} (use .parquet or .csv)")
    if not {"event_id", "pred"} <= set(df.columns):
        raise ValueError("Predictions file must contain columns 'event_id' and 'pred'.")
    return df[["event_id", "pred"]].copy()


def evaluate_predictions(
    pred_path: str | Path,
    data_dir: str | Path = "data",
    *,
    compare_path: str | Path | None = None,
    n_boot: int = 2000,
) -> dict:
    labels = pd.read_parquet(Path(data_dir) / "splits/test_labels.parquet")
    preds = _load_predictions(pred_path)

    # Strict format and alignment validation
    if len(preds) != len(labels):
        raise ValueError(f"Expected {len(labels)} predictions, got {len(preds)}.")
    if preds["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id values in predictions.")
    if set(preds["event_id"]) != set(labels["event_id"]):
        raise ValueError("Predictions event_id set does not match splits/test_labels.parquet.")
    if not np.isfinite(preds["pred"]).all():
        raise ValueError("Predictions contain NaN or infinite values.")
    if (preds["pred"] < -1e-6).any() or (preds["pred"] > 1.0 + 1e-6).any():
        raise ValueError("Predictions must lie in [0, 1].")

    merged = labels.merge(preds, on="event_id", validate="one_to_one")
    eco_mask = merged["i2m2_eco"].notna()
    eco_complete = eco_mask & merged["complet"]
    stored_clean = merged["i2m2_stored"].notna() & (~merged["artefact"])

    report = {
        "primary_eco_all": compute_metrics(
            merged.loc[eco_mask, "i2m2_eco"].to_numpy(),
            merged.loc[eco_mask, "pred"].to_numpy(),
            merged.loc[eco_mask, "station"].to_numpy(),
            n_boot=n_boot,
        ),
        "eco_complete_pc": compute_metrics(
            merged.loc[eco_complete, "i2m2_eco"].to_numpy(),
            merged.loc[eco_complete, "pred"].to_numpy(),
            merged.loc[eco_complete, "station"].to_numpy(),
            n_boot=n_boot,
        ),
        "stored_all": compute_metrics(
            merged["i2m2_stored"].to_numpy(),
            merged["pred"].to_numpy(),
            merged["station"].to_numpy(),
            n_boot=n_boot,
        ),
        "stored_no_artefacts": compute_metrics(
            merged.loc[stored_clean, "i2m2_stored"].to_numpy(),
            merged.loc[stored_clean, "pred"].to_numpy(),
            merged.loc[stored_clean, "station"].to_numpy(),
            n_boot=n_boot,
        ),
    }

    if compare_path is not None:
        base = _load_predictions(compare_path).rename(columns={"pred": "base_pred"})
        comp = merged.loc[eco_mask].merge(base, on="event_id", validate="one_to_one")
        q = (
            pd.DataFrame(
                {
                    "a": (comp["pred"] - comp["i2m2_eco"]) ** 2,
                    "b": (comp["base_pred"] - comp["i2m2_eco"]) ** 2,
                    "n": 1.0,
                    "s": comp["station"],
                }
            )
            .groupby("s")
            .sum()
            .to_numpy()
        )
        rng = np.random.default_rng(20261202)
        t = q[rng.integers(len(q), size=(n_boot, len(q)))].sum(axis=1)
        diff = np.sqrt(t[:, 0] / t[:, 2]) - np.sqrt(t[:, 1] / t[:, 2])
        point = float(np.sqrt(q[:, 0].sum() / q[:, 2].sum()) - np.sqrt(q[:, 1].sum() / q[:, 2].sum()))
        lo, hi = np.quantile(diff, [0.025, 0.975])
        report["paired_vs_compare_eco_all"] = {
            "delta_rmse": point,
            "delta_rmse_ci95": [float(lo), float(hi)],
            "significantly_better": bool(hi < 0.0),
        }

    return report


def format_report(report: dict) -> str:
    lines = ["=== Naiad I2M2 Challenge Evaluation ==="]
    labels = [
        ("primary_eco_all", "PRIMARY — Clean I2M2 (SEEE 1.0.6), all test events"),
        ("eco_complete_pc", "Clean I2M2 (SEEE 1.0.6), complete 13-param PC subset"),
        ("stored_all", "Stored Naïades I2M2, all test events"),
        ("stored_no_artefacts", "Stored Naïades I2M2, excluding 7 zero-artefacts"),
    ]
    for key, title in labels:
        m = report[key]
        lo, hi = m["rmse_ci95"]
        lines.append(f"\n{title} (n={m['n_events']:,}, {m['n_stations']:,} stations):")
        lines.append(
            f"  RMSE = {m['rmse']:.4f} [{lo:.4f}, {hi:.4f}] | MAE = {m['mae']:.4f} | "
            f"Bias = {m['bias']:+.4f} | R² = {m['r2']:.4f}"
        )
        lines.append(
            f"  Station bias var = {m['var_station_bias']:.5f} | Visit noise var = {m['var_visit']:.5f} "
            f"({m['n_revisited_stations']} revisited stations)"
        )
        lines.append(
            f"  Classes (R-CB): exact = {m['class_exact_acc']:.1%} | ±1 = {m['class_within1_acc']:.1%} | "
            f"QWK = {m['class_qwk']:.3f} | Good/Bad bal. acc = {m['good_status_bal_acc']:.3f}"
        )
    if "paired_vs_compare_eco_all" in report:
        c = report["paired_vs_compare_eco_all"]
        lo, hi = c["delta_rmse_ci95"]
        lines.append(
            f"\nPaired vs baseline (primary): ΔRMSE = {c['delta_rmse']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
            f"(significantly better: {c['significantly_better']})"
        )
    return "\n".join(lines)


def dump_report(report: dict, output_path: str | Path) -> None:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
