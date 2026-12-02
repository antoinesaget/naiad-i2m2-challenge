"""Nov 25 strong baseline: 5-metric LightGBM + bounded-expectation SEEE 1.0.6 formula.

Also includes a 4-fold station-grouped CV loop on `train.parquet` and a direct
I2M2 LightGBM reference for quick comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupShuffleSplit

from .seee import METRICS, combine_metrics_gaussian, load_seee_params

SEED = 20261111
LGB_PARAMS = dict(
    n_estimators=650,
    num_leaves=24,
    learning_rate=0.035,
    min_child_samples=45,
    colsample_bytree=0.60,
    subsample=0.85,
    subsample_freq=1,
    reg_lambda=4,
    max_bin=63,
)


def _select_valid_columns(x_train: pd.DataFrame, min_count: int = 200) -> list[str]:
    counts = x_train.count()
    varying = x_train.max() > x_train.min()
    return list(x_train.columns[counts.ge(min_count) & varying])


def _fit_lgb(
    x: pd.DataFrame,
    y: np.ndarray,
    *,
    seed: int = SEED,
    n_jobs: int = -1,
    params: dict | None = None,
) -> LGBMRegressor:
    cfg = {**LGB_PARAMS, **(params or {})}
    model = LGBMRegressor(**cfg, n_jobs=n_jobs, random_state=seed, verbosity=-1)
    model.fit(x, y)
    return model


def train_and_predict_seee(
    train_df: pd.DataFrame,
    x_train: pd.DataFrame,
    test_df: pd.DataFrame,
    x_test: pd.DataFrame,
    data_dir: str | Path = "data",
    *,
    seed: int = SEED,
    n_jobs: int = -1,
    params: dict | None = None,
) -> pd.DataFrame:
    """Train the 5-metric SEEE 1.0.6 LightGBM baseline on train and predict test."""
    seee_params = load_seee_params(data_dir)
    valid = train_df[METRICS].notna().all(axis=1) & train_df["groupe"].notna()
    tr_df = train_df.loc[valid].reset_index(drop=True)
    xt_all = x_train.loc[valid].reset_index(drop=True)
    cols = _select_valid_columns(xt_all)
    xt = xt_all[cols]
    xe = x_test[cols]

    # Estimate out-of-sample residual std on a 20% station-disjoint split inside train
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    idx_in, idx_val = next(splitter.split(xt, groups=tr_df["station"]))

    resid_std: dict[str, float] = {}
    pred_metrics = pd.DataFrame(index=test_df.index)
    for col in METRICS:
        y_all = tr_df[col].to_numpy(dtype=float)
        inner = _fit_lgb(xt.iloc[idx_in], y_all[idx_in], seed=seed, n_jobs=n_jobs, params=params)
        val_resid = y_all[idx_val] - inner.predict(xt.iloc[idx_val])
        resid_std[col] = float(np.std(val_resid))

        full_model = _fit_lgb(xt, y_all, seed=seed, n_jobs=n_jobs, params=params)
        pred_metrics[col] = full_model.predict(xe)

    pred_i2m2 = combine_metrics_gaussian(
        pred_metrics, resid_std, test_df["groupe"], seee_params
    )
    out = pd.DataFrame(
        {
            "event_id": test_df["event_id"].to_numpy(),
            "pred": pred_i2m2,
        }
    )
    for col in METRICS:
        out[f"pred_{col}"] = pred_metrics[col].to_numpy()
    return out


def train_and_predict_direct(
    train_df: pd.DataFrame,
    x_train: pd.DataFrame,
    test_df: pd.DataFrame,
    x_test: pd.DataFrame,
    *,
    target_col: str = "i2m2_eco",
    seed: int = SEED,
    n_jobs: int = -1,
    params: dict | None = None,
) -> pd.DataFrame:
    """Single direct-target LightGBM predicting I2M2 directly (reference comparison)."""
    valid = train_df[target_col].notna()
    xt_all = x_train.loc[valid]
    cols = _select_valid_columns(xt_all)
    model = _fit_lgb(
        xt_all[cols],
        train_df.loc[valid, target_col].to_numpy(dtype=float),
        seed=seed,
        n_jobs=n_jobs,
        params=params,
    )
    pred = np.clip(model.predict(x_test[cols]), 0.0, 1.0)
    return pd.DataFrame({"event_id": test_df["event_id"].to_numpy(), "pred": pred})


def run_train_cv_seee(
    train_df: pd.DataFrame,
    x_train: pd.DataFrame,
    data_dir: str | Path = "data",
    *,
    seed: int = SEED,
    n_jobs: int = -1,
    params: dict | None = None,
) -> pd.DataFrame:
    """4-fold station-disjoint cross-validation inside `train.parquet` (`station_fold` 1..4)."""
    folds = sorted(train_df["station_fold"].unique())
    oof_parts = []
    for k in folds:
        tr_mask = train_df["station_fold"] != k
        va_mask = train_df["station_fold"] == k
        pred_k = train_and_predict_seee(
            train_df.loc[tr_mask].reset_index(drop=True),
            x_train.loc[tr_mask].reset_index(drop=True),
            train_df.loc[va_mask].reset_index(drop=True),
            x_train.loc[va_mask].reset_index(drop=True),
            data_dir=data_dir,
            seed=seed,
            n_jobs=n_jobs,
            params=params,
        )
        oof_parts.append(pred_k)
    return pd.concat(oof_parts, ignore_index=True)
