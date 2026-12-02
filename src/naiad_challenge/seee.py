"""Official SEEE 1.0.6 I2M2 formula and bounded-expectation metric combination.

The French macroinvertebrate index I2M2 is a weighted average of five ecological
quality ratios (EQRs), each normalized between a national worst value and a
river-type reference value and clipped to [0, 1]:

    EQR_m = clip((raw_m - worst_m) / (ref_{m, group} - worst_m), 0, 1)
    I2M2  = sum_m weight_m * EQR_m

Because each EQR is clipped to [0, 1], plugging point predictions directly into
the formula is biased near the bounds. `combine_metrics_gaussian` computes the
exact expected bounded I2M2 under a Gaussian residual model calibrated on
held-out training stations (Nov 25 strong baseline).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

METRICS = ["SHANNON", "ASPT", "POLYVOLTIN", "OVOVIVIPARE", "RICHESSE"]
REGLE_MAP = {
    "type": 0,
    "taille voisine": 1,
    "très petit cours d'eau": 2,
    "station voisine": 3,
}
# Indicative R-CB ecological status thresholds (2018 French ministerial order):
# Very Good (>=0.665), Good (>=0.443), Moderate (>=0.295), Poor (>=0.148), Bad (<0.148)
RCB_THRESHOLDS = (0.665, 0.443, 0.295, 0.148)


@dataclass(frozen=True)
class SeeeParams:
    worst: pd.Series
    weights: pd.Series
    references: pd.DataFrame
    typology: pd.Series


def load_seee_params(data_dir: str | Path = "data") -> SeeeParams:
    """Load public SEEE 1.0.6 I2M2 parameter tables from `<data_dir>/external/seee_i2m2_1.0.6/`."""
    seee_dir = Path(data_dir) / "external/seee_i2m2_1.0.6"

    def _read(name: str) -> pd.DataFrame:
        return pd.read_csv(seee_dir / f"I2M2_params_{name}.csv", sep=";", decimal=",")

    worst = _read("worst").iloc[0][METRICS].astype(float)
    de = _read("de").set_index("METRIQUE")
    weights = (de / de.sum()).mean(axis=1)[METRICS].astype(float)
    references = _read("best").set_index("TYPO_I2M2")[METRICS].astype(float)
    typology = (
        _read("typo_I2M2")
        .drop_duplicates("TYPO_NATIONALE")
        .set_index("TYPO_NATIONALE")["TYPO_I2M2"]
    )
    return SeeeParams(
        worst=worst,
        weights=weights,
        references=references,
        typology=typology,
    )


def type_reference_features(events: pd.DataFrame, params: SeeeParams) -> pd.DataFrame:
    """Build the 7 non-biological SEEE river-type features for each event."""
    out = (
        params.references.reindex(events["groupe"].to_numpy())
        .set_axis(events.index)
        .add_prefix("ref_type_")
    )
    out["ref_groupe"] = events["groupe"].to_numpy(dtype="float32")
    out["ref_regle"] = events["regle"].map(REGLE_MAP).to_numpy(dtype="float32")
    return out.astype("float32")


def compute_i2m2(
    raw_metrics: np.ndarray | pd.DataFrame,
    groupes: np.ndarray | pd.Series,
    params: SeeeParams,
) -> np.ndarray:
    """Apply the exact SEEE 1.0.6 I2M2 formula to observed raw metrics."""
    ref = params.references.reindex(np.asarray(groupes)).to_numpy(dtype=float)
    worst = params.worst[METRICS].to_numpy(dtype=float)
    weights = params.weights[METRICS].to_numpy(dtype=float)
    arr = np.asarray(raw_metrics, dtype=float)
    eqr = np.clip((arr - worst) / (ref - worst), 0.0, 1.0)
    return eqr @ weights


def combine_metrics_gaussian(
    pred_metrics: pd.DataFrame,
    resid_std: dict[str, float],
    groupes: np.ndarray | pd.Series,
    params: SeeeParams,
    *,
    n_quantiles: int = 101,
) -> np.ndarray:
    """Expected bounded I2M2 given metric point predictions and out-of-sample residual stds."""
    g = np.asarray(groupes)
    known = ~pd.isna(g)
    ref = params.references.reindex(g[known]).to_numpy(dtype=float)
    z_grid = norm.ppf((np.arange(n_quantiles) + 0.5) / n_quantiles)[None, :]

    pred = np.zeros(int(known.sum()), dtype=float)
    for i, col in enumerate(METRICS):
        mu = pred_metrics.loc[known, col].to_numpy(dtype=float)[:, None]
        sigma = float(resid_std[col])
        brut = mu + sigma * z_grid
        w_val = float(params.worst[col])
        r_val = ref[:, [i]]
        eqr = np.clip((brut - w_val) / (r_val - w_val), 0.0, 1.0)
        pred += float(params.weights[col]) * eqr.mean(axis=1)

    out = np.full(len(g), np.nan, dtype=float)
    out[known] = pred
    return np.clip(out, 0.0, 1.0)


def ecological_class(values: np.ndarray) -> np.ndarray:
    """Map I2M2 in [0, 1] to 5 indicative R-CB classes: 0=Very Good .. 4=Bad."""
    v = np.asarray(values, dtype=float)
    cls = np.full(len(v), 4, dtype=np.int32)
    cls[v >= RCB_THRESHOLDS[3]] = 3
    cls[v >= RCB_THRESHOLDS[2]] = 2
    cls[v >= RCB_THRESHOLDS[1]] = 1
    cls[v >= RCB_THRESHOLDS[0]] = 0
    return cls
