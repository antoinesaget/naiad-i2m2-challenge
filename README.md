# Naiad I2M2 Challenge — Predicting River Ecological Quality Without Biology

Predict the French macroinvertebrate ecological index **I2M2** (`[0, 1]`) at **unseen river monitoring stations** in future years (**2022–2024**), using **only strictly prior non-biological data** (raw water & sediment physico-chemistry, site-visit field observations, hydromorphology, continuous water temperature, river network graph, land cover, climate, and hydromorphological pressures).

- **Dataset on Hugging Face (~1.8 GB):** [`saget-antoine/naiad-i2m2-challenge`](https://huggingface.co/datasets/saget-antoine/naiad-i2m2-challenge)
- **Single train/test split:**
  - **Train (`splits/train.parquet`):** 36,616 events from 7,611 stations (**2008–2021**), including clean `i2m2_eco`, stored `i2m2_stored`, and the 5 raw SEEE 1.0.6 metrics (`SHANNON`, `ASPT`, `POLYVOLTIN`, `OVOVIVIPARE`, `RICHESSE`) plus 4 station-disjoint CV folds (`station_fold ∈ {1,2,3,4}`), 50 km spatial blocks (`block50_fold`), and sub-basin folds (`basin_fold`).
  - **Test (`splits/test.parquet`):** 2,435 events from **1,330 completely unseen stations** (**2022–2024**), non-biological inputs only.
  - **Evaluation (`splits/test_labels.parquet`):** Separated ground-truth file used solely by `scripts/evaluate.py`.

---

## Challenge Rules

1. **Respect the train/test split:** Do not train, tune hyperparameters, or select features using `splits/test_labels.parquet`. Use the station-disjoint folds in `splits/train.parquet` (`station_fold`, `block50_fold`, or `basin_fold`) for model development and validation.
2. **Strict temporal causality (`obs_date < event_date`):** When extracting features from raw time-series tables (`raw/pc/`, `raw/naiades/pc_cep.parquet`, `raw/naiades/hm/`, `raw/naiades/tm/`), never include observations from the target day or later. The provided `naiad_challenge.data.TemporalIndex` enforces `[date - lag - days, date - lag)` strictly.
3. **Zero biological inputs at inference:** No biological records from the target station or neighboring stations are allowed as inputs. The 5 raw metrics in `train.parquet` are training targets only.
4. **Freedom on raw data:** You are free to discard the baseline features and build any pipeline directly on the raw 292.5M-row PC corpus, raw hydromorphology/temperature/visit tables, and the oriented BD TOPAGE river network graph (`external/river_graph/`).

---

## Quickstart

Requires **Python ≥ 3.11**.

```bash
# 1. Install the package (with uv or pip)
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .

# 2. Download the full dataset from Hugging Face (~1.8 GB)
python scripts/download_data.py --output-dir data

# 3. Run synthetic unit tests (verifies SEEE 1.0.6 formula & strict temporal causality)
python -m unittest discover -s tests -v

# 4. Build baseline features from raw data (~2 min) and train + evaluate the strong baseline (~1 min)
OPENBLAS_NUM_THREADS=1 python scripts/train_baseline.py \
  --data-dir data \
  --cache-dir artifacts/features \
  --output-dir artifacts/baseline \
  --also-direct
```

To evaluate your own predictions file (`.parquet` or `.csv` containing columns `event_id` and `pred` in `[0, 1]`) with paired 95% station-bootstrap confidence intervals against the baseline:

```bash
python scripts/evaluate.py path/to/your_predictions.parquet \
  --data-dir data \
  --compare artifacts/baseline/baseline_seee_predictions.parquet
```

---

## Verified Baseline Benchmarks

All numbers below are produced directly from raw data in this repo with `scripts/train_baseline.py --run-cv --also-direct` (single seed `20261111`):

| Model | Train 4-fold Station CV RMSE (`i2m2_eco`, n=34,485) | **PRIMARY Test RMSE** (`i2m2_eco`, n=2,415) | Test Complete-PC RMSE (n=1,787) | Test MAE | Test Bias | Test R² | Station Bias Var | Class Exact / ±1 / QWK |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Direct-target LightGBM | — | 0.1434 [0.1380, 0.1486] | 0.1396 | 0.1133 | +0.0015 | 0.6491 | 0.01144 | 47.2% / 93.1% / 0.740 |
| **5-Metric LightGBM + SEEE 1.0.6 (Strong Baseline)** | **0.1339** | **0.1402 [0.1349, 0.1453]** | **0.1358** | **0.1106** | **-0.0045** | **0.6649** | **0.01074** | **49.2% / 93.3% / 0.756** |

- **Primary metric:** RMSE on `i2m2_eco` across all 2,415 test events with clean SEEE 1.0.6 ground truth (95% CI via 2,000 station-clustered bootstrap resamples).
- **Why 5-Metric + SEEE beats direct regression (`-0.0033` RMSE, 95% CI `[-0.0053, -0.0014]`):**
  1. Replaces 113 sparse river-type one-hot dummies with the 5 official SEEE 1.0.6 river-type reference values (`ref_type_*`).
  2. Predicts the 5 raw biological metrics (`SHANNON`, `ASPT`, `POLYVOLTIN`, `OVOVIVIPARE`, `RICHESSE`) separately using all 34,485 training events (including partial-PC events).
  3. Applies the official bounded SEEE 1.0.6 formula by integrating over a Gaussian residual distribution calibrated on a 20% station-disjoint split inside train (`naiad_challenge.seee.combine_metrics_gaussian`), eliminating boundary bias near 0 and 1.

---

## Where We Are & Open Directions for External Agents

From our internal research campaign leading up to this benchmark, several high-leverage findings can guide your exploration:

1. **Persistent station-level bias dominates remaining error:** On revisited unseen test stations, ~58% of the squared error variance is a persistent station-level offset (`var_station_bias = 0.01074` vs within-station visit noise `var_visit = 0.00782`). Beating the baseline meaningfully requires reducing this persistent site offset, not overfitting single-visit noise.
2. **Upstream river-network signal is largely untapped by the baseline:** The baseline uses only local station measurements and static circular buffers (`corine_2000_buffers.parquet`). The dataset ships the full oriented BD TOPAGE river network (`external/river_graph/` across 30,893 stations), CORINE 2018 river corridors (`corine_2018_corridors.parquet`), ROE obstacles (`roe_obstacles.parquet`), STEU wastewater plants (`steu_wastewater.parquet`), and Copernicus DEM slopes (`slope_dem.parquet`). Upstream PC donor stations (other PC-only stations upstream on the same river) and flow-accumulated land cover are promising signals.
3. **Raw physico-chemistry contains rich temporal & censoring structure:** `raw/pc/` holds all 292.5M measurements nationwide with exact dates, limits of quantification (`lq`), censoring remarks (`rq ∈ {2, 7, 10}`), methods, and supports. The baseline collapses this into coarse medians/trim stats — explicit censoring bounds, low-flow / extreme-event contrasts, seasonal dynamics, toxic/pesticide exceedances, or neural sequence/tabular models trained jointly across the 5 metrics have shown complementary gains when ensembled with GBDTs.
4. **Joint multi-metric modeling & uncertainty:** The residuals of the 5 SEEE metrics are strongly correlated across sites (`|r| = 0.23–0.52`). Predicting a joint distribution over the 5 metrics (e.g., via a multi-task neural network with a differentiable SEEE 1.0.6 loss) improves both point ensembles and probabilistic calibration.

---

## Repository Layout

```text
├── pyproject.toml
├── scripts/
│   ├── download_data.py     # Downloads saget-antoine/naiad-i2m2-challenge from Hugging Face
│   ├── build_features.py    # Builds the 790-feature baseline matrix directly from raw data
│   ├── train_baseline.py    # Trains & evaluates the 5-metric SEEE LightGBM baseline (+ optional CV & direct model)
│   └── evaluate.py          # Official test evaluator with station-bootstrap CIs & paired comparison
├── src/naiad_challenge/
│   ├── data/                # Fast Parquet PC Corpus reader & Numba strictly causal TemporalIndex
│   ├── seee.py              # Official SEEE 1.0.6 I2M2 formula & Gaussian bounded expectation
│   ├── features.py          # Raw-data feature engineering pipeline (socle, chimie, sediments, saisons, terrain, habitat, context)
│   ├── baseline.py          # 5-metric SEEE LightGBM, direct LightGBM, and 4-fold station CV
│   └── evaluate.py          # Metrics, station-bias variance decomposition, R-CB classes, bootstrap CIs
└── tests/
    └── test_challenge.py    # Synthetic unit tests (no real data required)
```

## Accessing Raw Data Directly

```python
from naiad_challenge.data import Corpus, Recipe, Qualified, Trim

corpus = Corpus.open("data", threads=4)
channels = corpus.metadata("channels_pc").to_pandas()
obs = corpus.pc(parameters=["1301", "1340"], supports=["3"], since="2005-01-01", before="2025-01-01")

import pandas as pd
train = pd.read_parquet("data/splits/train.parquet")
events = corpus.events(train["station"], train["date"])
index = obs.index(events)
# Strictly prior 365-day window [date - 365, date), qualified measurements only:
features = index.aggregate(Recipe(days=365, lag=0, aggregation="mean", steps=(Qualified("1"), Trim(0.1, 0.9, 5))))
x_train_raw = features.values[events.row_to_event]
```

## License

- Code in this repository: **MIT License** ([`LICENSE`](LICENSE)).
- Dataset: Mixed public open licenses (Etalab Open License 2.0, Copernicus Open Data, CC BY-SA 4.0 for WorldClim 1.4 derivatives); see the [Hugging Face dataset card](https://huggingface.co/datasets/saget-antoine/naiad-i2m2-challenge) for full attributions.
