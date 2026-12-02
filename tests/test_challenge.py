"""Synthetic unit tests for SEEE 1.0.6 formula, strict causality, and evaluation."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from naiad_challenge.data import Corpus, Recipe
from naiad_challenge.evaluate import compute_metrics
from naiad_challenge.seee import METRICS, SeeeParams, combine_metrics_gaussian, compute_i2m2


def _synthetic_seee() -> SeeeParams:
    worst = pd.Series(
        {"SHANNON": 0.0, "ASPT": 1.0, "POLYVOLTIN": 0.7, "OVOVIVIPARE": 0.6, "RICHESSE": 0.0}
    )
    weights = pd.Series(
        {"SHANNON": 0.15, "ASPT": 0.25, "POLYVOLTIN": 0.20, "OVOVIVIPARE": 0.25, "RICHESSE": 0.15}
    )
    references = pd.DataFrame(
        {"SHANNON": [3.5], "ASPT": [7.0], "POLYVOLTIN": [0.2], "OVOVIVIPARE": [0.1], "RICHESSE": [40.0]},
        index=pd.Index([1.0], name="TYPO_I2M2"),
    )
    return SeeeParams(
        worst=worst,
        weights=weights,
        references=references,
        typology=pd.Series([1.0], index=["P9"]),
    )


class TestChallenge(unittest.TestCase):
    def test_seee_formula_bounds_and_gaussian_shrinkage(self):
        params = _synthetic_seee()
        ref_vals = params.references.loc[[1.0], METRICS].to_numpy()
        self.assertTrue(np.allclose(compute_i2m2(ref_vals, [1.0], params), [1.0]))

        worst_vals = params.worst[METRICS].to_numpy()[None, :]
        self.assertTrue(np.allclose(compute_i2m2(worst_vals, [1.0], params), [0.0]))

        pred_df = pd.DataFrame(ref_vals, columns=METRICS)
        est = combine_metrics_gaussian(pred_df, {m: 0.2 for m in METRICS}, [1.0], params)
        self.assertGreater(est[0], 0.5)
        self.assertLess(est[0], 1.0)

    def test_temporal_index_strictly_excludes_target_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pc_dir = tmp_path / "raw/pc"
            (pc_dir / "pc").mkdir(parents=True)
            (pc_dir / "metadata").mkdir(parents=True)

            pq.write_table(
                pa.table({"id": pa.array([0, 1], pa.int32()), "code": [None, "ST1"]}),
                pc_dir / "metadata/stations.parquet",
            )
            pq.write_table(
                pa.table({"id": pa.array([0, 1], pa.uint16()), "code": [None, "1"]}),
                pc_dir / "metadata/remarks.parquet",
            )
            pq.write_table(
                pa.table({"id": pa.array([0], pa.uint16()), "code": [None]}),
                pc_dir / "metadata/qualities.parquet",
            )
            pq.write_table(
                pa.table({"id": pa.array([0], pa.uint16()), "code": [None]}),
                pc_dir / "metadata/statuses.parquet",
            )
            pq.write_table(
                pa.table({"id": pa.array([0], pa.int32()), "code": [None]}),
                pc_dir / "metadata/methods_pc.parquet",
            )
            pq.write_table(
                pa.table(
                    {
                        "id": pa.array([0], pa.int32()),
                        "parameter_code": ["1301"],
                        "support_code": ["3"],
                        "fraction_code": ["23"],
                        "unit_code": ["27"],
                    }
                ),
                pc_dir / "metadata/channels_pc.parquet",
            )

            obs_table = pa.table(
                {
                    "ch": pa.array([0, 0, 0], pa.int32()),
                    "st": pa.array([1, 1, 1], pa.int32()),
                    "d": pa.array(
                        [date(2022, 6, 14), date(2022, 6, 15), date(2022, 6, 16)],
                        type=pa.date32(),
                    ),
                    "v": pa.array([10.0, 999.0, 999.0], pa.float64()),
                    "lq": pa.array([np.nan, np.nan, np.nan], pa.float64()),
                    "rq": pa.array([1, 1, 1], pa.uint16()),
                    "flags": pa.array([0, 0, 0], pa.uint16()),
                    "source_file": pa.array([0, 0, 0], pa.uint16()),
                    "source_row": pa.array([0, 1, 2], pa.uint64()),
                }
            )
            pq.write_table(obs_table, pc_dir / "pc/part_000.parquet")
            manifest = {
                "id": "test-v1",
                "schema_version": 1,
                "status": "verified",
                "files": [{"theme": "pc", "path": "pc/part_000.parquet", "channel_min": 0, "channel_max": 0}],
            }
            (pc_dir / "manifest.json").write_text(json.dumps(manifest))

            corpus = Corpus.open(tmp_path, threads=1)
            obs = corpus.pc(parameters=["1301"])
            ev = corpus.events(["ST1"], [np.datetime64("2022-06-15", "D")])
            idx = obs.index(ev)
            mat = idx.aggregate(Recipe(days=30, lag=0, aggregation="mean"))
            # Must ONLY include 2022-06-14 (v=10.0), strictly excluding target day (2022-06-15) and future!
            self.assertAlmostEqual(float(mat.values[0, 0]), 10.0, places=6)

    def test_compute_metrics_perfect_predictions(self):
        y = np.array([0.2, 0.5, 0.7, 0.8, 0.3, 0.6])
        stations = np.array(["A", "A", "B", "B", "C", "C"])
        m = compute_metrics(y, y, stations, n_boot=100)
        self.assertEqual(m["rmse"], 0.0)
        self.assertEqual(m["mae"], 0.0)
        self.assertEqual(m["r2"], 1.0)
        self.assertEqual(m["class_exact_acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
