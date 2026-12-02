"""Selective reader for the typed Naïades physico-chemistry (PC) Parquet corpus."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

DEFAULT_COLUMNS = [
    "ch",
    "st",
    "d",
    "v",
    "lq",
    "rq",
    "flags",
    "source_file",
    "source_row",
]

ALLOWED_METADATA = {
    "stations",
    "remarks",
    "qualities",
    "statuses",
    "channels_pc",
    "methods_pc",
    "stations_pc",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Events:
    station_ids: np.ndarray
    days: np.ndarray
    row_to_event: np.ndarray
    identity: str

    def __len__(self) -> int:
        return len(self.days)


@dataclass
class Observations:
    corpus: "Corpus"
    theme: str
    table: pa.Table

    def arrays(self) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}
        for name in self.table.column_names:
            column = self.table[name]
            a = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
            if name == "d":
                a = pc.fill_null(a.cast(pa.int32()), 2147483647)
            result[name] = a.to_numpy(zero_copy_only=False)
        return result

    def index(self, events: Events, **kwargs):
        from .temporal import TemporalIndex

        return TemporalIndex(self, events, **kwargs)


class Corpus:
    """Reader for the challenge PC Parquet corpus (`<data_dir>/raw/pc/`)."""

    def __init__(
        self,
        pc_dir: str | Path,
        *,
        memory_budget_bytes: int = 8_000_000_000,
        window_cache_bytes: int = 256_000_000,
        threads: int = 4,
    ):
        if memory_budget_bytes <= 0 or window_cache_bytes < 0:
            raise ValueError("Invalid memory or cache budget.")
        if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
            raise ValueError("threads must be a positive integer.")
        self.path = Path(pc_dir).resolve()
        manifest_path = self.path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"PC corpus manifest not found at {manifest_path}. "
                "Run `python scripts/download_data.py` first."
            )
        self.manifest = json.loads(manifest_path.read_text())
        if (
            self.manifest.get("status") != "verified"
            or self.manifest.get("schema_version") != 1
        ):
            raise ValueError("Unverified manifest or incompatible schema version.")
        self.version = self.manifest["id"]
        self.identity = _sha256(manifest_path)
        self.memory_budget_bytes = int(memory_budget_bytes)
        self.window_cache_bytes = int(window_cache_bytes)
        self.threads = threads
        pa.set_cpu_count(threads)
        self._metadata: dict[str, pa.Table] = {}

    @classmethod
    def open(
        cls,
        data_dir: str | Path = "data",
        *,
        memory_budget_bytes: int = 8_000_000_000,
        window_cache_bytes: int = 256_000_000,
        threads: int = 4,
    ) -> "Corpus":
        root = Path(data_dir)
        pc_dir = root / "raw/pc" if (root / "raw/pc/manifest.json").is_file() else root
        return cls(
            pc_dir,
            memory_budget_bytes=memory_budget_bytes,
            window_cache_bytes=window_cache_bytes,
            threads=threads,
        )

    def _require(self, path: Path) -> Path:
        if not path.is_file():
            raise FileNotFoundError(f"Missing corpus file: {path}")
        return path

    def metadata(self, name: str) -> pa.Table:
        if name not in self._metadata:
            if name not in ALLOWED_METADATA:
                raise ValueError(f"Unknown PC metadata table: {name}")
            self._metadata[name] = pq.read_table(
                self._require(self.path / "metadata" / f"{name}.parquet")
            )
        return self._metadata[name]

    def code_ids(self, name: str, codes) -> list[int]:
        dictionary = {r["code"]: r["id"] for r in self.metadata(name).to_pylist()}
        unknown = set(codes) - dictionary.keys()
        if unknown:
            raise ValueError(f"Unknown source codes in {name}: {unknown}")
        return [dictionary[code] for code in codes]

    def events(self, stations, dates, *, station_ids: bool = False) -> Events:
        if station_ids:
            raw_ids = np.asarray(stations)
            if (
                raw_ids.ndim != 1
                or (len(raw_ids) and raw_ids.dtype.kind not in "iu")
                or np.any(raw_ids < 0)
                or np.any(raw_ids >= 2**31)
            ):
                raise ValueError("Integer station IDs required.")
            ids = raw_ids.astype(np.int32)
        else:
            ids = np.array(self.code_ids("stations", list(stations)), np.int32)
        dates = np.asarray(dates, dtype="datetime64[D]")
        if (
            ids.ndim != 1
            or dates.ndim != 1
            or len(ids) != len(dates)
            or np.any(np.isnat(dates))
        ):
            raise ValueError("stations and dates must be equal-length 1D vectors with no NaT.")
        valid_ids = set(self.metadata("stations")["id"].to_pylist()) - {0}
        if any(int(i) not in valid_ids for i in ids):
            raise ValueError("Null or unknown target station.")
        days = dates.astype(np.int64)
        if np.any(np.abs(days) > 2**30):
            raise ValueError("Target date out of range.")
        pairs = np.column_stack([ids, days])
        unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
        return Events(
            unique[:, 0].astype(np.int32),
            unique[:, 1].astype(np.int32),
            inverse.astype(np.int64),
            self.identity,
        )

    def pc(
        self,
        *,
        parameters=None,
        stations=None,
        supports=None,
        units=None,
        fractions=None,
        remarks=None,
        qualities=None,
        statuses=None,
        methods=None,
        since=None,
        before=None,
        columns=None,
        memory_budget_bytes=None,
    ) -> Observations:
        theme = "pc"
        channels = self.metadata("channels_pc").to_pylist()
        for key, values in [
            ("parameter_code", parameters),
            ("support_code", supports),
            ("unit_code", units),
            ("fraction_code", fractions),
        ]:
            if values is not None:
                values = set(values)
                if not values:
                    channels = []
                    break
                known = {r[key] for r in self.metadata("channels_pc").to_pylist()}
                if values - known:
                    raise ValueError(f"Unknown {key} codes: {values - known}")
                channels = [r for r in channels if r[key] in values]
        ids = [r["id"] for r in channels]
        expr = ds.field("ch").isin(ids)
        if stations is not None:
            expr = expr & ds.field("st").isin(self.code_ids("stations", list(stations)))
        for field, name, values in [
            ("rq", "remarks", remarks),
            ("quality", "qualities", qualities),
            ("status", "statuses", statuses),
            ("method_id", "methods_pc", methods),
        ]:
            if values is not None:
                expr = expr & ds.field(field).isin(self.code_ids(name, list(values)))
        if since is not None:
            expr = expr & (ds.field("d") >= date.fromisoformat(str(since)))
        if before is not None:
            expr = expr & (ds.field("d") < date.fromisoformat(str(before)))
        files = [
            f
            for f in self.manifest["files"]
            if f.get("theme") == theme
            and any(f["channel_min"] <= i <= f["channel_max"] for i in ids)
        ]
        all_files = [f for f in self.manifest["files"] if f.get("theme") == theme]
        if not all_files:
            raise ValueError("PC theme missing from manifest.")
        paths = [self._require(self.path / f["path"]) for f in (files or all_files[:1])]
        dataset = ds.dataset(paths, format="parquet")
        columns = list(columns or DEFAULT_COLUMNS)
        if set(columns) - set(dataset.schema.names):
            raise ValueError(f"Unknown column(s): {set(columns) - set(dataset.schema.names)}")
        n = dataset.count_rows(filter=expr)
        estimate = (
            n
            * sum(max(1, dataset.schema.field(k).type.bit_width // 8) for k in columns)
            * 2
        )
        budget = (
            self.memory_budget_bytes
            if memory_budget_bytes is None
            else memory_budget_bytes
        )
        if estimate > budget:
            raise MemoryError(
                f"Estimated read {estimate / 1e9:.1f} GB exceeds budget {budget / 1e9:.1f} GB. "
                "Narrow your filters or raise memory_budget_bytes."
            )
        table = dataset.to_table(columns=columns, filter=expr).combine_chunks()
        return Observations(self, theme, table)
