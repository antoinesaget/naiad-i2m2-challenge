"""Shared in-RAM Numba temporal index over strictly prior PC observation windows."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from . import _kernels as k
from .recipe import Latest, Qualified, Recipe, Winsor


@dataclass
class FeatureMatrix:
    values: np.ndarray
    channels: pa.Table
    events: object
    recipe: Recipe
    identity: str
    theme: str

    def columns(self, parameters):
        rows = self.channels.to_pylist()
        unknown = set(parameters) - {r["parameter_code"] for r in rows}
        if unknown:
            raise ValueError(f"Parameters absent from matrix: {unknown}")
        ids = np.array(
            [i for i, r in enumerate(rows) if r["parameter_code"] in parameters],
            np.int32,
        )
        nc = len(rows)
        return ids, np.r_[ids, ids + nc, ids + 2 * nc].astype(np.int32)


class TemporalIndex:
    """Strictly causal temporal index: windows are `[target_date - lag - days, target_date - lag)`."""

    def __init__(
        self, observations, events, *, memory_budget_bytes=None, window_cache_bytes=None
    ):
        if observations.corpus.identity != events.identity:
            raise ValueError("Events and observations come from different corpora.")
        required = {"ch", "st", "d", "v", "rq", "flags"}
        if not required <= set(observations.table.column_names):
            raise ValueError(f"Required columns: {required}")
        self.observations = observations
        self.events = events
        self.corpus = observations.corpus
        k.configure_threads(self.corpus.threads)
        self.cache_limit = (
            self.corpus.window_cache_bytes
            if window_cache_bytes is None
            else int(window_cache_bytes)
        )
        if self.cache_limit < 0:
            raise ValueError("Negative cache budget.")
        a = observations.arrays()
        good = np.isfinite(a["v"]) & ((a["flags"] & 8) == 0)
        self.channel_ids = np.unique(a["ch"])
        nc = len(self.channel_ids)
        n = int(good.sum())
        budget = (
            self.corpus.memory_budget_bytes
            if memory_budget_bytes is None
            else memory_budget_bytes
        )
        estimate = (
            observations.table.nbytes
            + n * 100
            + len(events) * nc * 3 * 8
            + self.cache_limit
        )
        if estimate > budget:
            raise MemoryError("Insufficient budget for observations, index, and matrix.")
        if n >= 2**31 or len(events) >= 2**31:
            raise ValueError("Index exceeds Int32 schema bounds.")
        g_st = a["st"][good]
        g_ch = np.searchsorted(self.channel_ids, a["ch"][good]).astype(np.int32)
        positions = np.flatnonzero(good)
        sf = a["source_file"] if "source_file" in a else np.zeros(len(good), np.uint16)
        sr = a["source_row"] if "source_row" in a else np.arange(len(good))
        if n and not k.is_ordered(a["ch"], a["st"], a["d"], a["v"], sf, sr, positions):
            order = np.lexsort(
                (
                    a["source_row"][good] if "source_row" in a else positions,
                    a["source_file"][good] if "source_file" in a else np.zeros(n),
                    a["v"][good],
                    a["d"][good],
                    g_st,
                    g_ch,
                )
            )
            positions = positions[order]
            g_st = g_st[order]
            g_ch = g_ch[order]
        self.positions = positions
        change = (
            np.r_[True, (g_ch[1:] != g_ch[:-1]) | (g_st[1:] != g_st[:-1])]
            if n
            else np.empty(0, bool)
        )
        self.starts = np.flatnonzero(change).astype(np.int32)
        self.ends = (
            np.r_[self.starts[1:], n].astype(np.int32) if n else np.empty(0, np.int32)
        )
        nst = len(self.corpus.metadata("stations"))
        event_ptr = np.searchsorted(events.station_ids, np.arange(nst + 1)).astype(
            np.int32
        )
        sizes = np.diff(event_ptr)[g_st[self.starts]] if n else np.empty(0, np.int32)
        pair_count = int(sizes.sum())
        matrix_bytes = len(events) * nc * 3 * 8
        estimate = (
            observations.table.nbytes
            + n * 100
            + pair_count * 20
            + matrix_bytes
            + self.cache_limit
        )
        if estimate > budget:
            raise MemoryError(
                f"Estimated index+matrix {estimate / 1e9:.1f} GB exceeds budget {budget / 1e9:.1f} GB."
            )
        self.v = np.array(a["v"][positions], np.float64)
        self.d = np.array(a["d"][positions], np.int32)
        self.rq = np.array(a["rq"][positions], np.uint16)
        self.event_d = np.array(events.days, np.int32)
        self.nc = nc
        self.ne = len(events)
        self.remarks = {
            r["code"]: r["id"]
            for r in self.corpus.metadata("remarks").to_pylist()
            if r["code"] is not None
        }
        self.q1 = self.remarks.get("1", -1)
        self.q2 = self.remarks.get("2", -1)
        self.pair_ptr = np.r_[0, np.cumsum(sizes)].astype(np.int64)
        self.eids, self.chs, self.gids = k.pairs(
            g_st[self.starts], g_ch[self.starts], event_ptr, self.pair_ptr
        )
        self.ps, self.ps1, self.pn1, self.pn2, self.pnr = k.prefixes(
            self.v, self.rq, self.starts, self.ends, self.q1, self.q2
        )
        self.cache: OrderedDict = OrderedDict()
        self.cache_bytes = 0
        dictionary = self.corpus.metadata("channels_" + observations.theme)
        self.channels = dictionary.filter(
            pa.compute.is_in(dictionary["id"], value_set=pa.array(self.channel_ids))
        )
        self.excluded_rows = len(good) - n

    def _bounds(self, recipe: Recipe):
        k.configure_threads(self.corpus.threads)
        key = (recipe.days, recipe.lag)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        result = k.bounds(
            self.d,
            self.starts,
            self.ends,
            self.event_d,
            self.eids,
            self.gids,
            recipe.days,
            recipe.lag,
        )
        size = sum(x.nbytes for x in result)
        if size <= self.cache_limit:
            while self.cache and (
                self.cache_bytes + size > self.cache_limit or len(self.cache) >= 4
            ):
                _, old = self.cache.popitem(last=False)
                self.cache_bytes -= sum(x.nbytes for x in old)
            self.cache[key] = result
            self.cache_bytes += size
        return result

    def aggregate(self, recipe: Recipe, *, out=None) -> FeatureMatrix:
        if not isinstance(recipe, Recipe):
            raise TypeError("Explicit Recipe required.")
        shape = (self.ne, 3 * self.nc)
        if out is None:
            out = np.empty(shape, np.float64)
        if out.shape != shape or out.dtype != np.float64:
            raise ValueError("Incompatible output buffer.")
        out.fill(0.0)
        out[:, : self.nc] = np.nan
        lo, hi = self._bounds(recipe)
        k.fill(
            self.v,
            self.d,
            self.rq,
            self.starts,
            self.event_d,
            self.eids,
            self.chs,
            self.gids,
            lo,
            hi,
            self.ps,
            self.ps1,
            self.pn1,
            self.pn2,
            self.pnr,
            {"mean": 0, "last": 1, "median": 2, "recency": 3}[recipe.aggregation],
            recipe.encode(self.remarks),
            self.q1,
            self.q2,
            self.nc,
            out,
            recipe.recency_days,
        )
        return FeatureMatrix(
            out,
            self.channels,
            self.events,
            recipe,
            self.corpus.identity,
            self.observations.theme,
        )
