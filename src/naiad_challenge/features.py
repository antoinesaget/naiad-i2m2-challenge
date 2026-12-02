"""End-to-end strictly causal feature pipeline built directly from raw Hugging Face data.

Reproduces the Nov 25 strong baseline feature matrix (~790 non-biological features):
  1. `socle`:     13 core water PC parameters over the strictly prior 2-year window
                  (5–95% trimmed mean, median, last, p90 Hazen, std, log-count, censor frac).
  2. `chimie`:    10-year water PC medians & censoring rates on pre-2008 frequent channels
                  plus SANDRE family censoring summaries.
  3. `sediments`: 10-year sediment PC medians & censoring rates + family summaries.
  4. `saisons`:   5-year seasonal (warm/cool) PC quantiles, continuous summer temperature
                  (`raw/naiades/tm`), and WorldClim 1.4 bioclimatic normals.
  5. `terrain`:   5-year PC visit field observations (`raw/naiades/pc_cep.parquet`).
  6. `habitat`:   Latest strictly prior hydromorphology (Carhyce) survey (`raw/naiades/hm`).
  7. `context`:   Coordinates, calendar, station typology, SYRAH (masked <=2012),
                  CORINE 2000 buffers, and SEEE 1.0.6 river-type reference values.

Every temporal feature strictly excludes the target date (`obs_date < event_date`)
and zero biological inputs are used anywhere.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as ac
from numba import njit, prange

from .data import Corpus, Observations, Recipe
from .seee import load_seee_params, type_reference_features

CORE_PARAMS = [
    "1301",  # Water temperature
    "1302",  # pH
    "1303",  # Conductivity
    "1311",  # Dissolved oxygen
    "1305",  # Suspended solids (MES)
    "1340",  # Nitrates
    "1335",  # Ammonium
    "1339",  # Nitrites
    "1319",  # Kjeldahl nitrogen
    "1433",  # Orthophosphates
    "1350",  # Total phosphorus
    "1841",  # Dissolved organic carbon (DOC)
    "1313",  # BOD5
]


@njit(cache=True)
def _quantile_linear(values: np.ndarray, p: float) -> float:
    ordered = np.sort(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * p
    left = int(np.floor(pos))
    right = int(np.ceil(pos))
    return ordered[left] + (ordered[right] - ordered[left]) * (pos - left)


@njit(cache=True)
def _p90_hazen(values: np.ndarray) -> float:
    if len(values) == 0:
        return np.nan
    ordered = np.sort(values)
    rank = min(len(values), max(1, (9 * len(values) + 10) // 10))
    return ordered[rank - 1]


@njit(parallel=True, cache=True)
def _socle_combo_kernel(
    v: np.ndarray,
    rq: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    eids: np.ndarray,
    chs: np.ndarray,
    nc: int,
    ne: int,
    q1: int,
    censor_codes: np.ndarray,
) -> np.ndarray:
    """Compute 7 core statistics per channel in a single Numba pass.

    Output layout (7 * nc columns):
      [0*nc : 1*nc] mean
      [1*nc : 2*nc] median
      [2*nc : 3*nc] last
      [3*nc : 4*nc] p90 (Hazen)
      [4*nc : 5*nc] std
      [5*nc : 6*nc] log1p(n)
      [6*nc : 7*nc] censored fraction among remarks {1, 2, 7, 10}
    """
    out = np.full((ne, 7 * nc), np.nan)
    out[:, 5 * nc : 6 * nc] = 0.0
    for z in prange(len(eids)):
        eid = eids[z]
        ch = chs[z]
        a = lo[z]
        b = hi[z]
        vv = np.empty(b - a)
        cc = np.empty(b - a)
        n = 0
        for pos in range(a, b):
            r = rq[pos]
            cen = r == censor_codes[0] or r == censor_codes[1] or r == censor_codes[2]
            if not (r == q1 or cen):
                continue
            vv[n] = v[pos]
            cc[n] = 1.0 if cen else 0.0
            n += 1
        vv = vv[:n]
        cc = cc[:n]
        if n >= 5:
            low = _quantile_linear(vv, 0.05)
            high = _quantile_linear(vv, 0.95)
            keep = (vv >= low) & (vv <= high)
            vv = vv[keep]
            cc = cc[keep]
            n = len(vv)
        out[eid, 5 * nc + ch] = np.log1p(n)
        if n == 0:
            continue
        out[eid, 0 * nc + ch] = vv.mean()
        out[eid, 1 * nc + ch] = _quantile_linear(vv, 0.5)
        out[eid, 2 * nc + ch] = vv[n - 1]
        out[eid, 3 * nc + ch] = _p90_hazen(vv)
        out[eid, 4 * nc + ch] = vv.std()
        out[eid, 6 * nc + ch] = cc.mean()
    return out


def build_socle(events: pd.DataFrame, corpus: Corpus) -> pd.DataFrame:
    """13 core water PC parameters over [target_date - 730d, target_date), trimmed 5–95%."""
    stations = list(events["station"].unique())
    obs = corpus.pc(
        parameters=CORE_PARAMS,
        supports=["3"],
        stations=stations,
        since="2005-01-01",
        before="2025-01-01",
        columns=["st", "ch", "d", "v", "rq", "flags"],
    )
    arrays = obs.arrays()
    # Select dominant channel per parameter strictly from pre-2019 observations
    old = arrays["d"] < np.datetime64("2019-01-01", "D").astype(int)
    old_counts = Counter(arrays["ch"][old])
    all_counts = Counter(arrays["ch"])
    channels = [
        r for r in corpus.metadata("channels_pc").to_pylist() if r["id"] in all_counts
    ]
    selected_ids = []
    for code in CORE_PARAMS:
        cands = [
            r for r in channels if r["parameter_code"] == code and old_counts[r["id"]] > 0
        ]
        if cands:
            best = max(cands, key=lambda r: (old_counts[r["id"]], -r["id"]))
            selected_ids.append(best["id"])

    tab = obs.table.filter(
        ac.is_in(obs.table["ch"], value_set=pa.array(selected_ids, type=pa.int32()))
    )
    ev = corpus.events(events["station"], events["date"])
    idx = Observations(corpus, "pc", tab).index(ev)
    lo, hi = idx._bounds(Recipe(days=730, lag=0))
    censor_codes = np.array(corpus.code_ids("remarks", ["2", "7", "10"]), dtype=np.uint16)
    mat = _socle_combo_kernel(
        idx.v, idx.rq, lo, hi, idx.eids, idx.chs, idx.nc, idx.ne, idx.q1, censor_codes
    )
    arr = mat[ev.row_to_event]
    arr = np.where(np.isfinite(arr), np.clip(arr, -3e38, 3e38), np.nan)
    return pd.DataFrame(
        arr,
        index=events.index,
        columns=[f"socle_{i}" for i in range(arr.shape[1])],
        dtype="float32",
    )


def build_chimie_water(
    events: pd.DataFrame, corpus: Corpus, blocks: dict[str, list[str]]
) -> pd.DataFrame:
    """10-year water PC medians & censoring rates on pre-2008 frequent channels."""
    ev = corpus.events(events["station"], events["date"])
    params = sorted({p for ps in blocks.values() for p in ps})
    known = set(corpus.metadata("channels_pc")["parameter_code"].to_pylist())
    params = [p for p in params if p in known]

    old = corpus.pc(parameters=params, supports=["3"], before="2008-01-01", columns=["ch"])
    freq = old.table["ch"].value_counts().to_pylist()
    ids = {r["values"] for r in freq if r["counts"] >= 4000}
    meta = corpus.metadata("channels_pc").to_pandas().set_index("id")
    params = sorted(set(meta.loc[list(ids), "parameter_code"]))

    frames = []
    stations = list(events["station"].unique())
    for i in range(0, len(params), 6):
        obs = corpus.pc(
            parameters=params[i : i + 6],
            stations=stations,
            supports=["3"],
            since="1998-01-01",
            before="2025-01-01",
            columns=["st", "ch", "d", "v", "rq", "flags"],
        )
        obs.table = obs.table.filter(
            ac.is_in(obs.table["ch"], value_set=pa.array(sorted(ids), type=pa.int32()))
        )
        if len(obs.table) == 0:
            continue
        idx = obs.index(ev)
        mat = idx.aggregate(Recipe(days=3652, lag=0, aggregation="median"))
        codes = idx.channels["id"].to_pylist()
        nc = len(codes)
        arr = mat.values[ev.row_to_event]
        frames.append(
            pd.DataFrame(
                np.c_[arr[:, :nc], arr[:, 2 * nc :]],
                index=events.index,
                columns=[f"{kind}_{c}" for kind in ("mediane", "censure") for c in codes],
                dtype="float32",
            )
        )
    return _compress_chemical_block(pd.concat(frames, axis=1), "chimie", meta, blocks)


def build_sediments(
    events: pd.DataFrame, corpus: Corpus, blocks: dict[str, list[str]]
) -> pd.DataFrame:
    """10-year sediment PC (support='6') medians & censoring rates on pre-2008 frequent channels."""
    ev = corpus.events(events["station"], events["date"])
    meta = corpus.metadata("channels_pc").to_pandas().set_index("id")
    old = corpus.pc(supports=["6"], before="2008-01-01", columns=["ch"])
    ids = {r["values"] for r in old.table["ch"].value_counts().to_pylist() if r["counts"] >= 500}
    all_block_params = {p for ps in blocks.values() for p in ps}
    codes = sorted(set(meta.loc[list(ids), "parameter_code"]) & all_block_params)

    frames = []
    stations = list(events["station"].unique())
    for j in range(0, len(codes), 40):
        obs = corpus.pc(
            supports=["6"],
            parameters=codes[j : j + 40],
            remarks=["1", "2"],
            stations=stations,
            since="1998-01-01",
            before="2025-01-01",
            columns=["ch", "st", "d", "v", "flags", "rq"],
        )
        obs.table = obs.table.filter(
            ac.is_in(obs.table["ch"], value_set=pa.array(sorted(ids), type=pa.int32()))
        )
        if len(obs.table) == 0:
            continue
        idx = obs.index(ev)
        arr = idx.aggregate(Recipe(days=3652, lag=0, aggregation="median")).values[ev.row_to_event]
        ch_ids = idx.channels["id"].to_pylist()
        nc = len(ch_ids)
        cols = {}
        for k, ch in enumerate(ch_ids):
            cols[f"lit_{ch}"] = arr[:, k].astype("float32")
            cols[f"lit_censure_{ch}"] = arr[:, 2 * nc + k].astype("float32")
        frames.append(pd.DataFrame(cols, index=events.index))
    return _compress_chemical_block(pd.concat(frames, axis=1), "sediments", meta, blocks)


def _compress_chemical_block(
    table: pd.DataFrame,
    name: str,
    channels_meta: pd.DataFrame,
    blocks: dict[str, list[str]],
) -> pd.DataFrame:
    """Keep individual channels for core/complement/mineral/metals + family censoring summaries."""
    basic = set(sum((blocks[g] for g in ("core", "complement", "mineral", "metals")), []))
    col_param = {
        col: channels_meta.at[int(col.split("_")[-1]), "parameter_code"] for col in table.columns
    }
    parts = [table[[col for col, p in col_param.items() if p in basic]]]
    for group, params in blocks.items():
        cols = [col for col, p in col_param.items() if p in params and "censure" in col]
        if cols:
            parts.append(table[cols].mean(axis=1).rename(f"{name}_part_censure_{group}"))
            parts.append(table[cols].count(axis=1).rename(f"{name}_canaux_{group}"))
    return pd.concat(parts, axis=1).astype("float32")


def _lagged_5y(yearly: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Mean over the five strictly prior completed calendar years [year - 5, year - 1]."""
    shifted = [yearly.assign(year=yearly["year"] + lag) for lag in range(1, 6)]
    agg = pd.concat(shifted, ignore_index=True).groupby(["station", "year"]).mean()
    idx = pd.MultiIndex.from_frame(events[["station", "year"]])
    return agg.reindex(idx).set_axis(events.index)


def build_saisons(
    events: pd.DataFrame,
    corpus: Corpus,
    data_dir: Path,
    blocks: dict[str, list[str]],
) -> pd.DataFrame:
    """WorldClim 1.4 normals + 5-year seasonal PC quantiles + summer TM logger stats."""
    wc = (
        pd.read_parquet(data_dir / "external/station_context/worldclim_1.4.parquet")
        .reindex(events["station"].to_numpy())
        .set_axis(events.index)
        .astype("float32")
    )

    con = duckdb.connect(config={"threads": 4})
    params = blocks["core"] + blocks["complement"] + blocks["mineral"]
    stations = list(events["station"].unique())
    st_lookup = corpus.metadata("stations").to_pandas().set_index("id")["code"]
    meta = corpus.metadata("channels_pc").to_pandas()

    frames = [wc]
    for j in range(0, len(params), 4):
        t = corpus.pc(
            parameters=params[j : j + 4],
            supports=["3"],
            remarks=["1", "2"],
            stations=stations,
            since="2003-01-01",
            before="2024-01-01",
            columns=["ch", "st", "d", "v"],
        )
        con.register("obs", t.table)
        counts = con.sql(
            "SELECT ch, count(*) AS n FROM obs WHERE d < DATE '2008-01-01' GROUP BY 1"
        ).df()
        selected = (
            counts.merge(meta, left_on="ch", right_on="id")
            .sort_values(["n", "ch"], ascending=[False, True])
            .drop_duplicates("parameter_code")
        )
        if selected.empty:
            continue
        ids = ",".join(map(str, selected["ch"]))
        q = con.sql(
            f"""
            WITH jours AS (
                SELECT st, d, ch, median(v) AS v
                FROM obs
                WHERE ch IN ({ids}) AND isfinite(v)
                GROUP BY 1, 2, 3
            )
            SELECT st, year(d) AS year, ch,
                   CASE WHEN month(d) BETWEEN 5 AND 9 THEN 'chaud' ELSE 'frais' END AS saison,
                   median(v) AS med,
                   quantile_cont(v, 0.1) AS q10,
                   quantile_cont(v, 0.9) AS q90
            FROM jours
            GROUP BY 1, 2, 3, 4
            """
        ).df()
        wide = q.pivot(index=["st", "year"], columns=["ch", "saison"], values=["med", "q10", "q90"])
        wide.columns = ["saison_" + "_".join(map(str, k)) for k in wide.columns]
        wide = wide.reset_index()
        wide["station"] = wide["st"].map(st_lookup)
        frames.append(_lagged_5y(wide.drop(columns=["st"]), events))

    tm_path = data_dir / "raw/naiades/tm/analyse.parquet"
    tm = con.sql(
        f"""
        WITH jours AS (
            SELECT CdStationMesureEauxSurface AS station,
                   try_cast(DtAnaTemp AS DATE) AS d,
                   median(try_cast(RsAnaTemp AS FLOAT)) AS v
            FROM '{tm_path}'
            WHERE CdParametre = '1301'
              AND CdUniteMesure = '27'
              AND CdFractionAnalysee = '23'
              AND try_cast(RsAnaTemp AS FLOAT) BETWEEN -1 AND 38
              AND DtAnaTemp BETWEEN '2003-01-01' AND '2023-12-31'
            GROUP BY 1, 2
            HAVING count(*) >= 4
        )
        SELECT station,
               year(d) AS year,
               median(v) AS tm_ete,
               quantile_cont(v, 0.9) AS tm_ete_q90,
               avg((v > 20)::FLOAT) AS tm_jours_chauds
        FROM jours
        WHERE month(d) BETWEEN 5 AND 9
        GROUP BY 1, 2
        HAVING count(*) >= 30
        """
    ).df()
    con.close()
    frames.append(_lagged_5y(tm, events))
    return pd.concat(frames, axis=1).astype("float32")


def build_terrain(events: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """5-year prior averages of field observations recorded during PC site visits."""
    con = duckdb.connect(config={"threads": 4})
    dates = events[["station", "year"]].drop_duplicates()
    con.register("dates", pa.Table.from_pandas(dates, preserve_index=False))

    categories = {
        "1415": ["Importante", "Absent"],
        "1948": ["absence de seuil", "en aval d''un seuil"],
        "1422": ["Limpide", "Trouble"],
        "1410": ["Sale"],
        "1416": ["Forte", "Sans"],
        "1726": ["Basses eaux", "Moyennes eaux", "Lit plein ou presque"],
        "1947": [
            "Prélèvement effectué depuis un pont",
            "Prélèvement effectué à pied dans le lit du cours d''eau",
        ],
        "1411": ["Oui"],
        "1412": ["Oui"],
        "1423": ["Oui"],
        "1413": ["Oui"],
    }
    specs = [
        (p, "X", f"(RsParEnv='{v}')::FLOAT", f"cep_{p}_{i}")
        for p, vs in categories.items()
        for i, v in enumerate(vs)
    ]
    for p, u in [("1420", "117"), ("1421", "117"), ("1417", "111"), ("1418", "111"), ("1409", "27")]:
        val = "try_cast(replace(RsParEnv, ',', '.') AS FLOAT)"
        low = -50 if p == "1409" else 0
        high = 55 if p == "1409" else 100000
        specs.append((p, u, f"CASE WHEN {val} BETWEEN {low} AND {high} THEN {val} END", f"cep_{p}"))

    aggs = ",".join(
        f"avg({v}) FILTER (WHERE CdParametreEnv='{p}' AND CdUniteMesure='{u}') AS {c}"
        for p, u, v, c in specs
    )
    means = ",".join(f"avg({c}) AS {c}" for _, _, _, c in specs)
    cep_path = data_dir / "raw/naiades/pc_cep.parquet"
    tab = con.sql(
        f"""
        WITH visites AS (
            SELECT CdStationMesureEauxSurface AS station,
                   try_cast(DatePrel AS DATE) AS d,
                   {aggs}
            FROM '{cep_path}'
            WHERE (DateParEnv IS NULL OR DateParEnv <= DatePrel)
              AND CdQualParEnv NOT IN ('2', '4')
            GROUP BY 1, 2
        )
        SELECT e.station, e.year, {means}
        FROM dates e
        LEFT JOIN visites v
          ON e.station = v.station
         AND year(v.d) BETWEEN e.year - 5 AND e.year - 1
        GROUP BY 1, 2
        """
    ).df()
    con.close()
    left = events[["station", "year"]].copy()
    left["station"] = left["station"].astype(str)
    tab["station"] = tab["station"].astype(str)
    return (
        left.merge(tab, on=["station", "year"], validate="many_to_one")
        .drop(columns=["station", "year"])
        .set_axis(events.index)
        .astype("float32")
    )


def build_habitat(events: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Latest strictly prior Naïades hydromorphology (Carhyce) survey per station."""
    hm_dir = data_dir / "raw/naiades/hm"
    st_col, date_col = "CdStationMesureEauxSurface", "DatePrel"
    tables = []

    def _read(name: str, cols: list[str]) -> pd.DataFrame:
        return pd.read_parquet(hm_dir / f"{name}.parquet", columns=[st_col, date_col, *cols]).dropna(
            subset=[date_col]
        )

    for name, cols in {
        "operation": ["LargeurMiroirMoy", "DebitStation", "PenteMesuree"],
        "transect": ["LargeurPleinBordTransect", "HauteurPleinBordTransect"],
        "granulometrie": ["MesureGranulo"],
        "colmatage": ["ProfondeurOxygenee"],
        "point": ["ProfondeurPoint"],
    }.items():
        t = _read(name, cols)
        for c in cols:
            v = pd.to_numeric(t[c], errors="coerce")
            t[c] = v.where(v >= 0)
        tables.append(t.groupby([st_col, date_col])[cols].median())

    for name, col, levels in [
        ("point", "CdSubstratPoint", ["CG", "SG", "SF", "LI", "VA", "BG", "PG", "PF"]),
        ("berge", "MateriauxBerge", ["Matériaux naturels"]),
        ("berge", "RipisylveBerge", ["absence"]),
        ("transect", "FaciesSimplifieTransect", ["Radier", "Mouille", "Plat"]),
    ]:
        t = _read(name, [col]).dropna(subset=[col])
        for i, level in enumerate(levels):
            tables.append(
                t.assign(val=t[col].eq(level)).groupby([st_col, date_col])["val"].mean().rename(f"{col}_{i}")
            )

    visits = (
        pd.concat(tables, axis=1)
        .reset_index()
        .rename(columns={st_col: "station", date_col: "date_hm"})
    )
    visits["station"] = visits["station"].astype(str)
    visits["date_hm"] = pd.to_datetime(visits["date_hm"]).astype(events["date"].dtype)
    left = events[["station", "date"]].copy()
    left["station"] = left["station"].astype(str)
    left["_row"] = events.index
    align = pd.merge_asof(
        left.sort_values("date"),
        visits.sort_values("date_hm"),
        by="station",
        left_on="date",
        right_on="date_hm",
        allow_exact_matches=False,
    )
    assert (align["date_hm"].isna() | (align["date_hm"] < align["date"])).all()
    return (
        align.set_index("_row")
        .reindex(events.index)
        .drop(columns=["station", "date", "date_hm"])
        .add_prefix("hm_")
        .astype("float32")
    )


def build_context(
    events: pd.DataFrame,
    data_dir: Path,
    *,
    dummy_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Station typology, coordinates, calendar, SYRAH (masked <=2012), CORINE 2000, SEEE refs."""
    cat_df = pd.get_dummies(
        events[["her", "agence", "taille"]].astype(str),
        columns=["her", "agence", "taille"],
        dtype="float32",
    )
    if dummy_columns is None:
        dummy_columns = list(cat_df.columns)
    else:
        cat_df = cat_df.reindex(columns=dummy_columns, fill_value=0.0)

    geo = pd.DataFrame(
        {
            "altitude": events["altitude"].astype("float32"),
            "x_coord": events["x_coord"].astype("float32"),
            "y_coord": events["y_coord"].astype("float32"),
            "jour": events["date"].dt.dayofyear.astype("float32"),
            "annee": events["year"].astype("float32"),
        },
        index=events.index,
    )

    syrah = pd.read_parquet(data_dir / "external/station_context/syrah.parquet").drop(
        columns=["confiance", "distance_usra_m"], errors="ignore"
    )
    syrah = syrah.reindex(events["station"].to_numpy()).set_axis(events.index)
    syrah.loc[events["year"] <= 2012] = np.nan

    corine = (
        pd.read_parquet(data_dir / "external/station_context/corine_2000_buffers.parquet")
        .reindex(events["station"].to_numpy())
        .set_axis(events.index)
    )

    seee_refs = type_reference_features(events, load_seee_params(data_dir))
    ctx = pd.concat([cat_df, geo, syrah, corine, seee_refs], axis=1).astype("float32")
    return ctx, dummy_columns


def build_split_features(
    events: pd.DataFrame,
    corpus: Corpus,
    data_dir: Path,
    blocks: dict[str, list[str]],
    *,
    dummy_columns: list[str] | None = None,
    label: str = "split",
) -> tuple[pd.DataFrame, list[str]]:
    t0 = time.perf_counter()
    parts = []
    for name, fn in [
        ("socle", lambda: build_socle(events, corpus)),
        ("chimie", lambda: build_chimie_water(events, corpus, blocks)),
        ("sediments", lambda: build_sediments(events, corpus, blocks)),
        ("saisons", lambda: build_saisons(events, corpus, data_dir, blocks)),
        ("terrain", lambda: build_terrain(events, data_dir)),
        ("habitat", lambda: build_habitat(events, data_dir)),
    ]:
        ts = time.perf_counter()
        df = fn()
        parts.append(df)
        print(f"  [{label}] {name:10s}: {df.shape[1]:3d} cols ({time.perf_counter() - ts:.1f}s)", flush=True)

    ts = time.perf_counter()
    ctx, dummy_columns = build_context(events, data_dir, dummy_columns=dummy_columns)
    parts.append(ctx)
    print(f"  [{label}] {'context':10s}: {ctx.shape[1]:3d} cols ({time.perf_counter() - ts:.1f}s)", flush=True)

    x = pd.concat(parts, axis=1).astype("float32").replace([np.inf, -np.inf], np.nan)
    print(f"  [{label}] TOTAL: {x.shape} in {time.perf_counter() - t0:.1f}s", flush=True)
    return x, dummy_columns


def build_all_features(
    data_dir: str | Path = "data",
    cache_dir: str | Path = "artifacts/features",
    *,
    threads: int = 4,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and cache train & test baseline feature matrices from raw data."""
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)
    tr_path = cache_dir / "train_features.parquet"
    te_path = cache_dir / "test_features.parquet"
    if not force and tr_path.exists() and te_path.exists():
        print(f"Loading cached features from {cache_dir}")
        return pd.read_parquet(tr_path), pd.read_parquet(te_path)

    train_df = pd.read_parquet(data_dir / "splits/train.parquet")
    test_df = pd.read_parquet(data_dir / "splits/test.parquet")
    blocks = json.loads((data_dir / "external/sandre_blocks.json").read_text())["blocks"]
    corpus = Corpus.open(data_dir, threads=threads)

    print("Building baseline features from raw data...")
    x_train, dummy_cols = build_split_features(train_df, corpus, data_dir, blocks, label="train")
    x_test, _ = build_split_features(
        test_df, corpus, data_dir, blocks, dummy_columns=dummy_cols, label="test"
    )
    # Align exact column set learned from train (no test-only columns)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=np.nan).astype("float32")

    cache_dir.mkdir(parents=True, exist_ok=True)
    x_train.to_parquet(tr_path)
    x_test.to_parquet(te_path)
    return x_train, x_test
