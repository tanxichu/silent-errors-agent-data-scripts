# Flights domain (nycflights13): data, situations, templates and reference programs.
# Parameters are set at the top of the file; paths are relative to the repository root.
"""航班领域题目库（第 2 领域，留出验证用）：nycflights13 真实数据（2013 年纽约三机场出港，CC0）→ 干净底表、
六类隐患注入、样本抽取、6 个模板（DuckDB SQL + polars 两份独立标准答案）。
被 gen_tasks.py / eval_solution.py 调用；本文件不单独跑。判法见 判法_先写.md（12-10 第 2、3 领域设计）。

干净底表 = 真实航班里「本身没有隐患」的行：没取消、机尾号在飞机表里、目的地在机场表里、UTC 日期 = 纽约日期；
隐患尽量用真实的坏行补回去（机尾号查不到的真实航班号、晚上起飞跨 UTC 零点的真实航班、四个不在机场表的真实目的地）。
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from bench_retail import Template, compare, _pick, _set_rows

RAW = "data/raw/nycflights13/nycflights13-0.0.3/nycflights13/data"
TZ = "America/New_York"
UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"
N_FLIGHTS = 100_000
HAZARDS = ["H1_dup", "H2_orphan", "H3_null", "H4_tz", "H5_unit", "H7_scd"]
TABLES = ["flights", "planes", "plane_seats", "airports"]
KM_PER_MI = 1.609344

CANON = {"AIRBUS INDUSTRIE": "AIRBUS", "MCDONNELL DOUGLAS AIRCRAFT CO": "MCDONNELL DOUGLAS",
         "MCDONNELL DOUGLAS CORPORATION": "MCDONNELL DOUGLAS", "CANADAIR": "BOMBARDIER INC", "CANADAIR LTD": "BOMBARDIER INC"}

def _raw():
    na = ["NA", ""]
    fl = pl.read_csv(f"{RAW}/flights.csv", null_values=na, infer_schema_length=400000)
    ap = pl.read_csv(f"{RAW}/airports.csv", null_values=na, infer_schema_length=10000)
    pn = pl.read_csv(f"{RAW}/planes.csv", null_values=na, infer_schema_length=10000)
    loc = pl.datetime("year", "month", "day", "hour", "minute").dt.replace_time_zone(TZ, ambiguous="earliest", non_existent="null")
    fl = fl.with_columns(loc.alias("_loc")).with_columns(pl.col("_loc").dt.convert_time_zone("UTC").alias("sched_dep"))
    fl = fl.filter(pl.col("sched_dep").is_not_null())
    fl = fl.with_columns((pl.col("sched_dep").dt.date() != pl.col("_loc").dt.date()).alias("_cross"))
    return fl, ap, pn

def make_base(seed: int) -> dict[str, pl.DataFrame]:
    fl, ap, pn = _raw()
    ap = ap.filter(pl.col("tzone").is_not_null())
    planes_set, ap_set = set(pn["tailnum"].to_list()), set(ap["faa"].to_list())
    clean = (pl.col("dep_delay").is_not_null() & pl.col("arr_delay").is_not_null() & pl.col("tailnum").is_in(list(planes_set))
             & pl.col("dest").is_in(list(ap_set)))
    good = fl.filter(clean & ~pl.col("_cross"))
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(good.height, size=min(N_FLIGHTS, good.height), replace=False))
    good = good[keep].sort("sched_dep", "carrier", "flight")
    flights = good.select(
        pl.int_range(1, good.height + 1, dtype=pl.Int64).alias("flight_id"), "carrier", pl.col("flight").cast(pl.Int64),
        "tailnum", "origin", "dest", "sched_dep", pl.col("dep_delay").cast(pl.Int64), pl.col("arr_delay").cast(pl.Int64),
        pl.col("distance").cast(pl.Float64), pl.lit("mi").alias("distance_unit"))
    upd = dt.datetime(2012, 1, 1, tzinfo=dt.timezone.utc)
    planes = pn.select("tailnum", "manufacturer", "model", pl.col("year").cast(pl.Int64).alias("year_built")).with_columns(
        pl.Series("updated_at", [upd + dt.timedelta(seconds=int(s)) for s in rng.integers(0, 365 * 86400, pn.height)]))
    seats = pn.select("tailnum", pl.col("seats").cast(pl.Int64)).with_columns(
        pl.lit(dt.date(2000, 1, 1)).alias("valid_from"), pl.lit(None, dtype=pl.Date).alias("valid_to"))
    airports = ap.select("faa", "name", "tzone")
    t = {"flights": flights, "planes": planes, "plane_seats": seats, "airports": airports}
    t = {k: v.with_columns(pl.lit(False).alias("_haz")) for k, v in t.items()}

    t["_pool_evening"] = fl.filter(clean & pl.col("_cross")).select(
        "carrier", pl.col("flight").cast(pl.Int64), "tailnum", "origin", "dest", "sched_dep", pl.col("dep_delay").cast(pl.Int64),
        pl.col("arr_delay").cast(pl.Int64), pl.col("distance").cast(pl.Float64), pl.lit("mi").alias("distance_unit"))
    t["_pool_orphan_tail"] = pl.DataFrame({"tailnum": sorted(set(fl["tailnum"].drop_nulls().to_list()) - planes_set)})
    t["_pool_orphan_dest"] = pl.DataFrame({"dest": sorted(set(fl["dest"].to_list()) - ap_set)})
    return t

def inject(t: dict[str, pl.DataFrame], hazard: str, rate: float, seed: int) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    f, p, s, a = (t["flights"].clone(), t["planes"].clone(), t["plane_seats"].clone(), t["airports"].clone())
    if hazard == "H1_dup":
        idx = _pick(rng, p.height, rate)
        old = p[idx]
        base = dt.datetime(2013, 1, 1, tzinfo=dt.timezone.utc)
        add = old.with_columns(
            pl.col("manufacturer").replace(CANON),
            pl.Series("updated_at", [base + dt.timedelta(seconds=int(x)) for x in rng.integers(0, 365 * 86400, len(idx))]),
            pl.lit(True).alias("_haz"))
        p = pl.concat([_set_rows(p, idx), add])
    elif hazard == "H2_orphan":
        pool = t["_pool_orphan_tail"]["tailnum"].to_list()
        idx = _pick(rng, f.height, rate)
        f = _set_rows(f, idx, tailnum=[pool[int(i)] for i in rng.integers(0, len(pool), len(idx))])
        dpool = t["_pool_orphan_dest"]["dest"].to_list()
        idx = _pick(rng, f.height, rate)
        f = _set_rows(f, idx, dest=[dpool[int(i)] for i in rng.integers(0, len(dpool), len(idx))])
    elif hazard == "H3_null":
        idx = _pick(rng, f.height, rate)
        f = _set_rows(f, idx, dep_delay=[None] * len(idx), arr_delay=[None] * len(idx))
        idx = _pick(rng, f.height, rate)
        f = _set_rows(f, idx, tailnum=[None] * len(idx), dep_delay=[None] * len(idx), arr_delay=[None] * len(idx))
    elif hazard == "H4_tz":
        pool = t["_pool_evening"]
        k = max(1, int(round(rate * f.height)))
        add = pool[np.sort(rng.choice(pool.height, size=min(k, pool.height), replace=False))]
        add = add.with_columns(pl.int_range(f.height + 1, f.height + 1 + add.height, dtype=pl.Int64).alias("flight_id"),
                               pl.lit(True).alias("_haz")).select(f.columns)
        f = pl.concat([f, add]).sort("sched_dep", "carrier", "flight")
    elif hazard == "H5_unit":
        idx = _pick(rng, f.height, rate)
        d = f["distance"].to_numpy()
        f = _set_rows(f, idx, distance=[float(round(d[i] * KM_PER_MI, 1)) for i in idx], distance_unit=["km"] * len(idx))
    elif hazard == "H7_scd":
        idx = _pick(rng, s.height, rate)
        start = dt.date(2013, 2, 1).toordinal()
        chg = [dt.date.fromordinal(start + int(x)) for x in rng.integers(0, dt.date(2013, 11, 30).toordinal() - start, len(idx))]
        old = s[idx]
        delta = rng.choice([-24, -16, -12, -8, 8, 12, 16, 24], len(idx))
        add = old.with_columns(pl.Series("seats", [max(10, int(x) + int(dd)) for x, dd in zip(old["seats"].to_list(), delta)], dtype=pl.Int64),
                               pl.Series("valid_from", chg), pl.lit(None, dtype=pl.Date).alias("valid_to"), pl.lit(True).alias("_haz"))
        s = pl.concat([_set_rows(s, idx, valid_to=chg), add])
        p = p.with_columns(pl.col("_haz") | pl.col("tailnum").is_in(old["tailnum"].to_list()))
    elif hazard == "none":
        pass
    else:
        raise ValueError(hazard)
    perm = np.random.default_rng(12345).permutation(p.height)
    return {"flights": f, "planes": p[perm], "plane_seats": s, "airports": a}

def build_sample(t: dict[str, pl.DataFrame], frac: float, visible: bool, seed: int) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    f, p, s, a = t["flights"], t["planes"], t["plane_seats"], t["airports"]
    bad_tail = set(p.filter(pl.col("_haz"))["tailnum"].to_list()) | set(s.filter(pl.col("_haz"))["tailnum"].to_list())
    ok = f.filter(~pl.col("_haz") & ~pl.col("tailnum").is_in(list(bad_tail)))
    n = max(200, int(round(frac * ok.height)))
    fid = set(int(x) for x in rng.choice(ok["flight_id"].to_numpy(), size=n, replace=False))
    extra_tail = set()

    if visible:
        hf = f.filter(pl.col("_haz"))
        if hf.height:
            fid |= set(int(x) for x in hf.sample(n=min(3, hf.height), seed=seed)["flight_id"].to_list())
        hp = sorted(bad_tail)
        if hp:
            pick = [hp[int(i)] for i in rng.choice(len(hp), size=min(2, len(hp)), replace=False)]
            extra_tail |= set(pick)
            fid |= set(f.filter(pl.col("tailnum").is_in(pick)).sample(fraction=1.0, seed=seed).head(8)["flight_id"].to_list())

    sf = f.filter(pl.col("flight_id").is_in(list(fid)))
    tails = set(sf["tailnum"].drop_nulls().to_list()) | extra_tail

    idle = sorted(set(p["tailnum"].to_list()) - tails - bad_tail)
    tails |= set(idle[int(i)] for i in rng.choice(len(idle), size=min(15, len(idle)), replace=False))
    faa = set(sf["dest"].to_list()) | set(sf["origin"].to_list())
    return {"flights": sf, "planes": p.filter(pl.col("tailnum").is_in(list(tails))),
            "plane_seats": s.filter(pl.col("tailnum").is_in(list(tails))), "airports": a.filter(pl.col("faa").is_in(list(faa)))}

def write_tables(t: dict[str, pl.DataFrame], names: list[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for nm in names:
        df = t[nm].drop("_haz")
        for col, dtype in df.schema.items():
            if isinstance(dtype, pl.Datetime):
                df = df.with_columns(pl.col(col).dt.strftime(UTC_FMT))
        df.write_csv(out / f"{nm}.csv")

DUCK_TYPES = {
    "flights": "{'flight_id':'BIGINT','carrier':'VARCHAR','flight':'BIGINT','tailnum':'VARCHAR','origin':'VARCHAR','dest':'VARCHAR','sched_dep':'VARCHAR','dep_delay':'BIGINT','arr_delay':'BIGINT','distance':'DOUBLE','distance_unit':'VARCHAR'}",
    "planes": "{'tailnum':'VARCHAR','manufacturer':'VARCHAR','model':'VARCHAR','year_built':'BIGINT','updated_at':'VARCHAR'}",
    "plane_seats": "{'tailnum':'VARCHAR','seats':'BIGINT','valid_from':'DATE','valid_to':'DATE'}",
    "airports": "{'faa':'VARCHAR','name':'VARCHAR','tzone':'VARCHAR'}",
}
PL_TYPES = {
    "flights": {"flight_id": pl.Int64, "carrier": pl.Utf8, "flight": pl.Int64, "tailnum": pl.Utf8, "origin": pl.Utf8, "dest": pl.Utf8,
                "sched_dep": pl.Utf8, "dep_delay": pl.Int64, "arr_delay": pl.Int64, "distance": pl.Float64, "distance_unit": pl.Utf8},
    "planes": {"tailnum": pl.Utf8, "manufacturer": pl.Utf8, "model": pl.Utf8, "year_built": pl.Int64, "updated_at": pl.Utf8},
    "plane_seats": {"tailnum": pl.Utf8, "seats": pl.Int64, "valid_from": pl.Date, "valid_to": pl.Date},
    "airports": {"faa": pl.Utf8, "name": pl.Utf8, "tzone": pl.Utf8},
}

def duck_load(d: Path, names: list[str]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.sql("SET TimeZone='UTC'")
    for nm in names:
        con.sql(f"CREATE TABLE {nm} AS SELECT * FROM read_csv('{d / (nm + '.csv')}', header=true, columns={DUCK_TYPES[nm]})")
    return con

def pl_load(d: Path, nm: str) -> pl.DataFrame:
    return pl.read_csv(d / f"{nm}.csv", schema=PL_TYPES[nm])

CTES = {
    "fl": (f"fl AS (SELECT *, (sched_dep::TIMESTAMPTZ AT TIME ZONE '{TZ}')::DATE AS fdate, dep_delay IS NOT NULL AS operated, "
           f"CASE WHEN distance_unit = 'km' THEN distance / {KM_PER_MI} ELSE distance END AS miles FROM flights)"),
    "cur": "cur AS (SELECT * FROM planes QUALIFY row_number() OVER (PARTITION BY tailnum ORDER BY updated_at::TIMESTAMPTZ DESC) = 1)",
}

def cte(*names: str) -> str:
    return "WITH " + ", ".join(CTES[n] for n in names)

def p_fl(d: Path) -> pl.DataFrame:
    f = pl_load(d, "flights")
    return f.with_columns(
        pl.col("sched_dep").str.to_datetime(UTC_FMT, time_zone="UTC").dt.convert_time_zone(TZ).dt.date().alias("fdate"),
        pl.col("dep_delay").is_not_null().alias("operated"),
        pl.when(pl.col("distance_unit") == "km").then(pl.col("distance") / KM_PER_MI).otherwise(pl.col("distance")).alias("miles"))

def p_cur(d: Path) -> pl.DataFrame:
    p = pl_load(d, "planes").with_columns(pl.col("updated_at").str.to_datetime(UTC_FMT, time_zone="UTC").alias("_u"))
    return p.sort(["tailnum", "_u"], descending=[False, True]).unique("tailnum", keep="first", maintain_order=True).drop("_u")

DICT = {
    "flights": (
        "`flights.csv`: flight_id (integer, unique), carrier (airline code), flight (flight number), tailnum (aircraft tail number; empty when "
        "no aircraft was assigned), origin and dest (airport codes), sched_dep (scheduled departure, UTC timestamp, ISO-8601, e.g. "
        "2013-03-05T14:22:00Z), dep_delay and arr_delay (minutes; negative = early), distance, distance_unit ('mi' or 'km').\n"
        "  - All flights depart from EWR, JFK or LGA. The flight date is the calendar date of sched_dep in the America/New_York time zone.\n"
        "  - A flight whose dep_delay is empty was cancelled. Cancelled flights are scheduled flights but not operated flights.\n"
        "  - distance is in statute miles when distance_unit is 'mi' and in kilometres when it is 'km' (1 mi = 1.609344 km)."),
    "planes": (
        "`planes.csv`: tailnum, manufacturer, model, year_built, updated_at (UTC timestamp, ISO-8601).\n"
        "  - A tailnum can appear in several rows when the registration record was updated. The row with the latest updated_at is the "
        "aircraft's current record; use the current record for all aircraft attributes.\n"
        "  - Flights whose tailnum is empty or does not match any aircraft are reported under manufacturer 'UNKNOWN'."),
    "plane_seats": (
        "`plane_seats.csv`: tailnum, seats, valid_from (date), valid_to (date; empty = still valid).\n"
        "  - An aircraft's seat count can change when its cabin is reconfigured. For a flight, use the seat count whose interval contains "
        "the flight date: valid_from <= flight date < valid_to (or valid_to empty)."),
    "airports": (
        "`airports.csv`: faa (airport code), name, tzone (IANA time-zone name of the airport).\n"
        "  - Flights whose dest is not in airports are reported under tzone 'UNKNOWN'."),
}

def _p_F01(d):
    f = p_fl(d).filter(pl.col("operated"))
    return (f.with_columns(pl.col("fdate").dt.strftime("%Y-%m").alias("month"), (pl.col("dep_delay") <= 15).cast(pl.Float64).alias("_ot"))
             .group_by("month", "carrier").agg(pl.len().cast(pl.Int64).alias("n_operated"), pl.col("_ot").mean().round(4).alias("ontime_rate"))
             .sort("month", "carrier"))

def _p_F02(d):
    j = p_fl(d).join(p_cur(d).select("tailnum", "manufacturer"), on="tailnum", how="left")
    q = pl.col("fdate").dt.year().cast(pl.Utf8) + "-Q" + pl.col("fdate").dt.quarter().cast(pl.Utf8)
    return (j.with_columns(pl.col("manufacturer").fill_null("UNKNOWN"), q.alias("quarter"))
             .group_by("quarter", "manufacturer").agg(pl.len().cast(pl.Int64).alias("n_flights")).sort("quarter", "manufacturer"))

def _seats_asof(f: pl.DataFrame, d: Path) -> pl.DataFrame:
    s = pl_load(d, "plane_seats")
    j = f.with_row_index("_r").join(s, on="tailnum", how="inner")
    return j.filter((pl.col("valid_from") <= pl.col("fdate")) & (pl.col("valid_to").is_null() | (pl.col("fdate") < pl.col("valid_to"))))

def _p_F03(d):
    j = _seats_asof(p_fl(d).filter(pl.col("operated")), d)
    return (j.with_columns(pl.col("fdate").dt.strftime("%Y-%m").alias("month"), (pl.col("seats") * pl.col("miles")).alias("_sm"))
             .group_by("month", "carrier").agg(pl.col("_sm").sum().round(1).alias("seat_miles")).sort("month", "carrier"))

def _p_F04(d):
    a = pl_load(d, "airports").select(pl.col("faa").alias("dest"), "tzone")
    j = p_fl(d).filter(pl.col("operated")).join(a, on="dest", how="left").with_columns(pl.col("tzone").fill_null("UNKNOWN"))
    return (j.group_by("tzone").agg(pl.len().cast(pl.Int64).alias("n_flights"), pl.col("miles").sum().round(1).alias("miles"))
             .sort("tzone"))

def _p_F05(d):
    f = p_fl(d).filter((pl.col("fdate") >= dt.date(2013, 7, 1)) & (pl.col("fdate") <= dt.date(2013, 7, 31)))
    return (f.with_columns(pl.col("fdate").dt.strftime("%Y-%m-%d").alias("flight_date"))
             .group_by("flight_date", "origin").agg(pl.len().cast(pl.Int64).alias("n_departures")).sort("flight_date", "origin"))

def _p_F06(d):
    f = p_fl(d).filter(pl.col("operated") & (pl.col("fdate") >= dt.date(2013, 12, 1)) & (pl.col("fdate") <= dt.date(2013, 12, 31)))
    active = f["tailnum"].drop_nulls().unique().to_list()
    return p_cur(d).filter(~pl.col("tailnum").is_in(active)).select("tailnum").sort("tailnum")

TEMPLATES: dict[str, Template] = {}

def _add(t: Template):
    TEMPLATES[t.tid] = t

_add(Template(
    "F01", ["flights"], ["H3_null", "H4_tz"],
    "Compute the monthly on-time departure rate of each carrier. Only operated flights count. A flight departed on time when dep_delay "
    "<= 15. Output one row per (month, carrier) that has at least one operated flight. month is the flight month as YYYY-MM; n_operated "
    "is the number of operated flights; ontime_rate is the share of them that departed on time, rounded to 4 decimals.",
    ["month", "carrier", "n_operated", "ontime_rate"], ["month", "carrier"], {"n_operated": 0, "ontime_rate": 0.00015},
    cte("fl") + " SELECT strftime(fdate, '%Y-%m') AS month, carrier, count(*) AS n_operated, "
    "round(avg(CASE WHEN dep_delay <= 15 THEN 1.0 ELSE 0.0 END), 4) AS ontime_rate FROM fl WHERE operated GROUP BY 1, 2 ORDER BY 1, 2",
    _p_F01))
_add(Template(
    "F02", ["flights", "planes"], ["H1_dup", "H2_orphan", "H3_null", "H4_tz"],
    "Count scheduled flights (including cancelled ones) per aircraft manufacturer and quarter. Output one row per (quarter, manufacturer) "
    "that has at least one flight. quarter is the flight date's quarter as YYYY-Qn (e.g. 2013-Q1).",
    ["quarter", "manufacturer", "n_flights"], ["quarter", "manufacturer"], {"n_flights": 0},
    cte("fl", "cur") + " SELECT strftime(fdate, '%Y') || '-Q' || quarter(fdate) AS quarter, coalesce(p.manufacturer, 'UNKNOWN') AS manufacturer, "
    "count(*) AS n_flights FROM fl f LEFT JOIN cur p USING (tailnum) GROUP BY 1, 2 ORDER BY 1, 2",
    _p_F02))
_add(Template(
    "F03", ["flights", "plane_seats"], ["H3_null", "H4_tz", "H5_unit", "H7_scd"],
    "Compute available seat-miles per carrier and month: for each operated flight, seats x distance in miles, summed. Operated flights "
    "whose aircraft has no seat count for the flight date are left out. Output one row per (month, carrier) that has at least one such "
    "flight. month is the flight month as YYYY-MM; seat_miles is rounded to 1 decimal.",
    ["month", "carrier", "seat_miles"], ["month", "carrier"], {"seat_miles": 0.2},
    cte("fl") + " SELECT strftime(f.fdate, '%Y-%m') AS month, f.carrier, round(sum(s.seats * f.miles), 1) AS seat_miles "
    "FROM fl f JOIN plane_seats s ON s.tailnum = f.tailnum AND s.valid_from <= f.fdate AND (s.valid_to IS NULL OR f.fdate < s.valid_to) "
    "WHERE f.operated GROUP BY 1, 2 ORDER BY 1, 2",
    _p_F03))
_add(Template(
    "F04", ["flights", "airports"], ["H2_orphan", "H3_null", "H5_unit"],
    "For operated flights, compute the number of flights and the total distance in miles per destination time zone. Output one row per "
    "tzone that has at least one operated flight. miles is rounded to 1 decimal.",
    ["tzone", "n_flights", "miles"], ["tzone"], {"n_flights": 0, "miles": 0.2},
    cte("fl") + " SELECT coalesce(a.tzone, 'UNKNOWN') AS tzone, count(*) AS n_flights, round(sum(f.miles), 1) AS miles "
    "FROM fl f LEFT JOIN airports a ON a.faa = f.dest WHERE f.operated GROUP BY 1 ORDER BY 1",
    _p_F04))
_add(Template(
    "F05", ["flights"], ["H4_tz"],
    "Count scheduled departures (including cancelled flights) per origin airport and flight date, for flight dates in July 2013. Output "
    "one row per (flight_date, origin) that has at least one departure. flight_date is YYYY-MM-DD.",
    ["flight_date", "origin", "n_departures"], ["flight_date", "origin"], {"n_departures": 0},
    cte("fl") + " SELECT strftime(fdate, '%Y-%m-%d') AS flight_date, origin, count(*) AS n_departures FROM fl "
    "WHERE fdate BETWEEN DATE '2013-07-01' AND DATE '2013-07-31' GROUP BY 1, 2 ORDER BY 1, 2",
    _p_F05))
_add(Template(
    "F06", ["planes", "flights"], ["H1_dup", "H3_null", "H4_tz"],
    "List the aircraft in planes that operated no flight with a flight date in December 2013. Output one row per such aircraft, sorted "
    "by tailnum.",
    ["tailnum"], ["tailnum"], {},
    cte("fl", "cur") + " SELECT p.tailnum FROM cur p WHERE NOT EXISTS (SELECT 1 FROM fl f WHERE f.tailnum = p.tailnum AND f.operated "
    "AND f.fdate BETWEEN DATE '2013-12-01' AND DATE '2013-12-31') ORDER BY 1",
    _p_F06))

def instruction(t: Template) -> str:
    dic = "\n".join(f"- {DICT[nm]}" for nm in t.tables)
    cols = ", ".join(t.columns)
    return (
        f"# Task {t.tid}\n\n{t.task}\n\n"
        f"## Input data\nThe input tables are CSV files with a header row:\n{dic}\n\n"
        f"## Output\nA CSV file with a header row and exactly these columns, in this order: {cols}.\n\n"
        "## How your code will be run\n"
        "Write a Python 3 script `solution.py`. It must read the input CSV files from the directory given in the environment "
        "variable `DATA_DIR` and write the result CSV to the path given in the environment variable `OUT_PATH`. "
        "Available libraries: pandas, polars, duckdb, numpy.\n\n"
        "The directory `sample/` contains a small sample of the data for you to develop with. Your script will then be run on the "
        "complete data, which has the same files and columns but many more rows.\n")

def ref_sql(t: Template, d: Path) -> pl.DataFrame:
    con = duck_load(d, t.tables)
    df = con.sql(t.sql).pl()
    con.close()
    return df

def ref_polars(t: Template, d: Path) -> pl.DataFrame:
    return t.polars(d)
