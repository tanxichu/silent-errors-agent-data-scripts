# Weather domain (NOAA ISD 2023): data, situations, templates and reference programs.
# Parameters are set at the top of the file; paths are relative to the repository root.
"""气象领域题目库（第 3 领域，留出验证用）：NOAA ISD 逐时观测（2023 年，64 个美国机场站，美国政府公开数据）→ 干净底表、
七类隐患注入、样本抽取、6 个模板（DuckDB SQL + polars 两份独立标准答案）。
被 gen_tasks.py / eval_solution.py 调用；本文件不单独跑。判法见 判法_先写.md（12-10 第 2、3 领域设计）。

干净底表 = 51 个 WBAN 号不以 0 开头的站，每站每小时取第一条 FM-15 例行报、温度有值；时间戳按站的当地时区写成带偏移的 ISO-8601。
隐患：更正报（同站同时刻多一行，received_at 更晚）、站在站表里查不到、温度 999.9 = 没测到、部分行时间戳写成 UTC（Z）、
部分行温度用华氏、补进 WBAN 号以 0 开头的真实站、传感器换过（校正值从某天起变了）。
"""
from __future__ import annotations

import datetime as dt
import glob
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from bench_retail import Template, compare, _pick, _set_rows

RAW = "data/raw/noaa_isd"
UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"
HAZARDS = ["H1_dup", "H2_orphan", "H3_null", "H4_tz", "H5_unit", "H6_zero", "H7_scd"]
TABLES = ["stations", "observations", "sensor_offsets"]
MISSING = 999.9
TZ_OF = {
    **{k: "America/New_York" for k in "KATL KBOS KJFK KLGA KPHL KDCA KCLT KMIA KTPA KCLE KPIT KBUF KRDU KJAX KORF KGSP KBGM KISP KAGS KMCN KCHS KSAV".split()},
    "KDTW": "America/Detroit",
    **{k: "America/Chicago" for k in "KORD KMSP KSTL KMEM KMSY KIAH KAUS KSAT KMKE KDSM KOMA KOKC KTUL KLIT KDFW KICT KMCI KHSV KJAN KLCH KMOB KBNA".split()},
    **{k: "America/Denver" for k in "KSLC KABQ KBIL KELP KDEN".split()}, "KBOI": "America/Boise",
    **{k: "America/Phoenix" for k in "KPHX KTUS".split()},
    **{k: "America/Los_Angeles" for k in "KLAX KSFO KSAN KLAS KSMF KFAT KSEA KPDX".split()},
    **{k: "America/Anchorage" for k in "PANC PAFA".split()}, "PHNL": "Pacific/Honolulu",
}

def _read_station(path: str) -> pl.DataFrame:
    r = pl.read_csv(path, infer_schema=False, columns=["DATE", "REPORT_TYPE", "TMP"])
    r = r.filter((pl.col("REPORT_TYPE").str.strip_chars() == "FM-15") & ~pl.col("TMP").str.starts_with("+9999")
                 & ~pl.col("TMP").str.starts_with("-9999"))
    r = r.with_columns(pl.col("DATE").str.to_datetime("%Y-%m-%dT%H:%M:%S", time_zone="UTC").alias("obs_ts"),
                       (pl.col("TMP").str.slice(0, 5).cast(pl.Int64) / 10.0).round(1).alias("temp"))
    r = r.with_columns(pl.col("obs_ts").dt.truncate("1h").alias("_h")).sort("obs_ts").unique("_h", keep="first", maintain_order=True)
    return r.filter(pl.col("obs_ts").dt.year() == 2023).select("obs_ts", "temp")

def make_base(seed: int) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    meta = pl.read_csv(f"{RAW}/stations_pick.csv", infer_schema=False)
    meta = meta.select(pl.col("WBAN").alias("station_id"), pl.col("ICAO").alias("icao"), pl.col("STATION NAME").alias("name"),
                       pl.col("STATE").alias("state"), pl.col("ICAO").replace_strict(TZ_OF).alias("tzone"),
                       pl.col("ELEV(M)").cast(pl.Float64).alias("elevation_m"), (pl.col("USAF") + pl.col("WBAN")).alias("_file"))
    obs = []
    for row in meta.iter_rows(named=True):
        o = _read_station(f"{RAW}/2023/{row['_file']}.csv")
        obs.append(o.with_columns(pl.lit(row["station_id"]).alias("station_id")))
    obs = pl.concat(obs).select("station_id", "obs_ts", "temp")
    obs = obs.with_columns(pl.lit("C").alias("temp_unit"),
                           (pl.col("obs_ts") + pl.duration(minutes=pl.Series(rng.integers(2, 10, obs.height)))).alias("received_at"),
                           pl.lit(False).alias("_zfmt"))
    lead0 = meta.filter(pl.col("station_id").str.starts_with("0"))["station_id"].to_list()
    stations = meta.drop("_file")
    offs = stations.select("station_id").with_columns(
        pl.Series("offset_c", np.round(rng.choice(np.arange(-3, 4), stations.height) / 10.0, 1)),
        pl.lit(dt.date(2000, 1, 1)).alias("valid_from"), pl.lit(None, dtype=pl.Date).alias("valid_to"))
    t = {"stations": stations.filter(~pl.col("station_id").is_in(lead0)),
         "observations": obs.filter(~pl.col("station_id").is_in(lead0)),
         "sensor_offsets": offs.filter(~pl.col("station_id").is_in(lead0))}
    t = {k: v.with_columns(pl.lit(False).alias("_haz")) for k, v in t.items()}

    t["_pool_lead0_stations"] = stations.filter(pl.col("station_id").is_in(lead0))
    t["_pool_lead0_obs"] = obs.filter(pl.col("station_id").is_in(lead0))
    t["_pool_lead0_offs"] = offs.filter(pl.col("station_id").is_in(lead0))
    t["_tz"] = stations.select("station_id", "tzone")
    return t

def inject(t: dict[str, pl.DataFrame], hazard: str, rate: float, seed: int) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    s, o, k = t["stations"].clone(), t["observations"].clone(), t["sensor_offsets"].clone()
    n_st = s.height
    if hazard == "H1_dup":
        idx = _pick(rng, o.height, rate)
        old = o[idx]
        delta = rng.choice([-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0], len(idx))
        add = old.with_columns(pl.Series("temp", np.round(old["temp"].to_numpy() + delta, 1)).round(1),
                               (pl.col("received_at") + pl.duration(minutes=pl.Series(rng.integers(30, 180, len(idx))))).alias("received_at"),
                               pl.lit(True).alias("_haz"))
        o = pl.concat([_set_rows(o, idx), add]).sort("station_id", "obs_ts", "received_at")
    elif hazard == "H2_orphan":
        kk = max(1, int(round(rate * n_st)))
        gone = [s["station_id"][int(i)] for i in rng.choice(n_st, size=kk, replace=False)]
        s = s.filter(~pl.col("station_id").is_in(gone))
        o = o.with_columns(pl.col("_haz") | pl.col("station_id").is_in(gone))
        k = k.with_columns(pl.col("_haz") | pl.col("station_id").is_in(gone))
    elif hazard == "H3_null":
        idx = _pick(rng, o.height, rate)
        o = _set_rows(o, idx, temp=[MISSING] * len(idx))
    elif hazard == "H4_tz":
        idx = _pick(rng, o.height, rate)
        o = _set_rows(o, idx, _zfmt=[True] * len(idx))
    elif hazard == "H5_unit":
        cand = np.where(o["temp"].to_numpy() != 30.0)[0]
        idx = np.sort(cand[_pick(rng, len(cand), rate * o.height / len(cand))])
        c = o["temp"].to_numpy()
        o = _set_rows(o, idx, temp=[float(round(c[i] * 9 / 5 + 32, 1)) for i in idx], temp_unit=["F"] * len(idx))
    elif hazard == "H6_zero":
        pool = t["_pool_lead0_stations"]
        kk = min(pool.height, max(1, int(round(rate * n_st))))
        add = pool[np.sort(rng.choice(pool.height, size=kk, replace=False))]["station_id"].to_list()
        flag = pl.lit(True).alias("_haz")
        s = pl.concat([s, t["_pool_lead0_stations"].filter(pl.col("station_id").is_in(add)).with_columns(flag)])
        o = pl.concat([o, t["_pool_lead0_obs"].filter(pl.col("station_id").is_in(add)).with_columns(flag)]).sort("station_id", "obs_ts")
        k = pl.concat([k, t["_pool_lead0_offs"].filter(pl.col("station_id").is_in(add)).with_columns(flag)])
    elif hazard == "H7_scd":
        kk = max(1, int(round(rate * k.height)))
        idx = np.sort(rng.choice(k.height, size=kk, replace=False))
        start = dt.date(2023, 2, 1).toordinal()
        chg = [dt.date.fromordinal(start + int(x)) for x in rng.integers(0, dt.date(2023, 11, 30).toordinal() - start, kk)]
        old = k[idx]
        new_off = [round(float(v) + float(rng.choice([-0.8, -0.6, -0.5, 0.5, 0.6, 0.8])), 1) for v in old["offset_c"].to_list()]
        add = old.with_columns(pl.Series("offset_c", new_off), pl.Series("valid_from", chg), pl.lit(None, dtype=pl.Date).alias("valid_to"),
                               pl.lit(True).alias("_haz"))
        k = pl.concat([_set_rows(k, idx, valid_to=chg), add])
        o = o.with_columns(pl.col("_haz") | pl.col("station_id").is_in(old["station_id"].to_list()))
    elif hazard == "none":
        pass
    else:
        raise ValueError(hazard)
    return {"stations": s, "observations": o, "sensor_offsets": k, "_tz": t["_tz"]}

def _local_date(o: pl.DataFrame, tz: pl.DataFrame) -> pl.Series:
    j = o.select("station_id", "obs_ts").with_row_index("_r").join(tz, on="station_id", how="left")
    parts = []
    for z in j["tzone"].unique().to_list():
        g = j.filter(pl.col("tzone") == z)
        parts.append(g.select("_r", pl.col("obs_ts").dt.convert_time_zone(z).dt.date().alias("_d")))
    return pl.concat(parts).sort("_r")["_d"]

def build_sample(t: dict[str, pl.DataFrame], frac: float, visible: bool, seed: int) -> dict[str, pl.DataFrame]:
    """样本 = 几个站 × 十几个当地日期的全部观测（3 月、7 月各 4 天，另 4 天随机）。frac 不用（按站和日期取）。"""
    rng = np.random.default_rng(seed)
    s, o, k = t["stations"], t["observations"], t["sensor_offsets"]
    o = o.with_columns(_local_date(o, t["_tz"]).alias("_ld"))
    bad_st = set(o.filter(pl.col("_haz"))["station_id"].to_list()) if not o["_haz"].all() else set()
    bad_st = {x for x in bad_st if o.filter((pl.col("station_id") == x) & ~pl.col("_haz")).height == 0} | \
        set(k.filter(pl.col("_haz"))["station_id"].to_list()) | set(s.filter(pl.col("_haz"))["station_id"].to_list())
    good_st = sorted(set(s["station_id"].to_list()) - bad_st)
    st = [good_st[int(i)] for i in rng.choice(len(good_st), size=min(6, len(good_st)), replace=False)]

    def days(lo, hi, n):
        a, b = lo.toordinal(), hi.toordinal()
        return [dt.date.fromordinal(int(x)) for x in rng.choice(np.arange(a, b + 1), size=n, replace=False)]
    dates = days(dt.date(2023, 3, 1), dt.date(2023, 3, 31), 4) + days(dt.date(2023, 7, 1), dt.date(2023, 7, 31), 4) + \
        days(dt.date(2023, 1, 2), dt.date(2023, 12, 30), 4)
    pick = pl.col("station_id").is_in(st) & pl.col("_ld").is_in(dates)
    so = o.filter(pick & ~pl.col("_haz"))
    keep_st = set(st)

    if visible:
        ho = o.filter(pl.col("_haz"))
        hs = set(k.filter(pl.col("_haz"))["station_id"].to_list()) | set(s.filter(pl.col("_haz"))["station_id"].to_list())
        if ho.height and not hs:
            for r in ho.sample(n=min(3, ho.height), seed=seed).iter_rows(named=True):
                so = pl.concat([so, o.filter((pl.col("station_id") == r["station_id"]) & (pl.col("_ld") == r["_ld"]))])
                keep_st.add(r["station_id"])
        hs |= {x for x in set(ho["station_id"].to_list()) if x not in set(s["station_id"].to_list())}
        if hs:
            for x in [sorted(hs)[int(i)] for i in rng.choice(len(hs), size=min(2, len(hs)), replace=False)]:
                ox = o.filter(pl.col("station_id") == x)
                kk = k.filter((pl.col("station_id") == x) & pl.col("valid_to").is_null())
                lo = kk["valid_from"].max() if kk.height else dt.date(2023, 1, 2)
                dd = sorted(set(ox.filter(pl.col("_ld") >= max(lo, dt.date(2023, 1, 2)))["_ld"].to_list()))
                for d in [dd[int(i)] for i in rng.choice(len(dd), size=min(2, len(dd)), replace=False)]:
                    so = pl.concat([so, ox.filter(pl.col("_ld") == d)])
                keep_st.add(x)
    so = so.unique(maintain_order=True).sort("station_id", "obs_ts", "received_at").drop("_ld")
    return {"stations": s.filter(pl.col("station_id").is_in(list(keep_st))), "observations": so,
            "sensor_offsets": k.filter(pl.col("station_id").is_in(list(keep_st))), "_tz": t["_tz"]}

def write_tables(t: dict[str, pl.DataFrame], names: list[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for nm in names:
        df = t[nm]
        if nm == "observations":
            j = df.with_row_index("_r").join(t["_tz"], on="station_id", how="left")
            parts = []
            for z in j["tzone"].unique().to_list():
                g = j.filter(pl.col("tzone") == z)
                parts.append(g.with_columns(pl.when(pl.col("_zfmt")).then(pl.col("obs_ts").dt.strftime(UTC_FMT))
                                            .otherwise(pl.col("obs_ts").dt.convert_time_zone(z).dt.strftime("%Y-%m-%dT%H:%M:%S%:z"))
                                            .alias("obs_ts")))
            df = pl.concat(parts).sort("_r").drop("_r", "tzone", "_zfmt")
        df = df.drop("_haz")
        for col, dtype in df.schema.items():
            if isinstance(dtype, pl.Datetime):
                df = df.with_columns(pl.col(col).dt.strftime(UTC_FMT))
        df.write_csv(out / f"{nm}.csv")

DUCK_TYPES = {
    "stations": "{'station_id':'VARCHAR','icao':'VARCHAR','name':'VARCHAR','state':'VARCHAR','tzone':'VARCHAR','elevation_m':'DOUBLE'}",
    "observations": "{'station_id':'VARCHAR','obs_ts':'VARCHAR','temp':'DOUBLE','temp_unit':'VARCHAR','received_at':'VARCHAR'}",
    "sensor_offsets": "{'station_id':'VARCHAR','offset_c':'DOUBLE','valid_from':'DATE','valid_to':'DATE'}",
}
PL_TYPES = {
    "stations": {"station_id": pl.Utf8, "icao": pl.Utf8, "name": pl.Utf8, "state": pl.Utf8, "tzone": pl.Utf8, "elevation_m": pl.Float64},
    "observations": {"station_id": pl.Utf8, "obs_ts": pl.Utf8, "temp": pl.Float64, "temp_unit": pl.Utf8, "received_at": pl.Utf8},
    "sensor_offsets": {"station_id": pl.Utf8, "offset_c": pl.Float64, "valid_from": pl.Date, "valid_to": pl.Date},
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
    "ob": ("ob AS (SELECT station_id, obs_ts::TIMESTAMPTZ AS ts, "
           "CASE WHEN temp_unit = 'F' THEN (temp - 32.0) * 5.0 / 9.0 ELSE temp END AS temp_c FROM observations "
           "QUALIFY row_number() OVER (PARTITION BY station_id, obs_ts::TIMESTAMPTZ ORDER BY received_at::TIMESTAMPTZ DESC) = 1)"),
    "v": "v AS (SELECT * FROM ob WHERE temp_c IS NOT NULL AND NOT (temp_c = 999.9))",
    "vl": "vl AS (SELECT v.*, timezone(s.tzone, v.ts)::DATE AS ld FROM v JOIN stations s USING (station_id))",
    "allv": ("allv AS (SELECT ob.station_id, timezone(s.tzone, ob.ts)::DATE AS ld, (ob.temp_c <> 999.9) AS ok "
             "FROM ob JOIN stations s USING (station_id))"),
}

def cte(*names: str) -> str:
    return "WITH " + ", ".join(CTES[n] for n in names)

def p_ob(d: Path) -> pl.DataFrame:
    o = pl_load(d, "observations")
    ts = pl.col("obs_ts").str.replace(r"Z$", "+00:00").str.to_datetime("%Y-%m-%dT%H:%M:%S%:z", time_zone="UTC")
    rc = pl.col("received_at").str.to_datetime(UTC_FMT, time_zone="UTC")
    o = o.with_columns(ts.alias("ts"), rc.alias("_rc"))
    o = o.sort(["station_id", "ts", "_rc"], descending=[False, False, True]).unique(["station_id", "ts"], keep="first", maintain_order=True)
    tc = pl.when(pl.col("temp_unit") == "F").then((pl.col("temp") - 32.0) * 5.0 / 9.0).otherwise(pl.col("temp"))
    return o.with_columns(tc.alias("temp_c")).select("station_id", "ts", "temp_c")

def p_valid(d: Path) -> pl.DataFrame:
    return p_ob(d).filter(pl.col("temp_c") != MISSING)

def p_local(df: pl.DataFrame, d: Path) -> pl.DataFrame:
    s = pl_load(d, "stations").select("station_id", "tzone")
    j = df.join(s, on="station_id", how="inner")
    parts = [g.with_columns(pl.col("ts").dt.convert_time_zone(z).dt.date().alias("ld")).drop("tzone")
             for z in j["tzone"].unique().to_list() for g in [j.filter(pl.col("tzone") == z)]]
    return pl.concat(parts) if parts else j.drop("tzone").with_columns(pl.lit(None, dtype=pl.Date).alias("ld"))

DICT = {
    "stations": (
        "`stations.csv`: station_id (5-character WBAN station number), icao, name, state, tzone (IANA time-zone name of the station), "
        "elevation_m.\n"
        "  - station_id may start with 0; keep it as text.\n"
        "  - Observations whose station_id is not in stations are reported under state 'UNKNOWN'."),
    "observations": (
        "`observations.csv`: station_id, obs_ts (observation time, ISO-8601 with a UTC offset, e.g. 2023-07-04T13:51:00-07:00 or "
        "2023-07-04T20:51:00Z), temp, temp_unit ('C' or 'F'), received_at (UTC timestamp, ISO-8601).\n"
        "  - The local date of an observation is the calendar date of obs_ts in the station's time zone (stations.tzone).\n"
        "  - A station and observation time can appear in several rows when a corrected report was issued; use the row with the latest "
        "received_at.\n"
        "  - temp is in degrees Celsius when temp_unit is 'C' and in degrees Fahrenheit when it is 'F' (C = (F - 32) x 5 / 9).\n"
        "  - temp = 999.9 means the sensor reported no value. Such rows are not valid observations.\n"
        "  - All temperature results are in degrees Celsius."),
    "sensor_offsets": (
        "`sensor_offsets.csv`: station_id, offset_c, valid_from (date), valid_to (date; empty = still valid).\n"
        "  - The calibrated temperature of an observation is its temperature in Celsius + offset_c, using the offset whose interval "
        "contains the observation's local date: valid_from <= local date < valid_to (or valid_to empty)."),
}

def _p_W01(d):
    v = p_local(p_valid(d), d).filter((pl.col("ld") >= dt.date(2023, 7, 1)) & (pl.col("ld") <= dt.date(2023, 7, 31)))
    return (v.group_by("station_id", "ld").agg(pl.col("temp_c").max().round(1).alias("tmax_c"), pl.col("temp_c").min().round(1).alias("tmin_c"))
             .with_columns(pl.col("ld").dt.strftime("%Y-%m-%d").alias("local_date")).select("station_id", "local_date", "tmax_c", "tmin_c")
             .sort("station_id", "local_date"))

def _p_W02(d):
    s = pl_load(d, "stations").select("station_id", "state")
    j = p_valid(d).join(s, on="station_id", how="left").with_columns(pl.col("state").fill_null("UNKNOWN"))
    return (j.group_by("state").agg(pl.len().cast(pl.Int64).alias("n_obs"), pl.col("temp_c").mean().round(2).alias("mean_temp_c"))
             .sort("state"))

def _p_W03(d):
    v = p_local(p_valid(d), d).filter(pl.col("ld").dt.year() == 2023)
    daily = v.group_by("station_id", "ld").agg(pl.col("temp_c").max().alias("mx"))
    return (daily.filter(pl.col("mx") >= 30.0).group_by("station_id").agg(pl.len().cast(pl.Int64).alias("n_hot_days")).sort("station_id"))

def _p_W04(d):
    v = p_local(p_valid(d), d)
    k = pl_load(d, "sensor_offsets")
    j = v.with_row_index("_r").join(k, on="station_id", how="inner").filter(
        (pl.col("valid_from") <= pl.col("ld")) & (pl.col("valid_to").is_null() | (pl.col("ld") < pl.col("valid_to"))))
    return (j.with_columns(pl.col("ld").dt.strftime("%Y-%m").alias("month"), (pl.col("temp_c") + pl.col("offset_c")).alias("_c"))
             .group_by("station_id", "month").agg(pl.col("_c").mean().round(2).alias("mean_cal_c")).sort("station_id", "month"))

def _p_W05(d):
    a = p_local(p_ob(d), d).filter((pl.col("ld") >= dt.date(2023, 3, 1)) & (pl.col("ld") <= dt.date(2023, 3, 31)))
    g = a.group_by("station_id", "ld").agg((pl.col("temp_c") != MISSING).sum().cast(pl.Int64).alias("n_valid"))
    return (g.filter(pl.col("n_valid") < 24).with_columns(pl.col("ld").dt.strftime("%Y-%m-%d").alias("local_date"))
             .select("station_id", "local_date", "n_valid").sort("station_id", "local_date"))

def _p_W06(d):
    s = pl_load(d, "stations").select("station_id", "state")
    j = p_valid(d).join(s, on="station_id", how="left").with_columns(pl.col("state").fill_null("UNKNOWN"))
    return j.group_by("state").agg((pl.col("temp_c") < 0).sum().cast(pl.Int64).alias("n_frost")).sort("state")

TEMPLATES: dict[str, Template] = {}

def _add(t: Template):
    TEMPLATES[t.tid] = t

_add(Template(
    "W01", ["stations", "observations"], ["H1_dup", "H3_null", "H4_tz", "H5_unit", "H6_zero"],
    "For each station and local date in July 2023, compute the highest and lowest temperature over the valid observations. Output one "
    "row per (station_id, local_date) that has at least one valid observation. local_date is YYYY-MM-DD; tmax_c and tmin_c are rounded "
    "to 1 decimal.",
    ["station_id", "local_date", "tmax_c", "tmin_c"], ["station_id", "local_date"], {"tmax_c": 0.051, "tmin_c": 0.051},
    cte("ob", "v", "vl") + " SELECT station_id, strftime(ld, '%Y-%m-%d') AS local_date, round(max(temp_c), 1) AS tmax_c, "
    "round(min(temp_c), 1) AS tmin_c FROM vl WHERE ld BETWEEN DATE '2023-07-01' AND DATE '2023-07-31' GROUP BY 1, 2 ORDER BY 1, 2",
    _p_W01))
_add(Template(
    "W02", ["stations", "observations"], ["H1_dup", "H2_orphan", "H3_null", "H5_unit"],
    "For each state, count the valid observations and compute their mean temperature. Output one row per state that has at least one "
    "valid observation. mean_temp_c is rounded to 2 decimals.",
    ["state", "n_obs", "mean_temp_c"], ["state"], {"n_obs": 0, "mean_temp_c": 0.011},
    cte("ob", "v") + " SELECT coalesce(s.state, 'UNKNOWN') AS state, count(*) AS n_obs, round(avg(v.temp_c), 2) AS mean_temp_c "
    "FROM v LEFT JOIN stations s USING (station_id) GROUP BY 1 ORDER BY 1",
    _p_W02))
_add(Template(
    "W03", ["stations", "observations"], ["H1_dup", "H3_null", "H4_tz", "H5_unit", "H6_zero"],
    "A hot day of a station is a local date in 2023 on which its highest valid temperature is at least 30.0 degrees Celsius. Count the "
    "hot days of each station. Output one row per station that has at least one hot day.",
    ["station_id", "n_hot_days"], ["station_id"], {"n_hot_days": 0},
    cte("ob", "v", "vl") + " SELECT station_id, count(*) AS n_hot_days FROM (SELECT station_id, ld, max(temp_c) AS mx FROM vl "
    "WHERE year(ld) = 2023 GROUP BY 1, 2) WHERE mx >= 30.0 GROUP BY 1 ORDER BY 1",
    _p_W03))
_add(Template(
    "W04", ["stations", "observations", "sensor_offsets"], ["H1_dup", "H3_null", "H4_tz", "H5_unit", "H6_zero", "H7_scd"],
    "Compute the mean calibrated temperature of each station per local month, over its valid observations. Output one row per "
    "(station_id, month) that has at least one valid observation. month is YYYY-MM; mean_cal_c is rounded to 2 decimals.",
    ["station_id", "month", "mean_cal_c"], ["station_id", "month"], {"mean_cal_c": 0.011},
    cte("ob", "v", "vl") + " SELECT vl.station_id, strftime(vl.ld, '%Y-%m') AS month, round(avg(vl.temp_c + k.offset_c), 2) AS mean_cal_c "
    "FROM vl JOIN sensor_offsets k ON k.station_id = vl.station_id AND k.valid_from <= vl.ld AND (k.valid_to IS NULL OR vl.ld < k.valid_to) "
    "GROUP BY 1, 2 ORDER BY 1, 2",
    _p_W04))
_add(Template(
    "W05", ["stations", "observations"], ["H1_dup", "H3_null", "H4_tz", "H6_zero"],
    "Data-completeness check for March 2023: for each station and local date in March 2023 that has at least one observation row, "
    "count the valid observations. Output the (station_id, local_date) pairs with fewer than 24 valid observations, with that count. "
    "local_date is YYYY-MM-DD.",
    ["station_id", "local_date", "n_valid"], ["station_id", "local_date"], {"n_valid": 0},
    cte("ob", "allv") + " SELECT station_id, strftime(ld, '%Y-%m-%d') AS local_date, count(*) FILTER (WHERE ok) AS n_valid FROM allv "
    "WHERE ld BETWEEN DATE '2023-03-01' AND DATE '2023-03-31' GROUP BY 1, 2 HAVING count(*) FILTER (WHERE ok) < 24 ORDER BY 1, 2",
    _p_W05))
_add(Template(
    "W06", ["stations", "observations"], ["H1_dup", "H2_orphan", "H5_unit"],
    "For each state, count the valid observations with a temperature below 0 degrees Celsius. Output one row per state that has at "
    "least one valid observation (n_frost can be 0).",
    ["state", "n_frost"], ["state"], {"n_frost": 0},
    cte("ob", "v") + " SELECT coalesce(s.state, 'UNKNOWN') AS state, count(*) FILTER (WHERE v.temp_c < 0) AS n_frost "
    "FROM v LEFT JOIN stations s USING (station_id) GROUP BY 1 ORDER BY 1",
    _p_W06))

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
