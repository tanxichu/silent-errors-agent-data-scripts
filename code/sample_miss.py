# How often common sampling schemes miss situations in the public source files (Table 5).
# Parameters are set at the top of the file; paths are relative to the repository root.
RAW_F = "data/raw/nycflights13/nycflights13-0.0.3/nycflights13/data"
RAW_W = "data/raw/noaa_isd"
OUT = "data/runs/sample_miss.json"
SIZES = [100, 1000]

import glob, json, math, os, sys
import polars as pl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_weather import TZ_OF

rd = lambda f: pl.read_csv(f, infer_schema=False, null_values=["NA", ""])

def miss_random(N, K, n):
    """随机不放回取 n 行，K 行受影响，一行都没取到的概率。"""
    return math.exp(sum(math.log((N - K - i) / (N - i)) for i in range(n))) if N - K >= n else 0.0

def report(df, conds, day):
    out = []
    for name, e in conds:
        f = df.with_columns(e.fill_null(False).alias("x"))
        k = int(f["x"].sum())
        d = f.group_by(day).agg(pl.col("x").any().alias("a"))
        out.append({"cond": name, "n": k, "of": f.height, "rate": k / f.height,
                    "head": {n: int(not f["x"].head(n).any()) for n in SIZES + [10000]},
                    "day": float((~d["a"]).mean()), "random": {n: miss_random(f.height, k, n) for n in SIZES}})
        print(name, out[-1])
    return out

fl = rd(f"{RAW_F}/flights.csv")
planes, airports = rd(f"{RAW_F}/planes.csv"), rd(f"{RAW_F}/airports.csv")
ts = pl.col("year") + "-" + pl.col("month").str.zfill(2) + "-" + pl.col("day").str.zfill(2)
fl = fl.with_columns(ts.alias("day"), pl.col("time_hour").str.slice(0, 10).alias("utc_day"))
F = report(fl, [
    ("aircraft number has no row in the aircraft table", pl.col("tailnum").is_not_null() & ~pl.col("tailnum").is_in(planes["tailnum"].to_list())),
    ("destination has no row in the airport table", ~pl.col("dest").is_in(airports["faa"].to_list())),
    ("flight cancelled, delay empty", pl.col("dep_delay").is_null()),
    ("aircraft number empty", pl.col("tailnum").is_null()),
    ("UTC date differs from the local date", pl.col("utc_day") != pl.col("day")),
], "day")

meta = pl.read_csv(f"{RAW_W}/stations_pick.csv", infer_schema=False)
obs = []
for r in meta.iter_rows(named=True):
    o = pl.read_csv(f"{RAW_W}/2023/{r['USAF'] + r['WBAN']}.csv", infer_schema=False, columns=["DATE", "REPORT_TYPE", "TMP"])
    o = o.filter(pl.col("REPORT_TYPE").str.strip_chars() == "FM-15")
    t = o["DATE"].str.to_datetime("%Y-%m-%dT%H:%M:%S", time_zone="UTC")
    obs.append(o.select("TMP").with_columns(t.dt.date().alias("utc_day"), t.dt.convert_time_zone(TZ_OF[r["ICAO"]]).dt.date().alias("day"),
                                            t.dt.truncate("1h").alias("h"), pl.lit(r["WBAN"]).alias("wban")))
ob = pl.concat(obs).sort("utc_day", "wban", maintain_order=True)
ob = ob.with_columns(pl.struct("wban", "h").is_duplicated().alias("dup"))
W = report(ob, [
    ("temperature missing, coded +9999", pl.col("TMP").str.slice(0, 5).is_in(["+9999", "-9999"])),
    ("more than one routine report in the hour", pl.col("dup")),
    ("station number starts with 0", pl.col("wban").str.starts_with("0")),
    ("UTC date differs from the local date", pl.col("utc_day") != pl.col("day")),
], "utc_day")
json.dump({"flights": F, "weather": W}, open(OUT, "w"), indent=1)
