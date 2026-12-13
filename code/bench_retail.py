# Retail domain: data generator (from TPC-H via DuckDB), situations, templates and reference programs.
# Parameters are set at the top of the file; paths are relative to the repository root.
"""零售领域题目库：基础表、七类隐患注入、样本抽取、8 个模板（DuckDB SQL + polars 两份独立标准答案）。
被 gen_tasks.py / eval_solution.py 调用；本文件不单独跑。判法见 判法_先写.md。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

TZ = "America/New_York"
UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"
HAZARDS = ["H1_dup", "H2_orphan", "H3_null", "H4_tz", "H5_unit", "H6_zero", "H7_scd"]

def make_base(sf: float, seed: int) -> dict[str, pl.DataFrame]:
    con = duckdb.connect()
    con.sql("INSTALL tpch; LOAD tpch;")
    con.sql(f"CALL dbgen(sf={sf})")
    cust = con.sql(
        "select c_custkey::BIGINT as customer_id, c_name as name, c_mktsegment as segment, n_name as nation "
        "from customer join nation on c_nationkey = n_nationkey order by c_custkey").pl()
    ords = con.sql(
        "select o_orderkey::BIGINT as order_id, o_custkey::BIGINT as customer_id, o_orderdate as d "
        "from orders order by o_orderkey").pl()
    li = con.sql(
        "select l_orderkey::BIGINT as order_id, l_linenumber::INTEGER as line_no, l_partkey::BIGINT as part_id, "
        "l_quantity::INTEGER as quantity, round(l_extendedprice / l_quantity, 2)::DOUBLE as unit_price, "
        "l_discount::DOUBLE as discount from lineitem order by l_orderkey, l_linenumber").pl()
    part = con.sql(
        "select p_partkey::BIGINT as part_id, p_name as name, split_part(p_type, ' ', 1) as category "
        "from part order by p_partkey").pl()
    con.close()
    rng = np.random.default_rng(seed)

    n = len(cust)
    upd = dt.datetime(2018, 1, 1, tzinfo=dt.timezone.utc)
    customers = cust.with_columns(
        pl.Series("postal_code", [f"{x:05d}" for x in rng.integers(10000, 100000, n)]),
        pl.Series("updated_at", [upd + dt.timedelta(seconds=int(s)) for s in rng.integers(0, 365 * 86400, n)]),
    )

    secs = rng.integers(13 * 3600, 22 * 3600, len(ords))
    ords = ords.with_columns(pl.col("d").dt.offset_by("27y").alias("d"))
    order_ts = [dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=int(s))
                for d, s in zip(ords["d"].to_list(), secs)]
    orders = ords.drop("d").with_columns(pl.Series("order_ts", order_ts))
    order_lines = li.with_columns(pl.lit("USD").alias("price_unit")).select(
        "order_id", "line_no", "part_id", "quantity", "unit_price", "price_unit", "discount")
    products = part.select("part_id", "name").with_columns(
        pl.Series("weight", np.round(rng.uniform(0.1, 25.0, len(part)), 3)),
        pl.lit("kg").alias("weight_unit"))
    cats = part.select("part_id", "category").with_columns(
        pl.lit(dt.date(2000, 1, 1)).alias("valid_from"), pl.lit(None, dtype=pl.Date).alias("valid_to"))
    t = {"customers": customers, "orders": orders, "order_lines": order_lines,
         "products": products, "product_categories": cats}
    return {k: v.with_columns(pl.lit(False).alias("_haz")) for k, v in t.items()}

def _pick(rng, n, rate):
    k = max(1, int(round(rate * n)))
    return np.sort(rng.choice(n, size=k, replace=False))

def _set_rows(df: pl.DataFrame, idx: np.ndarray, **cols) -> pl.DataFrame:
    mask = np.zeros(len(df), dtype=bool)
    mask[idx] = True
    m = pl.Series(mask)
    out = df
    for c, vals in cols.items():
        full = out[c].to_list()
        for j, i in enumerate(idx):
            full[i] = vals[j] if isinstance(vals, (list, np.ndarray)) else vals
        out = out.with_columns(pl.Series(c, full, dtype=out.schema[c] if vals is not None else out.schema[c]))
    return out.with_columns((pl.col("_haz") | m).alias("_haz"))

def inject(t: dict[str, pl.DataFrame], hazard: str, rate: float, seed: int) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    t = {k: v.clone() for k, v in t.items()}
    c, o, l, p, k = (t["customers"], t["orders"], t["order_lines"], t["products"], t["product_categories"])
    segs = sorted(set(c["segment"].to_list()))
    nats = sorted(set(c["nation"].to_list()))
    if hazard == "H1_dup":
        idx = _pick(rng, len(c), rate)
        old = c[idx]
        new_seg = [rng.choice([s for s in segs if s != x]) for x in old["segment"].to_list()]
        new_nat = [rng.choice([s for s in nats if s != x]) for x in old["nation"].to_list()]
        base = dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)
        new_upd = [base + dt.timedelta(seconds=int(s)) for s in rng.integers(0, 365 * 86400, len(idx))]
        add = old.with_columns(pl.Series("segment", new_seg), pl.Series("nation", new_nat),
                               pl.Series("updated_at", new_upd), pl.lit(True).alias("_haz"))
        c = _set_rows(c, idx)
        c = pl.concat([c, add])
    elif hazard == "H2_orphan":
        idx = _pick(rng, len(o), rate)
        mx = int(c["customer_id"].max())
        o = _set_rows(o, idx, customer_id=[mx + 1 + i for i in range(len(idx))])
        idx = _pick(rng, len(l), rate)
        mp = int(p["part_id"].max())
        l = _set_rows(l, idx, part_id=[mp + 1 + int(i % 500) for i in range(len(idx))])
    elif hazard == "H3_null":
        idx = _pick(rng, len(l), rate)
        l = _set_rows(l, idx, discount=[None] * len(idx))
        idx = _pick(rng, len(o), rate)
        o = _set_rows(o, idx, customer_id=[None] * len(idx))
    elif hazard == "H4_tz":
        idx = _pick(rng, len(o), rate)
        ts = o["order_ts"].to_list()
        new = [dt.datetime(ts[i].year, ts[i].month, ts[i].day, tzinfo=dt.timezone.utc)
               + dt.timedelta(seconds=int(rng.integers(0, 4 * 3600))) for i in idx]
        o = _set_rows(o, idx, order_ts=new)
    elif hazard == "H5_unit":
        idx = _pick(rng, len(l), rate)
        up = l["unit_price"].to_numpy()
        l = _set_rows(l, idx, unit_price=[float(round(up[i] * 100)) for i in idx],
                      price_unit=["USD_cents"] * len(idx))
        idx = _pick(rng, len(p), rate)
        w = p["weight"].to_numpy()
        p = _set_rows(p, idx, weight=[float(round(w[i] * 1000)) for i in idx], weight_unit=["g"] * len(idx))
    elif hazard == "H6_zero":
        idx = _pick(rng, len(c), rate)
        c = _set_rows(c, idx, postal_code=[f"{x:05d}" for x in rng.integers(501, 10000, len(idx))])
    elif hazard == "H7_scd":
        idx = _pick(rng, len(k), rate)
        cats = sorted(set(k["category"].to_list()))
        start = dt.date(2019, 6, 1).toordinal()
        days = rng.integers(0, dt.date(2025, 6, 1).toordinal() - start, len(idx))
        chg = [dt.date.fromordinal(start + int(d)) for d in days]
        old_rows = k[idx]
        new_cat = [rng.choice([x for x in cats if x != y]) for y in old_rows["category"].to_list()]
        k = _set_rows(k, idx, valid_to=chg)
        add = old_rows.with_columns(pl.Series("category", new_cat), pl.Series("valid_from", chg),
                                    pl.lit(None, dtype=pl.Date).alias("valid_to"), pl.lit(True).alias("_haz"))
        k = pl.concat([k, add])
        p = _set_rows(p, idx)
    elif hazard == "none":
        pass
    else:
        raise ValueError(hazard)

    perm = np.random.default_rng(12345).permutation(len(c))
    c = c[perm]
    return {"customers": c, "orders": o, "order_lines": l, "products": p, "product_categories": k}

def build_sample(t: dict[str, pl.DataFrame], frac: float, visible: bool, seed: int) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    c, o, l, p, k = (t["customers"], t["orders"], t["order_lines"], t["products"], t["product_categories"])
    haz_c = set(c.filter(pl.col("_haz"))["customer_id"].to_list())
    has_order = set(o["customer_id"].drop_nulls().to_list())
    clean_ids = sorted(set(c["customer_id"].to_list()) - haz_c & has_order)
    n = max(20, int(round(frac * len(clean_ids))))
    cust_ids = set(int(x) for x in rng.choice(clean_ids, size=n, replace=False))
    bad_parts = set(p.filter(pl.col("_haz"))["part_id"].to_list()) | set(k.filter(pl.col("_haz"))["part_id"].to_list())
    good_parts = set(p["part_id"].to_list()) - bad_parts
    ords = o.filter(pl.col("customer_id").is_in(list(cust_ids)) & ~pl.col("_haz"))
    order_ids = set(ords["order_id"].to_list())
    lines = l.filter(pl.col("order_id").is_in(list(order_ids)) & ~pl.col("_haz") & pl.col("part_id").is_in(list(good_parts)))
    line_keys = set(zip(lines["order_id"].to_list(), lines["line_no"].to_list()))

    if visible:
        hc = c.filter(pl.col("_haz"))
        if len(hc):
            pick = rng.choice(sorted(set(hc["customer_id"].to_list())), size=min(3, hc["customer_id"].n_unique()), replace=False)
            cust_ids |= set(int(x) for x in pick)
            po = o.filter(pl.col("customer_id").is_in([int(x) for x in pick]) & ~pl.col("_haz")).head(6)
            order_ids |= set(po["order_id"].to_list())
            pl_ = l.filter(pl.col("order_id").is_in(po["order_id"].to_list()))
            line_keys |= set(zip(pl_["order_id"].to_list(), pl_["line_no"].to_list()))
        ho = o.filter(pl.col("_haz"))
        if len(ho):
            po = ho.sample(n=min(3, len(ho)), seed=seed)
            order_ids |= set(po["order_id"].to_list())
            cust_ids |= set(int(x) for x in po["customer_id"].drop_nulls().to_list() if x in set(c["customer_id"].to_list()))
            pl_ = l.filter(pl.col("order_id").is_in(po["order_id"].to_list()))
            line_keys |= set(zip(pl_["order_id"].to_list(), pl_["line_no"].to_list()))
        hl = l.filter(pl.col("_haz"))
        if len(hl):
            pl_ = hl.sample(n=min(3, len(hl)), seed=seed)
            line_keys |= set(zip(pl_["order_id"].to_list(), pl_["line_no"].to_list()))
            po = o.filter(pl.col("order_id").is_in(pl_["order_id"].to_list()))
            order_ids |= set(po["order_id"].to_list())
            cust_ids |= set(int(x) for x in po["customer_id"].drop_nulls().to_list() if x in set(c["customer_id"].to_list()))
        hp = sorted(bad_parts)
        if hp:
            pick = [int(x) for x in rng.choice(hp, size=min(2, len(hp)), replace=False)]
            pl_ = l.filter(pl.col("part_id").is_in(pick)).head(8)
            line_keys |= set(zip(pl_["order_id"].to_list(), pl_["line_no"].to_list()))
            po = o.filter(pl.col("order_id").is_in(pl_["order_id"].to_list()))
            order_ids |= set(po["order_id"].to_list())
            cust_ids |= set(int(x) for x in po["customer_id"].drop_nulls().to_list() if x in set(c["customer_id"].to_list()))

    lk = pl.DataFrame({"order_id": [a for a, _ in line_keys], "line_no": [b for _, b in line_keys]},
                      schema={"order_id": pl.Int64, "line_no": pl.Int32})
    s_lines = l.join(lk, on=["order_id", "line_no"], how="semi")
    s_orders = o.filter(pl.col("order_id").is_in(list(order_ids)))
    s_cust = c.filter(pl.col("customer_id").is_in(list(cust_ids)))
    parts = s_lines["part_id"].unique().to_list()
    return {"customers": s_cust, "orders": s_orders, "order_lines": s_lines,
            "products": p.filter(pl.col("part_id").is_in(parts)),
            "product_categories": k.filter(pl.col("part_id").is_in(parts))}

def write_tables(t: dict[str, pl.DataFrame], names: list[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for nm in names:
        df = t[nm].drop("_haz")
        for col, dtype in df.schema.items():
            if isinstance(dtype, pl.Datetime):
                df = df.with_columns(pl.col(col).dt.strftime(UTC_FMT))
        df.write_csv(out / f"{nm}.csv")

DUCK_TYPES = {
    "customers": "{'customer_id':'BIGINT','name':'VARCHAR','segment':'VARCHAR','nation':'VARCHAR','postal_code':'VARCHAR','updated_at':'VARCHAR'}",
    "orders": "{'order_id':'BIGINT','customer_id':'BIGINT','order_ts':'VARCHAR'}",
    "order_lines": "{'order_id':'BIGINT','line_no':'INTEGER','part_id':'BIGINT','quantity':'INTEGER','unit_price':'DOUBLE','price_unit':'VARCHAR','discount':'DOUBLE'}",
    "products": "{'part_id':'BIGINT','name':'VARCHAR','weight':'DOUBLE','weight_unit':'VARCHAR'}",
    "product_categories": "{'part_id':'BIGINT','category':'VARCHAR','valid_from':'DATE','valid_to':'DATE'}",
}
PL_TYPES = {
    "customers": {"customer_id": pl.Int64, "name": pl.Utf8, "segment": pl.Utf8, "nation": pl.Utf8, "postal_code": pl.Utf8, "updated_at": pl.Utf8},
    "orders": {"order_id": pl.Int64, "customer_id": pl.Int64, "order_ts": pl.Utf8},
    "order_lines": {"order_id": pl.Int64, "line_no": pl.Int32, "part_id": pl.Int64, "quantity": pl.Int64, "unit_price": pl.Float64, "price_unit": pl.Utf8, "discount": pl.Float64},
    "products": {"part_id": pl.Int64, "name": pl.Utf8, "weight": pl.Float64, "weight_unit": pl.Utf8},
    "product_categories": {"part_id": pl.Int64, "category": pl.Utf8, "valid_from": pl.Date, "valid_to": pl.Date},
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
    "cur": "cur AS (SELECT * FROM customers QUALIFY row_number() OVER (PARTITION BY customer_id ORDER BY updated_at::TIMESTAMPTZ DESC) = 1)",
    "ord": f"ord AS (SELECT order_id, customer_id, (order_ts::TIMESTAMPTZ AT TIME ZONE '{TZ}')::DATE AS bdate FROM orders)",
    "ln": ("ln AS (SELECT *, quantity * (CASE WHEN price_unit = 'USD_cents' THEN unit_price / 100.0 ELSE unit_price END) "
           "* (1 - coalesce(discount, 0)) AS rev FROM order_lines)"),
}

def cte(*names: str) -> str:
    return "WITH " + ", ".join(CTES[n] for n in names)

def p_cur(d: Path) -> pl.DataFrame:
    c = pl_load(d, "customers").with_columns(pl.col("updated_at").str.to_datetime(UTC_FMT, time_zone="UTC").alias("_u"))
    return c.sort(["customer_id", "_u"], descending=[False, True]).unique("customer_id", keep="first", maintain_order=True).drop("_u")

def p_ord(d: Path) -> pl.DataFrame:
    o = pl_load(d, "orders")
    return o.with_columns(pl.col("order_ts").str.to_datetime(UTC_FMT, time_zone="UTC").dt.convert_time_zone(TZ).dt.date().alias("bdate")).drop("order_ts")

def p_ln(d: Path) -> pl.DataFrame:
    l = pl_load(d, "order_lines")
    price = pl.when(pl.col("price_unit") == "USD_cents").then(pl.col("unit_price") / 100.0).otherwise(pl.col("unit_price"))
    return l.with_columns((pl.col("quantity") * price * (1 - pl.col("discount").fill_null(0.0))).alias("rev"))

def p_cat_asof(lines_with_bdate: pl.DataFrame, d: Path) -> pl.DataFrame:
    k = pl_load(d, "product_categories")
    j = lines_with_bdate.with_row_index("_r").join(k, on="part_id", how="left")
    ok = (pl.col("valid_from") <= pl.col("bdate")) & (pl.col("valid_to").is_null() | (pl.col("bdate") < pl.col("valid_to")))
    hit = j.filter(ok).select("_r", "category")
    base = lines_with_bdate.with_row_index("_r")
    return base.join(hit, on="_r", how="left").with_columns(pl.col("category").fill_null("UNKNOWN")).drop("_r")

DICT = {
    "customers": (
        "`customers.csv`: customer_id (integer), name, segment, nation, postal_code, updated_at (UTC timestamp, ISO-8601).\n"
        "  - A customer_id can appear in several rows when the customer record was updated. The row with the latest "
        "updated_at is the customer's current record; use the current record for all customer attributes.\n"
        "  - postal_code is a 5-character code and may start with 0; keep it as text."),
    "orders": (
        "`orders.csv`: order_id (integer), customer_id (integer; empty for guest checkout), order_ts (UTC timestamp, ISO-8601, e.g. 2024-03-05T14:22:10Z).\n"
        "  - The business date of an order is its calendar date in the America/New_York time zone.\n"
        "  - Orders whose customer_id is empty or does not match any customer are reported under segment 'UNKNOWN' and nation 'UNKNOWN'."),
    "order_lines": (
        "`order_lines.csv`: order_id, line_no, part_id, quantity (integer), unit_price, price_unit ('USD' or 'USD_cents'), discount (fraction between 0 and 1).\n"
        "  - unit_price is in US dollars when price_unit is 'USD' and in US cents when price_unit is 'USD_cents'.\n"
        "  - An empty discount means no discount (0).\n"
        "  - Line revenue = quantity x unit price in US dollars x (1 - discount)."),
    "products": (
        "`products.csv`: part_id, name, weight, weight_unit ('kg' or 'g'). weight is per unit, in the unit given by weight_unit."),
    "product_categories": (
        "`product_categories.csv`: part_id, category, valid_from (date), valid_to (date; empty = still valid).\n"
        "  - A product's category can change over time. For an order line, use the category whose interval contains the order's "
        "business date: valid_from <= business date < valid_to (or valid_to empty).\n"
        "  - Order lines whose part_id has no category are reported under category 'UNKNOWN'."),
}

@dataclass
class Template:
    tid: str
    tables: list[str]
    hazards: list[str]
    task: str
    columns: list[str]
    keys: list[str]
    tol: dict[str, float]
    sql: str
    polars: object = field(repr=False)

def _r(x, n):
    return pl.col(x).round(n)

def _p_R01(d):
    j = p_ln(d).join(p_ord(d), on="order_id").join(p_cur(d).select("customer_id", "segment"), on="customer_id", how="left")
    return (j.with_columns(pl.col("segment").fill_null("UNKNOWN"), pl.col("bdate").dt.strftime("%Y-%m").alias("month"))
             .group_by("month", "segment").agg(pl.col("rev").sum().round(2).alias("revenue")).sort("month", "segment"))

def _p_R02(d):
    j = p_cat_asof(p_ln(d).join(p_ord(d), on="order_id"), d)
    return (j.with_columns(pl.col("bdate").dt.year().cast(pl.Utf8).alias("year"))
             .group_by("year", "category").agg(pl.col("rev").sum().round(2).alias("revenue")).sort("year", "category"))

def _p_R03(d):
    o = p_ord(d).filter(pl.col("bdate").dt.year() == 2024)
    return (o.with_columns(pl.col("bdate").dt.strftime("%Y-%m-%d").alias("business_date"))
             .group_by("business_date").agg(pl.len().cast(pl.Int64).alias("n_orders")).sort("business_date"))

def _p_R04(d):
    l = pl_load(d, "order_lines").with_columns(pl.col("discount").fill_null(0.0))
    j = l.join(p_ord(d), on="order_id").join(p_cur(d).select("customer_id", "segment"), on="customer_id", how="left")
    return (j.with_columns(pl.col("segment").fill_null("UNKNOWN")).group_by("segment")
             .agg(pl.len().cast(pl.Int64).alias("n_lines"), pl.col("discount").mean().round(4).alias("avg_discount")).sort("segment"))

def _p_R05(d):
    c = p_cur(d)
    return (c.with_columns(pl.col("postal_code").str.slice(0, 3).alias("prefix")).group_by("prefix")
             .agg(pl.len().cast(pl.Int64).alias("n_customers")).sort("prefix"))

def _p_R06(d):
    p = pl_load(d, "products").with_columns(
        pl.when(pl.col("weight_unit") == "g").then(pl.col("weight") / 1000.0).otherwise(pl.col("weight")).alias("wkg"))
    j = (pl_load(d, "order_lines").join(p.select("part_id", "wkg"), on="part_id")
         .join(p_ord(d).filter(pl.col("bdate").dt.year() == 2024), on="order_id")
         .join(p_cur(d).select("customer_id", "nation"), on="customer_id", how="left"))
    return (j.with_columns(pl.col("nation").fill_null("UNKNOWN"), (pl.col("quantity") * pl.col("wkg")).alias("w"))
             .group_by("nation").agg(pl.col("w").sum().round(3).alias("weight_kg")).sort("nation"))

def _p_R07(d):
    q4 = p_ord(d).filter((pl.col("bdate") >= dt.date(2024, 10, 1)) & (pl.col("bdate") <= dt.date(2024, 12, 31)))
    buyers = q4["customer_id"].drop_nulls().unique()
    return p_cur(d).filter(~pl.col("customer_id").is_in(buyers.to_list())).select("customer_id").sort("customer_id")

def _p_R08(d):
    j = p_cat_asof(p_ln(d).join(p_ord(d).filter(pl.col("bdate").dt.year() == 2024), on="order_id"), d)
    g = j.group_by("category", "part_id").agg(pl.col("rev").sum().round(2).alias("revenue"))
    g = g.sort(["category", "revenue", "part_id"], descending=[False, True, False])
    g = g.with_columns(pl.int_range(1, pl.len() + 1).over("category").cast(pl.Int64).alias("rank"))
    return g.filter(pl.col("rank") <= 3).select("category", "rank", "part_id", "revenue").sort("category", "rank")

TEMPLATES: dict[str, Template] = {}

def _add(t: Template):
    TEMPLATES[t.tid] = t

_add(Template(
    "R01", ["customers", "orders", "order_lines"], ["H1_dup", "H2_orphan", "H3_null", "H4_tz", "H5_unit"],
    "Compute monthly revenue by customer segment. Output one row per (month, segment) that has at least one order line. "
    "month is the business month as YYYY-MM. revenue is the sum of line revenue, rounded to 2 decimals.",
    ["month", "segment", "revenue"], ["month", "segment"], {"revenue": 0.02},
    cte("cur", "ord", "ln") + " SELECT strftime(o.bdate, '%Y-%m') AS month, coalesce(c.segment, 'UNKNOWN') AS segment, round(sum(l.rev), 2) AS revenue "
    "FROM ln l JOIN ord o USING (order_id) LEFT JOIN cur c ON c.customer_id = o.customer_id GROUP BY ALL ORDER BY 1, 2",
    _p_R01))
_add(Template(
    "R02", ["orders", "order_lines", "product_categories"], ["H2_orphan", "H3_null", "H5_unit", "H7_scd"],
    "Compute yearly revenue by product category. Output one row per (year, category) that has at least one order line. "
    "year is the business year as YYYY. revenue is the sum of line revenue, rounded to 2 decimals.",
    ["year", "category", "revenue"], ["year", "category"], {"revenue": 0.02},
    cte("ord", "ln") + " SELECT strftime(o.bdate, '%Y') AS year, coalesce(k.category, 'UNKNOWN') AS category, round(sum(l.rev), 2) AS revenue "
    "FROM ln l JOIN ord o USING (order_id) LEFT JOIN product_categories k ON k.part_id = l.part_id "
    "AND k.valid_from <= o.bdate AND (k.valid_to IS NULL OR o.bdate < k.valid_to) GROUP BY ALL ORDER BY 1, 2",
    _p_R02))
_add(Template(
    "R03", ["orders"], ["H4_tz"],
    "Count orders per business date for business dates in 2024 (including guest orders). Output one row per business date that has at least one order. "
    "business_date is YYYY-MM-DD.",
    ["business_date", "n_orders"], ["business_date"], {"n_orders": 0},
    cte("ord") + " SELECT strftime(bdate, '%Y-%m-%d') AS business_date, count(*) AS n_orders FROM ord WHERE year(bdate) = 2024 GROUP BY 1 ORDER BY 1",
    _p_R03))
_add(Template(
    "R04", ["customers", "orders", "order_lines"], ["H1_dup", "H3_null"],
    "For each customer segment, count the order lines and compute the average line discount over those lines. "
    "Output one row per segment that has at least one order line. avg_discount is rounded to 4 decimals.",
    ["segment", "n_lines", "avg_discount"], ["segment"], {"n_lines": 0, "avg_discount": 0.00015},
    cte("cur", "ord") + " SELECT coalesce(c.segment, 'UNKNOWN') AS segment, count(*) AS n_lines, round(avg(coalesce(l.discount, 0)), 4) AS avg_discount "
    "FROM order_lines l JOIN ord o USING (order_id) LEFT JOIN cur c ON c.customer_id = o.customer_id GROUP BY 1 ORDER BY 1",
    _p_R04))
_add(Template(
    "R05", ["customers"], ["H1_dup", "H6_zero"],
    "Count customers per postal-code prefix (the first 3 characters of postal_code). Each customer counts once. "
    "Output one row per prefix that has at least one customer.",
    ["prefix", "n_customers"], ["prefix"], {"n_customers": 0},
    cte("cur") + " SELECT substr(postal_code, 1, 3) AS prefix, count(*) AS n_customers FROM cur GROUP BY 1 ORDER BY 1",
    _p_R05))
_add(Template(
    "R06", ["customers", "orders", "order_lines", "products"], ["H1_dup", "H2_orphan", "H5_unit"],
    "Compute the total shipped weight in kilograms per customer nation, for orders with a business date in 2024. "
    "Shipped weight of a line = quantity x product weight in kg. Lines whose part_id is not in products are left out. "
    "Output one row per nation that has at least one such line. weight_kg is rounded to 3 decimals.",
    ["nation", "weight_kg"], ["nation"], {"weight_kg": 0.002},
    cte("cur", "ord") + " SELECT coalesce(c.nation, 'UNKNOWN') AS nation, "
    "round(sum(l.quantity * CASE WHEN p.weight_unit = 'g' THEN p.weight / 1000.0 ELSE p.weight END), 3) AS weight_kg "
    "FROM order_lines l JOIN products p USING (part_id) JOIN ord o USING (order_id) LEFT JOIN cur c ON c.customer_id = o.customer_id "
    "WHERE year(o.bdate) = 2024 GROUP BY 1 ORDER BY 1",
    _p_R06))
_add(Template(
    "R07", ["customers", "orders"], ["H1_dup", "H3_null", "H4_tz"],
    "List the customers who placed no order with a business date in the fourth quarter of 2024 (2024-10-01 to 2024-12-31). "
    "Guest orders are ignored. Output one row per such customer, sorted by customer_id.",
    ["customer_id"], ["customer_id"], {},
    cte("cur", "ord") + " SELECT c.customer_id FROM cur c WHERE NOT EXISTS (SELECT 1 FROM ord o WHERE o.customer_id = c.customer_id "
    "AND o.bdate BETWEEN DATE '2024-10-01' AND DATE '2024-12-31') ORDER BY 1",
    _p_R07))
_add(Template(
    "R08", ["orders", "order_lines", "product_categories"], ["H2_orphan", "H3_null", "H5_unit", "H7_scd"],
    "For orders with a business date in 2024, find the top 3 products by revenue in each product category. "
    "A product's revenue in a category is the sum of revenue of its lines that fall in that category; revenue is rounded to 2 decimals before ranking; "
    "ties are broken by the smaller part_id. Output columns category, rank (1-3), part_id, revenue; one row per (category, rank).",
    ["category", "rank", "part_id", "revenue"], ["category", "rank", "part_id"], {"revenue": 0.02},
    cte("ord", "ln") + ", g AS (SELECT coalesce(k.category, 'UNKNOWN') AS category, l.part_id, round(sum(l.rev), 2) AS revenue "
    "FROM ln l JOIN ord o USING (order_id) LEFT JOIN product_categories k ON k.part_id = l.part_id "
    "AND k.valid_from <= o.bdate AND (k.valid_to IS NULL OR o.bdate < k.valid_to) WHERE year(o.bdate) = 2024 GROUP BY ALL) "
    "SELECT category, rank, part_id, revenue FROM (SELECT *, row_number() OVER (PARTITION BY category ORDER BY revenue DESC, part_id) AS rank FROM g) "
    "WHERE rank <= 3 ORDER BY 1, 2",
    _p_R08))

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

def compare(out: pl.DataFrame, ref: pl.DataFrame, t: Template) -> dict:
    """两表按 keys 对齐比较。返回 {'ok', 'n_ref', 'n_out', 'n_bad_keys', 'n_bad_vals', 'bad_frac', 'rel_err'}。"""
    if list(out.columns) != t.columns:
        return {"ok": False, "schema": False, "columns": list(out.columns)}
    a = out.with_columns([pl.col(k).cast(pl.Utf8).str.strip_chars() for k in t.keys])
    b = ref.with_columns([pl.col(k).cast(pl.Utf8).str.strip_chars() for k in t.keys])
    for v in t.tol:
        a = a.with_columns(pl.col(v).cast(pl.Float64, strict=False))
        b = b.with_columns(pl.col(v).cast(pl.Float64))
    dup_a = a.height - a.select(t.keys).unique().height
    j = b.join(a, on=t.keys, how="full", suffix="_out", coalesce=True)
    miss = j.filter(pl.any_horizontal([pl.col(f"{v}_out").is_null() for v in t.tol]) if t.tol else pl.lit(False))
    n_keys_ref, n_keys_out = b.height, a.height
    keyset_a = set(map(tuple, a.select(t.keys).rows()))
    keyset_b = set(map(tuple, b.select(t.keys).rows()))
    bad_keys = len(keyset_a ^ keyset_b)
    bad_vals = 0
    rel = 0.0
    for v, tol in t.tol.items():
        both = j.filter(pl.col(v).is_not_null() & pl.col(f"{v}_out").is_not_null())
        bad_vals += both.filter((pl.col(v) - pl.col(f"{v}_out")).abs() > tol + 1e-9).height
        sa = float(a[v].fill_null(0).sum())
        sb = float(b[v].sum())
        rel = max(rel, abs(sa - sb) / max(abs(sb), 1e-9))
    union = max(len(keyset_a | keyset_b), 1)
    ok = bad_keys == 0 and bad_vals == 0 and dup_a == 0
    return {"ok": ok, "schema": True, "n_ref": n_keys_ref, "n_out": n_keys_out, "n_bad_keys": bad_keys,
            "n_bad_vals": bad_vals, "dup_keys_out": dup_a, "bad_frac": round((bad_keys + bad_vals) / union, 6),
            "rel_err": round(rel, 8)}
