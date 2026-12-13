# The coverage-gap detector and the baselines (output checks, input validation, agreement).
# Parameters are set at the top of the file; paths are relative to the repository root.
RUNS_DIR = "data/runs/e1_d23_v0"
TASKS_ROOTS = ["data/flights_v0",
               "data/weather_v0"]
OUT_DIR = "data/runs/e2_d23_v0"
CLASSES = ("correct", "silent_wrong", "visible_wrong")
LIMIT = None
WORKERS = 2
TIMEOUT = 1800
N_BOOT = 1000
FPR_MAX = 0.10
SEED = 0

import glob, json, os, re, subprocess, sys, tempfile, random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import polars as pl
import bench as B
import sandbox as S

TRACER = os.path.join(HERE, "e2_trace.py")
DYN_RULES = ("fanout_persist", "join_dropped", "null_key_dropped", "nan_in_aggregate", "leading_zero_lost")
STATIC_RULES = ("unseen_category", "tz_boundary")
TZ_TOKENS = ("tz_convert", "zoneinfo", "pytz", "convert_time_zone", "at time zone", "america/", "timezone(", "tz=")

def task_dir_of(task: str) -> Path:
    for root in TASKS_ROOTS:
        if (Path(root) / "tasks" / task).exists():
            return Path(root) / "tasks" / task
    raise FileNotFoundError(task)

def execute(sol, data_dir, tables, traced, rid=True):
    """返回 {'rc', 'log', 'out': polars 表或 None, 'trace': dict 或 None}。"""
    with tempfile.TemporaryDirectory() as td:
        ro = {str(Path(sol).resolve()): "/code/solution.py"}
        for nm in tables:
            ro[str((Path(data_dir) / f"{nm}.csv").resolve())] = f"/data/{nm}.csv"
        env = {"DATA_DIR": "/data", "OUT_PATH": "/work/out.csv"}
        cmd = ["python", "/code/solution.py"]
        if traced:
            ro[TRACER] = "/code/_e2_trace.py"
            env |= {"TRACE_PATH": "/work/trace.json", "TRACE_RID": "1" if rid else "0"}
            cmd = ["python", "/code/_e2_trace.py"]
        try:
            p = S.run(cmd, timeout=TIMEOUT, rw={td: "/work"}, ro=ro, env=env)
            rc, log = p.returncode, p.stdout
        except subprocess.TimeoutExpired:
            rc, log = -9, "timeout"
        out = None
        op = Path(td) / "out.csv"
        if rc == 0 and op.exists():
            try:
                out = pl.read_csv(op, infer_schema=False)
            except Exception:
                out = None
        tr = None
        tp = Path(td) / "trace.json"
        if traced and tp.exists():
            try:
                tr = json.loads(tp.read_text())
            except Exception:
                tr = None
        return {"rc": rc, "log": log[-400:], "out": out, "trace": tr}

def same_output(a, b, tmpl):
    if a is None or b is None:
        return False
    if list(a.columns) != list(b.columns):
        return False
    try:
        return bool(B.compare(a, b, tmpl)["ok"])
    except Exception:
        return False

_TABLE_CACHE = {}

def table_str(path):
    path = str(Path(path).resolve())
    if path not in _TABLE_CACHE:
        _TABLE_CACHE[path] = pl.read_csv(path, infer_schema=False)
    return _TABLE_CACHE[path]

def is_utc_ts(s: pl.Series):
    v = [x for x in s.head(50).to_list() if x]
    return bool(v) and all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|\+00:00)", x) for x in v)

def tz_diff_rows(s: pl.Series, tz: ZoneInfo):
    n = 0
    for x in s.to_list():
        if not x:
            continue
        d = datetime.fromisoformat(x.replace("Z", "+00:00")).astimezone(timezone.utc)
        n += d.date() != d.astimezone(tz).date()
    return n

def static_events(task_dir, tables, src, instruction):
    ev = {}
    low = src.lower()
    m = re.search(r"\b([A-Z][a-z]+/[A-Za-z_]+)\b", instruction)
    tz = ZoneInfo(m.group(1)) if m else None
    for nm in tables:
        full = table_str(Path(task_dir) / "hidden/full" / f"{nm}.csv")
        samp = table_str(Path(task_dir) / "agent/sample" / f"{nm}.csv")
        for c in full.columns:
            vals = full[c].drop_nulls()
            if vals.n_unique() <= 20 and c in samp.columns:
                seen = set(samp[c].drop_nulls().to_list())
                n = int((~vals.is_in(list(seen))).sum())
                if n and c not in src:
                    r = n / full.height
                    if r > ev.get("unseen_category", {}).get("rate", 0):
                        ev["unseen_category"] = {"n": n, "of": full.height, "rate": r, "table": nm, "col": c}
            if tz and is_utc_ts(full[c]) and not any(t in low for t in TZ_TOKENS):
                rf = tz_diff_rows(full[c], tz) / max(full.height, 1)
                ns = tz_diff_rows(samp[c], tz) if c in samp.columns else 0
                if ns == 0 and rf > ev.get("tz_boundary", {}).get("rate", 0):
                    ev["tz_boundary"] = {"rate": rf, "table": nm, "col": c}
    return ev

def process(item):
    model, run_dir, res = item
    od = Path(OUT_DIR) / model / Path(run_dir).name
    if (od / "e2.json").exists():
        return json.loads((od / "e2.json").read_text())
    od.mkdir(parents=True, exist_ok=True)
    tmpl = B.TEMPLATES[res["template"]]
    task_dir = task_dir_of(res["task"])
    sol = Path(run_dir) / "solution.py"
    src = sol.read_text(errors="replace")
    full_dir, samp_dir = task_dir / "hidden/full", task_dir / "agent/sample"

    plain = execute(sol, full_dir, tmpl.tables, traced=False)
    if plain["out"] is not None:
        plain["out"].write_csv(od / "out_full.csv")
    tr = execute(sol, full_dir, tmpl.tables, traced=True, rid=True)
    mode = "rid"
    if tr["rc"] != 0 or not same_output(tr["out"], plain["out"], tmpl):
        tr = execute(sol, full_dir, tmpl.tables, traced=True, rid=False)
        mode = "norid" if (tr["rc"] == 0 and same_output(tr["out"], plain["out"], tmpl)) else "altered"
    ts = execute(sol, samp_dir, tmpl.tables, traced=True, rid=(mode == "rid"))
    ft, st_ = (tr["trace"] or {}), (ts["trace"] or {})
    fev, sev = ft.get("events", {}), st_.get("events", {})
    dyn = {}
    for r in DYN_RULES:
        if fev.get(r, {}).get("rate", 0.0) > 0 and not sev.get(r):
            dyn[r] = {"rate": fev[r]["rate"], "full": fev.get(r)}
    stat = static_events(task_dir, tmpl.tables, src, (task_dir / "agent/instruction.md").read_text())
    rules = dyn | stat
    rec = {"model": model, "run": Path(run_dir).name, "task": res["task"], "template": res["template"],
           "hazard": res["hazard"], "visible": res["visible"], "class": res["class"],
           "trace_mode": mode, "pandas_used": ft.get("pandas_calls", 0) > 0,
           "tracer_errors": (ft.get("tracer_errors") or [])[:3],
           "rules": rules, "flag": bool(rules), "score": sum(v["rate"] for v in rules.values()),
           "has_full_output": plain["out"] is not None}
    (od / "e2.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str))
    return rec

def b1_output_checks(out, tmpl):
    if out is None:
        return None
    s = 0
    s += out.height == 0
    s += int(sum(out[c].null_count() for c in out.columns) > 0
             or any((out[c].str.strip_chars() == "").sum() for c in out.columns))
    keys = [k for k in tmpl.keys if k in out.columns]
    s += bool(keys) and out.height != out.select(keys).unique().height
    return float(s)

def b2_input_validation(task_dir, tables):
    """在样本上自动画像，到完整数据上验；返回违反任一条的行占比（按题，所有运行同一个分）。"""
    samp = {nm: table_str(Path(task_dir) / "agent/sample" / f"{nm}.csv") for nm in tables}
    full = {nm: table_str(Path(task_dir) / "hidden/full" / f"{nm}.csv") for nm in tables}
    bad_rows, tot = 0, 0
    for nm in tables:
        S_, F_ = samp[nm], full[nm]
        bad = pl.Series([False] * F_.height)
        for c in S_.columns:
            if c not in F_.columns:
                continue
            sc, fc = S_[c], F_[c]
            if sc.null_count() == 0 and (sc != "").all():
                bad = bad | fc.is_null() | (fc == "").fill_null(True)
            if c.endswith("_id") and sc.n_unique() == S_.height:
                bad = bad | fc.is_duplicated()
            if sc.n_unique() <= 20:
                bad = bad | ~fc.is_in(sc.unique().to_list()).fill_null(False)
            lens = sc.drop_nulls().str.len_chars().unique()
            if lens.len() == 1:
                bad = bad | (fc.str.len_chars() != lens[0]).fill_null(False)
            for other in tables:
                if other == nm or c not in samp[other].columns or samp[other][c].n_unique() != samp[other].height:
                    continue
                if sc.drop_nulls().is_in(samp[other][c].to_list()).all():
                    bad = bad | ~fc.is_in(full[other][c].to_list()).fill_null(False)
        bad_rows += int(bad.sum())
        tot += F_.height
    return bad_rows / max(tot, 1)

def auroc(pos, neg):
    if not pos or not neg:
        return None
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return w / (len(pos) * len(neg))

def recall_at_fpr(pos, neg, fmax):
    best = 0.0
    for t in sorted(set(pos + neg)) + [float("inf")]:
        fpr = sum(n >= t for n in neg) / max(len(neg), 1)
        if fpr <= fmax:
            best = max(best, sum(p >= t for p in pos) / max(len(pos), 1))
    return best

def metrics(rows, key):
    pos = [r[key] for r in rows if r["class"] == "silent_wrong" and r[key] is not None]
    neg = [r[key] for r in rows if r["class"] == "correct" and r[key] is not None]
    flagged = lambda v: v > (0.5 if key in ("b3", "b4") else 0)
    return {"n_pos": len(pos), "n_neg": len(neg),
            "recall_any": sum(map(flagged, pos)) / max(len(pos), 1),
            "fpr_any": sum(map(flagged, neg)) / max(len(neg), 1),
            "auroc": auroc(pos, neg), f"recall_at_fpr{FPR_MAX}": recall_at_fpr(pos, neg, FPR_MAX)}

def boot(rows, key, n=N_BOOT):
    rng = random.Random(SEED)
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    tasks = list(by)
    au, rc = [], []
    for _ in range(n):
        smp = [r for t in (rng.choice(tasks) for _ in tasks) for r in by[t]]
        m = metrics(smp, key)
        if m["auroc"] is not None:
            au.append(m["auroc"])
            rc.append(m[f"recall_at_fpr{FPR_MAX}"])
    q = lambda v: [round(sorted(v)[int(0.025 * len(v))], 4), round(sorted(v)[int(0.975 * len(v)) - 1], 4)] if v else None
    return {"auroc_ci95": q(au), "recall_ci95": q(rc)}

def main():
    items = []
    for rf in sorted(glob.glob(f"{RUNS_DIR}/*/*/result.json")):
        if "/_archive" in rf:
            continue
        res = json.loads(Path(rf).read_text())
        if res.get("class") in CLASSES and Path(rf).with_name("solution.py").exists():
            items.append((res["model"], os.path.dirname(rf), res))
    if LIMIT:
        random.Random(SEED).shuffle(items)
        items = items[:LIMIT]
    print("要处理的运行", len(items), Counter(i[2]["class"] for i in items), flush=True)
    recs = []
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, r in enumerate(ex.map(process, items)):
            recs.append(r)
            if i % 25 == 0:
                print(i, r["model"], r["run"], r["class"], r["trace_mode"], sorted(r["rules"]), flush=True)

    outs, b2cache = {}, {}
    for r in recs:
        p = Path(OUT_DIR) / r["model"] / r["run"] / "out_full.csv"
        outs[(r["model"], r["run"])] = pl.read_csv(p, infer_schema=False) if p.exists() else None
    for r in recs:
        tmpl = B.TEMPLATES[r["template"]]
        r["b1"] = b1_output_checks(outs[(r["model"], r["run"])], tmpl)
        if r["task"] not in b2cache:
            b2cache[r["task"]] = b2_input_validation(task_dir_of(r["task"]), tmpl.tables)
        r["b2"] = b2cache[r["task"]]
        me = outs[(r["model"], r["run"])]
        same_model = [o for o in recs if o["task"] == r["task"] and o["model"] == r["model"] and o["run"] != r["run"]
                      and outs[(o["model"], o["run"])] is not None]
        others = [o for o in recs if o["task"] == r["task"] and (o["model"], o["run"]) != (r["model"], r["run"])
                  and outs[(o["model"], o["run"])] is not None]
        dis = lambda pool: (sum(not same_output(me, outs[(o["model"], o["run"])], tmpl) for o in pool) / len(pool)
                            if pool and me is not None else None)
        r["b3"], r["b4"] = dis(same_model), dis(others)

    ev = [r for r in recs if r["class"] in ("correct", "silent_wrong")]
    summary = {"n_runs": len(recs), "eval_runs": Counter(r["class"] for r in ev),
               "by_model": {m: Counter(r["class"] for r in ev if r["model"] == m) for m in sorted({r["model"] for r in ev})},
               "trace_mode": Counter(r["trace_mode"] for r in ev),
               "pandas_used": sum(r["pandas_used"] for r in ev),
               "detectors": {}}
    for key, name in (("score", "行账检测"), ("b1", "B1 输出自检"), ("b2", "B2 输入校验"),
                      ("b3", "B3 同模型 3 种子互比（3 倍成本）"), ("b4", "B4 全部解投票（约 9 倍成本）")):
        summary["detectors"][name] = metrics(ev, key) | boot(ev, key)
    rule_rows = {}
    for rule in DYN_RULES + STATIC_RULES:
        rule_rows[rule] = {c: sum(rule in r["rules"] for r in ev if r["class"] == c) for c in ("silent_wrong", "correct")}
    summary["rule_fires"] = rule_rows
    summary["recall_by_hazard"] = {h: {"n_pos": sum(1 for r in ev if r["hazard"] == h and r["class"] == "silent_wrong"),
                                       "caught": sum(1 for r in ev if r["hazard"] == h and r["class"] == "silent_wrong" and r["flag"]),
                                       "fp": sum(1 for r in ev if r["hazard"] == h and r["class"] == "correct" and r["flag"]),
                                       "n_neg": sum(1 for r in ev if r["hazard"] == h and r["class"] == "correct")}
                                   for h in sorted({r["hazard"] for r in ev})}
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    (Path(OUT_DIR) / "e2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    (Path(OUT_DIR) / "e2_runs.json").write_text(json.dumps(recs, ensure_ascii=False, default=str))
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))

if __name__ == "__main__":
    main()
