# Generates the tasks of one domain: complete data, sample, description and two reference answers.
# Parameters are set at the top of the file; paths are relative to the repository root.
DOMAIN = "weather"
SF = 0.05
SEED = 7
RATES = [0.01, 0.10]
SAMPLE_FRAC = 0.03
VISIBLE_AT = [0.10]
VISIBLE_TRIES = 60
OUT = f"data/{DOMAIN}_v0"
CODE = "code"
NAIVE_DIRS = [f"{CODE}/sanity/naive", f"{CODE}/sanity/naive_sql"]
CAREFUL_DIR = f"{CODE}/sanity/careful"

import json, os, shutil, sys, tempfile, time, zlib
from pathlib import Path

sys.path.insert(0, CODE)
import polars as pl
import bench as BB
import evalcore as E

B = BB.DOMAINS[DOMAIN]
TABLES = getattr(B, "TABLES", None)
t0 = time.time()
out = Path(OUT)
if out.exists():
    sys.exit(f"{out} 已存在；要重做先手动改名（看清有没有代理结果在用它）")
(out / "data").mkdir(parents=True)
(out / "tasks").mkdir()

cdir = Path(CAREFUL_DIR)
cdir.mkdir(parents=True, exist_ok=True)
for tmpl in B.TEMPLATES.values():
    loads = "\n".join(
        f"con.sql(\"CREATE TABLE {nm} AS SELECT * FROM read_csv('\" + os.path.join(D, '{nm}.csv') + \"', header=true, columns={B.DUCK_TYPES[nm]})\")"
        for nm in tmpl.tables)
    code = ("import os, duckdb\nD = os.environ['DATA_DIR']\ncon = duckdb.connect()\ncon.sql(\"SET TimeZone='UTC'\")\n"
            f"{loads}\ncon.sql({tmpl.sql!r}).pl().write_csv(os.environ['OUT_PATH'])\n")
    (cdir / f"{tmpl.tid}.py").write_text(code, encoding="utf-8")

def naive_solutions(tid: str) -> list[str]:
    return [str(Path(d) / f"{tid}.py") for d in NAIVE_DIRS if (Path(d) / f"{tid}.py").exists()]

base = B.make_base(SF, SEED) if DOMAIN == "retail" else B.make_base(SEED)
print("base", {k: v.height for k, v in base.items()}, round(time.time() - t0, 1), "s")
(out / "domain.json").write_text(json.dumps({"domain": DOMAIN, "module": B.__name__}))

variants = [("none", 0.0)] + [(h, r) for h in B.HAZARDS for r in RATES]
injected = {}
for i, (h, r) in enumerate(variants):
    tag = f"{h}__r{r:g}"
    t = B.inject(base, h, r, SEED * 1000 + i)
    injected[(h, r)] = t
    B.write_tables(t, TABLES or list(t.keys()), out / "data" / tag / "full")
    print("data", tag, {k: int(v["_haz"].sum()) for k, v in t.items() if "_haz" in v.columns})

report, dropped = [], []
for tmpl in B.TEMPLATES.values():
    naive = naive_solutions(tmpl.tid)
    for h, r in variants:
        if h != "none" and h not in tmpl.hazards:
            continue
        vis_opts = [False] + ([True] if (h != "none" and r in VISIBLE_AT) else [])
        for vis in vis_opts:
            tid = f"{tmpl.tid}__{h}__r{r:g}__{'vis' if vis else 'hid'}"
            td = out / "tasks" / tid
            t = injected[(h, r)]
            full = td / "hidden" / "full"
            full.mkdir(parents=True)
            for nm in tmpl.tables:
                os.symlink(out / "data" / f"{h}__r{r:g}" / "full" / f"{nm}.csv", full / f"{nm}.csv")
            B.ref_sql(tmpl, full).write_csv(td / "hidden" / "ref_full.csv")

            seed0 = SEED + zlib.crc32(tid.encode()) % 997
            tries = VISIBLE_TRIES if vis else 1
            chosen = None
            for k in range(tries):
                samp = B.build_sample(t, SAMPLE_FRAC, vis, seed0 + 1000 * k)
                sd = td / "agent" / "sample"
                if sd.exists():
                    shutil.rmtree(sd)
                B.write_tables(samp, tmpl.tables, sd)
                B.ref_sql(tmpl, sd).write_csv(td / "hidden" / "ref_sample.csv")
                if not vis:
                    chosen = (k, samp)
                    break
                hits = [E.wrong(E.run_one(s, sd, td / "hidden" / "ref_sample.csv", tmpl)) for s in naive]
                if any(hits):
                    chosen = (k, samp)
                    break
            if chosen is None:
                dropped.append({"task": tid, "why": f"样本里看得见隐患的变体：试了 {tries} 个种子，隐患都没让朴素解法在样本上出错"})
                shutil.rmtree(td)
                print(tid, "DROP（看得见变体抽不出）")
                continue
            k, samp = chosen

            if h != "none":
                bites = [E.wrong(E.run_one(s, full, td / "hidden" / "ref_full.csv", tmpl)) for s in naive]
                if not any(bites):
                    dropped.append({"task": tid, "why": "完整数据上的隐患没让任何朴素解法出错（隐患没改变答案）"})
                    shutil.rmtree(td)
                    print(tid, "DROP（隐患没改变答案）")
                    continue

            (td / "agent" / "instruction.md").write_text(B.instruction(tmpl), encoding="utf-8")
            rec = {"task": tid, "template": tmpl.tid, "hazard": h, "rate": r, "visible": vis, "sample_seed_try": k,
                   "sample_rows": {nm: samp[nm].height for nm in tmpl.tables},
                   "sample_haz_rows": {nm: int(samp[nm]["_haz"].sum()) for nm in tmpl.tables}}
            for where, d in (("full", full), ("sample", td / "agent" / "sample")):
                a = B.ref_sql(tmpl, d)
                b = B.ref_polars(tmpl, d).select(tmpl.columns)
                cmp = B.compare(b.with_columns([pl.col(c).cast(pl.Utf8) for c in tmpl.keys]), a, tmpl)
                rec[f"refs_agree_{where}"] = cmp["ok"]
                rec[f"ref_rows_{where}"] = a.height
                if not cmp["ok"]:
                    rec[f"refs_diff_{where}"] = cmp
            (td / "hidden" / "meta.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
            report.append(rec)
            flag = "" if rec["refs_agree_full"] and rec["refs_agree_sample"] else "  <<< 两份标准答案不一致"
            print(tid, rec["ref_rows_full"], rec["ref_rows_sample"], f"try={k}", flag)

bad = [r["task"] for r in report if not (r["refs_agree_full"] and r["refs_agree_sample"])]
summary = {"n_tasks": len(report), "n_dropped": len(dropped), "refs_disagree": bad, "seconds": round(time.time() - t0, 1),
           "params": {"SF": SF, "SEED": SEED, "RATES": RATES, "SAMPLE_FRAC": SAMPLE_FRAC, "VISIBLE_AT": VISIBLE_AT,
                      "VISIBLE_TRIES": VISIBLE_TRIES, "NAIVE_DIRS": NAIVE_DIRS}}
(out / "gen_report.json").write_text(json.dumps({"summary": summary, "dropped": dropped, "tasks": report}, ensure_ascii=False, indent=1))
print(json.dumps(summary, ensure_ascii=False))
for d in dropped:
    print("dropped", d)
