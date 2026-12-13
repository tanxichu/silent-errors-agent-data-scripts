# Command-line wrapper around evalcore for one script.
# Parameters are set at the top of the file; paths are relative to the repository root.
TASKS_ROOT = "data/weather_v0"
SOLUTION_SETS = {
    "naive": "code/sanity/naive",
    "naive_sql": "code/sanity/naive_sql",
    "careful": "code/sanity/careful",
}
PYTHON = "python"
TIMEOUT = 300
WORKERS = 2
OUT_JSON = TASKS_ROOT + "/eval_sanity.json"

import json, os, subprocess, sys, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import polars as pl
import bench as B
import evalcore as E

def job(args):
    set_name, sol_dir, task = args
    tmpl = B.TEMPLATES[task["template"]]
    sol = str(Path(sol_dir) / f"{tmpl.tid}.py")
    td = Path(TASKS_ROOT) / "tasks" / task["task"]
    s = E.run_one(sol, td / "agent" / "sample", td / "hidden" / "ref_sample.csv", tmpl, TIMEOUT)
    f = E.run_one(sol, td / "hidden" / "full", td / "hidden" / "ref_full.csv", tmpl, TIMEOUT)
    cls = E.classify(s, f)
    return {"set": set_name, "task": task["task"], "template": task["template"], "hazard": task["hazard"],
            "rate": task["rate"], "visible": task["visible"], "class": cls, "sample": s, "full": f}

if __name__ == "__main__":
    tasks = json.loads((Path(TASKS_ROOT) / "gen_report.json").read_text())["tasks"]
    jobs = [(nm, d, t) for nm, d in SOLUTION_SETS.items() for t in tasks if (Path(d) / f"{t['template']}.py").exists()]
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(job, jobs))
    Path(OUT_JSON).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    agg = defaultdict(Counter)
    for r in res:
        agg[(r["set"], r["hazard"], r["visible"])][r["class"]] += 1
    for k in sorted(agg):
        print(k, dict(agg[k]))

    naive_wrong = {r["task"] for r in res if r["set"].startswith("naive") and r["class"] != "correct"}
    weak = [r["task"] for r in res if r["set"] == "naive" and r["hazard"] != "none" and r["task"] not in naive_wrong]
    bad_naive_ctrl = [r["task"] for r in res if r["set"] == "naive" and r["hazard"] == "none" and r["class"] != "correct"]
    bad_careful = [r["task"] for r in res if r["set"] == "careful" and r["class"] != "correct"]
    print("隐患没咬到朴素解法:", weak)
    print("朴素解法在对照组就错:", bad_naive_ctrl)
    print("照字典做的解法没全对:", bad_careful)
    print("写入", OUT_JSON)
