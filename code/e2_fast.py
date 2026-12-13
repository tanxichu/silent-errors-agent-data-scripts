# Re-scores the detector from saved event counts without re-running scripts.
# Parameters are set at the top of the file; paths are relative to the repository root.
WORKERS = 2
RAW = "data/runs/e2_raw_v0"

import glob, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench as B
import e2_detect as D

loc, _ex = threading.local(), D.execute

def execute(sol, data_dir, tables, traced, rid=True):
    t = time.time(); r = _ex(sol, data_dir, tables, traced, rid)
    getattr(loc, "log", []).append({"data": "sample" if str(data_dir).endswith("sample") else "full", "traced": traced, "rid": rid, "sec": round(time.time() - t, 2),
                                    "rc": r["rc"], "events": (r["trace"] or {}).get("events")})
    return r

D.execute = execute

def one(it):
    model, rd, res = it
    od = Path(D.OUT_DIR) / model / Path(rd).name
    if (od / "e2.json").exists(): return
    loc.log = []
    if res["class"] != "visible_wrong":
        D.process(it)
        p = Path(RAW) / model / f"{Path(rd).name}.json"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(loc.log, default=str)); return
    od.mkdir(parents=True, exist_ok=True); tm = B.TEMPLATES[res["template"]]
    o = D.execute(Path(rd) / "solution.py", D.task_dir_of(res["task"]) / "hidden/full", tm.tables, traced=False)
    if o["out"] is not None: o["out"].write_csv(od / "out_full.csv")
    (od / "e2.json").write_text(json.dumps({"model": model, "run": Path(rd).name, "task": res["task"], "template": res["template"], "hazard": res["hazard"], "visible": res["visible"],
                                            "class": res["class"], "trace_mode": "plain_only", "pandas_used": None, "tracer_errors": [], "rules": {}, "flag": False, "score": 0, "has_full_output": o["out"] is not None}))

def main():
    items = []
    for rf in sorted(glob.glob(f"{D.RUNS_DIR}/*/*/result.json")):
        if "/_archive" in rf: continue
        r = json.loads(Path(rf).read_text())
        if r.get("class") in D.CLASSES and Path(rf).with_name("solution.py").exists(): items.append((r["model"], os.path.dirname(rf), r))
    items.sort(key=lambda x: (x[2]["class"] == "visible_wrong", x[2]["template"][0] == "W", x[0], x[1]))
    todo = [i for i in items if not (Path(D.OUT_DIR) / i[0] / Path(i[1]).name / "e2.json").exists()]
    print("共", len(items), "待做", len(todo), flush=True); t = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, _ in enumerate(ex.map(one, todo)):
            if i % 10 == 0: print(i, f"{time.time() - t:.0f}s", todo[i][0][:5], Path(todo[i][1]).name, flush=True)
    D.main()

if __name__ == "__main__":
    main()
