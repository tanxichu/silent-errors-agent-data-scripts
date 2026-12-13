# Ablations of the detector (Table 16).
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
E1_DIRS = [f"{BASE}/runs/e1_v0", f"{BASE}/runs/e1_d23_v0"]
TASKS_ROOTS = [f"{BASE}/retail_v0", f"{BASE}/flights_v0", f"{BASE}/weather_v0"]
OUT = f"{BASE}/runs/e2_ablate_v0"
WORKERS = 2

import glob, json, os, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench as B
import e2_detect as D

D.TASKS_ROOTS = TASKS_ROOTS

def tz_full_only(task_dir, tables, src, instruction):
    """时区规则去掉样本条件：完整数据里有跨日行、脚本没有时区换算就报。"""
    m = re.search(r"\b([A-Z][a-z]+/[A-Za-z_]+)\b", instruction)
    if not m or any(t in src.lower() for t in D.TZ_TOKENS):
        return 0.0
    best = 0.0
    for nm in tables:
        full = D.table_str(Path(task_dir) / "hidden/full" / f"{nm}.csv")
        for c in full.columns:
            if D.is_utc_ts(full[c]):
                best = max(best, D.tz_diff_rows(full[c], ZoneInfo(m.group(1))) / max(full.height, 1))
    return best

def one(a):
    rd, res = a
    p = Path(OUT) / res["model"] / f"{Path(rd).name}.json"
    if p.exists():
        return
    tmpl, td, sol = B.TEMPLATES[res["template"]], D.task_dir_of(res["task"]), Path(rd) / "solution.py"
    src = sol.read_text(errors="replace")
    t0 = time.time(); plain = D.execute(sol, td / "hidden/full", tmpl.tables, traced=False); t_plain = time.time() - t0
    t0 = time.time(); tr = D.execute(sol, td / "hidden/full", tmpl.tables, traced=True); t_traced = time.time() - t0
    same = tr["rc"] == 0 and D.same_output(tr["out"], plain["out"], tmpl)
    if not same:
        tr = D.execute(sol, td / "hidden/full", tmpl.tables, traced=True, rid=False)
    t0 = time.time(); ts = D.execute(sol, td / "agent/sample", tmpl.tables, traced=True, rid=same); t_samp = time.time() - t0
    ins = (td / "agent/instruction.md").read_text()
    rec = {"model": res["model"], "run": Path(rd).name, "task": res["task"], "template": res["template"], "hazard": res["hazard"],
           "visible": res["visible"], "class": res["class"], "rid": same,
           "full_events": (tr["trace"] or {}).get("events", {}), "sample_events": (ts["trace"] or {}).get("events", {}),
           "static": D.static_events(td, tmpl.tables, src, ins), "tz_full_only": tz_full_only(td, tmpl.tables, src, ins),
           "t_plain": round(t_plain, 2), "t_traced": round(t_traced, 2), "t_sample_traced": round(t_samp, 2), "rc": [plain["rc"], tr["rc"], ts["rc"]]}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, ensure_ascii=False, default=str))

def main():
    items = []
    for d in E1_DIRS:
        for rf in sorted(glob.glob(f"{d}/*/*/result.json")):
            if "/_archive" in rf:
                continue
            res = json.loads(Path(rf).read_text())
            if res.get("class") in ("correct", "silent_wrong") and Path(rf).with_name("solution.py").exists():
                items.append((os.path.dirname(rf), res))
    print("要重跑", len(items), Counter(r["class"] for _, r in items), flush=True)
    t = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, _ in enumerate(ex.map(one, items)):
            if i % 50 == 0:
                print(i, f"{time.time() - t:.0f}s", flush=True)
    print("完成", len(glob.glob(f"{OUT}/*/*.json")), flush=True)

if __name__ == "__main__":
    main()
