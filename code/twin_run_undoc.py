# Same, for the tasks with an omitted rule.
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
TWIN = f"{BASE}/runs/twin_dev2_undoc"
ROOTS = [f"{BASE}/undoc_v0"]
SETS = {"undoc": f"{BASE}/runs/e4_undoc_v0"}
WORKERS = 2

import glob, json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import twin_run as TR
TR.TWIN, TR.ROOTS, TR.SETS, TR.PER_TASK = TWIN, ROOTS, SETS, True

if __name__ == "__main__":
    jobs = [("claude-sonnet-5-5", t, i) for t, i in sorted(TR.scripts().items())]
    print("题", len(jobs), "脚本", sum(len(j[2]) for j in jobs), flush=True)
    with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(TR.one, jobs))
    t = defaultdict(list)
    for f in glob.glob(f"{TWIN}/*/verdict/undoc/*/*.json"):
        r = json.loads(Path(f).read_text()); hit = any(v["v"] in ("diff", "b_crash") for k, v in r["res"].items() if not k.startswith("_"))
        t[(r["hazard"], r["class"])].append((hit, len(r["res"]), r["run"]))
    for k in sorted(t): print(*k, "报警", sum(h for h, _, _ in t[k]), "/", len(t[k]), "没有可用对子", sum(n == 0 for _, n, _ in t[k]))
    for c in ("silent_wrong", "correct"):
        v = [h for k, x in t.items() if k[1] == c for h, _, _ in x]; print("合计", c, sum(v), "/", len(v))
    print("完成", flush=True)
