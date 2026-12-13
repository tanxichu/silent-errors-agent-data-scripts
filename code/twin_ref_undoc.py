# Informed second implementation for the tasks with an omitted rule (Section 9).
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
TWIN = f"{BASE}/runs/twin_dev2_undoc"
AUTHOR = "claude-sonnet-5-5"
OUTS = f"{BASE}/runs/e2_undoc_v0"
WORKERS = 2

import json, os, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench as B
import twin_ref as R
import twin_run as TR
import twin_run_undoc as U
R.TWIN = TR.TWIN = TWIN

if __name__ == "__main__":
    al = TR.scripts()
    with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(R.run_ref, [(AUTHOR, t) for t in sorted(al)]))
    res = []
    for t, its in al.items():
        T = B.TEMPLATES[its[0][1]["template"]]
        rf = TR.read(Path(TWIN) / AUTHOR / "refrun" / f"{t}.csv")
        truth = TR.read(TR.task_dir(t) / "hidden/ref_full.csv")
        ok = None if rf is None or truth is None else TR.differ(rf, truth, T)[0] == 0
        for s, it in its:
            o = TR.read(Path(OUTS) / it["model"] / it["run"] / "out_full.csv")
            v = "no_ref" if rf is None else "no_out" if o is None else ("diff" if TR.differ(o, rf, T)[0] else "same")
            res.append({"task": t, "hazard": it["hazard"], "class": it["class"], "v": v, "ref_right": ok})
    (Path(TWIN) / AUTHOR / "refrun/verdict.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for k, n in sorted(Counter((r["class"], r["v"], r["ref_right"]) for r in res).items(), key=str): print(*k, n)
    print("完成")
