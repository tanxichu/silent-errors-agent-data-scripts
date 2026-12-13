# Day-boundary rule evaluated on the complete data only (ablation).
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
OUT = f"{BASE}/runs/e2_tzfull_v0.json"

import glob, json, os, sys
from pathlib import Path
from zoneinfo import ZoneInfo
import re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench as B, e2_detect as D, e2_ablate as A
R, cache = {}, {}
for d in A.E1_DIRS:
    for rf in sorted(glob.glob(f"{d}/*/*/result.json")):
        if "/_archive" in rf: continue
        r = json.loads(Path(rf).read_text()); sol = Path(rf).with_name("solution.py")
        if r.get("class") not in ("correct", "silent_wrong") or not sol.exists(): continue
        td = D.task_dir_of(r["task"])
        if r["task"] not in cache: cache[r["task"]] = A.tz_full_only(td, B.TEMPLATES[r["template"]].tables, "", (td / "agent/instruction.md").read_text())
        R[f"{r['model']}/{Path(rf).parent.name}"] = 0.0 if any(t in sol.read_text(errors="replace").lower() for t in D.TZ_TOKENS) else cache[r["task"]]
Path(OUT).write_text(json.dumps(R)); print(len(R), "个运行，", sum(v > 0 for v in R.values()), "个会报")
