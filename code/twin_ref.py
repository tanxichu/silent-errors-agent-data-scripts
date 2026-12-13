# Compares the model-written solution with a script on the complete data.
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
TWIN = f"{BASE}/runs/twin_dev2"
AUTHORS = ["claude-sonnet-5-5"]
OUTS = {"retail": f"{BASE}/runs/e2_v0", "held": f"{BASE}/runs/e2_d23_v0", "sonnet": f"{BASE}/runs/e2_frontier_v0"}
WORKERS = 1

import json, os, sys, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench as B
import sandbox as S
import twin_author as TA
import twin_run as TR

TR.TWIN = TWIN
BOX = """import os, pandas as pd
ns = {"__name__": "pairs"}
exec(compile(open("/code/pairs.py").read(), "pairs.py", "exec"), ns)
T = {f[:-4]: pd.read_csv("/full/" + f, dtype=str, keep_default_na=False) for f in os.listdir("/full")}
ns["reference"](T).to_csv("/work/out.csv", index=False)
"""

def run_ref(a):
    author, task = a
    out = Path(TWIN) / author / "refrun" / f"{task}.csv"
    if out.exists(): return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cd:
        (Path(cd) / "box.py").write_text(BOX); (Path(cd) / "pairs.py").write_text((Path(TWIN) / author / TR.pkey(task) / "pairs.py").read_text())
        try:
            p = S.run(["python", "/code/box.py"], timeout=1800, rw={td: "/work"}, ro={cd: "/code"} | TA.mounts(TR.task_dir(task) / "hidden/full", "/full"))
            txt = (Path(td) / "out.csv").read_bytes() if (Path(td) / "out.csv").exists() else b""
            if not txt: print("没有结果", task, p.stdout[-300:], flush=True)
        except Exception as e:
            txt = b""; print("出错", task, repr(e)[:200], flush=True)
    out.write_bytes(txt)

if __name__ == "__main__":
    al = TR.scripts()
    for author in AUTHORS:
        with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(run_ref, [(author, t) for t in sorted(al)]))
        res = []
        for t, its in al.items():
            rf = TR.read(Path(TWIN) / author / "refrun" / f"{t}.csv")
            for s, it in its:
                o = TR.read(Path(OUTS[s]) / it["model"] / it["run"] / "out_full.csv")
                v = "no_ref" if rf is None else "no_out" if o is None else ("diff" if TR.differ(o, rf, B.TEMPLATES[it["template"]])[0] else "same")
                res.append({k: it[k] for k in ("model", "run", "task", "hazard", "visible", "class")} | {"set": s, "v": v})
        (Path(TWIN) / author / "refrun/verdict.json").write_text(json.dumps(res, ensure_ascii=False))
        print(author, sorted(Counter((r["set"], r["class"], r["v"]) for r in res).items()), flush=True)
