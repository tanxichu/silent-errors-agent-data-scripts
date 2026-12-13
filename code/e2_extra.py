# Additional detector runs on saved event counts.
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
SETS = [
    (f"{BASE}/runs/e4_undoc_v0", [f"{BASE}/undoc_v0"], f"{BASE}/runs/e2_undoc_v0", None),
    (f"{BASE}/runs/e1_frontier_v0", [f"{BASE}/retail_v0", f"{BASE}/flights_v0", f"{BASE}/weather_v0"], f"{BASE}/runs/e2_frontier_v0", ("s0",)),
]

import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2_detect as D

_glob = glob.glob
for runs, roots, out, reps in SETS:
    D.RUNS_DIR, D.TASKS_ROOTS, D.OUT_DIR = runs, roots, out
    D.glob.glob = lambda p, reps=reps: [f for f in _glob(p) if reps is None or os.path.dirname(f).rsplit("__", 1)[1] in reps]
    print("====", runs, "→", out, flush=True)
    D.main()
