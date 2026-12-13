# Recounts the share of wrong output rows per row instead of per cell.
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
RUNS = [f"{BASE}/runs/e1_v0", f"{BASE}/runs/e1_d23_v0", f"{BASE}/runs/e1_frontier_v0", f"{BASE}/runs/e4_undoc_v0"]
OUT = f"{BASE}/runs/recount_rows_v0.jsonl"
DET = {"e1_v0": "e2_v0", "e1_d23_v0": "e2_d23_v0", "e1_frontier_v0": "e2_frontier_v0", "e4_undoc_v0": "e2_undoc_v0"}
TIMEOUT = 1800
WORKERS = 2

import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import polars as pl
import bench as B
import bench_retail as BR
import evalcore as E

ROOT = {"R": "retail_v0", "F": "flights_v0", "W": "weather_v0"}
_old = BR.compare

def compare(out, ref, t):
    """原判定照旧，另加按行的数：键只在一边有，或任何一列超出容差 / 一边空，都算一行错。"""
    r = _old(out, ref, t)
    if not r.get("schema", True):
        return r
    a = out.with_columns([pl.col(k).cast(pl.Utf8).str.strip_chars() for k in t.keys] + [pl.col(v).cast(pl.Float64, strict=False) for v in t.tol])
    b = ref.with_columns([pl.col(k).cast(pl.Utf8).str.strip_chars() for k in t.keys] + [pl.col(v).cast(pl.Float64) for v in t.tol])
    A, R = {}, {}
    for x in a.iter_rows(named=True): A.setdefault(tuple(x[k] for k in t.keys), []).append([x[v] for v in t.tol])
    for x in b.iter_rows(named=True): R[tuple(x[k] for k in t.keys)] = [x[v] for v in t.tol]
    tol = list(t.tol.values())
    same = lambda p, q, e: (p is None and q is None) or (p is not None and q is not None and abs(p - q) <= e + 1e-9)
    bad = sum(not (k in A and k in R and len(A[k]) == 1 and all(same(p, q, e) for p, q, e in zip(A[k][0], R[k], tol))) for k in set(A) | set(R))
    nul = sum(any((p is None) != (q is None) for p, q in zip(A[k][0], R[k])) for k in set(A) & set(R))
    return r | {"rows_bad": bad, "rows_union": len(set(A) | set(R)), "rows_null_mismatch": nul}

BR.compare = compare

def want(f):
    """静默错按行重数；判对的也核一遍：原判分不看一边为空的格子，怕漏判。"""
    r = json.loads(Path(f).read_text())
    return r["class"] in ("silent_wrong", "correct")

def job(f):
    r = json.loads(Path(f).read_text())
    root = Path(BASE) / ("undoc_v0" if "e4_undoc" in f else ROOT[r["template"][0]]) / "tasks" / r["task"]
    p = Path(f).parent; saved = Path(BASE) / "runs" / DET[p.parent.parent.name] / p.parent.name / p.name / "out_full.csv"
    if saved.exists():
        x = {"crash": False} | compare(pl.read_csv(saved, infer_schema=False), pl.read_csv(root / "hidden" / "ref_full.csv", infer_schema=False), B.TEMPLATES[r["template"]])
    else:
        x = E.run_one(str(Path(f).parent / "solution.py"), root / "hidden" / "full", root / "hidden" / "ref_full.csv", B.TEMPLATES[r["template"]], TIMEOUT, sandboxed=True)
    return {"file": f, "task": r["task"], "class": r["class"], "saved": saved.exists(), "old_bad_frac": r["full"].get("bad_frac"), **{k: x.get(k) for k in ("crash", "why", "ok", "rows_bad", "rows_union", "rows_null_mismatch", "n_bad_keys", "n_bad_vals")}}

if __name__ == "__main__":
    done = {json.loads(l)["file"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [f for d in RUNS for f in sorted(glob.glob(f"{d}/*/*/result.json")) if "/_archive" not in f and f not in done and want(f)]
    todo.sort(key=lambda f: "/claude" in f and f.rsplit("__s", 1)[1][0] != "0")
    print("要跑", len(todo), flush=True)
    with ProcessPoolExecutor(WORKERS) as ex, open(OUT, "a") as o:
        for i, r in enumerate(ex.map(job, todo)):
            o.write(json.dumps(r, ensure_ascii=False) + "\n"); o.flush()
            if i % 20 == 0: print(i, r["task"], r["rows_bad"], r["rows_union"], r["old_bad_frac"], flush=True)
    print("DONE")
