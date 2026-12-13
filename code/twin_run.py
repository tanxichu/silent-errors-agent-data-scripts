# Executes the model-written solutions.
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
TWIN = f"{BASE}/runs/twin_dev2"
AUTHORS = ["claude-sonnet-5-5"]
ROOTS = [f"{BASE}/retail_v0", f"{BASE}/flights_v0", f"{BASE}/weather_v0"]
SETS = {"retail": f"{BASE}/runs/e1_v0", "held": f"{BASE}/runs/e1_d23_v0", "sonnet": f"{BASE}/runs/e1_frontier_v0"}
SONNET_REPS = ("s0",)
SEEDS = [0, 1]
WORKERS = 2
ONE_TIMEOUT = 90
ONLY_TEMPLATES = None
PER_TASK = False

import csv, glob, json, os, shutil, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench as B
import sandbox as S
import twin_author as TA

def pkey(task):
    return task if PER_TASK else task.split("__")[0]

def task_dir(task):
    return next(Path(r) / "tasks" / task for r in ROOTS if (Path(r) / "tasks" / task).exists())

def build(author, task):
    bd = Path(TWIN) / author / "build" / task
    if not (bd / "build.json").exists():
        shutil.rmtree(bd, ignore_errors=True); bd.mkdir(parents=True)
        td = task_dir(task)
        code = (Path(TWIN) / author / pkey(task) / "pairs.py").read_text()
        r = TA.box(code, "build", TA.mounts(td / "agent/sample", "/sample") | TA.mounts(td / "hidden/full", "/full"), str(bd), SEEDS, timeout=1800)
        if not (bd / "build.json").exists():
            (bd / "build.json").write_text(json.dumps(r, ensure_ascii=False))
    return bd, json.loads((bd / "build.json").read_text())

def rejected(author, tmpl):
    """写的时候没通过验收的对子，不用。"""
    last = json.loads((Path(TWIN) / author / tmpl / "pairs.json").read_text())["rounds"][-1]
    return {p["i"] for p in last.get("pairs", []) if p.get("problem")}

def read(p):
    """脚本写出的结果，全文本；没有文件或是空文件返回 None。"""
    if not Path(p).exists() or not Path(p).stat().st_size:
        return None
    with open(p, newline="", encoding="utf-8", errors="replace") as f:
        r = list(csv.reader(f))
    return (r[0], [x for x in r[1:] if x]) if r else None

def differ(ob, oa, tmpl):
    """两份结果按说明里的键对齐、数值列按说明的小数位容差比；返回 (不同的键数, 键的总数)。行序不计，重复的键算不同。"""
    (ha, ra), (hb, rb) = oa, ob
    if ha != hb:
        return max(len(ra), len(rb), 1), max(len(ra), len(rb), 1)
    ki, vi = [ha.index(k) for k in tmpl.keys], [(ha.index(v), t) for v, t in tmpl.tol.items()]

    def table(rows):
        d = defaultdict(list)
        for x in rows:
            x = x + [""] * (len(ha) - len(x))
            d[tuple(x[i].strip() for i in ki)].append([x[i].strip() for i, _ in vi])
        return d

    def eq(x, y, tol):
        if x == y: return True
        try: return abs(float(x) - float(y)) <= tol + 1e-9
        except ValueError: return False
    A, B_ = table(ra), table(rb)
    bad = sum(not (len(A.get(k, [])) == len(B_.get(k, [])) == 1 and all(eq(x, y, t) for x, y, (_, t) in zip(A[k][0], B_[k][0], vi))) for k in set(A) | set(B_))
    return bad, max(len(set(A) | set(B_)), 1)

def verdict(author, sname, it, bd, bj):
    vp = Path(TWIN) / author / "verdict" / sname / it["model"] / f"{it['run']}.json"
    if vp.exists():
        return
    tmpl = B.TEMPLATES[it["template"]]
    pairs = {p["i"]: p for p in bj.get("pairs", [])}
    bad = rejected(author, pkey(it["task"]))
    dirs = {f"{i}_{s}": bd / f"{i}_{s}" for i, p in pairs.items() if i not in bad and not p.get("outside") and p.get("n_full", 0) > 0 for s in p.get("seeds", [])}
    res, t = {}, time.time()
    if dirs:
        with tempfile.TemporaryDirectory() as td:
            ro = {str(Path(it["sol"]).resolve()): "/code/solution.py", os.path.join(HERE, "twin_exec.py"): "/code/twin_exec.py"}
            ro |= {str(d): f"/pairs/{k}" for k, d in dirs.items()}
            try:
                S.run(["python", "/code/twin_exec.py"], timeout=ONE_TIMEOUT * 2 * len(dirs) + 60, rw={td: "/work"}, ro=ro, env={"ONE_TIMEOUT": str(ONE_TIMEOUT)})
                st = json.loads((Path(td) / "status.json").read_text())
            except Exception as e:
                st = {}; res["_error"] = repr(e)[:300]
            need = [k for k in dirs if pairs[int(k.split("_")[0])]["has_map"] and (Path(td) / f"{k}_A.csv").exists()]
            if need:
                md = Path(td) / "map"; (md / "in").mkdir(parents=True); (md / "out").mkdir()
                for k in need: shutil.copy(Path(td) / f"{k}_A.csv", md / "in" / f"x__{k}.csv")
                TA.box((Path(TWIN) / author / pkey(it["task"]) / "pairs.py").read_text(), "map", TA.mounts(task_dir(it["task"]) / "agent/sample", "/sample"), str(md), SEEDS)
            for k in dirs:
                a, b = st.get(f"{k}_A", {}), st.get(f"{k}_B", {})
                oa, ob = read(Path(td) / f"{k}_A.csv"), read(Path(td) / f"{k}_B.csv")
                ea = read(Path(td) / "map/out" / f"x__{k}.csv") if k in need else oa
                if a.get("rc") != 0 or oa is None:
                    v = {"v": "a_crash", "log": a.get("log", "")}
                elif ea is None:
                    v = {"v": "map_failed"}
                elif b.get("rc") != 0 or ob is None:
                    v = {"v": "b_crash", "log": b.get("log", "")}
                else:
                    bad_n, n = differ(ob, ea, tmpl)
                    v = {"v": "diff" if bad_n else "same", "n": n, "bad": round(bad_n / n, 6)}
                res[k] = v
    vp.parent.mkdir(parents=True, exist_ok=True)
    rec = {k: it[k] for k in ("model", "run", "task", "template", "hazard", "visible", "class")} | {"set": sname, "author": author, "wall_s": round(time.time() - t, 2), "res": res}
    vp.with_suffix(".tmp").write_text(json.dumps(rec, ensure_ascii=False)); os.replace(vp.with_suffix(".tmp"), vp)

def scripts():
    out = defaultdict(list)
    for sname, d in SETS.items():
        for rf in sorted(glob.glob(f"{d}/*/*/result.json")):
            if "/_archive" in rf: continue
            r = json.loads(Path(rf).read_text()); run = Path(rf).parent.name
            if r["class"] not in ("correct", "silent_wrong") or (sname == "sonnet" and not run.endswith(SONNET_REPS)): continue
            if ONLY_TEMPLATES and r["template"] not in ONLY_TEMPLATES: continue
            out[r["task"]].append((sname, {k: r[k] for k in ("model", "task", "template", "hazard", "visible", "class")} | {"run": run, "sol": str(Path(rf).with_name("solution.py"))}))
    return out

def one(a):
    author, task, its = a
    if not (Path(TWIN) / author / pkey(task) / "pairs.json").exists(): return
    try:
        bd, bj = build(author, task)
        for sname, it in its: verdict(author, sname, it, bd, bj)
        on = [f"{p['name']}:{p.get('n_full')}" for p in bj.get("pairs", []) if p.get("n_full", 0) > 0 and not p.get("problem")]
        print(time.strftime("%H:%M:%S"), author, task, len(its), on, [f"{p['name']}: {p.get('problem') or p.get('outside')}"[:120] for p in bj.get("pairs", []) if p.get("problem") or p.get("outside")], bj.get("error", "")[:200], flush=True)
    except Exception as e:
        print("出错", author, task, repr(e)[:300], flush=True)

if __name__ == "__main__":
    jobs = [(a, t, i) for a in AUTHORS for t, i in sorted(scripts().items())]
    print("题", len(jobs), "脚本", sum(len(j[2]) for j in jobs), flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, jobs))
    print("完成", flush=True)
