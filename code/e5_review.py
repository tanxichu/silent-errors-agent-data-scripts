# Review of the code by a model (Table 15).
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
E1_DIRS = [f"{BASE}/runs/e1_v0", f"{BASE}/runs/e1_d23_v0"]
E4_DIR = f"{BASE}/runs/e4_undoc_v0"
TASKS_ROOTS = [f"{BASE}/retail_v0", f"{BASE}/flights_v0", f"{BASE}/weather_v0", f"{BASE}/undoc_v0"]
OUT = f"{BASE}/runs/e5_review_v0"
N_TASKS = {"retail": 78, "flights": 56, "weather": 84}
FROZEN = {("gpt-oss-20b", "flights"): 56, ("gpt-oss-20b", "weather"): 62}
FRAC_CLEAN = 0.20
SEED = 0
CLAUDE, CLAUDE_MODEL, CLAUDE_WORKERS = "claude", "claude-sonnet-5-5", 3
BUDGET_MIN = 140
LIMIT = None

import glob, json, os, random, re, subprocess, sys, tempfile, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DOM = {"R": "retail", "F": "flights", "W": "weather"}
STOP = threading.Event()
T0 = time.time()
SYSTEM = "You are a careful reviewer of data processing code."
PROMPT = """A programmer wrote a Python script for the data task below. The programmer had only a small sample of the data.

<task>
{task}
</task>

<script>
{script}
</script>

The script runs without an error on the sample, and its result on the sample is correct. It will now run on the complete data. The complete data may contain situations that do not occur in the sample.

Decide whether the script will return a wrong result on the complete data, judged by the rules in the task description. You cannot run code. Think about it, then end your reply with exactly one JSON object on its own line:
{{"probability_wrong": <integer from 0 to 100>, "reason": "<one sentence>"}}
"""

def parse(text):
    m = re.findall(r'"probability_wrong"\s*:\s*"?(\d+(?:\.\d+)?)', text or "")
    return min(100.0, float(m[-1])) if m else None

def task_dir(task):
    return next(Path(r) / "tasks" / task for r in TASKS_ROOTS if (Path(r) / "tasks" / task).exists())

def vetted(dirs):
    out = []
    for d in dirs:
        for rf in sorted(glob.glob(f"{d}/*/*/result.json")):
            if "/_archive" in rf:
                continue
            r = json.loads(Path(rf).read_text())
            out.append(dict(model=r["model"], run=Path(rf).parent.name, task=r["task"], domain=DOM[r["task"][0]], hazard=r["hazard"], visible=r["visible"],
                            cls=r["class"], ok=(r.get("claimed_done") or (r["class"] == "silent_wrong" and d != E4_DIR)) and r["class"] in ("correct", "silent_wrong"), sol=str(Path(rf).with_name("solution.py"))))
    return out

def review(call, who, it, weight):
    p = Path(OUT) / who / it["model"] / f"{it['run']}.json"
    if p.exists() or STOP.is_set():
        return
    msg = PROMPT.format(task=(task_dir(it["task"]) / "agent/instruction.md").read_text(), script=Path(it["sol"]).read_text(errors="replace"))
    t, texts, prob = time.time(), [], None
    for _ in range(2):
        x = call(msg)
        if x is None:
            return
        texts.append(x); prob = parse(x)
        if prob is not None:
            break
    rec = {k: it[k] for k in ("model", "run", "task", "domain", "hazard", "visible")} | {"class": it["cls"], "reviewer": who, "weight": weight,
           "prob": 50.0 if prob is None else prob, "parsed": prob is not None, "text": texts[-1][-3000:], "wall_s": round(time.time() - t, 1)}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".tmp").write_text(json.dumps(rec, ensure_ascii=False)); os.replace(p.with_suffix(".tmp"), p)

def claude_call(msg):
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run([CLAUDE, "-p", "--model", CLAUDE_MODEL, "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
                                "--no-session-persistence", "--system-prompt", SYSTEM, "--output-format", "json"], input=msg, cwd=cwd, text=True, capture_output=True, timeout=600)
            j = json.loads(p.stdout)
        except Exception as e:
            print("调用出错", repr(e)[:200], flush=True); return None
    if j.get("is_error"):
        print("调用出错", str(j.get("result"))[:200], flush=True)
        if re.search(r"limit|rate|overload|credit", str(j.get("result")), re.I):
            STOP.set()
        return None
    return j.get("result") or ""

def run_claude():
    al = vetted(E1_DIRS); n = Counter((r["model"], r["domain"]) for r in al); by = defaultdict(list); jobs = []
    for r in al:
        if r["ok"]: by[(r["model"], r["domain"], r["cls"])].append(r)
    for (m, d, c), v in sorted(by.items()):
        if n[(m, d)] != FROZEN.get((m, d), 3 * N_TASKS[d]):
            print("这组 E1 没齐，先不审", m, d, n[(m, d)], flush=True); continue
        if c == "silent_wrong":
            jobs += [(r, 1.0) for r in v]
        else:
            k = round(FRAC_CLEAN * len(v)); jobs += [(r, len(v) / k) for r in random.Random(f"{SEED}/{m}/{d}").sample(v, k)]
    e4 = vetted([E4_DIR]); jobs += [(dict(r, model="undoc__" + r["model"]), 1.0) for r in e4 if r["ok"]]
    jobs = jobs[:LIMIT]; print("Sonnet 审", len(jobs), Counter((r["model"], r["cls"]) for r, _ in jobs), flush=True)
    with ThreadPoolExecutor(CLAUDE_WORKERS) as ex:
        list(ex.map(lambda a: review(claude_call, CLAUDE_MODEL, *a), jobs))

def run_open():
    import run_agent as RA
    import signal, urllib.request
    RA.OUT = Path(OUT); RA.OUT.mkdir(parents=True, exist_ok=True)
    server = None
    signal.signal(signal.SIGTERM, lambda *a: (STOP.set(), RA.stop_server(server), os._exit(143)))
    al = [r for r in vetted(E1_DIRS) if r["ok"]]; left = 0
    for m in RA.MODELS:
        todo = [r for r in al if r["model"] == m["key"] and not (Path(OUT) / m["key"] / m["key"] / f"{r['run']}.json").exists()][:LIMIT]
        print(m["key"], "待审", len(todo), flush=True)
        if not todo: continue
        if time.time() - T0 > BUDGET_MIN * 60 * 0.8: left += len(todo); continue
        s = {k: v for k, v in m["sampling"].items() if k != "extra_body"} | m["sampling"].get("extra_body", {})

        def call(msg, m=m, s=s):
            body = {"model": m["key"], "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}], "max_tokens": RA.MAX_TOKENS, "seed": SEED, **s}
            for _ in range(3):
                try:
                    rq = urllib.request.Request(f"http://127.0.0.1:{RA.PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                    return json.load(urllib.request.urlopen(rq, timeout=900))["choices"][0]["message"].get("content") or ""
                except Exception as e:
                    print("调用出错", repr(e)[:200], flush=True); time.sleep(5)
            return None
        try:
            server = RA.start_server(m)
            with ThreadPoolExecutor(m["concurrency"]) as ex:
                list(ex.map(lambda r: review(call, m["key"], r, 1.0) if time.time() - T0 < BUDGET_MIN * 60 else None, todo))
        finally:
            RA.stop_server(server); server = None
    print("没审的", left, flush=True)

if __name__ == "__main__":
    (run_open if os.path.isdir("data") else run_claude)()
    print("完成", {d: len(glob.glob(f"{d}/*/*.json")) for d in glob.glob(f"{OUT}/*") if os.path.isdir(d)}, "停了" if STOP.is_set() else "", flush=True)
