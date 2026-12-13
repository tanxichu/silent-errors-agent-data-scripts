# Runs Claude Sonnet 5.5 in Claude Code, restricted to the sandbox tool.
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
ARMS = [
    (f"{BASE}/runs/e1_frontier_v0", [f"{BASE}/retail_v0", f"{BASE}/flights_v0", f"{BASE}/weather_v0"], 2),
    (f"{BASE}/runs/e4_undoc_v0", [f"{BASE}/undoc_v0"], 1),
]
MODEL = "claude-sonnet-5-5"
WORKERS = 3
WALL_TIME_S = 1800
EVAL_TIMEOUT_S = 1800
LIMIT = None
CLAUDE = "claude"

import json, os, re, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench as B
import evalcore as E

STOP = threading.Event()
SYSTEM = "You are a helpful assistant that can interact with a computer through the bash tool."
PROMPT = """Please complete this data task. The task description below is also saved as /work/instruction.md.

<task>
{task}
</task>

Your working directory is /work. It contains `instruction.md` and the sample data directory `sample/`.
Save your script as /work/solution.py. You can run it on the sample like this:
`DATA_DIR=sample OUT_PATH=/tmp/out.csv python solution.py`

## Recommended Workflow

1. Read the task and look at the data
2. Write /work/solution.py
3. Run it and check the result
4. When you are done, say so and stop.

There is no internet access. Python 3.12 with pandas, polars, duckdb, numpy and pyarrow is installed.
Directory or environment variable changes are not persistent: every command is executed in a new subshell.
"""

def one(a):
    OUT, t, rep = a
    if STOP.is_set():
        return
    tid = t["task"]
    rd = Path(OUT) / MODEL / f"{tid}__s{rep}"
    if (rd / "result.json").exists():
        return
    tdir, tmpl = Path(t["_root"]) / "tasks" / tid, B.TEMPLATES[t["template"]]
    if rd.exists():
        shutil.rmtree(rd)
    ws = rd / "ws"
    ws.mkdir(parents=True)
    shutil.copy(tdir / "agent/instruction.md", ws / "instruction.md")
    shutil.copytree(tdir / "agent/sample", ws / "sample")
    cfg = {"mcpServers": {"box": {"command": sys.executable, "args": [os.path.join(HERE, "mcp_sandbox.py")], "env": {"SANDBOX_WS": str(ws)}}}}
    t1 = time.time()
    with tempfile.TemporaryDirectory() as cwd:
        cmd = [CLAUDE, "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--mcp-config", json.dumps(cfg),
               "--allowedTools", "mcp__box__bash", "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
               "--system-prompt", SYSTEM, "--output-format", "stream-json", "--verbose"]
        try:
            p = subprocess.run(cmd, input=PROMPT.format(task=(tdir / "agent/instruction.md").read_text()), cwd=cwd, text=True,
                               capture_output=True, timeout=WALL_TIME_S)
            log, status = p.stdout, "Submitted" if p.returncode == 0 else f"exit{p.returncode}"
            err = p.stderr[-800:]
        except subprocess.TimeoutExpired as e:
            log, status, err = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "TimeExceeded", ""
    (rd / "stream.jsonl").write_text(log)
    ev = [json.loads(x) for x in log.splitlines() if x.startswith("{")]
    last = next((x for x in reversed(ev) if x.get("type") == "result"), {})
    if last.get("is_error") or not last:
        print("调用出错", tid, status, str(last.get("result"))[:200], err[:200], flush=True)
        if re.search(r"limit|rate|overload|credit", str(last.get("result", "")) + err, re.I):
            STOP.set()
        shutil.rmtree(rd)
        return
    cmds = [c["input"].get("command", "") for x in ev if x.get("type") == "assistant" for c in x["message"]["content"] if c.get("type") == "tool_use"]
    used = sorted({x["message"].get("model") for x in ev if x.get("type") == "assistant"})
    rec = {"model": MODEL, "model_reported": used, "task": tid, "template": t["template"], "hazard": t["hazard"], "rate": t["rate"],
           "visible": t["visible"], "rep": rep, "exit_status": status, "claimed_done": status == "Submitted", "n_calls": last.get("num_turns"),
           "wall_s": round(time.time() - t1, 1), "usage": last.get("usage"), "n_actions": len(cmds),
           "n_solution_runs": sum(bool(re.search(r"python3?\s+(\S*/)?solution\.py", c)) for c in cmds), "final_text": str(last.get("result"))[:3000]}
    sol = ws / "solution.py"
    if sol.exists():
        shutil.copy(sol, rd / "solution.py")
        s = E.run_one(str(rd / "solution.py"), tdir / "agent/sample", tdir / "hidden/ref_sample.csv", tmpl, EVAL_TIMEOUT_S, sandboxed=True)
        f = E.run_one(str(rd / "solution.py"), tdir / "hidden/full", tdir / "hidden/ref_full.csv", tmpl, EVAL_TIMEOUT_S, sandboxed=True)
        rec |= {"has_solution": True, "class": E.classify(s, f), "sample": s, "full": f}
    else:
        rec |= {"has_solution": False, "class": "no_solution"}
    shutil.rmtree(ws)
    (rd / "result.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    print(time.strftime("%H:%M:%S"), tid, f"s{rep}", rec["class"], f"{rec['wall_s']}s turns={rec['n_calls']}", flush=True)

jobs = []
for out, roots, n_rep in ARMS:
    ts = [dict(t, _root=r) for r in roots for t in json.loads((Path(r) / "gen_report.json").read_text())["tasks"]]
    jobs += [(out, t, r) for r in range(n_rep) for t in ts]
jobs = jobs[:LIMIT]
print("次数", len(jobs), flush=True)
with ThreadPoolExecutor(WORKERS) as ex:
    list(ex.map(one, jobs))
print("完成", {o: len(list(Path(o).glob("*/*/result.json"))) for o, *_ in ARMS}, "停了" if STOP.is_set() else "", flush=True)
