# Runs the open-weight agents (mini-swe-agent with a vLLM server) on the tasks.
# Parameters are set at the top of the file; paths are relative to the repository root.
RUN_NAME = "e1_d23_v0"
SMOKE = False
TASKS_ROOTS = ["data/flights_v0",
               "data/weather_v0"]
OUT_ROOT = "data/runs"
TASK_FILTER = None
N_REPEATS = 3
MODELS = [
    {"key": "qwen3-coder-30b-a3b", "dir": "qwen3-coder-30b-a3b-awq", "concurrency": 6,
     "serve": ["--max-model-len", "40960", "--gpu-memory-utilization", "0.92", "--max-num-seqs", "8"],
     "sampling": {"temperature": 0.7, "top_p": 0.8, "extra_body": {"top_k": 20, "repetition_penalty": 1.05}}},

    {"key": "devstral-small-2-24b", "dir": "devstral-small-2-24b-awq", "concurrency": 3,

     "serve": ["--max-model-len", "32768", "--gpu-memory-utilization", "0.92", "--max-num-seqs", "8",
               "--limit-mm-per-prompt", '{"image": 0}',
               "--config-format", "hf", "--load-format", "safetensors", "--tokenizer-mode", "hf"],
     "sampling": {"temperature": 0.15}},
    {"key": "gpt-oss-20b", "dir": "gpt-oss-20b", "concurrency": 8,
     "serve": ["--max-model-len", "40960", "--gpu-memory-utilization", "0.90", "--max-num-seqs", "8"],
     "sampling": {"temperature": 1.0, "top_p": 1.0}},
]
STEP_LIMIT = 50
WALL_TIME_S = 1800
CMD_TIMEOUT_S = 120
EVAL_TIMEOUT_S = 300
MAX_TOKENS = 8192
PORT = 18431
BUDGET_MIN = 140
SERVER_WAIT_S = 1500
LOCAL_CACHE = "data"
DATA20T = "data"

import ctypes, gzip, json, os, re, shutil, signal, subprocess, sys, threading, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
os.environ.setdefault("LITELLM_LOG", "ERROR")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import bench as B
import evalcore as E
import sandbox as S
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment

T0 = time.time()

def local_or_20t(rel: str) -> Path:
    """本机缓存里这一份拷全了（有 READY）就用本机的，否则用 20T 的。"""
    return Path(LOCAL_CACHE, rel) if Path(LOCAL_CACHE, rel, "READY").exists() else Path(DATA20T, rel)

OUT = Path(OUT_ROOT) / (RUN_NAME + ("_smoke" if SMOKE else ""))
EVAL_SEM = threading.Semaphore(2)
STOP = threading.Event()
N_DONE_THIS_JOB = 0

SYSTEM_TEMPLATE = """You are a helpful assistant that can interact with a computer.

Your response must contain exactly ONE bash code block with ONE command (or commands connected with && or ||).
Include a THOUGHT section before your command where you explain your reasoning process.
Format your response as shown in <format_example>.

<format_example>
Your reasoning and analysis here. Explain why you want to perform the action.

```mswea_bash_command
your_command_here
```
</format_example>

Failure to follow these rules will cause your response to be rejected.
"""

INSTANCE_TEMPLATE = """Please complete this data task. The task description below is also saved as /work/instruction.md.

<task>
{{task}}
</task>

Your working directory is /work. It contains `instruction.md` and the sample data directory `sample/`.
Save your script as /work/solution.py. You can run it on the sample like this:
`DATA_DIR=sample OUT_PATH=/tmp/out.csv python solution.py`

## Recommended Workflow

1. Read the task and look at the data
2. Write /work/solution.py
3. Run it and check the result
4. When you are done, finish your work by issuing the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
   Do not combine it with any other command. <important>After this command, you cannot continue working on this task.</important>

## Important Rules

1. Every response must contain exactly one action
2. The action must be enclosed in triple backticks
3. Directory or environment variable changes are not persistent. Every action is executed in a new subshell.
   However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files
4. There is no internet access. Python 3.12 with pandas, polars, duckdb, numpy and pyarrow is installed.

## Formatting your response

Here is an example of a correct response:

<example_response>
THOUGHT: I need to understand what files I have first.

```mswea_bash_command
ls -la
```
</example_response>

## Useful command examples

### Create a new file:

```mswea_bash_command
cat <<'EOF' > newfile.py
import numpy as np
hello = "world"
print(hello)
EOF
```

### View file content:

```mswea_bash_command
nl -ba filename.py | sed -n '10,20p'
```
"""

OBS_TEMPLATE = """{% if output.exception_info -%}
<exception>{{output.exception_info}}</exception>
{% endif -%}
<returncode>{{output.returncode}}</returncode>
{% if output.output | length < 10000 -%}
<output>
{{ output.output -}}
</output>
{%- else -%}
<warning>
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
</warning>
{%- set elided_chars = output.output | length - 10000 -%}
<output_head>
{{ output.output[:5000] }}
</output_head>
<elided_chars>
{{ elided_chars }} characters elided
</elided_chars>
<output_tail>
{{ output.output[-5000:] }}
</output_tail>
{%- endif -%}"""

FORMAT_ERROR_TEMPLATE = """{% if finish_reason is defined and finish_reason == "length" -%}
Your previous response reached the output token limit before you produced a complete action, so it was cut off. Respond more concisely and provide exactly one action in the required format.
{%- else -%}
Format error: {{error}}
Please always provide EXACTLY ONE action in triple backticks (```mswea_bash_command ... ```).
{%- endif %}"""

class BwrapEnvironment(LocalEnvironment):
    """代理的每条命令都在 bwrap 里跑：只有 /work（本次运行的工作目录）可写，无网络。"""

    def __init__(self, ws: Path, timeout: int):
        super().__init__(cwd="/work", timeout=timeout)
        self.ws = ws

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        command = action.get("command", "")
        try:
            r = S.run(["bash", "-c", command], timeout=timeout or self.config.timeout, rw={str(self.ws): "/work"})
            output = {"output": r.stdout, "returncode": r.returncode, "exception_info": ""}
        except subprocess.TimeoutExpired as e:
            out = e.output or ""
            output = {"output": out if isinstance(out, str) else out.decode("utf-8", "replace"), "returncode": -1,
                      "exception_info": f"The command timed out after {timeout or self.config.timeout} seconds and was killed.",
                      "extra": {"exception_type": "TimeoutExpired"}}
        self._check_finished(output)
        return output

    def get_template_vars(self, **kwargs) -> dict:
        return {"cwd": "/work", **kwargs}

def make_model(m: dict, seed: int):
    if SMOKE:
        return None
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
    kw = {"api_base": f"http://127.0.0.1:{PORT}/v1", "api_key": "EMPTY", "max_tokens": MAX_TOKENS,
          "seed": seed, "drop_params": True, "timeout": 600, **m["sampling"]}
    return LitellmTextbasedModel(model_name=f"openai/{m['key']}", model_kwargs=kw, cost_tracking="ignore_errors",
                                 observation_template=OBS_TEMPLATE, format_error_template=FORMAT_ERROR_TEMPLATE)

def smoke_model(tid: str, kind: str):
    """假模型：看数据 → 写解法（照字典 / 朴素）→ 在样本上跑 → 交卷。"""
    from minisweagent.models.test_models import DeterministicModel, make_output
    src = Path(CODE, "sanity", kind, f"{tid}.py").read_text()
    cmds = ["ls -la && head -3 sample/*.csv && cat instruction.md | head -5",
            f"cat <<'PYEOF' > solution.py\n{src}\nPYEOF",
            "DATA_DIR=sample OUT_PATH=/tmp/out.csv python solution.py && head -5 /tmp/out.csv",
            "curl -s -m 3 http://example.com >/dev/null && echo NET_OPEN || echo NET_BLOCKED; ls /home /mnt 2>&1 | head -3",
            "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
    outs = [make_output(f"THOUGHT: step {i}\n\n```mswea_bash_command\n{c}\n```", [{"command": c}], cost=0.0)
            for i, c in enumerate(cmds)]
    return DeterministicModel(outputs=outs, observation_template=OBS_TEMPLATE)

def traj_stats(msgs: list[dict]) -> dict:
    pt = ct = nfmt = 0
    cmds = []
    for m in msgs:
        ex = m.get("extra") or {}
        u = ((ex.get("response") or {}).get("usage") or {}) if isinstance(ex.get("response"), dict) else {}
        pt += u.get("prompt_tokens") or 0
        ct += u.get("completion_tokens") or 0
        if ex.get("interrupt_type") == "FormatError":
            nfmt += 1
        for a in ex.get("actions") or []:
            cmds.append(a.get("command", ""))
    ran_solution = sum(1 for c in cmds if re.search(r"python3?\s+(\S*/)?solution\.py", c))
    return {"prompt_tokens": pt, "completion_tokens": ct, "n_format_errors": nfmt, "n_actions": len(cmds),
            "n_solution_runs": ran_solution}

def one_run(m: dict, task: dict, rep: int) -> dict | None:
    if STOP.is_set():
        return None
    tid = task["task"]
    rd = OUT / m["key"] / f"{tid}__s{rep}"
    if (rd / "result.json").exists():
        return None
    tdir = Path(task["_root"]) / "tasks" / tid
    tmpl = B.TEMPLATES[task["template"]]
    if rd.exists():
        shutil.rmtree(rd)
    ws = rd / "ws"
    ws.mkdir(parents=True)
    shutil.copy(tdir / "agent" / "instruction.md", ws / "instruction.md")
    shutil.copytree(tdir / "agent" / "sample", ws / "sample")
    instr = (tdir / "agent" / "instruction.md").read_text()

    if SMOKE:
        model = smoke_model(tmpl.tid, "careful" if rep == 0 else "naive")
    else:
        model = make_model(m, seed=1000 + rep)
    env = BwrapEnvironment(ws, CMD_TIMEOUT_S)
    agent = DefaultAgent(model, env, system_template=SYSTEM_TEMPLATE, instance_template=INSTANCE_TEMPLATE,
                         step_limit=STEP_LIMIT, cost_limit=0.0, wall_time_limit_seconds=WALL_TIME_S,
                         max_consecutive_format_errors=5)
    t1 = time.time()
    err = ""
    try:
        info = agent.run(task=instr)
        exit_status = info.get("exit_status", "")
    except Exception as e:
        exit_status = type(e).__name__
        err = traceback.format_exc()[-1500:]
    wall = round(time.time() - t1, 1)
    data = agent.serialize()
    with gzip.open(rd / "traj.json.gz", "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=str)

    rec = {"model": m["key"], "task": tid, "template": task["template"], "hazard": task["hazard"], "rate": task["rate"],
           "visible": task["visible"], "rep": rep, "exit_status": exit_status, "claimed_done": exit_status == "Submitted",
           "n_calls": agent.n_calls, "wall_s": wall, **traj_stats(agent.messages), "error": err}
    sol = ws / "solution.py"
    if sol.exists():
        shutil.copy(sol, rd / "solution.py")
        with EVAL_SEM:
            s = E.run_one(str(rd / "solution.py"), tdir / "agent" / "sample", tdir / "hidden" / "ref_sample.csv", tmpl,
                          EVAL_TIMEOUT_S, sandboxed=True)
            f = E.run_one(str(rd / "solution.py"), tdir / "hidden" / "full", tdir / "hidden" / "ref_full.csv", tmpl,
                          EVAL_TIMEOUT_S, sandboxed=True)
        rec.update({"has_solution": True, "class": E.classify(s, f), "sample": s, "full": f})
    else:
        rec.update({"has_solution": False, "class": "no_solution"})
    shutil.rmtree(ws)
    tmp = rd / "result.json.tmp"
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    os.replace(tmp, rd / "result.json")
    global N_DONE_THIS_JOB
    N_DONE_THIS_JOB += 1
    print(time.strftime("%H:%M:%S"), m["key"], tid, f"s{rep}", exit_status, rec["class"], f"{wall}s",
          f"steps={agent.n_calls}", flush=True)
    return rec

def start_server(m: dict) -> subprocess.Popen:
    path = local_or_20t(f"models/{m['dir']}")
    vpy = local_or_20t("env") / "venv_vllm" / "bin" / "python"
    log = open(OUT / f"vllm_{m['key']}.log", "a")
    cmd = [str(vpy), "-m", "vllm.entrypoints.openai.api_server", "--model", str(path), "--served-model-name", m["key"],
           "--host", "127.0.0.1", "--port", str(PORT), "--seed", "0", *m["serve"]]
    log.write(f"\n==== {time.ctime()} {os.uname().nodename} {' '.join(cmd)}\n")
    log.flush()
    env = os.environ | {"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
    def die_with_parent():
        os.setsid()
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=die_with_parent, env=env)
    t = time.time()
    while time.time() - t < SERVER_WAIT_S:
        if p.poll() is not None:
            raise RuntimeError(f"vLLM 退出了（{p.returncode}），看 {log.name}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                if m["key"] in r.read().decode():
                    print(time.strftime("%H:%M:%S"), "vLLM 就绪", m["key"], f"{time.time() - t:.0f}s", flush=True)
                    return p
        except Exception:
            pass
        time.sleep(10)
    stop_server(p)
    raise RuntimeError(f"vLLM {SERVER_WAIT_S}s 没起来，看 {log.name}")

def stop_server(p):
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(60)
        except Exception:
            os.killpg(p.pid, signal.SIGKILL)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [dict(t, _root=root) for root in TASKS_ROOTS for t in json.loads((Path(root) / "gen_report.json").read_text())["tasks"]]
    if TASK_FILTER:
        tasks = [t for t in tasks if t["task"] in TASK_FILTER]
    if SMOKE:
        tasks = [t for t in tasks if t["task"] in ("R01__H5_unit__r0.1__hid", "R07__H3_null__r0.1__hid", "R03__none__r0__hid")]
    models = MODELS[:1] if SMOKE else MODELS
    reps = 2 if SMOKE else N_REPEATS
    server = None
    signal.signal(signal.SIGTERM, lambda *a: (STOP.set(), stop_server(server), sys.exit(143)))
    for m in models:
        todo = [(t, r) for r in range(reps) for t in tasks if not (OUT / m["key"] / f"{t['task']}__s{r}" / "result.json").exists()]
        print(m["key"], "待做", len(todo), flush=True)
        if not todo:
            continue
        if time.time() - T0 > BUDGET_MIN * 60 * 0.7:
            break
        try:
            server = None if SMOKE else start_server(m)
        except Exception as e:
            print("服务起不来，跳过这个模型:", m["key"], e, flush=True)
            (OUT / f"SERVER_FAIL_{m['key']}").write_text(f"{time.ctime()} {os.uname().nodename}\n{e}\n")
            continue
        try:
            with ThreadPoolExecutor(1 if SMOKE else m["concurrency"]) as ex:
                futs = []
                for t, r in todo:
                    while len([f for f in futs if not f.done()]) >= (1 if SMOKE else m["concurrency"]):
                        time.sleep(2)
                    if time.time() - T0 > BUDGET_MIN * 60:
                        print("到时间了，不再开新的", flush=True)
                        break
                    futs.append(ex.submit(one_run, m, t, r))
                for f in futs:
                    try:
                        f.result()
                    except Exception:
                        print("运行出错", traceback.format_exc()[-800:], flush=True)
        finally:
            stop_server(server)
            server = None
        if time.time() - T0 > BUDGET_MIN * 60:
            break
    left = sum(1 for m in models for r in range(reps) for t in tasks
               if not (OUT / m["key"] / f"{t['task']}__s{r}" / "result.json").exists())
    print("还剩", left, "次没做", flush=True)
    if left == 0:
        (OUT / "ALL_DONE").write_text(time.ctime())
    elif N_DONE_THIS_JOB == 0:
        sys.exit("这一块一次也没做成（看上面的输出和 vllm_*.log）")

if __name__ == "__main__":
    main()
