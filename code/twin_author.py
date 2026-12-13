# Asks a model for a solution (and test pairs) from the description, the sample and the profile.
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
SETS = [f"{BASE}/retail_v0", f"{BASE}/flights_v0", f"{BASE}/weather_v0"]
OUT = f"{BASE}/runs/twin_dev2"
CLAUDE, MODEL, WORKERS = "claude", "claude-sonnet-5-5", 2
ROUNDS = 3
HEAD_ROWS = 8
SEEDS = [0, 1]
ONLY = None

import json, os, re, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench as B
import sandbox as S

STOP = threading.Event()
SYSTEM = "You are a careful test engineer for data processing code."
PROMPT = """A data task is described below. Programmers write scripts for it. A script has been checked on a small sample only, and it will run on complete data that may contain situations which the sample does not show. Your job is to write tests that reveal whether a script treats each situation as the description says. You do not know the correct output for any data, so the tests must not need it.

The idea is a pair test. You change the sample in two ways, which gives two data sets A and B. By the rules of the description A and B mean the same, so a correct script must return the same output for both. A is written without the situation, B is written with it. A script that mishandles the situation returns different outputs.

<description>
{task}
</description>

First rows of the sample tables (CSV text), and the values of each column in the sample:
{heads}

{todo}

One pair tests one kind of row. If a rule covers two kinds of rows (for example an empty key and a key without a partner), write two pairs, each with its own count function that counts only its own kind, so that a script which is wrong for one kind only fails only that pair.

Ways to build two data sets with the same meaning:
- The same value in another notation that the description allows. A: some quantities in one permitted notation. B: the same quantities in the other permitted notation.
- A value that the description defines as equivalent to a marker, an empty cell or a missing record. A: the value is written out. B: the marker, the empty cell or the missing record.
- Rows or records that must be ignored. A: they are absent. B: they are present, with contents that would change the output if they were used. Add records that would win under each plausible wrong choice (first, last, largest, any).
- A record whose missing partner sends it to a default label. A: the partner exists and carries the default label. B: the partner is missing.
- A point in time close to a limit. A: well inside a period. B: moved close to its edge, but by the description still in the same period, so that a careless reading puts it into another one.
- A new spelling of an identifier that appears in the output. Then give `map_output`, which turns the output for A into the output that B must give.

Requirements:
- Change many rows: about half of the rows that can be changed, and make sure that they influence the output of this task (look at its filters and its period).
- Choose the content of B so that every plausible mistake changes the output: the rule is ignored; it is applied the wrong way round; rows are dropped instead of kept or kept instead of dropped; the wrong record is taken; a join repeats rows.
- A and B must obey the whole description, including all other rules, and look like real data: same columns, same formats, keys that fit together. Only the thing under test differs between A and B. Convert numbers exactly (do not round so strongly that the result changes).
- Use in B only notations, units, markers, labels and offsets that the description names or the sample shows. Do not invent others, and do not test input that a user of this description would not expect (for example an identifier spelled like a missing value).
- If you respell identifiers, the new spelling must not collide with an identifier that already occurs.
- The sample may itself contain a few rows in any of the situations. Your code must also work then, and on other samples with the same columns.

Also write `reference(tables)`, your own complete and careful solution of the task: it takes a dict of tables as described below and returns the output as a DataFrame with the columns of the description. It is used to check your pairs: it must return the accepted result on the sample, and for every pair the same output for A and for B.

Write one Python code block, and nothing after it, that defines `reference` and

PAIRS = [
  {{"name": "short_name",
    "rule": "the sentence of the description that makes A and B equivalent",
    "count": count_function,       # count(tables) -> int: number of rows in `tables` that are in the situation. It will also run on the complete data, so use vectorised pandas.
    "make": make_function,         # make(tables, rng) -> (A, B)
    "map_output": map_function}},   # only if identifiers in the output change: map_output(output_A) -> expected output for B
]

`tables` is a dict from table name (file name without .csv) to a pandas DataFrame in which every cell is text exactly as in the CSV file; an empty cell is "". A and B are dicts of the same form with the same columns in the same order; write every cell as text. `rng` is a random.Random; use no other source of randomness. Do not modify `tables` in place, copy first. The output given to map_output is a DataFrame of text as well. Available: Python 3.12 standard library, numpy, pandas.
"""
TODO_RULES = """Go through the description sentence by sentence. For every rule about how some rows or values must be read, kept, left out, replaced, relabelled, converted or chosen, write one pair. Also write pairs for properties of the fields that a script can easily get wrong (for example a text field that looks like a number). Use as many pairs as there are such rules; cover each one."""
TODO_FACTS = """A comparison of the complete data with the sample found the following situations in the complete data that do not occur in the sample:

{facts}

Write pairs only for these situations, one for each that can change the output of this task. If the description says how to treat it, use that rule. If the description does not say it, decide from the names and the values what the situation most plausibly means and how it must then be treated, and begin the text of "rule" with "assumed:". Leave out situations that are harmless for this task, such as an ordinary new category, and situations for which no meaning is clearly the most plausible. Write at most 4 pairs; one is often enough."""
RETRY = """Your code was run on the sample. These problems came up:

{problems}

Return the complete corrected code in one Python code block that again defines PAIRS with all pairs, the good ones unchanged."""

def claude(msgs):
    """msgs：[用户, 助手, 用户, ...]；命令行是单轮的，多轮时把前文拼进去。"""
    text = msgs[0] if len(msgs) == 1 else msgs[0] + "\n\n<your_previous_answer>\n" + msgs[-2] + "\n</your_previous_answer>\n\n" + msgs[-1]
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run([CLAUDE, "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
                                "--no-session-persistence", "--system-prompt", SYSTEM, "--output-format", "json"], input=text, cwd=cwd, text=True, capture_output=True, timeout=1500)
            j = json.loads(p.stdout)
        except Exception as e:
            print("调用出错", repr(e)[:200], flush=True); return None, None
    if j.get("is_error"):
        print("调用出错", str(j.get("result"))[:200], flush=True)
        if re.search(r"limit|rate|overload|credit", str(j.get("result")), re.I): STOP.set()
        return None, None
    return j.get("result") or "", j.get("usage")

def code_of(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text

def box(code, mode, mounts, rw, seeds, timeout=900, tmpl=None):
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "pairs.py"; cp.write_text(code)
        ro = {str(cp): "/code/pairs.py", os.path.join(HERE, "twin_box.py"): "/code/twin_box.py"} | mounts
        try:
            p = S.run(["python", "/code/twin_box.py"], timeout=timeout, rw={rw: "/work"}, ro=ro, env={"MODE": mode, "SEEDS": json.dumps(seeds)} | ({"KEYS": json.dumps(tmpl.keys), "TOL": json.dumps(tmpl.tol)} if tmpl else {}))
        except subprocess.TimeoutExpired:
            return {"error": "timeout: the code needs too long"}
    f = Path(rw) / f"{mode}.json"
    return json.loads(f.read_text()) if f.exists() else {"error": p.stdout[-900:]}

def column_values(f):
    import csv
    r = list(csv.reader(open(f, newline="", encoding="utf-8")))
    L = []
    for i, c in enumerate(r[0]):
        v = sorted({x[i] for x in r[1:]})
        L.append(f"  {c}: " + (f"{len(v)} values: " + ", ".join(repr(x) for x in v) if len(v) <= 15 else f"{len(v)} different values, from {v[0]!r} to {v[-1]!r} in text order"))
    return "\n".join(L)

def mounts(d, at):
    return {str(f.resolve()): f"{at}/{f.name}" for f in sorted(Path(d).glob("*.csv"))}

def base_task(root, tmpl):
    return next(p for p in sorted((Path(root) / "tasks").glob(f"{tmpl}__none__*")) if "undoc" not in p.name)

def author(a):
    root, tmpl = a[:2]
    od = Path(OUT) / MODEL / tmpl
    if (od / "pairs.json").exists() or STOP.is_set(): return
    t = base_task(root, tmpl) if len(a) == 2 else Path(root) / "tasks" / tmpl
    todo = TODO_RULES if len(a) == 2 else TODO_FACTS.format(facts=a[2](t))
    od.mkdir(parents=True, exist_ok=True); (od / "todo.txt").write_text(todo)
    heads = "\n".join(f"{f.name}\n" + "\n".join(f.read_text().splitlines()[:HEAD_ROWS + 1]) + "\n" + column_values(f) + "\n" for f in sorted((t / "agent/sample").glob("*.csv")))
    msgs, use, log, t0 = [PROMPT.format(task=(t / "agent/instruction.md").read_text(), heads=heads, todo=todo)], [], [], time.time()
    for rd in range(ROUNDS):
        x, u = claude(msgs)
        if x is None: return
        code = code_of(x); use.append(u); (od / f"reply{rd}.md").write_text(x); (od / "pairs.py").write_text(code)
        with tempfile.TemporaryDirectory() as td:
            r = box(code, "check", mounts(t / "agent/sample", "/sample") | {str((t / "hidden/ref_sample.csv").resolve()): "/accepted.csv"}, td, SEEDS,
                    tmpl=B.TEMPLATES[tmpl.split("__")[0]])
        log.append(r)
        bad = [f"Code does not load:\n{r['error']}"] if r.get("error") else ([r["reference"]] if r.get("reference") else []) + [f"Pair \"{p['name']}\": {p['problem']}" for p in r["pairs"] if p.get("problem")]
        if not bad: break
        msgs += [x, RETRY.format(problems="\n\n".join(bad))]
    (od / "pairs.json").write_text(json.dumps({"template": tmpl, "model": MODEL, "rounds": log, "usage": use, "wall_s": round(time.time() - t0, 1)}, ensure_ascii=False, indent=1))
    print(time.strftime("%H:%M:%S"), tmpl, f"{len(log)} 轮", "对子", len(r.get("pairs", [])), "没过", len(bad), [p["name"] for p in r.get("pairs", [])], flush=True)

if __name__ == "__main__":
    jobs = [(r, m) for r in SETS for m in sorted({p.name.split("__")[0] for p in (Path(r) / "tasks").iterdir()}) if not ONLY or m in ONLY]
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(author, jobs))
    print("完成", len(list(Path(OUT).glob(f"{MODEL}/*/pairs.json"))), "/", len(jobs), "停了" if STOP.is_set() else "", flush=True)
