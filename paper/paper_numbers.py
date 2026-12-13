# Computes every number, table and figure of the article from the result files.





BASE = "../data"
E1 = [f"{BASE}/runs/e1_v0", f"{BASE}/runs/e1_d23_v0", f"{BASE}/runs/e1_frontier_v0"]
E2 = {"dev": f"{BASE}/runs/e2_v0", "held": f"{BASE}/runs/e2_d23_v0", "front": f"{BASE}/runs/e2_frontier_v0"}
E3 = f"{BASE}/runs/e3_v0"
E4, E4D = f"{BASE}/runs/e4_undoc_v0", f"{BASE}/runs/e2_undoc_v0"
E5, ABL, RAW = f"{BASE}/runs/e5_review_v0", f"{BASE}/runs/e2_ablate_v0", f"{BASE}/runs/e2_raw_v0"
MISS = f"{BASE}/runs/sample_miss.json"
ROWS = f"{BASE}/runs/recount_rows_v0.jsonl"
N_BOOT, SEED = 2000, 0


import glob, json, math, os, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOM = {"R": "retail", "F": "flights", "W": "weather"}
DOMS = ["retail", "flights", "weather"]
MOD = {"qwen3-coder-30b-a3b": ("qwen", "Qwen3-Coder-30B"), "devstral-small-2-24b": ("dev", "Devstral-Small-2"),
       "gpt-oss-20b": ("oss", "gpt-oss-20b"), "claude-sonnet-5-5": ("son", "Claude Sonnet 5.5")}
OPEN = ["qwen", "dev", "oss"]
HZ = {"H1_dup": "Superseded or corrected rows", "H2_orphan": "Unmatched keys", "H3_null": "Missing values", "H4_tz": "Day boundary",
      "H5_unit": "Mixed units", "H6_zero": "Leading zeros", "H7_scd": "Attribute changes over time"}
V, PEND = {}, []
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.5, "ytick.major.width": 0,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})


def put(k, v):
    V[k] = str(v)


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def boot_rate(rows, key, n=N_BOOT, unit="task"):
    """整群自助的 95% 区间，群 = 题（判法）或模板（敏感性）。一个都没有时自助给不出区间，改用三分法则按题数给上界。"""
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r[unit]][0] += key(r)
        by[r[unit]][1] += 1
    if not any(a for a, _ in by.values()):
        return 0.0, min(1.0, 3 / len(by))
    t, rng, v = list(by.values()), random.Random(SEED), []
    for _ in range(n):
        s = [t[rng.randrange(len(t))] for _ in t]
        v.append(sum(a for a, _ in s) / sum(b for _, b in s))
    v.sort()
    return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def table(name, spec, head, rows, env="tabular"):
    Path(f"tab_{name}.tex").write_text(f"\\begin{{{env}}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n" + "\n".join(rows) + f"\n\\bottomrule\n\\end{{{env}}}\n")



R = []
for d in E1:
    for f in sorted(glob.glob(f"{d}/*/*/result.json")):
        if "/_archive" in f:
            continue
        r = json.loads(Path(f).read_text())
        r["dom"], r["m"] = DOM[r["template"][0]], MOD[r["model"]][0]
        r["done"] = r["claimed_done"] and r["has_solution"]
        r["silent"] = r["class"] == "silent_wrong"
        r["hid"] = r["hazard"] != "none" and not r["visible"]
        R.append(r)
NT = Counter()
TASKS = []
for d in DOMS:
    g = json.loads(Path(f"{BASE}/{d}_v0/gen_report.json").read_text())
    for t in g["tasks"]:
        NT[d] += 1
        TASKS.append(t | {"dom": d})
    put(f"nt.{d}", NT[d])
    put(f"ndrop.{d}", g["summary"]["n_dropped"])
put("nt.all", sum(NT.values())); put("ndrop.all", sum(int(V[f"ndrop.{d}"]) for d in DOMS)); put("nt.before", sum(NT.values()) + int(V["ndrop.all"]))
put("son.ub", f"{300 / sum(NT.values()):.1f}")
put("nt.hid", sum(t["hazard"] != "none" and not t["visible"] for t in TASKS))
put("nt.vis", sum(t["visible"] for t in TASKS))
put("nt.none", sum(t["hazard"] == "none" for t in TASKS))
put("ntmpl", len({t["template"] for t in TASKS}))
NREP = lambda m, d: 2 if m == "son" else 1 if m == "oss" and d != "retail" else 3
SHORT = {("oss", "weather"): 22}
complete = {(m, d): sum(r["m"] == m and r["dom"] == d for r in R) >= NREP(m, d) * NT[d] - SHORT.get((m, d), 0) for m, _ in MOD.values() for d in DOMS}
PEND += [f"E1 {m} {d} {sum(r['m'] == m and r['dom'] == d for r in R)}/{NREP(m, d) * NT[d]}" for (m, d), ok in complete.items() if not ok]
D = [r for r in R if r["done"]]


def sil(rows, k):
    n, s = len(rows), sum(r["silent"] for r in rows)
    if not n:
        return
    lo, hi = boot_rate(rows, lambda r: r["silent"])
    put(k + ".n", f"{n:,}"); put(k + ".s", s); put(k + ".p", pct(s / n)); put(k + ".lo", pct(lo)); put(k + ".hi", pct(hi))


put("runs.all", f"{len(R):,}")
put("runs.open", f"{sum(r['m'] in OPEN for r in R):,}")
DO = [r for r in D if r["m"] in OPEN]
sil(DO, "open.all")
for k_, S_ in (("open.all", DO), ("open.hid", [r for r in DO if r["hid"]]), ("open.vis", [r for r in DO if r["visible"]])):
    lo, hi = boot_rate(S_, lambda r: r["silent"], unit="template"); put(k_ + ".tlo", pct(lo)); put(k_ + ".thi", pct(hi))
_has = {m: {r["task"] for r in R if r["m"] == m} for m in OPEN}; COMMON = set.intersection(*_has.values())
put("common.tasks", len(COMMON)); sil([r for r in DO if r["task"] in COMMON], "common.all"); sil([r for r in DO if r["task"] in COMMON and r["rep"] == 0], "common.first")
put("undel.silent", sum(r["silent"] and not r["done"] for r in R if r["m"] in OPEN))
sil([r for r in DO if r["dom"] != "retail"], "open.new")
for d in DOMS:
    sil([r for r in DO if r["dom"] == d], f"open.{d}")
put("open.retail.p2", pct(sum(r["silent"] for r in DO if r["dom"] == "retail") / sum(r["dom"] == "retail" for r in DO), 2))
for who, S in (("open", DO), ("son", [r for r in D if r["m"] == "son"]), *((m, [r for r in D if r["m"] == m]) for m in OPEN)):
    if not S:
        continue
    sil(S, f"{who}.tot")
    sil([r for r in S if r["hid"]], f"{who}.hid")
    sil([r for r in S if r["visible"]], f"{who}.vis")
    sil([r for r in S if r["hazard"] == "none"], f"{who}.none")
    ok = [r for r in S if r["class"] in ("correct", "silent_wrong")]
    sil(ok, f"{who}.vetted")

    vis = [r for r in S if r["visible"]]
    put(f"{who}.vis.loud", pct(sum(r["class"] in ("visible_wrong", "crash") for r in vis) / max(len(vis), 1)))
    put(f"{who}.hid.loud", pct(sum(r["class"] in ("visible_wrong", "crash") for r in S if r["hid"]) / max(sum(r["hid"] for r in S), 1)))
    for rt in (0.01, 0.1):
        sil([r for r in S if r["hid"] and r["rate"] == rt], f"{who}.hid.r{int(rt * 100)}")

rows = []
for mk, (m, name) in MOD.items():
    for d in DOMS:
        S = [r for r in R if r["m"] == m and r["dom"] == d]
        if not S:
            continue
        done = [r for r in S if r["done"]]
        c = Counter(r["class"] for r in done)
        sil(done, f"{m}.{d}")
        k = f"{m}.{d}"
        h, v = [r for r in done if r["hid"]], [r for r in done if r["visible"]]
        sil(h, k + ".hid"); sil(v, k + ".vis")
        star = "$^\\dagger$" if (m, d) in SHORT or not complete[(m, d)] else ""
        rows.append((f"{name}" if d == "retail" else "") + f" & {d.capitalize()}{star} & {len(S)} & {len(done)} & {c['correct']} & {c['visible_wrong']} & {c['crash']} & "
                    f"\\textbf{{{c['silent_wrong']}}} & \\textbf{{{V[k + '.p']}}} [{V[k + '.lo']}, {V[k + '.hi']}] & {V.get(k + '.hid.p', '--')} & {V.get(k + '.vis.p', '--')} \\\\")
    if rows and not rows[-1].endswith("midrule"):
        rows.append("\\midrule")
table("e1", "@{}llrrrrrrlrr@{}", "& & & & & \\multicolumn{2}{c}{Error the user can see} & \\multicolumn{2}{c}{Silent error} & \\multicolumn{2}{c}{Silent error, \\%} \\\\\n\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(l){10-11}\n"
      "Model & Domain & Runs & Delivered & Correct & Wrong on sample & Crash & $n$ & \\% of delivered [95\\% CI] & hidden & in sample", rows[:-1])


SW = [r for r in D if r["silent"]]
RB = {(x["file"].split("/")[-3], x["file"].split("/")[-2]): x for x in map(json.loads, open(ROWS))}
rb = lambda r: RB[(r["model"], f"{r['task']}__s{r['rep']}")]
assert not any(x["rows_bad"] for x in RB.values() if x["class"] == "correct"), "判对的里有错行，判分要重查"
bf = sorted(rb(r)["rows_bad"] / rb(r)["rows_union"] for r in SW)
q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]
put("mag.n", len(SW)); put("mag.med", pct(q(bf, .5))); put("mag.q1", pct(q(bf, .25))); put("mag.q3", pct(q(bf, .75)))
put("mag.lt10", pct(sum(x < .1 for x in bf) / len(bf), 0)); put("mag.gt50", pct(sum(x > .5 for x in bf) / len(bf), 0))
put("test.sw", pct(sum((r.get("n_solution_runs") or 0) > 0 for r in SW if r["m"] in OPEN) / max(sum(r["m"] in OPEN for r in SW), 1), 0))

put("open.all.oneIn", {9: "nine", 10: "ten", 8: "eight", 7: "seven", 11: "eleven"}.get(round(1 / (sum(r["silent"] for r in DO) / len(DO))), "??"))

X = next(r for r in R if r["m"] == "dev" and r["task"] == "F01__H4_tz__r0.01__hid" and r["rep"] == 0)
assert X["silent"]
import csv
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
ny = ZoneInfo("America/New_York")
n = 0
for w in csv.DictReader(open(f"{BASE}/flights_v0/tasks/{X['task']}/hidden/full/flights.csv")):
    t = datetime.fromisoformat(w["sched_dep"].replace("Z", "+00:00")); n += t.date() != t.astimezone(ny).date()
put("ex.tz", f"{n:,}".replace(",", "{,}")); put("ex.bad", pct(rb(X)["rows_bad"] / rb(X)["rows_union"], 0)); put("ex.ref", rb(X)["rows_union"]); put("ex.wrong", rb(X)["rows_bad"])


fig, ax = plt.subplots(figsize=(3.5, 2.75))
y, lab, ticks = 0, [], []
cols = [("correct", "Correct", "#d5d5d5"), ("loud", "Wrong on the sample, crash or no script", "#9a9a9a"), ("silent_wrong", "Silent error", ORANGE)]
for mk, (m, name) in MOD.items():
    if not any(r["m"] == m for r in R):
        continue
    ax.text(0, y - 0.78, name, fontsize=7, fontweight="bold", ha="left", va="center")
    for d in DOMS:
        S = [r for r in R if r["m"] == m and r["dom"] == d]
        if not S:
            continue
        c = Counter("silent_wrong" if r["silent"] else "correct" if r["class"] == "correct" else "loud" for r in S)
        x = 0
        for k, _, col in cols:
            w = 100 * c[k] / len(S)
            ax.barh(y, w, left=x, height=0.62, color=col, edgecolor="white", linewidth=0.8)
            x += w
        ax.text(101, y, f"{100 * c['silent_wrong'] / len(S):.1f}", va="center", fontsize=6.8)
        ticks.append(y); lab.append(d); y += 0.8
    y += 1.15
ax.set_yticks(ticks, lab); ax.tick_params(axis="y", labelsize=6.8, labelcolor=INK2)
ax.set_xlim(0, 108); ax.set_ylim(y - 1.2, -1.2); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Runs (%); number at the right: silent errors (%)")
ax.spines["left"].set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cols]
fig.legend(h, [l for _, l, _ in cols], loc="upper center", ncol=3, fontsize=6.3, handlelength=1, columnspacing=1, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95), pad=0.3)
fig.savefig("fig_outcomes.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


fig, ax = plt.subplots(figsize=(3.5, 1.75))
y, lab = 0, []
for mk, (m, name) in MOD.items():
    if f"{m}.hid.p" not in V:
        continue
    for k, col, mark, dy in ((".hid", ORANGE, "o", -0.14), (".vis", BLUE, "s", 0.14)):
        p, lo, hi = (float(V[m + k + s]) for s in (".p", ".lo", ".hi"))
        ax.plot([lo, hi], [y + dy] * 2, color=col, lw=1.4, solid_capstyle="round")
        ax.plot(p, y + dy, mark, ms=5, color=col, mec="white", mew=0.8)
        ax.text(hi + 0.5, y + dy, f"{p:.1f}", fontsize=6.5, va="center")
    lab.append(name); y += 1
ax.set_yticks(range(len(lab)), lab); ax.set_ylim(y - 0.5, -0.5); ax.set_xlim(left=-0.3)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_xlabel("Silent errors in delivered scripts (%)"); ax.spines["left"].set_visible(False)
h = [plt.Line2D([], [], marker="o", color=ORANGE, lw=1.4, ms=5), plt.Line2D([], [], marker="s", color=BLUE, lw=1.4, ms=5)]
fig.legend(h, ["absent from the sample", "two or three affected rows in it"], loc="upper center", ncol=2, fontsize=6.5, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.91), pad=0.5)
fig.savefig("fig_hidvis.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


import matplotlib.colors as mc
cm = mc.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(3.5, 1.95))
for i, h_ in enumerate(HZ):
    for j, d in enumerate(DOMS):
        S = [r for r in DO if r["hid"] and r["hazard"] == h_ and r["dom"] == d]
        if not S:
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fc="white", ec="white")); ax.text(j + .5, i + .5, "–", ha="center", va="center", color=INK2); continue
        s = sum(r["silent"] for r in S); p = s / len(S)
        put(f"hz.{h_}.{d}", pct(p)); put(f"hz.{h_}.{d}.f", f"{s}/{len(S)}")
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=cm(min(p / .7, 1.0)), ec="white", lw=1.5))
        ax.text(j + .5, i + .5, f"{100 * p:.0f}%  ({s}/{len(S)})", ha="center", va="center", fontsize=6.8, color="white" if p > .25 else INK)
ax.set_xlim(0, 3); ax.set_ylim(7, 0); ax.set_xticks([.5, 1.5, 2.5], [d.capitalize() for d in DOMS]); ax.set_yticks([i + .5 for i in range(7)], list(HZ.values()))
ax.xaxis.tick_top(); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
fig.savefig("fig_heat.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


M = json.loads(Path(MISS).read_text())
yes = lambda p: "missed" if p == 1 else "seen" if p == 0 else (f"{100 * p:.0f}\\%" if p >= .005 else "$<$1\\%")
rows = []
for d, ttl in (("flights", "Flights (336,776 rows)"), ("weather", "Weather (560,571 rows)")):
    rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{ttl}}}}} \\\\")
    for c in M[d]:
        rows.append(f"{c['cond'][0].upper() + c['cond'][1:]} & {pct(c['rate'], 2)} & {yes(c['head']['100'])} & {yes(c['head']['1000'])} & {yes(c['day'])} & {yes(c['random']['100'])} & {yes(c['random']['1000'])} \\\\")
table("miss", "@{}lrccccc@{}", "& & \\multicolumn{2}{c}{first rows} & one & \\multicolumn{2}{c}{random rows} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){6-7}\nSituation & \\% of rows & 100 & 1{,}000 & day & 100 & 1{,}000", rows)
allc = M["flights"] + M["weather"]
put("miss.n", len(allc)); put("miss.head100", sum(c["head"]["100"] for c in allc)); put("miss.head1000", sum(c["head"]["1000"] for c in allc))


def wm(rows):
    P, N_ = [r for r in rows if r[1]], [r for r in rows if not r[1]]
    if not P or not N_:
        return None
    wp, wn = sum(r[4] for r in P), sum(r[4] for r in N_)
    sc = sorted({r[2] for r in rows}); cn = Counter(); cp = Counter()
    for r in N_: cn[r[2]] += r[4]
    for r in P: cp[r[2]] += r[4]
    au, below = 0.0, 0.0
    for x in sc:
        au += cp[x] * (below + cn[x] / 2); below += cn[x]
    best, tp, fp = 0.0, 0.0, 0.0
    for x in reversed(sc):
        tp += cp[x]; fp += cn[x]
        if fp / wn <= 0.10 + 1e-12: best = tp / wp
    return dict(rec=sum(r[4] for r in P if r[3]) / wp, fpr=sum(r[4] for r in N_ if r[3]) / wn, au=au / (wp * wn), r10=best)


def putm(k, rows, boot=1000):
    m = wm(rows)
    if not m:
        return False
    by = defaultdict(list)
    for r in rows: by[r[0]].append(r)
    ts, rng, acc = list(by), random.Random(SEED), defaultdict(list)
    for _ in range(boot):
        z = wm([r for t in (rng.choice(ts) for _ in ts) for r in by[t]])
        if z:
            for a, b in z.items(): acc[a].append(b)
    for a, b in m.items():
        f = (lambda x: f"{x:.3f}") if a == "au" else pct
        v = sorted(acc[a]); put(f"{k}.{a}", f(b)); put(f"{k}.{a}.lo", f(v[int(.025 * len(v))])); put(f"{k}.{a}.hi", f(v[int(.975 * len(v)) - 1]))
    put(f"{k}.np", sum(r[1] for r in rows)); put(f"{k}.nn", sum(not r[1] for r in rows))
    return True


DET = {}
for k in ("dev", "held"):
    p = Path(E2[k]) / "e2_runs.json"
    if p.exists():
        for r in json.loads(p.read_text()): DET[(r["model"], r["run"])] = r
SPLIT = lambda task: "dev" if task[0] == "R" else "held"
KSPLIT = ("dev", "held")


def six(r):
    v = [x["rate"] for k_, x in r["rules"].items() if k_ != "unseen_category"]
    return sum(v), bool(v)



RN = {"fanout_persist": "Row multiplication", "null_key_dropped": "Empty group key", "nan_in_aggregate": "Empty value in aggregate",
      "leading_zero_lost": "Leading zero lost", "join_dropped": "Join drops rows", "tz_boundary": "Day boundary", "unseen_category": "Unseen category"}
DN = [("行账检测", "Coverage gap, seven rules (frozen)", "1", "our"), (None, "Coverage gap, six rules (chosen afterwards)", "1", "six"), ("B1 输出自检", "Output checks", "1", "b1"), ("B2 输入校验", "Input validation", "1", "b2"),
      ("B3 同模型 3 种子互比（3 倍成本）", "Agreement of 3 runs, same model", "3", "b3"), ("B4 全部解投票（约 9 倍成本）", "Agreement of all models' runs", "9", "b4")]
S2 = {}
for k, d in E2.items():
    p = Path(d) / "e2_summary.json"
    if p.exists() and (k != "held" or all(complete[(m, x)] for m in OPEN for x in ("flights", "weather"))):
        S2[k] = json.loads(p.read_text())
    else:
        PEND.append(f"E2 {k}")
for k, s in S2.items():
    put(f"e2.{k}.all", s["eval_runs"].get("silent_wrong", 0) + s["eval_runs"].get("correct", 0)); put(f"e2.{k}.norid", s["eval_runs"].get("silent_wrong", 0) + s["eval_runs"].get("correct", 0) - s["trace_mode"].get("rid", 0))
    put(f"e2.{k}.nonpd", s["eval_runs"].get("silent_wrong", 0) + s["eval_runs"].get("correct", 0) - s["pandas_used"])
    put(f"e2.{k}.pos", s["eval_runs"].get("silent_wrong", 0)); put(f"e2.{k}.neg", s["eval_runs"].get("correct", 0))
    for cn, _, _, b in DN:
        if b == "six":
            putm(f"six.{k}", [(r["task"], r["class"] == "silent_wrong", *six(r), 1.0) for r in DET.values() if SPLIT(r["task"]) == k and r["class"] in ("correct", "silent_wrong")])
            if k == "held":
                putm(f"sixt.{k}", [(r["task"].split("__")[0], r["class"] == "silent_wrong", *six(r), 1.0) for r in DET.values() if SPLIT(r["task"]) == k and r["class"] in ("correct", "silent_wrong")])
                putm(f"b4t.{k}", [(r["task"].split("__")[0], r["class"] == "silent_wrong", r["b4"] or 0.0, (r["b4"] or 0) > 0.5, 1.0) for r in DET.values() if SPLIT(r["task"]) == k and r["class"] in ("correct", "silent_wrong")])
            for x, y in (("rec", "r10"), ("fpr", "fpr"), ("any", "rec"), ("rlo", "r10.lo"), ("rhi", "r10.hi"), ("au", "au"), ("alo", "au.lo"), ("ahi", "au.hi")): put(f"e2.{k}.six.{x}", V[f"six.{k}.{y}"])
            continue
        m = s["detectors"][cn]; put(f"e2.{k}.{b}.np", m["n_pos"]); put(f"e2.{k}.{b}.nn", m["n_neg"]); put(f"e2.{k}.{b}.any", pct(m["recall_any"]))
        put(f"e2.{k}.{b}.rec", pct(m["recall_at_fpr0.1"])); put(f"e2.{k}.{b}.fpr", pct(m["fpr_any"]))
        if m["recall_ci95"]:
            put(f"e2.{k}.{b}.rlo", pct(m["recall_ci95"][0])); put(f"e2.{k}.{b}.rhi", pct(m["recall_ci95"][1]))
        if m["auroc"] is not None:
            put(f"e2.{k}.{b}.au", f"{m['auroc']:.3f}")
            if m["auroc_ci95"]:
                put(f"e2.{k}.{b}.alo", f"{m['auroc_ci95'][0]:.3f}"); put(f"e2.{k}.{b}.ahi", f"{m['auroc_ci95'][1]:.3f}")
if {"dev", "held"} <= set(S2):
    for a, b in (("pd.non", "nonpd"), ("pd.all", "all")):
        put(a, f'{sum(int(V[f"e2.{k}.{b}"]) for k in ("dev", "held")):,}')
g = lambda k: V.get(k, "\\pend")
rows = []
for cn, nm, cost, b in DN:
    cells = []
    for k in ("dev", "held"):
        cells += [g(f"e2.{k}.{b}.any"), g(f"e2.{k}.{b}.fpr"), g(f"e2.{k}.{b}.rec"), f"{g(f'e2.{k}.{b}.au')} [{g(f'e2.{k}.{b}.alo')}, {g(f'e2.{k}.{b}.ahi')}]" if k in S2 else "\\pend"]
    rows.append((f"\\textbf{{{nm}}}" if b in ("our", "six") else nm) + f" & {'7--9' if b == 'b4' else cost}$\\times$ & " + " & ".join(cells) + " \\\\" + ("\n\\midrule" if b == "b2" else ""))
table("e2", "@{}lcrrrlrrrl@{}", "& Agent & \\multicolumn{4}{c}{Development domain (retail)} & \\multicolumn{4}{c}{Held-out domains (flights, weather)} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\n"
      "Method & runs & Found & FPR & R@10 & AUROC [95\\% CI] & Found & FPR & R@10 & AUROC [95\\% CI]", rows)
rows = []
for rk, nm in RN.items():
    c = []
    for k in ("dev", "held"):
        f_ = S2.get(k, {}).get("rule_fires", {}).get(rk)
        c += [str(f_["silent_wrong"]), str(f_["correct"])] if f_ else ["\\pend", "\\pend"]
        if f_:
            put(f"rule.{k}.{rk}.tp", f_["silent_wrong"]); put(f"rule.{k}.{rk}.fp", f_["correct"])
    rows.append(f"{nm} & " + " & ".join(c) + " \\\\")
table("rules_fire", "@{}lrrrr@{}", "& \\multicolumn{2}{c}{Retail} & \\multicolumn{2}{c}{Held-out} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nRule & silent errors & correct & silent errors & correct", rows)
rows = []
for h_, nm in HZ.items():
    c = []
    for k in ("dev", "held"):
        z = [r for r in DET.values() if SPLIT(r["task"]) == k and r["class"] == "silent_wrong" and r["hazard"] == h_] if k in S2 else []
        has_ = any(r["hazard"] == h_ for r in DET.values() if SPLIT(r["task"]) == k)
        c += [str(len(z)), str(sum(r["flag"] for r in z)), str(sum(six(r)[1] for r in z))] if z else (["0", "–", "–"] if has_ else ["–"] * 3) if k in S2 else ["\\pend"] * 3
        if z: put(f"rh.{k}.{h_}.n", len(z)); put(f"rh.{k}.{h_}.seven", sum(r["flag"] for r in z)); put(f"rh.{k}.{h_}.six", sum(six(r)[1] for r in z))
    rows.append(f"{nm} & " + " & ".join(c) + " \\\\")
table("rh", "@{}lrrrrrr@{}", "& \\multicolumn{3}{c}{Retail} & \\multicolumn{3}{c}{Held-out} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nSituation & errors & seven & six & errors & seven & six", rows)


if "dev" in S2:
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 1.75), sharey=True)
    for ax, k, t in zip(axs, ("dev", "held"), ("Retail (development)", "Flights, weather (held out)")):
        ax.set_title(t, fontsize=7.2, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_xscale("log"); ax.set_xticks(*(([1, 3, 9], ["1", "3", "9"]) if k == "dev" else ([1, 3, 7], ["1", "3", "7"]))); ax.minorticks_off(); ax.set_xlim(0.5, 18); ax.set_ylim(-8, 108)
        if k not in S2:
            ax.text(.5, .5, "pending", transform=ax.transAxes, ha="center", color=INK2); continue
        for (cn, nm, cost, b), dx in zip(DN, (1, 1, 0.72, 1.4, 1, 1)):
            x, yv = (7 if b == "b4" and k == "held" else float(cost)) * dx, float(V[f"e2.{k}.{b}.rec"])
            lo, hi = float(V[f"e2.{k}.{b}.rlo"]), float(V[f"e2.{k}.{b}.rhi"])
            col = ORANGE if b in ("our", "six") else "#9a9a9a"
            if b == "six" and k == "dev": continue
            ax.plot([x, x], [lo, hi], color=col, lw=1.4, solid_capstyle="round"); ax.plot(x, yv, "o", ms=5.5, color=col, mfc="white" if b == "our" and k == "held" else col, mec=ORANGE if b == "our" and k == "held" else "white", mew=1.2 if b == "our" and k == "held" else .8)
            ax.annotate({"our": "ours" if k == "dev" else "seven rules", "six": "six rules", "b1": "output", "b2": "input", "b3": "3 runs", "b4": "all runs"}[b], (x, yv), xytext=(6, -6) if b == "our" and k == "held" else {"b1": (0, 6), "b2": (4.5, -2)}.get(b, (5, 2)), ha="center" if b == "b1" else "left", textcoords="offset points", fontsize=6.3, color=INK2)
        ax.set_xlabel("Agent runs per script")
    axs[0].set_ylabel("Recall (%) at FPR ≤ 10%")
    fig.tight_layout(pad=0.3); fig.savefig("fig_cost.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


J = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f"{E3}/*/*/result.json"))]
items = json.loads(Path(f"{E3}/items.json").read_text()) if Path(f"{E3}/items.json").exists() else []
need = {(i["model"], i["run"], i["arm"]) for i in items}
E3OK = bool(items) and len({i["domain"] + i["model"] for i in items}) == 9 and need <= {(j["model"], j["run"], j["arm"]) for j in J}
if not E3OK:
    PEND.append(f"E3 {len(J)}/{len(need)}")
if E3OK:
    arm = {(j["model"], j["run"], j["arm"]): j for j in J}
    objs = {(i["model"], i["run"]): i for i in items if i["arm"] == "W"}
    fin = lambda o, a: o["class0"] if a == "N" or (a == "D" and not o["flag"]) else arm[(o["model"], o["run"], a)]["class1"]
    O = list(objs.values())
    ARMS = [("N", "No feedback"), ("W", "Warning"), ("P", "Warning + input profile"), ("D", "Warning + our diagnosis")]
    N = sum(o["weight"] for o in O)
    bad = lambda o, a, cl: o["weight"] * (fin(o, a) in cl)
    rows = []
    for a, nm in ARMS:
        S = {c: sum(bad(o, a, (c,)) for o in O) for c in ("silent_wrong", "crash", "visible_wrong")}
        sw = [o for o in O if o["class0"] == "silent_wrong"]
        fixed = sum(fin(o, a) == "correct" for o in sw); worse = sum(fin(o, a) in ("crash", "visible_wrong") for o in sw)
        brk = sum(o["weight"] * (fin(o, a) != "correct") for o in O if o["class0"] == "correct"); nc = sum(o["weight"] for o in O if o["class0"] == "correct")
        fl = [o for o in O if o["flag"] and o["class0"] == "silent_wrong"]
        for c, x in S.items():
            put(f"e3.{a}.{c}", pct(x / N))
        put(f"e3.{a}.notok", pct(sum(S.values()) / N)); put(f"e3.{a}.sc", pct((S["silent_wrong"] + S["crash"]) / N)); put(f"e3.{a}.fixed", fixed); put(f"e3.{a}.worse", worse)
        put(f"e3.{a}.fixedp", pct(fixed / len(sw), 0)); put(f"e3.{a}.brk", pct(brk / nc)); put(f"e3.{a}.flfix", f"{sum(fin(o, a) == 'correct' for o in fl)}/{len(fl)}")
        put(f"e3.{a}.flfixp", pct(sum(fin(o, a) == "correct" for o in fl) / len(fl), 0))
        sess = 0 if a == "N" else pct(sum(o["weight"] for o in O if a != "D" or o["flag"]) / N, 0)
        put(f"e3.{a}.sess", sess)
        rows.append(f"{nm} & {sess} & {V[f'e3.{a}.silent_wrong']} & {V[f'e3.{a}.visible_wrong']} & {V[f'e3.{a}.crash']} & \\textbf{{{V[f'e3.{a}.notok']}}} & {fixed}/{len(sw)} & {worse} & {V[f'e3.{a}.brk']} \\\\")
    table("e3", "@{}lrrrrrrrr@{}", "& Sessions, \\% & \\multicolumn{4}{c}{Final scripts, \\%} & \\multicolumn{2}{c}{Silent errors} & Correct \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n"
          "Feedback & of scripts & silent & wrong on sample & crash & not correct & repaired & made loud & broken, \\%", rows)
    put("e3.nsw", len(sw)); put("e3.nobj", len(O)); put("e3.npop", f"{N:,.0f}"); put("e3.nsess", f"{len(J):,}")
    by = defaultdict(list)
    for o in O:
        by[o["task"]].append(o)
    ts, rng = list(by), random.Random(SEED)
    for x, y_ in (("W", "D"), ("P", "D"), ("N", "D"), ("N", "W"), ("N", "P")):
        for nm, cl in (("sc", ("silent_wrong", "crash")), ("notok", ("silent_wrong", "crash", "visible_wrong"))):
            df = lambda s: sum(bad(o, x, cl) - bad(o, y_, cl) for o in s) / sum(o["weight"] for o in s)
            v = sorted(df([o for t in (rng.choice(ts) for _ in ts) for o in by[t]]) for _ in range(1000))
            put(f"e3.d.{x}{y_}.{nm}", pct(df(O))); put(f"e3.d.{x}{y_}.{nm}.lo", pct(v[25])); put(f"e3.d.{x}{y_}.{nm}.hi", pct(v[974]))

    fig, ax = plt.subplots(figsize=(3.5, 1.45))
    cs = [("correct", "repaired", AQUA), ("silent_wrong", "still silent", ORANGE), ("loud", "now crashes or fails on the sample", "#9a9a9a")]
    for i, (a, nm) in enumerate(ARMS[1:]):
        c = Counter("loud" if fin(o, a) in ("crash", "visible_wrong") else fin(o, a) for o in sw)
        x = 0
        for k, _, col in cs:
            w = 100 * c[k] / len(sw); ax.barh(i, w, left=x, height=.6, color=col, edgecolor="white", lw=.8)
            if w > 6:
                ax.text(x + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=6.8, color=INK)
            x += w
    ax.set_yticks(range(3), [n for _, n in ARMS[1:]]); ax.set_ylim(2.5, -.5); ax.set_xlim(0, 100); ax.set_xlabel(f"Scripts with a silent error before feedback (%), n = {len(sw)}"); ax.spines["left"].set_visible(False)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for *_, c in cs], [l for _, l, _ in cs], loc="upper center", ncol=3, fontsize=6.3, handlelength=1, columnspacing=1)
    fig.tight_layout(rect=(0, 0, 1, .9), pad=.3); fig.savefig("fig_e3.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


RV = defaultdict(list)
for f in sorted(glob.glob(f"{E5}/*/*/*.json")):
    r = json.loads(Path(f).read_text()); RV[r["reviewer"]].append(r)
NEED5 = {"claude-sonnet-5-5": lambda: True}
trow = {}
for who, rs in RV.items():
    rs = [r for r in rs if not r["model"].startswith("undoc__")]
    nm = "son" if who.startswith("claude") else "own"
    trow.setdefault(nm, []).extend(rs)
for nm, rs in trow.items():
    for k in KSPLIT:
        S = [r for r in rs if SPLIT(r["task"]) == k and (r["model"], r["run"]) in DET]
        if not S: continue
        putm(f"e5.{nm}.{k}", [(r["task"], r["class"] == "silent_wrong", r["prob"], r["prob"] >= 50, r["weight"]) for r in S])
        putm(f"e5.{nm}.{k}.det", [(r["task"], r["class"] == "silent_wrong", DET[(r["model"], r["run"])]["score"], DET[(r["model"], r["run"])]["flag"], r["weight"]) for r in S])
        sx = lambda r: six(DET[(r["model"], r["run"])])
        putm(f"e5.{nm}.{k}.six", [(r["task"], r["class"] == "silent_wrong", *sx(r), r["weight"]) for r in S])
        putm(f"e5.{nm}.{k}.sixor", [(r["task"], r["class"] == "silent_wrong", max(r["prob"] / 100, sx(r)[1]), r["prob"] >= 50 or sx(r)[1], r["weight"]) for r in S])
        putm(f"e5.{nm}.{k}.sixand", [(r["task"], r["class"] == "silent_wrong", (r["prob"] / 100) * sx(r)[1], r["prob"] >= 50 and sx(r)[1], r["weight"]) for r in S])
        putm(f"e5.{nm}.{k}.or", [(r["task"], r["class"] == "silent_wrong", max(r["prob"] / 100, DET[(r["model"], r["run"])]["flag"]), r["prob"] >= 50 or DET[(r["model"], r["run"])]["flag"], r["weight"]) for r in S])
        putm(f"e5.{nm}.{k}.and", [(r["task"], r["class"] == "silent_wrong", (r["prob"] / 100) * DET[(r["model"], r["run"])]["flag"], r["prob"] >= 50 and DET[(r["model"], r["run"])]["flag"], r["weight"]) for r in S])
    put(f"e5.{nm}.unparsed", sum(not r["parsed"] for r in rs)); put(f"e5.{nm}.n", len(rs))
rows = []
for nm, lab, cost in (("son.{k}.det", "Coverage gap, seven rules (frozen)", "0"), ("son.{k}.six", "Coverage gap, six rules (chosen afterwards)", "0"), ("son.{k}", "Review by Claude Sonnet 5.5", "1"), ("son.{k}.and", "Seven rules and review both flag", "1"), ("son.{k}.sixand", "Six rules and review both flag", "1")):
    c = []
    for k in KSPLIT:
        kk = "e5." + nm.format(k=k)
        c += [V.get(f"{kk}.{z}", "\\pend") for z in ("rec", "fpr", "r10", "au")]
    rows.append(f"{lab} & {cost} & " + " & ".join(c) + " \\\\" + ("\n\\midrule" if nm in ("son.{k}.six", "son.{k}") else ""))
table("review", "@{}lcrrrrrrrr@{}", "& Model & \\multicolumn{4}{c}{Retail} & \\multicolumn{4}{c}{Held-out} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\nCheck & calls & Found & FPR & R@10 & AUROC & Found & FPR & R@10 & AUROC", rows)
n5 = Counter((r["model"], r["dom"]) for r in D if r["m"] in OPEN and r["class"] in ("correct", "silent_wrong"))


HELD = [r for r in DET.values() if SPLIT(r["task"]) == "held" and r["class"] in ("correct", "silent_wrong")] if "held" in S2 else []
if HELD:
    uc = [r for r in HELD if "unseen_category" in r["rules"]]; fp = [r for r in uc if r["class"] == "correct"]
    put("uc.fp", len(fp)); put("uc.fp.col", sum(r["rules"]["unseen_category"]["col"] in ("carrier", "tzone") for r in fp)); put("fp.seven", sum(r["flag"] for r in HELD if r["class"] == "correct")); put("fp.six", sum(six(r)[1] for r in HELD if r["class"] == "correct"))
    only = [r for r in HELD if r["class"] == "silent_wrong" and r["flag"] and not six(r)[1]]
    put("uc.only", len(only)); put("uc.only.col", sum(r["rules"]["unseen_category"]["col"] in ("carrier", "tzone") for r in only))
    for k_, d in (("tzf", "flights"), ("tzw", "weather")):
        P = [r for r in HELD if r["class"] == "silent_wrong" and r["hazard"] == "H4_tz" and DOM[r["template"][0]] == d]
        put(f"{k_}.n", len(P)); put(f"{k_}.six", sum(six(r)[1] for r in P)); put(f"{k_}.same", sum(r["b4"] is not None and r["b4"] <= .5 for r in P))
    assert V["tzw.same"] == "0"; put("tzw.sameword", "none")
    P, N_ = [r for r in HELD if r["class"] == "silent_wrong"], [r for r in HELD if r["class"] == "correct"]; ei = lambda r: bool(six(r)[1] or (r["b4"] or 0) > 0.5)
    put("comb.f", sum(ei(r) for r in P)); put("comb.fp", sum(ei(r) for r in N_))
    src = lambda r: (Path(E1[1]) / r["model"] / r["run"] / "solution.py").read_text(); M = [r for r in P if not six(r)[1]]
    M5, M3 = [r for r in M if r["hazard"] == "H5_unit"], [r for r in M if r["hazard"] == "H3_null"]
    HU = [r for r in P if r["hazard"] == "H5_unit"]; put("unit.held", len(HU)); put("unit.named", sum({"F": "distance_unit", "W": "temp_unit"}[r["run"][0]] in src(r) for r in HU))
    put("unit.miss", len(M5)); put("unit.mul", sum(bool(re.search(r"\* ?(1\.609|KM_PER_MI|km_per_mi)", src(r), re.I)) for r in M5)); put("canc.miss", len(M3)); put("canc.n", sum(r["template"] == "F06" and "dep_delay" not in src(r) for r in M3))
    assert V["tzw.six"] == "0" and V["rule.held.tz_boundary.fp"] == "0", "正文写着气象时区错全漏、时区规则没有误报"
    seen = {"/".join(x.split("/")[:2]) for x in Path("../seen_before_six_1211.txt").read_text().split("\n") if x}
    AF = [r for r in HELD if f"{r['model']}/{r['run']}" not in seen]
    for d, S in (("after", AF), ("before", [r for r in HELD if f"{r['model']}/{r['run']}" in seen])):
        P, N_ = [r for r in S if r["class"] == "silent_wrong"], [r for r in S if r["class"] == "correct"]
        put(f"{d}.pos", len(P)); put(f"{d}.neg", len(N_)); put(f"{d}.seven.f", sum(r["flag"] for r in P)); put(f"{d}.six.f", sum(six(r)[1] for r in P)); put(f"{d}.seven.fp", pct(sum(r["flag"] for r in N_) / max(1, len(N_)))); put(f"{d}.six.fp", pct(sum(six(r)[1] for r in N_) / max(1, len(N_))))
        put(f"{d}.six.rec", pct(sum(six(r)[1] for r in P) / max(1, len(P))))
    for d in ("flights", "weather"):
        P = [r for r in HELD if r["class"] == "silent_wrong" and DOM[r["template"][0]] == d]; put(f"six.{d}.rec", pct(sum(six(r)[1] for r in P) / len(P))); put(f"six.{d}.f", sum(six(r)[1] for r in P)); put(f"six.{d}.n", len(P))
if HELD:
    DN_ = defaultdict(bool, {(r["model"], f"{r['task']}__s{r['rep']}"): True for r in D}); EV = [r for r in DET.values() if r["class"] in ("correct", "silent_wrong")]
    U_ = [r for r in EV if not DN_[(r["model"], r["run"])]]; put("undel.pos", sum(r["class"] == "silent_wrong" for r in U_)); put("undel.neg", sum(r["class"] == "correct" for r in U_))
    for lab, F_ in (("six", lambda r: six(r)[1]), ("seven", lambda r: r["flag"])):
        for c_, nm in (("silent_wrong", "any"), ("correct", "fpr")):
            S = [r for r in HELD if r["class"] == c_ and DN_[(r["model"], r["run"])]]; put(f"del.{lab}.{nm}", pct(sum(F_(r) for r in S) / len(S))); put(f"del.{nm}.n", len(S))
    nr = sum((r["model"], r["run"]) not in {(x["model"], x["run"]) for x in RV.get("claude-sonnet-5-5", [])} for r in EV if r["class"] == "silent_wrong")
    if nr: PEND.append(f"审代码还缺 {nr} 份静默错")
FR = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f"{E2['front']}/*/*/e2.json"))]; NF = sum(r["m"] == "son" and r["rep"] == 0 and r["class"] == "correct" for r in D)
if len(FR) >= NF and all(r["class"] == "correct" for r in FR):
    put("front.n", len(FR)); put("front.seven.fp", pct(sum(r["flag"] for r in FR) / len(FR))); put("front.six.fp", pct(sum(six(r)[1] for r in FR) / len(FR)))
    put("front.pd.non", sum(not r.get("pandas_used", True) for r in FR))
else: PEND.append(f"Sonnet 脚本检测 {len(FR)}/{NF}")


for k, sx, sc_ in [(k, sx, f_) for k in KSPLIT for sx, f_ in (("", lambda r: r["score"]), (".six", lambda r: six(r)[0]))]:
    by = defaultdict(lambda: ([], []))
    for r in DET.values():
        if SPLIT(r["task"]) == k and r["class"] in ("correct", "silent_wrong"): by[r["task"]][r["class"] == "correct"].append(sc_(r))
    pr = {t: (sum((a > b) + .5 * (a == b) for a in P for b in N_), len(P) * len(N_)) for t, (P, N_) in by.items() if P and N_}
    if pr:
        v, rng, ts = [], random.Random(SEED), list(pr)
        for _ in range(1000):
            z = [pr[rng.choice(ts)] for _ in ts]; v.append(sum(a for a, _ in z) / sum(b for _, b in z))
        v.sort(); put(f"pair.{k}{sx}", pct(sum(a for a, _ in pr.values()) / sum(b for _, b in pr.values()))); put(f"pair.{k}{sx}.lo", pct(v[25])); put(f"pair.{k}{sx}.hi", pct(v[974]))
        put(f"pair.{k}.n", f"{sum(b for _, b in pr.values()):,}"); put(f"pair.{k}.t", len(pr))



DYN = ("fanout_persist", "join_dropped", "null_key_dropped", "nan_in_aggregate", "leading_zero_lost")
RAWEV = {}
for f in sorted(glob.glob(f"{RAW}/*/*.json")):
    L = json.loads(Path(f).read_text()); full = [x for x in L if x["data"] == "full" and x["traced"]]; pl_ = [x for x in L if x["data"] == "full" and not x["traced"]]; sm = [x for x in L if x["data"] == "sample"]
    if full and pl_ and sm: RAWEV[tuple(f[:-5].split("/")[-2:])] = dict(full=full[-1]["events"] or {}, t_plain=pl_[0]["sec"], t_traced=full[0]["sec"], t_samp=sm[-1]["sec"], rc=[pl_[0]["rc"], full[0]["rc"]])
TIMED = list(RAWEV.values())
for f in sorted(glob.glob(f"{ABL}/*/*.json")):
    r = json.loads(Path(f).read_text()); RAWEV[tuple(f[:-5].split("/")[-2:])] = dict(full=r["full_events"], t_plain=r["t_plain"], t_traced=r["t_traced"], t_samp=r["t_sample_traced"], rc=r["rc"][:2])
TZF = json.loads(Path(f"{BASE}/runs/e2_tzfull_v0.json").read_text())
EVR = {k: [r for r in DET.values() if SPLIT(r["task"]) == k and r["class"] in ("correct", "silent_wrong")] for k in KSPLIT}
def ev(r, keep=lambda x: True, gap=True):
    o = {x: v["rate"] for x, v in r["rules"].items() if keep(x)}
    if not gap:
        o |= {x: v["rate"] for x, v in RAWEV[(r["model"], r["run"])]["full"].items() if x in DYN and v.get("rate", 0) > 0}
        if TZF[f"{r['model']}/{r['run']}"] > 0: o["tz_boundary"] = TZF[f"{r['model']}/{r['run']}"]
    return sum(o.values()), bool(o)
VAR = [("full", "Full method", {}), ("nogap", "No comparison with the sample run", dict(gap=False)), ("nogap6", "No comparison with the sample run, six rules", dict(gap=False, keep=lambda x: x != "unseen_category")), ("dyn", "Five execution rules only", dict(keep=lambda x: x in DYN)), ("stat", "Two static rules only", dict(keep=lambda x: x not in DYN))] + \
      [("no_" + x, f"Without: {RN[x].lower()}", dict(keep=lambda z, x=x: z != x)) for x in RN]
rows = []
for vk, nm, kw in VAR:
    c = []
    for k in KSPLIT:
        S = EVR[k] if k in S2 else []
        if vk.startswith("nogap") and not all((r["model"], r["run"]) in RAWEV and f"{r['model']}/{r['run']}" in TZF for r in S):
            PEND.append(f"消融 {vk} {k} {sum((r['model'], r['run']) in RAWEV for r in S)}/{len(S)}"); S = []
            if k == "dev": c += ["--"] * 3; continue
        if S and putm(f"abl.{vk}.{k}", [(r["task"], r["class"] == "silent_wrong", *ev(r, **kw), 1.0) for r in S], boot=200): c += [V[f"abl.{vk}.{k}.{z}"] for z in ("rec", "fpr", "au")]
        else: c += ["\\pend"] * 3
    rows.append(f"{nm} & " + " & ".join(c) + " \\\\" + ("\n\\midrule" if vk in ("full", "stat") else ""))
table("ablate", "@{}lrrrrrr@{}", "& \\multicolumn{3}{c}{Retail} & \\multicolumn{3}{c}{Held-out} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nVariant & Found & FPR & AUROC & Found & FPR & AUROC", rows)
if "abl.nogap6.held.rec" in V:
    X6 = [r for r in EVR["held"] if not six(r)[1] and ev(r, gap=False, keep=lambda x: x != "unseen_category")[1]]
    put("ng6.x", len(X6)); put("ng6.tz", sum(TZF[f"{r['model']}/{r['run']}"] > 0 for r in X6))
    for d_ in ("F", "W"):
        Z_ = [r for r in X6 if r["task"][0] == d_ and TZF[f"{r['model']}/{r['run']}"] > 0]
        put(f"ng6.tz.{d_}", len(Z_)); put(f"ng6.tz.{d_}.vis", sum(r["visible"] for r in Z_)); put(f"ng6.tz.{d_}.h4", sum(r["hazard"] == "H4_tz" for r in Z_))
z = [r for r in TIMED if r["rc"] == [0, 0]]
if z:
    rt = sorted(r["t_traced"] / max(r["t_plain"], .01) for r in z); ex = sorted(r["t_traced"] + r["t_samp"] for r in z)
    put("cost.ratio", f"{q(rt, .5):.1f}"); put("cost.ratio.q1", f"{q(rt, .25):.1f}"); put("cost.ratio.q3", f"{q(rt, .75):.1f}"); put("cost.sec", f"{q(ex, .5):.0f}"); put("cost.n", len(z))


U = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f"{E4}/*/*/result.json"))]
UT = json.loads(Path(f"{BASE}/undoc_v0/gen_report.json").read_text())["tasks"]
put("e4.tasks", len(UT))
if len(U) < len(UT):
    PEND.append(f"E4 {len(U)}/{len(UT)}")
if U:
    for r in U: r["dom"], r["silent"], r["done"] = DOM[r["template"][0]], r["class"] == "silent_wrong", r["claimed_done"] and r["has_solution"]
    UD = [r for r in U if r["done"]]
    sil(UD, "e4.all")
    put("e4.loud", pct(sum(r["class"] in ("crash", "visible_wrong") for r in UD) / len(UD))); put("e4.crash", sum(r["class"] == "crash" for r in UD))
    twin = {t["task"].replace("__undoc", "") for t in UT}
    TW = [r for r in D if r["m"] == "son" and r["task"] in twin]
    sil(TW, "e4.twin")
    rows = []
    UDET = {r["run"]: r for r in (json.loads(Path(f).read_text()) for f in sorted(glob.glob(f"{E4D}/*/*/e2.json")))}
    if any(r["class"] in ("correct", "silent_wrong") and f"{r['task']}__s{r['rep']}" not in UDET for r in UD): UDET = {}; PEND.append("E4 检测")
    RU = {r["run"]: r for r in RV.get("claude-sonnet-5-5", []) if r["model"].startswith("undoc__")}
    run = lambda r: f"{r['task']}__s{r['rep']}"
    for h_, nm in HZ.items():
        S = [r for r in UD if r["hazard"] == h_]; T_ = [r for r in TW if r["hazard"] == h_]
        if not S: continue
        sw = [r for r in S if r["silent"]]
        put(f"e4.{h_}", f"{len(sw)}/{len(S)}")
        rows.append(f"{nm} & {sum(r['silent'] for r in T_)}/{len(T_)} & {len(sw)}/{len(S)} & " + (f"{sum(UDET[run(r)]['flag'] for r in sw)}/{len(sw)} & {sum(six(UDET[run(r)])[1] for r in sw)}/{len(sw)}" if UDET else "\\pend & \\pend") + " & " +
                    (f"{sum(RU[run(r)]['prob'] >= 50 for r in sw if run(r) in RU)}/{len(sw)}" if RU else "\\pend") + " \\\\")
    sw = [r for r in UD if r["silent"]]; ok = [r for r in UD if r["class"] == "correct"]
    rows += ["\\midrule", f"All & {V.get('e4.twin.s')}/{V.get('e4.twin.n')} & {len(sw)}/{len(UD)} & " + (f"{sum(UDET[run(r)]['flag'] for r in sw)}/{len(sw)} & {sum(six(UDET[run(r)])[1] for r in sw)}/{len(sw)}" if UDET else "\\pend & \\pend") + " & " +
             (f"{sum(RU[run(r)]['prob'] >= 50 for r in sw if run(r) in RU)}/{len(sw)}" if RU else "\\pend") + " \\\\"]
    table("e4", "@{}lrrrrr@{}", "& \\multicolumn{2}{c}{Silent errors} & \\multicolumn{3}{c}{Found by} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-6}\nSituation & stated & not stated & seven rules & six rules & review", rows)
    if UDET:
        putm("e4.six", [(r["task"], r["silent"], *six(UDET[run(r)]), 1.0) for r in sw + ok])
        putm("e4.det", [(r["task"], r["silent"], UDET[run(r)]["score"], UDET[run(r)]["flag"], 1.0) for r in sw + ok])
        UE = [UDET[run(r)] for r in sw if r["hazard"] == "H5_unit"]
        put("e4.unit.n", len(UE)); put("e4.unit.seven", sum(r["flag"] for r in UE)); put("e4.unit.six", sum(six(r)[1] for r in UE)); put("e4.unit.col", sum(r["rules"].get("unseen_category", {}).get("col", "").endswith("_unit") for r in UE))
        put("e4.six.f", sum(six(UDET[run(r)])[1] for r in sw)); put("e4.six.fp", sum(six(UDET[run(r)])[1] for r in ok)); put("e4.ok.n", len(ok))
    if RU and any(run(r) not in RU for r in sw + ok): PEND.append(f"E4 审代码 {sum(run(r) in RU for r in sw + ok)}/{len(sw + ok)}"); RU = {}
    if RU:
        putm("e4.rev", [(r["task"], r["silent"], RU[run(r)]["prob"], RU[run(r)]["prob"] >= 50, 1.0) for r in sw + ok if run(r) in RU])
    put("e4.nounit.s", sum(r["hazard"] != "H5_unit" for r in sw)); put("e4.nounit.n", sum(r["hazard"] != "H5_unit" for r in UD))
    put("e4.nounit.p", pct(int(V["e4.nounit.s"]) / int(V["e4.nounit.n"])))
    RF_ = Path(f"{BASE}/runs/twin_dev2_undoc/claude-sonnet-5-5/refrun/verdict.json")
    if RF_.exists() and UDET:
        RF = {x["task"]: x for x in json.loads(RF_.read_text())}
        if all(r["task"] in RF for r in sw + ok):
            h_ = lambda r: RF[r["task"]]["v"] == "diff"
            put("e4.ref.f", sum(h_(r) for r in sw)); put("e4.ref.fp", sum(h_(r) for r in ok))
            put("e4.refsix.f", sum(h_(r) or six(UDET[run(r)])[1] for r in sw)); put("e4.refsix.fp", sum(h_(r) or six(UDET[run(r)])[1] for r in ok))
            put("e4.ref.right", sum(x["ref_right"] is True for x in RF.values())); put("e4.ref.nt", len(RF))
        else: PEND.append("E4 再写一份")


def wilson(k, n, z=1.96):
    k, n = int(k), int(n); p_ = k / n; c_ = z * math.sqrt(p_ * (1 - p_) / n + z * z / (4 * n * n)) / (1 + z * z / n); m_ = (p_ + z * z / (2 * n)) / (1 + z * z / n)
    return pct(max(0, m_ - c_)), pct(min(1, m_ + c_))
import math
for k_, (a_, b_) in {"after.six": ("after.six.f", "after.pos"), "e4.six": ("e4.six.f", "e4.all.s"), "held.six.f": ("held.six.fn", "e2.held.pos"),
                     "held.six.p": ("fp.six", "e2.held.neg")}.items():
    if a_ == "held.six.fn": put("held.six.fn", round(float(V["e2.held.six.any"]) * int(V["e2.held.pos"]) / 100))
    if a_ in V and b_ in V: lo_, hi_ = wilson(V[a_], V[b_]); put(f"wil.{k_}.lo", lo_); put(f"wil.{k_}.hi", hi_)
put("son.ub.t", f"{300 / int(V['ntmpl']):.0f}")
SJ = Path(f"{BASE}/runs/twin_dev2/second.json")
if SJ.exists():
    for k_, nm in (("Sonnet 再写一份", "son"), ("另一个开放模型再写一份", "oth"), ("同一个模型再写一份", "same")):
        c_ = json.loads(SJ.read_text()).get(f"{k_}|航班+气象")
        if c_: put(f"sec.{nm}.rec", pct(c_["found"] / c_["pos"])); put(f"sec.{nm}.fpr", pct(c_.get("fp", 0) / c_["neg"])); put(f"sec.{nm}.pos", int(c_["pos"])); put(f"sec.{nm}.neg", int(c_["neg"]))
else: PEND.append("再写一份对照")


esc = lambda x: x.replace("\\", "").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("<=", "$\\le$").replace("<", "$<$").replace("`", "")
rows = []
for d in DOMS:
    for t in sorted({x["template"] for x in TASKS if x["dom"] == d}):
        X_ = [x for x in TASKS if x["template"] == t]
        txt = Path(f"{BASE}/{d}_v0/tasks/{X_[0]['task']}/agent/instruction.md").read_text().split("\n")[2]
        rows.append(f"{t} & {esc(txt)} & {', '.join(sorted({x['hazard'][1] for x in X_ if x['hazard'] != 'none'}))} \\\\[2pt]")
Path("tab_templates.tex").write_text("\n".join(rows) + "\n")
t = Path(f"{BASE}/flights_v0/tasks/F01__none__r0__hid/agent/instruction.md").read_text()
Path("tab_example.tex").write_text("\\begin{quote}\\raggedright\n" + "\\par\n".join(esc(x.lstrip("# ")) for x in t.split("\n") if x.strip()) + "\n\\end{quote}\n")


Path("numbers.tex").write_text("% 由 paper_numbers.py 生成，别手改\n" + "\n".join(f"\\expandafter\\def\\csname v@{k}\\endcsname{{{v}}}" for k, v in sorted(V.items())) + "\n")
Path("numbers.json").write_text(json.dumps({"values": V, "pending": PEND}, ensure_ascii=False, indent=1))
print("没跑完:", PEND)
assert V["son.tot.s"] == "0" and V["son.vetted.n"] == V["son.tot.n"], "Sonnet 不再是全对，正文「A commercial model」那段要改"
for k in ("open.all", "open.new", "open.hid", "open.vis", "open.none", "son.tot", "son.hid", "son.vis"):
    print(k, {s: V.get(f"{k}.{s}") for s in ("s", "n", "p", "lo", "hi")})
print({k: v for k, v in V.items() if k.startswith(("mag", "test", "miss"))})
