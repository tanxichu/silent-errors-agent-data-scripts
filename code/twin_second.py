# Second implementation from saved outputs: Claude run, another open-weight model, another run (Section 8).
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
OUTS = {"retail": f"{BASE}/runs/e2_v0", "held": f"{BASE}/runs/e2_d23_v0", "sonnet": f"{BASE}/runs/e2_frontier_v0"}
OUT_JSON = f"{BASE}/runs/twin_dev2/second.json"

import json, os, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench as B
import twin_run as TR

al, res, miss = TR.scripts(), {}, 0
cnt = defaultdict(lambda: defaultdict(float))
for t, its in al.items():
    o = []
    for s, it in its:
        x = TR.read(Path(OUTS[s]) / it["model"] / it["run"] / "out_full.csv")
        if x is None: miss += 1; continue
        o.append((s, it, x))
    T = B.TEMPLATES[its[0][1]["template"]]
    for i, (s, it, x) in enumerate(o):
        if s == "sonnet": continue
        by = defaultdict(list)
        for j, (s2, it2, y) in enumerate(o):
            if i == j: continue
            k = "Sonnet 再写一份" if s2 == "sonnet" else "同一个模型再写一份" if it2["model"] == it["model"] else "另一个开放模型再写一份"
            by[k].append(TR.differ(x, y, T)[0] > 0)
        for k, v in by.items():
            g = "零售" if s == "retail" else "航班+气象"
            for gg in (g, "合计"):
                c = cnt[(k, gg)]; p = it["class"] == "silent_wrong"
                c["pos" if p else "neg"] += 1; c["found" if p else "fp"] += sum(v) / len(v)
print("缺结果的脚本", miss)
for k, c in sorted(cnt.items()):
    res["|".join(k)] = dict(c); print(*k, f"找到 {c['found']:.1f}/{c['pos']:.0f} = {c['found'] / max(c['pos'], 1):.1%}  误报 {c['fp']:.1f}/{c['neg']:.0f} = {c['fp'] / max(c['neg'], 1):.1%}")
Path(OUT_JSON).write_text(json.dumps(res, ensure_ascii=False, indent=1))
