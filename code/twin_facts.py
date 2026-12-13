# Profile of how the complete data differ from the sample (input of the informed second implementation).
# Parameters are set at the top of the file; paths are relative to the repository root.
"""完整数据和样本的差别清单（通用画像，不看说明、不看脚本、不知道隐患名单）。twin_author_open.py 用；单独跑时打印几道题的清单。
跑法：python code/twin_facts.py
每条 = 一种「完整数据里有、样本里一次也没有」的情况：表、列、说明、行数、最多 3 行原文。"""

DEMO = ["R01__H5_unit__r0.1__hid__undoc", "W02__H4_tz__r0.1__hid__undoc", "W02__H1_dup__r0.1__hid__undoc", "F02__H2_orphan__r0.1__hid__undoc", "R05__H6_zero__r0.1__hid__undoc", "W03__H3_null__r0.1__hid__undoc", "R02__H7_scd__r0.1__hid__undoc"]
ROOT = "data/undoc_v0"
LOW_CARD = 20
MAX_SHAPES = 8
TOP_REPEAT = 0.002

import itertools
import re
from pathlib import Path

import polars as pl

def shape(s: pl.Series) -> pl.Series:
    """数字开头是不是 0 单独记：'02134' → '0 9999'。"""
    x = s.str.replace_all(r"[A-Z]+", "A").str.replace_all(r"[a-z]+", "a")
    lead = x.str.contains(r"^0\d")
    x = x.str.replace_all(r"\d", "9")
    return pl.select(pl.when(pl.lit(lead)).then(pl.lit("0-leading ") + pl.lit(x)).otherwise(pl.lit(x))).to_series()

def is_num(s):
    v = s.filter(s != "").head(2000)
    return len(v) > 0 and v.cast(pl.Float64, strict=False).null_count() == 0

def is_ts(s):
    v = s.filter(s != "").head(50)
    return len(v) > 0 and v.str.contains(r"^\d{4}-\d\d-\d\dT\d\d:\d\d").all()

def facts(sample: dict, full: dict) -> list[dict]:
    out = []

    def add(tab, cols, what, mask):
        n = int(mask.sum())
        if n:
            ex = full[tab].filter(mask).head(3)
            out.append({"table": tab, "columns": cols, "what": what, "rows": n, "of": full[tab].height, "examples": [",".join(r) for r in ex.rows()]})

    for tab, F in full.items():
        S = sample[tab]
        for c in F.columns:
            f, s = F[c], S[c]
            if not (s == "").any():
                add(tab, [c], "empty cell; the sample has no empty cell in this column", f == "")
            nz = f.filter(f != "")
            if not len(nz): continue
            if nz.n_unique() <= LOW_CARD:
                seen = set(s.to_list())
                new = sorted(set(nz.to_list()) - seen)
                if new:
                    add(tab, [c], f"new value(s) {new[:10]}; the sample has only {sorted(seen)[:8]}", f.is_in(new))
                continue
            if is_num(f) and is_num(s):
                lead = f.str.contains(r"^0\d")
                if not s.str.contains(r"^0\d").any():
                    add(tab, [c], "number written with a leading 0; the sample has none", lead)
                x, xs = f.cast(pl.Float64, strict=False), s.cast(pl.Float64, strict=False)
                lo, hi = xs.min(), xs.max()
                far = f.filter(((x < lo - (hi - lo) / 2) | (x > hi + (hi - lo) / 2)).fill_null(False))
                if len(far) and not c.endswith("_id"):
                    for v, k in far.value_counts(sort=True).head(3).rows():
                        if k / F.height >= TOP_REPEAT and k >= 20:
                            add(tab, [c], f"the single value {v} occurs very often and lies outside the range of the sample ({lo} to {hi})", f == v)
                continue
            if is_ts(f):
                oS, oF = (z.str.extract(r"(Z|[+-]\d\d:\d\d)$").fill_null("no offset") for z in (s, f))
                off = sorted(set(oF.to_list()) - set(oS.to_list()))
                if off:
                    add(tab, [c], f"time written with offset {off}; the sample has only {sorted(set(oS.to_list()))}", oF.is_in(off))
                hS, hF = s.str.slice(11, 2), f.str.slice(11, 2)
                new = sorted(set(hF.filter(f != "").to_list()) - set(hS.to_list()))
                if new:
                    add(tab, [c], f"hour of day (as written) in {new}; the sample has no such hour", hF.is_in(new))
                continue
            shF, shS = shape(f), set(shape(s).to_list())
            if shF.n_unique() <= MAX_SHAPES:
                for v in sorted(set(shF.filter(f != "").to_list()) - shS):
                    add(tab, [c], f"text of the form {v!r}; not in the sample", shF == v)
            else:
                lead = f.str.contains(r"^0")
                if not s.str.contains(r"^0").any():
                    add(tab, [c], "text that starts with 0; the sample has none", lead)

        uniq1 = [c for c in F.columns if S[c].n_unique() == S.height and S.height > 20 and not is_ts(F[c])]
        for c in uniq1:
            if len(F[c].filter(F[c] != "")):
                add(tab, [c], "the same value in more than one row; unique in the sample", F[c].is_duplicated() & (F[c] != ""))
        for a, b in itertools.combinations([c for c in F.columns if c not in uniq1], 2):
            if not uniq1 and S.select(a, b).is_duplicated().sum() == 0 and S.height > 20:
                d = F.select(a, b).is_duplicated()
                if 0 < d.sum() < 0.3 * F.height and (is_ts(F[a]) or is_ts(F[b]) or a.endswith("_id") and b.endswith(("_no", "_id", "_from"))):
                    add(tab, [a, b], "the same pair of values in more than one row; unique in the sample", d)

        for c in F.columns:
            for o in full:
                if o != tab and c in full[o].columns and sample[o][c].n_unique() >= 0.9 * sample[o].height:
                    if S[c].filter(S[c] != "").is_in(sample[o][c].to_list()).all():
                        add(tab, [c], f"value without a row in {o}; in the sample every value has one", ~F[c].is_in(full[o][c].to_list()) & (F[c] != ""))
    return out

def load(d):
    return {f.stem: pl.read_csv(f, infer_schema=False).with_columns(pl.all().fill_null("")) for f in sorted(Path(d).glob("*.csv"))}

def text(fs):
    L = []
    for i, f in enumerate(fs, 1):
        L.append(f"{i}. Table {f['table']}, column {' + '.join(f['columns'])}: {f['what']}. {f['rows']} of {f['of']} rows. For example:\n" + "\n".join("   " + e for e in f["examples"]))
    return "\n".join(L)

if __name__ == "__main__":
    for t in DEMO:
        d = Path(ROOT) / "tasks" / t
        print("#####", t); print(text(facts(load(d / "agent/sample"), load(d / "hidden/full"))))
