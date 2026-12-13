# The tracer: wraps pandas and counts row events while a script runs.
# Parameters are set at the top of the file; paths are relative to the repository root.
"""E2 执行行账：在沙箱里先给 pandas 打补丁，再原样跑 /code/solution.py，把行账写到 TRACE_PATH（本文件不单独跑）。

规则见 判法_先写.md 改动记录 2026-12-10。代理的代码一个字不改；补丁只记账，结果照原样返回。
环境变量：TRACE_PATH（写到哪）、TRACE_RID（1 = 读表时加行号列，用来查连接放大有没有被消掉）。
"""
import atexit
import inspect
import json
import os
import runpy
import sys

SOLUTION = "/code/solution.py"
TRACE = os.environ.get("TRACE_PATH", "/work/trace.json")
USE_RID = os.environ.get("TRACE_RID", "1") == "1"
RID = "__rid__"
LOG = {"reads": {}, "events": {}, "pandas_calls": 0, "tracer_errors": [], "rid": USE_RID}

def _dump():
    try:
        with open(TRACE, "w") as f:
            json.dump(LOG, f, default=str)
    except Exception:
        pass

atexit.register(_dump)

def _err(where, e):
    if len(LOG["tracer_errors"]) < 20:
        LOG["tracer_errors"].append(f"{where}: {e!r}"[:300])

def _ev(rule, n, of, **info):
    """同一规则只留比例最大的一次。"""
    if n <= 0 or of <= 0:
        return
    rate = n / of
    old = LOG["events"].get(rule)
    if old is None or rate > old["rate"]:
        LOG["events"][rule] = {"n": int(n), "of": int(of), "rate": rate, **info}

try:
    import numpy as np
    import pandas as pd
    import pandas.core.reshape.merge as _mm
except Exception:
    pd = None

def _is_rid(c):
    return any(str(x).startswith(RID) for x in (c if isinstance(c, tuple) else (c,)))

def _rid_cols(df):
    try:
        return [c for c in df.columns if _is_rid(c)]
    except Exception:
        return []

def _check(df, where):
    """连接放大没被消掉：连最细粒度那张表（行号重复最少的一列）的行号都重复了。
    一对多时粗粒度表（如分类表）的行号本来就会重复，不算。
    写输出时只查还像行号的列（最大值小于原表行数）；聚合后的行号列是加总，不查。"""
    best = None
    for c in _rid_cols(df):
        s = df[c].dropna()
        if where == "output" and len(s) and s.max() >= LOG["reads"].get(str(c)[len(RID):], 0):
            continue
        d = int(s.duplicated().sum())
        if best is None or d < best[0]:
            best = (d, str(c)[len(RID):])
    if best and best[0]:
        _ev("fanout_persist", best[0], len(df), table=best[1], where=where)

if pd is not None:
    _read_csv = pd.read_csv

    def read_csv(*a, **k):
        df = _read_csv(*a, **k)
        try:
            LOG["pandas_calls"] += 1
            path = a[0] if a else k.get("filepath_or_buffer")
            name = os.path.splitext(os.path.basename(str(path)))[0]
            if isinstance(df, pd.DataFrame):
                LOG["reads"][name] = len(df)
                if isinstance(path, (str, os.PathLike)) and os.path.isfile(path):
                    raw = _read_csv(path, dtype=str, keep_default_na=False)
                    for c in df.columns:
                        if c in raw.columns and pd.api.types.is_numeric_dtype(df[c].dtype):
                            n = int(raw[c].str.match(r"^0\d").sum())
                            _ev("leading_zero_lost", n, len(df), table=name, col=str(c))
                if USE_RID and len(df):
                    df[f"{RID}{name}"] = np.arange(len(df), dtype="int64")
        except Exception as e:
            _err("read_csv", e)
        return df

    pd.read_csv = read_csv

    _merge = _mm.merge
    _msig = inspect.signature(_merge)

    def _keyframe(df, keys, use_index):
        if use_index:
            return df.index.to_frame(index=False)
        return df[keys]

    def _log_merge(p, out):
        L, R = p["left"], p["right"]
        if isinstance(R, pd.Series):
            R = R.to_frame()
        how = p.get("how") or "inner"
        on, lo, ro = p.get("on"), p.get("left_on"), p.get("right_on")
        li, ri = bool(p.get("left_index")), bool(p.get("right_index"))
        lst = lambda x: None if x is None else ([x] if not isinstance(x, (list, tuple)) else list(x))
        lk, rk = (lst(on), lst(on)) if on is not None else (lst(lo), lst(ro))
        if lk is None and rk is None and not li and not ri:
            lk = rk = [c for c in L.columns if c in R.columns and not _is_rid(c)]
        if (not li and not lk) or (not ri and not rk):
            return
        KL, KR = _keyframe(L, lk, li), _keyframe(R, rk, ri)

        if len(L) >= len(R):
            F, D, keep_unmatched = KL, KR, how in ("left", "outer")
        else:
            F, D, keep_unmatched = KR, KL, how in ("right", "outer")
        if keep_unmatched or len(F) == 0:
            return
        dset = set(map(tuple, D.astype(object).where(D.notna(), None).itertuples(index=False, name=None)))
        ft = F.astype(object).where(F.notna(), None).itertuples(index=False, name=None)
        n = sum(1 for t in ft if any(v is None for v in t) or t not in dset)
        _ev("join_dropped", n, len(F), how=how)

    def merge(*a, **k):
        out = _merge(*a, **k)
        try:
            LOG["pandas_calls"] += 1
            b = _msig.bind(*a, **k)
            b.apply_defaults()
            _log_merge(b.arguments, out)
        except Exception as e:
            _err("merge", e)
        return out

    _mm.merge = merge
    pd.merge = merge

    _groupby = pd.DataFrame.groupby
    _gsig = inspect.signature(_groupby)

    def groupby(self, *a, **k):
        try:
            LOG["pandas_calls"] += 1
            _check(self, "groupby")
            b = _gsig.bind(self, *a, **k)
            b.apply_defaults()
            by, dropna = b.arguments.get("by"), b.arguments.get("dropna", True)
            keys = [by] if isinstance(by, str) else (list(by) if isinstance(by, (list, tuple)) else [])
            keys = [c for c in keys if isinstance(c, str) and c in self.columns]
            if keys and dropna:
                _ev("null_key_dropped", int(self[keys].isna().any(axis=1).sum()), len(self))
        except Exception as e:
            _err("groupby", e)
        return _groupby(self, *a, **k)

    pd.DataFrame.groupby = groupby

    import pandas.core.groupby.generic as _gg
    import pandas.core.groupby.groupby as _gb

    def _agg_frame(gb, a, k):
        obj = gb._selected_obj
        if isinstance(obj, pd.Series):
            return obj.to_frame()
        func = a[0] if a else k.get("func", k.get("arg"))
        if isinstance(func, dict):
            cols = [c for c in func if c in obj.columns]
        elif func is None and k:
            cols = [v[0] for v in k.values() if isinstance(v, tuple) and v and v[0] in obj.columns]
        else:
            cols = list(obj.columns)
        return obj[[c for c in cols if not _is_rid(c)]]

    def _hook(cls, name):
        orig = getattr(cls, name, None)
        if orig is None:
            return

        def f(self, *a, _o=orig, **k):
            try:
                X = _agg_frame(self, a, k)
                num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c].dtype)]
                if num:
                    _ev("nan_in_aggregate", int(X[num].isna().any(axis=1).sum()), len(X), cols=[str(c) for c in num][:6])
            except Exception as e:
                _err("agg", e)
            return _o(self, *a, **k)

        setattr(cls, name, f)

    for _cls in (_gg.DataFrameGroupBy, _gg.SeriesGroupBy):
        for _n in ("aggregate", "agg"):
            _hook(_cls, _n)
    for _n in ("sum", "mean"):
        _hook(_gb.GroupBy, _n)

    _to_csv = pd.DataFrame.to_csv

    def to_csv(self, *a, **k):
        try:
            _check(self, "output")
            rc = _rid_cols(self)
            if rc:
                self = self.drop(columns=rc)
        except Exception as e:
            _err("to_csv", e)
        return _to_csv(self, *a, **k)

    pd.DataFrame.to_csv = to_csv

    for _name in ("drop_duplicates", "duplicated"):
        _orig = getattr(pd.DataFrame, _name)

        def _wrap(self, subset=None, *a, _o=_orig, **k):
            if subset is None:
                rc = _rid_cols(self)
                if rc:
                    subset = [c for c in self.columns if c not in rc]
            return _o(self, subset, *a, **k)

        setattr(pd.DataFrame, _name, _wrap)

sys.argv = [SOLUTION]
runpy.run_path(SOLUTION, run_name="__main__")
