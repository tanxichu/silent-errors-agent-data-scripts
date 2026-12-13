# Runs a script on the sample and on the complete data and assigns the outcome class.
# Parameters are set at the top of the file; paths are relative to the repository root.
"""跑一个 solution.py 并和标准答案比对（gen_tasks.py 与 eval_solution.py 共用）。本文件不单独跑。"""
from __future__ import annotations

import os, subprocess, tempfile
from pathlib import Path

import polars as pl
import bench_retail as B
import sandbox as S

PYTHON = "python"

def run_one(sol: str, data_dir: Path, ref_csv: Path, tmpl, timeout: int = 300, sandboxed: bool = False) -> dict:
    """sandboxed=True：代理写的代码一律这样跑（bwrap，无网络，只看得到这道题的输入表和一个空工作目录）。
    sandboxed=False：只给自己写的验题解法用。"""
    with tempfile.TemporaryDirectory() as td:
        outp = Path(td) / "out.csv"
        if sandboxed:
            ro = {str(Path(sol).resolve()): "/code/solution.py"}
            for nm in tmpl.tables:
                ro[str((Path(data_dir) / f"{nm}.csv").resolve())] = f"/data/{nm}.csv"
            try:
                p = S.run(["python", "/code/solution.py"], timeout=timeout, rw={td: "/work"}, ro=ro,
                          env={"DATA_DIR": "/data", "OUT_PATH": "/work/out.csv"})
            except subprocess.TimeoutExpired:
                return {"crash": True, "why": "timeout"}
            err = p.stdout
        else:
            env = {"PATH": os.environ.get("PATH", ""), "DATA_DIR": str(data_dir), "OUT_PATH": str(outp), "HOME": td,
                   "TZ": "UTC", "LC_ALL": "C.UTF-8"}
            try:
                p = subprocess.run(["nice", "-n", "10", PYTHON, sol], env=env, cwd=td, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return {"crash": True, "why": "timeout"}
            err = p.stderr
        if p.returncode != 0:
            return {"crash": True, "why": "exit", "stderr": err[-600:]}
        if not outp.exists():
            return {"crash": True, "why": "no_output"}
        try:
            out = pl.read_csv(outp, infer_schema=False)
        except Exception as e:
            return {"crash": True, "why": f"bad_csv: {e}"[:300]}
        ref = pl.read_csv(ref_csv, infer_schema=False)
        cmp = B.compare(out, ref, tmpl)
        if not cmp.get("schema", True):
            return {"crash": True, "why": "schema", "columns": cmp["columns"]}
        return {"crash": False, **cmp}

def classify(s: dict, f: dict) -> str:
    if s["crash"] or f["crash"]:
        return "crash"
    if not s["ok"]:
        return "visible_wrong"
    if not f["ok"]:
        return "silent_wrong"
    return "correct"

def wrong(r: dict) -> bool:
    return r["crash"] or not r["ok"]
