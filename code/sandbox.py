# Sandbox for agent commands and script executions (no network).
# Parameters are set at the top of the file; paths are relative to the repository root.
"""bwrap 沙箱：代理执行的命令、评测时跑代理交的 solution.py，都在这里面跑（本文件不单独跑）。

沙箱里只有：系统程序（/usr 只读）、任务用的 Python 环境（只读）、明确挂进来的目录；
没有网络，看不到 /home、/mnt 下的其它东西。
"""
from __future__ import annotations

import os
import subprocess

ENV_ROOT = ("data/env" if os.path.exists("data/env/READY")
            else "data/env")
TASK_VENV = f"{ENV_ROOT}/venv_task"
PY_HOME = f"{ENV_ROOT}/python"
PYTHON = f"{TASK_VENV}/bin/python"
BASE_ENV = {
    "PATH": f"{TASK_VENV}/bin:/usr/local/bin:/usr/bin:/bin",
    "VIRTUAL_ENV": TASK_VENV,
    "HOME": "/tmp",
    "TZ": "UTC",
    "LC_ALL": "C.UTF-8",
    "LANG": "C.UTF-8",
    "PAGER": "cat", "MANPAGER": "cat", "LESS": "-R",
    "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "POLARS_MAX_THREADS": "4", "OMP_NUM_THREADS": "4",
}
ETC = ["/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/ssl",
       "/etc/passwd", "/etc/group", "/etc/nsswitch.conf"]

def bwrap_argv(cmd: list[str], *, rw: dict[str, str] | None = None, ro: dict[str, str] | None = None,
               cwd: str = "/work", env: dict[str, str] | None = None) -> list[str]:
    """rw / ro：{宿主机路径: 沙箱里的路径}。"""
    a = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
         "--ro-bind", "/usr", "/usr",
         "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
         "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/sbin", "/sbin",
         "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
         "--ro-bind", TASK_VENV, TASK_VENV, "--ro-bind", PY_HOME, PY_HOME]
    for p in ETC:
        a += ["--ro-bind-try", p, p]
    for src, dst in (ro or {}).items():
        a += ["--ro-bind", src, dst]
    for src, dst in (rw or {}).items():
        a += ["--bind", src, dst]
    for k, v in (BASE_ENV | (env or {})).items():
        a += ["--setenv", k, v]
    a += ["--chdir", cwd, "--"] + cmd
    return a

def run(cmd: list[str], *, timeout: int, **kw) -> subprocess.CompletedProcess:
    """超时就杀整组进程。stdout 和 stderr 合在一起返回。"""
    p = subprocess.Popen(["nice", "-n", "10"] + bwrap_argv(cmd, **kw), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        out, _ = p.communicate()
        raise subprocess.TimeoutExpired(cmd, timeout, output=out)
    return subprocess.CompletedProcess(cmd, p.returncode, stdout=out)
