# MCP server that exposes the sandbox as the only tool of the commercial agent.
# Parameters are set at the top of the file; paths are relative to the repository root.
"""给 Claude Code 命令行用的最小 MCP 服务（stdio）：只有一个工具 bash，命令在 bwrap 沙箱里执行。由 run_frontier.py 起，不单独跑。
环境变量 SANDBOX_WS = 这次运行的工作目录（挂成 /work）。"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sandbox as S

WS = os.environ["SANDBOX_WS"]
TIMEOUT = 120
TOOL = {"name": "bash", "description": "Run a bash command in /work and return its exit code and output. Every call is a new subshell; files persist. No internet access.",
        "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}

def run(cmd):
    try:
        r = S.run(["bash", "-c", cmd], timeout=TIMEOUT, rw={WS: "/work"})
        rc, out = r.returncode, r.stdout
    except subprocess.TimeoutExpired as e:
        rc, out = -1, (e.output or "") + f"\n[timed out after {TIMEOUT} s]"
    if len(out) > 10000:
        out = out[:5000] + f"\n[... {len(out) - 10000} characters elided ...]\n" + out[-5000:]
    return f"<returncode>{rc}</returncode>\n<output>\n{out}\n</output>"

for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    k = m["method"]
    if k == "initialize":
        res = {"protocolVersion": m["params"].get("protocolVersion", "2024-11-05"), "capabilities": {"tools": {}}, "serverInfo": {"name": "box", "version": "1"}}
    elif k == "tools/list":
        res = {"tools": [TOOL]}
    elif k == "tools/call":
        res = {"content": [{"type": "text", "text": run(m["params"]["arguments"].get("command", ""))}]}
    else:
        res = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": res}) + "\n")
    sys.stdout.flush()
