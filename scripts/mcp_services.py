"""用同一个项目环境管理本地两个 MCP 进程。"""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SERVERS = {"logistics": "mcp_servers.logistics", "aftersales": "mcp_servers.aftersales"}


def running(pid, module):
    if not pid:
        return False
    command = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    return f"-m {module}" in command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["up", "down", "status"])
    parser.add_argument("server", choices=["all", *SERVERS], nargs="?", default="all")
    args = parser.parse_args()
    directory = ROOT / "log"
    directory.mkdir(exist_ok=True)
    for name, module in SERVERS.items():
        if args.server != "all" and args.server != name:
            continue
        pid_file = directory / f"mcp-{name}.pid"
        try:
            pid = int(pid_file.read_text().strip())
        except (FileNotFoundError, ValueError):
            pid = 0
        alive = running(pid, module)
        if args.action == "up" and not alive:
            with (directory / f"mcp-{name}.log").open("ab") as log:
                process = subprocess.Popen([sys.executable, "-m", module], cwd=ROOT, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=log, start_new_session=True)
            pid_file.write_text(str(process.pid))
            time.sleep(.3)
            if process.poll() is not None:
                raise SystemExit(f"{name} 启动失败，请检查 log/mcp-{name}.log")
            pid, alive = process.pid, True
        elif args.action == "down" and alive:
            os.kill(pid, signal.SIGTERM)
            for _ in range(50):
                if not running(pid, module):
                    break
                time.sleep(.1)
            alive = running(pid, module)
            if not alive:
                pid_file.write_text("0")
        print(f"{name}: {'运行中' if alive else '已停止'} pid={pid if alive else '-'}")


if __name__ == "__main__":
    main()
