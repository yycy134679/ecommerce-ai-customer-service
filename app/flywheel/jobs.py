"""固定作业名执行器，不接收 shell 文本。"""

import subprocess
import sys
import threading
from pathlib import Path

COMMANDS = {
    name: [sys.executable, "-m", "scripts.ch09", name]
    for name in (
        "cost-report",
        "eval-flywheel",
        "calibrate-confidence",
        "flywheel",
        "refresh-suggestions",
    )
}


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.states = {}

    def start(self, name, confirmed=False):
        if name not in COMMANDS:
            raise ValueError("未知作业")
        if (
            name in {"eval-flywheel", "calibrate-confidence", "refresh-suggestions"}
            and not confirmed
        ):
            raise ValueError("请先确认真实模型调用")
        with self.lock:
            if self.states.get(name, {}).get("running"):
                raise ValueError("作业正在运行")
            state = {"running": True, "status": "running", "logs": []}
            self.states[name] = state

        def run():
            try:
                process = subprocess.Popen(
                    COMMANDS[name],
                    cwd=Path(__file__).resolve().parents[2],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                for line in process.stdout:
                    with self.lock:
                        state["logs"] = [*state["logs"], line.rstrip()][-60:]
                code = process.wait()
                state.update(
                    running=False,
                    status="completed" if code == 0 else "failed",
                    exit_code=code,
                )
            except Exception as exc:
                state.update(running=False, status="failed", logs=[type(exc).__name__])

        threading.Thread(target=run, daemon=True).start()
        return state.copy()

    def snapshot(self):
        with self.lock:
            return {
                key: {**value, "logs": list(value["logs"])}
                for key, value in self.states.items()
            }
