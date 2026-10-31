from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import uvicorn
from httpx_sse import connect_sse
from sqlalchemy import func, select

from app.config import load_settings
from app.db.base import Base
from app.db.database import Database
from app.db.models import KnowledgeChunk
from app.factory import create_app


ROOT = Path(__file__).resolve().parents[1]
SHANGHAI = ZoneInfo("Asia/Shanghai")
DEFAULT_PORT = 18041


def resolve_run_dir(value: str | None, run_id: str | None) -> Path:
    if value:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
    else:
        identifier = run_id or datetime.now(SHANGHAI).strftime("%Y%m%d-%H%M%S")
        path = ROOT / "data" / "dialogue-acceptance" / identifier
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_groups(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_absolute():
        source = ROOT / source
    payload = json.loads(source.read_text(encoding="utf-8"))
    groups = payload.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"组定义缺少 groups：{source}")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in groups:
        identifier = str(item.get("id") or "").strip()
        turns = item.get("turns")
        if not identifier or identifier in seen:
            raise ValueError(f"组编号为空或重复：{identifier}")
        if not isinstance(turns, list) or not turns or not all(
            isinstance(turn, str) and turn.strip() for turn in turns
        ):
            raise ValueError(f"组 {identifier} 的 turns 必须是非空字符串列表")
        seen.add(identifier)
        result.append({
            "id": identifier,
            "title": str(item.get("title") or identifier),
            "turns": turns,
        })
    return result


def langfuse_base(settings) -> str | None:
    if not settings.langfuse_public_key or not settings.langfuse_secret_key.get_secret_value():
        return None
    return (settings.langfuse_base_url or "http://127.0.0.1:3000").rstrip("/")


def knowledge_row_count(settings) -> int:
    database = Database(settings.database_url)
    with database.session() as session:
        count = session.scalar(select(func.count()).select_from(KnowledgeChunk))
    database.engine.dispose()
    return int(count or 0)


def preflight(port: int, expect_running: bool) -> None:
    settings = load_settings()
    print(
        f"model={settings.llm_model} reasoning={settings.llm_reasoning_effort} "
        f"intent={settings.intent_backend} intent_model={settings.intent_model or settings.llm_model} "
        f"embedding={settings.embedding_model} rerank={settings.rerank_model}",
        flush=True,
    )
    result = subprocess.run(
        [sys.executable, "-m", "scripts.mcp_services", "status"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(result.stdout.strip(), flush=True)
    if result.returncode != 0 or "已停止" in result.stdout:
        raise SystemExit(f"MCP 服务未就绪：{result.stderr.strip() or result.stdout.strip()}")

    base = langfuse_base(settings)
    if base is not None:
        response = httpx.get(f"{base}/api/public/health", timeout=5.0, trust_env=False)
        response.raise_for_status()
        print(f"langfuse={base}", flush=True)

    rows = knowledge_row_count(settings)
    if rows <= 0:
        raise SystemExit("知识库没有可复制的知识块")
    print(f"knowledge_rows={rows}", flush=True)

    url = f"http://127.0.0.1:{port}"
    if expect_running:
        response = httpx.get(url, timeout=5.0, trust_env=False)
        response.raise_for_status()
        print(f"acceptance_server={url}", flush=True)
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise SystemExit(f"端口 {port} 不可用：{exc}") from exc
    print(f"port={port} available", flush=True)


def copy_knowledge_rows(settings, target: Database) -> int:
    source = Database(settings.database_url)
    with source.session() as session:
        rows = [
            {column.name: getattr(item, column.name) for column in KnowledgeChunk.__table__.columns}
            for item in session.scalars(select(KnowledgeChunk))
        ]
    source.engine.dispose()
    with target.session() as session:
        if session.scalars(select(KnowledgeChunk).limit(1)).first() is None:
            session.add_all(KnowledgeChunk(**row) for row in rows)
            session.commit()
    return len(rows)


def serve(run_dir: Path, port: int) -> None:
    live = load_settings()
    settings = live.model_copy(
        update={
            "database_url": f"sqlite+pysqlite:///{run_dir / 'business.sqlite'}",
            "checkpoint_path": run_dir / "checkpoints.sqlite",
            "knowledge_dir": run_dir / "knowledge",
            "flywheel_dir": run_dir / "flywheel",
            "rag_eval_dir": run_dir / "rag-eval",
        }
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.database.engine)
    rows = copy_knowledge_rows(live, app.state.database)
    print(
        f"run_dir={run_dir} knowledge_rows={rows} langfuse={langfuse_base(live) or 'off'} port={port}",
        flush=True,
    )
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)


def now_ms() -> float:
    return round(time.time() * 1000, 3)


def collect(client: httpx.Client, base: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    started = now_ms()
    events: list[dict[str, Any]] = []
    with connect_sse(client, "POST", f"{base}{path}", json=payload) as stream:
        stream.response.raise_for_status()
        for item in stream.iter_sse():
            events.append({
                "event": item.event,
                "t": now_ms(),
                "data": json.loads(item.data),
            })
    return {"started": started, "ended": now_ms(), "events": events}


def summarize(turn: dict[str, Any]) -> dict[str, Any]:
    events = turn["events"]
    tokens = [event for event in events if event["event"] == "token"]
    sources = [event["data"].get("sources") or [] for event in events if event["event"] == "sources"]
    actions = [event["data"].get("items") or [] for event in events if event["event"] == "actions"]
    interrupt = next((event["data"] for event in events if event["event"] == "interrupt"), None)
    return {
        "started": turn["started"],
        "ended": turn["ended"],
        "seconds": round((turn["ended"] - turn["started"]) / 1000, 3),
        "text": "".join(event["data"].get("content", "") for event in tokens),
        "token_chunks": len(tokens),
        "first_token": tokens[0]["t"] if tokens else None,
        "last_token": tokens[-1]["t"] if tokens else None,
        "tools": [
            {
                "event": event["event"],
                "name": event["data"].get("name"),
                "label": event["data"].get("label"),
                "ok": event["data"].get("ok"),
                "status": event["data"].get("status"),
                "args": event["data"].get("args"),
                "t": event["t"],
            }
            for event in events
            if event["event"] in {"tool_start", "tool_end"}
        ],
        "sources": [
            {
                "count": len(items),
                "citations": [item.get("citation") for item in items if isinstance(item, dict)],
                "ids": [item.get("id") for item in items if isinstance(item, dict)],
            }
            for items in sources
        ],
        "actions": actions,
        "interrupt": interrupt,
        "error": next((event["data"] for event in events if event["event"] == "error"), None),
        "done": next((event["data"] for event in events if event["event"] == "done"), None),
        "names": [event["event"] for event in events],
    }


def choose_order(interrupt: dict[str, Any], history_text: str) -> str | None:
    orders = interrupt.get("orders") or []
    mentioned = set(re.findall(r"\d{4,32}", history_text))
    for item in orders:
        if str(item.get("order_id")) in mentioned:
            return str(item["order_id"])
    for product in ("猫砂盆", "饮水机", "猫粮"):
        if product in history_text:
            match = next((item for item in orders if product in str(item.get("product_name") or "")), None)
            if match is not None:
                return str(match["order_id"])
    return str(orders[0]["order_id"]) if orders else None


def run_group(client: httpx.Client, base: str, group: dict[str, Any], run_id: str) -> dict[str, Any]:
    session = f"dialog-{group['id'].lower()}-{run_id}"
    records: list[dict[str, Any]] = []
    for index, text in enumerate(group["turns"]):
        raw = collect(client, base, "/chat/stream", {"session_id": session, "message": text})
        summary = summarize(raw)
        records.append({
            "kind": "text",
            "turn": index + 1,
            "request": text,
            "summary": summary,
            "events": raw["events"],
        })
        interrupt = summary["interrupt"]
        if not interrupt:
            continue
        kind = interrupt.get("kind")
        if kind == "confirm_ticket":
            payload = {
                "session_id": session,
                "confirmation_id": interrupt["confirmation_id"],
                "confirmed": False,
            }
            action = collect(client, base, "/api/actions/resume", payload)
            records.append({
                "kind": "cancel",
                "turn": index + 1,
                "request": payload,
                "summary": summarize(action),
                "events": action["events"],
            })
            continue
        if kind == "select_order":
            chosen = choose_order(interrupt, " ".join(group["turns"][:index + 1]))
            if chosen is None:
                raise RuntimeError(f"组 {group['id']} 第 {index + 1} 轮的选单没有订单")
            payload = {"session_id": session, "order_id": chosen}
            action = collect(client, base, "/api/actions/resume", payload)
            records.append({
                "kind": "select",
                "turn": index + 1,
                "request": payload,
                "summary": summarize(action),
                "events": action["events"],
            })
            continue
        raise RuntimeError(f"组 {group['id']} 第 {index + 1} 轮出现未知暂停：{kind}")
    return {"id": group["id"], "title": group["title"], "session": session, "turns": records}


def ticket_counts(run_dir: Path) -> dict[str, Any]:
    with sqlite3.connect(run_dir / "business.sqlite") as database:
        total = database.execute("select count(*) from tickets").fetchone()[0]
        rows = database.execute(
            "select ticket_type, count(*) from tickets group by ticket_type order by ticket_type"
        ).fetchall()
    return {"total": total, "by_type": {name: count for name, count in rows}}


def git_code() -> str:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    return f"{commit}+dirty" if dirty else commit


def parse_timestamp(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000


def fetch_traces(client: httpx.Client, base: str, auth: tuple[str, str], session: str) -> list[dict[str, Any]]:
    response = client.get(
        f"{base}/api/public/traces",
        params={"sessionId": session, "limit": 50},
        auth=auth,
    )
    response.raise_for_status()
    return response.json().get("data", [])


def attach_langfuse(groups: list[dict[str, Any]], settings) -> None:
    base = langfuse_base(settings)
    if base is None:
        return
    auth = (settings.langfuse_public_key, settings.langfuse_secret_key.get_secret_value())
    with httpx.Client(timeout=30, trust_env=False) as client:
        for group in groups:
            traces: list[dict[str, Any]] = []
            expected = sum(1 for turn in group["turns"] if turn["kind"] == "text")
            for _ in range(6):
                traces = [
                    item for item in fetch_traces(client, base, auth, group["session"])
                    if item.get("sessionId") == group["session"]
                ]
                if len(traces) >= expected:
                    break
                time.sleep(2)
            for turn in group["turns"]:
                started = turn["summary"]["started"]
                nearest = min(
                    traces,
                    key=lambda item: abs(parse_timestamp(item["timestamp"]) - started),
                    default=None,
                )
                if nearest is None or abs(parse_timestamp(nearest["timestamp"]) - started) > 120000:
                    turn["langfuse"] = None
                    continue
                observations = client.get(
                    f"{base}/api/public/observations",
                    params={"traceId": nearest["id"], "limit": 100},
                    auth=auth,
                )
                observations.raise_for_status()
                items = observations.json().get("data", [])
                top = sorted(items, key=lambda item: item.get("latency") or 0, reverse=True)[:5]
                turn["langfuse"] = {
                    "trace_id": nearest["id"],
                    "latency": nearest.get("latency"),
                    "observations": len(items),
                    "slowest": [
                        {"name": item.get("name"), "type": item.get("type"), "latency": item.get("latency")}
                        for item in top
                    ],
                }


def write_turns(
    run_dir: Path,
    groups_file: str,
    port: int,
    groups: list[dict[str, Any]],
    before: dict[str, Any],
    after: dict[str, Any],
) -> None:
    settings = load_settings()
    payload = {
        "base": f"http://127.0.0.1:{port}",
        "groups_file": groups_file,
        "settings": {
            "model": settings.llm_model,
            "reasoning": settings.llm_reasoning_effort,
            "intent_backend": settings.intent_backend,
            "intent_model": settings.intent_model or settings.llm_model,
            "embedding_model": settings.embedding_model,
            "rerank_model": settings.rerank_model,
            "knowledge_rows": knowledge_row_count(settings),
            "langfuse": langfuse_base(settings) or "",
            "code": git_code(),
        },
        "tickets_before": before,
        "tickets_after": after,
        "groups": groups,
    }
    (run_dir / "turns.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "raw_events.json").write_text(
        json.dumps(
            {
                group["id"]: [
                    {"kind": turn["kind"], "turn": turn["turn"], "request": turn["request"], "events": turn["events"]}
                    for turn in group["turns"]
                ]
                for group in groups
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def run_groups(run_dir: Path, port: int, groups_file: str, run_id: str) -> None:
    groups = load_groups(groups_file)
    base = f"http://127.0.0.1:{port}"
    before = ticket_counts(run_dir)
    with httpx.Client(timeout=httpx.Timeout(300, connect=10), trust_env=False) as client:
        groups = [run_group(client, base, group, run_id) for group in groups]
    attach_langfuse(groups, load_settings())
    after = ticket_counts(run_dir)
    write_turns(run_dir, groups_file, port, groups, before, after)
    for group in groups:
        print(f"{group['id']}: {len(group['turns'])} 段", flush=True)
    print(f"tickets_before={before} tickets_after={after}", flush=True)
    print(f"turns={run_dir / 'turns.json'}", flush=True)


def wait_ready(base: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = httpx.get(base, timeout=2.0, trust_env=False)
        except httpx.HTTPError:
            time.sleep(1)
            continue
        if response.status_code == 200:
            return
        time.sleep(1)
    raise RuntimeError(f"验收服务在 {timeout} 秒内没有就绪：{base}")


def run_all(run_dir: Path, port: int, groups_file: str, run_id: str, timeout: float) -> None:
    preflight(port, expect_running=False)
    base = f"http://127.0.0.1:{port}"
    log_path = run_dir / "serve.log"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "scripts.dialogue_acceptance",
                "serve",
                "--run-dir",
                str(run_dir),
                "--port",
                str(port),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            wait_ready(base, timeout)
            run_groups(run_dir, port, groups_file, run_id)
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def clean(summary: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "started", "ended", "seconds", "text", "token_chunks",
        "first_token", "last_token", "tools", "sources", "actions",
        "interrupt", "error", "done", "names",
    )
    return {key: summary.get(key) for key in keys}


def tools_text(summary: dict[str, Any]) -> str:
    ends = [
        f"{item['name']}（{'成功' if item.get('ok') else item.get('status') or '失败'}）"
        for item in summary["tools"] if item["event"] == "tool_end"
    ]
    return "、".join(ends) or "无"


def sources_text(summary: dict[str, Any]) -> str:
    if not summary["sources"]:
        return "无"
    return "；".join(
        f"引用 {', '.join(str(c) for c in item['citations'])}（知识块 {', '.join(str(i) for i in item['ids'])}）"
        for item in summary["sources"]
    )


def load_judgments(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_absolute():
        source = ROOT / source
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"判断文件必须是对象：{source}")
    return payload


def build_report(run_dir: Path, judgments_path: str | Path) -> None:
    data = json.loads((run_dir / "turns.json").read_text(encoding="utf-8"))
    judgments = load_judgments(judgments_path)
    groups: list[dict[str, Any]] = []
    for group in data["groups"]:
        judgment = judgments.get(group["id"])
        if judgment is None:
            raise ValueError(f"判断文件缺少组 {group['id']}")
        turns = []
        for index, turn in enumerate(group["turns"]):
            try:
                verdict, reason = judgment["turns"][index]
            except (IndexError, KeyError, TypeError):
                raise ValueError(f"组 {group['id']} 第 {index + 1} 段缺少判断") from None
            turns.append({
                "kind": turn["kind"],
                "turn": turn["turn"],
                "request": turn["request"],
                "summary": clean(turn["summary"]),
                "langfuse": turn.get("langfuse"),
                "verdict": verdict,
                "reason": reason,
            })
        groups.append({
            "id": group["id"],
            "title": group["title"],
            "session": group["session"],
            "verdict": judgment["verdict"],
            "notes": judgment.get("notes") or [],
            "turns": turns,
        })

    all_turns = [turn for group in groups for turn in group["turns"]]
    started = min(turn["summary"]["started"] for turn in all_turns)
    finished = max(turn["summary"]["ended"] for turn in all_turns)
    traces = {turn["langfuse"]["trace_id"] for turn in all_turns if turn.get("langfuse")}
    report = {
        "started_at": datetime.fromtimestamp(started / 1000).astimezone().isoformat(),
        "finished_at": datetime.fromtimestamp(finished / 1000).astimezone().isoformat(),
        "settings": data["settings"],
        "groups_file": data["groups_file"],
        "tickets_before": data["tickets_before"],
        "tickets_after": data["tickets_after"],
        "totals": {
            "text_calls": sum(turn["kind"] == "text" for turn in all_turns),
            "select_calls": sum(turn["kind"] == "select" for turn in all_turns),
            "traces": len(traces),
            "seconds": round(sum(turn["summary"]["seconds"] for turn in all_turns), 3),
        },
        "groups": groups,
    }
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 多轮对话验收报告",
        "",
        f"- 运行时间：{report['started_at']} 至 {report['finished_at']}",
        f"- 组定义：[{data['groups_file']}](../../../{data['groups_file']})",
        f"- 代码：{data['settings']['code']}",
        f"- 模型：{data['settings']['model']}，思考强度 {data['settings']['reasoning']}，"
        f"意图分流 {data['settings']['intent_backend']}",
        f"- 知识：{data['settings']['knowledge_rows']} 条；向量检索使用 "
        f"{data['settings']['embedding_model']} 和 {data['settings']['rerank_model']}",
        f"- 服务：{data['base']}；Langfuse：{data['settings']['langfuse'] or '未启用'}",
        f"- 调用：{report['totals']['text_calls']} 次文本请求，"
        f"{report['totals']['select_calls']} 次选单动作，"
        f"{report['totals']['traces']} 条 trace，合计 {report['totals']['seconds']} 秒",
        f"- 工单：运行前 {data['tickets_before']['total']} 条，"
        f"运行后 {data['tickets_after']['total']} 条",
        "",
        "## 总览",
        "",
        "| 编号 | 场景 | 结果 | 说明 |",
        "| --- | --- | --- | --- |",
    ]
    for group in groups:
        lines.append(
            f"| {group['id']} | {group['title']} | {group['verdict']} | {' '.join(group['notes'])} |"
        )
    for group in groups:
        lines += [
            "",
            f"## {group['id']} {group['title']}",
            "",
            f"会话：`{group['session']}`；结果：{group['verdict']}。",
            "",
        ]
        for item in group["turns"]:
            summary = item["summary"]
            label = f"第 {item['turn']} 轮" if item["kind"] == "text" else f"第 {item['turn']} 轮选单动作"
            lines += [
                f"### {label}",
                "",
                f"- 请求：{json.dumps(item['request'], ensure_ascii=False)}",
                f"- 工具：{tools_text(summary)}",
                f"- 来源：{sources_text(summary)}",
                f"- 动作：{json.dumps(summary['actions'], ensure_ascii=False)}",
                f"- 暂停：{json.dumps(summary['interrupt'], ensure_ascii=False) if summary['interrupt'] else '无'}",
                f"- 耗时：{summary['seconds']} 秒；trace：{(item.get('langfuse') or {}).get('trace_id')}",
                f"- 判断：{item['verdict']}。{item['reason']}",
                "",
                "回复：",
                "",
                summary["text"] or "（本轮没有正文）",
                "",
            ]
        lines += ["核对：", ""]
        lines += [f"- {note}" for note in group["notes"]]
    failed = [group["id"] for group in groups if group["verdict"] != "通过"]
    lines += [
        "",
        "## 结论",
        "",
        "全部组通过。" if not failed else f"未通过：{', '.join(failed)}。",
    ]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="运行多轮对话验收")
    sub = parser.add_subparsers(dest="command", required=True)

    preflight_parser = sub.add_parser("preflight", help="检查 MCP、Langfuse、知识库和端口")
    preflight_parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    preflight_parser.add_argument("--expect-running", action="store_true")

    serve_parser = sub.add_parser("serve", help="用隔离数据库启动验收服务")
    serve_parser.add_argument("--run-dir", required=True)
    serve_parser.add_argument("--port", type=int, default=DEFAULT_PORT)

    run_parser = sub.add_parser("run", help="对已启动的验收服务运行组定义")
    run_parser.add_argument("--run-dir", required=True)
    run_parser.add_argument("--groups", required=True)
    run_parser.add_argument("--run-id")
    run_parser.add_argument("--port", type=int, default=DEFAULT_PORT)

    all_parser = sub.add_parser("all", help="前置检查、启动服务、运行并停止")
    all_parser.add_argument("--run-dir")
    all_parser.add_argument("--groups", required=True)
    all_parser.add_argument("--run-id")
    all_parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    all_parser.add_argument("--timeout", type=float, default=120)

    report_parser = sub.add_parser("report", help="根据 turns.json 和判断文件生成报告")
    report_parser.add_argument("--run-dir", required=True)
    report_parser.add_argument("--judgments", required=True)

    args = parser.parse_args()
    if args.command == "preflight":
        preflight(args.port, args.expect_running)
    elif args.command == "serve":
        serve(resolve_run_dir(args.run_dir, None), args.port)
    elif args.command == "run":
        run_dir = resolve_run_dir(args.run_dir, None)
        run_groups(run_dir, args.port, args.groups, args.run_id or run_dir.name)
    elif args.command == "all":
        run_dir = resolve_run_dir(args.run_dir, args.run_id)
        run_id = args.run_id or run_dir.name
        run_all(run_dir, args.port, args.groups, run_id, args.timeout)
    elif args.command == "report":
        build_report(resolve_run_dir(args.run_dir, None), args.judgments)


if __name__ == "__main__":
    main()
