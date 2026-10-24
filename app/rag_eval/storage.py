"""SQLite 原子保存组合结果；文件锁由网页和 CLI 共用。"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class RunStorage:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS results (
                    run_id TEXT NOT NULL, case_id TEXT NOT NULL, strategy TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(run_id, case_id, strategy));
                CREATE TABLE IF NOT EXISTS plans (
                    run_id TEXT NOT NULL, case_id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(run_id, case_id));
                CREATE TABLE IF NOT EXISTS ledger (
                    run_id TEXT NOT NULL, case_id TEXT NOT NULL, disposition TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, case_id));
                CREATE TABLE IF NOT EXISTS claim_reviews (
                    run_id TEXT NOT NULL, case_id TEXT NOT NULL, strategy TEXT NOT NULL, claim_index INTEGER NOT NULL,
                    status TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, case_id, strategy, claim_index));
                CREATE TABLE IF NOT EXISTS retrievals (
                    run_id TEXT NOT NULL, case_id TEXT NOT NULL, strategy TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(run_id, case_id, strategy));
            ''')

    @contextmanager
    def connect(self):
        with sqlite3.connect(self.root / "runs.sqlite", timeout=30) as db:
            yield db

    def save_run(self, run: dict):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO runs VALUES (?,?)", (run["id"], json.dumps(run, ensure_ascii=False)))

    def get_run(self, run_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            raise KeyError("评估运行不存在")
        return json.loads(row[0])

    def runs(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM runs ORDER BY rowid DESC").fetchall()
        return [json.loads(r[0]) for r in rows]

    def results(self, run_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM results WHERE run_id=? ORDER BY rowid", (run_id,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def get_result(self, run_id: str, case_id: str, strategy: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM results WHERE run_id=? AND case_id=? AND strategy=?",
                             (run_id, case_id, strategy)).fetchone()
        return json.loads(row[0]) if row else None

    def claim_reviews(self, run_id: str) -> list[dict]:
        with self.connect() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM claim_reviews WHERE run_id=? ORDER BY case_id, strategy, claim_index",
                              (run_id,)).fetchall()
        return [dict(r) for r in rows]

    def save_claim_review(self, run_id, case_id, strategy, claim_index, status, note):
        from datetime import datetime, timezone
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO claim_reviews VALUES (?,?,?,?,?,?,?)",
                       (run_id, case_id, strategy, claim_index, status, note, datetime.now(timezone.utc).isoformat()))

    def save_result(self, run_id: str, result: dict):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?)",
                       (run_id, result["id"], result["strategy"], json.dumps(result, ensure_ascii=False)))

    def get_plan(self, run_id: str, case_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM plans WHERE run_id=? AND case_id=?", (run_id, case_id)).fetchone()
        return json.loads(row[0]) if row else None

    def save_plan(self, run_id: str, case_id: str, plan: dict):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO plans VALUES (?,?,?)", (run_id, case_id, json.dumps(plan, ensure_ascii=False)))

    def ledger_state(self, run_id: str) -> dict:
        with self.connect() as db:
            rows = db.execute("SELECT case_id, disposition, note FROM ledger WHERE run_id=?", (run_id,)).fetchall()
        return {case_id: {"disposition": disposition, "note": note} for case_id, disposition, note in rows}

    def set_ledger(self, run_id: str, case_id: str, disposition: str, note: str):
        from datetime import datetime, timezone
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO ledger VALUES (?,?,?,?,?)",
                       (run_id, case_id, disposition, note, datetime.now(timezone.utc).isoformat()))

    def save_retrieval(self, run_id: str, payload: dict):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO retrievals VALUES (?,?,?,?)",
                       (run_id, payload["id"], payload["strategy"], json.dumps(payload, ensure_ascii=False)))

    def get_retrieval(self, run_id: str, case_id: str, strategy: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM retrievals WHERE run_id=? AND case_id=? AND strategy=?",
                             (run_id, case_id, strategy)).fetchone()
        return json.loads(row[0]) if row else None

    def retrievals(self, run_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM retrievals WHERE run_id=? ORDER BY rowid", (run_id,)).fetchall()
        return [json.loads(row[0]) for row in rows]
