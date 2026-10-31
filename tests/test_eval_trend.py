import asyncio
from datetime import datetime

import pytest
from sqlalchemy import select

from app.config import Settings
from app.db.base import Base
from app.rag_eval.manager import EvaluationManager
from app.db.database import Database
from app.db.models import EvalRun, KnowledgeChunk
from app.rag_eval.storage import RunStorage
from app.rag_eval.trend import backfill, eligible, persist


def test_eligibility_requires_complete_full_end_to_end_run():
    run = {"mode": "end_to_end", "status": "completed", "scope": "full", "failed": 0, "generation_failed": 0}
    assert eligible(run)
    for change in ({"scope": "subset"}, {"mode": "retrieval"}, {"status": "paused"},
                   {"status": "completed_with_errors"}, {"failed": 1}, {"generation_failed": 1}):
        assert not eligible({**run, **change})


def test_explicit_selection_is_a_subset(tmp_path):
    database = Database(f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    Base.metadata.create_all(database.engine)
    with database.session() as db:
        db.add(KnowledgeChunk(category="政策", questions="退货", answer="七天", content_hash="a" * 64, vectorize_status="done"))
        db.commit()
    cases = [{"id": "a", "bucket": "A_policy", "issues": []},
             {"id": "b", "bucket": "A_policy", "issues": []}]
    settings = Settings(_env_file=None, llm_base_url="http://localhost", llm_api_key="test", llm_model="model",
                        embedding_api_key="test", database_url=f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    manager = EvaluationManager(settings, database, tmp_path / "runs", lambda: cases)
    full = manager.create(mode="end_to_end", launch=False)
    explicit = manager.create(ids=["a", "b"], mode="end_to_end", launch=False)
    partial = manager.create(ids=["a"], mode="end_to_end", launch=False)
    assert full["scope"] == "full"
    assert explicit["scope"] == "subset"
    assert partial["scope"] == "subset"


def test_backfill_preserves_completion_time_and_skips_subsets(tmp_path):
    database = Database(f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    Base.metadata.create_all(database.engine)
    settings = Settings(_env_file=None, llm_base_url="http://localhost", llm_api_key="test", llm_model="model",
                        embedding_api_key="test", database_url=f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    cases = [{"id": "a", "bucket": "A_policy", "dataset_version": "v1", "issues": [],
              "section_groups": [["政策"]], "points": [], "should_refuse": False},
             {"id": "b", "bucket": "A_policy", "dataset_version": "v1", "issues": [],
              "section_groups": [["政策"]], "points": [], "should_refuse": False}]
    manager = EvaluationManager(settings, database, tmp_path / "runs", lambda: cases)
    for run_id, selected, mode in [("full", cases, "end_to_end"), ("subset", cases[:1], "end_to_end"),
                                    ("retrieval", cases, "retrieval")]:
        run = {"id": run_id, "mode": mode, "status": "completed", "failed": 0, "generation_failed": 0,
               "dataset_version": "v1", "case_ids": [case["id"] for case in selected],
               "updated_at": "2026-10-29T10:52:45+00:00", "generation_total": len(selected),
               "knowledge_version": "v1", "snapshot": {"cases": selected, "config": {"llm_model": "model"}}}
        manager.storage.save_run(run)
    assert backfill(manager)["inserted"] == ["full"]
    assert backfill(manager)["inserted"] == []
    with database.session() as db:
        rows = list(db.scalars(select(EvalRun)))
    assert len(rows) == 1 and rows[0].metrics["run_id"] == "full"
    assert rows[0].created_at == datetime(2026, 10, 29, 10, 52, 45)


def test_historical_subset_is_not_promoted_to_full(tmp_path):
    from app.rag_eval.trend import historical_context

    database = Database(f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    settings = Settings(_env_file=None, llm_base_url="http://localhost", llm_api_key="test", llm_model="model",
                        embedding_api_key="test", database_url=f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    manager = EvaluationManager(settings, database, tmp_path / "runs",
                                lambda: [{"id": "new", "dataset_version": "new"}])
    old = {"id": "subset", "mode": "end_to_end", "status": "completed", "dataset_version": "unknown",
           "case_ids": ["a", "b"], "updated_at": "2026-10-29T10:52:45+00:00"}
    manager.storage.save_run(old)
    assert not eligible(old, **historical_context(manager))


def test_pet300_historical_coverage_uses_archived_dataset(tmp_path):
    from app.rag_eval.data import EVALUATIONS_DIR, load_dataset
    from app.rag_eval.trend import historical_context

    database = Database(f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    settings = Settings(_env_file=None, llm_base_url="http://localhost", llm_api_key="test", llm_model="model",
                        embedding_api_key="test", database_url=f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    manager = EvaluationManager(settings, database, tmp_path / "runs", lambda: [{"id": "new", "dataset_version": "new"}])
    ids = [case["id"] for case in load_dataset(EVALUATIONS_DIR / "pet300")]
    run = {"mode": "end_to_end", "status": "completed", "dataset_version": "pet300-v2", "case_ids": ids}
    context = historical_context(manager)
    assert eligible(run, **context)
    assert not eligible({**run, "case_ids": ids[:-1]}, **context)
    assert not eligible({**run, "case_ids": ids[:-1] + ["unknown"]}, **context)


def test_cli_waits_until_completed_run_finishes_writing(tmp_path):
    from app.rag_eval.cli import wait_for_evaluation

    storage = RunStorage(tmp_path / "runs")
    storage.save_run({"id": "run", "status": "completed", "completed": 1, "failed": 0, "message": "完成"})
    output = tmp_path / "finished"

    async def exercise():
        async def finish():
            await asyncio.sleep(0.01)
            output.write_text("已保存")
        task = asyncio.create_task(finish())
        await wait_for_evaluation(storage, "run", task)
        assert output.read_text() == "已保存"

    asyncio.run(exercise())


def test_cli_propagates_write_failure(tmp_path):
    from sqlalchemy.exc import OperationalError
    from app.rag_eval.cli import wait_for_evaluation

    storage = RunStorage(tmp_path / "runs")
    storage.save_run({"id": "run", "status": "completed", "completed": 1, "failed": 0, "message": "完成"})
    database = Database(f"sqlite+pysqlite:///{tmp_path}/missing.sqlite")

    async def exercise():
        async def write():
            with database.session() as db:
                db.scalars(select(EvalRun)).all()
        task = asyncio.create_task(write())
        with pytest.raises(OperationalError, match="eval_runs"):
            await wait_for_evaluation(storage, "run", task)

    asyncio.run(exercise())


def test_persist_saves_metrics_once_at_completion_time(tmp_path):
    database = Database(f"sqlite+pysqlite:///{tmp_path}/business.sqlite")
    Base.metadata.create_all(database.engine)
    storage = RunStorage(tmp_path / "runs")
    case = {"id": "x", "bucket": "A_policy", "dataset_version": "v1", "section_groups": [["政策"]], "points": [], "should_refuse": False}
    run = {"id": "run-1", "mode": "end_to_end", "scope": "full", "status": "completed",
           "failed": 0, "generation_failed": 0, "updated_at": "2026-10-29T10:52:45+00:00",
           "generation_total": 1, "knowledge_version": "v1", "triggered_by": "手动",
           "snapshot": {"cases": [case], "config": {"llm_model": "model"}}}
    storage.save_run(run)
    storage.save_retrieval(run["id"], {"id": "x", "strategy": "hybrid_rerank", "status": "completed",
                                        "hits": [{"section_path": "政策", "answer": "答案"}]})
    storage.save_result(run["id"], {"id": "x", "strategy": "hybrid_rerank", "status": "completed",
                                     "metrics": {"faithfulness": 0.75}})
    assert persist(database, storage, run)
    assert not persist(database, storage, run)
    with database.session() as db:
        rows = list(db.scalars(select(EvalRun)))
    assert len(rows) == 1
    assert rows[0].created_at == datetime(2026, 10, 29, 10, 52, 45)
    assert rows[0].metrics["run_id"] == "run-1"
    assert rows[0].metrics["recall@5"] == {"value": 1.0, "n": 1}
    assert rows[0].metrics["faithfulness"] == {"value": 0.75, "n": 1}
    assert rows[0].metrics["correct_refusal"] == {"value": None, "n": 0}
    with pytest.raises(ValueError, match="评估未完整成功"):
        persist(database, storage, {**run, "status": "paused"})
