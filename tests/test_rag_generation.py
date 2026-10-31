"""生成评估使用假模型，不调用真实服务。"""
import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.knowledge.answering import EvidenceAnswer, EvidenceGuard, REFUSAL, citation_sources
from app.rag_eval import generation_pass, judging, report, retrieval_pass
from app.rag_eval.manager import EvaluationManager
from app.rag_eval.storage import RunStorage
from tests.test_rag_eval import FakeEngine, app_with_knowledge, no_retrieval, small_case


def judgment(covered=(True,), supported=(True,), refused=False):
    return judging.AnswerJudgment(
        points=[dict(point_id=i, covered=v, reason="逐项核对") for i, v in enumerate(covered, 1)],
        claims=[dict(text=f"事实{i}", supported=v, citations=[1] if v else [], reason="检查本轮证据")
                for i, v in enumerate(supported)],
        refused=refused, refusal_reason="检查最终答案",
    )


def generation(refused=False):
    return {"answer": REFUSAL if refused else "支持七天退货。[1]", "refused": refused,
            "sources": [{"citation": 1, "id": 1, "answer": "七天退货"}], "reason": "证据判断"}


@pytest.mark.parametrize("covered,expected", [((True, True), 1), ((True, False), .5), ((False, False), 0)])
def test_score_counts_correct_points_not_model_total(covered, expected):
    case = {**small_case(), "points": [{"text": "七天"}, {"text": "完好"}]}
    scores = judging.score(case, generation(), judgment(covered))
    assert scores["answer_coverage"] == expected
    assert scores["answer_complete"] == float(expected == 1)


def test_false_refusal_has_zero_coverage_and_no_faithfulness():
    score = judging.score(small_case(), generation(True), judgment(refused=True, supported=()))
    assert score["answer_coverage"] == 0 and score["faithfulness"] is None
    assert score["false_refusal"] == 1


@pytest.mark.parametrize("refused,supported,expected", [(True, (), 1), (True, (False,), 0), (False, (True,), 0)])
def test_refusal_needs_explicit_refusal_without_unsupported_facts(refused, supported, expected):
    case = {**small_case(), "bucket": "A_policy", "should_refuse": True, "points": []}
    score = judging.score(case, generation(refused), judgment(covered=(), supported=supported, refused=refused))
    assert score["correct_refusal"] == expected
    assert score["answer_coverage"] is None


def test_faithfulness_and_no_factual_answer():
    assert judging.score(small_case(), generation(), judgment(supported=(True, False)))["faithfulness"] == .5
    assert judging.score(small_case(), generation(), judgment(supported=()))["faithfulness"] is None


@pytest.mark.parametrize("ids", [[], [1, 1], [2]])
def test_judge_point_ids_must_be_complete_and_unique(ids):
    value = judgment().model_dump()
    value["points"] = [dict(point_id=i, covered=True, reason="理由") for i in ids]
    with pytest.raises(ValueError, match="编号"):
        judging.score(small_case(), generation(), judging.AnswerJudgment.model_validate(value))


def test_judge_schema_and_evidence_references_are_checked():
    value = judgment().model_dump()
    value["claims"][0]["citations"] = [999]
    with pytest.raises(ValueError, match="引用"):
        judging.score(small_case(), generation(), judging.AnswerJudgment.model_validate(value))
    value["claims"][0]["citations"] = []
    with pytest.raises(ValueError, match="引用"):
        judging.score(small_case(), generation(), judging.AnswerJudgment.model_validate(value))
    incomplete = {k: v for k, v in value.items() if k != "refused"}
    with pytest.raises(ValidationError):
        judging.AnswerJudgment.model_validate(incomplete)


class RecordingModel:
    def __init__(self):
        self.requests = []
    def with_structured_output(self, schema, method):
        outer = self
        class Bound:
            async def ainvoke(self, messages):
                outer.requests.append((schema, method, json.loads(messages[-1].content)))
                if schema is EvidenceAnswer:
                    return EvidenceAnswer(sufficient=True, answer="支持七天退货。[1]", reason="有证据")
                payload = outer.requests[-1][2]
                has_sources = bool(payload["knowledge"])
                return judging.JudgeResponseV4(
                    points=[dict(point_id=p["point_id"], covered=has_sources, reason="逐项检查") for p in payload["points"]],
                    statements=[dict(text=payload["answer"], kind="fact" if has_sources else "capability_boundary",
                                     supported=True if has_sources else None, citations=[1] if has_sources else [], reason="分类检查")],
                    refused=not has_sources, refusal_reason="按最终答案判断",
                    core_reviews=[dict(id=1, question_quote=payload["question"],
                                       status="answered" if has_sources else "unknown",
                                       answer_quotes=[payload["answer"]], reason="逐项检查")])
        return Bound()


def test_generation_does_not_leak_annotations_and_judge_uses_same_model():
    model = RecordingModel()
    engine = SimpleNamespace(model=model, guard=EvidenceGuard(model), settings=SimpleNamespace(structured_output_method="function_calling"))
    hits = [{"id": 1, "answer": "支持七天退货", "eligible": True}, {"id": 2, "answer": "不应传入", "eligible": False}]
    async def check():
        answer = await generation_pass.generate(engine, small_case()["query"], hits)
        await judging.judge(engine.model, "function_calling", small_case(), answer)
    asyncio.run(check())
    assert len(model.requests) == 2
    payload = model.requests[0][2]
    assert set(payload) == {"question", "knowledge", "business_tools"}
    assert len(payload["knowledge"]) == 1 and payload["knowledge"][0]["id"] == 1
    assert model.requests[1][2]["points"][0]["point_id"] == 1
    assert "should_refuse" not in payload
    assert citation_sources(hits + hits) == citation_sources(hits)


def setup_pass(tmp_path, count=1):
    storage = RunStorage(tmp_path)
    cases = [{**small_case(), "id": f"T{i}"} for i in range(count)]
    run = {"id": "r", "generation_total": count, "total": count * 4, "mode": "end_to_end"}
    storage.save_run(run)
    for case in cases:
        storage.save_retrieval("r", {"id": case["id"], "strategy": "hybrid_rerank", "hits": []})
    engine = SimpleNamespace(model=object(), settings=SimpleNamespace(rag_eval_concurrency=2, structured_output_method="function_calling"))
    return storage, cases, run, engine


def test_judge_retry_reuses_persisted_answer_and_skips_completed(tmp_path, monkeypatch):
    storage, cases, run, engine = setup_pass(tmp_path)
    calls = {"generation": 0, "judge": 0}
    async def generate(*args):
        calls["generation"] += 1
        return generation()
    async def judge(*args):
        calls["judge"] += 1
        assert "generation" in storage.results("r")[0]
        if calls["judge"] == 1:
            raise ValueError("格式错误")
        return judgment().model_dump(), {"answer_coverage": 1}
    monkeypatch.setattr(generation_pass, "generate", generate)
    monkeypatch.setattr(generation_pass, "judge", judge)
    asyncio.run(generation_pass.run(engine, storage, "r", cases, run, lambda _: False))
    failed = storage.results("r")[0]
    assert failed["error"] == "judge：ValueError: 格式错误"
    assert calls == {"generation": 1, "judge": 1}
    for _ in range(2):
        asyncio.run(generation_pass.run(engine, storage, "r", cases, run, lambda _: False))
    assert calls == {"generation": 1, "judge": 2}
    assert run["generation_completed"] == 1 and run["generation_failed"] == 0


def test_concurrency_and_per_case_failure_isolation(tmp_path, monkeypatch):
    storage, cases, run, engine = setup_pass(tmp_path, 7)
    active, peak = 0, 0
    async def generate(_engine, query, hits):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(.005)
        active -= 1
        return generation()
    calls = 0
    async def judge(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError()
        return {}, {"answer_coverage": 1}
    monkeypatch.setattr(generation_pass, "generate", generate)
    monkeypatch.setattr(generation_pass, "judge", judge)
    asyncio.run(generation_pass.run(engine, storage, "r", cases, run, lambda _: False))
    assert peak == 2
    assert run["generation_completed"] == 7 and run["generation_failed"] == 0
    assert calls == 8


def test_stop_after_generation_keeps_answer_and_does_not_start_waiting_cases(tmp_path, monkeypatch):
    storage, cases, run, engine = setup_pass(tmp_path, 3)
    engine.settings.rag_eval_concurrency = 1
    stopped = False
    async def generate(*args):
        nonlocal stopped
        stopped = True
        return generation()
    async def judge(*args):
        pytest.fail("停止后不应启动裁判")
    monkeypatch.setattr(generation_pass, "generate", generate)
    monkeypatch.setattr(generation_pass, "judge", judge)
    asyncio.run(generation_pass.run(engine, storage, "r", cases, run, lambda _: stopped))
    rows = storage.results("r")
    assert len(rows) == 1 and rows[0]["status"] == "generated"
    assert rows[0]["generation"]["answer"]


def test_generation_timeout_is_failed_and_safe_to_retry(tmp_path, monkeypatch):
    storage, cases, run, engine = setup_pass(tmp_path)
    real_wait = asyncio.wait_for
    async def short_wait(awaitable, timeout):
        return await real_wait(awaitable, .005)
    async def hang(*args):
        await asyncio.Event().wait()
    monkeypatch.setattr(generation_pass.asyncio, "wait_for", short_wait)
    monkeypatch.setattr(generation_pass, "generate", hang)
    asyncio.run(generation_pass.run(engine, storage, "r", cases, run, lambda _: False))
    row = storage.results("r")[0]
    assert row["stage"] == "generation" and row["status"] == "failed"
    assert "generation" not in row and "metrics" not in row


def test_retrieval_failure_is_not_a_zero_score_and_does_not_abort_other_cases(tmp_path, monkeypatch):
    storage = RunStorage(tmp_path)
    cases = [{**small_case(), "id": "bad"}, {**small_case(), "id": "good"}]
    class KB:
        def __init__(self, *args, **kwargs): pass
        def search_with_scores(self, query): return []
    async def plan(case):
        if case["id"] == "bad": raise TimeoutError()
        return {"vector": [], "normalized": "", "expanded": ""}
    engine = SimpleNamespace(plan=plan, database=None, store=None, reranker=None, guard=None,
                             settings=SimpleNamespace(retrieval_min_score=0, rerank_min_score=0, rag_eval_concurrency=2))
    monkeypatch.setattr(retrieval_pass, "KnowledgeBase", KB)
    run = {"id": "r", "total": 8}
    asyncio.run(retrieval_pass.run(engine, storage, "r", cases, run, lambda _: False))
    rows = storage.retrievals("r")
    assert len(rows) == 8 and sum(r["status"] == "failed" for r in rows) == 4
    assert run["retrieved"] == 4
    async def fixed_plan(case): return {"vector": [], "normalized": "", "expanded": ""}
    engine.plan = fixed_plan
    asyncio.run(retrieval_pass.run(engine, storage, "r", cases, run, lambda _: False))
    assert all(r["status"] == "completed" for r in storage.retrievals("r"))
    assert run["retrieved"] == 8


def test_end_to_end_manager_report_export_and_resume(make_app, tmp_path, monkeypatch):
    app = app_with_knowledge(make_app)
    class Engine(FakeEngine):
        def __init__(self, settings, root, run):
            super().__init__(settings, root, run)
            self.settings, self.model = settings, RecordingModel()
            self.guard = EvidenceGuard(self.model)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path / "runs", lambda: [small_case()], Engine, no_retrieval)
    app.state.rag_eval = manager
    run = manager.create(launch=False, mode="end_to_end")
    before = manager.snapshot([small_case()])["knowledge"]
    asyncio.run(manager.execute(run["id"]))
    saved = manager.storage.get_run(run["id"])
    assert saved["status"] == "completed" and saved["generation_completed"] == 1
    from sqlalchemy import select
    from app.db.models import EvalRun
    with app.state.database.session() as db:
        rows = list(db.scalars(select(EvalRun)))
    assert len(rows) == 1 and rows[0].metrics["run_id"] == run["id"]
    assert manager.snapshot([small_case()])["knowledge"] == before
    with pytest.raises(ValueError, match="全部完成"):
        manager.resume(run["id"])
    with TestClient(app) as client:
        data = client.get(f"/api/rag-eval/runs/{run['id']}/report").json()
        assert data["quality"]["metrics"]["answer_coverage"] == {"value": 0, "n": 1}
        assert data["quality"]["metrics"]["faithfulness"]["value"] is None
        md = client.get(f"/api/rag-eval/runs/{run['id']}/export?format=markdown").text
        assert "上线管线表现" in md and "0.0%" in md
        export = client.get(f"/api/rag-eval/runs/{run['id']}/export").json()
        assert export["results"][0]["generation"]["answer"] == REFUSAL
        assert "judgment" in export["results"][0]
        assert "llm_api_key" not in str(export)
        assert client.get('/api/rag-eval/dataset').json()["config"]["rag_eval_concurrency"] == 10
        assert client.post('/api/rag-eval/runs', json={"mode": "invalid"}).status_code == 422
    paused = manager.create(launch=False, mode="end_to_end")
    launch = []
    monkeypatch.setattr(manager, "_launch", lambda run_id, handle: (launch.append(run_id), handle.close()))
    assert manager.resume(paused["id"])["mode"] == "end_to_end"
    assert launch == [paused["id"]]
    app.state.settings.llm_model = "changed"
    with pytest.raises(ValueError, match="变化"):
        manager.resume(paused["id"])


def test_trend_write_failure_keeps_completed_report(make_app, tmp_path):
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError

    app = app_with_knowledge(make_app)
    class Engine(FakeEngine):
        def __init__(self, settings, root, run):
            super().__init__(settings, root, run)
            self.settings, self.model = settings, RecordingModel()
            self.guard = EvidenceGuard(self.model)

    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path / "runs", lambda: [small_case()], Engine, no_retrieval)
    run = manager.create(launch=False, mode="end_to_end")
    with app.state.database.engine.begin() as connection:
        connection.execute(text("DROP TABLE eval_runs"))
    with pytest.raises(OperationalError):
        asyncio.run(manager.execute(run["id"]))
    assert manager.storage.get_run(run["id"])["status"] == "completed"
    assert (manager.storage.root / run["id"] / "report.md").is_file()


def test_mixed_versions_are_not_aggregated_in_detail_or_progress(make_app, tmp_path, monkeypatch):
    app = app_with_knowledge(make_app)
    cases = [small_case(), {**small_case(), 'id': 'T2', 'bucket': 'B_model'}]
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path, lambda: cases, FakeEngine, no_retrieval)
    app.state.rag_eval = manager
    run = manager.create(launch=False, mode='end_to_end')
    monkeypatch.setattr(manager, '_recover', lambda: None)
    keys = ('answer_coverage', 'answer_complete', 'faithfulness', 'false_refusal', 'correct_refusal')
    for case, version, value in zip(cases, ('evidence-statements-v3', 'evidence-statements-v4'), (0, 1)):
        manager.storage.save_result(run['id'], {'id': case['id'], 'bucket': case['bucket'], 'strategy': 'hybrid_rerank',
            'status': 'completed', 'judgment': {'rubric_version': version},
            'metrics': {**{key: value for key in keys}, 'recall@5': value}})
    with TestClient(app) as client:
        for suffix in ('', '/progress'):
            body = client.get(f"/api/rag-eval/runs/{run['id']}{suffix}").json()
            for summary in (body['summary'], *body['buckets'].values()):
                row = summary['hybrid_rerank']
                assert row['mixed_versions'] is True
                for key in keys:
                    assert row[key] is None and row[key + '_n'] == 0
            assert body['summary']['hybrid_rerank']['recall@5'] == .5
            assert len(body['results']) == 2


def test_empty_report_uses_snapshot_version_and_old_run_does_not(make_app, tmp_path):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path, lambda: [small_case()], FakeEngine, no_retrieval)
    app.state.rag_eval = manager
    run = manager.create(launch=False, mode='end_to_end')
    with TestClient(app) as client:
        url = f"/api/rag-eval/runs/{run['id']}/report"
        quality = client.get(url).json()['quality']
        assert quality['rubric_label'] == 'evidence-statements-v4'
        assert quality['rubric_versions'] == ['evidence-statements-v4']
        manager.storage.save_result(run['id'], {'id': 'T1', 'bucket': 'A_policy', 'strategy': 'hybrid_rerank',
            'status': 'completed', 'judgment': {'rubric_version': 'evidence-statements-v3'},
            'metrics': {'correct_refusal': 1}})
        old_quality = client.get(url).json()['quality']
        assert old_quality['rubric_label'] == 'evidence-statements-v3'
        assert old_quality['metrics']['correct_refusal'] == {'value': 1, 'n': 1}
        saved = manager.storage.get_run(run['id'])
        saved['snapshot'].pop('rubric_version')
        manager.storage.save_run(saved)
        older = manager.create(launch=False, mode='end_to_end')
        saved = manager.storage.get_run(older['id'])
        saved['snapshot'].pop('rubric_version')
        manager.storage.save_run(saved)
        assert client.get(f"/api/rag-eval/runs/{older['id']}/report").json()['quality']['rubric_label'] == '旧版未记录'
def test_legacy_default_and_partial_report_denominators(make_app, tmp_path):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path / "runs", lambda: [small_case()], FakeEngine, no_retrieval)
    assert manager.create(launch=False)["mode"] == "retrieval"
    case = small_case()
    run = {"id": "r", "mode": "end_to_end", "generation_total": 4, "total": 16, "failed": 1, "knowledge_version": "k",
           "snapshot": {"cases": [case, {**case, "id": "T2", "should_refuse": True, "points": []}], "knowledge": [], "config": {"llm_model": "m"}}}
    rows = [{"id": "T1", "bucket": "A_policy", "strategy": "hybrid_rerank", "status": "completed", "metrics": {"answer_coverage": .5, "faithfulness": None}},
            {"id": "T2", "bucket": "A_policy", "strategy": "hybrid_rerank", "status": "completed", "metrics": {"correct_refusal": 1}},
            {"id": "T3", "strategy": "hybrid_rerank", "status": "failed"}]
    q = report.build(run, rows)["quality"]
    assert q["coverage"]["overall"] == {"value": .5, "n": 1}
    assert q["metrics"]["correct_refusal"] == {"value": 1, "n": 1}
    assert q["refusal_passed"] == 1 and q["failed"] == 1
    retrieval = [{"id": "T1", "strategy": "dense", "status": "failed", "hits": []}]
    assert report.build(run, [], retrievals=retrieval)["series"]["mrr"]["dense"]["overall"]["value"] is None


def test_stop_during_judge_finishes_current_call_but_not_next_case(tmp_path, monkeypatch):
    storage, cases, run, engine = setup_pass(tmp_path, 2)
    engine.settings.rag_eval_concurrency = 1
    stopped = False
    async def generate(*args):
        return generation()
    async def judge(*args):
        nonlocal stopped
        stopped = True
        await asyncio.sleep(0)
        return {}, {"answer_coverage": 1}
    monkeypatch.setattr(generation_pass, "generate", generate)
    monkeypatch.setattr(generation_pass, "judge", judge)
    asyncio.run(generation_pass.run(engine, storage, "r", cases, run, lambda _: stopped))
    rows = storage.results("r")
    assert len(rows) == 1 and rows[0]["status"] == "completed"


def test_api_preserves_default_and_accepts_end_to_end(make_app, tmp_path, monkeypatch):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path / "runs", lambda: [small_case()], FakeEngine, no_retrieval)
    app.state.rag_eval = manager
    monkeypatch.setattr(manager, "_launch", lambda run_id, handle: handle.close())
    with TestClient(app) as client:
        response = client.post('/api/rag-eval/runs', json={"ids": ["T1"]})
        assert response.status_code == 202
        assert response.json()["mode"] == "retrieval" and response.json()["generation_total"] == 0
        response = client.post('/api/rag-eval/runs', json={"ids": ["T1"], "mode": "end_to_end"})
        assert response.status_code == 202
        assert response.json()["total"] == 4 and response.json()["generation_total"] == 1
