"""用事件和调用计数验证流水执行，不依赖真实模型或耗时猜测。"""
import asyncio
from types import SimpleNamespace

import pytest

from app.knowledge.understanding import QueryPlan, QueryUnderstanding
from app.rag_eval import generation_pass, retrieval_pass
from app.rag_eval.execution import EvaluationStopped, model_step
from app.rag_eval.manager import EvaluationManager
from tests.test_rag_eval import FakeEngine, app_with_knowledge, small_case
from tests.test_rag_generation import generation


class FakeKB:
    def __init__(self, *args, **kwargs):
        pass

    def search_with_scores(self, query):
        return []


def engine_class(plan):
    class Engine(FakeEngine):
        def __init__(self, settings, root, run):
            super().__init__(settings, root, run)
            self.settings = settings
            self.model, self.store, self.reranker, self.guard = object(), None, None, None

        async def plan(self, case):
            await plan(case)
            return {"normalized": case["query"], "expanded": case["query"], "vector": []}
    return Engine


def test_generation_starts_before_remaining_retrieval_and_keeps_all_strategies(make_app, tmp_path, monkeypatch):
    app = app_with_knowledge(make_app)
    monkeypatch.setattr(retrieval_pass, "KnowledgeBase", FakeKB)
    cases = [{**small_case(), "id": "fast"}, {**small_case(), "id": "slow"}]
    order = []

    async def check():
        generated = asyncio.Event()
        async def plan(case):
            if case["id"] == "slow":
                await generated.wait()
                order.append("slow_retrieved")
        async def generate(*args):
            assert not any(row["id"] == "slow" for row in manager.storage.retrievals(run["id"]))
            order.append("fast_generated")
            generated.set()
            return generation()
        async def judge(model, method, case, answer):
            return {}, {"answer_coverage": 1}
        # 第二题生成时不再要求第一题的时序条件。
        async def record_generate(*args):
            if not generated.is_set():
                return await generate(*args)
            return generation()
        monkeypatch.setattr(generation_pass, "generate", record_generate)
        monkeypatch.setattr(generation_pass, "judge", judge)
        manager = EvaluationManager(app.state.settings, app.state.database, tmp_path / "runs", lambda: cases, engine_class(plan))
        run = manager.create(launch=False, mode="end_to_end")
        await asyncio.wait_for(manager.execute(run["id"]), 3)
        saved = manager.storage.get_run(run["id"])
        assert saved["status"] == "completed" and saved["generation_completed"] == 2
        rows = manager.storage.retrievals(run["id"])
        assert len(rows) == 8
        assert rows[0]["strategy"] == "hybrid_rerank"
        assert {row["strategy"] for row in rows} == {"hybrid_rerank", "hybrid", "bm25", "dense"}
    asyncio.run(check())
    assert order.index("fast_generated") < order.index("slow_retrieved")


def test_all_three_model_stages_share_ten_slots(make_app, tmp_path, monkeypatch):
    app = app_with_knowledge(make_app)
    assert app.state.settings.rag_eval_concurrency == 10
    monkeypatch.setattr(retrieval_pass, "KnowledgeBase", FakeKB)
    cases = [{**small_case(), "id": f"T{i}"} for i in range(30)]
    active, peak = 0, 0
    counts = {"plan": 0, "generate": 0, "judge": 0}
    overlapping = False
    stages = set()

    async def request(stage):
        nonlocal active, peak, overlapping
        active += 1
        peak = max(peak, active)
        counts[stage] += 1
        stages.add(stage)
        if stage != "plan" and counts["plan"] < len(cases):
            overlapping = True
        try:
            await asyncio.sleep(.005)
        finally:
            active -= 1

    async def plan(case):
        await request("plan")
    async def generate(*args):
        await request("generate")
        return generation()
    async def judge(*args):
        await request("judge")
        return {}, {"answer_coverage": 1}
    monkeypatch.setattr(generation_pass, "generate", generate)
    monkeypatch.setattr(generation_pass, "judge", judge)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path / "runs", lambda: cases, engine_class(plan))
    run = manager.create(launch=False, mode="end_to_end")
    asyncio.run(manager.execute(run["id"]))
    assert peak == 10 and active == 0
    assert counts == {"plan": 30, "generate": 30, "judge": 30}
    assert stages == set(counts) and overlapping
    assert manager.storage.get_run(run["id"])["status"] == "completed"


def test_cached_evidence_and_saved_answer_start_without_waiting_or_duplicates(make_app, tmp_path, monkeypatch):
    app = app_with_knowledge(make_app)
    monkeypatch.setattr(retrieval_pass, "KnowledgeBase", FakeKB)
    cases = [{**small_case(), "id": "evidence"}, {**small_case(), "id": "answer"}]
    calls = {"generate": 0, "judge": 0}
    async def check():
        judged = asyncio.Event()
        async def plan(case):
            await judged.wait()
        async def generate(*args):
            calls["generate"] += 1
            return generation()
        async def judge(*args):
            calls["judge"] += 1
            judged.set()
            return {}, {"answer_coverage": 1}
        monkeypatch.setattr(generation_pass, "generate", generate)
        monkeypatch.setattr(generation_pass, "judge", judge)
        manager = EvaluationManager(app.state.settings, app.state.database, tmp_path / "runs", lambda: cases, engine_class(plan))
        run = manager.create(launch=False, mode="end_to_end")
        for case in cases:
            manager.storage.save_retrieval(run["id"], {"id": case["id"], "strategy": "hybrid_rerank", "hits": []})
        manager.storage.save_result(run["id"], {"id": "answer", "bucket": "A_policy", "strategy": "hybrid_rerank",
                                               "status": "failed", "stage": "judge", "generation": generation()})
        await asyncio.wait_for(manager.execute(run["id"]), 3)
        saved = manager.storage.get_run(run["id"])
        assert saved["generation_completed"] == 2 and saved["failed"] == 0
        assert len(manager.storage.retrievals(run["id"])) == 8
    asyncio.run(check())
    assert calls == {"generate": 1, "judge": 2}


def test_stop_while_waiting_for_shared_slot_does_not_start_call():
    async def check():
        engine = SimpleNamespace(settings=SimpleNamespace(rag_eval_concurrency=1))
        entered, finish = asyncio.Event(), asyncio.Event()
        stopped = False
        async def active_call():
            entered.set()
            await finish.wait()
            return "saved"
        async def waiting_call():
            pytest.fail("停止后等待名额的调用不应启动")
        current = asyncio.create_task(model_step(engine, active_call, lambda: stopped))
        await entered.wait()
        waiting = asyncio.create_task(model_step(engine, waiting_call, lambda: stopped))
        await asyncio.sleep(0)
        stopped = True
        finish.set()
        assert await current == "saved"
        with pytest.raises(EvaluationStopped):
            await waiting
    asyncio.run(check())


def test_query_rewrite_async_keeps_sync_contract():
    recorded = []
    class Model:
        def with_structured_output(self, schema, method):
            assert schema is QueryPlan
            return self
        def invoke(self, messages):
            recorded.append(messages)
            return QueryPlan(normalized="退货", synonyms=["退换政策"])
        async def ainvoke(self, messages):
            return self.invoke(messages)
    understanding = QueryUnderstanding(Model())
    expected = understanding.rewrite("退不退")
    assert asyncio.run(understanding.arewrite("退不退")) == expected == ("退货", "退不退\n退货\n退换政策")
    assert recorded[0] == recorded[1]


def test_query_plan_carries_scope_judgment_without_changing_rewrite():
    recorded = []

    class Model:
        def with_structured_output(self, schema, method):
            assert schema is QueryPlan
            return self

        def invoke(self, messages):
            recorded.append(messages)
            return QueryPlan(
                normalized="火星殖民地的退款政策是什么？",
                out_of_scope=True,
                scope_reason="火星殖民地不属于本店售后范围",
            )

    understanding = QueryUnderstanding(Model())
    normalized, expanded, plan = understanding.rewrite_with_plan(
        "火星殖民地的退款政策是什么？"
    )

    assert plan.out_of_scope is True
    assert plan.scope_reason == "火星殖民地不属于本店售后范围"
    assert (normalized, expanded) == understanding.rewrite(
        "火星殖民地的退款政策是什么？"
    ) == ("火星殖民地的退款政策是什么？", "火星殖民地的退款政策是什么？\n火星殖民地的退款政策是什么？")
    assert "out_of_scope" in recorded[0][0].content
