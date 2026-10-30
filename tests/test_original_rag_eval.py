import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.rag_eval.original_data import bucket_counts, load_cases, select_cases
from app.rag_eval.original_generation import (
    evaluate_generation_case, run as run_generation,
)
from app.rag_eval.original_gate import build_knowledge_gate, evaluate_refusal_case
from app.rag_eval.original_gate import state_for_case
from app.rag_eval import original_gate as gate_module
from app.rag_eval import original_generation as generation_module
from app.rag_eval.original_manager import OriginalEvaluationManager
from app.rag_eval.original_report import build, markdown
from app.rag_eval.original_caliber import CoverageJudgment, FaithfulnessJudgment
from app.rag_eval.original_usage import message_usage, summarize_usage
from app.rag_eval.report import case_retrieval
from app.rag_eval.storage import RunStorage
from scripts.evaluate_original_rag import main
from tests.fakes import FakeChatModel
from tests.helpers import index_chunks
from app.tools.registry import ToolRegistry


def small_case(case_id="T1", bucket="A_policy", points=None):
    points = ["七天", "不影响二次销售"] if points is None else points
    return {
        "dataset_version": "python-original-20261029", "id": case_id, "bucket": bucket,
        "query": "退货政策是什么", "expect_section": ["退货政策"],
        "section_groups": [["退货政策"]],
        "expect_points": points,
        "points": [{"text": point, "alternatives": []} for point in points],
        "should_refuse": bucket == "D_absent", "issues": [],
        "source_section_match": "substring", "raw": {},
    }


def hits():
    return [
        {"id": 1, "section_path": "政策 > 退货政策", "question": "七天内吗", "answer": "可以", "rerank_score": 0.9},
        {"id": 2, "section_path": "政策 > 换货", "question": "换货", "answer": "登记", "rerank_score": 0.8},
    ]


class FakeGate:
    def __init__(self, final=None, error=None):
        self.final, self.error, self.calls = final, error, 0

    async def ainvoke(self, state):
        self.calls += 1
        if self.error:
            raise self.error
        return self.final


def test_original_dataset_keeps_300_questions_and_original_fields():
    cases = load_cases()
    assert len(cases) == 300
    assert bucket_counts(cases) == {"A_policy": 60, "B_model": 60, "C_colloquial": 60,
                                   "D_absent": 60, "E_multi": 60}
    assert next(case for case in cases if case["id"] == "A22")["expect_points"] == ["1000 元起", "95 折"]
    assert next(case for case in cases if case["id"] == "D3")["should_refuse"] is True
    assert next(case for case in cases if case["id"] == "B54")["section_groups"] == [["MH-W20", "MH-W60"]]
    assert len(select_cases(cases, ids=["A1", "D1"])) == 2


def test_original_retrieval_metrics_use_source_groups_and_whitespace_only_points():
    case = small_case()
    case["section_groups"] = [["退货政策"], ["换货"]]
    result = case_retrieval(case, hits())
    assert result["recall@5"] == 1
    assert result["mrr"] == 0.75
    assert result["evidence"] == 0.5
    assert case_retrieval(small_case(bucket="D_absent"), hits())["mrr"] is None


def test_four_strategy_generation_scores_coverage_and_only_rerank_has_faithfulness():
    case = small_case()
    answer = FakeChatModel(turns=[{"text": "七天内可以退货[1]，不影响二次销售[2]"}])
    coverage = FakeChatModel(structured_queue=[{"covered_count": 2}])
    never_faithful = FakeChatModel(fail=True)
    row = asyncio.run(evaluate_generation_case(
        case, "dense", hits(), answer_model=answer, coverage_judge=coverage,
        faithfulness_judge=never_faithful, retry_delay=0,
    ))
    assert row["status"] == "completed"
    assert row["metrics"] == {"answer_coverage": 1.0}
    assert never_faithful.structured_calls == 0
    assert "用户问题" in str(coverage.structured_seen[-1])
    assert "标准答案要点" in str(coverage.structured_seen[-1])

    rerank_answer = FakeChatModel(turns=[{"text": "七天内可以退货[1]，不影响二次销售[2]"}])
    rerank_coverage = FakeChatModel(structured_queue=[{"covered_count": 2}])
    faithful = FakeChatModel(structured_queue=[{"faithful": True, "reason": "都有证据"}])
    rerank = asyncio.run(evaluate_generation_case(
        case, "hybrid_rerank", hits(), answer_model=rerank_answer,
        coverage_judge=rerank_coverage, faithfulness_judge=faithful, retry_delay=0,
    ))
    assert rerank["metrics"] == {"answer_coverage": 1.0, "faithfulness": True}
    assert "检索证据" in str(faithful.structured_seen[-1])


def test_model_guard_rewrites_unsupported_model_once():
    case = small_case(points=["MH-CAM1"])
    evidence = [{"id": 1, "section_path": "商品", "question": "型号", "answer": "MH-CAM1 支持",
                 "rerank_score": 0.9}]
    answer = FakeChatModel(turns=[{"text": "型号是 MH-CAD1[1]"}, {"text": "型号是 MH-CAM1[1]"}])
    coverage = FakeChatModel(structured_queue=[{"covered_count": 1}])
    row = asyncio.run(evaluate_generation_case(
        case, "dense", evidence, answer_model=answer, coverage_judge=coverage,
        faithfulness_judge=FakeChatModel(fail=True), retry_delay=0,
    ))
    assert row["guard_hits"] == [{"id": "T1", "strategy": "dense", "models": ["MH-CAD1"], "fixed": True}]
    assert row["answer"] == "型号是 MH-CAM1[1]"
    assert "MH-CAD1" in answer.seen[-1][-1].content


def test_failed_generation_and_missing_judge_are_not_zero_and_can_resume():
    case = small_case()
    failed = asyncio.run(evaluate_generation_case(
        case, "dense", hits(), answer_model=FakeChatModel(fail=True),
        coverage_judge=FakeChatModel(fail=True), faithfulness_judge=FakeChatModel(fail=True),
        retry_delay=0,
    ))
    assert failed["status"] == "failed" and failed["metrics"] == {}

    answer = FakeChatModel(turns=[{"text": "七天内可以退货[1]，不影响二次销售[2]"}])
    row = asyncio.run(evaluate_generation_case(
        case, "dense", hits(), answer_model=answer,
        coverage_judge=FakeChatModel(fail=True), faithfulness_judge=FakeChatModel(fail=True),
        retry_delay=0,
    ))
    assert row["status"] == "failed" and row["answer"]
    resumed = asyncio.run(evaluate_generation_case(
        case, "dense", hits(), answer_model=FakeChatModel(fail=True),
        coverage_judge=FakeChatModel(structured_queue=[{"covered_count": 1}]),
        faithfulness_judge=FakeChatModel(fail=True), retry_delay=0, existing=row,
    ))
    assert resumed["status"] == "completed"
    assert resumed["metrics"]["answer_coverage"] == 0.5


def test_usage_records_tokens_returned_cost_and_call_duration():
    case = small_case()
    answer = RunnableLambda(lambda _: AIMessage(
        content="七天内可以退货[1]，不影响二次销售[2]",
        usage_metadata={"input_tokens": 20, "output_tokens": 8, "total_tokens": 28},
        response_metadata={"cost": 0.01, "currency": "USD"},
    ))
    coverage = RunnableLambda(lambda _: {
        "parsed": CoverageJudgment(covered_count=2),
        "raw": AIMessage(content="", usage_metadata={"input_tokens": 30, "output_tokens": 2, "total_tokens": 32},
                          response_metadata={"cost": 0.02, "currency": "USD"}),
    })
    faithful = RunnableLambda(lambda _: {
        "parsed": FaithfulnessJudgment(faithful=True, reason="有证据"),
        "raw": AIMessage(content="", usage_metadata={"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
                          response_metadata={"cost": 0.003, "currency": "USD"}),
    })
    row = asyncio.run(evaluate_generation_case(
        case, "hybrid_rerank", hits(), answer_model=answer, coverage_judge=coverage,
        faithfulness_judge=faithful, retry_delay=0,
    ))
    assert row["status"] == "completed"
    calls = row["usage"]["calls"]
    assert [call["stage"] for call in calls] == ["answer", "coverage", "faithfulness"]
    assert all(call["elapsed_seconds"] is not None for call in calls)
    summary = summarize_usage([row])
    assert summary["total_tokens"] == 71
    assert summary["cost_status"] == "known" and summary["cost"] == pytest.approx(0.033)
    assert summary["currency"] == "USD"
    assert summary["row_duration_seconds"] == row["duration_seconds"]
    assert summary["call_duration_seconds"] <= summary["row_duration_seconds"] + 0.05


def test_missing_cost_is_unknown_and_partial_cost_is_not_zero():
    case = small_case()
    answer = RunnableLambda(lambda _: AIMessage(
        content="七天内可以退货[1]，不影响二次销售[2]",
        usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        response_metadata={"cost": 0.01, "currency": "USD"},
    ))
    coverage = FakeChatModel(structured_queue=[{"covered_count": 2}],
                             structured_usage={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4})
    row = asyncio.run(evaluate_generation_case(
        case, "dense", hits(), answer_model=answer, coverage_judge=coverage,
        faithfulness_judge=FakeChatModel(fail=True), retry_delay=0,
    ))
    summary = summarize_usage([row])
    assert summary["cost_status"] == "partial" and summary["cost"] is None
    assert summary["cost_known_calls"] == 1 and summary["cost_unknown_calls"] == 1
    assert summary["total_tokens"] == 11

    no_cost = RunnableLambda(lambda _: AIMessage(
        content="七天内可以退货[1]，不影响二次销售[2]",
        usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
    ))
    no_cost_row = asyncio.run(evaluate_generation_case(
        case, "dense", hits(), answer_model=no_cost,
        coverage_judge=FakeChatModel(structured_queue=[{"covered_count": 2}]),
        faithfulness_judge=FakeChatModel(fail=True), retry_delay=0,
    ))
    unknown = summarize_usage([no_cost_row])
    assert unknown["cost_status"] == "unknown" and unknown["cost"] is None
    assert unknown["cost_unknown_calls"] == 2
    assert message_usage(AIMessage(content="", usage_metadata={"input_tokens": 1,
                                                               "output_tokens": 1,
                                                               "total_tokens": 2}))["cost"] is None
    parsed = message_usage(AIMessage(content="", response_metadata={"cost": "0.004", "currency": "USD"}))
    assert parsed["cost"] == pytest.approx(0.004) and parsed["currency"] == "USD"
    assert message_usage(AIMessage(content="", response_metadata={"cost": float("nan")}))["cost"] is None


def test_failed_call_keeps_duration_and_unknown_usage():
    case = small_case()
    row = asyncio.run(evaluate_generation_case(
        case, "dense", hits(), answer_model=FakeChatModel(fail=True),
        coverage_judge=FakeChatModel(fail=True), faithfulness_judge=FakeChatModel(fail=True),
        retry_delay=0,
    ))
    assert row["status"] == "failed" and row["stage"] == "answer"
    assert row["duration_seconds"] >= 0
    assert row["usage"]["calls"][0]["stage"] == "answer"
    assert row["usage"]["calls"][0]["elapsed_seconds"] is not None
    summary = summarize_usage([row])
    assert summary["calls"] == 1 and summary["total_tokens"] is None
    assert summary["cost_status"] == "unknown" and summary["cost"] is None


def test_legacy_d_bucket_zero_usage_is_unknown_and_positive_is_partial():
    legacy_zero = summarize_usage([{"usage": {"calls": [{
        "stage": "production_gate_graph", "input_tokens": 0, "output_tokens": 0,
        "total_tokens": 0,
    }]}}])
    assert legacy_zero["tokens_status"] == "unknown"
    assert legacy_zero["total_tokens"] is None
    assert legacy_zero["tokens_unknown_calls"] == 1

    legacy_positive = summarize_usage([{"usage": {"calls": [{
        "stage": "production_gate_graph", "input_tokens": 12, "output_tokens": 3,
        "total_tokens": 15,
    }]}}])
    assert legacy_positive["tokens_status"] == "partial"
    assert legacy_positive["total_tokens"] == 15
    assert legacy_positive["tokens_partial_calls"] == 1


def test_resume_keeps_completed_usage_without_double_counting():
    case = small_case()
    call = {"stage": "answer", "elapsed_seconds": 0.2, "input_tokens": 9, "output_tokens": 3,
            "total_tokens": 12, "cost": 0.01, "currency": "USD", "cost_status": "known"}
    existing = {"status": "completed", "answer": "七天内可以退货[1]",
                "metrics": {"answer_coverage": 1.0}, "usage": {"calls": [call]},
                "duration_seconds": 0.5}
    row = asyncio.run(evaluate_generation_case(
        case, "dense", hits(), answer_model=FakeChatModel(fail=True),
        coverage_judge=FakeChatModel(fail=True), faithfulness_judge=FakeChatModel(fail=True),
        retry_delay=0, existing=existing,
    ))
    assert row["usage"]["calls"] == [call]
    assert row["duration_seconds"] == 0.5
    assert summarize_usage([row])["calls"] == 1


def test_d_bucket_uses_isolated_knowledge_gate_and_keeps_failures_out():
    case = small_case("D1", "D_absent", points=[])
    candidates = [{"rank": 1, "id": 1, "score": 0.9, "eligible": True,
                   "section_path": "政策 > 退货", "question": "退货", "answer": "七天内"}]
    gate_base = {"passed": False, "reason": "证据不足", "criterion": "测试",
                 "self_check": {"outcome": "insufficient"}}
    refused = asyncio.run(evaluate_refusal_case(
        case, run_id="run", gate_graph=FakeGate({
            "trace": {"evidence_gate": gate_base, "retrieval": {"strategy": "hybrid_rerank"}},
            "retrieval_candidates": candidates, "retrieval_diagnostics": {"batch_eligible": False},
            "final_answer": "兜底", "turn_status": "succeeded", "stop_reason": "knowledge_weak_evidence",
            "token_usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
        }), retry_delay=0,
    ))
    assert refused["status"] == "completed" and refused["refused"] is True
    assert refused["gate"]["passed"] is False and refused["candidates"][0]["id"] == 1
    assert refused["usage"]["calls"][0]["stage"] == "production_gate_graph"
    assert refused["usage"]["calls"][0]["total_tokens"] == 15
    assert refused["usage"]["calls"][0]["tokens_status"] == "partial"
    assert refused["usage"]["calls"][0]["cost"] is None
    assert refused["duration_seconds"] >= 0

    retried_from_failed = asyncio.run(evaluate_refusal_case(
        case, run_id="run", gate_graph=FakeGate({
            "trace": {"evidence_gate": gate_base, "retrieval": {"strategy": "hybrid_rerank"}},
            "final_answer": "兜底", "turn_status": "succeeded",
            "stop_reason": "knowledge_weak_evidence",
            "token_usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        }), retry_delay=0,
        existing={"status": "failed", "duration_seconds": 0.2,
                  "usage": {"calls": [{"stage": "production_gate_graph", "total_tokens": 3,
                                         "cost": None, "elapsed_seconds": 0.2}]}},
    ))
    assert retried_from_failed["status"] == "completed"
    assert [call["total_tokens"] for call in retried_from_failed["usage"]["calls"]] == [3, 5]
    assert retried_from_failed["duration_seconds"] >= 0.2

    answered = asyncio.run(evaluate_refusal_case(
        case, run_id="run", gate_graph=FakeGate({
            "trace": {"evidence_gate": {**gate_base, "passed": True, "self_check": {"outcome": "complete"}},
                      "retrieval": {"strategy": "hybrid_rerank"}},
            "retrieval_candidates": candidates,
            "sources": [{**candidates[0], "citation": 1}],
            "final_answer": "七天内可以退货[1]", "turn_status": "succeeded",
            "stop_reason": "agent_answered",
        }), retry_delay=0,
    ))
    assert answered["refused"] is False and answered["final_answer"] == "七天内可以退货[1]"

    selfcheck_error = asyncio.run(evaluate_refusal_case(
        case, run_id="run", gate_graph=FakeGate({
            "trace": {"evidence_gate": {**gate_base, "passed": False,
                                         "self_check": {"outcome": "error", "error_type": "TimeoutError"}},
                      "retrieval": {"strategy": "hybrid_rerank"}},
            "retrieval_candidates": candidates,
            "final_answer": "", "turn_status": "succeeded", "stop_reason": "knowledge_self_check_error",
        }), retry_delay=0,
    ))
    assert selfcheck_error["status"] == "failed" and "自检" in selfcheck_error["error"]
    assert selfcheck_error["usage"]["calls"][0]["total_tokens"] is None
    assert selfcheck_error["usage"]["calls"][0]["tokens_status"] == "unknown"

    agent_failed = asyncio.run(evaluate_refusal_case(
        case, run_id="run", gate_graph=FakeGate({
            "trace": {"evidence_gate": {**gate_base, "passed": True, "self_check": {"outcome": "complete"}},
                      "retrieval": {"strategy": "hybrid_rerank"}},
            "retrieval_candidates": candidates,
            "final_answer": "", "turn_status": "failed", "stop_reason": "agent_invalid_citation",
        }), retry_delay=0,
    ))
    assert agent_failed["status"] == "failed" and "生成失败" in agent_failed["error"]

    raised = asyncio.run(evaluate_refusal_case(
        case, run_id="run", gate_graph=FakeGate(error=RuntimeError("graph failure")), retry_delay=0,
    ))
    assert raised["status"] == "failed" and raised["error"] == "graph:RuntimeError"
    assert raised["duration_seconds"] >= 0
    assert raised["usage"]["calls"][0]["total_tokens"] is None
    assert raised["usage"]["calls"][0]["cost_status"] == "unknown"


def test_isolated_knowledge_gate_runs_production_gate_and_agent_nodes(make_app, monkeypatch):
    app = make_app(FakeChatModel(turns=[{"text": "七天内可以退货[1]"}]))

    class FakeKnowledge:
        strategy = "hybrid_rerank"
        score_type = "Rerank"
        rerank_min_score = 0.05

        def __init__(self, *args, **kwargs):
            pass

        def search_with_diagnostics(self, keyword, category=None):
            return {"results": [{
                "rank": 1, "id": 1, "score": 0.9, "eligible": True,
                "section_path": "政策 > 退货", "question": "退货政策", "answer": "七天内可以退货",
                "category": "政策", "content_type": "policy", "is_key_clause": True,
            }], "diagnostics": {"batch_eligible": True, "best_score": 0.9}}

    monkeypatch.setattr(gate_module, "KnowledgeBase", FakeKnowledge)
    engine = SimpleNamespace(settings=app.state.settings, database=app.state.database,
                             store=None, embeddings=None, reranker=None,
                             understanding=None, guard=None, model=app.state.chat_model)
    graph = build_knowledge_gate(engine, registry=ToolRegistry([]))
    final = asyncio.run(graph.ainvoke(state_for_case(small_case("D1", "D_absent", points=[]), "run")))
    assert final["trace"]["evidence_gate"]["passed"] is True
    assert final["final_answer"] == "七天内可以退货[1]"
    assert final["turn_status"] == "succeeded"

    class EmptyKnowledge(FakeKnowledge):
        def search_with_diagnostics(self, keyword, category=None):
            return {"results": [], "diagnostics": {"batch_eligible": False}}

    monkeypatch.setattr(gate_module, "KnowledgeBase", EmptyKnowledge)
    empty_graph = build_knowledge_gate(engine, registry=ToolRegistry([]))
    empty = asyncio.run(empty_graph.ainvoke(state_for_case(small_case("D2", "D_absent", points=[]), "run")))
    assert empty["evidence_strength"] == "weak"
    assert empty["stop_reason"] == "knowledge_no_recall"


def test_isolated_gate_keeps_threshold_selfcheck_partial_and_error_paths(make_app, monkeypatch):
    app = make_app(FakeChatModel(turns=[{"text": "七天内可以退货[1]"}]))
    settings = app.state.settings.model_copy(update={
        "evidence_confidence_threshold": 0.99,
        "evidence_selfcheck": True,
    })

    class FakeKnowledge:
        strategy = "hybrid_rerank"
        score_type = "Rerank"
        rerank_min_score = 0.05

        def __init__(self, *args, **kwargs):
            pass

        def search_with_diagnostics(self, keyword, category=None):
            return {"results": [{
                "rank": 1, "id": 1, "score": 0.9, "eligible": True,
                "section_path": "政策 > 退货", "question": "退货政策", "answer": "七天内可以退货",
                "category": "政策", "content_type": "policy", "is_key_clause": True,
            }], "diagnostics": {"batch_eligible": True, "best_score": 0.9}}

    monkeypatch.setattr(gate_module, "KnowledgeBase", FakeKnowledge)
    partial_model = FakeChatModel(
        turns=[{"text": "七天内可以退货[1]"}],
        structured_queue=[{"outcome": "partial", "reason": "还需确认订单",
                           "missing": ["customer"], "source_ids": [1]}],
    )
    engine = SimpleNamespace(settings=settings, database=app.state.database,
                             store=None, embeddings=None, reranker=None,
                             understanding=None, guard=None, model=partial_model)
    graph = build_knowledge_gate(engine, registry=ToolRegistry([]))
    final = asyncio.run(graph.ainvoke(state_for_case(small_case("D3", "D_absent", points=[]), "run")))
    assert final["trace"]["evidence_gate"]["self_check"]["outcome"] == "partial"
    assert final["trace"]["evidence_gate"]["passed"] is True
    assert final["final_answer"] == "七天内可以退货[1]"

    error_model = FakeChatModel(structured_queue=[RuntimeError("selfcheck timeout")])
    error_engine = SimpleNamespace(settings=settings, database=app.state.database,
                                   store=None, embeddings=None, reranker=None,
                                   understanding=None, guard=None, model=error_model)
    error_graph = build_knowledge_gate(error_engine, registry=ToolRegistry([]))
    error_final = asyncio.run(error_graph.ainvoke(
        state_for_case(small_case("D4", "D_absent", points=[]), "run")
    ))
    assert error_final["trace"]["evidence_gate"]["self_check"]["outcome"] == "error"
    assert error_final["stop_reason"] == "knowledge_self_check_error"


def test_generation_runner_reuses_saved_answer_when_only_judge_failed(tmp_path):
    storage = RunStorage(tmp_path / "runs")
    case, absent = small_case(), small_case("D1", "D_absent", points=[])
    run = {"id": "r1", "generation_total": 4, "refusal_total": 1, "message": ""}
    storage.save_run(run)
    for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        storage.save_retrieval("r1", {"id": case["id"], "strategy": strategy,
                                      "status": "completed", "hits": hits()})
    engine = SimpleNamespace(settings=SimpleNamespace(rag_eval_concurrency=2), model=None)
    answer = FakeChatModel(turns=[{"text": "七天内可以退货[1]，不影响二次销售[2]"}] * 4)
    coverage = FakeChatModel(structured_queue=[{"covered_count": 2}] * 4)
    faithful = FakeChatModel(structured_queue=[{"faithful": True}])
    gate = FakeGate({"trace": {"evidence_gate": {"passed": False, "reason": "知识不足"},
                               "retrieval": {"strategy": "hybrid_rerank"}},
                     "final_answer": "兜底", "turn_status": "succeeded",
                     "stop_reason": "knowledge_weak_evidence"})
    asyncio.run(run_generation(engine, storage, "r1", [case, absent], run, lambda: False,
                               models=(answer, coverage, faithful, gate), retry_delay=0))
    rows = storage.results("r1")
    assert len(rows) == 5
    assert all(row["status"] == "completed" for row in rows)
    assert run["generation_completed"] == 4 and run["refusal_completed"] == 1

    dense = next(row for row in rows if row["strategy"] == "dense")
    dense["status"] = "failed"
    dense["metrics"] = {}
    storage.save_result("r1", dense)
    answer_again = FakeChatModel(fail=True)
    asyncio.run(run_generation(engine, storage, "r1", [case, absent], run, lambda: False,
                               models=(answer_again, FakeChatModel(structured_queue=[{"covered_count": 2}]),
                                       FakeChatModel(fail=True), gate), retry_delay=0))
    resumed = next(row for row in storage.results("r1") if row["strategy"] == "dense")
    assert resumed["status"] == "completed" and resumed["metrics"]["answer_coverage"] == 1.0
    assert answer_again.seen == []


def test_generation_runner_records_unexpected_task_exception(monkeypatch, tmp_path):
    storage = RunStorage(tmp_path / "runs")
    case = small_case()
    run = {"id": "task-error", "generation_total": 4, "message": ""}
    storage.save_run(run)
    for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        storage.save_retrieval("task-error", {"id": case["id"], "strategy": strategy,
                                              "status": "completed", "hits": hits()})

    async def boom(*args, **kwargs):
        raise TypeError("cancelled callback mismatch")

    monkeypatch.setattr(generation_module, "evaluate_generation_case", boom)
    engine = SimpleNamespace(settings=SimpleNamespace(rag_eval_concurrency=2), model=None)
    asyncio.run(run_generation(engine, storage, "task-error", [case], run, lambda: False,
                               models=(object(), object(), object(), object()), retry_delay=0))
    rows = storage.results("task-error")
    assert len(rows) == 4
    assert all(row["status"] == "failed" and row["stage"] == "task" for row in rows)
    assert all(row["error"] == "task:TypeError" for row in rows)
    assert run["generation_failed"] == 4


def test_report_excludes_failed_rows_and_keeps_original_conditions():
    case = small_case()
    absent = small_case("D1", "D_absent", points=[])
    run = {"id": "run", "mode": "original_caliber", "status": "completed_with_errors",
           "dataset_version": "python-original-20261029", "knowledge_version": "kb / 1 块",
           "total": 8, "generation_total": 4, "generation_completed": 2, "generation_failed": 1,
           "refusal_total": 1, "refusal_completed": 1, "refusal_failed": 1, "updated_at": "now",
           "snapshot": {"config": {"llm_model": "test-model", "rag_eval_concurrency": 2}}}
    retrievals = [
        {"id": "T1", "strategy": "dense", "status": "completed", "hits": hits()},
        {"id": "T1", "strategy": "bm25", "status": "failed", "hits": []},
    ]
    results = [
        {"id": "T1", "bucket": "A_policy", "strategy": "dense", "status": "completed",
         "metrics": {"answer_coverage": 1.0}},
        {"id": "T1", "bucket": "A_policy", "strategy": "bm25", "status": "failed", "metrics": {}},
        {"id": "T1", "bucket": "A_policy", "strategy": "hybrid_rerank", "status": "completed",
         "metrics": {"answer_coverage": 0.5, "faithfulness": True}},
        {"id": "D1", "bucket": "D_absent", "strategy": "online_refusal", "status": "completed",
         "refused": True},
        {"id": "D1", "bucket": "D_absent", "strategy": "online_refusal", "status": "failed"},
    ]
    report = build(run, retrievals, results, [case, absent])
    assert report["retrieval"]["recall@5"]["dense"]["A_policy"]["n"] == 1
    assert report["answer_coverage"]["dense"]["A_policy"]["n"] == 1
    assert report["answer_coverage"]["bm25"]["A_policy"]["value"] is None
    assert report["faithfulness"]["A_policy"]["n"] == 1
    assert report["refusal"]["value"] == 1.0 and report["refusal"]["total"] == 1
    assert report["failures"]["retrieval"][0]["strategy"] == "bm25"
    text = markdown(report)
    assert "失败和未完成样本不进入分母" in text
    assert "D 桶在隔离知识出口图中运行生产" in text


def test_report_records_usage_runtime_and_marks_unknown_cost():
    case = small_case()
    absent = small_case("D1", "D_absent", points=[])
    run = {
        "id": "usage-run", "mode": "original_caliber", "status": "completed_with_errors",
        "dataset_version": "python-original-20261029", "knowledge_version": "kb / 1 块",
        "total": 1, "generation_total": 1, "generation_completed": 1, "generation_failed": 1,
        "refusal_total": 1, "refusal_completed": 1, "refusal_failed": 0, "updated_at": "now",
        "execution_seconds": 2.5, "total_execution_seconds": 3.0,
        "retrieval_seconds": 0.2, "generation_seconds": 2.0,
        "snapshot": {"config": {"llm_model": "test-model", "rag_eval_concurrency": 2}},
    }
    retrievals = [{"id": "T1", "strategy": "dense", "status": "completed", "hits": hits()}]
    results = [
        {"id": "T1", "bucket": "A_policy", "strategy": "dense", "status": "completed",
         "metrics": {"answer_coverage": 1.0}, "duration_seconds": 0.3,
         "usage": {"calls": [{"stage": "answer", "input_tokens": 10, "output_tokens": 5,
                                "total_tokens": 15, "cost": None, "currency": None,
                                "cost_status": "unknown", "elapsed_seconds": 0.2}]}},
        {"id": "T1", "bucket": "A_policy", "strategy": "bm25", "status": "failed",
         "stage": "coverage", "error": "TimeoutError", "metrics": {}, "duration_seconds": 0.4,
         "usage": {"calls": [{"stage": "coverage", "input_tokens": None, "output_tokens": None,
                                "total_tokens": None, "cost": None, "currency": None,
                                "cost_status": "unknown", "elapsed_seconds": 0.4}]}},
        {"id": "D1", "bucket": "D_absent", "strategy": "online_refusal", "status": "completed",
         "refused": True, "duration_seconds": 0.5,
         "usage": {"calls": [{"stage": "production_gate_graph", "input_tokens": 8,
                                "output_tokens": 2, "total_tokens": 10, "cost": None,
                                "currency": None, "cost_status": "unknown",
                                "tokens_status": "partial", "elapsed_seconds": 0.5}]}},
    ]
    report = build(run, retrievals, results, [case, absent])
    assert report["usage"]["generation"]["calls"] == 2
    assert report["usage"]["generation"]["total_tokens"] == 15
    assert report["usage"]["generation"]["cost_status"] == "unknown"
    assert report["usage"]["generation"]["cost"] is None
    assert report["usage"]["refusal"]["total_tokens"] == 10
    assert report["usage"]["refusal"]["tokens_status"] == "partial"
    assert report["usage"]["total"]["tokens_status"] == "partial"
    assert report["usage"]["retrieval"]["tracked"] is False
    assert report["usage"]["runtime"]["current_execution_seconds"] == 2.5
    assert report["usage"]["runtime"]["total_execution_seconds"] == 3.0
    assert report["failures"]["generation"][0]["duration_seconds"] == 0.4
    text = markdown(report)
    assert "token 15（部分捕获；仅 1/2 次调用返回，其余未知）" in text
    assert "token 10（部分捕获；未覆盖的调用记为未知）" in text
    assert "费用未知（服务未返回费用）" in text
    assert "本次执行：2.500 秒；历次执行累计：3.000 秒" in text
    assert "生成失败 T1（bm25，coverage）：耗时 0.400 秒" in text
    assert "D 桶失败 D1" not in text  # 本次没有 D 桶失败项


def test_report_sums_returned_cost_and_does_not_guess_missing_price():
    case = small_case()
    absent = small_case("D1", "D_absent", points=[])
    run = {"id": "cost-run", "mode": "original_caliber", "status": "completed",
           "dataset_version": "python-original-20261029", "knowledge_version": "kb / 1 块",
           "total": 1, "generation_total": 1, "generation_completed": 1, "generation_failed": 0,
           "refusal_total": 1, "refusal_completed": 1, "refusal_failed": 0, "updated_at": "now",
           "snapshot": {"config": {}}}
    results = [
        {"id": "T1", "bucket": "A_policy", "strategy": "dense", "status": "completed",
         "metrics": {"answer_coverage": 1.0}, "duration_seconds": 0.1,
         "usage": {"calls": [{"stage": "answer", "input_tokens": 1, "output_tokens": 1,
                                "total_tokens": 2, "cost": 0.01, "currency": "USD",
                                "cost_status": "known", "elapsed_seconds": 0.1}]}},
        {"id": "D1", "bucket": "D_absent", "strategy": "online_refusal", "status": "completed",
         "refused": True, "duration_seconds": 0.1,
         "usage": {"calls": [{"stage": "production_gate_graph", "input_tokens": 1,
                                "output_tokens": 1, "total_tokens": 2, "cost": 0.02,
                                "currency": "USD", "cost_status": "known", "elapsed_seconds": 0.1}]}},
    ]
    report = build(run, [], results, [case, absent])
    assert report["usage"]["generation"]["cost_status"] == "known"
    assert report["usage"]["generation"]["cost"] == pytest.approx(0.01)
    assert report["usage"]["total"]["cost"] == pytest.approx(0.03)
    text = markdown(report)
    assert "费用 0.010000 USD" in text and "费用 0.030000 USD" in text


def test_report_marks_d_bucket_initial_zero_tokens_as_unknown():
    absent = small_case("D1", "D_absent", points=[])
    run = {"id": "d-zero", "mode": "original_caliber", "status": "completed",
           "dataset_version": "python-original-20261029", "knowledge_version": "kb / 1 块",
           "total": 0, "generation_total": 0, "generation_completed": 0, "generation_failed": 0,
           "refusal_total": 1, "refusal_completed": 1, "refusal_failed": 0, "updated_at": "now",
           "snapshot": {"config": {}}}
    results = [{"id": "D1", "bucket": "D_absent", "strategy": "online_refusal",
                "status": "completed", "refused": True, "duration_seconds": 0.5,
                "usage": {"calls": [{"stage": "production_gate_graph", "input_tokens": None,
                                       "output_tokens": None, "total_tokens": None,
                                       "tokens_status": "unknown", "cost": None,
                                       "currency": None, "cost_status": "unknown",
                                       "elapsed_seconds": 0.5}]}}]
    report = build(run, [], results, [absent])
    assert report["usage"]["refusal"]["tokens_status"] == "unknown"
    assert report["usage"]["refusal"]["total_tokens"] is None
    assert report["usage"]["total"]["tokens_status"] == "unknown"
    text = markdown(report)
    assert "token 未知（1 次调用未返回完整用量）" in text


class FakeEngine:
    def __init__(self, settings, root, run):
        self.settings = settings
        self.database = SimpleNamespace(engine=SimpleNamespace(dispose=lambda: None))

    def prepare(self):
        pass


async def fake_retrieval(engine, storage, run_id, cases, run, cancelled, on_retrieval=None):
    for case in cases:
        for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            storage.save_retrieval(run_id, {"id": case["id"], "bucket": case["bucket"],
                                            "query": case["query"], "strategy": strategy,
                                            "status": "completed", "hits": hits()})


async def fake_generation(engine, storage, run_id, cases, run, cancelled, models=None):
    for case in cases:
        for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            storage.save_result(run_id, {"id": case["id"], "bucket": case["bucket"],
                                         "strategy": strategy, "status": "completed",
                                         "metrics": {"answer_coverage": 1.0,
                                                     "faithfulness": True if strategy == "hybrid_rerank" else None},
                                         "duration_seconds": 0.01,
                                         "usage": {"calls": [{"stage": "answer", "input_tokens": 8,
                                                                "output_tokens": 2, "total_tokens": 10,
                                                                "cost": None, "currency": None,
                                                                "cost_status": "unknown", "elapsed_seconds": 0.01}]}})
        if case["bucket"] == "D_absent":
            storage.save_result(run_id, {"id": case["id"], "bucket": case["bucket"],
                                         "strategy": "online_refusal", "status": "completed", "refused": True,
                                         "duration_seconds": 0.02,
                                         "usage": {"calls": [{"stage": "production_gate_graph",
                                                                "input_tokens": 9, "output_tokens": 1,
                                                                "total_tokens": 10, "cost": None,
                                                                "currency": None, "cost_status": "unknown",
                                                                "elapsed_seconds": 0.02}]}})


def test_manager_uses_separate_storage_and_writes_report(make_app, tmp_path):
    app = make_app(FakeChatModel(), retrieval_min_score=0.0)
    index_chunks(app, [dict(category="政策", questions="退货政策", answer="七天内可以退货。",
                            section_path="政策 > 退货政策")])
    manager = OriginalEvaluationManager(
        app.state.settings, app.state.database, tmp_path / "original",
        dataset_loader=lambda: [small_case()], engine_factory=FakeEngine,
        retrieval_runner=fake_retrieval, generation_runner=fake_generation,
        model_builder=lambda engine: None,
    )
    run = manager.create(launch=False)
    asyncio.run(manager.execute(run["id"]))
    final = manager.storage.get_run(run["id"])
    assert final["status"] == "completed"
    assert manager.storage.root == (tmp_path / "original").resolve()
    assert (manager.storage.root / run["id"] / "report.json").exists()
    report = json.loads((manager.storage.root / run["id"] / "report.json").read_text())
    assert report["meta"]["mode"] == "original_caliber"
    assert report["answer_coverage"]["dense"]["A_policy"]["value"] == 1.0
    assert report["usage"]["generation"]["calls"] == 4
    assert report["usage"]["generation"]["cost_status"] == "unknown"
    assert report["usage"]["runtime"]["current_execution_seconds"] is not None
    assert report["usage"]["runtime"]["total_execution_seconds"] >= 0
    assert "费用未知（服务未返回费用）" in (manager.storage.root / run["id"] / "report.md").read_text()
    assert not (Path(app.state.settings.rag_eval_dir) / run["id"]).exists()

    changed = small_case()
    changed["query"] = "已变化"
    manager.dataset_loader = lambda: [changed]
    with pytest.raises(ValueError, match="变化"):
        manager.resume(run["id"], launch=False)


def test_manager_passes_zero_argument_cancelled_to_generation(make_app, tmp_path):
    app = make_app(FakeChatModel(), retrieval_min_score=0.0)
    index_chunks(app, [dict(category="政策", questions="退货政策", answer="七天内可以退货。",
                            section_path="政策 > 退货政策")])
    seen = {}

    async def check_cancelled(engine, storage, run_id, cases, run, cancelled, models=None):
        seen["cancelled"] = cancelled()

    manager = OriginalEvaluationManager(
        app.state.settings, app.state.database, tmp_path / "original",
        dataset_loader=lambda: [small_case()], engine_factory=FakeEngine,
        retrieval_runner=fake_retrieval, generation_runner=check_cancelled,
        model_builder=lambda engine: None,
    )
    run = manager.create(launch=False)
    asyncio.run(manager.execute(run["id"]))
    assert seen == {"cancelled": False}
    assert manager.storage.get_run(run["id"])["status"] == "generation_incomplete"


def test_original_snapshot_includes_production_gate_and_safe_config(make_app, tmp_path):
    app = make_app(FakeChatModel(), retrieval_min_score=0.0)
    index_chunks(app, [dict(category="政策", questions="退货政策", answer="七天内可以退货。",
                            section_path="政策 > 退货政策")])
    manager = OriginalEvaluationManager(
        app.state.settings, app.state.database, tmp_path / "original",
        dataset_loader=lambda: [small_case()], engine_factory=FakeEngine,
        retrieval_runner=fake_retrieval, generation_runner=fake_generation,
        model_builder=lambda engine: None,
    )
    snapshot = manager.snapshot([small_case()])
    for name in (
        "agent/workflow.py", "agent/react.py", "agent/state.py",
        "flywheel/confidence.py", "flywheel/selfcheck.py",
        "rag_eval/original_gate.py", "tools/builtin/faq.py",
        "rag_eval/original_usage.py",
    ):
        assert name in snapshot["implementation"]
    config = snapshot["config"]
    assert "evidence_confidence_threshold" in config
    assert "evidence_selfcheck" in config
    assert "retrieval_strategy" in config
    assert "database_url" not in config
    assert not any("api_key" in key or "secret" in key for key in config)
    serialized = json.dumps(snapshot, ensure_ascii=False)
    assert "test-key" not in serialized and "test-embedding-key" not in serialized

    run = manager.create(launch=False)
    saved = manager.storage.get_run(run["id"])
    saved["snapshot"]["implementation"]["agent/workflow.py"] += "\n# changed"
    manager.storage.save_run(saved)
    with pytest.raises(ValueError, match="变化"):
        manager.resume(run["id"], launch=False)

    saved = manager.storage.get_run(run["id"])
    saved["snapshot"]["config"]["evidence_selfcheck"] = not saved["snapshot"]["config"]["evidence_selfcheck"]
    manager.storage.save_run(saved)
    with pytest.raises(ValueError, match="变化"):
        manager.resume(run["id"], launch=False)


def test_manager_marks_all_generation_failures_incomplete_not_zero(make_app, tmp_path):
    app = make_app(FakeChatModel(), retrieval_min_score=0.0)
    index_chunks(app, [dict(category="政策", questions="退货政策", answer="七天内可以退货。",
                            section_path="政策 > 退货政策")])

    async def failed_generation(engine, storage, run_id, cases, run, cancelled, models=None):
        for case in cases:
            for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank"):
                storage.save_result(run_id, {"id": case["id"], "bucket": case["bucket"],
                                             "strategy": strategy, "status": "failed",
                                             "stage": "answer", "error": "RuntimeError", "metrics": {}})

    manager = OriginalEvaluationManager(
        app.state.settings, app.state.database, tmp_path / "original",
        dataset_loader=lambda: [small_case()], engine_factory=FakeEngine,
        retrieval_runner=fake_retrieval, generation_runner=failed_generation,
        model_builder=lambda engine: None,
    )
    run = manager.create(launch=False)
    asyncio.run(manager.execute(run["id"]))
    assert manager.storage.get_run(run["id"])["status"] == "generation_incomplete"
    report = json.loads((manager.storage.root / run["id"] / "report.json").read_text())
    assert report["answer_coverage"]["dense"]["A_policy"]["value"] is None


def test_cli_dry_run_does_not_load_settings_or_call_models(monkeypatch, capsys):
    def forbidden():
        raise AssertionError("dry-run 不应加载真实模型配置")

    monkeypatch.setattr("app.config.load_settings", forbidden)
    assert main(["--dry-run", "--ids", "A1", "D1"]) == 0
    output = capsys.readouterr().out
    assert "未调用模型" in output
    assert "检索组合：4" in output and "生成：4" in output and "D 桶拒答：1" in output


def test_cli_rejects_unknown_id_and_resume_without_live():
    with pytest.raises(SystemExit):
        main(["--dry-run", "--ids", "NOPE"])
    with pytest.raises(SystemExit):
        main(["--resume", "run-id"])


def test_cli_live_wires_independent_manager_without_real_models(monkeypatch, tmp_path, capsys):
    seen = {}

    class FakeManager:
        def __init__(self, settings, database, root):
            self.storage = SimpleNamespace(root=Path(root), get_run=self.get_run)

        def create(self, **kwargs):
            seen.update(kwargs)
            return {"id": "run-1"}

        def get_run(self, run_id):
            return {"id": run_id, "status": "completed", "failed": 0,
                    "completed": 8, "generation_completed": 0,
                    "generation_failed": 0, "refusal_completed": 0,
                    "message": "完成"}

        def public(self, run):
            return run

    from app.rag_eval import original_manager
    monkeypatch.setattr("app.config.load_settings",
                        lambda: SimpleNamespace(rag_eval_dir=tmp_path / "rag-eval",
                                                database_url="sqlite://"))
    monkeypatch.setattr("app.db.database.Database", lambda url: object())
    monkeypatch.setattr(original_manager, "OriginalEvaluationManager", FakeManager)
    assert main(["--live", "--ids", "A1", "--skip-gen"]) == 0
    assert seen["skip_gen"] is True and seen["ids"] == ["A1"]
    assert "run-1" in capsys.readouterr().out
