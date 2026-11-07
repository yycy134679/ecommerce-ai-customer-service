import asyncio
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.db.models import KnowledgeChunk
from app.rag_eval.data import load_dataset, ranking_metrics, summarize
from app.rag_eval.engine import EvaluationEngine
from app.rag_eval.manager import EvaluationManager, EvaluationBusy
from app.rag_eval.storage import RunStorage
from tests.fakes import FakeChatModel
from tests.helpers import index_chunks


def small_case():
    return {"id": "T1", "query": "退货政策", "bucket": "A_policy", "should_refuse": False,
            "section_groups": [["政策 > 退货"]], "points": [{"text": "七天", "alternatives": []}],
            "issues": [], "expect_section": "退货", "expect_points": "七天"}


def app_with_knowledge(make_app):
    app = make_app(FakeChatModel(), retrieval_min_score=0.0)
    index_chunks(app, [dict(category="政策", questions="退货政策", answer="七天内可以退货。", section_path="政策 > 退货")])
    return app


class FakeEngine:
    calls = []
    def __init__(self, settings, root, run):
        self.database = SimpleNamespace(engine=SimpleNamespace(dispose=lambda: None))
    def prepare(self): pass
    async def plan(self, case): return {"normalized": case["query"], "expanded": case["query"], "vector": [1, 0]}


async def no_retrieval(engine, storage, run_id, cases, run, cancelled, on_retrieval=None):
    if cancelled(run_id):
        return
    for case in cases:
        for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            storage.save_retrieval(run_id, {"id": case["id"], "strategy": strategy, "hits": []})
            if strategy == "hybrid_rerank" and on_retrieval is not None:
                on_retrieval(case)
    run["retrieved"] = len(storage.retrievals(run_id))


def test_dataset_has_exact_300_ids_and_all_buckets():
    cases = load_dataset()
    assert len(cases) == len({c['id'] for c in cases}) == 300
    assert Counter(c['bucket'] for c in cases) == {f'{p}_{b}': 60 for p, b in [('A','policy'),('B','model'),('C','colloquial'),('D','absent'),('E','multi')]}
    # D3、D30 按知识库改判可答，A47 改判应拒，应拒总数 60 → 59。
    assert sum(c['should_refuse'] for c in cases) == 59
    assert next(c for c in cases if c['id']=='A22')['expect_points'] == '1000 元起 | 95 折'
    d3 = next(c for c in cases if c['id']=='D3')
    assert not d3['should_refuse'] and d3['query'] == '能不能把发票邮寄到我公司的另一个地址'
    assert d3['section_groups'] == [['可开票类型']] and d3['expect_points'] == '备注邮寄地址 | 快递费到付'
    d30 = next(c for c in cases if c['id']=='D30')
    assert not d30['should_refuse'] and d30['expect_points'] == '港澳台及海外暂不支持'
    a47 = next(c for c in cases if c['id']=='A47')
    assert a47['should_refuse'] and a47['points'] == []
    assert all(c['dataset_version'] == 'mewhelp-20261107' for c in cases)
    assert next(c for c in cases if c['id'] == 'A27')['expect_points'] == '2000 积分兑上门更换一次滤芯的服务 | 上门服务无需配送,不收取配送运费'
    assert next(c for c in cases if c['id'] == 'A28')['expect_points'] == '猫零食小样 | 单独配送时需支付 10 元基础运费 | 随商品订单配送时按订单商品实付金额计算基础运费'
    # 2026-11-07 复核订正的要点：原要点与知识库冲突（到账天数、纸质专票账户、退货运费区分、预售时效等）。
    # 要点同时用于证据覆盖的机械匹配，措辞须落在原文上。
    corrected = {
        'A12': '普通、银卡、金卡三档 | 每 1 元累计 1 积分',
        'A30': '快递费到付',
        'C50': '无理由退货的退回运费由买家承担 | 运费由平台承担',
        'E4': '7 天内 | 一次同款换货 | 往返运费由买家承担 | 往返运费由平台承担',
        'E13': '详情页标注的时间发货 | 不支持无理由退定金 | 尾款未按时支付的',
        'E24': '申请退款 | 原路退回 | 不承诺具体到账天数',
        'E27': '装进洗衣袋 | 轻柔模式冷水洗 | 内部垫芯不可机洗 | 保修 12 个月',
        'E33': '2000 积分兑上门更换一次滤芯的服务 | 1500 积分兑自动饮水机滤芯 3 片',
        'E46': '备注邮寄地址 | 快递费到付 | 开出后 3 个工作日内寄出',
    }
    by_id = {c['id']: c for c in cases}
    for case_id, expected in corrected.items():
        assert by_id[case_id]['expect_points'] == expected
        assert [p['text'] for p in by_id[case_id]['points']] == expected.split(' | ')
    b54 = next(c for c in cases if c['id']=='B54')
    assert b54['section_groups'] == [['MH-W20', 'MH-W60']]


def test_original_section_matching_keeps_source_substring_and_group_scoring():
    from app.rag_eval.report import case_retrieval
    case = {'should_refuse': False, 'source_section_match': 'substring',
            'section_groups': [['退货政策'], ['换货']],
            'points': [{'text': '七天', 'alternatives': []}]}
    hits = [{'section_path': '商品 FAQ / 退货政策', 'question': '七天内吗', 'answer': '可以'},
            {'section_path': '售后 / 换货流程', 'answer': '登记'}]
    result = case_retrieval(case, hits)
    assert result['recall@5'] == 1 and result['mrr'] == 0.75
    assert result['evidence'] == 1


def test_previous_pet300_dataset_still_loads():
    cases = load_dataset(Path('evaluations/pet300'))
    assert next(c for c in cases if c['id']=='D3')['resolution']
    assert not next(c for c in cases if c['id']=='D3')['should_refuse']
    assert len(next(c for c in cases if c['id']=='B54')['section_groups']) == 2


def test_ranking_uses_required_groups_and_alternatives():
    hits = [{'section_path': p} for p in ['错','甲替代','乙','甲替代']]
    score = ranking_metrics(hits, [['甲','甲替代'],['乙']], False)
    assert score == {'recall@1':0, 'recall@5':1, 'recall@10':1, 'mrr@10':0.5}
    assert ranking_metrics(hits, [], True)['mrr@10'] is None


def test_failed_rows_are_not_counted_as_zero_scores():
    rows = [{'strategy':'dense','status':'failed'}, {'strategy':'dense','status':'completed','metrics':{'answer_coverage':1, 'faithfulness':None}}]
    score = summarize(rows)['dense']
    assert score['failed'] == 1 and score['answer_coverage'] == 1 and score['answer_coverage_n'] == 1
    assert score['faithfulness'] is None


def test_progress_updates_preserve_snapshot_and_list_only_metadata(tmp_path):
    storage = RunStorage(tmp_path / "runs")
    snapshot = {"config": {"llm_model": "test"}, "cases": [small_case()], "knowledge": [],
                "implementation": {"example.py": "原始源码"}}
    run = {"id": "current", "status": "queued", "completed": 0, "snapshot": snapshot}
    storage.save_run(run)
    with storage.connect() as db:
        db.executescript("""
            CREATE TRIGGER snapshot_update_forbidden BEFORE UPDATE ON snapshots
            BEGIN SELECT RAISE(ABORT, '快照禁止重写'); END;
            CREATE TRIGGER snapshot_insert_forbidden BEFORE INSERT ON snapshots
            BEGIN SELECT RAISE(ABORT, '快照禁止重写'); END;
        """)
    run["snapshot"] = {"config": {}, "implementation": {"example.py": "运行中变更"}}
    run.update(status="running", completed=3)
    storage.update_run(run)
    saved = RunStorage(tmp_path / "runs").get_run("current")
    assert saved["completed"] == 3 and saved["snapshot"] == snapshot
    assert storage.runs() == [{"id": "current", "status": "running", "completed": 3,
                               "config": snapshot["config"]}]


def test_legacy_storage_is_readable_without_migration(tmp_path):
    import json

    storage = RunStorage(tmp_path / "runs")
    legacy = {"id": "legacy", "status": "paused", "snapshot": {
        "config": {"llm_model": "old"}, "cases": [small_case()], "knowledge": []}}
    payload = json.dumps(legacy, ensure_ascii=False)
    with storage.connect() as db:
        db.execute("INSERT INTO runs VALUES (?, ?)", (legacy["id"], payload))
    reopened = RunStorage(tmp_path / "runs")
    assert reopened.get_run("legacy") == legacy
    assert reopened.runs() == [{"id": "legacy", "status": "paused", "config": {"llm_model": "old"}}]
    with reopened.connect() as db:
        assert db.execute("SELECT payload FROM runs").fetchone()[0] == payload
        assert db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 0


def test_storage_recovery_resume_plan_and_version_guard(make_app, tmp_path, monkeypatch):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path/'runs', lambda:[small_case()], FakeEngine,
                                retrieval_runner=no_retrieval)
    run = manager.create(launch=False)
    manager.storage.save_plan(run['id'], 'T1', {'normalized':'固定计划', 'expanded':'固定计划', 'vector':[1,0]})
    manager.storage.save_result(run['id'], {'id':'T1','bucket':'A_policy','strategy':'dense','status':'completed','metrics':{}})
    asyncio.run(manager.execute(run['id']))
    assert manager.storage.get_run(run['id'])['completed'] == 4
    assert len(manager.storage.retrievals(run['id'])) == 4
    assert not hasattr(EvaluationEngine, 'evaluate')
    assert (manager.storage.root/run['id']/'report.md').exists()
    other = manager.create(launch=False)
    manager._recover()
    assert manager.storage.get_run(other['id'])['status'] == 'interrupted'
    with app.state.database.session() as session:
        row = session.get(KnowledgeChunk, 1); row.answer = '已变更'; session.commit()
    with pytest.raises(ValueError, match='变化'):
        manager.resume(other['id'])


def test_single_task_lock_and_cancellation(make_app, tmp_path):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path/'runs', lambda:[small_case()], FakeEngine,
                                retrieval_runner=no_retrieval)
    handle = manager._lock()
    try:
        with pytest.raises(EvaluationBusy): manager.create()
    finally: handle.close()
    run = manager.create(launch=False)
    manager.stop(run['id'])
    asyncio.run(manager.execute(run['id']))
    assert manager.storage.get_run(run['id'])['status'] == 'paused'
    assert manager.storage.results(run['id']) == []


def test_page_and_api_reject_empty_paid_run(make_app, tmp_path):
    app = app_with_knowledge(make_app)
    app.state.rag_eval = EvaluationManager(app.state.settings, app.state.database, tmp_path/'runs', lambda:[small_case()], FakeEngine,
                                           retrieval_runner=no_retrieval)
    with TestClient(app) as client:
        assert client.get('/rag-eval').status_code == 200
        assert client.get('/rag-eval.js').status_code == 200
        assert client.get('/api/rag-eval/dataset').json()['total'] == 300
        assert client.post('/api/rag-eval/runs',json={'ids':[]}).status_code == 422
        assert client.get('/api/rag-eval/runs/unknown').status_code == 404
        run = app.state.rag_eval.create(launch=False)
        assert client.get(f"/api/rag-eval/runs/{run['id']}/export?format=markdown").status_code == 200
        report = client.get(f"/api/rag-eval/runs/{run['id']}/report").json()
        assert report['meta']['knowledge_blocks'] == 1 and report['counts']['total'] == 4
        assert "answer" not in report["series"]
        assert "ledger" not in report
        assert "生成质量" in client.get("/rag-eval").text
        assert report["quality"]["enabled"] is False
        assert client.post(f"/api/rag-eval/runs/{run['id']}/ledger/T1",
                           json={"disposition": "已解决"}).status_code == 404


def test_legacy_run_cannot_resume_generation(make_app, tmp_path):
    app = app_with_knowledge(make_app)
    manager = EvaluationManager(app.state.settings, app.state.database, tmp_path / "runs",
                                lambda: [small_case()], FakeEngine, retrieval_runner=no_retrieval)
    run = manager.create(launch=False)
    saved = manager.storage.get_run(run["id"])
    saved.pop("mode")
    manager.storage.save_run(saved)
    with pytest.raises(ValueError, match="已移除"):
        manager.resume(run["id"])


def test_knowledge_restore_preserves_other_data(make_app, tmp_path, monkeypatch):
    import json
    from app.db.models import QaExtractionStaging, Conversation
    from app.knowledge.replace import rows, restore
    app = app_with_knowledge(make_app)
    database = app.state.database
    with database.session() as session:
        session.add(QaExtractionStaging(batch_no='旧批次', question='旧问题', answer='旧答案', category='政策'))
        session.add(Conversation(id='daily-session'))
        session.commit()
    chunks = rows(database, KnowledgeChunk)
    staging = rows(database, QaExtractionStaging)
    backup = tmp_path/'backup'; (backup/'documents').mkdir(parents=True)
    (backup/'documents'/'old.md').write_text('旧原文')
    (backup/'manifest.json').write_text(json.dumps({'previous_collection':'old_collection'}))
    (backup/'knowledge.json').write_text(json.dumps({'chunks':chunks,'staging':staging},default=lambda v:v.isoformat()))
    target = tmp_path/'knowledge'; target.mkdir(); (target/'new.md').write_text('新原文')
    env = tmp_path/'config.env'; env.write_text('MILVUS_COLLECTION=new_collection\nSHOP_NAME=保留\n')
    trash_dir = tmp_path/'trash'; trash_dir.mkdir()
    monkeypatch.setattr('app.knowledge.replace.trash',lambda p:p.rename(trash_dir/p.name))
    with database.session() as session:
        session.get(KnowledgeChunk, 1).answer = '新答案'; session.commit()
    restore(backup,database,target,env)
    assert rows(database,KnowledgeChunk) == chunks
    assert rows(database,QaExtractionStaging) == staging
    with database.session() as session:
        assert session.get(Conversation,'daily-session')
    assert (target/'old.md').read_text() == '旧原文'
    assert (trash_dir/'new.md').read_text() == '新原文'
    assert env.read_text() == 'MILVUS_COLLECTION=old_collection\nSHOP_NAME=保留\n'


def test_policy_overlay_rejects_changed_original_refusal_label(tmp_path, monkeypatch):
    import json
    import app.rag_eval.data as data
    root = tmp_path / "original"; root.mkdir()
    (root / "eval_ch04.jsonl").write_text(json.dumps(
        {"id": "D3", "bucket": "D_absent", "query": "问", "expect_section": [], "expect_points": [],
         "should_refuse": False}, ensure_ascii=False) + "\n", encoding="utf-8")
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"version": "v", "cases": {"D3": {
        "original_points": [], "original_should_refuse": True, "should_refuse": False, "points": ["要点"]}}}),
        encoding="utf-8")
    monkeypatch.setattr(data, "DATASET_DIR", root)
    monkeypatch.setattr(data, "CURRENT_POLICY", policy)
    with pytest.raises(ValueError, match="原始拒答标签"):
        data.load_dataset(root)


# 覆盖层内容的指纹与版本号绑定：改了标注却没改版本号时，旧校准报告和旧运行会被当成最新。
# 修改 evaluations/current-shipping-20261029.json 的 cases 后，必须同时更新 version 和这里的指纹。
POLICY_FINGERPRINTS = {
    "mewhelp-20261107": "5342f1bc6db7538319c38faca1cf9f66c907536cdf8aabd010f370e6a8760cc5",
}


def test_policy_overlay_version_changes_with_content():
    import hashlib
    import json
    from app.rag_eval.data import CURRENT_POLICY
    policy = json.loads(CURRENT_POLICY.read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(
        json.dumps(policy["cases"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert policy["version"] in POLICY_FINGERPRINTS, "新版本号需要登记指纹"
    assert POLICY_FINGERPRINTS[policy["version"]] == fingerprint, "标注内容已变化，请更新 version 并登记新指纹"
