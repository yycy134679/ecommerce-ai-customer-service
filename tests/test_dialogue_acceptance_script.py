import json

import pytest

from scripts.dialogue_acceptance import build_report, choose_order, load_groups


def test_load_groups_reads_titles_and_turns(tmp_path):
    source = tmp_path / "groups.json"
    source.write_text(
        json.dumps({"groups": [{"id": "N1", "title": "发票", "turns": ["订单 1001 能开票吗？"]}]}),
        encoding="utf-8",
    )
    groups = load_groups(source)
    assert groups == [{"id": "N1", "title": "发票", "turns": ["订单 1001 能开票吗？"]}]


def test_load_groups_rejects_duplicate_or_empty_turns(tmp_path):
    source = tmp_path / "groups.json"
    source.write_text(
        json.dumps({"groups": [{"id": "N1", "turns": []}, {"id": "N1", "turns": ["你好"]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_groups(source)


def test_choose_order_prefers_mentioned_id_then_product_then_first():
    orders = [
        {"order_id": "2002", "product_name": "自动饮水机"},
        {"order_id": "1001", "product_name": "智能猫砂盆"},
    ]
    assert choose_order({"orders": orders}, "还是看 1001 吧") == "1001"
    assert choose_order({"orders": orders}, "猫砂盆那单") == "1001"
    assert choose_order({"orders": orders}, "不知道是哪单") == "2002"


def test_build_report_writes_json_and_markdown(tmp_path):
    summary = {
        "started": 1000.0,
        "ended": 2000.0,
        "seconds": 1.0,
        "text": "测试回复",
        "token_chunks": 2,
        "first_token": 1100.0,
        "last_token": 1900.0,
        "tools": [],
        "sources": [],
        "actions": [],
        "interrupt": None,
        "error": None,
        "done": {"status": "ok"},
        "names": ["token", "done"],
    }
    turns = {
        "base": "http://127.0.0.1:18041",
        "groups_file": "evaluations/dialogue/groups-batch2.json",
        "settings": {
            "model": "test-model",
            "reasoning": "low",
            "intent_backend": "chat",
            "intent_model": "test-model",
            "embedding_model": "test-embedding",
            "rerank_model": "test-rerank",
            "knowledge_rows": 1,
            "langfuse": "",
            "code": "abc123",
        },
        "tickets_before": {"total": 0, "by_type": {}},
        "tickets_after": {"total": 0, "by_type": {}},
        "groups": [
            {
                "id": "N1",
                "title": "发票",
                "session": "dialog-n1-test",
                "turns": [
                    {"kind": "text", "turn": 1, "request": "订单 1001 能开票吗？", "summary": summary},
                    {"kind": "select", "turn": 1, "request": {"order_id": "1001"}, "summary": summary},
                ],
            }
        ],
    }
    (tmp_path / "turns.json").write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
    judgments = {
        "N1": {
            "verdict": "通过",
            "notes": ["核对发票条件。"],
            "turns": [["通过", "说明开票条件。"], ["通过", "选择订单 1001。"]],
        }
    }
    judgments_path = tmp_path / "judgments.json"
    judgments_path.write_text(json.dumps(judgments, ensure_ascii=False), encoding="utf-8")

    build_report(tmp_path, judgments_path)

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["totals"] == {"text_calls": 1, "select_calls": 1, "traces": 0, "seconds": 2.0}
    assert report["groups"][0]["verdict"] == "通过"
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "全部组通过。" in markdown
    assert "N1 发票" in markdown
    assert "测试回复" in markdown


def test_build_report_rejects_missing_judgment(tmp_path):
    (tmp_path / "turns.json").write_text(
        json.dumps({"groups": [{"id": "N1", "title": "发票", "session": "s", "turns": []}]}),
        encoding="utf-8",
    )
    judgments_path = tmp_path / "judgments.json"
    judgments_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        build_report(tmp_path, judgments_path)
