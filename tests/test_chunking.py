from __future__ import annotations

from pathlib import Path

import pytest

from app.knowledge.chunking import load_documents, parse_document, split_section
from app.knowledge.errors import DocumentError


def write_doc(path: Path, text: str) -> Path:
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def test_document_fields_and_key_clause(tmp_path):
    doc = write_doc(
        tmp_path / "policy.md",
        """
---
title: 退货政策
content_type: policy
---

## 七天无理由退货【关键条款】

签收后 7 天内可以退货。

### 地区运费

满 99 元包邮。
""",
    )
    chunks = parse_document(doc)

    assert [chunk.questions for chunk in chunks] == ["七天无理由退货", "地区运费"]
    assert chunks[0].category == "退货政策"
    assert chunks[0].section_path == "退货政策 > 七天无理由退货"
    assert chunks[0].is_key_clause is True
    assert chunks[0].content_type == "policy"
    assert chunks[1].category == "退货政策 > 七天无理由退货"
    assert chunks[1].section_path == "退货政策 > 七天无理由退货 > 地区运费"
    assert chunks[1].is_key_clause is False
    assert "【关键条款】" not in chunks[0].section_path


def test_empty_sections_are_skipped_and_duplicates_removed(tmp_path):
    doc = write_doc(
        tmp_path / "faq.md",
        """
---
title: 商品常见问题
content_type: faq
---

## 空章节

## 退货

### 可以退吗？

七天内可以退。

### 可以退吗？

七天内可以退。
""",
    )
    chunks = parse_document(doc)
    assert [chunk.questions for chunk in chunks] == ["可以退吗？"]


def test_long_section_splits_with_sentence_overlap():
    sentences = [
        f"这是第{index}句说明，内容用于验证递归切分和句子边界。"
        for index in range(30)
    ]
    text = "\n\n".join(
        "".join(sentences[start : start + 6]) for start in range(0, 30, 6)
    )
    chunks = split_section(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 580 for chunk in chunks)
    assert all(chunk.startswith("这是第") for chunk in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        overlap = 0
        for size in range(min(80, len(previous), len(current)), 0, -1):
            if previous.endswith(current[:size]):
                overlap = size
                break
        assert overlap <= 80
        assert overlap > 0
        assert current[:overlap].rstrip()[-1] in "。！？；"


def test_large_table_splits_by_rows_and_repeats_header():
    rows = "\n".join(f"| 地区{index} | {index} 元 |" for index in range(1, 13))
    text = (
        "下表列出地区运费。\n\n"
        "| 地区 | 运费 |\n| --- | --- |\n"
        + rows
    )
    chunks = split_section(text)
    tables = [chunk for chunk in chunks if chunk.startswith("| 地区 |")]

    assert len(tables) == 2
    for table in tables:
        lines = table.splitlines()
        assert lines[0] == "| 地区 | 运费 |"
        assert lines[1] == "| --- | --- |"
        assert len(lines) <= 12


def test_long_paragraph_prefers_newline_before_sentence_split():
    text = "甲" * 300 + "\n" + "乙" * 300
    chunks = split_section(text)

    assert len(chunks) == 2
    assert "甲" in chunks[0] and "乙" not in chunks[0]
    assert "乙" in chunks[1] and "甲" not in chunks[1]


def test_long_paragraph_uses_english_comma_before_hard_split():
    text = "a" * 300 + "," + "b" * 300
    chunks = split_section(text)

    assert len(chunks) == 2
    assert chunks[0].endswith(",")
    assert set(chunks[0].replace(",", "")) == {"a"}
    assert set(chunks[1]) == {"b"}


def test_single_sentence_over_limit_falls_back_to_single_character_split():
    text = "长" * 600
    chunks = split_section(text)

    assert [len(chunk) for chunk in chunks] == [500, 100]
    assert "".join(chunks) == text


def test_small_table_stays_with_text():
    text = (
        "运费规则如下。\n\n"
        "| 地区 | 运费 |\n| --- | --- |\n"
        "| 江浙沪 | 8 元 |\n"
    )
    chunks = split_section(text)
    assert len(chunks) == 1
    assert "| 江浙沪 | 8 元 |" in chunks[0]


def test_invalid_front_matter_is_reported(tmp_path):
    doc = write_doc(
        tmp_path / "bad.md",
        """
---
title: 缺少类型
---

## 章节

正文。
""",
    )
    with pytest.raises(DocumentError):
        parse_document(doc)


SOURCE_DOCUMENTS = (
    "after-sales-manual.md",
    "billing-shipping.md",
    "member-benefits.md",
    "product-faq.md",
    "product-specs.md",
    "returns-policy.md",
)


def test_repository_pet_docs_are_loadable_and_keep_source_wording():
    drafts = load_documents(Path("knowledge"))
    assert drafts
    assert set(SOURCE_DOCUMENTS) <= {p.name for p in Path("knowledge").glob("*.md")}
    assert all(d.content_type in {"faq", "policy", "manual", "spec"} for d in drafts)
    assert any("邮费即运费" in d.answer for d in drafts)
    assert any("MH-LP100" in d.section_path for d in drafts)


def test_original_documents_keep_knowledge_with_confirmed_shipping_and_warranty_policy():
    import json
    from collections import Counter
    snapshot = Path("data/original-project-20261029/online-knowledge.json")
    if not snapshot.exists():
        pytest.skip("本机原项目快照未安装")
    source = json.loads(snapshot.read_text())["rows"]
    fields = ("category", "questions", "answer", "section_path", "content_type", "is_key_clause")
    original = Counter(tuple(item[field] for field in fields) for item in source)
    current = Counter(
        tuple(getattr(item, field) for field in fields)
        for filename in SOURCE_DOCUMENTS
        for item in parse_document(Path("knowledge") / filename)
    )
    shipping = {
        "商品与购物 FAQ / 运费怎么算",
        "会员权益 / 积分怎么用",
        "开票与配送 / 运费与包邮",
    }
    # 电子类商品的规格块补充保修条款，保修说明列出电子类商品型号。
    warranty_specs = {
        "商品规格手册 / 智能猫砂盆 Pro(型号 MH-LP100)",
        "商品规格手册 / 智能猫砂盆 Lite(型号 MH-LP50)",
        "商品规格手册 / 智能猫砂盆 Max(型号 MH-LP200)",
        "商品规格手册 / 自动饮水机(型号 MH-W20)",
        "商品规格手册 / 自动饮水机 Plus(型号 MH-W40)",
        "商品规格手册 / 自动饮水机 Pro 不锈钢(型号 MH-W60)",
        "商品规格手册 / 自动喂食器 基础版(型号 MH-FD10)",
        "商品规格手册 / 自动喂食器 摄像头版(型号 MH-FD30)",
        "商品规格手册 / 全景看护摄像头(型号 MH-CAM1)",
    }
    # 会员折扣倒挂按常识修正：原为银卡 9 折、金卡 95 折，现为银卡 95 折、金卡 9 折。
    member_discount = {"会员权益 / 会员等级"}
    # 猫窝清洗口径统一到 FAQ：外套可机洗，原规格手册写的是可手洗。
    cat_nest = {"商品规格手册 / 四季保暖猫窝(型号 MH-NEST20)"}
    changed = shipping | warranty_specs | member_discount | cat_nest | {"售后手册 / 保修说明"}
    assert {item[3] for item in original - current} == changed
    assert {item[3] for item in current - original} == changed
    assert all("10 元" in item[2] for item in current if item[3] in shipping)
    assert all(
        "保修:整机保修 12 个月,自签收日起算" in item[2]
        for item in current
        if item[3] in warranty_specs
    )
    manual = next(item for item in current if item[3] == "售后手册 / 保修说明")
    assert all(model in manual[2] for model in ("MH-LP100", "MH-W40", "MH-FD30", "MH-CAM1"))
