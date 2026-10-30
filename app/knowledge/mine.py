from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, ValidationError

from ..config import Settings, load_settings
from ..db.database import Database
from ..model import build_chat_model, build_embedding_model
from ..prompts import mining_prompt
from ..repositories import knowledge as repo
from .chunking import ChunkDraft
from .text import embedding_text
from .vector_store import MilvusVectorStore, VectorStore, cosine
from .vectorize import vectorize_pending


DEFAULT_INPUT = Path("knowledge/history")


class QACategory(str, Enum):
    RETURN = "退货"
    EXCHANGE = "换货"
    REFUND = "退款"
    POSTAGE = "运费"
    LOGISTICS = "物流"
    INVOICE = "发票"
    PRODUCT = "商品"
    ORDER = "订单"
    AFTERSALES = "售后"
    OTHER = "其他"


class MinedQA(BaseModel):
    conversation_id: str = Field(description="输入会话里的 conversation_id")
    question: str = Field(description="顾客当时的真实问法")
    answer: str = Field(description="人工客服给出的通用店铺规则答案")
    category: QACategory = Field(description="问答分类")


class MinedBatch(BaseModel):
    items: list[MinedQA] = Field(default_factory=list)


@dataclass(frozen=True)
class MiningReport:
    batches_run: int
    batches_skipped: int
    extracted_rows: int
    processed_rows: int
    kept: int
    discarded: int
    duplicate_groups: int
    vectorized: int


def load_conversations(input_dir: Path) -> list[tuple[str, str, list[dict[str, Any]]]]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"历史对话目录不存在：{input_dir}")
    conversations: list[tuple[str, str, list[dict[str, Any]]]] = []
    for path in sorted(input_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path.name} 第 {line_no} 行不是合法 JSON") from exc
                conversation_id = str(item.get("conversation_id") or "").strip()
                messages = item.get("messages")
                if not conversation_id or not isinstance(messages, list):
                    raise ValueError(
                        f"{path.name} 第 {line_no} 行缺少 conversation_id 或 messages"
                    )
                conversations.append((path.name, conversation_id, messages))
    return conversations


async def mine_history(
    database: Database,
    input_dir: Path,
    model: BaseChatModel,
    settings: Settings,
    embeddings: Embeddings,
    store: VectorStore,
    progress=None,
) -> MiningReport:
    """抽取 → 暂存 → 整体去重 → 入库 → 向量化。只读人工客服导出文件。"""

    conversations = load_conversations(input_dir)
    batches_run = 0
    batches_skipped = 0
    extracted_rows = 0

    for filename in sorted({item[0] for item in conversations}):
        file_items = [item for item in conversations if item[0] == filename]
        for start in range(0, len(file_items), settings.mining_batch_size):
            batch = file_items[start : start + settings.mining_batch_size]
            end = start + len(batch)
            batch_no = f"{filename}#{start + 1}-{end}"
            if repo.batch_exists(database, batch_no):
                batches_skipped += 1
                continue

            items = await _extract_batch(model, settings, batch)
            rows = [
                {
                    "source_ref": f"{filename}#{item.conversation_id}",
                    "question": item.question.strip(),
                    "answer": item.answer.strip(),
                    "category": item.category.value,
                }
                for item in items
            ]
            if rows:
                repo.insert_staging_rows(database, batch_no, rows)
            else:
                # 空批次也留一条已丢弃的批次标记，重跑时按批次号跳过。
                repo.insert_staging_rows(
                    database,
                    batch_no,
                    [
                        {
                            "source_ref": "__batch__",
                            "question": "",
                            "answer": "",
                            "category": QACategory.OTHER.value,
                        }
                    ],
                    status="discarded",
                )
            extracted_rows += len(rows)
            batches_run += 1
            if progress is not None:
                progress(
                    f"抽取批次 {batch_no}：{len(batch)} 个会话，"
                    f"写入 {len(rows)} 条问答"
                )

    first_vectorized = vectorize_pending(
        database,
        store,
        embeddings,
        batch_size=max(settings.mining_batch_size, 1),
        progress=progress,
    )

    rows = repo.list_extracted(database)
    if not rows:
        return MiningReport(
            batches_run=batches_run,
            batches_skipped=batches_skipped,
            extracted_rows=extracted_rows,
            processed_rows=0,
            kept=0,
            discarded=0,
            duplicate_groups=0,
            vectorized=first_vectorized,
        )

    question_vectors = embeddings.embed_documents([row.question for row in rows])
    groups = _cluster(rows, question_vectors, settings.dedupe_threshold)

    candidates: list[ChunkDraft] = []
    group_indexes: list[list[int]] = []
    for group in groups:
        retained_index = max(
            group, key=lambda index: (len(rows[index].answer), -rows[index].id)
        )
        questions = _merge_questions(rows, group, retained_index)
        retained = rows[retained_index]
        candidates.append(
            ChunkDraft(
                category=retained.category,
                questions=questions,
                answer=retained.answer,
                section_path=f"历史对话 > {retained.category}",
                content_type="qa_mined",
                is_key_clause=False,
            )
        )
        group_indexes.append(group)

    candidate_vectors = embeddings.embed_documents(
        [
            embedding_text(item.category, item.questions, item.answer)
            for item in candidates
        ]
    )

    statuses: dict[int, str] = {}
    kept: list[ChunkDraft] = []
    duplicate_groups = 0
    for indexes, candidate, vector in zip(group_indexes, candidates, candidate_vectors):
        duplicate = repo.hash_exists(database, candidate.content_hash)
        if not duplicate:
            hits = store.search(vector, 1)
            duplicate = bool(hits and hits[0][1] >= settings.dedupe_threshold)
        if duplicate:
            duplicate_groups += 1
            for index in indexes:
                statuses[rows[index].id] = "discarded"
            continue
        retained_index = max(
            indexes, key=lambda index: (len(rows[index].answer), -rows[index].id)
        )
        for index in indexes:
            statuses[rows[index].id] = (
                "kept" if index == retained_index else "discarded"
            )
        kept.append(candidate)

    repo.apply_mining_results(database, kept, statuses)
    second_vectorized = vectorize_pending(
        database,
        store,
        embeddings,
        batch_size=max(settings.mining_batch_size, 1),
        progress=progress,
    )
    kept_count = sum(1 for status in statuses.values() if status == "kept")
    return MiningReport(
        batches_run=batches_run,
        batches_skipped=batches_skipped,
        extracted_rows=extracted_rows,
        processed_rows=len(rows),
        kept=kept_count,
        discarded=len(statuses) - kept_count,
        duplicate_groups=duplicate_groups,
        vectorized=first_vectorized + second_vectorized,
    )


async def _extract_batch(
    model: BaseChatModel,
    settings: Settings,
    batch: list[tuple[str, str, list[dict[str, Any]]]],
) -> list[MinedQA]:
    structured = model.with_structured_output(
        MinedBatch, method=settings.structured_output_method
    )
    payload = json.dumps(
        [
            {"conversation_id": conversation_id, "messages": messages}
            for _, conversation_id, messages in batch
        ],
        ensure_ascii=False,
    )
    result = await (mining_prompt | structured).ainvoke(
        {
            "conversations": payload,
            "categories": "、".join(item.value for item in QACategory),
        }
    )
    if isinstance(result, MinedBatch):
        parsed = result
    else:
        try:
            parsed = MinedBatch.model_validate(result)
        except ValidationError as exc:
            raise ValueError("模型抽取结果不符合约定结构") from exc

    allowed = {conversation_id for _, conversation_id, _ in batch}
    return [
        item
        for item in parsed.items
        if item.conversation_id in allowed
        and item.question.strip()
        and item.answer.strip()
    ]


def _cluster(rows, vectors, threshold: float) -> list[list[int]]:
    groups: list[list[int]] = []
    for index, vector in enumerate(vectors):
        for group in groups:
            if cosine(vector, vectors[group[0]]) >= threshold:
                group.append(index)
                break
        else:
            groups.append([index])
    return groups


def _merge_questions(rows, group: list[int], retained_index: int) -> str:
    ordered = [retained_index, *(index for index in group if index != retained_index)]
    questions: list[str] = []
    seen: set[str] = set()
    for index in ordered:
        question = " ".join(rows[index].question.split())
        if question and question not in seen:
            seen.add(question)
            questions.append(question)
    return "\n".join(questions)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="从人工客服对话导出中挖掘问答对")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="历史对话 JSONL 目录，默认 knowledge/history",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    database = Database(settings.database_url)
    report = asyncio.run(
        mine_history(
            database=database,
            input_dir=args.input,
            model=build_chat_model(settings),
            settings=settings,
            embeddings=build_embedding_model(settings),
            store=MilvusVectorStore(settings.milvus_uri, settings.milvus_collection, hybrid=True,
                                    embedding_text_format=settings.embedding_text_format),
            progress=print,
        )
    )
    print(
        "挖掘完成："
        f"运行 {report.batches_run} 批，跳过已处理 {report.batches_skipped} 批，"
        f"本次抽取 {report.extracted_rows} 条，处理 {report.processed_rows} 条，"
        f"保留 {report.kept} 条，丢弃 {report.discarded} 条"
        f"（其中与已有知识重复 {report.duplicate_groups} 组），"
        f"向量化 {report.vectorized} 条"
    )


if __name__ == "__main__":
    main()
