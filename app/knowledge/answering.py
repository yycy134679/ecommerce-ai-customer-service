"""先判断证据充分性，再发布答案。引用仅来自本轮知识块。"""
import json
import re
from dataclasses import dataclass

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from .reranking import edge_order
from .evidence_policy import GENERATION_INSTRUCTIONS

REFUSAL = "知识库没有足够依据回答这个问题，我无法确认。你可以补充商品型号或具体情况，也可以回复“转人工”。"


class EvidenceAnswer(BaseModel):
    sufficient: bool
    reason: str = Field(min_length=1)
    answer: str


@dataclass
class EvidenceGuard:
    model: object
    method: str = "function_calling"

    async def answer(self, question: str, sources: list[dict], business_context: str = "") -> EvidenceAnswer:
        evidence = edge_order(sources)
        result = await self.model.with_structured_output(EvidenceAnswer, method=self.method).ainvoke([
            SystemMessage(content=GENERATION_INSTRUCTIONS),
            HumanMessage(content=json.dumps({"question": question, "knowledge": evidence, "business_tools": business_context}, ensure_ascii=False)),
        ])
        if result.sufficient and not result.answer.strip():
            return EvidenceAnswer(sufficient=False, reason="生成答案为空", answer="")
        refs = {int(n) for n in re.findall(r"\[(\d+)\]", result.answer)}
        valid = {s["citation"] for s in sources}
        if result.sufficient and sources and (not refs or not refs <= valid):
            return EvidenceAnswer(sufficient=False, reason="答案缺少有效来源引用", answer="")
        return result


def citation_sources(hits: list[dict]) -> list[dict]:
    """只保留可用知识块，去重后分配本轮引用编号。"""
    sources, seen = [], set()
    for item in hits:
        if "id" not in item or item["id"] in seen or not item.get("eligible", True):
            continue
        seen.add(item["id"])
        sources.append({**item, "citation": len(sources) + 1,
                        "url": f"/knowledge/chunks/{item['id']}/view"})
    return sources


async def answer_from_evidence(guard, question: str, sources: list[dict], business_context: str = "") -> EvidenceAnswer:
    """独立评估的证据回答入口；上游错误交给调用方处理。"""
    if not sources and not business_context:
        return EvidenceAnswer(sufficient=False, reason="未召回达到置信度下限的知识块", answer="")
    return await guard.answer(question, sources, business_context)


def final_answer(result: EvidenceAnswer) -> str:
    return result.answer if result.sufficient else REFUSAL


def record_low_confidence(database, question: str, conversation_id: str, entry_point: str, reason: str, retrieved_chunks=None, turn_id=None):
    from ..db.models import LowConfidenceQuestion
    with database.session() as session:
        session.add(LowConfidenceQuestion(question=question, conversation_id=conversation_id,
                                         entry_point=entry_point, reason=reason, retrieved_chunks=retrieved_chunks, turn_id=turn_id))
        session.commit()
