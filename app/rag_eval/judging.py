"""裁判逐项给出依据；程序计算指标，不接受模型提供的总分。"""
from __future__ import annotations

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from ..knowledge.evidence_policy import JUDGE_INSTRUCTIONS, RUBRIC_VERSION


class PointJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    point_id: StrictInt = Field(ge=1)
    covered: StrictBool
    reason: str = Field(min_length=1)


class ClaimJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    supported: StrictBool
    citations: list[StrictInt]
    reason: str = Field(min_length=1)


class AnswerJudgment(BaseModel):
    """保持已保存事实与评分的原接口，历史结果不重新分类。"""
    model_config = ConfigDict(extra="forbid")
    points: list[PointJudgment]
    claims: list[ClaimJudgment]
    refused: StrictBool
    refusal_reason: str = Field(min_length=1)


class StatementJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, description="答案中一段连续原文，不改写语气或事实")
    kind: Literal["fact", "recommendation", "information_request", "capability_boundary"]
    supported: StrictBool | None
    citations: list[StrictInt]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def support_matches_kind(self):
        if self.kind == "fact" and self.supported is None:
            raise ValueError("事实缺少是否支持的判断")
        if self.kind != "fact" and (self.supported is not None or self.citations):
            raise ValueError("非事实表达不应填写事实支持分数或引用")
        return self


class JudgeResponse(BaseModel):
    """单次裁判请求同时完成要点评分、表达分类和事实核查。"""
    model_config = ConfigDict(extra="forbid")
    points: list[PointJudgment]
    statements: list[StatementJudgment]
    refused: StrictBool
    refusal_reason: str = Field(min_length=1)


def factual_judgment(result: JudgeResponse, answer: str) -> AnswerJudgment:
    """摘录只统一空白，不做标点或语义替换；分类依据全部另存。"""
    original = "".join(answer.split())
    if original and not result.statements:
        raise ValueError("裁判遗漏答案的表达判断")
    claims = []
    for item in result.statements:
        excerpt = "".join(item.text.split())
        if not excerpt or excerpt not in original:
            raise ValueError("裁判摘录不是答案连续原文")
        if item.kind == "fact":
            claims.append(ClaimJudgment(**item.model_dump(exclude={"kind"})))
    return AnswerJudgment(points=result.points, claims=claims, refused=result.refused,
                          refusal_reason=result.refusal_reason)


def score(case: dict, generation: dict, judgment: AnswerJudgment) -> dict:
    expected = set(range(1, len(case["points"]) + 1))
    ids = [p.point_id for p in judgment.points]
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError("裁判要点编号缺失、重复或越界")
    valid = {s["citation"] for s in generation["sources"]}
    for claim in judgment.claims:
        if not set(claim.citations) <= valid or (claim.supported and not claim.citations):
            raise ValueError("裁判事实依据缺少有效引用")
    refused = generation["refused"] or judgment.refused
    coverage = None
    if not case["should_refuse"] and expected:
        coverage = 0.0 if refused else sum(p.covered for p in judgment.points) / len(expected)
    claims = judgment.claims
    faithful = (sum(c.supported for c in claims) / len(claims)) if claims and not refused else None
    correct_refusal = (float(judgment.refused and all(c.supported for c in claims))
                       if case["should_refuse"] else None)
    return {"answer_coverage": coverage,
            "answer_complete": float(coverage == 1) if coverage is not None else None,
            "faithfulness": faithful, "correct_refusal": correct_refusal,
            "false_refusal": float(refused) if not case["should_refuse"] else None}


async def judge(model, method: str, case: dict, generation: dict) -> tuple[dict, dict]:
    result = await model.with_structured_output(JudgeResponse, method=method).ainvoke([
        SystemMessage(content=JUDGE_INSTRUCTIONS),
        HumanMessage(content=json.dumps({
            "question": case["query"], "answer": generation["answer"], "knowledge": generation["sources"],
            "points": [{"point_id": i, **point} for i, point in enumerate(case["points"], 1)],
        }, ensure_ascii=False)),
    ])
    result = JudgeResponse.model_validate(result)
    facts = factual_judgment(result, generation["answer"])
    metrics = score(case, generation, facts)
    return {**facts.model_dump(), "rubric_version": RUBRIC_VERSION,
            "statement_reviews": [item.model_dump() for item in result.statements]}, metrics
