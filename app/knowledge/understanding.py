"""只读当前问题的查询理解；同义词只进入检索请求。"""
from dataclasses import dataclass

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    normalized: str = Field(min_length=1, max_length=8000)
    synonyms: list[str] = Field(default_factory=list, max_length=6)
    out_of_scope: bool = False
    scope_reason: str = Field(default="", max_length=300)


QUERY_PLAN_PROMPT = (
    "把当前顾客问题归一成标准售后问法，并给少量检索同义词。保留型号、数字、否定条件。"
    "不得补全指代，不使用历史，不回答问题。顾客未提及的退货、换货、维修、商品、地区等条件一律不得添加；"
    "短问题只做同义改写，不猜测场景。"
    "out_of_scope 只在问题主体或场景明显与本店电商售后无关时填 true，例如外星殖民地、其他星球、"
    "与本店无关的机构或业务；售后、商品、订单、物流、退款、发票、会员问题填 false，不确定也填 false。"
    "scope_reason 用一句话说明依据。normalized 填标准问法，synonyms 只填检索扩展词。"
)


@dataclass
class QueryUnderstanding:
    model: object
    method: str = "function_calling"

    def _messages(self, question: str):
        return [
            SystemMessage(content=QUERY_PLAN_PROMPT),
            HumanMessage(content=question),
        ]

    def _expanded(self, question: str, plan: QueryPlan) -> tuple[str, str]:
        # 原话也参与召回，防止改写丢掉型号或专有名词。
        return plan.normalized, "\n".join([question, plan.normalized, *plan.synonyms])

    def rewrite_with_plan(self, question: str) -> tuple[str, str, QueryPlan]:
        plan = self.model.with_structured_output(QueryPlan, method=self.method).invoke(self._messages(question))
        normalized, expanded = self._expanded(question, plan)
        return normalized, expanded, plan

    def rewrite(self, question: str) -> tuple[str, str]:
        normalized, expanded, _ = self.rewrite_with_plan(question)
        return normalized, expanded

    async def arewrite_with_plan(self, question: str) -> tuple[str, str, QueryPlan]:
        plan = await self.model.with_structured_output(QueryPlan, method=self.method).ainvoke(self._messages(question))
        normalized, expanded = self._expanded(question, plan)
        return normalized, expanded, plan

    async def arewrite(self, question: str) -> tuple[str, str]:
        normalized, expanded, _ = await self.arewrite_with_plan(question)
        return normalized, expanded
