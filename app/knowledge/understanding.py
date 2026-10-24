"""只读当前问题的查询理解；同义词只进入检索请求。"""
from dataclasses import dataclass

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    normalized: str = Field(min_length=1, max_length=8000)
    synonyms: list[str] = Field(default_factory=list, max_length=6)


@dataclass
class QueryUnderstanding:
    model: object
    method: str = "function_calling"

    def _messages(self, question: str):
        return [
            SystemMessage(content="把当前顾客问题归一成标准售后问法，并给少量检索同义词。保留型号、数字、否定条件。不得补全指代，不使用历史，不回答问题。顾客未提及的退货、换货、维修、商品、地区等条件一律不得添加；短问题只做同义改写，不猜测场景。normalized 填标准问法，synonyms 只填检索扩展词。"),
            HumanMessage(content=question),
        ]

    def _expanded(self, question: str, plan: QueryPlan) -> tuple[str, str]:
        # 原话也参与召回，防止改写丢掉型号或专有名词。
        return plan.normalized, "\n".join([question, plan.normalized, *plan.synonyms])

    def rewrite(self, question: str) -> tuple[str, str]:
        plan = self.model.with_structured_output(QueryPlan, method=self.method).invoke(self._messages(question))
        return self._expanded(question, plan)

    async def arewrite(self, question: str) -> tuple[str, str]:
        plan = await self.model.with_structured_output(QueryPlan, method=self.method).ainvoke(self._messages(question))
        return self._expanded(question, plan)
