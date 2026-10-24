"""查询计划、生成与裁判共用模型调用名额。"""
from __future__ import annotations

import asyncio


class EvaluationStopped(Exception):
    """等待名额时用户已停止评估，不计为调用失败。"""


async def model_step(engine, operation, cancelled):
    slots = getattr(engine, "_eval_model_slots", None)
    if slots is None:
        slots = engine._eval_model_slots = asyncio.Semaphore(getattr(engine.settings, "rag_eval_concurrency", 10))
    async with slots:
        if cancelled():
            raise EvaluationStopped()
        # 等待名额不占上游超时预算；实际调用开始后才计时。
        return await asyncio.wait_for(operation(), 120)


def progress_message(run):
    message = f"检索 {run.get('retrieved', 0)}/{run['total']}"
    if run.get("mode") == "end_to_end":
        message += f"；生成评估 {run.get('generation_completed', 0)}/{run['generation_total']}"
    return message + f"；失败 {run.get('failed', 0)}"
