"""真实模型验证标准化查重标注样例，保存逐条结果。"""

import asyncio
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import load_settings
from app.flywheel.service import NormalizedGap
from app.model import build_chat_model
from scripts.ch09 import report


async def main():
    settings = load_settings()
    model = build_chat_model(settings)
    samples = json.loads(Path("tests/fixtures/flywheel_samples.json").read_text())
    rows = []
    for sample in samples:
        try:
            result = await model.with_structured_output(
                NormalizedGap, method=settings.structured_output_method
            ).ainvoke(
                [
                    SystemMessage(
                        content="把原话标准化为FAQ问题，并判断与候选是否同义。同义时matched_question_id填候选id，否则null。示例答案仅供人工备查，未知政策明确未知。"
                    ),
                    HumanMessage(
                        content=json.dumps(
                            {k: v for k, v in sample.items() if k != "expected"},
                            ensure_ascii=False,
                        )
                    ),
                ]
            )
            rows.append(
                dict(
                    **sample,
                    result=result.model_dump(),
                    correct=result.matched_question_id == sample["expected"],
                )
            )
        except Exception as exc:
            rows.append(dict(**sample, error=type(exc).__name__, correct=False))
        print(f"样例 {len(rows)}/{len(samples)}", flush=True)
    correct = sum(r["correct"] for r in rows)
    report(
        settings,
        "flywheel_samples",
        {
            "model": settings.llm_model,
            "correct": correct,
            "total": len(rows),
            "accuracy": correct / len(rows),
            "rows": rows,
        },
    )
    if correct / len(rows) < 0.8:
        raise SystemExit("标准化查重样例通过率不足80%")


if __name__ == "__main__":
    asyncio.run(main())
