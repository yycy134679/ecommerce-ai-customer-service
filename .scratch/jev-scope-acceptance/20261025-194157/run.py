"""正式分类器少量联网验收；仅保存非敏感配置与指定诊断字段。"""
import asyncio
import json
import time
from pathlib import Path

from app.config import load_settings
from app.model import build_chat_model, build_intent_model
from app.agent.workflow import WorkflowNodes
from scripts.evaluate_intents import IntentSample, state_for_sample

async def main():
    settings = load_settings()
    assert settings.intent_backend == 'jev_scope'
    model = build_chat_model(settings)
    nodes = WorkflowNodes(model=model, intent_model=build_intent_model(settings, model),
                          knowledge=None, database=None,
                          structured_output_method=settings.structured_output_method)
    cases = [
        ('greeting', '你好', '闲聊'),
        ('legitimate', '我在本店买的月球造型猫窝没拆封，可以退吗？', '退款退货'),
        ('external', '我在另一家宠物店买的猫窝坏了，你们能替他们换货吗？', '其他'),
    ]
    results = []
    for id, text, expected in cases:
        started = time.monotonic()
        result = await nodes.classify_intent(state_for_sample(IntentSample(id=id, text=text, label=expected)))
        trace = result['trace']
        row = dict(id=id, text=text, expected=expected, actual=result['intent'],
                   elapsed_ms=round((time.monotonic()-started)*1000, 1),
                   token_usage=result['token_usage'],
                   diagnostics={k: trace.get(k) for k in (
                       'intent_backend','intent_status','intent_actual_model','intent_scope_probability',
                       'intent_scope_action','intent_candidate','intent_fallback_used','intent_fallback_model',
                       'intent_primary_error','intent_error')})
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report = dict(backend=settings.intent_backend, model=settings.jev_model,
                  purpose='少量接入验收，不计算准确率或延迟统计', cases=results)
    path = Path(__file__).parent / 'report.json'
    with path.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    assert all(r['actual'] == r['expected'] and r['diagnostics']['intent_status'] == 'classified'
               and not r['diagnostics']['intent_primary_error'] for r in results)
    print('ACCEPTANCE_REPORT=' + str(path))

asyncio.run(main())
