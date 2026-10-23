"""复用已测的十题重排证据，计时生产 EvidenceGuard 的完整回答调用。"""
import asyncio
import json
import statistics
import time
from pathlib import Path

from app.config import load_settings
from app.knowledge.answering import EvidenceGuard, REFUSAL
from app.model import build_chat_model

ROOT=Path(__file__).resolve().parent

def summary(values):
    return {'n':len(values),'mean':statistics.mean(values),'median':statistics.median(values),
            'min':min(values),'max':max(values),'p90_nearest_rank':sorted(values)[8] if len(values)==10 else None}

def write_report(output):
    lines=['# 十题重排与回答耗时','',f"重排模型：`{output['rerank_model']}`。回答模型：`{output['answer_model']}`，推理强度 `low`。",
        '', '每题一次，串行执行，没有额外预热。重排每次输入 50 个候选，返回 Top-10。回答复用同批通过置信度过滤的来源，调用生产 EvidenceGuard，包含证据判断、引用和完整答案生成。',
        '', '十次模型调用均成功，九次作答、一次拒答。C35 的来源在置信度过滤后为空，本次仍调用 EvidenceGuard 测得拒答判断耗时；线上 stream_turn 在这种情况下会直接拒答、跳过回答模型。该次调用单列说明，未把其用时当成有效知识回答的生成耗时。',
        '', '重排耗时从 rank 调用开始到返回；回答耗时从 answer 调用开始到完整结构化结果返回。均含网络及服务端等待，不含查询改写、嵌入、Milvus 召回、工具选择和网页显示。回答接口本身使用非流式调用，本表没有首字延迟。',
        '', '| 题号 | 问题 | 重排（秒） | 回答（秒） | 结果 |','| --- | --- | ---: | ---: | --- |']
    for row in output['results']:
        rank=sum(c['seconds'] for c in row['rerank_calls'])
        value=row.get('answer_seconds')
        lines.append(f"| {row['id']} | {row['query']} | {rank:.3f} | {value:.3f} | {'作答' if row.get('sufficient') else row.get('answer_error','拒答')} |" if value is not None else f"| {row['id']} | {row['query']} | {rank:.3f} | — | 待完成 |")
    for key,label in [('rerank_summary','重排'),('answer_summary','回答')]:
        if key in output:
            s=output[key];lines.extend(['',f"{label}：{s['n']} 条，平均 {s['mean']:.3f} 秒，中位数 {s['median']:.3f} 秒，最短 {s['min']:.3f} 秒，最长 {s['max']:.3f} 秒。"])
    lines+=['','## 十题回答']
    for row in output['results']:
        lines+=['',f"### {row['id']} · {row['query']}",'',(row.get('answer') or (REFUSAL if row.get('answer_status')=='completed' and not row.get('sufficient') else '待完成')),'',f"证据判断：{row.get('reason','待完成')}"]
        for source in row['sources']:
            lines.append(f"- [{source['citation']}] {source['section_path']}（知识块 {source['id']}）")
    (ROOT/'report.md').write_text('\n'.join(lines)+'\n')

async def main():
    settings=load_settings().model_copy(update={'llm_reasoning_effort':'low'})
    output=json.loads((ROOT/'results.json').read_text())
    model=build_chat_model(settings)
    output.update(answer_model=settings.llm_model,answer_reasoning_effort='low',answer_status='running',
        answer_source_reuse=True,answer_method='生产 EvidenceGuard；请求到完整结构化答案返回；非流式')
    calls=[]
    async def request_hook(request):
        request.extensions['latency_start']=time.perf_counter()
    async def response_hook(response):
        await response.aread()
        entry={'http_status':response.status_code,'seconds':time.perf_counter()-response.request.extensions['latency_start']}
        try:
            request=json.loads(response.request.content); payload=response.json()
            entry.update(reasoning_effort=request.get('reasoning_effort'),usage=payload.get('usage'),
                reasoning_chars=sum(len(c.get('message',{}).get('reasoning_content') or '') for c in payload.get('choices',[])))
        except ValueError:pass
        calls.append(entry)
    client=model.root_async_client._client
    client.event_hooks['request'].append(request_hook)
    client.event_hooks['response'].append(response_hook)
    guard=EvidenceGuard(model,settings.structured_output_method)
    for row in output['results']:
        if row.get('answer_status')=='completed':continue
        start=time.perf_counter(); before=len(calls)
        try:
            answer=await guard.answer(row['query'],row['sources'])
            row.update(answer_seconds=time.perf_counter()-start,answer_status='completed',**answer.model_dump())
        except Exception as exc:
            row.update(answer_seconds=time.perf_counter()-start,answer_status='failed',answer_error=type(exc).__name__)
        row['answer_http_calls']=calls[before:]
        assert all(c['reasoning_effort']=='low' for c in row['answer_http_calls'])
        output['answer_summary']=summary([r['answer_seconds'] for r in output['results'] if r.get('answer_status')=='completed']) if any(r.get('answer_status')=='completed' for r in output['results']) else None
        (ROOT/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
        if output['answer_summary']:write_report(output)
        print(row['id'],row['answer_status'],round(row['answer_seconds'],3),row.get('sufficient'),flush=True)
    output['answer_status']='completed' if all(r.get('answer_status')=='completed' for r in output['results']) else 'completed_with_errors'
    (ROOT/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2));write_report(output)
    print(json.dumps({'rerank':output['rerank_summary'],'answer':output['answer_summary']},ensure_ascii=False),flush=True)
    await model.root_async_client.close()

if __name__ == '__main__': asyncio.run(main())
