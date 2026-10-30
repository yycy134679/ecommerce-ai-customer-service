"""固定输入下配对测评原意图分类与 Jev；默认只检查数据。"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import random
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.intent import INTENT_CRITERIA, INTENT_INSTRUCTIONS, INTENT_PROMPT
from app.agent.workflow import WorkflowNodes
from scripts.evaluate_intents import IntentSample, load_intent_dataset, state_for_sample

DATASET = Path('evaluations/intents/jev-comparison-100.jsonl')
BACKENDS = ('chat', 'jev')
SEED = 20261025


def load_cases(path: Path) -> list[dict]:
    samples = load_intent_dataset(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row, sample in zip(rows, samples):
        if row.get('group') not in {'existing60', 'new40'}:
            raise ValueError(f'{sample.id} 缺少题目分组')
        if not isinstance(row.get('resolved_query'), str) or not row['resolved_query'].strip():
            raise ValueError(f'{sample.id} 缺少固定完整问题')
        if type(row.get('pipeline')) is not bool:
            raise ValueError(f'{sample.id} 缺少流程测评标记')
    return rows


def schedule(cases: list[dict], rounds: int, seed: int) -> list[dict]:
    """每题两组相邻执行；轮换先后顺序，避免固定一组总在前面。"""
    tasks = []
    for round_no in range(1, rounds + 1):
        shuffled = list(cases)
        random.Random(seed + round_no).shuffle(shuffled)
        for index, row in enumerate(shuffled):
            order = BACKENDS if (round_no + index) % 2 else BACKENDS[::-1]
            tasks.extend({'stage': 'classification', 'round': round_no, 'id': row['id'],
                          'backend': backend} for backend in order)
    pipeline = [case for case in cases if case['pipeline']]
    for index, row in enumerate(pipeline):
        order = BACKENDS if index % 2 else BACKENDS[::-1]
        tasks.extend({'stage': 'pipeline', 'round': 1, 'id': row['id'], 'backend': backend}
                     for backend in order)
    return tasks


def latency(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(values) - 1) * .95
    low = math.floor(position)
    high = math.ceil(position)
    return {'n': len(values), 'mean_ms': statistics.mean(values),
            'p50_ms': statistics.median(values),
            'p95_ms': ordered[low] + (ordered[high] - ordered[low]) * (position - low)}


def summarize(rows: list[dict], rounds: int) -> dict | None:
    if not rows:
        return None
    good = [row for row in rows if row['success']]
    classes = {}
    for label in INTENT_CRITERIA:
        selected = [row for row in rows if row['expected'] == label]
        correct = sum(row['correct'] for row in selected)
        classes[label] = {'attempts': len(selected), 'correct': correct,
                          'recall': correct / len(selected) if selected else None}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['id']].append(row)
    costs = [row['cost_usd'] for row in rows if row.get('cost_usd') is not None]
    usages = [row['token_usage'] for row in rows if row.get('token_usage') is not None]
    result = {
        'attempts': len(rows), 'questions': len(grouped), 'correct': sum(row['correct'] for row in rows),
        'accuracy': sum(row['correct'] for row in rows) / len(rows),
        'failure_rate': 1 - len(good) / len(rows), 'per_class': classes,
        'latency_all': latency([row['elapsed_ms'] for row in rows]),
        'latency_success': latency([row['elapsed_ms'] for row in good]),
        'reported_cost_usd': sum(costs) if costs else None, 'cost_reported_attempts': len(costs),
        'token_usage': {key: sum(item.get(key, 0) for item in usages)
                        for key in ('input_tokens', 'output_tokens', 'total_tokens')} if usages else None,
        'usage_reported_attempts': len(usages),
        'errors': [{'id': row['id'], 'round': row['round'], 'expected': row['expected'],
                    'predicted': row['predicted'], 'error': row['error']} for row in rows if not row['correct']],
    }
    if rounds > 1:
        complete = [items for items in grouped.values() if len(items) == rounds]
        consistent = sum(all(item['success'] for item in items)
                         and len({item['predicted'] for item in items}) == 1 for items in complete)
        result['consistency'] = {'complete_questions': len(complete), 'consistent_questions': consistent,
                                 'rate': consistent / len(complete) if complete else None}
    if rows[0]['stage'] == 'pipeline':
        result['coreference_success_rate'] = sum(row['coreference_status'] == 'resolved' for row in rows) / len(rows)
        result['coreference_latency'] = latency([row['coreference_elapsed_ms'] for row in rows])
        result['classification_latency'] = latency([row['classification_elapsed_ms'] for row in rows])
    return result


def build_report(records: list[dict], manifest: dict, status: str) -> dict:
    main = [row for row in records if row['stage'] == 'classification']
    pipeline = [row for row in records if row['stage'] == 'pipeline']
    paired = defaultdict(dict)
    for row in main:
        paired[(row['id'], row['round'])][row['backend']] = row
    outcomes = Counter()
    disagreements = []
    for (sample_id, round_no), pair in paired.items():
        if set(pair) != set(BACKENDS):
            continue
        chat, jev = pair['chat'], pair['jev']
        outcomes[('both_correct' if chat['correct'] and jev['correct'] else
                  'chat_only' if chat['correct'] else 'jev_only' if jev['correct'] else 'both_wrong')] += 1
        if not (chat['correct'] and jev['correct']):
            disagreements.append({'id': sample_id, 'round': round_no, 'expected': chat['expected'],
                                  'chat': chat['predicted'] if chat['success'] else '<错误>',
                                  'jev': jev['predicted'] if jev['success'] else '<错误>'})
    return {
        'status': status, 'manifest': manifest, 'finished_at': datetime.now(timezone.utc).isoformat(),
        'preflight': [row for row in records if row['stage'] == 'preflight'],
        'classification': {group: {backend: summarize([
            row for row in main if row['backend'] == backend and (group == 'all' or row['group'] == group)
        ], manifest['rounds']) for backend in BACKENDS} for group in ('all', 'existing60', 'new40')},
        'pipeline': {backend: summarize([row for row in pipeline if row['backend'] == backend], 1)
                     for backend in BACKENDS},
        'paired_outcomes': dict(outcomes), 'disagreements': disagreements,
        'formal_requests_completed': len(main), 'pipeline_requests_completed': len(pipeline),
    }


async def measure(workflow, case: dict, stage: str, backend: str, round_no: int) -> dict:
    state = state_for_sample(IntentSample(id=case['id'], text=case['text'], label=case['label'],
                                         history=tuple(case.get('history', []))))
    started = time.perf_counter()
    coreference_ms = None
    if stage == 'pipeline':
        state.update(await workflow.resolve_coreference(state))
        coreference_ms = (time.perf_counter() - started) * 1000
    else:
        state['resolved_query'] = case['resolved_query']
    classified_at = time.perf_counter()
    update = await workflow.classify_intent(state)
    elapsed = (time.perf_counter() - started) * 1000
    classification_ms = (time.perf_counter() - classified_at) * 1000
    trace = update['trace']
    success = trace.get('intent_status') == 'classified'
    row = {
        'stage': stage, 'backend': backend, 'round': round_no, 'id': case['id'],
        'group': case.get('group'), 'expected': case['label'], 'predicted': update.get('intent'),
        'success': success, 'correct': success and update.get('intent') == case['label'],
        'error': trace.get('intent_error'), 'confidence': update.get('intent_confidence'),
        'elapsed_ms': elapsed, 'classification_elapsed_ms': classification_ms,
        'coreference_elapsed_ms': coreference_ms, 'resolved_query': state['resolved_query'],
        'coreference_status': state.get('trace', {}).get('coreference_status'),
        'coreference_error': state.get('trace', {}).get('coreference_error'),
        'order_id_rejected': state.get('trace', {}).get('order_id_rejected'),
        'request_model': trace.get('intent_request_model'), 'actual_model': trace.get('intent_actual_model'),
        'probabilities': trace.get('intent_probabilities'), 'cost_usd': trace.get('intent_cost'),
        'token_usage': update.get('token_usage'),
    }
    return row


async def execute(workflows, cases, tasks, emit) -> str:
    probe = {'id': 'preflight', 'text': '你好', 'label': '闲聊', 'resolved_query': '你好'}
    for backend in BACKENDS:
        row = await measure(workflows[backend], probe, 'preflight', backend, 0)
        emit(row)
        print(f'前置探测 {backend}: {"通过" if row["success"] else "失败"}', flush=True)
        if not row['success']:
            return 'preflight_failed'
    by_id = {case['id']: case for case in cases}
    failures = 0
    for index, task in enumerate(tasks, 1):
        row = await measure(workflows[task['backend']], by_id[task['id']], task['stage'],
                            task['backend'], task['round'])
        emit(row)
        failures += not row['success']
        if index % 10 == 0 or index == len(tasks):
            print(f'进度 {index}/{len(tasks)}，阶段 {task["stage"]}，调用失败 {failures}', flush=True)
    return 'completed'


def render_markdown(report: dict) -> str:
    lines = ['# 原意图分类与 Jev 真实对比', '', f'运行状态：`{report["status"]}`。', '',
             '正式分类使用相同完整问题与近期对话；失败计错，前置探测不计分。', '',
             '| 数据 | 后端 | 正确／请求 | 准确率 | 失败率 | 全部 P50 | 全部 P95 | 成功 P50 | 成功 P95 |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    def ms(value):
        return f'{value:.1f} ms' if value is not None else '未取得'
    for group, backends in report['classification'].items():
        for backend, summary in backends.items():
            if summary:
                successful = summary['latency_success'] or {}
                lines.append(f'| {group} | {backend} | {summary["correct"]}/{summary["attempts"]} | '
                             f'{summary["accuracy"]:.1%} | {summary["failure_rate"]:.1%} | '
                             f'{ms(summary["latency_all"]["p50_ms"])} | {ms(summary["latency_all"]["p95_ms"])} | '
                             f'{ms(successful.get("p50_ms"))} | {ms(successful.get("p95_ms"))} |')
    lines += ['', '## 八类召回率', '', '| 类别 | chat | Jev |', '| --- | --- | --- |']
    for label in INTENT_CRITERIA:
        values = []
        for backend in BACKENDS:
            summary = report['classification']['all'][backend]
            recall = summary['per_class'][label]['recall'] if summary else None
            values.append(f'{recall:.1%}' if recall is not None else '未执行')
        lines.append(f'| {label} | {values[0]} | {values[1]} |')
    lines += ['', '## 指代消解与分类合计', '', '| 后端 | 正确／题数 | 合计 P50 | 合计 P95 | 平均指代耗时 | 平均分类耗时 |',
              '| --- | --- | --- | --- | --- | --- |']
    for backend, summary in report['pipeline'].items():
        if summary:
            lines.append(f'| {backend} | {summary["correct"]}/{summary["attempts"]} | '
                         f'{ms(summary["latency_all"]["p50_ms"])} | {ms(summary["latency_all"]["p95_ms"])} | '
                         f'{ms(summary["coreference_latency"]["mean_ms"])} | {ms(summary["classification_latency"]["mean_ms"])} |')
    lines += ['', '## 运行口径', '',
              '- 三轮是对同一题的重复测量，不是三倍数量的独立新题。',
              '- 每题两组相邻执行，顺序按题号与轮次平衡；并发为 1，不为失败请求补测。',
              '- 每次分类沿用生产五秒超时和当前模型参数；SDK 内部行为沿用生产配置。',
              '- P50 为中位数，P95 按排序后位置线性插值；耗时包括网络、客户端与结果校验。',
              '- 费用只累计服务明确返回的分类费用；缺少费用不按零费用处理。',
              '- 20 题流程测评各运行一次，指代消解关闭思考；两组指代结果可能不同，逐次结果保留补全内容。',
              '', '逐次结果见 `records.jsonl`，固定输入见 `inputs.jsonl`，顺序、配置和汇总见 `report.json`。', '']
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--rounds', type=int, default=3, choices=range(1, 4))
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--live', action='store_true', help='执行已授权的真实模型请求')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    cases = load_cases(args.dataset)
    tasks = schedule(cases, args.rounds, args.seed)
    if not args.live:
        print(json.dumps({'questions': len(cases), 'groups': dict(Counter(row['group'] for row in cases)),
                          'new_per_class': dict(Counter(row['label'] for row in cases if row['group'] == 'new40')),
                          'classification_calls': sum(t['stage'] == 'classification' for t in tasks),
                          'pipeline_pairs': sum(case['pipeline'] for case in cases), 'live': False}, ensure_ascii=False))
        return 0
    if args.output_dir is None:
        parser.error('--live 必须指定新的 --output-dir')
    if args.output_dir.exists():
        parser.error('输出目录已存在，必须换一个路径，旧运行不会覆盖')
    from app.config import Settings, load_settings
    from app.model import build_chat_model, build_coreference_model, build_intent_model
    settings = load_settings()
    jev_settings = Settings(_env_file=None, **{**settings.model_dump(), 'intent_backend': 'jev'})
    chat_settings = settings.model_copy(update={'intent_backend': 'chat'})
    chat_model = build_chat_model(chat_settings)
    coreference_model = build_coreference_model(settings)
    workflows = {backend: WorkflowNodes(
        model=chat_model, settings=value, coreference_model=coreference_model,
        intent_model=build_intent_model(value, chat_model), knowledge=None, database=None,
        structured_output_method=settings.structured_output_method,
    ) for backend, value in [('chat', chat_settings), ('jev', jev_settings)]}
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    manifest = {
        'started_at': datetime.now(timezone.utc).isoformat(), 'rounds': args.rounds, 'seed': args.seed,
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'dataset': str(args.dataset), 'dataset_sha256': sha(args.dataset),
        'original_dataset_sha256': sha('evaluations/intents/ch06-intents.jsonl'),
        'runner_sha256': sha(__file__), 'intent_adapter_sha256': sha('app/agent/intent.py'),
        'workflow_sha256': sha('app/agent/workflow.py'),
        'prompt_sha256': hashlib.sha256(INTENT_PROMPT.encode()).hexdigest(),
        'jev_instructions_sha256': hashlib.sha256(INTENT_INSTRUCTIONS.encode()).hexdigest(),
        'models': {'chat': settings.intent_model or settings.llm_model, 'jev': settings.jev_model},
        'temperature': settings.llm_temperature, 'reasoning_effort': settings.llm_reasoning_effort,
        'coreference_reasoning_effort': 'none',
        'structured_output_method': settings.structured_output_method, 'timeout_seconds': 5,
        'chat_sdk_max_retries': chat_model.max_retries, 'concurrency': 1, 'schedule': tasks,
        'declared_before_run': {'accuracy': '旧题与新题分别报告，失败计错',
                                'speed_benefit': '分类 P50 至少缩短 30%，并检查 P95 与失败率'},
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    (output / 'inputs.jsonl').write_bytes(args.dataset.read_bytes())
    (output / 'runner.py').write_bytes(Path(__file__).read_bytes())
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    secrets = [value for value in (settings.api_key, settings.embedding_key,
                                  settings.jev_api_key.get_secret_value()) if len(value) >= 4]
    def sanitize(value):
        if isinstance(value, str):
            for secret in secrets:
                value = value.replace(secret, '[已隐藏]')
            return value
        if isinstance(value, dict):
            return {key: sanitize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        return value
    records = []
    logging.getLogger('httpx').setLevel(logging.WARNING)
    status = 'interrupted'
    with (output / 'records.jsonl').open('x') as stream:
        def emit(row):
            safe = sanitize(row)
            records.append(safe)
            stream.write(json.dumps(safe, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
        try:
            status = asyncio.run(execute(workflows, cases, tasks, emit))
        finally:
            report = sanitize(build_report(records, manifest, status))
            (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            (output / 'report.md').write_text(render_markdown(report))
    print(f'运行状态：{status}；报告：{output / "report.md"}', flush=True)
    return 0 if status == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
