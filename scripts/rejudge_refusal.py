"""只读复评已有答案；不检索、不生成，也不写入历史库。"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from app.knowledge.evidence_policy import RUBRIC_VERSION
from app.model import build_chat_model
from app.rag_eval.execution import model_step
from app.rag_eval.judging import judge
from app.rag_eval.storage import RunStorage


def read_source(run_id):
    path = ROOT / 'data/rag-eval/runs.sqlite'
    with sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True) as db:
        if not db.execute('SELECT 1 FROM runs WHERE id=?', (run_id,)).fetchone():
            raise ValueError('源运行不存在')
        run = RunStorage.read_run(db, run_id)
        rows = [json.loads(r[0]) for r in db.execute(
            "SELECT payload FROM results WHERE run_id=? AND strategy='hybrid_rerank'", (run_id,))]
    cases = run['snapshot']['cases']
    ids = [c['id'] for c in cases]
    if (run.get('status') != 'completed' or run.get('mode') != 'end_to_end'
            or len(cases) != 300 or len(set(ids)) != 300 or len(rows) != 300
            or len({r['id'] for r in rows}) != 300 or {r['id'] for r in rows} != set(ids)
            or run.get('completed') != run.get('total') or run.get('failed') != 0
            or run.get('generation_completed') != 300 or run.get('generation_failed') != 0
            or any(r.get('status') != 'completed' or not isinstance(r.get('generation', {}).get('answer'), str)
                   or not r['generation']['answer'].strip() or not isinstance(r['generation'].get('sources'), list)
                   or 'metrics' not in r or 'judgment' not in r for r in rows)):
        raise ValueError('源运行缺题、重复、答案无效或未完成')
    return run, cases, {r['id']: r for r in rows}


async def replay(cases, rows, settings):
    engine = SimpleNamespace(settings=settings, model=build_chat_model(settings))
    async def one(case):
        old = rows[case['id']]
        try:
            judgment, metrics = await model_step(engine, lambda: judge(
                engine.model, settings.structured_output_method, case, old['generation']), lambda: False)
            return {'id': case['id'], 'status': 'completed', 'old_metrics': old['metrics'],
                    'new_metrics': metrics, 'old_judgment': old['judgment'], 'new_judgment': judgment,
                    'change_reason': '评分口径变化；' + '；'.join(
                        f"{item['question_quote']}：{item['status']}（{item['reason']}）"
                        for item in judgment['core_reviews'])}
        except Exception as exc:
            return {'id': case['id'], 'status': 'failed', 'old_metrics': old['metrics'],
                    'old_judgment': old['judgment'], 'error': type(exc).__name__}
    return await asyncio.gather(*(one(case) for case in cases))


def main():
    parser = argparse.ArgumentParser(description='只读复评源运行的 300 份答案，正式运行会调用裁判模型并收费')
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        run, cases, rows = read_source(args.source_run)
        print(f'源运行 {args.source_run}；题数 {len(cases)}；有效答案 {len(rows)}；裁判调用 {len(cases)} 次；正式运行会产生模型费用。')
        if args.dry_run:
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=False)
        settings = load_settings()
        results = asyncio.run(replay(cases, rows, settings))
        failures = sum(r['status'] == 'failed' for r in results)
        config_fields = ('llm_model', 'llm_base_url', 'llm_temperature', 'llm_reasoning_effort',
                         'structured_output_method', 'rag_eval_concurrency')
        output = {'type': 'judge_replay', 'source_run_id': args.source_run,
                  'original_generation_config': run['snapshot']['config'],
                  'rejudge_config': {k: getattr(settings, k) for k in config_fields},
                  'rubric_version': RUBRIC_VERSION, 'failed': failures, 'results': results}
        (args.output_dir / 'report.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
        old_pass = sum(r['old_metrics'].get('correct_refusal') == 1 for r in results)
        new_pass = sum(r.get('new_metrics', {}).get('correct_refusal') == 1 for r in results)
        lines = ['# 裁判复评', '', f'源运行：`{args.source_run}`；裁判版本：`{RUBRIC_VERSION}`。',
                 f'完成 {len(results)-failures}/{len(results)}；失败 {failures}。',
                 f'评分口径变化：旧通过 {old_pass}，新通过 {new_pass}；复评只衡量评分变化。',
                 '核心所问事项均明确未知，且事实均有依据才通过。失败单列，不用旧分补齐。', '',
                 '| 题号 | 状态 | 旧分 / 判断 | 新分 / 判断 | 变化原因或错误 |', '| --- | --- | --- | --- | --- |']
        for r in results:
            reason = r.get('change_reason', r.get('error', '')).replace('|', '｜').replace('\n', ' ')
            old_reason = r['old_judgment'].get('refusal_reason', '旧版未记录').replace('|', '｜').replace('\n', ' ')
            new = r.get('new_judgment', {})
            new_reason = (f"核心均未知：{new.get('core_abstained')}；事实：" +
                          '、'.join(f"{c['text']}（{'有据' if c['supported'] else '无据'}：{c['reason']}）" for c in new.get('claims', []))) if new else '复评失败'
            new_reason = new_reason.replace('|', '｜').replace('\n', ' ')
            lines.append(f"| {r['id']} | {r['status']} | {r['old_metrics'].get('correct_refusal')}；{old_reason} | {r.get('new_metrics', {}).get('correct_refusal')}；{new_reason} | {reason} |")
        (args.output_dir / 'report.md').write_text('\n'.join(lines) + '\n')
        return 1 if failures else 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f'无法复评：{exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
