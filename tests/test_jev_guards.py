"""验证实验的门槛隔离、服务范围分支与计分，不调用真实模型。"""
import asyncio
import json
from pathlib import Path

import pytest

from scripts.evaluate_jev_guards import calibrate, choose_scope, experiment, parse_scope, summary
from tests.test_jev_intent import decision


def test_threshold_uses_existing60_only():
    rows=[]
    for sample_id, group, confidence in [('old','existing60',.5),('new','new40',.95)]:
        rows.extend([
            {'id':sample_id,'group':group,'round':1,'stage':'classification','backend':'chat',
             'success':True,'correct':True,'elapsed_ms':1000},
            {'id':sample_id,'group':group,'round':1,'stage':'classification','backend':'jev',
             'success':True,'correct':False,'confidence':confidence,'elapsed_ms':500},
        ])
    threshold, replay=calibrate(rows)
    assert threshold==.6
    assert replay['0.6']['existing60']['correct']==1
    assert replay['0.6']['new40']['correct']==0  # 新题结果不参与选择门槛。
    assert replay['0.6']['existing60']['estimated_latency']['mean_ms']==1500


@pytest.mark.parametrize('probability,expected',[(None,'fallback'),(.0,'reject_scope'),(.3,'reject_scope'),
    (.31,'fallback'),(.69,'fallback'),(.7,'accept_scope'),(1.,'accept_scope')])
def test_scope_threshold_boundaries(probability,expected):
    assert choose_scope(probability)==expected


def test_bundled_scope_protocol_is_validated():
    payload=decision('退款退货')
    payload['answers']['in_scope']={'type':'noul','noul':.2}
    result=parse_scope(payload)
    assert result['predicted']=='退款退货' and result['in_scope_probability']==.2
    for bad in [True,-.1,1.1,float('nan')]:
        payload['answers']['in_scope']['noul']=bad
        with pytest.raises(ValueError,match='响应格式无效'):
            parse_scope(payload)


def test_fresh_cases_do_not_repeat_previous_question_texts():
    fresh=[json.loads(line) for line in Path('evaluations/intents/jev-guard-32.jsonl').read_text().splitlines()]
    old=[json.loads(line) for line in Path('evaluations/intents/jev-comparison-100.jsonl').read_text().splitlines()]
    assert len(fresh)==32 and sum(r['in_scope'] for r in fresh)==16
    assert len({r['id'] for r in fresh})==32
    assert not ({r['text'] for r in fresh}&{r['text'] for r in old})
    assert any('月球' in r['text'] for r in fresh if r['in_scope'])


def test_experiment_reuses_raw_jev_and_calls_fallback_only_when_needed(monkeypatch):
    from scripts import evaluate_jev_guards as module
    measured=[]
    async def measure(workflow,case,*args):
        measured.append((workflow,case['id']))
        prediction=case['label'] if workflow=='chat' else '退款退货'
        return {'success':True,'predicted':prediction,'confidence':.2 if case.get('in_scope',True) else .9,
                'elapsed_ms':100,'error':None}
    async def scope(settings,case):
        return {'success':True,'predicted':'退款退货','confidence':.9,'error':None,'elapsed_ms':100,
                'in_scope_probability':.9 if case.get('in_scope',True) else .1}
    monkeypatch.setattr(module,'measure',measure)
    monkeypatch.setattr(module,'scope_call',scope)
    cases=[{'id':'in','text':'我要退款','resolved_query':'我要退款','history':[],
            'label':'退款退货','in_scope':True},
           {'id':'out','text':'虚构宇宙退货','resolved_query':'虚构宇宙退货','history':[],
            'label':'其他','in_scope':False}]
    calls,rows=[],[]
    assert asyncio.run(experiment(None,{'chat':'chat','jev':'jev'},cases,.6,calls.append,rows.append))=='completed'
    report=summary(rows)
    assert all(value['total']==2 for value in report.values())
    assert report['chat']['correct']==2
    assert report['jev']['correct']==1 and report['jev']['out_of_scope_accepted']==1
    assert report['confidence']['fallbacks']==1 and report['confidence']['correct']==1
    assert report['scope']['correct']==2 and report['scope']['fallbacks']==0
    assert measured.count(('jev','in'))==1 and measured.count(('jev','out'))==1
    assert measured.count(('chat','in'))==2  # 基线一次，低置信度复判一次。
    assert measured.count(('chat','out'))==1
