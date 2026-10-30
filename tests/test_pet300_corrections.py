"""修正后的评分必须能追溯到原题与当前知识,不调用上游模型。"""
import csv
import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.knowledge.chunking import load_documents
from app.rag_eval.data import load_dataset
from app.rag_eval.report import build, case_retrieval, point_covered
from tests.fakes import FakeChatModel

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / 'evaluations/pet300'
OLD_KNOWLEDGE = ROOT / 'tests/fixtures/pet300-v2-knowledge'


def historical_dataset():
    return load_dataset(DATASET_DIR)


def test_all_33_resolutions_preserve_original_questions_and_prior_annotations():
    cases = historical_dataset()
    old = json.loads((DATASET_DIR / 'annotations.v1.json').read_text())
    prior = {c['id']: c for c in old['cases']}
    with (DATASET_DIR / 'raw.csv').open(encoding='utf-8-sig', newline='') as f:
        raw = {r['id']: r for r in csv.DictReader(f)}
    corrected = {c['id'] for c in cases if c.get('resolution')}
    assert corrected == {c['id'] for c in old['cases'] if c['issues']}
    assert len(corrected) == 33
    assert sum(len(prior[i]['issues']) for i in corrected) == 37
    assert all(not c['issues'] and c['dataset_version'] == 'pet300-v2' for c in cases)
    assert {c['id'] for c in cases if c['should_refuse']} == {'A28', 'A47', *(f'D{i}' for i in range(1, 61) if i not in (3, 30))}
    for c in cases:
        assert c['query'] == raw[c['id']]['问题(query)']
        assert c['bucket'] == raw[c['id']]['桶(bucket)']
        assert c['raw'] == raw[c['id']]
        if c.get('resolution'):
            assert c['resolution']['previous'] == {**prior[c['id']], 'should_refuse': c['id'].startswith('D')}


def test_every_corrected_answer_point_has_current_knowledge_evidence():
    drafts = load_documents(OLD_KNOWLEDGE)
    for c in historical_dataset():
        if not c.get('resolution') or c['should_refuse']:
            continue
        paths = {p for group in c['section_groups'] for p in group}
        text = '\n'.join(d.answer for d in drafts if d.section_path in paths)
        for point in c['points']:
            assert point_covered(point, text), (c['id'], point['text'])


def test_shipping_policy_is_consistent_in_faq_policy_and_member_rights():
    text = '\n'.join(p.read_text() for p in OLD_KNOWLEDGE.glob('*.md'))
    assert '10 元运费' not in text and '收 10 元' not in text
    faq = (OLD_KNOWLEDGE / 'product-faq.md').read_text()
    policy = (OLD_KNOWLEDGE / 'billing-shipping.md').read_text()
    for source in (faq, policy):
        assert '单笔实付满 99 元免基础运费' in source
        assert '未满收取 6 元基础运费' in source
        assert '加收 12 元附加运费' in source
    assert '偏远地区 12 元附加运费仍需支付' in faq


def test_bad_legacy_points_are_replaced_not_kept_as_alternatives():
    cases = {c['id']: c for c in historical_dataset()}
    for item_id, forbidden in {'A5':'10 元', 'A22':'95 折', 'E9':'95 折', 'E13':'48 小时',
                                'E24':'3 个工作日', 'E27':'保修 12 个月', 'E41':'10 元',
                                'E46':'仅企业账户'}.items():
        text = json.dumps(cases[item_id]['points'], ensure_ascii=False)
        assert forbidden not in text
    assert not cases['A28']['points'] and not cases['A47']['points']
    assert len(cases['E33']['section_groups']) == 1
    assert '会员权益 > 积分怎么用' in cases['E33']['section_groups'][0]


def test_refusal_report_follows_labels_not_bucket_names():
    cases = {c['id']: c for c in historical_dataset()}
    selected = [cases['D3'], cases['A28']]
    run = {'id':'local', 'dataset_version':'pet300-v2', 'knowledge_version':'local', 'completed':2, 'failed':0, 'total':8,
           'snapshot':{'cases':selected, 'knowledge':[], 'config':{}}}
    results = [
        {'id':'D3','strategy':'dense','status':'completed','metrics':{'answer_coverage':1,'correct_refusal':None},
         'hits':[{'section_path':'开票与配送 > 可开票类型','answer':'纸质发票需在申请时备注邮寄地址,快递费到付。'}]},
        {'id':'A28','strategy':'dense','status':'completed','metrics':{'correct_refusal':0}, 'hits':[]},
    ]
    report = build(run, results)
    assert 'refusal' not in report['cards']
    assert 'ledger' not in report
    assert report['series']['mrr']['dense']['D_absent']['value'] == 1
    assert report['series']['mrr']['dense']['overall']['n'] == 1
    assert report['meta']['dataset_version'] == 'pet300-v2'
    assert case_retrieval(cases['A28'], [])['mrr'] is None
    # 历史快照仍按当时的标注计算。
    old_case = {**cases['D3'], 'should_refuse':True, 'section_groups':[], 'points':[]}
    assert case_retrieval(old_case, results[0]['hits'])['mrr'] is None


def test_dataset_api_exposes_current_version_and_resolution_inventory(make_app):
    app = make_app(FakeChatModel())
    with TestClient(app) as client:
        response = client.get('/api/rag-eval/dataset')
    assert response.status_code == 200
    payload = response.json()
    assert payload['version'] == 'mewhelp-shipping-20261029'
    assert payload['total'] == 300 and payload['resolved_count'] == 0


def test_offline_dataset_validator_uses_current_knowledge():
    result = subprocess.run([sys.executable, str(DATASET_DIR / 'validate.py'), '--kb-dir', str(OLD_KNOWLEDGE)], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '已修正：33 题' in result.stdout and '冲突题：0' in result.stdout


def test_shipping_wording_still_covers_unchanged_colloquial_standards():
    cases = {c['id']: c for c in historical_dataset()}
    drafts = load_documents(OLD_KNOWLEDGE)
    for item_id in ('A14', 'C5', 'C14', 'C52'):
        case = cases[item_id]
        assert not case.get('resolution')
        paths = {p for group in case['section_groups'] for p in group}
        text = '\n'.join(d.answer for d in drafts if d.section_path in paths)
        assert all(point_covered(p, text) for p in case['points']), item_id
