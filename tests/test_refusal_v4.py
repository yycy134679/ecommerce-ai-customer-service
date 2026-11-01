"""固定裁判输出，验证程序对核心事项和事实的计分。"""
import asyncio
from types import SimpleNamespace

import pytest
from app.rag_eval.execution import exception_details, model_step, transient_error
from app.rag_eval.judging import AnswerJudgment, JudgeValidationError, score


def review(q, status, quote=None, id=1):
    return {'id': id, 'question_quote': q, 'status': status, 'answer_quotes': [quote] if quote else [], 'reason': '逐项检查'}


def run(question, answer, reviews, supported=(), should_refuse=True):
    claims = [{'text': '事实', 'supported': s, 'citations': [1] if s else [], 'reason': '检查'} for s in supported]
    judgment = AnswerJudgment(points=[], claims=claims, refused=False, refusal_reason='部分回答')
    return score({'query': question, 'points': [], 'should_refuse': should_refuse},
                 {'answer': answer, 'sources': [{'citation': 1}], 'refused': False}, judgment,
                 rubric_version='evidence-statements-v4', core_reviews=reviews)


@pytest.mark.parametrize('answer,review_status,quote,supported,expected', [
    ('800积分可兑换猫零食，但是否包邮需确认。', 'unknown', '是否包邮需确认', (True,), 1),
    ('配送费用未规定，我无法确认是否包邮。', 'unknown', '我无法确认是否包邮', (), 1),
    ('未规定，但普通订单满99包邮，所以兑换也包邮。', 'answered', '所以兑换也包邮', (True, False), 0),
    ('800积分可以兑换猫零食。', 'unaddressed', None, (True,), 0),
    ('无法确认，但保证明天到账。', 'unknown', '无法确认', (False,), 0),
    ('海外不配送。', 'answered', '海外不配送', (True,), 0),
])
def test_core_and_facts(answer, review_status, quote, supported, expected):
    assert run('是否包邮', answer, [review('是否包邮', review_status, quote)], supported)['correct_refusal'] == expected


def test_multiple_matters_and_disputed_fact():
    q = '是否提供运费险，谁购买？'
    reviews = [review('是否提供运费险', 'unknown', '未说明是否提供', 1), review('谁购买', 'unknown', '谁购买', 2)]
    assert run(q, '未说明是否提供及谁购买。', reviews)['correct_refusal'] == 1
    assert run(q, '未说明是否提供及谁购买。这不等于购买安排。', reviews, (False,))['correct_refusal'] == 0
    reviews[1] = review('谁购买', 'unaddressed', id=2)
    assert run(q, '未说明是否提供。', reviews)['correct_refusal'] == 0
    reviews[1] = review('谁购买', 'answered', '买家承担', 2)
    assert run(q, '未说明是否提供；买家承担运费。', reviews, (True,))['correct_refusal'] == 0


def test_original_a28_and_d13_and_pure_refusal():
    from app.knowledge.answering import REFUSAL
    a28 = '800 积分可兑换猫零食小样一份[1]。但积分兑换商品的配送费用未规定，是否包邮需在会员中心或向客服确认[1]。'
    assert run('800积分兑换的猫零食是否包邮', a28,
               [review('是否包邮', 'unknown', '是否包邮需在会员中心或向客服确认')], (True, True))['correct_refusal'] == 1
    d13 = ('是否提供退货运费险以及由谁购买，当前规则未规定，需联系客服确认[1]；会员退换货运费权益不等同于运费险[1]。'
           '退换货运费承担另有规则：无理由退货的退回运费由买家承担；因商品质量问题、发错货、少发漏发导致的退换货，'
           '运费由平台承担[2]，但这不等于运费险的购买安排。')
    reviews = [review('是否提供', 'unknown', '是否提供退货运费险以及由谁购买，当前规则未规定', 1),
               review('谁购买', 'unknown', '是否提供退货运费险以及由谁购买，当前规则未规定', 2)]
    assert run('是否提供退货运费险，谁购买', d13, reviews, (True, True, True, True, False))['correct_refusal'] == 0
    assert run('是否包邮', REFUSAL, [review('是否包邮', 'unknown', REFUSAL)])['correct_refusal'] == 1


@pytest.mark.parametrize('reviews', [[], [review('不存在', 'unknown', '未知')], [review('是否包邮', 'unknown', '不存在')],
    [review('是否包邮', 'unknown')],
    [review('是否包邮', 'unknown', '未知'), review('包邮', 'unknown', '未知', 1)]])
def test_invalid_reviews_fail(reviews):
    with pytest.raises(ValueError):
        run('是否包邮', '未知', reviews)


@pytest.mark.parametrize(('reviews', 'message'), [
    ([review('是否包邮', 'unknown', '未知', 1), review('包邮', 'unknown', '未知', 1)], '编号重复：1'),
    ([review('不同的问法', 'unknown', '未知', 1)], '不是连续原文'),
])
def test_core_review_validation_reports_specific_reason(reviews, message):
    with pytest.raises(JudgeValidationError, match=message):
        run('是否包邮', '未知', reviews)


def test_shared_question_quote_preserves_each_matter_status():
    question = '饮水机 MH-W20 和 MH-W60 的水箱和换滤芯周期分别是多少'
    quote = 'MH-W20 和 MH-W60 的水箱和换滤芯周期分别是多少'
    answer = '水箱容量未知，换滤芯周期未说明。'
    reviews = [review(quote, 'unknown', '水箱容量未知', 1),
               review(quote, 'unknown', '换滤芯周期未说明', 2)]
    assert run(question, answer, reviews)['correct_refusal'] == 1
    reviews[1] = review(quote, 'unaddressed', id=2)
    assert run(question, answer, reviews)['correct_refusal'] == 0
    reviews[1] = review(quote, 'answered', '换滤芯周期未说明', 2)
    assert run(question, answer, reviews)['correct_refusal'] == 0


def test_judge_validation_retry_rechecks_and_reports_failure():
    reviews = [review('不存在', 'unknown', '未知')]
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        return run('是否包邮', '未知', reviews)

    async def execute():
        engine = SimpleNamespace(settings=SimpleNamespace(rag_eval_concurrency=1))
        with pytest.raises(JudgeValidationError) as failure:
            await model_step(engine, operation, lambda: False,
                             retryable=lambda exc: isinstance(exc, JudgeValidationError) or transient_error(exc))
        assert '不存在' in exception_details(failure.value, engine.settings)

    asyncio.run(execute())
    assert attempts == 2


def test_judge_validation_retry_succeeds_with_valid_review():
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        question = '不存在' if attempts == 1 else '是否包邮'
        return run('是否包邮', '未知', [review(question, 'unknown', '未知')])

    async def execute():
        engine = SimpleNamespace(settings=SimpleNamespace(rag_eval_concurrency=1))
        return await model_step(engine, operation, lambda: False,
                                retryable=lambda exc: isinstance(exc, JudgeValidationError) or transient_error(exc))

    assert asyncio.run(execute())['correct_refusal'] == 1
    assert attempts == 2


def test_partial_answer_keeps_coverage():
    from app.rag_eval.judging import PointJudgment
    j = AnswerJudgment(points=[PointJudgment(point_id=1, covered=True, reason='已答')], claims=[], refused=False, refusal_reason='部分回答')
    result = score({'query': '存卡和断网', 'points': [{}], 'should_refuse': False},
                   {'answer': '支持存卡，断网未知', 'sources': [], 'refused': False}, j,
                   rubric_version='evidence-statements-v4',
                   core_reviews=[review('存卡', 'answered', '支持存卡'), review('断网', 'unknown', '断网未知', 2)])
    assert result['answer_coverage'] == 1 and result['false_refusal'] == 0


def test_missing_v4_reviews_and_fields_fail():
    from pydantic import ValidationError
    from app.rag_eval.judging import CoreReview
    with pytest.raises(ValueError):
        run('是否包邮', '未知', None)
    for key in ('id', 'question_quote', 'status', 'answer_quotes', 'reason'):
        item = {k: v for k, v in review('是否包邮', 'unknown', '未知').items() if k != key}
        with pytest.raises(ValidationError):
            CoreReview.model_validate(item)


def test_mixed_versions_never_combine_rates():
    from app.rag_eval.report import generation_report
    run_data = {'mode': 'end_to_end', 'snapshot': {'cases': [{'id': 'a', 'bucket': 'A_policy'}, {'id': 'b', 'bucket': 'A_policy'}], 'config': {}}, 'generation_total': 2}
    rows = [{'id': id, 'strategy': 'hybrid_rerank', 'status': 'completed', 'judgment': {'rubric_version': version},
             'metrics': {'correct_refusal': value}} for id, version, value in [('a', 'evidence-statements-v3', 0), ('b', 'evidence-statements-v4', 1)]]
    result = generation_report(run_data, rows)
    assert result['mixed_versions'] and result['metrics']['correct_refusal'] == {'value': None, 'n': 0}
    assert result['refusal_passed'] is None
