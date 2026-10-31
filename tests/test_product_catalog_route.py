from app.agent.workflow import product_catalog_query
from app.tools.business import query_product


def test_price_and_stock_question_uses_the_product_data_path():
    assert product_catalog_query("智能猫砂盆现在的价格和库存是多少？") is True
    assert product_catalog_query("自动饮水机有现货吗？") is True
    product = query_product.invoke({"product_name": "智能猫砂盆"})
    assert isinstance(product["price"], int)
    assert isinstance(product["stock"], int)


def test_specification_policy_and_mixed_questions_keep_the_knowledge_path():
    assert product_catalog_query("智能猫砂盆容量是多少，价格和库存是多少？") is False
    assert product_catalog_query("智能猫砂盆的价格和规格是什么？") is False
    assert product_catalog_query("智能猫砂盆有货吗，保修多久？") is False
    assert product_catalog_query("价格保护政策是什么？") is False
    assert product_catalog_query("积分最多能抵多少钱？") is False
    assert product_catalog_query("会员积分能抵多少运费？") is False
