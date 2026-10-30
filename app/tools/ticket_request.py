"""建单请求资格来自顾客原话；分类模型不能自行授予写权限。"""
import re


def ticket_request_state(previous: bool, text: str) -> bool:
    if re.fullmatch(r"(?:算了|不用了|取消吧|不办了|先不建了|不建了|先不用了)[。！!，,\s]*", text):
        return False
    if re.search(r"(?:不要|不用|不想|别|取消|不需要).{0,8}(?:工单|建单)", text):
        return False
    if re.search(r"(?:帮我|给我|我要|请|需要|想要|要|麻烦).{0,10}(?:建|开|创建|提交|登记).{0,5}工单|(?:建|创建|开)个?工单", text):
        return True
    if re.search(r"工单[^。！？!?]{0,40}(?:继续办理|继续建单|继续创建|继续提交)", text):
        return True
    return bool(previous)


ORDER_REQUIRED_TYPES = frozenset({"退货退款", "仅退款", "换货", "补发", "维修"})


def ticket_requires_order(ticket_type: str) -> bool:
    """具体购买商品的售后工单需要关联订单；投诉和咨询不要求。"""

    return ticket_type in ORDER_REQUIRED_TYPES


def ticket_product_mismatch(description: str, order_data: dict | None, message: str = "") -> bool:
    """顾客描述的商品与所选订单商品明显不同时，要求重新确认订单。"""

    from .business import PRODUCTS

    if not isinstance(order_data, dict):
        return False
    text = f"{description} {message}"
    described = [name for name in PRODUCTS if name in text]
    order_product = str(order_data.get("product_name") or order_data.get("product") or "")
    if not described or not order_product:
        return False
    return not any(name in order_product or order_product in name for name in described)


def ticket_topic_switched(text: str, intent: str) -> bool:
    """明确改问其他业务时结束待补充工单；普通问题描述仍用于补全。"""
    if intent not in {"物流", "订单", "商品咨询", "退款退货", "售后"}:
        return False
    text = text.strip()
    return bool(re.search(r"^(?:那|另外|还有|顺便|对了).*(?:吗|呢|怎么|多少|什么|谁|哪里|哪儿|多久|查询|查查|看看)", text)
                or re.search(r"(?:帮我|我要|我想|请|先|现在).{0,6}(?:查|查询|看看|了解)", text))
