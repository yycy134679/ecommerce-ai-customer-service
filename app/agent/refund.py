from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, datetime, timedelta
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from ..tools.business import list_customer_orders

from .query import mentioned_order_ids


SHANGHAI = ZoneInfo("Asia/Shanghai")
STATUS_UNKNOWN = "unknown"
STATUS_MET = "met"
STATUS_NOT_MET = "not_met"

ORDER_STAGE_LABELS = {
    "unpaid": "待付款",
    "unshipped": "未发货",
    "shipped": "运输中尚未签收",
    "delivered": "已签收",
    "cancelled": "已取消",
    "unknown": "未知",
}

CONDITION_LABELS = {
    "within_return_window": "签收日期在无理由退货时限内",
    "item_intact": "商品完好",
    "resale_unaffected": "不影响二次销售",
    "category_eligible": "商品不属于无理由退货例外",
}

REQUEST_LABELS = {
    "return_refund": "退货退款",
    "refund_only": "仅退款",
    "exchange": "换货",
    "repair": "维修",
    "damage": "破损处理",
    "missing": "少件补发",
    "cancel": "取消订单",
    "other": "其他售后",
}


def _unknown_fact() -> dict[str, Any]:
    return {"status": STATUS_UNKNOWN, "quote": None, "observed_on": None}


def _empty_customer_statements() -> dict[str, dict[str, Any]]:
    return {
        "received": _unknown_fact(),
        "packaging": {**_unknown_fact(), "value": STATUS_UNKNOWN},
        "item_intact": _unknown_fact(),
        "accessories_complete": _unknown_fact(),
        "resale_unaffected": _unknown_fact(),
        "quality_issue": _unknown_fact(),
        "return_category": {**_unknown_fact(), "value": STATUS_UNKNOWN},
        "consumable": {**_unknown_fact(), "value": STATUS_UNKNOWN},
        "no_reason_mark": {**_unknown_fact(), "value": STATUS_UNKNOWN},
        "transport_damage": _unknown_fact(),
        "damage_evidence": _unknown_fact(),
    }


def _last_match(text: str, pattern: str) -> re.Match[str] | None:
    matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
    return matches[-1] if matches else None


def _last_positive_match(
    text: str, pattern: str, negatives: Sequence[str]
) -> re.Match[str] | None:
    matches = [
        match for match in re.finditer(pattern, text, flags=re.IGNORECASE)
        if not any(text[max(0, match.start() - len(word)) : match.start()].endswith(word)
                   for word in negatives)
    ]
    return matches[-1] if matches else None


def _tool_result_payload(message: ToolMessage) -> Mapping[str, Any] | None:
    if message.status == "error":
        return None
    content = message.content
    if isinstance(content, list):
        content = "\n".join(
            str(block.get("text") or "") for block in content if isinstance(block, dict)
        )
    if not isinstance(content, str):
        return None
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, Mapping) else None


def _order_tool_attempts(
    messages: Sequence[BaseMessage], customer_id: str | None = None
) -> list[tuple[int, str, bool]]:
    """识别 query_order 调用；只有带结果且归属通过的调用才算成功。"""

    allowed: set[str] | None = None
    if customer_id:
        allowed = {str(item.get("order_id")) for item in list_customer_orders(customer_id)}
    results: list[tuple[int, str, bool]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            if call.get("name") != "query_order":
                continue
            args = call.get("args")
            if not isinstance(args, dict) or args.get("order_id") is None:
                continue
            call_id = str(call.get("id") or "")
            order_id = str(args["order_id"])
            owned = allowed is not None and order_id in allowed
            succeeded = False
            for follow in messages[index + 1:]:
                if isinstance(follow, HumanMessage):
                    break
                if not isinstance(follow, ToolMessage) or follow.tool_call_id != call_id:
                    continue
                payload = _tool_result_payload(follow)
                data = payload.get("data") if payload is not None else None
                if (owned and payload is not None and payload.get("ok") is True
                        and isinstance(data, Mapping)
                        and str(data.get("order_id")) == order_id):
                    succeeded = True
                break
            results.append((index, order_id, succeeded))
    return results


def _order_tool_results(
    messages: Sequence[BaseMessage], customer_id: str | None = None
) -> list[tuple[int, str]]:
    return [
        (index, order_id)
        for index, order_id, succeeded in _order_tool_attempts(messages, customer_id)
        if succeeded
    ]


def _order_scoped_records(
    messages: Sequence[BaseMessage], customer_id: str | None = None
) -> list[tuple[int, str, str]]:
    active: str | None = None
    pending_human: str | None = None
    pending_orders: set[str] = set()
    pending_index: int | None = None
    records: list[tuple[int, str, str]] = []
    markers_by_index: dict[int, list[tuple[str, bool]]] = {}
    for marker_index, marker_order, succeeded in _order_tool_attempts(messages, customer_id):
        markers_by_index.setdefault(marker_index, []).append((marker_order, succeeded))
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            # 上一条顾客原话在出现新的 query_order 标记前，仍属于当时的订单。
            # 明确提到另一笔订单时先保留，等实际查询结果验证后再归属。
            if pending_human and pending_index is not None:
                if active and (
                    not pending_orders
                    or (len(pending_orders) == 1 and active in pending_orders)
                ):
                    record = (pending_index, active, pending_human)
                    if not records or records[-1] != record:
                        records.append(record)
            pending_human = (message.content if isinstance(message.content, str) else "").strip()
            pending_orders = mentioned_order_ids(pending_human)
            pending_index = index
            continue
        for marker, succeeded in markers_by_index.get(index, []):
            if not succeeded:
                active = None
                pending_human = None
                pending_orders = set()
                pending_index = None
                continue
            if pending_human and pending_index is not None and (
                not pending_orders
                or (len(pending_orders) == 1 and marker in pending_orders)
            ):
                record = (pending_index, marker, pending_human)
                if not records or records[-1] != record:
                    records.append(record)
            active = marker
            pending_human = None
            pending_orders = set()
            pending_index = None
    if pending_human and pending_index is not None and active:
        if not pending_orders or (len(pending_orders) == 1 and active in pending_orders):
            record = (pending_index, active, pending_human)
            if not records or records[-1] != record:
                records.append(record)
    return records


def order_scoped_user_records(
    messages: Sequence[BaseMessage], order_id: str, customer_id: str | None = None
) -> list[tuple[int, str]]:
    """返回订单范围内的顾客原话及消息位置，位置用于处理重复原话。"""

    scoped = [
        (index, text) for index, scoped_order, text in _order_scoped_records(messages, customer_id)
        if scoped_order == order_id
    ]
    if not scoped and not _order_tool_attempts(messages, customer_id):
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if isinstance(message, HumanMessage) and str(message.content).strip():
                text = str(message.content).strip()
                orders = mentioned_order_ids(text)
                if not orders or (len(orders) == 1 and order_id in orders):
                    scoped.append((index, text))
                    break
    return scoped


def order_scoped_user_messages(
    messages: Sequence[BaseMessage], order_id: str, customer_id: str | None = None
) -> list[str]:
    """按订单查询标记切分历史，防止其他订单的顾客陈述串入本单。"""

    return [text for _, text in order_scoped_user_records(messages, order_id, customer_id)]


def refund_order_from_history(
    messages: Sequence[BaseMessage], customer_id: str | None = None
) -> str | None:
    """从最近成功且归属已核对的订单工具结果恢复未完成退款会话的订单。"""

    records = _order_scoped_records(messages, customer_id)
    for _, order_id, text in reversed(records):
        if request_kind(text) in {"return_refund", "refund_only"}:
            return order_id
    return None


def order_stage(order_data: Mapping[str, Any] | None) -> str:
    if not isinstance(order_data, Mapping):
        return "unknown"
    status = str(order_data.get("status") or "")
    logistics = order_data.get("logistics")
    logistics_status = str(logistics.get("status") or "") if isinstance(logistics, Mapping) else ""
    if status == "已取消":
        return "cancelled"
    if status == "待付款":
        return "unpaid"
    if logistics_status == "已签收":
        return "delivered"
    if logistics_status in {"已揽件", "运输中", "派送中"}:
        return "shipped"
    if status in {"已付款", "待发货"}:
        return "unshipped"
    if status == "已发货" and order_data.get("logistics_query") in {
        "failed",
        "unavailable",
    }:
        return "unknown"
    if status == "已签收":
        return "delivered"
    if status == "已发货":
        return "shipped"
    return "unknown"


def request_kind(text: str) -> str:
    if re.search(r"(?:少件|缺件|少发|漏发|漏件)", text):
        return "missing"
    if re.search(r"(?:换货|换一?[个码件款]|尺码不合适|想换)", text):
        return "exchange"
    if re.search(r"(?:维修|保修|返修|修理)", text):
        return "repair"
    if re.search(r"(?:取消订单|不要了.*取消|帮我取消)", text):
        return "cancel"
    if re.search(r"(?:退款|退货|退掉|退了|能退|可以退|想退|要退)|退[吗呢]", text):
        if re.search(r"(?:破损|损坏|坏了|质量问题|故障)", text) and not re.search(r"(?:退款|退货|能退|可以退|想退|要退|退掉)", text):
            return "damage"
        return "return_refund" if re.search(r"(?:退货|退掉|退了|想退|要退|能退|可以退)|退[吗呢]", text) else "refund_only"
    if re.search(r"(?:破损|损坏|坏了|质量问题|故障)", text):
        return "damage"
    return "other"


def _received_date(text: str, observed_on: date) -> tuple[str, date | None] | None:
    if _last_match(text, r"(?:还没|还没有|尚未|没有|没|未)收到|(?:还没|还没有|尚未|没有|没)签收|未签收"):
        return STATUS_NOT_MET, None
    if _last_match(text, r"(?:一周多|超过\s*[7七]\s*天|半个?月|两周|[89]\s*天前|十多天)"):
        return STATUS_NOT_MET, None
    if _last_match(text, r"(?:一周内|这几天)"):
        return STATUS_UNKNOWN, None
    match = _last_match(text, r"(?:(今天|昨日|昨天|前天)\s*(?:收到|签收|到手)|(?:收到|签收|到手)\s*(?:是|在)?\s*(今天|昨日|昨天|前天))")
    if match:
        word = match.group(1) or match.group(2)
        offset = {"今天": 0, "今日": 0, "昨天": 1, "昨日": 1, "前天": 2}[word]
        received = observed_on - timedelta(days=offset)
        return (STATUS_MET if offset <= 7 else STATUS_NOT_MET), received
    match = _last_match(text, r"([2-7])\s*天前\s*(?:收到|签收|到手)")
    if match:
        return STATUS_MET, observed_on - timedelta(days=int(match.group(1)))
    match = _last_match(text, r"(\d{1,2})\s*月\s*(\d{1,2})\s*日?\s*(?:收到|签收|到手)")
    if match:
        try:
            received = date(observed_on.year, int(match.group(1)), int(match.group(2)))
        except ValueError:
            return STATUS_UNKNOWN, None
        if received > observed_on:
            return STATUS_UNKNOWN, received
        return (STATUS_MET if (observed_on - received).days <= 7 else STATUS_NOT_MET), received
    match = _last_match(text, r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})\s*日?\s*(?:收到|签收|到手)")
    if match:
        try:
            received = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            return STATUS_UNKNOWN, None
        if received > observed_on:
            return STATUS_UNKNOWN, received
        return (STATUS_MET if (observed_on - received).days <= 7 else STATUS_NOT_MET), received
    if _last_match(text, r"(?:收到|签收|到手|收货)"):
        return STATUS_UNKNOWN, None
    return None


def _update_customer_statements(case: dict[str, Any], texts: Sequence[str], observed_on: date) -> None:
    facts = case["customer_statements"]
    for text in texts:
        received = _received_date(text, observed_on)
        if received is not None:
            value, received_on = received
            previous_received = facts["received"]
            if (value == STATUS_UNKNOWN and previous_received.get("status") in {STATUS_MET, STATUS_NOT_MET}):
                received = None
            else:
                facts["received"] = {
                    "status": value,
                    "quote": text,
                    "observed_on": observed_on.isoformat(),
                    "received_on": received_on.isoformat() if received_on else None,
                }
        opened = _last_match(text, r"(?:已经?拆封|拆开了|拆封了|用过了|使用了|穿过|洗过)")
        unopened = _last_match(text, r"(?:还没拆封|未拆封|没有拆封|没拆封|还没拆|没拆开)")
        if opened or unopened:
            chosen = opened if (opened and (not unopened or opened.start() > unopened.start())) else unopened
            facts["packaging"] = {
                "status": STATUS_MET,
                "quote": text,
                "observed_on": observed_on.isoformat(),
                "value": "opened" if chosen is opened else "unopened",
            }
        intact_bad = _last_positive_match(
            text,
            r"(?:破损|损坏|有划痕|有瑕疵|有损伤|损伤|坏了|故障)",
            ("没有", "没", "无"),
        )
        intact_good = _last_match(text, r"(?:商品完好|东西完好|完好无损|没有损坏|没坏)")
        if intact_bad or intact_good:
            chosen = intact_bad if (intact_bad and (not intact_good or intact_bad.start() > intact_good.start())) else intact_good
            facts["item_intact"] = {
                "status": STATUS_NOT_MET if chosen is intact_bad else STATUS_MET,
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }
        accessory_clauses = [
            clause for clause in re.split(r"[，,。；;！？?]", text)
            if clause.strip() and not re.search(
                r"(?:吗|呢|是否|是不是|有没有|齐不齐|全不全|缺不缺|少不少)", clause
            )
        ]
        for clause in accessory_clauses:
            accessory_negative = _last_match(
                clause,
                r"(?:没有|没|未)(?:缺少|少|缺|缺失)"
                r"|(?:不是|并非|非)(?:缺少|少|缺|缺失|不齐全|不完整)",
            )
            accessory_bad = _last_positive_match(
                clause,
                r"(?:缺少|少了|缺了|少|缺|不齐全|不完整).{0,8}(?:配件|附件)"
                r"|(?:配件|附件).{0,8}(?:缺少|缺失|少了|缺了|不齐全|不完整|不全)",
                ("没有", "没", "未", "不", "不是", "并非", "非", "不少", "不缺"),
            )
            accessory_good = _last_match(
                clause,
                r"(?:配件|附件)(?:都|已经|已)?(?:齐全|完整|都在|不缺|没有缺少)"
                r"|(?:没有|没|未)(?:缺少|少|缺|缺失).{0,2}(?:配件|附件)"
                r"|(?:配件|附件)(?:没有|没|未)(?:缺少|少|缺|缺失)",
            )
            if accessory_negative:
                accessory_bad = None
            if accessory_bad or accessory_good:
                chosen = accessory_bad if (
                    accessory_bad and
                    (not accessory_good or accessory_bad.start() > accessory_good.start())
                ) else accessory_good
                facts["accessories_complete"] = {
                    "status": STATUS_NOT_MET if chosen is accessory_bad else STATUS_MET,
                    "quote": text,
                    "observed_on": observed_on.isoformat(),
                }
        resale_bad = _last_positive_match(
            text, r"(?:影响二次销售|不能二次销售|影响再次销售)", ("不", "没有", "不会")
        )
        resale_uncertain = _last_match(
            text,
            r"(?:可能|也许|或许|大概|不确定|担心|会不会|是否)"
            r"[^。！？；，,]{0,10}(?:影响二次销售|影响再次销售|不能二次销售)",
        )
        resale_good = _last_match(text, r"(?:不影响二次销售|不影响再次销售|不影响再卖)")
        if resale_uncertain:
            facts["resale_unaffected"] = {
                "status": STATUS_UNKNOWN,
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }
        elif resale_bad or resale_good:
            chosen = resale_bad if (resale_bad and (not resale_good or resale_bad.start() > resale_good.start())) else resale_good
            facts["resale_unaffected"] = {
                "status": STATUS_NOT_MET if chosen is resale_bad else STATUS_MET,
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }
        quality_bad = _last_positive_match(
            text, r"(?:质量问题|有故障|坏了|损坏|破损|无法使用|不能用)", ("没有", "不是", "无")
        )
        quality_good = _last_match(text, r"(?:没有质量问题|不是质量问题|质量没问题)")
        if quality_bad or quality_good:
            chosen = quality_bad if (quality_bad and (not quality_good or quality_bad.start() > quality_good.start())) else quality_good
            facts["quality_issue"] = {
                "status": STATUS_NOT_MET if chosen is quality_good else STATUS_MET,
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }
        category_bad = _last_positive_match(
            text,
            r"(?:定制(?:类|商品)?|生鲜(?:类|商品)?)",
            ("不是", "非", "没有", "未", "没", "不算"),
        )
        category_good = _last_positive_match(
            text,
            r"(?:普通商品|非定制|不是定制|不算定制|非生鲜|不是生鲜|不算生鲜)",
            ("不是", "并非", "非", "不算", "不属于"),
        )
        if category_bad or category_good:
            chosen = category_bad if (
                category_bad and (not category_good or category_bad.start() > category_good.start())
            ) else category_good
            facts["return_category"] = {
                "status": STATUS_NOT_MET if chosen is category_bad else STATUS_MET,
                "value": "excluded" if chosen is category_bad else "ordinary",
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }
        consumable_bad = _last_positive_match(
            text,
            r"(?:(?<!智能)猫砂(?!盆)|消耗品)",
            ("不是", "并非", "非", "没有", "未", "没", "不算"),
        )
        consumable_good = _last_match(
            text,
            r"(?:不是猫砂|非猫砂|不算猫砂|不是消耗品|非消耗品|不算消耗品)",
        )
        if consumable_bad or consumable_good:
            chosen = consumable_bad if (
                consumable_bad and (not consumable_good or consumable_bad.start() > consumable_good.start())
            ) else consumable_good
            facts["consumable"] = {
                "status": STATUS_MET if chosen is consumable_bad else STATUS_NOT_MET,
                "value": "consumable" if chosen is consumable_bad else "ordinary",
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }
        mark_bad = _last_positive_match(
            text,
            r"(?:标注.{0,12}不支持无理由退货|不支持无理由退货|标注.{0,12}不支持退货|不支持退货)",
            ("不是", "并非", "非", "没有明确标注", "未明确标注", "没有明确标明", "未明确标明",
             "没有标注", "未标注", "没标注", "没有", "未", "没"),
        )
        mark_good = _last_match(
            text,
            r"(?:没有(?:明确)?(?:标注|标明).{0,8}不支持|未(?:明确)?(?:标注|标明).{0,8}不支持|"
            r"没(?:有)?(?:明确)?标注.{0,8}不支持|没有不支持|"
            r"(?:商品页面|页面|商品详情).{0,12}(?:写着|标明|标注|说明).{0,8}"
            r"(?<!不)支持.{0,8}(?:七天|7天)?无理由退货|"
            r"(?:商品|页面).{0,8}(?<!不)支持(?:七天|7天)?无理由退货)",
        )
        if mark_bad or mark_good:
            chosen = mark_bad if (
                mark_bad and (not mark_good or mark_bad.start() > mark_good.start())
            ) else mark_good
            facts["no_reason_mark"] = {
                "status": STATUS_MET if chosen is mark_bad else STATUS_NOT_MET,
                "value": "marked" if chosen is mark_bad else "unmarked",
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }
        transport_bad = _last_positive_match(
            text,
            r"(?:(?:运输|快递|物流)(?:途中|中|过程)?|收到时|开箱时|拆箱时|外包装)"
            r"[^。！？；，,]{0,12}(?:破损|损坏|摔坏|压坏|进水|坏了)",
            ("不是", "并非", "非", "没有", "无", "人为", "自己"),
        )
        transport_negative = _last_match(
            text,
            r"(?:(?:不是|并非|非)(?:运输|快递|物流)(?:途中|中|过程)?[^。！？；，,]{0,12}"
            r"(?:破损|损坏|摔坏|压坏)|(?:自己|人为)[^。！？；，,]{0,8}(?:弄坏|损坏|破损))",
        )
        if transport_bad or transport_negative:
            chosen = transport_bad if (
                transport_bad and (not transport_negative or transport_bad.start() > transport_negative.start())
            ) else transport_negative
            facts["transport_damage"] = {
                "status": STATUS_MET if chosen is transport_bad else STATUS_NOT_MET,
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }
        evidence_bad = _last_match(
            text, r"(?:没有|没拍|未拍|未提供|没有提供|不能提供|无法提供).{0,6}(?:照片|图片|视频|开箱视频)"
        )
        evidence_good = _last_positive_match(
            text,
            r"(?:我有|已有|带了|可以提供|能够提供|已经提供|已提供|提供了|拍了|拍摄了|"
            r"上传了|附上|发你|给你|有开箱视频|有照片和视频|有图片和视频)"
            r"[^。！？；，,]{0,8}(?:照片|图片|视频|开箱视频|录像|截图)",
            ("没有", "没", "未", "无", "不能", "无法"),
        )
        if evidence_bad or evidence_good:
            chosen = evidence_bad if (
                evidence_bad and (not evidence_good or evidence_bad.start() > evidence_good.start())
            ) else evidence_good
            facts["damage_evidence"] = {
                "status": STATUS_NOT_MET if chosen is evidence_bad else STATUS_MET,
                "quote": text,
                "observed_on": observed_on.isoformat(),
            }


def _policy_source(sources: Sequence[Mapping[str, Any]], terms: Sequence[str]) -> Mapping[str, Any] | None:
    for source in sources:
        answer = str(source.get("answer") or "")
        if all(term in answer for term in terms):
            return source
    return None


def _policy_conditions(sources: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    definitions = {
        "return_window": ("自签收之日起 7 天内",),
        "item_condition": ("商品完好", "不影响二次销售"),
        "category_rule": ("定制类", "生鲜类商品除外"),
        "exclusion_rule": ("不支持退货", "猫砂"),
        "refund_process": ("申请退款",),
        "refusal_process": ("拒收", "退款"),
        "quality_rule": ("质量问题",),
        "quality_refund": ("质量问题", "退款"),
        "warranty_rule": ("保修",),
        "transport_damage": ("48 小时", "运输", "破损", "开箱视频", "照片"),
        "exchange_rule": ("换货",),
    }
    conditions: dict[str, dict[str, Any]] = {}
    for key, terms in definitions.items():
        source = _policy_source(sources, terms)
        status = STATUS_MET if source is not None else STATUS_UNKNOWN
        if source is not None and key in {"quality_refund", "transport_damage"}:
            answer = str(source.get("answer") or "")
            if re.search(r"(?:不支持|不予|不能).{0,6}退款", answer):
                status = STATUS_NOT_MET
        conditions[key] = {
            "status": status,
            "source_id": source.get("id") if source is not None else None,
            "quote": str(source.get("answer") or "") if source is not None else None,
        }
    return conditions


def _order_facts(order_data: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(order_data, Mapping):
        return {
            "stage": "unknown", "product_name": None, "status": None, "tracking_status": None,
            "category": None,
        }
    logistics = order_data.get("logistics")
    return {
        "stage": order_stage(order_data),
        "product_name": order_data.get("product_name") or order_data.get("product"),
        "status": order_data.get("status"),
        "tracking_status": logistics.get("status") if isinstance(logistics, Mapping) else None,
        "logistics_query": order_data.get("logistics_query"),
        "delivery_record": order_data.get("delivery_record"),
        "category": order_data.get("category"),
    }


def _category_eligible(case: dict[str, Any]) -> dict[str, Any]:
    order_facts = case["order_facts"]
    product_name = str(order_facts.get("product_name") or "")
    category = str(order_facts.get("category") or "").strip()
    packaging = case["customer_statements"]["packaging"]
    customer_category = case["customer_statements"].get("return_category") or {
        "status": STATUS_UNKNOWN, "value": STATUS_UNKNOWN, "quote": None, "observed_on": None,
    }
    customer_consumable = case["customer_statements"].get("consumable") or {
        "status": STATUS_UNKNOWN, "value": STATUS_UNKNOWN, "quote": None, "observed_on": None,
    }
    customer_mark = case["customer_statements"].get("no_reason_mark") or {
        "status": STATUS_UNKNOWN, "value": STATUS_UNKNOWN, "quote": None, "observed_on": None,
    }
    category_excluded: bool | None = None
    consumable: bool | None = None
    mark_excluded: bool | None = None
    if category in {"定制", "生鲜", "生鲜类", "定制类"}:
        category_excluded = True
    elif category == "猫砂" or category in {"消耗品", "猫砂等消耗品"}:
        category_excluded = False
        consumable = True
    elif category in {"宠物电器", "宠物食品", "宠物用品", "服饰", "箱包"}:
        category_excluded = False
        consumable = False if category != "宠物食品" else None
    if customer_category.get("status") == STATUS_MET:
        category_excluded = False
    elif customer_category.get("status") == STATUS_NOT_MET:
        category_excluded = True
    if customer_consumable.get("status") == STATUS_MET:
        consumable = True
        if category_excluded is None:
            category_excluded = False
    elif customer_consumable.get("status") == STATUS_NOT_MET:
        consumable = False
    if customer_mark.get("status") == STATUS_MET:
        mark_excluded = True
    elif customer_mark.get("status") == STATUS_NOT_MET:
        mark_excluded = False
    if category_excluded is True:
        return {
            "status": STATUS_NOT_MET,
            "quote": customer_category.get("quote") or f"商品类别：{category}",
            "source": "customer" if customer_category.get("status") == STATUS_NOT_MET else "order",
        }
    if mark_excluded is True:
        return {"status": STATUS_NOT_MET, "quote": customer_mark.get("quote"), "source": "customer"}
    if consumable is True and packaging.get("value") == "opened":
        return {"status": STATUS_NOT_MET, "quote": packaging.get("quote"), "source": "customer"}
    if category_excluded is None or mark_excluded is None:
        return {"status": STATUS_UNKNOWN, "quote": product_name or None, "source": "order"}
    if packaging.get("value") == "unopened" or consumable is False:
        customer_quote = customer_category.get("quote")
        if customer_quote:
            return {"status": STATUS_MET, "quote": customer_quote, "source": "customer"}
        source = "order" if category else "customer"
        return {"status": STATUS_MET, "quote": product_name or category or None, "source": source}
    return {"status": STATUS_UNKNOWN, "quote": product_name or None, "source": "order"}


def _window_condition(received: Mapping[str, Any], evaluated_on: date, days: int) -> dict[str, Any]:
    if received.get("status") == STATUS_NOT_MET:
        return {"status": STATUS_NOT_MET, "quote": received.get("quote"), "source": "customer"}
    received_on = received.get("received_on")
    if received.get("status") != STATUS_MET or not received_on:
        return {"status": STATUS_UNKNOWN, "quote": received.get("quote"), "source": "customer"}
    received_date = date.fromisoformat(str(received_on))
    if received_date > evaluated_on:
        return {"status": STATUS_UNKNOWN, "quote": received.get("quote"), "source": "customer"}
    elapsed = (evaluated_on - received_date).days
    if days == 2:
        status = STATUS_MET if elapsed <= 1 else STATUS_NOT_MET if elapsed > 2 else STATUS_UNKNOWN
    else:
        status = STATUS_MET if elapsed <= days else STATUS_NOT_MET
    return {
        "status": status,
        "quote": received.get("quote"),
        "source": "customer",
    }


def _conditions(case: dict[str, Any], evaluated_on: date) -> dict[str, dict[str, Any]]:
    facts = case["customer_statements"]
    received = facts["received"]
    return {
        "within_return_window": _window_condition(received, evaluated_on, 7),
        "within_transport_window": _window_condition(received, evaluated_on, 2),
        "item_intact": {**facts["item_intact"], "source": "customer"},
        "resale_unaffected": {**facts["resale_unaffected"], "source": "customer"},
        "quality_issue": {**facts["quality_issue"], "source": "customer"},
        "category_eligible": _category_eligible(case),
        "transport_damage": {**facts["transport_damage"], "source": "customer"},
        "damage_evidence": {**facts["damage_evidence"], "source": "customer"},
        "platform_verification": {
            "status": STATUS_UNKNOWN,
            "quote": "运输破损退款需平台核实视频、照片和破损情况",
            "source": "policy",
        },
    }


def _decision(case: dict[str, Any], evaluated_on: date) -> dict[str, Any]:
    reasons: list[str] = []
    request = case["request"]["kind"]
    stage = case["order_facts"]["stage"]
    if request != "return_refund":
        reasons.append("本轮诉求不是无理由退货退款")
    if stage != "delivered":
        reasons.append(f"订单当前处于{ORDER_STAGE_LABELS.get(stage, '未知状态')}")
    facts = case["customer_statements"]
    quality_case = facts["quality_issue"]["status"] == STATUS_MET
    transport_claim = facts["transport_damage"]["status"] == STATUS_MET
    if transport_claim:
        applicable_path = "transport_damage"
        required = ["transport_damage", "damage_evidence", "within_transport_window", "platform_verification"]
        for key in required:
            condition = case["conditions"][key]
            if condition["status"] != STATUS_MET:
                suffix = "不符合" if condition["status"] == STATUS_NOT_MET else "尚未确认"
                reasons.append({
                    "transport_damage": "运输途中破损",
                    "damage_evidence": "开箱视频和照片",
                    "within_transport_window": "签收后 48 小时内",
                    "platform_verification": "平台核实",
                }[key] + suffix)
        if case["policy_conditions"]["transport_damage"]["status"] != STATUS_MET:
            reasons.append("本轮知识没有提供完整的运输破损处理条件")
    elif quality_case:
        applicable_path = "quality"
        required = ["quality_issue", "within_return_window"]
        quality_refund = case["policy_conditions"]["quality_refund"]["status"]
        if quality_refund != STATUS_MET:
            reasons.append("本轮质量或保修知识只支持维修或换货，不能确认退款资格")
        if not any(
            case["policy_conditions"][key]["status"] == STATUS_MET
            for key in ("quality_rule", "warranty_rule", "exchange_rule")
        ):
            reasons.append("本轮知识没有提供质量问题或保修的处理依据")
        for key in required:
            if case["conditions"][key]["status"] != STATUS_MET:
                suffix = "不符合" if case["conditions"][key]["status"] == STATUS_NOT_MET else "尚未确认"
                reasons.append({
                    "quality_issue": "质量问题",
                    "within_return_window": "签收日期在无理由退货时限内",
                }[key] + suffix)
    else:
        applicable_path = "ordinary_return"
        required = ["within_return_window", "item_intact", "resale_unaffected", "category_eligible"]
        for key in required:
            if case["conditions"][key]["status"] != STATUS_MET:
                suffix = "不符合" if case["conditions"][key]["status"] == STATUS_NOT_MET else "尚未确认"
                reasons.append(CONDITION_LABELS[key] + suffix)
        for key in ("return_window", "item_condition", "category_rule", "exclusion_rule"):
            if case["policy_conditions"][key]["status"] != STATUS_MET:
                reasons.append("本轮知识没有提供完整的无理由退货条件")
                break
    return {
        "allowed": not reasons,
        "reasons": list(dict.fromkeys(reasons)),
        "required_conditions": required,
        "applicable_path": applicable_path,
        "model_eligibility_confirmed": False,
        "evaluated_on": evaluated_on.isoformat(),
    }


def build_refund_case(
    *,
    order_id: str,
    order_data: Mapping[str, Any] | None,
    messages: Sequence[BaseMessage],
    sources: Sequence[Mapping[str, Any]],
    question: str,
    previous: Mapping[str, Any] | None = None,
    today: date | None = None,
    customer_id: str | None = None,
) -> dict[str, Any]:
    """把顾客陈述、订单事实和政策条件分开保存；最新顾客更正覆盖旧陈述。"""

    observed_on = today or datetime.now(SHANGHAI).date()
    case = {
        "version": 1,
        "order_id": order_id,
        "request": {"kind": request_kind(question), "quote": question},
        "customer_statements": _empty_customer_statements(),
        "order_facts": _order_facts(order_data),
        "conditions": {},
        "policy_conditions": {},
        "processed_messages": [],
        "decision": {},
    }
    if isinstance(previous, Mapping) and previous.get("version") == 1:
        case["customer_statements"] = {
            **case["customer_statements"],
            **dict(previous.get("customer_statements") or {}),
        }
        case["processed_messages"] = list(previous.get("processed_messages") or [])
    scoped_records = order_scoped_user_records(messages, order_id, customer_id)
    processed_keys: set[tuple[int, str]] = set()
    processed_ids: set[str] = set()
    processed_texts: set[str] = set()
    legacy_texts: Counter[str] = Counter()
    for item in case["processed_messages"]:
        if isinstance(item, Mapping) and "text" in item:
            processed_texts.add(str(item["text"]))
            if item.get("id"):
                processed_ids.add(str(item["id"]))
            elif "index" in item:
                processed_keys.add((int(item["index"]), str(item["text"])))
        elif isinstance(item, str):
            legacy_texts[item] += 1
            processed_texts.add(item)
    new_messages: list[str] = []
    for index, text in scoped_records:
        message = messages[index] if 0 <= index < len(messages) else None
        identity = str(message.id) if isinstance(message, HumanMessage) and message.id else None
        key = (index, text)
        if identity and identity in processed_ids:
            continue
        if key in processed_keys:
            continue
        if identity is None and text in processed_texts and re.search(
            r"(?:今天|今日|昨天|昨日|前天|这几天|一周内|一周多|\d+\s*天前|\d+\s*周前|上周)", text
        ):
            continue
        if legacy_texts[text] > 0:
            legacy_texts[text] -= 1
            continue
        new_messages.append(text)
    _update_customer_statements(case, new_messages, observed_on)
    case["processed_messages"] = [
        {
            "index": index,
            "text": text,
            **(
                {"id": str(messages[index].id)}
                if 0 <= index < len(messages)
                and isinstance(messages[index], HumanMessage)
                and messages[index].id
                else {}
            ),
        }
        for index, text in scoped_records
    ]
    case["conditions"] = _conditions(case, observed_on)
    case["policy_conditions"] = _policy_conditions(sources)
    case["decision"] = _decision(case, observed_on)
    return case


def finalize_refund_case(
    case: Mapping[str, Any],
    *,
    model_eligibility_confirmed: bool,
    order_confirmation_required: bool,
) -> dict[str, Any]:
    result = json.loads(json.dumps(case, ensure_ascii=False))
    decision = dict(result.get("decision") or {})
    reasons = list(decision.get("reasons") or [])
    if not model_eligibility_confirmed:
        reasons.append("退款资格尚未确认")
    if order_confirmation_required:
        reasons.append("所选订单仍需顾客确认")
    decision.update(
        allowed=bool(decision.get("allowed")) and model_eligibility_confirmed and not order_confirmation_required,
        reasons=list(dict.fromkeys(reasons)),
        model_eligibility_confirmed=model_eligibility_confirmed,
        order_confirmation_required=order_confirmation_required,
    )
    result["decision"] = decision
    return result


def model_refund_case(case: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(case, Mapping):
        return None
    result = json.loads(json.dumps(case, ensure_ascii=False))
    result.pop("processed_messages", None)
    return result


def prompt_refund_case(case: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """模型输入只保留动作权限结论，内部路径和条件继续留在 trace。"""

    result = model_refund_case(case)
    if result is None:
        return None
    decision = result.get("decision") or {}
    result["decision"] = {
        "allowed": decision.get("allowed") is True,
        "model_eligibility_confirmed": decision.get("model_eligibility_confirmed") is True,
        "order_confirmation_required": decision.get("order_confirmation_required") is True,
    }
    return result
