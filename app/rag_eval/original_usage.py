"""原口径评估的用量、费用和耗时记录。

只记录模型响应实际带回的字段：token 缺失记未知，费用缺失记未知，
不按价格表推算。每条调用单独保存，续跑复用已有调用，不重复累加。
"""
from __future__ import annotations

import math
from typing import Any


def _integer(value: Any) -> int | None:
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < 0:
        return None
    return int(value)


def _cost(value: Any) -> float | None:
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def message_usage(message: Any) -> dict:
    """从 LangChain 消息里取可获得的 token 和费用；不推断缺失值。"""
    metadata = getattr(message, "usage_metadata", None) or {}
    response = getattr(message, "response_metadata", None) or {}
    nested = response.get("token_usage") or response.get("usage") or {}
    if not isinstance(nested, dict):
        nested = {}
    input_tokens = (
        _integer(metadata.get("input_tokens"))
        if metadata.get("input_tokens") is not None
        else _integer(nested.get("prompt_tokens") if nested.get("prompt_tokens") is not None
                      else nested.get("input_tokens"))
    )
    output_tokens = (
        _integer(metadata.get("output_tokens"))
        if metadata.get("output_tokens") is not None
        else _integer(nested.get("completion_tokens") if nested.get("completion_tokens") is not None
                      else nested.get("output_tokens"))
    )
    total_tokens = (
        _integer(metadata.get("total_tokens"))
        if metadata.get("total_tokens") is not None
        else _integer(nested.get("total_tokens"))
    )
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    cost = _cost(response.get("cost"))
    if cost is None:
        cost = _cost(response.get("total_cost"))
    if cost is None:
        cost = _cost(nested.get("cost"))
    if cost is None:
        cost = _cost(nested.get("total_cost"))
    currency = response.get("currency") or nested.get("currency") or metadata.get("currency")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "tokens_status": "known" if total_tokens is not None else "unknown",
        "cost": cost,
        "currency": currency if cost is not None else None,
        "cost_status": "known" if cost is not None else "unknown",
    }


def add_call(row: dict, stage: str, usage: dict, elapsed_seconds: float | None = None) -> None:
    """追加一条实际调用记录；已有记录保留，供续跑汇总。"""
    current = row.get("usage") or {}
    calls = list(current.get("calls") or [])
    calls.append({"stage": stage, "elapsed_seconds": elapsed_seconds, **usage})
    row["usage"] = {"calls": calls}


def _token_status(call: dict) -> str:
    explicit = call.get("tokens_status")
    if explicit in {"known", "partial", "unknown"}:
        return explicit
    if call.get("stage") == "production_gate_graph":
        # 旧报告没有 tokens_status；D 图初始化为 0，不能当成完整用量。
        positive = any(
            float(call.get(key) or 0) > 0
            for key in ("input_tokens", "output_tokens", "total_tokens")
        )
        return "partial" if positive else "unknown"
    return "known" if call.get("total_tokens") is not None else "unknown"


def summarize_usage(rows: list[dict]) -> dict:
    """汇总所有已保存调用；缺失 token 或费用不按 0 处理。"""
    calls = [call for row in rows for call in ((row.get("usage") or {}).get("calls") or [])]
    input_values = [call.get("input_tokens") for call in calls if call.get("input_tokens") is not None]
    output_values = [call.get("output_tokens") for call in calls if call.get("output_tokens") is not None]
    total_values = [call.get("total_tokens") for call in calls if call.get("total_tokens") is not None]
    token_statuses = [_token_status(call) for call in calls]
    known_costs = [call.get("cost") for call in calls if call.get("cost") is not None]
    unknown_cost_calls = sum(call.get("cost") is None for call in calls)
    currencies = {str(call.get("currency")) for call in calls
                  if call.get("cost") is not None and call.get("currency")}
    if not known_costs:
        cost, cost_status = None, "unknown"
    elif unknown_cost_calls:
        cost, cost_status = None, "partial"
    elif len(currencies) > 1:
        cost, cost_status = None, "mixed_currency"
    else:
        cost, cost_status = sum(known_costs), "known"
    if not calls or all(status == "unknown" for status in token_statuses):
        tokens_status = "unknown"
    elif any(status in {"unknown", "partial"} for status in token_statuses):
        tokens_status = "partial"
    else:
        tokens_status = "known"
    input_total = sum(input_values) if input_values else None
    output_total = sum(output_values) if output_values else None
    token_total = sum(total_values) if total_values else None
    if tokens_status == "unknown":
        input_total = output_total = token_total = None
    return {
        "calls": len(calls),
        "input_tokens": input_total,
        "output_tokens": output_total,
        "total_tokens": token_total,
        "tokens_status": tokens_status,
        "tokens_known_calls": sum(status == "known" for status in token_statuses),
        "tokens_partial_calls": sum(status == "partial" for status in token_statuses),
        "tokens_unknown_calls": sum(status == "unknown" for status in token_statuses),
        "cost": cost,
        "currency": next(iter(currencies)) if len(currencies) == 1 else None,
        "cost_status": cost_status,
        "cost_known_calls": len(known_costs),
        "cost_unknown_calls": unknown_cost_calls,
        "call_duration_seconds": round(sum(
            float(call.get("elapsed_seconds") or 0) for call in calls
        ), 3),
        "row_duration_seconds": round(sum(float(row.get("duration_seconds") or 0) for row in rows), 3),
    }
