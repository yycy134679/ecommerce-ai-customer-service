from __future__ import annotations

from typing import Any, Mapping

from langchain_core.messages import BaseMessage

from .state import TokenUsage


def accumulate_token_usage(
    previous: Mapping[str, Any] | None,
    message: BaseMessage | None,
) -> TokenUsage:
    """把一条模型响应的 usage 累加到本轮用量；缺少 metadata 时保留原值。"""

    usage: TokenUsage = {
        "input_tokens": int((previous or {}).get("input_tokens") or 0),
        "output_tokens": int((previous or {}).get("output_tokens") or 0),
        "total_tokens": int((previous or {}).get("total_tokens") or 0),
    }
    metadata = getattr(message, "usage_metadata", None)
    if not isinstance(metadata, dict):
        return usage
    input_tokens = int(metadata.get("input_tokens") or 0)
    output_tokens = int(metadata.get("output_tokens") or 0)
    total_tokens = int(
        metadata.get("total_tokens") or (input_tokens + output_tokens)
    )
    usage["input_tokens"] += input_tokens
    usage["output_tokens"] += output_tokens
    usage["total_tokens"] += total_tokens
    return usage
