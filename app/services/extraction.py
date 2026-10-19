from __future__ import annotations

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from pydantic import ValidationError

from ..config import Settings
from ..prompts import extraction_prompt
from ..schemas import AftersalesOrder


class ExtractionFormatError(Exception):
    pass


class ExtractionUpstreamError(Exception):
    pass


async def extract_aftersales(
    model: BaseChatModel, settings: Settings, text: str
) -> AftersalesOrder:
    structured = model.with_structured_output(
        AftersalesOrder, method=settings.structured_output_method
    )
    try:
        result = await (extraction_prompt | structured).ainvoke({"text": text})
    except (ValidationError, OutputParserException):
        raise ExtractionFormatError from None
    except Exception:
        raise ExtractionUpstreamError from None

    if isinstance(result, AftersalesOrder):
        return result
    try:
        return AftersalesOrder.model_validate(result)
    except ValidationError:
        raise ExtractionFormatError from None
