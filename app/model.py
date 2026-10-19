from langchain_openai import ChatOpenAI

from .config import Settings


def build_chat_model(settings: Settings) -> ChatOpenAI:
    """构造唯一的聊天模型。所有上游都走 OpenAI Chat Completions 协议。"""

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        reasoning_effort=settings.llm_reasoning_effort,
    )
