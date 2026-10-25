from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import Settings


def build_chat_model(settings: Settings, *, model_name: str | None = None) -> ChatOpenAI:
    """集中构造聊天与意图模型，使用同一上游连接配置。"""

    return ChatOpenAI(
        model=model_name or settings.llm_model,
        api_key=settings.api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        reasoning_effort=settings.llm_reasoning_effort,
        stream_usage=True,
    )


def build_intent_model(settings: Settings, chat_model):
    """未指定意图模型时复用聊天模型，也保留假模型注入。"""
    if not settings.intent_model.strip():
        return chat_model
    return build_chat_model(settings, model_name=settings.intent_model.strip())


def build_embedding_model(settings: Settings) -> Embeddings:
    """构造嵌入模型。硅基流动等兼容接口只接受原文，不能先转 token id。"""

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_key,
        base_url=settings.embedding_base_url,
        check_embedding_ctx_length=False,
    )


def build_reranker_model(settings: Settings):
    """重排沿用嵌入服务密钥，模型构造集中在本模块。"""
    from .knowledge.reranking import RemoteReranker
    return RemoteReranker(settings.rerank_base_url, settings.embedding_key, settings.rerank_model)
