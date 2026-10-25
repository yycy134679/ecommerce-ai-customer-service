from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import Settings


def build_chat_model(settings: Settings, *, model_name: str | None = None) -> ChatOpenAI:
    """构造聊天协议模型；聊天与意图聊天模型共用上游配置。"""

    return ChatOpenAI(
        model=model_name or settings.llm_model,
        api_key=settings.api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        reasoning_effort=settings.llm_reasoning_effort,
        stream_usage=True,
    )


def build_intent_model(settings: Settings, chat_model):
    """默认保留聊天模型；显式选择 Jev 时构造独立决策分类器。"""
    if settings.intent_backend in {"jev", "jev_scope"}:
        from .agent.intent import ChatIntentClassifier, JevIntentClassifier, ScopedIntentClassifier

        primary = JevIntentClassifier(
            base_url=settings.jev_base_url,
            api_key=settings.jev_api_key.get_secret_value(),
            model=settings.jev_model.strip(),
            scope_guard=settings.intent_backend == "jev_scope",
        )
        if settings.intent_backend == "jev_scope":
            fallback = (build_chat_model(settings, model_name=settings.intent_model.strip())
                        if settings.intent_model.strip() else chat_model)
            return ScopedIntentClassifier(
                primary, ChatIntentClassifier(fallback, settings.structured_output_method),
            )
        return primary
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
