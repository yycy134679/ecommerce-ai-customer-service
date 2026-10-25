from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import Settings


MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "gpt-4o-mini": 128_000,
    "gpt-4o": 128_000,
    "gpt-4.1": 1_047_576,
    "o4-mini": 200_000,
    "o3-mini": 200_000,
    "o3": 200_000,
    "o1-mini": 128_000,
    "o1": 200_000,
}


def resolve_model_context_window(settings: Settings) -> int:
    """显式配置优先；未配置时按模型名前缀查内置窗口表。"""

    if settings.model_context_window:
        return settings.model_context_window
    model_name = settings.llm_model.strip().lower()
    candidates = [model_name, model_name.rsplit("/", 1)[-1]]
    for prefix in sorted(MODEL_CONTEXT_WINDOWS, key=len, reverse=True):
        if any(name.startswith(prefix) for name in candidates):
            return MODEL_CONTEXT_WINDOWS[prefix]
    raise ValueError(
        f"无法从 LLM_MODEL={settings.llm_model!r} 查到上下文窗口；"
        "请填写 MODEL_CONTEXT_WINDOW。"
    )


def build_chat_model(settings: Settings, *, model_name: str | None = None) -> ChatOpenAI:
    """构造聊天协议模型；聊天与意图聊天模型共用上游配置。"""

    return ChatOpenAI(
        model=model_name or settings.llm_model,
        api_key=settings.api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        reasoning_effort=settings.llm_reasoning_effort,
        max_tokens=settings.max_output_tokens,
        stream_usage=True,
    )


def build_summary_model(settings: Settings) -> ChatOpenAI:
    """构造后台摘要模型；空项逐项复用聊天模型配置。"""

    return ChatOpenAI(
        model=settings.summary_model.strip() or settings.llm_model,
        api_key=settings.summary_key,
        base_url=settings.summary_base_url.strip() or settings.llm_base_url,
        temperature=settings.llm_temperature,
        reasoning_effort=settings.llm_reasoning_effort,
        max_tokens=settings.max_output_tokens,
        max_retries=0,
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
