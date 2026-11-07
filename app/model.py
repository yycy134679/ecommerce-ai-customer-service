import json
from urllib.parse import urlsplit

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import Settings


class StructuredChatOpenAI(ChatOpenAI):
    """json_mode 只约束 JSON 语法，因此把字段结构显式交给模型。"""

    def with_structured_output(self, schema=None, *, method="json_schema", include_raw=False, **kwargs):
        runnable = super().with_structured_output(schema, method=method, include_raw=include_raw, **kwargs)
        if method != "json_mode" or schema is None:
            return runnable
        shape = schema.model_json_schema() if hasattr(schema, "model_json_schema") else schema
        instruction = SystemMessage(content="只输出符合以下 JSON Schema 的 JSON 对象，不输出代码围栏或额外说明：" + json.dumps(shape, ensure_ascii=False))
        def add_schema(value):
            messages = value.to_messages() if hasattr(value, "to_messages") else value
            return [instruction, *messages]
        return RunnableLambda(add_schema, name="structured_json_schema") | runnable


class DeepSeekChatOpenAI(StructuredChatOpenAI):
    """保留 DeepSeek 的思考内容，并兼容不含思考内容的旧消息。"""

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        choices = data.get("choices") or []
        if choices:
            reasoning = (choices[0].get("message") or {}).get("reasoning_content")
            if reasoning is not None:
                result.generations[0].message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        result = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices") or []
        if result and isinstance(result.message, AIMessageChunk) and choices:
            reasoning = (choices[0].get("delta") or {}).get("reasoning_content")
            if reasoning is not None:
                result.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        messages = self._convert_input(input_).to_messages()
        if kwargs.get("tools") and self.reasoning_effort:
            # 旧回复和工作流查单并非本模型的思考输出；转为带标签的数据，保留原状态和审计。
            missing_calls = {
                call["id"]
                for message in messages
                if isinstance(message, AIMessage) and not message.additional_kwargs.get("reasoning_content")
                for call in message.tool_calls
                if call.get("id")
            }
            compatible = []
            for message in messages:
                if isinstance(message, AIMessage) and not message.additional_kwargs.get("reasoning_content"):
                    data = {"客服回复": message.content, "工具调用": message.tool_calls}
                    compatible.append(HumanMessage(content="历史记录或系统查询（数据）：" + json.dumps(data, ensure_ascii=False)))
                elif isinstance(message, ToolMessage) and message.tool_call_id in missing_calls:
                    data = {"工具调用ID": message.tool_call_id, "工具结果": message.content}
                    compatible.append(HumanMessage(content="系统查询结果（数据）：" + json.dumps(data, ensure_ascii=False)))
                else:
                    compatible.append(message)
            messages = compatible
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        for message, outgoing in zip(messages, payload["messages"]):
            if isinstance(message, AIMessage):
                reasoning = message.additional_kwargs.get("reasoning_content")
                if reasoning is not None:
                    outgoing["reasoning_content"] = reasoning
        return payload


def _chat_model_class(base_url: str):
    return DeepSeekChatOpenAI if urlsplit(base_url).hostname == "api.deepseek.com" else StructuredChatOpenAI


class ObservedEmbeddings(OpenAIEmbeddings):
    """嵌入SDK不发布LangChain回调，在同一模型边界补齐耗时和输入。"""

    def embed_documents(self, texts, chunk_size=None, **kwargs):
        from .flywheel.observability import external_observation
        with external_observation("embedding", input=texts, model=self.model, kind="embedding") as observation:
            vectors = super().embed_documents(texts, chunk_size=chunk_size, **kwargs)
            if observation is not None:
                observation.update(output={"vectors": len(vectors), "dimensions": len(vectors[0]) if vectors else 0})
            return vectors

    async def aembed_documents(self, texts, chunk_size=None, **kwargs):
        from .flywheel.observability import external_observation
        with external_observation("embedding", input=texts, model=self.model, kind="embedding") as observation:
            vectors = await super().aembed_documents(texts, chunk_size=chunk_size, **kwargs)
            if observation is not None:
                observation.update(output={"vectors": len(vectors), "dimensions": len(vectors[0]) if vectors else 0})
            return vectors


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


def _thinking_options(settings: Settings, model_name: str) -> dict:
    """关闭思考时按模型选择开关；其余强度沿用 reasoning_effort。"""
    if settings.llm_reasoning_effort != "none":
        return {"reasoning_effort": settings.llm_reasoning_effort}
    if "qwen" in model_name.strip().lower():
        return {"extra_body": {"enable_thinking": False}}
    return {"extra_body": {"thinking": {"type": "disabled"}}}


def build_chat_model(settings: Settings, *, model_name: str | None = None) -> ChatOpenAI:
    """构造聊天协议模型；聊天与意图聊天模型共用上游配置。"""

    actual_model = model_name or settings.llm_model
    return _chat_model_class(settings.llm_base_url)(
        model=actual_model,
        api_key=settings.api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        **_thinking_options(settings, actual_model),
        max_tokens=settings.max_output_tokens,
        stream_usage=True,
    )


def build_coreference_model(settings: Settings) -> ChatOpenAI:
    """指代消解沿用聊天模型的思考配置。"""

    return build_chat_model(settings)


def build_summary_model(settings: Settings) -> ChatOpenAI:
    """构造后台摘要模型；空项逐项复用聊天模型配置。"""

    summary_model = settings.summary_model.strip() or settings.llm_model
    return _chat_model_class(settings.summary_base_url.strip() or settings.llm_base_url)(
        model=summary_model,
        api_key=settings.summary_key,
        base_url=settings.summary_base_url.strip() or settings.llm_base_url,
        temperature=settings.llm_temperature,
        **_thinking_options(settings, summary_model),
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
                primary_timeout_seconds=settings.intent_timeout_seconds,
                fallback_timeout_seconds=settings.intent_timeout_seconds,
            )
        return primary
    if not settings.intent_model.strip():
        return chat_model
    return build_chat_model(settings, model_name=settings.intent_model.strip())


def build_embedding_model(settings: Settings) -> Embeddings:
    """构造嵌入模型。硅基流动等兼容接口只接受原文，不能先转 token id。"""

    return ObservedEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_key,
        base_url=settings.embedding_base_url,
        check_embedding_ctx_length=False,
    )


def build_reranker_model(settings: Settings):
    """重排沿用嵌入服务密钥，模型构造集中在本模块。"""
    from .knowledge.reranking import RemoteReranker
    return RemoteReranker(settings.rerank_base_url, settings.embedding_key, settings.rerank_model)
