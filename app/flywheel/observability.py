"""Langfuse 图级回调；按当前 run 定位，避免并发 trace 串线。"""

import logging

logger = logging.getLogger(__name__)


def instrument(graph, settings):
    if not all(
        (
            settings.langfuse_public_key,
            settings.langfuse_secret_key.get_secret_value(),
            settings.langfuse_base_url,
        )
    ):
        return graph, None
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        class IntentCallback(CallbackHandler):
            def on_chain_end(self, outputs, *, run_id, **kwargs):
                observation = self.runs.get(run_id)
                if (
                    observation is not None
                    and isinstance(outputs, dict)
                    and outputs.get("intent")
                ):
                    try:
                        observation.update_trace(
                            metadata={
                                "intent": outputs["intent"],
                                "intent_confidence": outputs.get("intent_confidence"),
                                "workload": "chat",
                                **(
                                    {"turn_id": outputs["turn_id"]}
                                    if outputs.get("turn_id")
                                    else {}
                                ),
                                **(
                                    {"route": outputs["trace"]["route"]}
                                    if (outputs.get("trace") or {}).get("route")
                                    else {}
                                ),
                            },
                            tags=[f"intent:{outputs['intent']}"],
                            **(
                                {
                                    "input": outputs["user_message"],
                                    "output": outputs.get("final_answer"),
                                }
                                if outputs.get("user_message")
                                else {}
                            ),
                        )
                    except Exception:
                        logger.debug("意图观测更新失败")
                return super().on_chain_end(outputs, run_id=run_id, **kwargs)

        client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
        )
        return graph.with_config(
            callbacks=[IntentCallback(public_key=settings.langfuse_public_key)]
        ), client
    except Exception:
        logger.warning("Langfuse 初始化失败，继续运行客服")
        return graph, None


from contextlib import contextmanager


@contextmanager
def external_observation(name, *, input=None, model=None, kind="span"):
    """仅在已有请求 trace 内补齐不经过 LangChain 的外部调用。"""
    from opentelemetry import trace

    context = None
    if trace.get_current_span().is_recording():
        try:
            from langfuse import get_client

            context = get_client().start_as_current_observation(
                name=name, as_type=kind, input=input, model=model
            )
        except Exception:
            logger.debug("外部调用观测初始化失败")
    if context is None:
        yield None
    else:
        with context as observation:
            yield observation
